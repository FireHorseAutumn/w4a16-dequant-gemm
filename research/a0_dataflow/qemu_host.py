from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path
from typing import Any

from attention import run_attention_from_wire
from multichip import decode_message, encode_message, run_from_wire


MAX_MESSAGE_BYTES = 16 * 1024 * 1024


def _receive(connection: socket.socket) -> dict[str, Any]:
    payload = bytearray()
    while not payload.endswith(b"\n"):
        chunk = connection.recv(65536)
        if not chunk:
            raise ValueError("connection closed before a complete message arrived")
        payload.extend(chunk)
        if len(payload) > MAX_MESSAGE_BYTES:
            raise ValueError("wire message exceeds the 16 MiB limit")
    return decode_message(bytes(payload))


def _send(connection: socket.socket, message: dict[str, Any]) -> None:
    payload = encode_message(message)
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError("wire message exceeds the 16 MiB limit")
    connection.sendall(payload)


def serve(socket_path: Path) -> None:
    if socket_path.exists():
        raise FileExistsError(f"refusing to replace existing path: {socket_path}")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(socket_path))
    listener.listen(1)
    listener.settimeout(30.0)
    try:
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(30.0)
            try:
                request = _receive(connection)
                if request.get("op") == "a0_split_attention":
                    response = run_attention_from_wire(request)
                else:
                    response = run_from_wire(request)
            except Exception as error:
                _send(connection, {"error": str(error)})
                raise
            _send(connection, response)
    finally:
        listener.close()
        socket_path.unlink(missing_ok=True)


def run_client(socket_path: Path, request: dict[str, Any]) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(30.0)
        connection.connect(str(socket_path))
        _send(connection, request)
        response = _receive(connection)
    if "error" in response:
        raise RuntimeError(response["error"])
    return response


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    server_parser = subparsers.add_parser("serve")
    server_parser.add_argument("--socket", type=Path, required=True)
    client_parser = subparsers.add_parser("client")
    client_parser.add_argument("--socket", type=Path, required=True)
    client_parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.socket)
    else:
        request = json.loads(args.request.read_text())
        response = run_client(args.socket, request)
        sys.stdout.buffer.write(encode_message(response))


if __name__ == "__main__":
    main()
