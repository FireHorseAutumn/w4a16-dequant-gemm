from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

from multichip import (
    ArithmeticModel,
    FP16Activations,
    InterconnectModel,
    PackedMXFP4,
    pack_mxfp4,
    run_gemm,
)
from multichip_oracle import oracle_gemm


INTERCONNECT = InterconnectModel(
    link_bytes_per_cycle=16,
    link_latency_cycles=7,
    reduction_base_cycles=5,
    reduction_cycles_per_output=3,
)
ARITHMETIC = ArithmeticModel()


def example_workload(k: int = 80) -> tuple[FP16Activations, PackedMXFP4]:
    m, n = 2, 3
    values = (0.0, 0.5, 1.0, -1.5, 2.0, -0.25, 3.0, 1.25, -0.75, 0.125, -2.5)
    words = tuple(
        struct.unpack("<H", struct.pack("<e", values[index % len(values)]))[0]
        for index in range(m * k)
    )
    codes = tuple((index * 7 + index // 5) % 16 for index in range(n * k))
    scales = tuple(126 + (index % 3) for index in range(n * ((k + 31) // 32)))
    return FP16Activations(m, k, words), pack_mxfp4(n, k, codes, scales)


def build_multichip_report() -> dict[str, Any]:
    activations, weights = example_workload()
    single = run_gemm(
        activations,
        weights,
        device_count=1,
        interconnect=INTERCONNECT,
        arithmetic=ARITHMETIC,
        oracle=oracle_gemm,
    )
    dual = run_gemm(
        activations,
        weights,
        device_count=2,
        interconnect=INTERCONNECT,
        arithmetic=ARITHMETIC,
        oracle=oracle_gemm,
    )
    triple = run_gemm(
        activations,
        weights,
        device_count=3,
        interconnect=INTERCONNECT,
        arithmetic=ARITHMETIC,
        oracle=oracle_gemm,
    )
    if any(result.outputs != single.outputs for result in (dual, triple)):
        raise RuntimeError("output bits differ across supported device counts")
    return {
        "schema_version": 1,
        "claim_scope": "Functional exact-arithmetic correctness and deterministic declared-rate arithmetic, transport, and reduction schedules. Hardware performance is excluded.",
        "arithmetic_model": ARITHMETIC.as_dict(),
        "numeric_contract": {
            "weights": "MXFP4 E2M1 codes packed eight per 32-bit word, low nibble first, with one E8M0 scale per 32 elements",
            "activations": "Finite FP16 bit patterns",
            "outputs": "Canonical signed 512-bit coefficient and signed 32-bit exponent; zero is uniquely encoded as coefficient 0 and exponent 0",
            "malformed_inputs": "E8M0 scale 0xFF and non-finite FP16 activations are rejected",
        },
        "partition_contract": "Split K at whole 32-element MXFP4 block boundaries. Support any positive device count up to ceil(K/32), distribute whole blocks by quotient/remainder, and leave a ragged final block in the last shard.",
        "collective_contract": "Reduce in ascending device_id, align exact coefficients to the minimum exponent, sum in signed 512-bit arithmetic, and canonicalize",
        "single_device": single.as_dict(),
        "two_device": dual.as_dict(),
        "three_device": triple.as_dict(),
        "output_bits_identical": True,
        "coverage": {
            "shape": {"m": 2, "n": 3, "k": 80},
            "device_counts": [1, 2, 3],
            "single_device_partitions": [[0, 80]],
            "two_device_partitions": [[0, 64], [64, 80]],
            "three_device_partitions": [[0, 32], [32, 64], [64, 80]],
            "oracle": "Independent exact rational arithmetic with separate FP16 and MXFP4 decoding",
            "excluded": "KPM, RTL, physical hardware, measured latency, power, thermal behavior, and performance claims",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(build_multichip_report(), indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(rendered)
        print(f"wrote {args.out}")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
