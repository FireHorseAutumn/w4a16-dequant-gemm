from __future__ import annotations

import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from fractions import Fraction
from math import ceil
from pathlib import Path

from multichip import (
    Accumulator,
    FP16Activations,
    FunctionalDevice,
    InterconnectModel,
    canonical_accumulator,
    check_oracle,
    collective_reduce,
    make_host_request,
    make_partial_request,
    pack_mxfp4,
    partition_ranges,
    run_gemm,
)
from multichip_oracle import oracle_gemm, oracle_gemm_values
from run_multichip import INTERCONNECT, build_multichip_report, example_workload


DIRECTORY = Path(__file__).resolve().parent
QEMU = shutil.which("qemu-x86_64")


def fp16_words(values: list[float]) -> tuple[int, ...]:
    return tuple(struct.unpack("<H", struct.pack("<e", value))[0] for value in values)


class FunctionalDeviceTests(unittest.TestCase):
    def test_hand_derived_single_device_dot(self) -> None:
        activations = FP16Activations(1, 32, fp16_words([1.0] * 32))
        weights = pack_mxfp4(1, 32, [2] * 32, [127])
        result = run_gemm(activations, weights, oracle=oracle_gemm)
        self.assertEqual(oracle_gemm_values(activations, weights), (Fraction(32),))
        self.assertEqual(result.outputs, (Accumulator(1, 5),))
        self.assertEqual(len(result.execution_trace), 1)
        self.assertEqual(result.execution_trace[0]["nonzero_terms"], 32)

    def test_fp16_subnormal_preserves_exact_exponent(self) -> None:
        words = [0] * 32
        words[0] = 1
        codes = [0] * 32
        codes[0] = 2
        activations = FP16Activations(1, 32, tuple(words))
        weights = pack_mxfp4(1, 32, codes, [127])
        result = run_gemm(activations, weights, oracle=oracle_gemm)
        self.assertEqual(result.outputs, (Accumulator(1, -24),))
        self.assertEqual(oracle_gemm_values(activations, weights), (Fraction(1, 1 << 24),))

    def test_accumulator_wire_format_is_canonical_and_signed(self) -> None:
        value = canonical_accumulator(-96, -3)
        self.assertEqual(value, Accumulator(-3, 2))
        self.assertEqual(Accumulator.from_dict(value.as_dict()), value)
        self.assertEqual(canonical_accumulator(0, -100), Accumulator(0, 0))

    def test_nonfinite_and_malformed_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite FP16"):
            FP16Activations(1, 1, (0x7C00,))
        with self.assertRaisesRegex(ValueError, "scale 0xFF"):
            pack_mxfp4(1, 32, [0] * 32, [255])
        for k, device_count in ((32, 2), (64, 3), (80, 4)):
            with self.subTest(k=k, device_count=device_count):
                with self.assertRaisesRegex(ValueError, "device_count cannot exceed MXFP4 block count"):
                    partition_ranges(k, device_count)
        with self.assertRaisesRegex(ValueError, "512-bit accumulator overflow"):
            canonical_accumulator(1 << 511, 0)


class MultiChipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.activations, self.weights = example_workload()

    def responses(self) -> list:
        responses = []
        for device_id, (start, stop) in enumerate(partition_ranges(self.weights.k, 2)):
            request = make_partial_request(
                device_id,
                self.activations.m,
                self.weights.n,
                start,
                stop,
                self.activations.slice_columns(start, stop),
                self.weights.slice_columns(start, stop),
            )
            responses.append(FunctionalDevice(device_id).execute(request))
        return responses

    def test_supported_device_counts_produce_identical_outputs(self) -> None:
        results = [
            run_gemm(
                self.activations,
                self.weights,
                device_count=device_count,
                oracle=oracle_gemm,
            )
            for device_count in (1, 2, 3)
        ]
        repeated = run_gemm(self.activations, self.weights, device_count=3, oracle=oracle_gemm)
        self.assertEqual([result.outputs for result in results], [results[0].outputs] * 3)
        self.assertEqual(results[2].as_dict(), repeated.as_dict())
        self.assertEqual(results[0].partitions, ((0, 80),))
        self.assertEqual(results[1].partitions, ((0, 64), (64, 80)))
        self.assertEqual(results[2].partitions, ((0, 32), (32, 64), (64, 80)))
        self.assertEqual([len(result.execution_trace) for result in results], [6, 12, 18])
        self.assertTrue(all(result.as_dict()["outputs_are_canonical"] for result in results))

    def test_every_supported_device_count_matches_the_oracle(self) -> None:
        activations, weights = example_workload(k=160)
        expected = None
        for device_count in range(1, 6):
            with self.subTest(device_count=device_count):
                result = run_gemm(
                    activations,
                    weights,
                    device_count=device_count,
                    oracle=oracle_gemm,
                )
                self.assertEqual(len(result.partitions), device_count)
                if expected is None:
                    expected = result.outputs
                self.assertEqual(result.outputs, expected)

    def test_block_partitions_are_balanced_and_nonempty(self) -> None:
        self.assertEqual(partition_ranges(64, 2), ((0, 32), (32, 64)))
        self.assertEqual(partition_ranges(128, 3), ((0, 64), (64, 96), (96, 128)))
        for k in (1, 31, 32, 33, 63, 64, 65, 80, 96, 127, 128, 129):
            block_count = ceil(k / 32)
            for device_count in range(1, block_count + 1):
                with self.subTest(k=k, device_count=device_count):
                    ranges = partition_ranges(k, device_count)
                    self.assertEqual(len(ranges), device_count)
                    self.assertEqual(ranges[0][0], 0)
                    self.assertEqual(ranges[-1][1], k)
                    self.assertEqual([stop for _, stop in ranges[:-1]], [start for start, _ in ranges[1:]])
                    shard_blocks = []
                    for start, stop in ranges:
                        self.assertGreater(stop, start)
                        self.assertEqual(start % 32, 0)
                        self.assertTrue(stop == k or stop % 32 == 0)
                        shard_blocks.append(ceil((stop - start) / 32))
                    self.assertEqual(sum(shard_blocks), block_count)
                    self.assertLessEqual(max(shard_blocks) - min(shard_blocks), 1)

    def test_interconnect_bytes_and_cycles_are_explicit(self) -> None:
        single = run_gemm(self.activations, self.weights, device_count=1, interconnect=INTERCONNECT)
        dual = run_gemm(self.activations, self.weights, device_count=2, interconnect=INTERCONNECT)
        report = dual.as_dict()
        self.assertEqual(len(report["link_trace"]), 4)
        cycle = 0
        for sequence, event in enumerate(report["link_trace"]):
            self.assertEqual(event["sequence"], sequence)
            self.assertEqual(event["start_cycle"], cycle)
            self.assertEqual(event["cycles"], 7 + ceil(event["bytes"] / 16))
            cycle = event["end_cycle"]
        self.assertEqual(report["interconnect"]["total_bytes"], sum(event["bytes"] for event in report["link_trace"]))
        self.assertEqual(report["interconnect"]["transfer_cycles"], cycle)
        self.assertEqual(report["interconnect"]["reduction_cycles"], 41)
        self.assertEqual(report["interconnect"]["schedule_cycles"], cycle + 41)
        self.assertGreater(report["interconnect"]["total_bytes"], single.as_dict()["interconnect"]["total_bytes"])
        self.assertGreater(report["interconnect"]["transfer_cycles"], single.as_dict()["interconnect"]["transfer_cycles"])

    def test_partition_coverage_defect_is_rejected(self) -> None:
        responses = self.responses()
        responses[1] = replace(responses[1], k_start=32)
        with self.assertRaisesRegex(ValueError, "partition coverage mismatch"):
            collective_reduce(responses, m=2, n=3, k=80, device_count=2)

    def test_synchronization_defects_are_rejected(self) -> None:
        responses = self.responses()
        for defective in ([responses[0]], [responses[0], responses[0]], [responses[1], responses[0]]):
            with self.subTest(defective=[response.device_id for response in defective]):
                with self.assertRaisesRegex(ValueError, "synchronization mismatch"):
                    collective_reduce(defective, m=2, n=3, k=80, device_count=2)

    def test_independent_oracle_catches_wrong_reduction(self) -> None:
        result = run_gemm(self.activations, self.weights, device_count=2)
        defective = list(result.outputs)
        defective[0] = Accumulator(defective[0].coefficient + 1, defective[0].exponent)
        with self.assertRaisesRegex(ValueError, "oracle mismatch at output 0"):
            check_oracle(self.activations, self.weights, defective, oracle_gemm)


class MultiChipRunnerTests(unittest.TestCase):
    def test_report_is_deterministic_and_current(self) -> None:
        first = build_multichip_report()
        second = build_multichip_report()
        self.assertEqual(first, second)
        self.assertTrue(first["output_bits_identical"])
        self.assertEqual(first["two_device"]["collective"]["event"]["cycles"], 41)
        self.assertEqual(first["three_device"]["collective"]["event"]["cycles"], 59)
        self.assertEqual(first["coverage"]["device_counts"], [1, 2, 3])
        self.assertEqual(first["coverage"]["three_device_partitions"], [[0, 32], [32, 64], [64, 80]])
        self.assertGreater(
            first["three_device"]["interconnect"]["total_bytes"],
            first["two_device"]["interconnect"]["total_bytes"],
        )
        expected = json.dumps(first, indent=2, sort_keys=True) + "\n"
        self.assertEqual((DIRECTORY / "multichip_results.json").read_text(), expected)


@unittest.skipUnless(QEMU and platform.machine() == "x86_64", "QEMU user-mode integration requires qemu-x86_64 on x86-64")
class QemuHostIntegrationTests(unittest.TestCase):
    def run_qemu_host(self, device_count: int) -> None:
        activations, weights = example_workload()
        request = make_host_request(
            activations,
            weights,
            device_count=device_count,
            interconnect=INTERCONNECT,
            verify_oracle=True,
        )
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory(prefix="a0-qemu-") as temporary:
            socket_path = Path(temporary) / "device.sock"
            request_path = Path(temporary) / "request.json"
            request_path.write_text(json.dumps(request))
            server = subprocess.Popen(
                [sys.executable, str(DIRECTORY / "qemu_host.py"), "serve", "--socket", str(socket_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=environment,
            )
            try:
                deadline = time.monotonic() + 10
                while not socket_path.exists():
                    if server.poll() is not None:
                        _, stderr = server.communicate()
                        self.fail(f"device server exited before accepting the host: {stderr}")
                    if time.monotonic() >= deadline:
                        self.fail("timed out waiting for the device socket")
                    time.sleep(0.01)
                completed = subprocess.run(
                    [
                        QEMU,
                        sys.executable,
                        str(DIRECTORY / "qemu_host.py"),
                        "client",
                        "--socket",
                        str(socket_path),
                        "--request",
                        str(request_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    env=environment,
                )
                server_stdout, server_stderr = server.communicate(timeout=10)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(server.returncode, 0, server_stdout + server_stderr)
                observed = json.loads(completed.stdout)
                expected = run_gemm(
                    activations,
                    weights,
                    device_count=device_count,
                    interconnect=INTERCONNECT,
                    oracle=oracle_gemm,
                ).as_dict()
                self.assertEqual(observed, json.loads(json.dumps(expected)))
            finally:
                if server.poll() is None:
                    server.terminate()
                    server.communicate(timeout=10)

    def test_qemu_single_device_host(self) -> None:
        self.run_qemu_host(1)

    def test_qemu_two_device_host(self) -> None:
        self.run_qemu_host(2)

    def test_qemu_three_device_host(self) -> None:
        self.run_qemu_host(3)


if __name__ == "__main__":
    unittest.main()
