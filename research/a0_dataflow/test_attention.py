from __future__ import annotations

import copy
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
from math import ceil
from pathlib import Path

from attention import (
    Accumulator,
    AttentionArithmeticModel,
    AttentionCache,
    FP16Activations,
    FunctionalAttentionDevice,
    InterconnectModel,
    attention_partition_ranges,
    check_attention_oracle,
    fp16_cache,
    make_attention_host_request,
    make_attention_partial_request,
    merge_attention,
    pack_quantized_cache,
    run_attention,
)
from attention_oracle import oracle_attention, oracle_attention_values
from run_attention import attention_workload, build_attention_report, validate_attention_report
from run_multichip import INTERCONNECT
from test_multichip import fp16_words


DIRECTORY = Path(__file__).resolve().parent
QEMU = shutil.which("qemu-x86_64")


def attention_event(result, phase: str, device_id: int | None = None):
    events = [
        event for event in result.as_dict()["arithmetic"]["schedule_trace"]
        if event["phase"] == phase and (device_id is None or event.get("device_id") == device_id)
    ]
    if len(events) != 1:
        raise AssertionError(events)
    return events[0]


class AttentionNumericalTests(unittest.TestCase):
    def test_equal_scores_have_hand_derived_mean_and_softmax_state(self) -> None:
        query = FP16Activations(1, 1, fp16_words([0.0]))
        cache = fp16_cache(1, 2, 1, fp16_words([0.0, 1.0]), fp16_words([1.0, 3.0]))
        single = run_attention(query, cache, oracle=oracle_attention)
        dual = run_attention(query, cache, device_count=2, oracle=oracle_attention)
        self.assertEqual(single.outputs, dual.outputs)
        self.assertEqual(single.outputs, fp16_words([2.0]))
        self.assertEqual(oracle_attention_values(query, cache)[0], 2)
        partial = single.execution_trace[0]["partial"]
        self.assertEqual(partial["softmax_reference"], 0)
        self.assertEqual(Accumulator.from_dict(partial["denominator"]), Accumulator(1, 1))
        self.assertEqual(Accumulator.from_dict(partial["numerator"][0]), Accumulator(1, 2))
        self.assertEqual(partial["quantized_score_min"], 0)
        self.assertEqual(partial["quantized_score_max"], 0)

    def test_every_format_and_legal_count_matches_independent_oracle(self) -> None:
        for name, cache_format, symmetric in (
            ("FP16", "FP16", True),
            ("W4A16", "W4A16", True),
            ("W4A16 asymmetric", "W4A16", False),
            ("FP8", "FP8_E4M3", True),
        ):
            query, cache = attention_workload(cache_format, symmetric=symmetric)
            expected = None
            for count in range(1, 6):
                with self.subTest(format=name, device_count=count):
                    result = run_attention(query, cache, device_count=count, oracle=oracle_attention)
                    if expected is None:
                        expected = result.outputs
                    self.assertEqual(result.outputs, expected)
                    repeated = run_attention(query, cache, device_count=count, oracle=oracle_attention)
                    self.assertEqual(result.as_dict(), repeated.as_dict())
                    self.assertEqual(AttentionCache.from_wire(cache.as_wire()), cache)

    def test_non_dyadic_output_rounding_matches_standard_fp16(self) -> None:
        query = FP16Activations(1, 1, (0,))
        cache = fp16_cache(1, 3, 1, (0, 0, 0), fp16_words([0.0, 0.0, 1.0]))
        expected = struct.unpack("<H", struct.pack("<e", 1.0 / 3.0))[0]
        for count in (1, 2, 3):
            with self.subTest(device_count=count):
                result = run_attention(query, cache, device_count=count, oracle=oracle_attention)
                self.assertEqual(result.outputs, (expected,))

    def test_zero_point_word_crossing_has_known_answer(self) -> None:
        scale = fp16_words([1.0])[0]
        cache = pack_quantized_cache(
            "W4A16", 1, 1, 80, 8, [10] * 80, [10] * 80,
            [scale] * 10, [scale] * 10, symmetric=False,
            k_zero_points=list(range(10)), v_zero_points=list(range(10)),
        )
        self.assertEqual(cache.decode("K", 0, 0, 72), Accumulator(1, 0))
        self.assertEqual(cache.decode("K", 0, 0, 0), Accumulator(5, 1))

    def test_ragged_w4_and_fp8_dimensions_match_oracle(self) -> None:
        for cache_format in ("W4A16", "FP8_E4M3"):
            for symmetric in ((True, False) if cache_format == "W4A16" else (True,)):
                query, cache = attention_workload(cache_format, symmetric=symmetric, d=9)
                expected = None
                for count in (1, 2, 3):
                    with self.subTest(format=cache_format, symmetric=symmetric, count=count):
                        result = run_attention(query, cache, device_count=count, oracle=oracle_attention)
                        if expected is None:
                            expected = result.outputs
                        self.assertEqual(result.outputs, expected)

    def test_format_decode_known_answers(self) -> None:
        scale = fp16_words([1.0])[0]
        symmetric = pack_quantized_cache(
            "W4A16", 1, 1, 1, 8, [10], [10], [scale], [scale]
        )
        self.assertEqual(symmetric.decode("K", 0, 0, 0), Accumulator(1, 1))
        asymmetric = pack_quantized_cache(
            "W4A16", 1, 1, 1, 8, [10], [10], [scale], [scale],
            symmetric=False, k_zero_points=[7], v_zero_points=[7],
        )
        self.assertEqual(asymmetric.decode("V", 0, 0, 0), Accumulator(3, 0))
        fp8 = pack_quantized_cache(
            "FP8_E4M3", 1, 1, 2, 8, [1, 0x38], [1, 0x38], [scale], [scale]
        )
        self.assertEqual(fp8.decode("K", 0, 0, 0), Accumulator(1, -9))
        self.assertEqual(fp8.decode("K", 0, 0, 1), Accumulator(1, 0))

    def test_malformed_values_and_overflow_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite FP16"):
            FP16Activations(1, 1, (0x7C00,))
        with self.assertRaisesRegex(ValueError, "finite FP16"):
            fp16_cache(1, 1, 1, (0x7C00,), (0,))
        with self.assertRaisesRegex(ValueError, "NaN encodings"):
            pack_quantized_cache(
                "FP8_E4M3", 1, 1, 1, 8, [0x7F], [0], [0x3C00], [0x3C00]
            )
        with self.assertRaisesRegex(ValueError, "unsupported attention cache format"):
            AttentionCache("INT8", 1, 1, 1, 0, (0,), (0,))
        query = FP16Activations(1, 1, fp16_words([65504.0]))
        cache = fp16_cache(1, 1, 1, fp16_words([65504.0]), fp16_words([1.0]))
        with self.assertRaisesRegex(ValueError, r"\[-16, 16\]"):
            run_attention(query, cache)
        zero_query = FP16Activations(1, 1, (0,))
        overflowing = pack_quantized_cache(
            "W4A16", 1, 1, 1, 8, [15], [15], [0x7BFF], [0x7BFF]
        )
        with self.assertRaisesRegex(ValueError, "FP16 overflow"):
            run_attention(zero_query, overflowing)
        with self.assertRaisesRegex(ValueError, "device_count cannot exceed"):
            attention_partition_ranges(2, 3)

    def test_independent_oracle_catches_output_defect(self) -> None:
        query, cache = attention_workload("FP16")
        result = run_attention(query, cache, device_count=2, oracle=oracle_attention)
        defective = list(result.outputs)
        defective[0] ^= 1
        with self.assertRaisesRegex(ValueError, "attention oracle mismatch at output 0"):
            check_attention_oracle(query, cache, defective, oracle_attention)


class AttentionPartitionAndMergeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.query, self.cache = attention_workload("FP16")

    def responses(self, count: int = 3):
        responses = []
        for device_id, (start, stop) in enumerate(attention_partition_ranges(self.cache.s, count)):
            request = make_attention_partial_request(
                device_id, self.query, self.cache.slice_positions(start, stop), start, stop
            )
            responses.append(FunctionalAttentionDevice(device_id).execute(request))
        return responses

    def test_position_partitions_are_balanced_nonempty_and_complete(self) -> None:
        self.assertEqual(attention_partition_ranges(5, 2), ((0, 3), (3, 5)))
        self.assertEqual(attention_partition_ranges(5, 3), ((0, 2), (2, 4), (4, 5)))
        for s in range(1, 8):
            for count in range(1, s + 1):
                with self.subTest(s=s, count=count):
                    ranges = attention_partition_ranges(s, count)
                    self.assertEqual(ranges[0][0], 0)
                    self.assertEqual(ranges[-1][1], s)
                    self.assertEqual([stop for _, stop in ranges[:-1]], [start for start, _ in ranges[1:]])
                    widths = [stop - start for start, stop in ranges]
                    self.assertTrue(all(widths))
                    self.assertLessEqual(max(widths) - min(widths), 1)

    def test_partition_defect_is_rejected(self) -> None:
        responses = self.responses()
        responses[1] = replace(responses[1], position_start=0)
        with self.assertRaisesRegex(ValueError, "partition coverage mismatch"):
            merge_attention(responses, h=2, s=5, d=4, device_count=3)

    def test_synchronization_and_head_order_defects_are_rejected(self) -> None:
        responses = self.responses()
        for defective in ([responses[0]], [responses[0], responses[0], responses[2]], [responses[1], responses[0], responses[2]]):
            with self.subTest(defect=[response.device_id for response in defective]):
                with self.assertRaisesRegex(ValueError, "synchronization mismatch"):
                    merge_attention(defective, h=2, s=5, d=4, device_count=3)
        wrong_heads = replace(responses[0], partials=tuple(reversed(responses[0].partials)))
        with self.assertRaisesRegex(ValueError, "head order"):
            merge_attention([wrong_heads, *responses[1:]], h=2, s=5, d=4, device_count=3)

    def test_softmax_state_defects_are_rejected(self) -> None:
        responses = self.responses()
        partial = responses[0].partials[0]
        for name, defective in (
            ("reference", replace(partial, softmax_reference=1)),
            ("negative denominator", replace(partial, denominator=Accumulator(-1, 0))),
            ("noncanonical denominator", replace(partial, denominator=Accumulator(2, 1))),
        ):
            with self.subTest(defect=name):
                changed = replace(responses[0], partials=(defective, *responses[0].partials[1:]))
                with self.assertRaisesRegex(ValueError, "softmax state mismatch"):
                    merge_attention([changed, *responses[1:]], h=2, s=5, d=4, device_count=3)

    def test_wrong_merge_is_caught_by_oracle(self) -> None:
        responses = self.responses(2)
        partial = responses[0].partials[0]
        numerator = list(partial.numerator)
        numerator[0] = Accumulator(1, 0)
        changed_partial = replace(partial, numerator=tuple(numerator))
        responses[0] = replace(responses[0], partials=(changed_partial, *responses[0].partials[1:]))
        outputs = merge_attention(responses, h=2, s=5, d=4, device_count=2)
        with self.assertRaisesRegex(ValueError, "attention oracle mismatch"):
            check_attention_oracle(self.query, self.cache, outputs, oracle_attention)


class AttentionScheduleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.query = FP16Activations(1, 1, fp16_words([0.0]))
        self.cache = fp16_cache(1, 2, 1, fp16_words([0.0, 1.0]), fp16_words([1.0, 3.0]))
        self.arithmetic = AttentionArithmeticModel(4, 4, 4, 2, 4, 2)
        self.interconnect = InterconnectModel(100000, 0, 0, 0)

    def test_hand_derived_arithmetic_and_overlap_schedule(self) -> None:
        single = run_attention(
            self.query, self.cache, arithmetic=self.arithmetic, interconnect=self.interconnect,
            oracle=oracle_attention,
        )
        report = single.as_dict()["arithmetic"]
        self.assertEqual(report["operation_totals"], {
            "k_cache_decodes": 2,
            "fp16_query_handling": 2,
            "score_dot_terms": 2,
            "softmax_terms": 2,
            "v_cache_decodes": 2,
            "weighted_value_terms": 2,
            "local_exact_reduction_terms": 4,
        })
        device = report["devices"][0]
        self.assertEqual(device["score_frontend_cycles"], 1)
        self.assertEqual(device["softmax_cycles"], 1)
        self.assertEqual(device["value_frontend_cycles"], 1)
        self.assertEqual(device["local_reduction_cycles"], 2)
        self.assertEqual(device["arithmetic_cycles"], 5)
        self.assertEqual(report["collective_arithmetic"]["operations"], 2)
        self.assertEqual(report["schedule_cycles"], 8)

        dual = run_attention(
            self.query, self.cache, device_count=2, arithmetic=self.arithmetic,
            interconnect=self.interconnect, oracle=oracle_attention,
        )
        self.assertEqual(attention_event(dual, "device_arithmetic", 0)["start_cycle"], 1)
        self.assertEqual(attention_event(dual, "device_arithmetic", 0)["end_cycle"], 5)
        self.assertEqual(attention_event(dual, "device_arithmetic", 1)["start_cycle"], 2)
        self.assertEqual(attention_event(dual, "device_arithmetic", 1)["end_cycle"], 6)
        self.assertEqual(attention_event(dual, "response", 0)["start_cycle"], 5)
        self.assertEqual(attention_event(dual, "response", 1)["start_cycle"], 6)
        self.assertEqual(dual.as_dict()["arithmetic"]["collective_arithmetic"]["operations"], 4)
        self.assertEqual(dual.as_dict()["arithmetic"]["schedule_cycles"], 9)
        self.assertEqual(dual.outputs, single.outputs)

    def test_actual_wire_bytes_and_legacy_cycles(self) -> None:
        result = run_attention(self.query, self.cache, device_count=2, interconnect=INTERCONNECT)
        report = result.as_dict()
        cycle = 0
        for sequence, event in enumerate(report["link_trace"]):
            self.assertEqual(event["sequence"], sequence)
            self.assertEqual(event["start_cycle"], cycle)
            self.assertEqual(event["cycles"], 7 + ceil(event["bytes"] / 16))
            cycle = event["end_cycle"]
        self.assertEqual(report["interconnect"]["transfer_cycles"], cycle)
        self.assertEqual(report["interconnect"]["total_bytes"], sum(event["bytes"] for event in report["link_trace"]))
        self.assertEqual(report["interconnect"]["schedule_cycles"], cycle + report["collective"]["event"]["cycles"])

    def test_arithmetic_rates_and_overlap_are_monotonic_without_output_changes(self) -> None:
        baseline_result = run_attention(
            self.query, self.cache, device_count=2, arithmetic=self.arithmetic, interconnect=self.interconnect
        )
        baseline = baseline_result.as_dict()["arithmetic"]["schedule_cycles"]
        for field in (
            "cache_decodes_per_cycle", "fp16_queries_per_cycle", "dot_terms_per_cycle",
            "softmax_terms_per_cycle", "weighted_value_terms_per_cycle", "exact_reduction_terms_per_cycle",
        ):
            with self.subTest(field=field):
                slower = run_attention(
                    self.query, self.cache, device_count=2,
                    arithmetic=replace(self.arithmetic, **{field: 1}), interconnect=self.interconnect,
                )
                faster = run_attention(
                    self.query, self.cache, device_count=2,
                    arithmetic=replace(self.arithmetic, **{field: 1000}), interconnect=self.interconnect,
                )
                self.assertGreaterEqual(slower.as_dict()["arithmetic"]["schedule_cycles"], baseline)
                self.assertLessEqual(faster.as_dict()["arithmetic"]["schedule_cycles"], baseline)
                self.assertEqual(slower.outputs, baseline_result.outputs)
                self.assertEqual(faster.outputs, baseline_result.outputs)
        serial = run_attention(
            self.query, self.cache, device_count=2,
            arithmetic=replace(self.arithmetic, overlap_transport=False), interconnect=self.interconnect,
        )
        self.assertGreaterEqual(serial.as_dict()["arithmetic"]["schedule_cycles"], baseline)
        self.assertEqual(attention_event(serial, "request", 1)["start_cycle"], 6)

    def test_invalid_arithmetic_model_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AttentionArithmeticModel(softmax_terms_per_cycle=0)
        with self.assertRaisesRegex(ValueError, "Boolean"):
            AttentionArithmeticModel(overlap_transport=1)


class AttentionRunnerTests(unittest.TestCase):
    def test_report_is_deterministic_current_and_defects_are_rejected(self) -> None:
        first = build_attention_report()
        second = build_attention_report()
        self.assertEqual(first, second)
        validate_attention_report(first)
        self.assertEqual(set(first["cases"]), {"FP16", "W4A16", "W4A16_ASYMMETRIC", "FP8_E4M3"})
        self.assertEqual(first["coverage"]["device_counts"], [1, 2, 3, 4, 5])
        expected = json.dumps(first, indent=2, sort_keys=True) + "\n"
        self.assertEqual((DIRECTORY / "attention_results.json").read_text(), expected)
        wrong_output = copy.deepcopy(first)
        wrong_output["cases"]["FP16"]["two_device"]["outputs"][0] ^= 1
        with self.assertRaisesRegex(ValueError, "output mismatch"):
            validate_attention_report(wrong_output)
        wrong_schedule = copy.deepcopy(first)
        wrong_schedule["cases"]["FP16"]["one_device"]["arithmetic"]["schedule_trace"][0]["end_cycle"] += 1
        with self.assertRaisesRegex(ValueError, "schedule interval mismatch"):
            validate_attention_report(wrong_schedule)
        missing_format = copy.deepcopy(first)
        del missing_format["cases"]["FP8_E4M3"]
        with self.assertRaisesRegex(ValueError, "format coverage mismatch"):
            validate_attention_report(missing_format)


@unittest.skipUnless(QEMU and platform.machine() == "x86_64", "QEMU user-mode integration requires qemu-x86_64 on x86-64")
class AttentionQemuHostIntegrationTests(unittest.TestCase):
    def run_qemu_attention(self, cache_format: str, symmetric: bool, device_count: int) -> None:
        query, cache = attention_workload(cache_format, symmetric=symmetric)
        request = make_attention_host_request(
            query, cache, device_count=device_count, interconnect=INTERCONNECT, verify_oracle=True
        )
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory(prefix="a0-attention-qemu-") as temporary:
            socket_path = Path(temporary) / "device.sock"
            request_path = Path(temporary) / "request.json"
            request_path.write_text(json.dumps(request))
            server = subprocess.Popen(
                [sys.executable, str(DIRECTORY / "qemu_host.py"), "serve", "--socket", str(socket_path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment,
            )
            try:
                deadline = time.monotonic() + 10
                while not socket_path.exists():
                    if server.poll() is not None:
                        _, stderr = server.communicate()
                        self.fail(f"attention server exited before accepting the host: {stderr}")
                    if time.monotonic() >= deadline:
                        self.fail("timed out waiting for the attention socket")
                    time.sleep(0.01)
                completed = subprocess.run(
                    [QEMU, sys.executable, str(DIRECTORY / "qemu_host.py"), "client",
                     "--socket", str(socket_path), "--request", str(request_path)],
                    capture_output=True, text=True, timeout=30, env=environment,
                )
                server_stdout, server_stderr = server.communicate(timeout=10)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(server.returncode, 0, server_stdout + server_stderr)
                observed = json.loads(completed.stdout)
                expected = run_attention(
                    query, cache, device_count=device_count, interconnect=INTERCONNECT,
                    oracle=oracle_attention,
                ).as_dict()
                self.assertEqual(observed, json.loads(json.dumps(expected)))
            finally:
                if server.poll() is None:
                    server.terminate()
                    server.communicate(timeout=10)

    def test_qemu_attention_formats_and_device_counts(self) -> None:
        for name, cache_format, symmetric in (
            ("FP16", "FP16", True),
            ("W4A16", "W4A16", True),
            ("W4A16 asymmetric", "W4A16", False),
            ("FP8", "FP8_E4M3", True),
        ):
            for count in (1, 2, 3):
                with self.subTest(format=name, device_count=count):
                    self.run_qemu_attention(cache_format, symmetric, count)


if __name__ == "__main__":
    unittest.main()
