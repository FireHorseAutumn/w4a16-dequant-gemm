from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

from multichip import ArithmeticModel, FP16Activations, InterconnectModel, pack_mxfp4, run_gemm
from multichip_oracle import oracle_gemm
from run_arithmetic import build_arithmetic_report
from run_multichip import INTERCONNECT, example_workload
from test_multichip import fp16_words


DIRECTORY = Path(__file__).resolve().parent


def event(result, phase: str, device_id: int | None = None):
    events = [
        value for value in result.as_dict()["arithmetic"]["schedule_trace"]
        if value["phase"] == phase and (device_id is None or value.get("device_id") == device_id)
    ]
    if len(events) != 1:
        raise AssertionError(f"expected one {phase} event, got {events}")
    return events[0]


class ArithmeticScheduleTests(unittest.TestCase):
    def test_hand_derived_single_device_operations_and_schedule(self) -> None:
        activations = FP16Activations(1, 32, fp16_words([1.0] * 32))
        weights = pack_mxfp4(1, 32, [2] * 32, [127])
        arithmetic = ArithmeticModel(
            mxfp4_decodes_per_cycle=4,
            fp16_activations_per_cycle=8,
            dot_product_terms_per_cycle=16,
            exact_reduction_terms_per_cycle=5,
        )
        interconnect = InterconnectModel(
            link_bytes_per_cycle=100000,
            link_latency_cycles=0,
            reduction_base_cycles=0,
            reduction_cycles_per_output=0,
        )
        result = run_gemm(
            activations,
            weights,
            arithmetic=arithmetic,
            interconnect=interconnect,
            oracle=oracle_gemm,
        )
        report = result.as_dict()["arithmetic"]
        device = report["devices"][0]
        self.assertEqual(device["operations"], {
            "mxfp4_decodes": 32,
            "fp16_activation_handling": 32,
            "dot_product_terms": 32,
            "local_exact_reduction_terms": 32,
        })
        self.assertEqual(device["decode_cycles"], 8)
        self.assertEqual(device["activation_cycles"], 4)
        self.assertEqual(device["dot_cycles"], 2)
        self.assertEqual(device["frontend_cycles"], 8)
        self.assertEqual(device["local_reduction_cycles"], 7)
        self.assertEqual(device["arithmetic_cycles"], 15)
        self.assertEqual(event(result, "request", 0)["end_cycle"], 1)
        self.assertEqual(event(result, "device_arithmetic", 0)["start_cycle"], 1)
        self.assertEqual(event(result, "device_arithmetic", 0)["end_cycle"], 16)
        self.assertEqual(event(result, "response", 0)["start_cycle"], 16)
        self.assertEqual(report["collective_arithmetic"]["operations"], 1)
        self.assertEqual(report["collective_arithmetic"]["cycles"], 1)
        self.assertEqual(report["schedule_cycles"], 18)
        self.assertEqual(result.as_dict()["interconnect"]["schedule_cycles"], 2)

    def test_two_devices_overlap_requests_and_compute(self) -> None:
        activations = FP16Activations(1, 64, fp16_words([1.0] * 64))
        weights = pack_mxfp4(1, 64, [2] * 64, [127, 127])
        arithmetic = ArithmeticModel(
            mxfp4_decodes_per_cycle=4,
            fp16_activations_per_cycle=8,
            dot_product_terms_per_cycle=16,
            exact_reduction_terms_per_cycle=5,
        )
        interconnect = InterconnectModel(100000, 0, 0, 0)
        result = run_gemm(
            activations,
            weights,
            device_count=2,
            arithmetic=arithmetic,
            interconnect=interconnect,
            oracle=oracle_gemm,
        )
        self.assertEqual(event(result, "device_arithmetic", 0)["start_cycle"], 1)
        self.assertEqual(event(result, "device_arithmetic", 1)["start_cycle"], 2)
        self.assertEqual(event(result, "device_arithmetic", 0)["end_cycle"], 16)
        self.assertEqual(event(result, "device_arithmetic", 1)["end_cycle"], 17)
        self.assertEqual(event(result, "response", 0)["start_cycle"], 16)
        self.assertEqual(event(result, "response", 1)["start_cycle"], 17)
        self.assertEqual(result.as_dict()["arithmetic"]["collective_arithmetic"]["operations"], 2)
        self.assertEqual(result.as_dict()["arithmetic"]["schedule_cycles"], 19)

        serial = run_gemm(
            activations,
            weights,
            device_count=2,
            arithmetic=replace(arithmetic, overlap_transport=False),
            interconnect=interconnect,
        )
        self.assertEqual(event(serial, "request", 1)["start_cycle"], 17)
        self.assertGreaterEqual(serial.as_dict()["arithmetic"]["schedule_cycles"], 19)
        self.assertEqual(serial.outputs, result.outputs)

    def test_all_supported_counts_preserve_outputs_and_operation_totals(self) -> None:
        activations, weights = example_workload(k=160)
        expected = None
        for device_count in range(1, 6):
            with self.subTest(device_count=device_count):
                result = run_gemm(
                    activations,
                    weights,
                    device_count=device_count,
                    arithmetic=ArithmeticModel(),
                    oracle=oracle_gemm,
                )
                if expected is None:
                    expected = result.outputs
                self.assertEqual(result.outputs, expected)
                totals = result.as_dict()["arithmetic"]["operation_totals"]
                self.assertEqual(totals["mxfp4_decodes"], 2 * 3 * 160)
                self.assertEqual(totals["fp16_activation_handling"], 2 * 3 * 160)
                self.assertEqual(totals["dot_product_terms"], 2 * 3 * 160)
                self.assertEqual(len(result.as_dict()["arithmetic"]["devices"]), device_count)

    def test_rate_and_transport_sensitivity_is_monotonic(self) -> None:
        activations, weights = example_workload(k=160)
        arithmetic = ArithmeticModel()
        baseline = run_gemm(
            activations, weights, device_count=3, arithmetic=arithmetic, interconnect=INTERCONNECT
        ).as_dict()["arithmetic"]["schedule_cycles"]
        for field in (
            "mxfp4_decodes_per_cycle",
            "fp16_activations_per_cycle",
            "dot_product_terms_per_cycle",
            "exact_reduction_terms_per_cycle",
        ):
            with self.subTest(field=field):
                slower = replace(arithmetic, **{field: 1})
                faster = replace(arithmetic, **{field: 1000})
                slow_cycles = run_gemm(
                    activations, weights, device_count=3, arithmetic=slower, interconnect=INTERCONNECT
                ).as_dict()["arithmetic"]["schedule_cycles"]
                fast_cycles = run_gemm(
                    activations, weights, device_count=3, arithmetic=faster, interconnect=INTERCONNECT
                ).as_dict()["arithmetic"]["schedule_cycles"]
                self.assertGreaterEqual(slow_cycles, baseline)
                self.assertLessEqual(fast_cycles, baseline)
        for field in ("pipeline_arithmetic", "overlap_transport"):
            with self.subTest(field=field):
                disabled = run_gemm(
                    activations,
                    weights,
                    device_count=3,
                    arithmetic=replace(arithmetic, **{field: False}),
                    interconnect=INTERCONNECT,
                ).as_dict()["arithmetic"]["schedule_cycles"]
                self.assertGreaterEqual(disabled, baseline)
        slow_link = run_gemm(
            activations,
            weights,
            device_count=3,
            arithmetic=arithmetic,
            interconnect=replace(INTERCONNECT, link_bytes_per_cycle=1),
        ).as_dict()["arithmetic"]["schedule_cycles"]
        self.assertGreaterEqual(slow_link, baseline)

    def test_compute_and_transport_regimes_are_explicit(self) -> None:
        activations, weights = example_workload()
        compute = run_gemm(
            activations,
            weights,
            device_count=1,
            arithmetic=ArithmeticModel(1, 1, 1, 1),
            interconnect=INTERCONNECT,
        ).as_dict()["arithmetic"]
        transport = run_gemm(
            activations,
            weights,
            device_count=3,
            arithmetic=ArithmeticModel(1000, 1000, 1000, 1000),
            interconnect=INTERCONNECT,
        ).as_dict()["arithmetic"]
        self.assertEqual(compute["dominant_resource"], "compute")
        self.assertEqual(transport["dominant_resource"], "transport_and_control")
        self.assertEqual(transport["scope"], "Declared-rate arithmetic and dependency cycles only; these are not hardware timings")

    def test_invalid_arithmetic_rates_are_rejected(self) -> None:
        for field in (
            "mxfp4_decodes_per_cycle",
            "fp16_activations_per_cycle",
            "dot_product_terms_per_cycle",
            "exact_reduction_terms_per_cycle",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ArithmeticModel(**{field: 0})
        with self.assertRaisesRegex(ValueError, "Boolean"):
            ArithmeticModel(overlap_transport=1)


class ArithmeticRunnerTests(unittest.TestCase):
    def test_report_is_deterministic_current_and_has_negative_scaling_regime(self) -> None:
        first = build_arithmetic_report()
        second = build_arithmetic_report()
        self.assertEqual(first, second)
        self.assertTrue(first["output_bits_identical"])
        self.assertEqual(first["coverage"]["device_counts"], [1, 2, 3, 4, 5])
        self.assertIsNotNone(first["k_partition_sweep"]["first_regression_device_count"])
        self.assertEqual(first["k_partition_sweep"]["best_device_count"], 3)
        self.assertTrue(first["k_partition_sweep"]["post_optimum_counts_all_worse"])
        self.assertEqual(first["regimes"]["compute_dominated"]["dominant_resource"], "compute")
        self.assertEqual(first["regimes"]["transport_dominated"]["dominant_resource"], "transport_and_control")
        expected = json.dumps(first, indent=2, sort_keys=True) + "\n"
        self.assertEqual((DIRECTORY / "arithmetic_results.json").read_text(), expected)


if __name__ == "__main__":
    unittest.main()
