from __future__ import annotations

import copy
import json
import unittest
from dataclasses import replace

from model import (
    MXFP4,
    W4A16,
    AttentionShape,
    GemmShape,
    LatencyModel,
    PackedFormat,
    attention_dataflow,
    cache_components,
    check_attention_scratch,
    check_fused_elimination,
    fused_gemm,
    packed_weight_components,
    partitioned_gemm,
    split_attention_scratch_bytes,
    two_pass_gemm,
)
from run_analysis import build_report


class PackedAccountingTests(unittest.TestCase):
    def test_w4_hand_example(self) -> None:
        shape = GemmShape(1, 2, 16)
        fmt = PackedFormat("W4A16-test", 8, 2, "4-bit affine", "FP16")
        symmetric = packed_weight_components(shape, fmt)
        self.assertEqual(symmetric["codes_bytes"], 16)
        self.assertEqual(symmetric["scales_bytes"], 8)
        self.assertEqual(symmetric["total_bytes"], 24)
        asymmetric = packed_weight_components(shape, fmt, asymmetric=True)
        self.assertEqual(asymmetric["zero_points_bytes"], 8)
        self.assertEqual(asymmetric["total_bytes"], 32)

    def test_mxfp4_hand_example(self) -> None:
        packed = packed_weight_components(GemmShape(1, 2, 16), MXFP4)
        self.assertEqual(packed["codes_bytes"], 16)
        self.assertEqual(packed["scales_bytes"], 2)
        self.assertEqual(packed["total_bytes"], 18)

    def test_real_shape_mxfp4_and_w4_metadata(self) -> None:
        shape = GemmShape(1, 4096, 4096)
        mx = packed_weight_components(shape, MXFP4)
        w4 = packed_weight_components(shape, W4A16)
        self.assertEqual(mx["codes_bytes"], 8_388_608)
        self.assertEqual(mx["scales_bytes"], 524_288)
        self.assertEqual(mx["total_bytes"], 8_912_896)
        self.assertEqual(w4["scales_bytes"], 262_144)
        self.assertEqual(w4["total_bytes"], 8_650_752)

    def test_fused_removes_exact_weight_round_trip(self) -> None:
        shape = GemmShape(2, 8, 16)
        model = LatencyModel()
        two_pass = two_pass_gemm(shape, W4A16, model)
        fused = fused_gemm(shape, W4A16, model)
        self.assertEqual(two_pass["traffic"]["hbm_total_bytes"], 688)
        self.assertEqual(fused["traffic"]["hbm_total_bytes"], 176)
        check_fused_elimination(shape, two_pass, fused)

    def test_deliberate_accounting_defect_fails(self) -> None:
        shape = GemmShape(2, 8, 16)
        model = LatencyModel()
        two_pass = two_pass_gemm(shape, W4A16, model)
        fused = fused_gemm(shape, W4A16, model)
        fused["traffic"]["hbm_read_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "weight round trip mismatch"):
            check_fused_elimination(shape, two_pass, fused)


class PartitionTests(unittest.TestCase):
    def test_imbalance_and_exact_shard_accounting(self) -> None:
        report = partitioned_gemm(GemmShape(1, 10, 16), W4A16, 4, LatencyModel())
        self.assertEqual(report["columns_per_partition"], [3, 3, 3, 1])
        self.assertAlmostEqual(report["padded_occupancy"], 10 / 12)
        self.assertEqual(report["active_partition_fraction"], 1.0)
        self.assertEqual(report["packed_weights"]["total_bytes"], 100)
        self.assertEqual(report["scratch_bytes_per_partition_max"], 68)

    def test_empty_partitions_are_explicit(self) -> None:
        report = partitioned_gemm(GemmShape(1, 2, 16), W4A16, 16, LatencyModel())
        self.assertEqual(report["active_partition_fraction"], 2 / 16)
        self.assertEqual(report["padded_occupancy"], 2 / 16)
        self.assertEqual(report["columns_per_partition"].count(0), 14)

    def test_broadcast_changes_hbm_activation_traffic(self) -> None:
        shape = GemmShape(8, 4096, 4096)
        model = LatencyModel()
        broadcast = partitioned_gemm(shape, MXFP4, 32, model, broadcast_activations=True)
        repeated = partitioned_gemm(shape, MXFP4, 32, model, broadcast_activations=False)
        self.assertEqual(broadcast["traffic"]["hbm_read_bytes"], 8_912_896 + 65_536)
        self.assertEqual(repeated["traffic"]["hbm_read_bytes"], 8_912_896 + 32 * 65_536)

    def test_residency_failure_suppresses_latency_claim(self) -> None:
        report = partitioned_gemm(GemmShape(1024, 4096, 4096), MXFP4, 32, LatencyModel())
        self.assertFalse(report["latency_model_valid"])
        self.assertIsNone(report["dependency_latency_ns"])

    def test_latency_sensitivity_is_monotonic(self) -> None:
        shape = GemmShape(8, 4096, 4096)
        nominal = LatencyModel()
        slow = replace(nominal, hbm_bytes_per_ns=nominal.hbm_bytes_per_ns / 2)
        self.assertGreater(two_pass_gemm(shape, MXFP4, slow)["dependency_latency_ns"], two_pass_gemm(shape, MXFP4, nominal)["dependency_latency_ns"])
        high_latency = replace(nominal, stage_latency_ns=2 * nominal.stage_latency_ns)
        self.assertGreater(fused_gemm(shape, MXFP4, high_latency)["dependency_latency_ns"], fused_gemm(shape, MXFP4, nominal)["dependency_latency_ns"])


class AttentionAccountingTests(unittest.TestCase):
    def test_equal_payload_reference_bytes(self) -> None:
        fp16 = cache_components(AttentionShape(32, 8192, 128), "FP16")
        w4 = cache_components(AttentionShape(32, 32768, 128), "W4A16")
        self.assertEqual(fp16["total_bytes"], 134_217_728)
        self.assertEqual(w4["codes_bytes"], 134_217_728)
        self.assertEqual(w4["scales_bytes"], 4_194_304)
        self.assertEqual(w4["total_bytes"], 138_412_032)

    def test_split_attention_reference_scratch(self) -> None:
        fp16_shape = AttentionShape(32, 8192, 128)
        w4_shape = AttentionShape(32, 32768, 128)
        self.assertEqual(split_attention_scratch_bytes(fp16_shape), 532_480)
        self.assertEqual(split_attention_scratch_bytes(w4_shape), 2_129_920)
        report = attention_dataflow(w4_shape, "W4A16", LatencyModel(), split=True)
        check_attention_scratch(w4_shape, report)
        self.assertEqual(report["traffic"]["hbm_read_bytes"], 138_412_032 + 8_192 + 2_129_920)
        self.assertEqual(report["traffic"]["hbm_write_bytes"], 8_192 + 2_129_920)

    def test_fp8_e4m3_hand_example(self) -> None:
        shape = AttentionShape(1, 1, 128)
        fp8 = cache_components(shape, "FP8_E4M3")
        w4 = cache_components(shape, "W4A16")
        fp16 = cache_components(shape, "FP16")
        self.assertEqual(fp8["codes_bytes"], 256)
        self.assertEqual(fp8["scales_bytes"], 4)
        self.assertEqual(fp8["total_bytes"], 260)
        self.assertEqual(w4["total_bytes"], 132)
        self.assertEqual(fp16["total_bytes"], 512)

    def test_long_monolithic_residency_limit_is_visible(self) -> None:
        report = attention_dataflow(AttentionShape(32, 32768, 128), "FP8_E4M3", LatencyModel(), split=False)
        self.assertFalse(report["latency_model_valid"])
        self.assertIsNone(report["dependency_latency_ns"])

    def test_deliberate_scratch_defect_fails(self) -> None:
        shape = AttentionShape(32, 8192, 128)
        report = attention_dataflow(shape, "FP8_E4M3", LatencyModel(), split=True)
        report["scratch_bytes"] += 4
        with self.assertRaisesRegex(ValueError, "attention scratch mismatch"):
            check_attention_scratch(shape, report)


class RunnerTests(unittest.TestCase):
    def test_report_is_deterministic_and_contains_reference_values(self) -> None:
        first = build_report()
        second = build_report()
        self.assertEqual(first, second)
        self.assertEqual(first["gemm_mxfp4"][0]["fused"]["packed_weights"]["total_bytes"], 8_912_896)
        self.assertEqual(first["attention_w4a16_comparator"][1]["split"]["cache_format"]["total_bytes"], 138_412_032)
        self.assertEqual(first["attention_fp16_baseline"][0]["split"]["scratch_bytes"], 532_480)
        self.assertNotIn("INT8", json.dumps(first))

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GemmShape(0, 8, 16)
        with self.assertRaises(ValueError):
            AttentionShape(1, -1, 128)
        with self.assertRaises(ValueError):
            cache_components(AttentionShape(1, 1, 128), "INT8")
        with self.assertRaises(ValueError):
            packed_weight_components(GemmShape(1, 2, 16), PackedFormat("bad", 7, 2, "x", "y"))


if __name__ == "__main__":
    unittest.main()
