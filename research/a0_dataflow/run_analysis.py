from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from model import (
    MXFP4,
    W4A16,
    AttentionShape,
    GemmShape,
    LatencyModel,
    attention_dataflow,
    check_attention_scratch,
    check_fused_elimination,
    fused_gemm,
    partitioned_gemm,
    two_pass_gemm,
)


NOMINAL = LatencyModel()
SCENARIOS = {
    "nominal": NOMINAL,
    "half_hbm_bandwidth": replace(NOMINAL, hbm_bytes_per_ns=NOMINAL.hbm_bytes_per_ns / 2),
    "double_stage_latency": replace(NOMINAL, stage_latency_ns=NOMINAL.stage_latency_ns * 2),
}


def gemm_case(shape: GemmShape, fmt: Any, partitions: int = 32) -> dict[str, Any]:
    two_pass = two_pass_gemm(shape, fmt, NOMINAL)
    fused = fused_gemm(shape, fmt, NOMINAL)
    partitioned = partitioned_gemm(shape, fmt, partitions, NOMINAL)
    check_fused_elimination(shape, two_pass, fused)
    sensitivity = {}
    for name, model in SCENARIOS.items():
        sensitivity[name] = {
            "two_pass_ns": two_pass_gemm(shape, fmt, model)["dependency_latency_ns"],
            "fused_ns": fused_gemm(shape, fmt, model)["dependency_latency_ns"],
            "partitioned_ns": partitioned_gemm(shape, fmt, partitions, model)["dependency_latency_ns"],
        }
    return {
        "shape": shape.as_dict(),
        "format": fmt.name,
        "partitions": partitions,
        "two_pass": two_pass,
        "fused": fused,
        "partitioned": partitioned,
        "latency_sensitivity": sensitivity,
    }


def attention_case(shape: AttentionShape, cache_format: str) -> dict[str, Any]:
    monolithic = attention_dataflow(shape, cache_format, NOMINAL, split=False)
    split = attention_dataflow(shape, cache_format, NOMINAL, split=True)
    check_attention_scratch(shape, split)
    sensitivity = {}
    for name, model in SCENARIOS.items():
        sensitivity[name] = {
            "monolithic_ns": attention_dataflow(shape, cache_format, model, split=False)["dependency_latency_ns"],
            "split_ns": attention_dataflow(shape, cache_format, model, split=True)["dependency_latency_ns"],
        }
    return {
        "shape": shape.as_dict(),
        "cache_format": cache_format,
        "monolithic": monolithic,
        "split": split,
        "latency_sensitivity": sensitivity,
    }


def build_report() -> dict[str, Any]:
    gemm_shapes = [
        GemmShape(1, 4096, 4096),
        GemmShape(8, 4096, 4096),
        GemmShape(1, 1000, 4096),
    ]
    attention_shapes = [AttentionShape(32, 8192, 128), AttentionShape(32, 32768, 128)]
    return {
        "schema_version": 1,
        "analysis_date": "2026-12-27",
        "claim_scope": "Deterministic analytical accounting and illustrative dependency latency. No hardware was executed and no hardware performance is claimed.",
        "numeric_formats": {
            "MXFP4": "E2M1 elements with one E8M0 scale per 32 elements",
            "W4A16": "4-bit affine elements with FP16 scales per group",
            "FP8_E4M3_KV": "E4M3 K/V elements with FP16 scales per 128-element group",
            "FP16": "16-bit activations, outputs, and FP16 KV baseline",
        },
        "accounting_rules": {
            "gemm": "Packed codes and metadata are counted exactly. Two-pass materializes FP16 weights in HBM. Fused and partitioned paths dequantize without an FP16 weight round trip through HBM.",
            "partitioned": "Columns are split as evenly as possible. Activations are broadcast from HBM once and replicated in each local partition. Latency is emitted only when the largest whole-problem partition fits local SRAM.",
            "attention": "K and V are both counted. Split-S uses H*T*(D+2)*4 bytes of FP16 partials with T=ceil(S/256), one HBM write and one HBM read.",
            "latency": "Each stage is the maximum of its HBM, local-memory, and work terms, plus explicit stage and broadcast latencies. These are model predictions under declared rates, not measurements.",
        },
        "model_scenarios": {name: model.as_dict() for name, model in SCENARIOS.items()},
        "gemm_mxfp4": [gemm_case(shape, MXFP4) for shape in gemm_shapes],
        "gemm_w4a16_comparator": [gemm_case(shape, W4A16) for shape in gemm_shapes[:2]],
        "attention_fp8_e4m3": [attention_case(shape, "FP8_E4M3") for shape in attention_shapes],
        "attention_w4a16_comparator": [attention_case(shape, "W4A16") for shape in attention_shapes],
        "attention_fp16_baseline": [attention_case(shape, "FP16") for shape in attention_shapes],
        "coverage": {
            "gemm_shapes": [shape.as_dict() for shape in gemm_shapes],
            "attention_shapes": [shape.as_dict() for shape in attention_shapes],
            "partitions": 32,
            "attention_tile_size": 256,
            "excluded": "Numerical outputs, RTL, cycles, power, thermal behavior, measured latency, and claims about Etched hardware",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = build_report()
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(rendered)
        print(f"wrote {args.out}")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
