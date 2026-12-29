from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

from attention import (
    EXP_COEFFICIENTS,
    EXP_DEGREE,
    EXP_FRACTIONAL_BITS,
    LN2_FIXED,
    LN2_FRACTIONAL_BITS,
    MAX_ABS_SCORE,
    SCORE_FRACTIONAL_BITS,
    AttentionArithmeticModel,
    FP16Activations,
    InterconnectModel,
    fp16_cache,
    pack_quantized_cache,
    run_attention,
)
from attention_oracle import oracle_attention
from run_multichip import INTERCONNECT


ATTENTION_ARITHMETIC = AttentionArithmeticModel()


def _fp16(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", value))[0]


def attention_workload(
    cache_format: str,
    *,
    symmetric: bool = True,
    h: int = 2,
    s: int = 5,
    d: int = 4,
):
    query = FP16Activations(h, d, tuple(_fp16((index % 5 - 2) * 0.25) for index in range(h * d)))
    elements = h * s * d
    if cache_format == "FP16":
        keys = tuple(_fp16((index % 7 - 3) * 0.125) for index in range(elements))
        values = tuple(_fp16((index % 5 - 2) * 0.25) for index in range(elements))
        return query, fp16_cache(h, s, d, keys, values)
    codes = tuple((index * 3 + 2) % 16 for index in range(elements))
    scales = tuple(_fp16(0.0625) for _ in range(h * s * ((d + 7) // 8)))
    if cache_format == "FP8_E4M3":
        codes = tuple((index * 5 + 1) % 128 for index in range(elements))
        return query, pack_quantized_cache(
            cache_format, h, s, d, 8, codes, codes[::-1], scales, scales
        )
    groups = (d + 7) // 8
    if symmetric:
        return query, pack_quantized_cache(
            cache_format, h, s, d, 8, codes, codes[::-1], scales, scales
        )
    k_zeros = tuple(7 + index % 3 for index in range(h * s * groups))
    v_zeros = tuple(6 + index % 4 for index in range(h * s * groups))
    return query, pack_quantized_cache(
        cache_format, h, s, d, 8, codes, codes[::-1], scales, scales,
        symmetric=False, k_zero_points=k_zeros, v_zero_points=v_zeros,
    )


def _summary(result) -> dict[str, Any]:
    report = result.as_dict()
    return {
        "device_count": result.device_count,
        "outputs": report["outputs"],
        "partitions": report["partitions"],
        "total_bytes": report["interconnect"]["total_bytes"],
        "transport_control_cycles": report["interconnect"]["schedule_cycles"],
        "arithmetic_schedule_cycles": report["arithmetic"]["schedule_cycles"],
    }


def validate_attention_report(report: dict[str, Any]) -> None:
    required = {"FP16", "W4A16", "W4A16_ASYMMETRIC", "FP8_E4M3"}
    if set(report["cases"]) != required:
        raise ValueError("attention report format coverage mismatch")
    if not report.get("output_bits_identical"):
        raise ValueError("attention report output-equivalence flag is false")
    for name, case in report["cases"].items():
        results = [case["one_device"], case["two_device"], case["three_device"], *case["arbitrary_counts"]]
        counts = [1, 2, 3] + [value["device_count"] for value in case["arbitrary_counts"]]
        if counts != [1, 2, 3, 4, 5]:
            raise ValueError(f"attention report device coverage mismatch for {name}")
        expected = results[0]["outputs"]
        if any(value["outputs"] != expected for value in results[1:]):
            raise ValueError(f"attention report output mismatch for {name}")
        if case.get("oracle_verified_counts") != [1, 2, 3, 4, 5]:
            raise ValueError(f"attention report oracle coverage mismatch for {name}")
        for value in results[:3]:
            arithmetic = value["arithmetic"]
            events = arithmetic["schedule_trace"]
            if [event["sequence"] for event in events] != list(range(len(events))):
                raise ValueError(f"attention report schedule sequence mismatch for {name}")
            for event in events:
                if event["end_cycle"] != event["start_cycle"] + event["cycles"]:
                    raise ValueError(f"attention report schedule interval mismatch for {name}")
            if arithmetic["schedule_cycles"] != events[-1]["end_cycle"]:
                raise ValueError(f"attention report schedule total mismatch for {name}")


def build_attention_report() -> dict[str, Any]:
    specifications = (
        ("FP16", "FP16", True),
        ("W4A16", "W4A16", True),
        ("W4A16_ASYMMETRIC", "W4A16", False),
        ("FP8_E4M3", "FP8_E4M3", True),
    )
    cases = {}
    for name, cache_format, symmetric in specifications:
        query, cache = attention_workload(cache_format, symmetric=symmetric)
        results = [
            run_attention(
                query,
                cache,
                device_count=count,
                interconnect=INTERCONNECT,
                arithmetic=ATTENTION_ARITHMETIC,
                oracle=oracle_attention,
            )
            for count in range(1, 6)
        ]
        if any(result.outputs != results[0].outputs for result in results[1:]):
            raise RuntimeError(f"attention output bits differ across device counts for {name}")
        cases[name] = {
            "cache_format": cache_format,
            "symmetric": symmetric,
            "shape": {"h": cache.h, "s": cache.s, "d": cache.d},
            "one_device": results[0].as_dict(),
            "two_device": results[1].as_dict(),
            "three_device": results[2].as_dict(),
            "arbitrary_counts": [_summary(result) for result in results[3:]],
            "oracle_verified_counts": [1, 2, 3, 4, 5],
            "output_bits_identical": True,
        }
    report = {
        "schema_version": 1,
        "claim_scope": "Functional numerical split attention with explicit fixed-point softmax, exact partial merges, format-specific FP16-rounded decode, and deterministic declared-rate schedules. No hardware timing is claimed.",
        "partition_contract": "Split S into nonempty contiguous position shards by quotient/remainder. Every device handles every head for its positions. Support any positive device_count <= S and merge in ascending device order.",
        "softmax_contract": {
            "score_fractional_bits": SCORE_FRACTIONAL_BITS,
            "maximum_absolute_score": MAX_ABS_SCORE,
            "ln2_fractional_bits": LN2_FRACTIONAL_BITS,
            "ln2_fixed": LN2_FIXED,
            "exp_fractional_bits": EXP_FRACTIONAL_BITS,
            "exp_degree": EXP_DEGREE,
            "exp_coefficients_q48": list(EXP_COEFFICIENTS),
            "rounding": "Round-to-nearest, ties-to-even for score quantization and every Q48 Horner multiply. Exact dyadic sums feed one final FP16 quotient rounding.",
            "partial_layout": "Per head and device: [softmax_reference=0, exact denominator, exact numerator[D], quantized_score_min, quantized_score_max].",
            "merge": "With one fixed reference, global L is the exact sum of device denominators and global A[d] is the exact sum of device numerators. Output is FP16(A[d]/L).",
        },
        "cache_contracts": {
            "FP16": "Finite FP16 K and V words decode exactly without scale metadata.",
            "W4A16": "Eight 4-bit codes per 32-bit word, low nibble first. FP16 scales partition D into 8-element groups in this report. Symmetric uses q-8; asymmetric uses a packed 4-bit zero point per group. Scale-product decode rounds once to FP16.",
            "FP8_E4M3": "One E4M3 byte per element and FP16 scales per group. Finite normal and subnormal codes decode exactly, the scale product rounds once to FP16, and NaN encodings 0x7F/0xFF are rejected.",
        },
        "arithmetic_model": ATTENTION_ARITHMETIC.as_dict(),
        "interconnect_model": INTERCONNECT.as_dict(),
        "cases": cases,
        "output_bits_identical": True,
        "coverage": {
            "device_counts": [1, 2, 3, 4, 5],
            "formats": ["FP16", "W4A16 symmetric", "W4A16 asymmetric", "FP8_E4M3"],
            "oracle": "Independent standard-library FP16 decoding, exact rational scores and outputs, and high-precision Decimal exponential evaluation. No device arithmetic routine is called.",
            "excluded": "INT8, GPU execution, RTL, hardware timing, power, and performance claims",
        },
    }
    validate_attention_report(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(build_attention_report(), indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(rendered)
        print(f"wrote {args.out}")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
