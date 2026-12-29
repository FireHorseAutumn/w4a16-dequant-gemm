from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from multichip import ArithmeticModel, InterconnectModel, run_gemm
from multichip_oracle import oracle_gemm
from run_multichip import INTERCONNECT, example_workload


SWEEP_ARITHMETIC = ArithmeticModel(
    mxfp4_decodes_per_cycle=8,
    fp16_activations_per_cycle=8,
    dot_product_terms_per_cycle=4,
    exact_reduction_terms_per_cycle=4,
)
SWEEP_INTERCONNECT = InterconnectModel(
    link_bytes_per_cycle=64,
    link_latency_cycles=16,
    reduction_base_cycles=2,
    reduction_cycles_per_output=1,
)
COMPUTE_ARITHMETIC = ArithmeticModel(1, 1, 1, 1)
TRANSPORT_ARITHMETIC = ArithmeticModel(1000, 1000, 1000, 1000)


def arithmetic_case(device_count: int, arithmetic: ArithmeticModel, interconnect: InterconnectModel, k: int = 160):
    result = run_gemm(
        *example_workload(k=k),
        device_count=device_count,
        arithmetic=arithmetic,
        interconnect=interconnect,
        oracle=oracle_gemm,
    )
    report = result.as_dict()
    return result, {
        "device_count": device_count,
        "partitions": report["partitions"],
        "operation_totals": report["arithmetic"]["operation_totals"],
        "device_arithmetic_cycles": [
            device["arithmetic_cycles"] for device in report["arithmetic"]["devices"]
        ],
        "compute_critical_path_cycles": report["arithmetic"]["compute_critical_path_cycles"],
        "transport_control_cycles": report["arithmetic"]["transport_control_cycles"],
        "dominant_resource": report["arithmetic"]["dominant_resource"],
        "schedule_cycles": report["arithmetic"]["schedule_cycles"],
    }


def build_arithmetic_report() -> dict[str, Any]:
    results = []
    cases = []
    for device_count in range(1, 6):
        result, case = arithmetic_case(device_count, SWEEP_ARITHMETIC, SWEEP_INTERCONNECT)
        results.append(result)
        cases.append(case)
    for index, case in enumerate(cases):
        previous = cases[index - 1]["schedule_cycles"] if index else None
        case["previous_schedule_cycles"] = previous
        case["improvement_from_previous"] = previous - case["schedule_cycles"] if previous is not None else None
    regressions = [case["device_count"] for case in cases[1:] if case["improvement_from_previous"] < 0]
    best = min(cases, key=lambda case: (case["schedule_cycles"], case["device_count"]))
    compute_result, compute_case = arithmetic_case(1, COMPUTE_ARITHMETIC, INTERCONNECT, k=80)
    transport_result, transport_case = arithmetic_case(3, TRANSPORT_ARITHMETIC, INTERCONNECT, k=80)
    compute_case.update(compute_result.as_dict()["arithmetic"])
    transport_case.update(transport_result.as_dict()["arithmetic"])
    if any(result.outputs != results[0].outputs for result in results[1:]):
        raise RuntimeError("arithmetic schedule changed output bits")
    return {
        "schema_version": 1,
        "claim_scope": "Declared-rate arithmetic, transport, and collective dependency cycles. These deterministic model values are not hardware timings.",
        "operation_count_contract": {
            "mxfp4_decodes": "M*N*K_shard per device; every packed E2M1 element is decoded for each output-row use",
            "fp16_activation_handling": "M*N*K_shard per device; the functional dot loop handles one FP16 activation per term",
            "dot_product_terms": "M*N*K_shard per device, including zero-valued terms that still traverse decode and issue",
            "local_exact_reduction_terms": "One canonicalization per output plus max(nonzero_terms-1, 0) exact align/add terms",
            "collective_exact_reduction_terms": "One canonicalization per output plus max(nonzero_partials-1, 0) exact align/add terms",
        },
        "schedule_contract": "Decode, FP16 handling, and dot issue pipeline by taking the maximum throughput term. Local exact reduction follows. Requests serialize in device order. Devices compute independently after their requests, ordered responses share the link after all requests, and collective control plus exact arithmetic follow the final response.",
        "models": {
            "sweep_arithmetic": SWEEP_ARITHMETIC.as_dict(),
            "sweep_interconnect": SWEEP_INTERCONNECT.as_dict(),
            "compute_regime_arithmetic": COMPUTE_ARITHMETIC.as_dict(),
            "transport_regime_arithmetic": TRANSPORT_ARITHMETIC.as_dict(),
            "regime_interconnect": INTERCONNECT.as_dict(),
        },
        "k_partition_sweep": {
            "shape": {"m": 2, "n": 3, "k": 160},
            "cases": cases,
            "best_device_count": best["device_count"],
            "best_schedule_cycles": best["schedule_cycles"],
            "first_regression_device_count": regressions[0] if regressions else None,
            "regression_device_counts": regressions,
            "post_optimum_counts_all_worse": all(
                case["schedule_cycles"] > best["schedule_cycles"]
                for case in cases if case["device_count"] > best["device_count"]
            ),
            "interpretation": "Three devices are optimal under these declarations. Four add overhead without reducing the 64-element critical shard. Five restore balance and improve over four, but still lose to three. Partitioning beyond the optimum therefore does not help, despite the non-monotonic adjacent-step path.",
        },
        "regimes": {
            "compute_dominated": compute_case,
            "transport_dominated": transport_case,
        },
        "output_bits_identical": True,
        "coverage": {
            "device_counts": [1, 2, 3, 4, 5],
            "oracle": "Independent exact-rational GEMM oracle on every case",
            "excluded": "Hardware timing, benchmarks, RTL, power, thermal behavior, and performance claims",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(build_arithmetic_report(), indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(rendered)
        print(f"wrote {args.out}")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
