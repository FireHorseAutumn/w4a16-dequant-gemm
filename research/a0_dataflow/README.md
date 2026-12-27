# A0 Quantized Dataflow Model

CPU-only analytical accounting for quantized ML dataflow. The model compares
two-pass, fused, and partitioned GEMM with monolithic and split attention. It
uses MXFP4 E2M1/E8M0, FP8 E4M3 KV, W4A16, and FP16. No INT8 baseline is used.

## Status

- Exact packed bytes, HBM and local-memory traffic, scratch, partition
  occupancy, local-SRAM residency, and illustrative dependency latency.
- A hypothetical 32-partition tensor array with explicit partial-shard and
  whole-problem residency behavior.
- FP16, W4A16, and FP8 E4M3 cache comparisons, including split-S partial
  traffic and the repository's published equal-payload example.
- Seventeen focused tests, including hand-derived accounting and deliberate
  defect cases. Full project CTest passes 3/3.

All latency values are predictions under declared rates. No hardware was
executed and no hardware performance is claimed.

## Build and test

From the repository root:

```sh
python3 research/a0_dataflow/run_analysis.py \
  --out research/a0_dataflow/results.json
python3 -m unittest discover -s research/a0_dataflow -p 'test_*.py' -v
```

The standard CMake/CTest build also discovers the analytical suite when
Python 3 is available. Repeated report generation is byte-identical.

## Layout

- `model.py`: formats, accounting, dataflow models, latency model, and defect
  checks.
- `run_analysis.py`: deterministic report generator and sensitivity scenarios.
- `test_model.py`: known-answer and negative tests.
- `results.json`: generated analytical output with no timestamps or machine
  measurements.

The two-pass and fused GEMM models differ by exactly `4*N*K` HBM bytes, the
FP16-weight round trip removed by fusion. Split attention charges
`H*ceil(S/256)*(D+2)*4` bytes for partials, with one HBM write and one read.
The README and report define the complete public model scope. Numerical
outputs, RTL, cycles, power, thermal behavior, and hardware timings are outside
that scope.
