# A0 Quantized Dataflow and Multi-Chip Models

CPU-only analytical accounting and functional simulation for quantized ML
dataflow. The analytical model compares two-pass, fused, and partitioned GEMM
with monolithic and split attention. The functional model executes MXFP4 GEMM
on one or more simulated devices, up to the number of 32-element MXFP4 blocks.
Numeric formats are MXFP4 E2M1/E8M0, FP8 E4M3 KV, W4A16, and FP16. No INT8
baseline is used.

## Status

- Exact packed bytes, HBM and local-memory traffic, scratch, partition
  occupancy, local-SRAM residency, and illustrative dependency latency.
- A hypothetical 32-partition tensor array with explicit partial-shard and
  whole-problem residency behavior.
- FP16, W4A16, and FP8 E4M3 cache comparisons, including split-S partial
  traffic and the repository's published equal-payload example.
- One functional bit-accurate MXFP4 device, an independent exact-rational
  oracle, and QEMU-user host integration over a Unix stream socket.
- Arbitrary supported device counts with deterministic output equivalence,
  balanced nonempty K partitions, exact collective reduction, explicit wire
  traffic, and a declared transport/reduction schedule.
- Thirty-two focused tests pass, including hand-derived accounting, deliberate
  defects, and QEMU host execution for one, two, and three devices. Full project
  CTest passes 3/3.

Analytical latency values are predictions under declared rates. Multi-chip
schedule cycles cover serialized link transfers and collective control only;
they exclude arithmetic execution time. No hardware performance is claimed.

## Build and test

From the repository root:

```sh
python3 research/a0_dataflow/run_analysis.py \
  --out research/a0_dataflow/results.json
python3 research/a0_dataflow/run_multichip.py \
  --out research/a0_dataflow/multichip_results.json
python3 -m unittest discover -s research/a0_dataflow -p 'test_*.py' -v
```

The standard CMake/CTest build discovers both suites when Python 3 is available.
Repeated report generation is byte-identical. The QEMU integration tests require
`qemu-x86_64` on x86-64 and report an explicit skip elsewhere.

## Functional device contract

The device accepts finite FP16 activation bits and MXFP4 weights packed eight
4-bit codes per 32-bit word, low nibble first. Each 32-element group has one
E8M0 scale. Scale `0xFF` and non-finite activations are rejected.

Each dot product uses exact dyadic arithmetic. The output is a canonical signed
512-bit integer coefficient and signed 32-bit binary exponent, representing
`coefficient * 2**exponent`. Zero has the unique encoding `0 * 2**0`. Overflow
is rejected. The independent oracle decodes FP16 through the host standard
library, evaluates MXFP4 with exact rational arithmetic, and emits the same
canonical output contract without calling the device arithmetic.

Execution accepts any positive device count up to `ceil(K/32)`. It splits K
into nonempty shards at whole 32-element MXFP4 block boundaries. Quotient/remainder
division balances the block counts, and a ragged final block remains in the last
shard. The checked-in example uses M=2, N=3, K=80 with one, two, and three devices.
Three devices use the ranges 0:32, 32:64, and 64:80. The collective requires
ordered responses, checks exact K coverage and response shapes, aligns partial
coefficients to the minimum exponent, sums exactly in ascending device order,
and canonicalizes. Output bits must agree across supported device counts and with
the independent oracle.

Every request and response is canonical JSON. The trace charges its actual
UTF-8 byte count and `link_latency_cycles + ceil(bytes/link_bytes_per_cycle)`.
The collective charges its declared base and per-output, per-device cycles.
For the checked-in example, single-device transport is 2,195 bytes and 152
transfer cycles; two-device transport is 3,494 bytes and 248 cycles; three-device
transport is 4,790 bytes and 343 cycles. Their total schedules are 175, 289, and
402 cycles after collective control. These are deterministic model outputs, not
timings.

## Layout

- `model.py`: analytical formats, accounting, dataflow, latency, and defects.
- `run_analysis.py`: deterministic analytical report and sensitivity scenarios.
- `test_model.py`: analytical known-answer and negative tests.
- `results.json`: generated analytical output with no timestamps or measurements.
- `multichip.py`: packed inputs, functional device, exact collective, wire
  protocol, and deterministic transport/reduction traces.
- `multichip_oracle.py`: independent exact-rational GEMM oracle.
- `qemu_host.py`: one-request Unix-socket server and host client. The client is
  executed under QEMU user mode by the integration tests.
- `run_multichip.py`: deterministic one-device/two-device/three-device comparison
  report.
- `test_multichip.py`: numerical, partitioning, synchronization, transport,
  report, and QEMU integration gates.
- `multichip_results.json`: generated functional output and execution traces.

KPM, RTL, system-mode QEMU device models, arithmetic cycle modeling, power,
thermal behavior, and measured hardware performance remain outside this scope.
