# W4A16 Fused Dequant GEMM

Packed 4-bit weights dequantized inside the GEMM and attention kernels. FP16 or BF16 weights never make a round trip through DRAM. The repository covers W4A16 and MXFP4 GEMM, quantized KV-cache decode attention, and the measurement harnesses behind them.

This is a validated research artifact, not a production integration. GEMM comparisons use a two-pass baseline: dequantization followed by cuBLAS. They are not Marlin-class SOTA results.

## What is implemented

- SIMT and WMMA dequant-GEMM kernels for W4A16 and MXFP4, with FP16 activations and FP32 accumulation.
- A dispatcher that selects SIMT below M=9 and WMMA from M=9 onward, based on the pinned crossover.
- Single-block and split-S decode attention, FP8 E4M3 KV cache, and paged W4 with prefix sharing.
- Bitwise dequant hooks, FP64 reference implementations, malformed-input rejection, and raw benchmark data with machine metadata.

Validation includes CTest 2/2, FP64 oracles, bitwise dequant hooks, malformed-input rejection, and clean compute-sanitizer memcheck and racecheck runs.

## GEMM result

RTX 5060 Laptop, performance governor, same-session triad 320.6 GB/s. Ratios are against the two-pass baseline measured in the same session. The best path is shown for each M.

| M | Path | N=4096 | N=14336 |
|--:|---|--:|--:|
| 1 | SIMT | 7.33x | 8.25x |
| 8 | SIMT | 2.29x | 2.87x |
| 16 | SIMT | 1.37x | 1.64x |
| 64 | WMMA | 1.40x | 1.79x |

SIMT loses at M=64. WMMA removes that loss. Three staging designs then landed within a few percent of each other: single buffering, register prefetch, and cp.async. The remaining MMA bottleneck is the instruction stream. No further staging optimization is chartered.

## Attention result

Split-S flash removes the old S=4096 single-block limit and beats the single-block FP16 path everywhere, up to 10.4x at H=8. It runs near triad at large S.

The quantized-cache result is narrower:

- W4 uses one quarter of FP16's cache bytes but only ties FP16 from the L2 spill upward. The win is **4x cache residency**, not wall time.
- FP8 KV loses on wall time at 0.19-0.41x of FP16. Its measured advantage is accuracy: relative L2 error 2.57e-2 versus W4's 1.17e-1.
- Paged W4 costs 0.51-0.66x of contiguous W4 at page=16. The page-size sweep is flat. The measured tax is per-position address arithmetic.

These are the useful results: what wins, what loses, and which resource each format actually saves.

## Build and test

Requires CMake, a CUDA toolchain, and a compatible NVIDIA GPU.

```bash
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Benchmark entry points:

```bash
./build/bench_baseline
./build/bench_fused
./build/bench_mx
./build/bench_attention
```

Raw repetitions, clocks, driver, toolchain, and correctness metadata are written under `data/`.

## Repository guide

- `include/w4/`: packed formats, GEMM, dispatcher, KV cache, and attention kernels.
- `tests/`: oracle and device gates.
- `benchmarks/`: timing and error-analysis drivers.
- `data/`: raw results and machine metadata.
- `docs/RUNGS.md`: the complete R1-R8 engineering record, including every measured table and rejection.
- `ERROR_ANALYSIS.md`: quantization error, group-size sensitivity, and fixed-seed reproduction.

## Limits and restart

Bench-size correctness is covered by the bitwise dequant gate. The FP64 oracle is gated at small sizes, so no precision claim is made at benchmark scale. No production integration, cross-device performance rule, or Marlin-class comparison exists here.

No new rung is active. If a later inference study needs these harnesses, first rerun CTest and the relevant recorded baseline. Reuse the oracles, measured rejections, and error analysis for that study rather than starting another attention variant.
