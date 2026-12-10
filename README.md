# W4A16 fused dequantization GEMM

Large-language-model decode multiplies small batches of activations by very large weight matrices. Four-bit weights reduce the bytes that must move, but a two-pass implementation first expands those weights into a 16-bit temporary and then calls a general matrix-multiplication library.

The CUDA kernels here unpack weights inside the matrix multiplication instead. W4A16 means 4-bit weights and 16-bit activations. The temporary 16-bit weight matrix never makes a round trip through DRAM. The repository also includes MXFP4 matrix multiplication and quantized attention with compressed key-value caches.

This is a validated kernel study, not a production inference integration. GEMM performance is compared with two-pass dequantization followed by cuBLAS, not with Marlin or another state-of-the-art quantized kernel.

## GEMM measurements

The custom kernels use FP16 activations and FP32 accumulation. A dispatcher chooses the scalar SIMT path below `M=9` and the tensor-core WMMA path from `M=9` onward, based on the measured crossover.

Speedups against two-pass dequantization plus cuBLAS on an RTX 5060 Laptop:

| Activation rows `M` | Selected path | `N=4096` | `N=14336` |
|--:|---|--:|--:|
| 1 | SIMT | 7.33x | 8.25x |
| 8 | SIMT | 2.29x | 2.87x |
| 16 | WMMA | 1.35x | 1.90x |
| 64 | WMMA | 1.40x | 1.79x |

The SIMT kernel loses at `M=64`, running at `0.44x` to `0.45x` of the two-pass baseline's speed. WMMA removes that loss. These are same-session ratios on one GPU, not portable performance guarantees. The [complete tables](docs/RUNGS.md) include the losing cells, alternative staging designs, and raw-data links.

## Attention and cache tradeoffs

Splitting long attention sequences across thread blocks removes the old single-block `S=4096` limit. The split path beat the single-block FP16 implementation at every tested shared shape, by up to **10.4x at 8 attention heads**.

Compression does not automatically mean faster decode:

- Four-bit W4 uses one quarter of FP16's cache bytes. It ties FP16 on wall time once the cache spills from L2, so the demonstrated win is **4x cache residency**, not speed.
- FP8 key-value storage ran at `0.19x` to `0.41x` of FP16 speed. It was more accurate on the recorded test: relative L2 error `2.57e-2`, compared with `1.17e-1` for W4.
- Paged W4 ran at `0.51x` to `0.66x` of contiguous W4 speed with 16-element pages. The measured cost is per-position address arithmetic.

## New correctness experiments

The equal-payload comparison runs FP16 attention at `S` positions against W4 at `4*S`, where both nominal K/V payloads contain the same bytes. Scales, packed-row padding, split-S partials, and test hooks are accounted separately. All four large shapes passed their FP64-reference and bitwise-hook gates. Worst relative errors were `2.119144e-4` for FP16 against its reference and `2.162331e-4` for W4 against its dequantized-cache reference. This is a correctness and accounting result, not a latency result.

Paged W4 now has a power-of-two path that replaces runtime page division and remainder with shift and mask operations. Ten cases covering power-of-two and fallback pages match the generic path bitwise, including outputs and K/V hooks. Eight shared-prefix views also pass. No fast-path timing has been admitted, so no speedup is claimed.

## Validation and scope

CTest contains two test targets. Checks include FP64 references, bitwise dequantization hooks, malformed-input rejection, and compute-sanitizer memcheck and racecheck runs. The original GEMM and attention benchmark tables do not support a benchmark-scale precision claim. The equal-payload experiment separately evaluates explicit FP64 references at its four large shapes.

## Build and test

Requires CMake, a CUDA toolchain, and a compatible NVIDIA GPU.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Benchmark entry points:

```bash
./build/bench_baseline
./build/bench_fused
./build/bench_mx
./build/bench_attention
./build/bench_equal_bytes
```

`bench_equal_bytes` runs correctness only by default. Its timing mode requires explicit controlled-benchmark admission and has not been used for a published result.

Raw repetitions, clocks, driver, toolchain, and correctness metadata are under `data/`. Kernel interfaces are in `include/w4/`; test and benchmark drivers are in `tests/` and `benchmarks/`.

See [docs/RUNGS.md](docs/RUNGS.md) for the full engineering record and [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) for quantization error and group-size sensitivity.
