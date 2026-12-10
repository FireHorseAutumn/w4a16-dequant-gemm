// Equal-nominal-payload KV-cache experiment. Correctness is always executed;
// timing requires explicit flags asserting completed MEAS-B admission. The
// shapes, tolerances, repetition count, and latency-class rule live in
// w4/kvequalbytes.cuh and were fixed before this timing path was added.

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "w4/kvequalbytes.cuh"

namespace {

__global__ void triad_kernel(const double* __restrict__ a,
                             const double* __restrict__ b,
                             double* __restrict__ c, size_t n) {
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += stride)
    c[i] = a[i] + b[i];
}

std::vector<double> run_triad() {
  const size_t n = size_t{1} << 25;
  double *a = nullptr, *b = nullptr, *c = nullptr;
  w4::gpu::cuda_check(cudaMalloc(&a, n * sizeof(double)), "equal triad a");
  w4::gpu::cuda_check(cudaMalloc(&b, n * sizeof(double)), "equal triad b");
  w4::gpu::cuda_check(cudaMalloc(&c, n * sizeof(double)), "equal triad c");
  cudaMemset(a, 0x3C, n * sizeof(double));
  cudaMemset(b, 0x3D, n * sizeof(double));
  int sms = 0;
  w4::gpu::cuda_check(
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0),
      "equal triad SM count");
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  std::vector<double> ms;
  for (int rep = -2; rep < w4::kv::EQUAL_BYTES_TIMING_REPS; ++rep) {
    cudaEventRecord(e0);
    triad_kernel<<<sms * 8, 256>>>(a, b, c, n);
    cudaEventRecord(e1);
    w4::gpu::cuda_check(cudaEventSynchronize(e1), "equal triad sync");
    if (rep < 0) continue;
    float t = 0.0f;
    w4::gpu::cuda_check(cudaEventElapsedTime(&t, e0, e1), "equal triad time");
    ms.push_back(t);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
  return ms;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void print_array(std::FILE* f, const std::vector<double>& values) {
  std::fprintf(f, "[");
  for (size_t i = 0; i < values.size(); ++i)
    std::fprintf(f, "%s%.6f", i ? ", " : "", values[i]);
  std::fprintf(f, "]");
}

}  // namespace

int main(int argc, char** argv) {
  bool timing = false, admitted = false;
  uint64_t seed = 0xE4B17E5ULL;
  std::string out;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--timing") == 0)
      timing = true;
    else if (std::strcmp(argv[i], "--meas-b-admitted") == 0)
      admitted = true;
    else if (std::strncmp(argv[i], "--seed=", 7) == 0)
      seed = std::stoull(argv[i] + 7, nullptr, 0);
    else if (std::strncmp(argv[i], "--out=", 6) == 0)
      out = argv[i] + 6;
    else {
      std::fprintf(stderr,
                   "usage: bench_equal_bytes [--seed=0x...] [--out=path] "
                   "[--timing --meas-b-admitted]\n");
      return 2;
    }
  }
  if (timing != admitted) {
    std::fprintf(stderr,
                 "bench_equal_bytes: timing requires both --timing and "
                 "--meas-b-admitted; admission must include TuneD, power, "
                 "triad, clock-event, and same-session baseline gates\n");
    return 2;
  }

  // Predeclared large-shape matrix. W4 runs at 4*S in every row.
  const std::vector<w4::kv::EqualBytesShape> shapes = {
      {8, 2048, 128, 128, true},
      {8, 8192, 128, 128, true},
      {32, 2048, 128, 128, true},
      {32, 8192, 128, 128, true},
  };

  std::vector<double> triad_ms;
  double triad_gbs = 0.0;
  if (timing) {
    triad_ms = run_triad();
    const double triad_bytes = 3.0 * (double)(size_t{1} << 25) * 8.0;
    triad_gbs = triad_bytes / median(triad_ms) * 1e-6;
    if (triad_gbs < 320.0)
      throw std::runtime_error("bench_equal_bytes: triad below 320 GB/s");
  }

  std::vector<w4::kv::EqualBytesResult> results;
  bool all_correct = true, all_latency = true;
  for (size_t i = 0; i < shapes.size(); ++i) {
    auto r = w4::kv::run_equal_bytes_experiment(
        shapes[i], seed + (uint64_t)i * 7919,
        timing ? w4::kv::EQUAL_BYTES_TIMING_REPS : 0);
    all_correct = all_correct && r.correctness_pass();
    std::printf(
        "H=%d FP16_S=%d W4_S=%d D=%d: nominal=%zu/%zu total=%zu/%zu "
        "hooks=%d fp16_ref=%.3e w4_ref=%.3e accuracy=%.3e quant=%.3e",
        r.shape.H, r.shape.S, r.w4_S, r.shape.D,
        r.bytes.fp16_nominal_payload, r.bytes.w4_nominal_payload,
        r.bytes.fp16_cache_total, r.bytes.w4_cache_total,
        r.hooks_bitwise ? 1 : 0, r.fp16_vs_reference_rel_l2,
        r.w4_vs_dequantized_reference_rel_l2,
        r.w4_vs_unquantized_reference_rel_l2,
        r.w4_cache_quantization_rel_l2);
    if (timing) {
      const double f16 = median(r.fp16_ms), w4 = median(r.w4_ms);
      const bool latency = w4 <= w4::kv::EQUAL_BYTES_LATENCY_MAX_SLOWDOWN * f16;
      all_latency = all_latency && latency;
      std::printf(" fp16_ms=%.6f w4_ms=%.6f ratio=%.6f latency_class=%s",
                  f16, w4, w4 / f16, latency ? "PASS" : "FAIL");
    }
    std::printf("\n");
    results.push_back(std::move(r));
  }

  std::FILE* f = out.empty() ? stdout : std::fopen(out.c_str(), "w");
  if (!f) {
    std::fprintf(stderr, "bench_equal_bytes: cannot open %s\n", out.c_str());
    return 1;
  }
  std::fprintf(f, "{\n  \"experiment\": \"FP16 at S vs W4 at 4S\",\n");
  std::fprintf(f, "  \"seed\": \"%" PRIu64 "\",\n", seed);
  std::fprintf(f, "  \"timing_run\": %s,\n", timing ? "true" : "false");
  std::fprintf(f, "  \"meas_b_admitted\": %s,\n", admitted ? "true" : "false");
  std::fprintf(f,
               "  \"latency_rule\": \"nine interleaved pairs after two "
               "warmups; every shape median W4(4S) <= 1.10 * median FP16(S)\",\n");
  std::fprintf(f, "  \"triad_fp64_ms\": ");
  print_array(f, triad_ms);
  std::fprintf(f, ",\n  \"triad_fp64_gbs\": %.6f,\n", triad_gbs);
  std::fprintf(f, "  \"cases\": [\n");
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    const auto& b = r.bytes;
    std::fprintf(f,
                 "    {\"H\": %d, \"fp16_S\": %d, \"w4_S\": %d, \"D\": %d, "
                 "\"gs\": %d, \"symmetric\": %s,\n",
                 r.shape.H, r.shape.S, r.w4_S, r.shape.D, r.shape.gs,
                 r.shape.symmetric ? "true" : "false");
    std::fprintf(f,
                 "     \"fp16_nominal_payload_bytes\": %zu, "
                 "\"w4_nominal_payload_bytes\": %zu, "
                 "\"fp16_cache_total_bytes\": %zu, "
                 "\"w4_packed_code_bytes\": %zu,\n",
                 b.fp16_nominal_payload, b.w4_nominal_payload,
                 b.fp16_cache_total, b.w4_packed_codes);
    std::fprintf(f,
                 "     \"w4_scale_bytes\": %zu, \"w4_zero_point_bytes\": %zu, "
                 "\"w4_cache_total_bytes\": %zu, "
                 "\"nominal_payload_equal\": %s, "
                 "\"packed_payload_equal\": %s, "
                 "\"total_cache_equal\": %s,\n",
                 b.w4_scales, b.w4_zero_points, b.w4_cache_total,
                 b.nominal_payload_equal() ? "true" : "false",
                 b.packed_payload_equal() ? "true" : "false",
                 b.total_cache_equal() ? "true" : "false");
    std::fprintf(f,
                 "     \"fp16_block_table_bytes\": %zu, "
                 "\"w4_block_table_bytes\": %zu, "
                 "\"fp16_split_s_partial_bytes\": %zu, "
                 "\"w4_split_s_partial_bytes\": %zu, "
                 "\"query_bytes_per_call\": %zu, "
                 "\"output_bytes_per_call\": %zu, "
                 "\"w4_correctness_hook_bytes\": %zu,\n",
                 b.fp16_block_table, b.w4_block_table,
                 b.fp16_split_s_partials, b.w4_split_s_partials,
                 b.query_per_call, b.output_per_call, b.w4_correctness_hooks);
    std::fprintf(f,
                 "     \"hooks_bitwise\": %s, \"correctness_pass\": %s, "
                 "\"fp16_vs_reference_rel_l2\": %.6e, "
                 "\"w4_vs_dequantized_reference_rel_l2\": %.6e, "
                 "\"w4_vs_unquantized_reference_rel_l2\": %.6e, "
                 "\"w4_cache_quantization_rel_l2\": %.6e",
                 r.hooks_bitwise ? "true" : "false",
                 r.correctness_pass() ? "true" : "false",
                 r.fp16_vs_reference_rel_l2,
                 r.w4_vs_dequantized_reference_rel_l2,
                 r.w4_vs_unquantized_reference_rel_l2,
                 r.w4_cache_quantization_rel_l2);
    if (timing) {
      const double f16 = median(r.fp16_ms), w4 = median(r.w4_ms);
      const bool latency = w4 <= w4::kv::EQUAL_BYTES_LATENCY_MAX_SLOWDOWN * f16;
      std::fprintf(f, ",\n     \"fp16_wall_ms\": ");
      print_array(f, r.fp16_ms);
      std::fprintf(f, ",\n     \"w4_wall_ms\": ");
      print_array(f, r.w4_ms);
      std::fprintf(f,
                   ",\n     \"fp16_median_ms\": %.6f, "
                   "\"w4_median_ms\": %.6f, "
                   "\"w4_over_fp16_median_ratio\": %.6f, "
                   "\"latency_class_pass\": %s",
                   f16, w4, w4 / f16, latency ? "true" : "false");
    }
    std::fprintf(f, "}%s\n", i + 1 < results.size() ? "," : "");
  }
  std::fprintf(f, "  ]\n}\n");
  if (!out.empty()) std::fclose(f);
  return all_correct && (!timing || all_latency) ? 0 : 1;
}
