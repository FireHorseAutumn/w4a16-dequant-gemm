// Generic paged div/mod addressing versus automatic power-of-two shift/mask.
// Correctness precedes every timed case. Timing requires explicit MEAS-B flags
// and preserves both raw arms without a presumed direction.

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "w4/kvequalbytes.cuh"
#include "w4/kvpaged.hpp"

namespace {

constexpr int kTimingReps = 9;
constexpr int kTimingWarmups = 2;

struct Shape {
  int H, S, D, gs, page;
  bool shuffled, symmetric;
};

struct Result {
  Shape shape;
  bool outputs_bitwise = false;
  std::vector<double> generic_ms, automatic_ms, generic_over_automatic;
};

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
  w4::gpu::cuda_check(cudaMalloc(&a, n * sizeof(double)), "paged triad a");
  w4::gpu::cuda_check(cudaMalloc(&b, n * sizeof(double)), "paged triad b");
  w4::gpu::cuda_check(cudaMalloc(&c, n * sizeof(double)), "paged triad c");
  cudaMemset(a, 0x3C, n * sizeof(double));
  cudaMemset(b, 0x3D, n * sizeof(double));
  int sms = 0;
  w4::gpu::cuda_check(
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0),
      "paged triad SM count");
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  std::vector<double> ms;
  for (int rep = -kTimingWarmups; rep < kTimingReps; ++rep) {
    cudaEventRecord(e0);
    triad_kernel<<<sms * 8, 256>>>(a, b, c, n);
    cudaEventRecord(e1);
    w4::gpu::cuda_check(cudaEventSynchronize(e1), "paged triad sync");
    if (rep < 0) continue;
    float t = 0.0f;
    w4::gpu::cuda_check(cudaEventElapsedTime(&t, e0, e1), "paged triad time");
    ms.push_back(t);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
  return ms;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  return n % 2 ? values[n / 2]
               : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

void print_array(std::FILE* f, const std::vector<double>& values) {
  std::fprintf(f, "[");
  for (size_t i = 0; i < values.size(); ++i)
    std::fprintf(f, "%s%.6f", i ? ", " : "", values[i]);
  std::fprintf(f, "]");
}

std::string timestamp_utc() {
  const std::time_t t = std::time(nullptr);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
  return buf;
}

Result run_case(const Shape& c, uint64_t seed, int timing_reps) {
  using w4::kv::equal_bytes_detail::DeviceBuffer;
  using w4::kv::equal_bytes_detail::download;
  const auto k_src = w4::normal_weights(c.H * c.S * c.D, seed);
  const auto v_src = w4::normal_weights(c.H * c.S * c.D, seed + 1);
  const auto cc = w4::kv::quantize_cache(k_src, v_src, c.H, c.S, c.D, c.gs,
                                         c.symmetric);
  const auto q = w4::normal_activations(c.H * c.D, seed + 2);
  const int npages = (c.S + c.page - 1) / c.page;
  std::vector<int> bt(npages);
  std::iota(bt.begin(), bt.end(), 0);
  if (c.shuffled) {
    std::mt19937_64 shuf(seed ^ 0x5EDULL);
    std::shuffle(bt.begin(), bt.end(), shuf);
  }
  const auto pool = w4::kv::paged_from_contiguous(cc, c.page, bt);

  DeviceBuffer<uint32_t> qk_d(pool.q_k, "paged bench upload qk");
  DeviceBuffer<uint32_t> qv_d(pool.q_v, "paged bench upload qv");
  DeviceBuffer<__half> sk_d(pool.s_k, "paged bench upload sk");
  DeviceBuffer<__half> sv_d(pool.s_v, "paged bench upload sv");
  DeviceBuffer<uint32_t> zk_d(pool.z_k, "paged bench upload zk");
  DeviceBuffer<uint32_t> zv_d(pool.z_v, "paged bench upload zv");
  DeviceBuffer<int> bt_d(bt, "paged bench upload bt");
  DeviceBuffer<__half> q_d(q, "paged bench upload q");
  DeviceBuffer<__half> og_d((size_t)c.H * c.D, "paged bench generic output");
  DeviceBuffer<__half> oa_d((size_t)c.H * c.D, "paged bench automatic output");

  const w4::gpu::DeviceKVW4 dp{c.H,
                               c.S,
                               c.D,
                               c.gs,
                               cc.G,
                               c.symmetric ? 1 : 0,
                               qk_d.get(),
                               sk_d.get(),
                               c.symmetric ? nullptr : zk_d.get(),
                               qv_d.get(),
                               sv_d.get(),
                               c.symmetric ? nullptr : zv_d.get()};
  auto generic = [&] {
    const auto t0 = std::chrono::steady_clock::now();
    w4::gpu::attention_w4_flash_paged_generic(
        dp, bt_d.get(), c.page, npages, q_d.get(), og_d.get());
    w4::gpu::cuda_check(cudaDeviceSynchronize(), "paged bench generic sync");
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };
  auto automatic = [&] {
    const auto t0 = std::chrono::steady_clock::now();
    w4::gpu::attention_w4_flash_paged(dp, bt_d.get(), c.page, npages, q_d.get(),
                                      oa_d.get());
    w4::gpu::cuda_check(cudaDeviceSynchronize(), "paged bench automatic sync");
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };

  generic();
  automatic();
  const auto og = download(og_d, (size_t)c.H * c.D);
  const auto oa = download(oa_d, (size_t)c.H * c.D);
  Result r;
  r.shape = c;
  r.outputs_bitwise =
      std::memcmp(og.data(), oa.data(), og.size() * sizeof(__half)) == 0;
  if (timing_reps == 0 || !r.outputs_bitwise) return r;

  for (int rep = -kTimingWarmups; rep < timing_reps; ++rep) {
    const bool generic_first = (rep & 1) == 0;
    const double a = generic_first ? generic() : automatic();
    const double b = generic_first ? automatic() : generic();
    if (rep < 0) continue;
    const double g = generic_first ? a : b;
    const auto fast = generic_first ? b : a;
    r.generic_ms.push_back(g);
    r.automatic_ms.push_back(fast);
    r.generic_over_automatic.push_back(g / fast);
  }
  return r;
}

void print_result(const Result& r, bool timing) {
  const auto& c = r.shape;
  std::printf("H=%d S=%d D=%d page=%d %s %s: bitwise=%d", c.H, c.S, c.D,
              c.page, c.shuffled ? "shuffled" : "in-order",
              c.symmetric ? "sym" : "asym", r.outputs_bitwise ? 1 : 0);
  if (timing && !r.generic_ms.empty()) {
    const double g = median(r.generic_ms);
    const double a = median(r.automatic_ms);
    std::printf(" generic_ms=%.6f automatic_ms=%.6f generic/automatic=%.6f", g,
                a, g / a);
  }
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  bool check = false, timing = false, admitted = false;
  uint64_t seed = 0xA6EDULL;
  std::string out;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--check") == 0)
      check = true;
    else if (std::strcmp(argv[i], "--timing") == 0)
      timing = true;
    else if (std::strcmp(argv[i], "--meas-b-admitted") == 0)
      admitted = true;
    else if (std::strncmp(argv[i], "--seed=", 7) == 0)
      seed = std::stoull(argv[i] + 7, nullptr, 0);
    else if (std::strncmp(argv[i], "--out=", 6) == 0)
      out = argv[i] + 6;
    else {
      std::fprintf(stderr,
                   "usage: bench_paged_pow2 --check [--seed=0x...]\n"
                   "       bench_paged_pow2 --timing --meas-b-admitted "
                   "--out=path [--seed=0x...]\n");
      return 2;
    }
  }
  if (check && (timing || admitted)) {
    std::fprintf(stderr, "bench_paged_pow2: --check excludes timing flags\n");
    return 2;
  }
  if (!check && timing != admitted) {
    std::fprintf(stderr,
                 "bench_paged_pow2: timing requires both --timing and "
                 "--meas-b-admitted\n");
    return 2;
  }
  if (!check && (!timing || out.empty())) {
    std::fprintf(stderr,
                 "bench_paged_pow2: timing mode requires an explicit --out\n");
    return 2;
  }

  if (check) {
    const std::vector<Shape> cases = {
        {2, 300, 96, 32, 16, true, true},
        {2, 300, 96, 32, 32, false, false},
        {2, 517, 64, 32, 24, true, true},
        {1, 1000, 128, 64, 1, true, true},
    };
    bool all_correct = true;
    for (size_t i = 0; i < cases.size(); ++i) {
      const auto r = run_case(cases[i], seed + (uint64_t)i * 977, 0);
      print_result(r, false);
      all_correct = all_correct && r.outputs_bitwise;
    }
    std::printf("paged_pow2 harness: %s\n", all_correct ? "PASS" : "FAIL");
    return all_correct ? 0 : 1;
  }

  const auto triad_ms = run_triad();
  const double triad_bytes = 3.0 * (double)(size_t{1} << 25) * 8.0;
  const double triad_gbs = triad_bytes / median(triad_ms) * 1e-6;
  std::printf("triad: %.6f GB/s\n", triad_gbs);
  if (triad_gbs < 320.0)
    throw std::runtime_error("bench_paged_pow2: triad below 320 GB/s");

  std::vector<Result> results;
  std::vector<Shape> shapes;
  for (const int H : {8, 32})
    for (const int S : {2048, 8192, 32768})
      for (const int page : {16, 32, 64, 128, 256})
        for (const bool shuffled : {false, true})
          shapes.push_back({H, S, 128, 128, page, shuffled, true});

  bool all_correct = true;
  for (size_t case_index = 0; case_index < shapes.size(); ++case_index) {
    auto r = run_case(shapes[case_index], seed + (uint64_t)case_index * 7919,
                      kTimingReps);
    print_result(r, true);
    all_correct = all_correct && r.outputs_bitwise;
    results.push_back(std::move(r));
    if (!results.back().outputs_bitwise) break;
  }

  std::FILE* f = std::fopen(out.c_str(), "w");
  if (!f) {
    std::fprintf(stderr, "bench_paged_pow2: cannot open %s\n", out.c_str());
    return 1;
  }
  std::fprintf(f, "{\n  \"experiment\": \"paged generic div/mod versus "
                  "automatic power-of-two shift/mask\",\n");
  std::fprintf(f, "  \"timestamp_utc\": \"%s\",\n", timestamp_utc().c_str());
  std::fprintf(f, "  \"seed\": \"%" PRIu64 "\",\n", seed);
  std::fprintf(f, "  \"build_type\": \"%s\",\n", W4_BUILD_TYPE);
  std::fprintf(f, "  \"timing_run\": true,\n  \"meas_b_admitted\": true,\n");
  std::fprintf(f,
               "  \"timing_contract\": \"two warmups per path, then nine "
               "interleaved measured pairs with alternating order; bitwise "
               "output equality before every timed case\",\n");
  std::fprintf(f, "  \"triad_fp64_ms\": ");
  print_array(f, triad_ms);
  std::fprintf(f, ",\n  \"triad_fp64_gbs\": %.6f,\n", triad_gbs);
  std::fprintf(f, "  \"cases\": [\n");
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    const auto& c = r.shape;
    std::fprintf(f,
                 "    {\"H\": %d, \"S\": %d, \"D\": %d, \"gs\": %d, "
                 "\"page\": %d, \"shuffled\": %s, \"symmetric\": %s, "
                 "\"outputs_bitwise\": %s",
                 c.H, c.S, c.D, c.gs, c.page, c.shuffled ? "true" : "false",
                 c.symmetric ? "true" : "false",
                 r.outputs_bitwise ? "true" : "false");
    if (!r.generic_ms.empty()) {
      const double g = median(r.generic_ms);
      const double a = median(r.automatic_ms);
      std::fprintf(f, ",\n     \"generic_wall_ms\": ");
      print_array(f, r.generic_ms);
      std::fprintf(f, ",\n     \"automatic_wall_ms\": ");
      print_array(f, r.automatic_ms);
      std::fprintf(f, ",\n     \"generic_over_automatic_per_pair\": ");
      print_array(f, r.generic_over_automatic);
      std::fprintf(f,
                   ",\n     \"generic_median_ms\": %.6f, "
                   "\"automatic_median_ms\": %.6f, "
                   "\"generic_over_automatic_median_ratio\": %.6f",
                   g, a, g / a);
    }
    std::fprintf(f, "}%s\n", i + 1 < results.size() ? "," : "");
  }
  std::fprintf(f, "  ]\n}\n");
  std::fclose(f);
  std::printf("wrote %s\n", out.c_str());
  return all_correct ? 0 : 1;
}
