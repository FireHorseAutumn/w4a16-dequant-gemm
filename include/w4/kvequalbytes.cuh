#pragma once

// Equal-nominal-payload KV-cache experiment: FP16 at S positions against W4
// at 4*S positions. Cache payload equality does not imply total allocation
// equality. The accounting below keeps packed codes, scales, zero points,
// split-S partials, and correctness-only hook buffers separate.
//
// The correctness gates and latency-class rule are fixed before timing:
//   * FP16 output vs its FP64 FP16-input reference: rel L2 <= 1e-3.
//   * W4 output vs the FP64 dequantized-cache reference: rel L2 <= 1e-3.
//   * W4 K/V hooks vs dequant_head: bitwise equal.
//   * W4 output vs the unquantized FP16 4*S reference and W4 cache
//     quantization error: each rel L2 <= 2e-1.
//   * Timing, only after every correctness gate and MEAS-B admission pass:
//     two warmups per path, then nine interleaved measured pairs. At every
//     predeclared shape independently, median(W4 at 4*S) must be <= 1.10 *
//     median(FP16 at S). There is no cross-shape average pass.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "kvflash.cuh"

namespace w4::kv {

inline constexpr double EQUAL_BYTES_FP16_REF_TOL = 1e-3;
inline constexpr double EQUAL_BYTES_W4_REF_TOL = 1e-3;
inline constexpr double EQUAL_BYTES_W4_ACCURACY_TOL = 2e-1;
inline constexpr double EQUAL_BYTES_CACHE_QUANT_TOL = 2e-1;
inline constexpr double EQUAL_BYTES_LATENCY_MAX_SLOWDOWN = 1.10;
inline constexpr int EQUAL_BYTES_TIMING_REPS = 9;
inline constexpr int EQUAL_BYTES_TIMING_WARMUPS = 2;

struct EqualBytesShape {
  int H = 0;
  int S = 0;
  int D = 0;
  int gs = 0;
  bool symmetric = true;
};

struct EqualBytesAccounting {
  size_t fp16_nominal_payload = 0;
  size_t w4_nominal_payload = 0;
  size_t fp16_cache_total = 0;
  size_t w4_packed_codes = 0;
  size_t w4_scales = 0;
  size_t w4_zero_points = 0;
  size_t w4_cache_total = 0;
  size_t fp16_block_table = 0;
  size_t w4_block_table = 0;
  size_t fp16_split_s_partials = 0;
  size_t w4_split_s_partials = 0;
  size_t query_per_call = 0;
  size_t output_per_call = 0;
  size_t w4_correctness_hooks = 0;

  bool nominal_payload_equal() const {
    return fp16_nominal_payload == w4_nominal_payload;
  }
  bool packed_payload_equal() const {
    return fp16_cache_total == w4_packed_codes;
  }
  bool total_cache_equal() const {
    return fp16_cache_total + fp16_block_table ==
           w4_cache_total + w4_block_table;
  }
  bool internally_consistent() const {
    return nominal_payload_equal() &&
           w4_cache_total == w4_packed_codes + w4_scales + w4_zero_points &&
           fp16_block_table == 0 && w4_block_table == 0;
  }
};

namespace equal_bytes_detail {

inline size_t mul(size_t a, size_t b) {
  if (b != 0 && a > std::numeric_limits<size_t>::max() / b)
    throw std::invalid_argument("equal bytes: byte accounting overflow");
  return a * b;
}

inline size_t add(size_t a, size_t b) {
  if (a > std::numeric_limits<size_t>::max() - b)
    throw std::invalid_argument("equal bytes: byte accounting overflow");
  return a + b;
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer(size_t count, const char* label) {
    if (count != 0)
      w4::gpu::cuda_check(cudaMalloc(&ptr_, count * sizeof(T)), label);
  }
  DeviceBuffer(const std::vector<T>& src, const char* label)
      : DeviceBuffer(src.size(), label) {
    if (!src.empty())
      w4::gpu::cuda_check(cudaMemcpy(ptr_, src.data(), src.size() * sizeof(T),
                                     cudaMemcpyHostToDevice),
                          label);
  }
  ~DeviceBuffer() {
    if (ptr_) cudaFree(ptr_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* get() const { return ptr_; }

 private:
  T* ptr_ = nullptr;
};

template <typename T>
inline std::vector<T> download(const DeviceBuffer<T>& src, size_t count) {
  std::vector<T> dst(count);
  w4::gpu::cuda_check(cudaMemcpy(dst.data(), src.get(), count * sizeof(T),
                                 cudaMemcpyDeviceToHost),
                      "equal bytes download");
  return dst;
}

}  // namespace equal_bytes_detail

inline void validate_equal_bytes_shape(const EqualBytesShape& c) {
  if (c.H < 1 || c.S < 1 || c.D < 1)
    throw std::invalid_argument("equal bytes: bad dims");
  if (c.D > w4::gpu::KV_MAX_D)
    throw std::invalid_argument("equal bytes: D exceeds the shared bound");
  if (c.gs < 8 || c.gs % 8 != 0)
    throw std::invalid_argument("equal bytes: gs must be a multiple of 8");
  const int64_t w4_s = 4 * (int64_t)c.S;
  if (w4_s > 65535LL * w4::gpu::FLASH_TILE)
    throw std::invalid_argument("equal bytes: 4*S exceeds the tile-grid bound");
  const uint64_t w4_elements =
      (uint64_t)c.H * (uint64_t)w4_s * (uint64_t)c.D;
  if (w4_elements > (uint64_t)INT32_MAX)
    throw std::invalid_argument("equal bytes: source exceeds generator bound");
}

inline EqualBytesAccounting equal_bytes_accounting(const EqualBytesShape& c) {
  using equal_bytes_detail::add;
  using equal_bytes_detail::mul;
  validate_equal_bytes_shape(c);
  const size_t w4_s = 4 * (size_t)c.S;
  const size_t G = ((size_t)c.D + c.gs - 1) / c.gs;
  const size_t fp16_rows = mul(c.H, c.S);
  const size_t w4_rows = mul(c.H, w4_s);
  const size_t fp16_elements = mul(fp16_rows, c.D);
  const size_t w4_elements = mul(w4_rows, c.D);
  const size_t fp16_tiles = ((size_t)c.S + w4::gpu::FLASH_TILE - 1) /
                            w4::gpu::FLASH_TILE;
  const size_t w4_tiles =
      (w4_s + w4::gpu::FLASH_TILE - 1) / w4::gpu::FLASH_TILE;

  EqualBytesAccounting a;
  a.fp16_nominal_payload = mul(4, fp16_elements);
  a.w4_nominal_payload = w4_elements;
  a.fp16_cache_total = a.fp16_nominal_payload;
  a.w4_packed_codes = mul(mul(8, w4_rows), w4::words(c.D));
  a.w4_scales = mul(mul(4, w4_rows), G);
  a.w4_zero_points =
      c.symmetric ? 0 : mul(mul(8, w4_rows), w4::words((int)G));
  a.w4_cache_total = add(add(a.w4_packed_codes, a.w4_scales),
                         a.w4_zero_points);
  const size_t partial_row = mul(c.D + 2, sizeof(float));
  a.fp16_split_s_partials = mul(mul(c.H, fp16_tiles), partial_row);
  a.w4_split_s_partials = mul(mul(c.H, w4_tiles), partial_row);
  a.query_per_call = mul(mul(c.H, c.D), sizeof(__half));
  a.output_per_call = a.query_per_call;
  a.w4_correctness_hooks = mul(4, w4_elements);
  return a;
}

inline std::vector<__half> half_round(const std::vector<double>& src) {
  std::vector<__half> dst(src.size());
  for (size_t i = 0; i < src.size(); ++i)
    dst[i] = __float2half_rn((float)src[i]);
  return dst;
}

// FP64 accumulation over exact FP16 cache inputs. This is the unquantized
// reference for both the FP16 path and the W4 format-accuracy comparison.
inline std::vector<double> attention_reference_fp16(
    const std::vector<__half>& q, const std::vector<__half>& k,
    const std::vector<__half>& v, int H, int S, int D) {
  if (H < 1 || S < 1 || D < 1)
    throw std::invalid_argument("fp16 attention reference: bad dims");
  const size_t cache_size = (size_t)H * S * D;
  if (q.size() != (size_t)H * D || k.size() != cache_size ||
      v.size() != cache_size)
    throw std::invalid_argument("fp16 attention reference: size");
  std::vector<double> out((size_t)H * D, 0.0);
  std::vector<double> scores(S);
  const double inv_sqrt_d = 1.0 / std::sqrt((double)D);
  for (int h = 0; h < H; ++h) {
    const size_t head = (size_t)h * S * D;
    double smax = -INFINITY;
    for (int t = 0; t < S; ++t) {
      double acc = 0.0;
      for (int d = 0; d < D; ++d) {
        const size_t i = head + (size_t)t * D + d;
        acc += (double)__half2float(q[(size_t)h * D + d]) *
               (double)__half2float(k[i]);
      }
      scores[t] = acc * inv_sqrt_d;
      smax = std::max(smax, scores[t]);
    }
    double denom = 0.0;
    for (int t = 0; t < S; ++t) {
      scores[t] = std::exp(scores[t] - smax);
      denom += scores[t];
    }
    for (int t = 0; t < S; ++t) scores[t] /= denom;
    for (int d = 0; d < D; ++d) {
      double acc = 0.0;
      for (int t = 0; t < S; ++t) {
        const size_t i = head + (size_t)t * D + d;
        acc += scores[t] * (double)__half2float(v[i]);
      }
      out[(size_t)h * D + d] = acc;
    }
  }
  return out;
}

inline double attention_rel_l2(const std::vector<__half>& got,
                               const std::vector<double>& ref) {
  if (got.size() != ref.size())
    throw std::invalid_argument("equal bytes rel L2: size");
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = (double)__half2float(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

inline double cache_quantization_rel_l2(const std::vector<double>& k_src,
                                        const std::vector<double>& v_src,
                                        const KVCacheW4& c) {
  validate_cache(c);
  if (k_src.size() != (size_t)c.H * c.S * c.D ||
      v_src.size() != (size_t)c.H * c.S * c.D)
    throw std::invalid_argument("equal bytes cache accuracy: size");
  double num = 0.0, den = 0.0;
  for (int h = 0; h < c.H; ++h) {
    const auto kdq = dequant_head(c, h, false);
    const auto vdq = dequant_head(c, h, true);
    const size_t head = (size_t)h * c.S * c.D;
    for (size_t i = 0; i < (size_t)c.S * c.D; ++i) {
      const double ks = k_src[head + i], vs = v_src[head + i];
      const double kd = (double)__half2float(kdq[i]) - ks;
      const double vd = (double)__half2float(vdq[i]) - vs;
      num += kd * kd + vd * vd;
      den += ks * ks + vs * vs;
    }
  }
  return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

struct EqualBytesResult {
  EqualBytesShape shape;
  int w4_S = 0;
  EqualBytesAccounting bytes;
  bool hooks_bitwise = false;
  double fp16_vs_reference_rel_l2 = 0.0;
  double w4_vs_dequantized_reference_rel_l2 = 0.0;
  double w4_vs_unquantized_reference_rel_l2 = 0.0;
  double w4_cache_quantization_rel_l2 = 0.0;
  std::vector<double> fp16_ms;
  std::vector<double> w4_ms;

  bool correctness_pass() const {
    const bool packed_gate = shape.D % 8 != 0 || bytes.packed_payload_equal();
    return bytes.internally_consistent() && packed_gate && hooks_bitwise &&
           fp16_vs_reference_rel_l2 <= EQUAL_BYTES_FP16_REF_TOL &&
           w4_vs_dequantized_reference_rel_l2 <= EQUAL_BYTES_W4_REF_TOL &&
           w4_vs_unquantized_reference_rel_l2 <=
               EQUAL_BYTES_W4_ACCURACY_TOL &&
           w4_cache_quantization_rel_l2 <= EQUAL_BYTES_CACHE_QUANT_TOL;
  }
};

// This is the real comparison path, not a byte-count model. Correctness always
// executes both split-S kernels and all references. Timing is opt-in and is
// refused if any correctness gate fails. reps=0 performs no timing or warmup.
inline EqualBytesResult run_equal_bytes_experiment(const EqualBytesShape& c,
                                                   uint64_t seed,
                                                   int timing_reps = 0) {
  using namespace w4::gpu;
  using equal_bytes_detail::DeviceBuffer;
  using equal_bytes_detail::download;
  validate_equal_bytes_shape(c);
  if (timing_reps < 0)
    throw std::invalid_argument("equal bytes: timing reps must be nonnegative");

  EqualBytesResult r;
  r.shape = c;
  r.w4_S = 4 * c.S;
  r.bytes = equal_bytes_accounting(c);
  const int n16 = c.H * c.S * c.D;
  const int n4 = c.H * r.w4_S * c.D;

  const auto k16 = half_round(normal_weights(n16, seed));
  const auto v16 = half_round(normal_weights(n16, seed + 1));
  const auto k4_src = normal_weights(n4, seed + 2);
  const auto v4_src = normal_weights(n4, seed + 3);
  const auto k4_unquantized = half_round(k4_src);
  const auto v4_unquantized = half_round(v4_src);
  const auto cache = quantize_cache(k4_src, v4_src, c.H, r.w4_S, c.D, c.gs,
                                    c.symmetric);
  const auto q = normal_activations(c.H * c.D, seed + 4);

  DeviceBuffer<__half> q_d(q, "equal bytes upload q");
  DeviceBuffer<__half> k16_d(k16, "equal bytes upload k16");
  DeviceBuffer<__half> v16_d(v16, "equal bytes upload v16");
  DeviceBuffer<uint32_t> qk_d(cache.q_k, "equal bytes upload qk");
  DeviceBuffer<uint32_t> qv_d(cache.q_v, "equal bytes upload qv");
  DeviceBuffer<__half> sk_d(cache.s_k, "equal bytes upload sk");
  DeviceBuffer<__half> sv_d(cache.s_v, "equal bytes upload sv");
  DeviceBuffer<uint32_t> zk_d(cache.symmetric ? 0 : cache.z_k.size(),
                              "equal bytes alloc zk");
  DeviceBuffer<uint32_t> zv_d(cache.symmetric ? 0 : cache.z_v.size(),
                              "equal bytes alloc zv");
  if (!c.symmetric) {
    cuda_check(cudaMemcpy(zk_d.get(), cache.z_k.data(),
                          cache.z_k.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice),
               "equal bytes upload zk");
    cuda_check(cudaMemcpy(zv_d.get(), cache.z_v.data(),
                          cache.z_v.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice),
               "equal bytes upload zv");
  }
  DeviceBuffer<__half> o16_d((size_t)c.H * c.D, "equal bytes alloc o16");
  DeviceBuffer<__half> o4_d((size_t)c.H * c.D, "equal bytes alloc o4");
  DeviceBuffer<__half> ko_d(n4, "equal bytes alloc ko");
  DeviceBuffer<__half> vo_d(n4, "equal bytes alloc vo");

  const DeviceKVW4 dp{c.H,
                      r.w4_S,
                      c.D,
                      c.gs,
                      cache.G,
                      c.symmetric ? 1 : 0,
                      qk_d.get(),
                      sk_d.get(),
                      c.symmetric ? nullptr : zk_d.get(),
                      qv_d.get(),
                      sv_d.get(),
                      c.symmetric ? nullptr : zv_d.get()};
  attention_fp16_flash(q_d.get(), k16_d.get(), v16_d.get(), o16_d.get(), c.H,
                       c.S, c.D);
  cuda_check(cudaDeviceSynchronize(), "equal bytes fp16 correctness");
  attention_w4_flash(dp, q_d.get(), o4_d.get(), 0, ko_d.get(), vo_d.get());
  cuda_check(cudaDeviceSynchronize(), "equal bytes w4 correctness");

  const auto o16 = download(o16_d, (size_t)c.H * c.D);
  const auto o4 = download(o4_d, (size_t)c.H * c.D);
  const auto ko = download(ko_d, n4);
  const auto vo = download(vo_d, n4);
  r.hooks_bitwise = true;
  for (int h = 0; h < c.H; ++h) {
    const auto kref = dequant_head(cache, h, false);
    const auto vref = dequant_head(cache, h, true);
    const size_t off = (size_t)h * r.w4_S * c.D;
    const size_t bytes = (size_t)r.w4_S * c.D * sizeof(__half);
    if (std::memcmp(ko.data() + off, kref.data(), bytes) != 0 ||
        std::memcmp(vo.data() + off, vref.data(), bytes) != 0)
      r.hooks_bitwise = false;
  }

  const auto ref16 = attention_reference_fp16(q, k16, v16, c.H, c.S, c.D);
  const auto ref4_dequantized = attention_reference(q, cache);
  const auto ref4_unquantized = attention_reference_fp16(
      q, k4_unquantized, v4_unquantized, c.H, r.w4_S, c.D);
  r.fp16_vs_reference_rel_l2 = attention_rel_l2(o16, ref16);
  r.w4_vs_dequantized_reference_rel_l2 =
      attention_rel_l2(o4, ref4_dequantized);
  r.w4_vs_unquantized_reference_rel_l2 =
      attention_rel_l2(o4, ref4_unquantized);
  r.w4_cache_quantization_rel_l2 =
      cache_quantization_rel_l2(k4_src, v4_src, cache);

  if (timing_reps == 0) return r;
  if (!r.correctness_pass())
    throw std::runtime_error("equal bytes: correctness gate refused timing");

  auto run16 = [&] {
    const auto t0 = std::chrono::steady_clock::now();
    attention_fp16_flash(q_d.get(), k16_d.get(), v16_d.get(), o16_d.get(), c.H,
                         c.S, c.D);
    cuda_check(cudaDeviceSynchronize(), "equal bytes fp16 timing");
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };
  auto run4 = [&] {
    const auto t0 = std::chrono::steady_clock::now();
    attention_w4_flash(dp, q_d.get(), o4_d.get());
    cuda_check(cudaDeviceSynchronize(), "equal bytes w4 timing");
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };
  for (int rep = -EQUAL_BYTES_TIMING_WARMUPS; rep < timing_reps; ++rep) {
    const bool fp16_first = (rep & 1) == 0;
    const double a = fp16_first ? run16() : run4();
    const double b = fp16_first ? run4() : run16();
    if (rep >= 0) {
      r.fp16_ms.push_back(fp16_first ? a : b);
      r.w4_ms.push_back(fp16_first ? b : a);
    }
  }
  return r;
}

}  // namespace w4::kv
