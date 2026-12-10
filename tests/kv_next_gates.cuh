#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "w4/kvequalbytes.cuh"
#include "w4/kvpaged.hpp"

namespace w4::test {

struct KVNextStats {
  int checks = 0;
  int fails = 0;
  int equal_bytes_cases = 0;
  int paged_cases = 0;
  int prefix_views = 0;
  double worst_fp16_ref = 0.0;
  double worst_w4_ref = 0.0;
  double worst_w4_accuracy = 0.0;
  double worst_cache_quant = 0.0;
  double worst_prefix_ref = 0.0;
};

inline void next_expect(KVNextStats& s, bool ok, const char* name) {
  ++s.checks;
  if (!ok) {
    ++s.fails;
    std::printf("FAIL %s\n", name);
  }
}

inline void run_equal_bytes_gates(KVNextStats& s) {
  const std::vector<w4::kv::EqualBytesShape> shapes = {
      {2, 17, 64, 32, true},
      {2, 65, 64, 32, false},  // W4 S=260 crosses a flash tile
      {1, 17, 44, 24, true},   // nominal equality with packed-row padding
  };
  for (size_t i = 0; i < shapes.size(); ++i) {
    const auto& c = shapes[i];
    const auto r = w4::kv::run_equal_bytes_experiment(
        c, 0xE4B17E5ULL + (uint64_t)i * 7919);
    ++s.equal_bytes_cases;
    s.worst_fp16_ref = std::max(s.worst_fp16_ref, r.fp16_vs_reference_rel_l2);
    s.worst_w4_ref =
        std::max(s.worst_w4_ref, r.w4_vs_dequantized_reference_rel_l2);
    s.worst_w4_accuracy = std::max(
        s.worst_w4_accuracy, r.w4_vs_unquantized_reference_rel_l2);
    s.worst_cache_quant =
        std::max(s.worst_cache_quant, r.w4_cache_quantization_rel_l2);

    next_expect(s, r.bytes.internally_consistent() &&
                       r.bytes.nominal_payload_equal(),
                "equal bytes nominal payload/accounting");
    next_expect(s,
                r.bytes.packed_payload_equal() == (c.D % 8 == 0) &&
                    !r.bytes.total_cache_equal(),
                "equal bytes packed vs total distinction");
    next_expect(s, r.hooks_bitwise, "equal bytes W4 K/V hooks bitwise");
    next_expect(s, r.fp16_vs_reference_rel_l2 <=
                       w4::kv::EQUAL_BYTES_FP16_REF_TOL,
                "equal bytes FP16 flash vs FP64 reference");
    next_expect(s, r.w4_vs_dequantized_reference_rel_l2 <=
                       w4::kv::EQUAL_BYTES_W4_REF_TOL,
                "equal bytes W4 flash vs FP64 dequantized reference");
    next_expect(s, r.w4_vs_unquantized_reference_rel_l2 <=
                       w4::kv::EQUAL_BYTES_W4_ACCURACY_TOL,
                "equal bytes W4 end-to-end accuracy");
    next_expect(s, r.w4_cache_quantization_rel_l2 <=
                       w4::kv::EQUAL_BYTES_CACHE_QUANT_TOL,
                "equal bytes W4 cache quantization accuracy");
    std::printf(
        "equal bytes H=%d S=%d W4_S=%d D=%d gs=%d %s: payload=%zu/%zu "
        "packed=%zu scales=%zu zeros=%zu total=%zu/%zu hooks=%d "
        "fp16_ref=%.3e w4_ref=%.3e w4_accuracy=%.3e cache_quant=%.3e\n",
        c.H, c.S, r.w4_S, c.D, c.gs, c.symmetric ? "sym" : "asym",
        r.bytes.fp16_nominal_payload, r.bytes.w4_nominal_payload,
        r.bytes.w4_packed_codes, r.bytes.w4_scales, r.bytes.w4_zero_points,
        r.bytes.fp16_cache_total, r.bytes.w4_cache_total,
        r.hooks_bitwise ? 1 : 0, r.fp16_vs_reference_rel_l2,
        r.w4_vs_dequantized_reference_rel_l2,
        r.w4_vs_unquantized_reference_rel_l2,
        r.w4_cache_quantization_rel_l2);
  }

  const auto exact = w4::kv::equal_bytes_accounting({2, 17, 64, 32, true});
  next_expect(s,
              exact.fp16_nominal_payload == 8704 &&
                  exact.w4_nominal_payload == 8704 &&
                  exact.w4_packed_codes == 8704 && exact.w4_scales == 1088 &&
                  exact.w4_zero_points == 0 && exact.w4_cache_total == 9792 &&
                  exact.fp16_split_s_partials == 528 &&
                  exact.w4_split_s_partials == 528,
              "equal bytes hand accounting");

  auto throws_invalid = [](auto&& f) {
    try {
      f();
    } catch (const std::invalid_argument&) {
      return true;
    } catch (...) {
    }
    return false;
  };
  next_expect(s,
              throws_invalid([] {
                w4::kv::equal_bytes_accounting({1, 0, 64, 32, true});
              }),
              "equal bytes S=0");
  next_expect(s,
              throws_invalid([] {
                w4::kv::equal_bytes_accounting({1, 4, 513, 32, true});
              }),
              "equal bytes D bound");
  next_expect(s,
              throws_invalid([] {
                w4::kv::equal_bytes_accounting({1, 4, 64, 7, true});
              }),
              "equal bytes gs=7");
  next_expect(s,
              throws_invalid([] {
                w4::kv::equal_bytes_accounting({1, 4194241, 64, 32, true});
              }),
              "equal bytes 4*S tile-grid bound");
  next_expect(s,
              throws_invalid([] {
                w4::kv::equal_bytes_accounting(
                    {INT_MAX, 4194240, 512, 8, true});
              }),
              "equal bytes source/index bound");
}

struct PagedComparison {
  bool outputs_bitwise = false;
  bool hooks_auto_generic_bitwise = true;
  bool hooks_reference_bitwise = true;
  std::vector<__half> automatic_output;
};

inline PagedComparison compare_paged_paths(const w4::kv::KVCacheW4& contiguous,
                                           const w4::kv::KVCacheW4Paged& pool,
                                           const std::vector<int>& bt,
                                           const std::vector<__half>& q,
                                           bool check_hooks) {
  using w4::kv::equal_bytes_detail::DeviceBuffer;
  using w4::kv::equal_bytes_detail::download;
  const int H = contiguous.H, S = contiguous.S, D = contiguous.D;
  const int ne = H * S * D;
  DeviceBuffer<uint32_t> qk_d(pool.q_k, "next paged upload qk");
  DeviceBuffer<uint32_t> qv_d(pool.q_v, "next paged upload qv");
  DeviceBuffer<__half> sk_d(pool.s_k, "next paged upload sk");
  DeviceBuffer<__half> sv_d(pool.s_v, "next paged upload sv");
  DeviceBuffer<uint32_t> zk_d(pool.z_k, "next paged upload zk");
  DeviceBuffer<uint32_t> zv_d(pool.z_v, "next paged upload zv");
  DeviceBuffer<int> bt_d(bt, "next paged upload bt");
  DeviceBuffer<__half> q_d(q, "next paged upload q");
  DeviceBuffer<__half> og_d((size_t)H * D, "next paged alloc generic");
  DeviceBuffer<__half> oa_d((size_t)H * D, "next paged alloc automatic");
  DeviceBuffer<__half> kg_d(check_hooks ? ne : 0, "next paged alloc kg");
  DeviceBuffer<__half> vg_d(check_hooks ? ne : 0, "next paged alloc vg");
  DeviceBuffer<__half> ka_d(check_hooks ? ne : 0, "next paged alloc ka");
  DeviceBuffer<__half> va_d(check_hooks ? ne : 0, "next paged alloc va");

  const w4::gpu::DeviceKVW4 dp{H,
                               S,
                               D,
                               contiguous.gs,
                               contiguous.G,
                               contiguous.symmetric ? 1 : 0,
                               qk_d.get(),
                               sk_d.get(),
                               contiguous.symmetric ? nullptr : zk_d.get(),
                               qv_d.get(),
                               sv_d.get(),
                               contiguous.symmetric ? nullptr : zv_d.get()};
  w4::gpu::attention_w4_flash_paged_generic(
      dp, bt_d.get(), pool.page, pool.npages, q_d.get(), og_d.get(), 0,
      kg_d.get(), vg_d.get());
  w4::gpu::cuda_check(cudaDeviceSynchronize(), "next paged generic");
  w4::gpu::attention_w4_flash_paged(dp, bt_d.get(), pool.page, pool.npages,
                                    q_d.get(), oa_d.get(), 0, ka_d.get(),
                                    va_d.get());
  w4::gpu::cuda_check(cudaDeviceSynchronize(), "next paged automatic");

  PagedComparison result;
  const auto og = download(og_d, (size_t)H * D);
  result.automatic_output = download(oa_d, (size_t)H * D);
  result.outputs_bitwise =
      std::memcmp(og.data(), result.automatic_output.data(),
                  (size_t)H * D * sizeof(__half)) == 0;
  if (check_hooks) {
    const auto kg = download(kg_d, ne);
    const auto vg = download(vg_d, ne);
    const auto ka = download(ka_d, ne);
    const auto va = download(va_d, ne);
    const size_t bytes = (size_t)ne * sizeof(__half);
    result.hooks_auto_generic_bitwise =
        std::memcmp(kg.data(), ka.data(), bytes) == 0 &&
        std::memcmp(vg.data(), va.data(), bytes) == 0;
    for (int h = 0; h < H; ++h) {
      const auto kref = w4::kv::dequant_head(contiguous, h, false);
      const auto vref = w4::kv::dequant_head(contiguous, h, true);
      const size_t off = (size_t)h * S * D;
      const size_t head_bytes = (size_t)S * D * sizeof(__half);
      if (std::memcmp(ka.data() + off, kref.data(), head_bytes) != 0 ||
          std::memcmp(va.data() + off, vref.data(), head_bytes) != 0)
        result.hooks_reference_bitwise = false;
    }
  }
  return result;
}

inline void run_paged_pow2_gates(KVNextStats& s) {
  struct Cfg {
    int H, S, D, gs, page;
    bool shuffled, symmetric;
  };
  const std::vector<Cfg> cfgs = {
      {2, 37, 64, 32, 1, false, true},
      {2, 65, 40, 8, 2, true, false},
      {2, 517, 64, 32, 4, true, false},
      {2, 300, 96, 32, 16, true, true},
      {2, 300, 96, 32, 16, false, false},
      {1, 1000, 128, 64, 32, true, true},
      {3, 65, 40, 8, 64, false, false},
      {1, 5000, 64, 32, 256, true, true},
      {2, 517, 64, 32, 24, true, true},   // generic fallback
      {2, 300, 96, 32, 48, false, false}, // generic fallback, in order
  };
  for (size_t i = 0; i < cfgs.size(); ++i) {
    const auto& c = cfgs[i];
    const uint64_t seed = 0x9A6E0ULL + (uint64_t)i * 977;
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
    const auto pc = w4::kv::paged_from_contiguous(cc, c.page, bt);
    const auto r = compare_paged_paths(cc, pc, bt, q, true);
    ++s.paged_cases;
    next_expect(s, r.outputs_bitwise, "paged generic vs automatic bitwise");
    next_expect(s, r.hooks_auto_generic_bitwise,
                "paged generic vs automatic K/V hooks bitwise");
    next_expect(s, r.hooks_reference_bitwise,
                "paged automatic K/V hooks vs host reference");
    std::printf(
        "paged H=%d S=%d D=%d page=%d %s %s: output=%d hooks=%d ref=%d\n",
        c.H, c.S, c.D, c.page, c.shuffled ? "shuffled" : "in-order",
        c.symmetric ? "sym" : "asym", r.outputs_bitwise ? 1 : 0,
        r.hooks_auto_generic_bitwise ? 1 : 0,
        r.hooks_reference_bitwise ? 1 : 0);
  }

  // Both sequences decode from one physical pool. The short sequence's table
  // is a prefix of the long sequence's table and allocates no additional page.
  const int H = 2, S1 = 200, S2 = 520, D = 64, gs = 32, page = 32;
  for (const bool symmetric : {true, false}) {
    for (const bool shuffled : {true, false}) {
      const uint64_t seed = symmetric ? 0xBEEF : 0xBEE0;
      const auto k_src = w4::normal_weights(H * S2 * D, seed);
      const auto v_src = w4::normal_weights(H * S2 * D, seed + 1);
      const auto ccB =
          w4::kv::quantize_cache(k_src, v_src, H, S2, D, gs, symmetric);
      const int npages = (S2 + page - 1) / page;
      std::vector<int> btB(npages);
      std::iota(btB.begin(), btB.end(), 0);
      if (shuffled) {
        std::mt19937_64 shuf(0xCAFE + (symmetric ? 0 : 1));
        std::shuffle(btB.begin(), btB.end(), shuf);
      }
      const auto pcB = w4::kv::paged_from_contiguous(ccB, page, btB);
      const auto q = w4::normal_activations(H * D, seed + 2);
      const auto rB = compare_paged_paths(ccB, pcB, btB, q, false);
      ++s.prefix_views;
      next_expect(s, rB.outputs_bitwise, "prefix long generic vs automatic");
      const auto refB = w4::kv::attention_reference(q, ccB);
      const double relB = w4::kv::attention_rel_l2(rB.automatic_output, refB);
      s.worst_prefix_ref = std::max(s.worst_prefix_ref, relB);
      next_expect(s, relB <= 1e-3, "prefix long output vs FP64 reference");

      std::vector<double> kA((size_t)H * S1 * D), vA((size_t)H * S1 * D);
      for (int h = 0; h < H; ++h) {
        std::copy_n(k_src.begin() + (size_t)h * S2 * D, (size_t)S1 * D,
                    kA.begin() + (size_t)h * S1 * D);
        std::copy_n(v_src.begin() + (size_t)h * S2 * D, (size_t)S1 * D,
                    vA.begin() + (size_t)h * S1 * D);
      }
      const auto ccA =
          w4::kv::quantize_cache(kA, vA, H, S1, D, gs, symmetric);
      const int na = (S1 + page - 1) / page;
      const std::vector<int> btA(btB.begin(), btB.begin() + na);
      auto pcA = pcB;
      pcA.S = S1;
      pcA.block_table = btA;
      const auto rA = compare_paged_paths(ccA, pcA, btA, q, false);
      ++s.prefix_views;
      next_expect(s, rA.outputs_bitwise, "prefix short generic vs automatic");
      const auto refA = w4::kv::attention_reference(q, ccA);
      const double relA = w4::kv::attention_rel_l2(rA.automatic_output, refA);
      s.worst_prefix_ref = std::max(s.worst_prefix_ref, relA);
      next_expect(s, relA <= 1e-3, "prefix short output vs FP64 reference");
    }
  }

  auto throws_invalid = [](auto&& f) {
    try {
      f();
    } catch (const std::invalid_argument&) {
      return true;
    } catch (...) {
    }
    return false;
  };
  const w4::gpu::DeviceKVW4 pk{1, 4, 8, 8, 1, 1, (const uint32_t*)1,
                               (const __half*)1, nullptr, (const uint32_t*)1,
                               (const __half*)1, nullptr};
  const int* btp = (const int*)1;
  __half* out = (__half*)1;
  next_expect(s,
              throws_invalid([&] {
                w4::gpu::attention_w4_flash_paged(pk, btp, 0, 1, out, out);
              }),
              "paged fast-path page=0");
  next_expect(s,
              throws_invalid([&] {
                w4::gpu::attention_w4_flash_paged(pk, btp, -2, 1, out, out);
              }),
              "paged fast-path negative page");
  next_expect(s,
              throws_invalid([&] {
                w4::gpu::attention_w4_flash_paged(pk, btp, 16, 0, out, out);
              }),
              "paged fast-path npages=0");
  next_expect(s,
              throws_invalid([&] {
                w4::gpu::attention_w4_flash_paged(pk, nullptr, 16, 1, out, out);
              }),
              "paged fast-path null block table");
  next_expect(s,
              throws_invalid([&] {
                w4::gpu::attention_w4_flash_paged(pk, btp, 16, 1, nullptr, out);
              }),
              "paged fast-path null query");
  next_expect(s,
              throws_invalid([&] {
                w4::gpu::attention_w4_flash_paged_generic(pk, btp, 16, 1, out,
                                                          nullptr);
              }),
              "paged generic null output");
  next_expect(s,
              throws_invalid([&] {
                w4::gpu::attention_w4_flash_paged(pk, btp, 1 << 30, 2, out,
                                                  out);
              }),
              "paged pow2 pool-row overflow before shift");
  next_expect(s,
              throws_invalid([&] {
                w4::gpu::attention_w4_flash_paged(pk, btp, INT_MAX, INT_MAX,
                                                  out, out);
              }),
              "paged extreme geometry overflow guard");
  next_expect(s,
              throws_invalid([&] {
                w4::gpu::attention_w4_flash_paged_generic(pk, btp, 0, 1, out,
                                                          out);
              }),
              "paged generic page=0 contract");
}

inline KVNextStats run_kv_next_gates() {
  KVNextStats s;
  run_equal_bytes_gates(s);
  run_paged_pow2_gates(s);
  std::printf(
      "kv_next: %d checks, %d failures; equal-bytes cases=%d paged cases=%d "
      "prefix views=%d; worst fp16_ref=%.3e w4_ref=%.3e "
      "w4_accuracy=%.3e cache_quant=%.3e prefix_ref=%.3e\n",
      s.checks, s.fails, s.equal_bytes_cases, s.paged_cases, s.prefix_views,
      s.worst_fp16_ref, s.worst_w4_ref, s.worst_w4_accuracy,
      s.worst_cache_quant, s.worst_prefix_ref);
  return s;
}

}  // namespace w4::test
