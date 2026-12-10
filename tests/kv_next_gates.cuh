#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "w4/kvequalbytes.cuh"

namespace w4::test {

struct KVNextStats {
  int checks = 0;
  int fails = 0;
  int equal_bytes_cases = 0;
  double worst_fp16_ref = 0.0;
  double worst_w4_ref = 0.0;
  double worst_w4_accuracy = 0.0;
  double worst_cache_quant = 0.0;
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

inline KVNextStats run_kv_next_gates() {
  KVNextStats s;
  run_equal_bytes_gates(s);
  std::printf(
      "kv_next: %d checks, %d failures; equal-bytes cases=%d; "
      "worst fp16_ref=%.3e w4_ref=%.3e w4_accuracy=%.3e cache_quant=%.3e\n",
      s.checks, s.fails, s.equal_bytes_cases, s.worst_fp16_ref, s.worst_w4_ref,
      s.worst_w4_accuracy, s.worst_cache_quant);
  return s;
}

}  // namespace w4::test
