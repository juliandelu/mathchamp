/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <arm_neon.h>

#include "../vec_base.h"

namespace mathlib {
inline namespace MATHLIB_ABI {

template <>
class Vec<uint32_t> {
 private:
  uint32x4_t values;

 public:
  using value_type = uint32_t;
  static constexpr int size() {
    return 4;
  }
  Vec() : values(vdupq_n_u32(0)) {}
  Vec(uint32x4_t v) : values(v) {}
  Vec(uint32_t val) : values(vdupq_n_u32(val)) {}
  operator uint32x4_t() const {
    return values;
  }
  static Vec loadu(const void* ptr) {
    return vld1q_u32(reinterpret_cast<const uint32_t*>(ptr));
  }
  value_type operator[](int i) const {
    return reinterpret_cast<const value_type*>(&values)[i];
  }
  value_type& operator[](int i) {
    return reinterpret_cast<value_type*>(&values)[i];
  }
  void store(void* ptr) const {
    vst1q_u32(reinterpret_cast<uint32_t*>(ptr), values);
  }
  static Vec blendv(const Vec& a, const Vec& b, const Vec& mask) {
    return vbslq_u32(mask.values, b.values, a.values);
  }
};

inline Vec<uint32_t> operator+(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return vaddq_u32(a, b);
}

inline Vec<uint32_t> operator-(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return vsubq_u32(a, b);
}

inline Vec<uint32_t> operator&(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return vandq_u32(a, b);
}

inline Vec<uint32_t> operator|(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return vorrq_u32(a, b);
}

inline Vec<uint32_t> operator^(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return veorq_u32(a, b);
}

inline Vec<uint32_t> operator~(const Vec<uint32_t>& a) {
  return vmvnq_u32(a);
}

inline Vec<uint32_t> operator==(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return vceqq_u32(a, b);
}

inline Vec<uint32_t> operator!=(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return vmvnq_u32(vceqq_u32(a, b));
}

inline Vec<uint32_t> operator<(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return vcltq_u32(a, b);
}

inline Vec<uint32_t> operator<=(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return vcleq_u32(a, b);
}

inline Vec<uint32_t> operator>(const Vec<uint32_t>& a, const Vec<uint32_t>& b) {
  return vcgtq_u32(a, b);
}

inline Vec<uint32_t> operator>=(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return vcgeq_u32(a, b);
}

// Shift counts must be in [0, 32).
inline Vec<uint32_t> operator<<(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return vshlq_u32(a, vreinterpretq_s32_u32(b));
}

inline Vec<uint32_t> operator>>(
    const Vec<uint32_t>& a,
    const Vec<uint32_t>& b) {
  return vshlq_u32(a, vnegq_s32(vreinterpretq_s32_u32(b)));
}

} // namespace MATHLIB_ABI
} // namespace mathlib
