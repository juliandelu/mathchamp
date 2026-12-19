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
#include "double.h"
#include "float.h"
#include "int.h"
#include "uint.h"

namespace mathlib {
inline namespace MATHLIB_ABI {

#define MATHLIB_NEON_CAST(dst_t, dst_prefix, src_t, src_prefix) \
  template <>                                                   \
  struct CastImpl<dst_t, src_t> {                               \
    static inline Vec<dst_t> apply(const Vec<src_t>& src) {     \
      return vreinterpretq_##dst_prefix##_##src_prefix(src);    \
    }                                                           \
  };

MATHLIB_NEON_CAST(float, f32, int32_t, s32)
MATHLIB_NEON_CAST(float, f32, uint32_t, u32)
MATHLIB_NEON_CAST(int32_t, s32, float, f32)
MATHLIB_NEON_CAST(int32_t, s32, uint32_t, u32)
MATHLIB_NEON_CAST(uint32_t, u32, float, f32)
MATHLIB_NEON_CAST(uint32_t, u32, int32_t, s32)
MATHLIB_NEON_CAST(double, f64, int64_t, s64)
MATHLIB_NEON_CAST(int64_t, s64, double, f64)
#undef MATHLIB_NEON_CAST

} // namespace MATHLIB_ABI
} // namespace mathlib
