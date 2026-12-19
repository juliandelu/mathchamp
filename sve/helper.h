/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <arm_sve.h>

#include "runtime.h"

// Written for any SVE vector length. A Vec has to be a sized class member,
// which SVE's sizeless types are not, so the length is fixed at compile time
// with -msve-vector-bits=<N> (128, 256, 512, 1024 or 2048).
#if !defined(__ARM_FEATURE_SVE_BITS) || __ARM_FEATURE_SVE_BITS == 0
#error "mathlib's SVE backend needs -msve-vector-bits=<N>"
#endif

namespace mathlib {
inline namespace MATHLIB_ABI {

constexpr int kSveBits = __ARM_FEATURE_SVE_BITS;

typedef svint32_t sve_reg_int32_t
    __attribute__((arm_sve_vector_bits(kSveBits)));
typedef svint64_t sve_reg_int64_t
    __attribute__((arm_sve_vector_bits(kSveBits)));
typedef svuint32_t sve_reg_uint32_t
    __attribute__((arm_sve_vector_bits(kSveBits)));
typedef svfloat32_t sve_reg_float32_t
    __attribute__((arm_sve_vector_bits(kSveBits)));
typedef svfloat64_t sve_reg_float64_t
    __attribute__((arm_sve_vector_bits(kSveBits)));

} // namespace MATHLIB_ABI
} // namespace mathlib

// single.h's SVE branches name the all-true predicate this way.
#define ptrue svptrue_b8()
