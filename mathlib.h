/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Selects the SIMD backend, then pulls in the math kernels written against it.
//
//   x86-64   AVX2 (needs -mavx2 -mfma). Define MATHLIB_AVX512 for AVX512
//            (needs -mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma).
//   aarch64  NEON. Define MATHLIB_SVE for SVE (needs +sve in -march and
//            -msve-vector-bits=<N>, any supported length).
//
// The CPU_CAPABILITY_* macro set here is what single.h branches on.

// The kernels route NaN and infinity through blends and through scalar
// compares, and the coefficients are tuned to one evaluation order. Under
// -ffast-math the compiler may assume neither value exists and may reorder:
// with -ffinite-math-only clang on aarch64 compiles log() to nothing, and
// the caller's output is left unwritten. Each flag rejected here was
// measured to change results.
//
// This catches what the compiler defines a macro for, which is not
// everything:
//   GCC    everything measured to change results.
//   clang  -ffast-math, -Ofast and -ffinite-math-only; on aarch64 also
//          -funsafe-math-optimizations, -ffast-math -fno-finite-math-only
//          and -ffp-model=fast, through __ARM_FP_FAST.
// Clang defines nothing for -fno-honor-nans, -fno-honor-infinities,
// -fno-signed-zeros, -fassociative-math or -ffp-contract=fast given on their
// own, nor on x86-64 for -funsafe-math-optimizations, and all of those
// change results too: they cannot be refused here.
#if defined(__FAST_MATH__) || \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) || \
    defined(__ASSOCIATIVE_MATH__) || defined(__NO_SIGNED_ZEROS__) || \
    defined(__ARM_FP_FAST)
#error "mathlib needs IEEE semantics: build without -ffast-math, -Ofast, \
-ffinite-math-only, -funsafe-math-optimizations, -fassociative-math, \
-fno-signed-zeros, -ffp-model=fast"
#endif

#if defined(__x86_64__) || defined(_M_X64)
#if defined(MATHLIB_AVX512)
#if !defined(__AVX512F__) || !defined(__AVX512BW__) || \
    !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__FMA__)
#error "MATHLIB_AVX512 needs -mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma"
#endif
#define CPU_CAPABILITY_AVX512
#else
#if !defined(__AVX2__) || !defined(__FMA__)
#error "mathlib needs -mavx2 -mfma on x86-64"
#endif
#define CPU_CAPABILITY_AVX2
#endif
#elif defined(__aarch64__)
#if defined(MATHLIB_SVE)
#if !defined(__ARM_FEATURE_SVE)
#error "MATHLIB_SVE needs an SVE target, e.g. -march=armv8.2-a+sve"
#endif
#if !defined(__ARM_FEATURE_SVE_BITS) || __ARM_FEATURE_SVE_BITS == 0
#error "MATHLIB_SVE needs a fixed vector length: -msve-vector-bits=<N>"
#endif
#define CPU_CAPABILITY_SVE
#else
#define CPU_CAPABILITY_NEON
#endif
#else
#error "mathlib supports x86-64 (AVX2, AVX512) and aarch64 (NEON, SVE)"
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "vec_base.h"
#include "vec_n.h"

#if defined(CPU_CAPABILITY_AVX512)
#include "avx512/cast.h"
#include "avx512/convert.h"
#include "avx512/double.h"
#include "avx512/float.h"
#include "avx512/int.h"
#elif defined(CPU_CAPABILITY_AVX2)
#include "avx2/cast.h"
#include "avx2/convert.h"
#include "avx2/double.h"
#include "avx2/float.h"
#include "avx2/int.h"
#elif defined(CPU_CAPABILITY_SVE)
#include "sve/cast.h"
#include "sve/convert.h"
#include "sve/double.h"
#include "sve/float.h"
#include "sve/int.h"
#elif defined(CPU_CAPABILITY_NEON)
#include "neon/cast.h"
#include "neon/convert.h"
#include "neon/double.h"
#include "neon/float.h"
#include "neon/int.h"
#include "neon/uint.h"
#endif

// single.h is written without a namespace of its own and every header it
// needs is already included above, so it is placed in mathlib's here.
namespace mathlib {
#include "math/single.h"
} // namespace mathlib
