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

// Every backend defines the same names with a different Vec layout, so each
// gets its own inline namespace. Two backends can then be linked into one
// binary (runtime dispatch) without the linker merging their functions.
#define MATHLIB_ABI_CAT_(a, b) a##b
#define MATHLIB_ABI_CAT(a, b) MATHLIB_ABI_CAT_(a, b)
#if defined(CPU_CAPABILITY_AVX512)
#define MATHLIB_ABI abi_avx512
#elif defined(CPU_CAPABILITY_AVX2)
#define MATHLIB_ABI abi_avx2
#elif defined(CPU_CAPABILITY_SVE)
#define MATHLIB_ABI MATHLIB_ABI_CAT(abi_sve, __ARM_FEATURE_SVE_BITS)
#elif defined(__ARM_FEATURE_SVE)
// NEON built for a CPU with SVE. The compiler may use SVE instructions
// anywhere in it, and with clang the fused multiply-adds are written with
// them (see neon/float.h), so it must not be merged with plain NEON, nor,
// if -msve-vector-bits fixed a length, with a build for another length.
#if defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS != 0
#define MATHLIB_ABI MATHLIB_ABI_CAT(abi_neon_sve, __ARM_FEATURE_SVE_BITS)
#else
#define MATHLIB_ABI abi_neon_sve
#endif
#else
#define MATHLIB_ABI abi_neon
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(_MSC_VER) && \
    (defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512))
#include <intrin.h> // __cpuid, __cpuidex, _xgetbv: see backend_usable()
#endif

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
inline namespace MATHLIB_ABI {
#include "math/single.h"

#if defined(_MSC_VER) && \
    (defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512))
// What __builtin_cpu_supports answers below, read from CPUID and XCR0 by
// hand. MSVC has no such builtin, and clang-cl compiles it into a reference
// to __cpu_model, which lives in a runtime library that clang-cl does not
// link (lld-link: undefined symbol: __cpu_model).
inline bool x86_backend_usable(bool avx512) {
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) {
    return false;
  }
  __cpuid(r, 1);
  const unsigned ecx1 = static_cast<unsigned>(r[2]);
  // FMA (bit 12), OSXSAVE (27, or XGETBV itself is illegal) and AVX (28).
  const unsigned need1 = (1u << 12) | (1u << 27) | (1u << 28);
  if ((ecx1 & need1) != need1) {
    return false;
  }
  // The OS must save the registers too: XMM and YMM (bits 1 and 2 of XCR0),
  // and for AVX512 the mask registers and both halves of ZMM (5, 6 and 7).
  const unsigned long long xcr0 = _xgetbv(0);
  const unsigned long long need_os = avx512 ? 0xe6 : 0x06;
  if ((xcr0 & need_os) != need_os) {
    return false;
  }
  __cpuidex(r, 7, 0);
  const unsigned ebx7 = static_cast<unsigned>(r[1]);
  // AVX2 (bit 5); AVX512F (16), DQ (17), BW (30) and VL (31).
  const unsigned need7 = avx512
      ? (1u << 5) | (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31)
      : (1u << 5);
  return (ebx7 & need7) == need7;
}
#endif

// True if this CPU, as the process is running on it now, can execute the
// backend this translation unit was compiled for. Nothing else in mathlib
// checks: call it once before the first kernel, and do not use Vec if it
// returns false. It is inside the backend's namespace like everything else,
// so with several backends linked in each answers for its own.
//
// Call it from a function that does not itself use Vec, and that the
// function using Vec is not inlined into. A function with a Vec in it may
// execute the extension before its first statement: on SVE the compiler sets
// up the stack frame with ADDVL, so a check written at the top of such a
// function is reached only after the illegal instruction. This cannot help
// with that, nor with a whole program built for the extension, whose startup
// code may use it before main().
//
// It covers the instruction sets mathlib selects a backend by. Other -m
// flags (an AVX2 build with -mavx512vl, say) let the compiler use more than
// that, and are not checked: build each backend with one set of flags.
//
// For SVE this is also the only thing that notices a vector length other
// than -msve-vector-bits. Vec's size, the lane count and every loop stride
// are the compiled length, while loads and stores move the length the CPU is
// running at, so a mismatch reads and writes out of bounds.
inline bool backend_usable() {
#if defined(CPU_CAPABILITY_AVX512)
#if defined(_MSC_VER)
  return x86_backend_usable(true);
#else
  return __builtin_cpu_supports("avx512f") &&
      __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("avx512vl") &&
      __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("fma");
#endif
#elif defined(CPU_CAPABILITY_AVX2)
#if defined(_MSC_VER)
  return x86_backend_usable(false);
#else
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#elif defined(CPU_CAPABILITY_SVE)
  return sve_runtime_bits() == kSveBits;
#elif defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS != 0
  // NEON built for a CPU with SVE of one length: wherever the compiler uses
  // SVE it has assumed that length.
  return sve_runtime_bits() == __ARM_FEATURE_SVE_BITS;
#elif defined(__ARM_FEATURE_SVE)
  // NEON built for a CPU with SVE: any vector length will do.
  return sve_runtime_bits() != 0;
#else
  return true;
#endif
}

} // namespace MATHLIB_ABI
} // namespace mathlib
