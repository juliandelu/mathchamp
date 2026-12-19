/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

// Has no arm_sve.h and no fixed vector length in it, so the NEON backend can
// include it too when it is built for a CPU with SVE.

namespace mathlib {
inline namespace MATHLIB_ABI {

// The vector length the CPU is running at, in bits, or 0 if it has no SVE.
// Read with RDVL because svcntb() cannot see a mismatch: under
// -msve-vector-bits the compiler folds it to the compiled length. Linux and
// macOS are asked first whether the CPU has SVE at all; elsewhere RDVL is
// executed unconditionally.
inline int sve_runtime_bits() {
#if defined(__linux__)
  if ((getauxval(AT_HWCAP) & (1ul << 22)) == 0) { // HWCAP_SVE
    return 0;
  }
#elif defined(__APPLE__)
  int has = 0;
  size_t size = sizeof has;
  if (sysctlbyname("hw.optional.arm.FEAT_SVE", &has, &size, nullptr, 0) != 0 ||
      has == 0) {
    return 0;
  }
#endif
  // volatile, or the compiler hoists RDVL above the check and selects on the
  // result afterwards, which is an illegal instruction without SVE.
  uint64_t bytes;
  __asm__ volatile("rdvl %0, #1" : "=r"(bytes));
  return static_cast<int>(bytes * 8);
}

} // namespace MATHLIB_ABI
} // namespace mathlib
