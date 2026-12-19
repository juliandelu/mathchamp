/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The SVE half of sve_vl_mismatch: the only file of that test compiled with
// -msve-vector-bits. Everything that measures the damage lives in the other
// file, built without SVE flags, so that the measurement itself cannot be
// miscompiled by the wrong vector length.

#include <cstddef>

#include "../tools/functions.h"

extern "C" {

int sve_test_compiled_bits() {
  return mathlib::kSveBits;
}

int sve_test_runtime_bits() {
  return mathlib::sve_runtime_bits();
}

// What a caller reading the vector length the documented ACLE way would see.
int sve_test_svcntb_bits() {
  return static_cast<int>(svcntb() * 8);
}

int sve_test_backend_usable() {
  return mathlib::backend_usable();
}

// out[i] = floor(in[i]) for n elements, through tools' apply().
void sve_test_floor(const float* in, float* out, size_t n) {
  mathlib::tools::apply<1>(
      [](mathlib::Vec<float> x, mathlib::Vec<float>) { return x.floor(); },
      in,
      in,
      out,
      n);
}

} // extern "C"
