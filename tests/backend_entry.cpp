/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// One backend's entry point, as a runtime-dispatching caller would build it:
// this file is compiled once per backend with -DENTRY=<name> and that
// backend's flags, and the objects are linked into one binary. See
// backend_collision.sh.

#include <cstddef>

#include "../mathlib.h"

// n must be a multiple of the lane count. Does nothing on a CPU that cannot
// run this backend.
void ENTRY(const float* a, float* out, size_t n) {
  if (!mathlib::backend_usable()) {
    return;
  }
  const size_t lanes = mathlib::Vec<float>::size();
  for (size_t i = 0; i + lanes <= n; i += lanes) {
    const auto v = mathlib::Vec<float>::loadu(a + i);
    (v.expm1() + v.lgamma() + v.igamma(v)).store(out + i);
  }
}
