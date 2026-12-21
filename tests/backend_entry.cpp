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

#include "../tools/functions.h"

namespace {

// Every kernel over a, b into out, 37 * n results. Kept out of ENTRY: see
// there.
[[gnu::noinline]] void run(
    const float* a, const float* b, float* out, size_t n) {
  for (const mathlib::tools::Function& f : mathlib::tools::all_functions()) {
    f.eval(a, b, out, n);
    out += n;
  }
}

} // namespace

// Returns false, and touches nothing, on a CPU that cannot run this backend.
//
// The check and the kernels are in separate functions on purpose. With both
// in one, the compiler sets up that function's frame for the vector code
// before the check runs: for SVE with an ADDVL, an illegal instruction on a
// CPU without SVE, so the function died where it was meant to return.
bool ENTRY(const float* a, const float* b, float* out, size_t n) {
  if (!mathlib::backend_usable()) {
    return false;
  }
  run(a, b, out, n);
  return true;
}
