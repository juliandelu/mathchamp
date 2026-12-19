/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// What happens when an SVE build of mathlib runs at a vector length other
// than the -msve-vector-bits it was compiled for. Link with sve_vl_kernel.cpp
// (see run_sve_matrix.sh) and run under each length:
//
//   qemu-aarch64 -cpu max,sve-default-vector-length=<bytes> ./sve_vl_mismatch
//
// One kernel (floor) runs over a buffer whose length is a multiple of the
// compiled lane count plus one, with canaries behind the output. This file
// is built WITHOUT SVE flags: it only fills buffers and inspects them.
//
// Exits 0 when the lengths agree and nothing is violated, and 3 when
// backend_usable() refuses before any kernel runs. With --skip-guard the
// kernel runs anyway, to show the damage: exit 1, or a crash.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
int sve_test_compiled_bits();
int sve_test_runtime_bits();
int sve_test_svcntb_bits();
int sve_test_backend_usable();
void sve_test_floor(const float* in, float* out, size_t n);
}

int main(int argc, char** argv) {
  const bool skip_guard = argc > 1 && std::strcmp(argv[1], "--skip-guard") == 0;
  const int compiled = sve_test_compiled_bits();
  const int runtime = sve_test_runtime_bits();
  std::printf(
      "compiled for %d bits, running at %d bits; svcntb() says %d bits\n",
      compiled, runtime, runtime ? sve_test_svcntb_bits() : 0);
  std::fflush(stdout);
  if (!skip_guard && !sve_test_backend_usable()) {
    std::printf("  backend_usable() is false: not running any kernel\n");
    return 3;
  }

  const size_t lanes = static_cast<size_t>(compiled) / 32;
  const size_t n = 5 * lanes + 1;
  const size_t pad = 128; // canary floats behind the output
  const uint32_t canary = 0xDEADBEEF;
  std::vector<float> in(n + pad, 0.0f), out(n + pad);
  for (size_t i = 0; i < n; ++i) {
    in[i] = static_cast<float>(i) + 0.5f;
  }
  for (size_t i = 0; i < n + pad; ++i) {
    std::memcpy(&out[i], &canary, sizeof canary);
  }

  sve_test_floor(in.data(), out.data(), n);

  size_t wrong = 0, unwritten = 0, overwritten = 0, last = 0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t u;
    std::memcpy(&u, &out[i], sizeof u);
    if (u == canary) {
      ++unwritten;
    } else if (out[i] != std::floor(in[i])) {
      ++wrong;
    }
  }
  for (size_t i = n; i < n + pad; ++i) {
    uint32_t u;
    std::memcpy(&u, &out[i], sizeof u);
    if (u != canary) {
      ++overwritten;
      last = i - n + 1;
    }
  }
  std::printf(
      "  of %zu outputs: %zu never written, %zu wrong; %zu floats written "
      "past the end, reaching %zu bytes beyond the buffer\n",
      n, unwritten, wrong, overwritten, last * sizeof(float));
  return unwritten || wrong || overwritten || runtime != compiled;
}
