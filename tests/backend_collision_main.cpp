/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Calls both entry points the way a dispatcher may: each decides for itself
// whether this CPU can run it. The baseline one must run and print the same
// hash whatever it is linked with. The wide one must either refuse and leave
// its output alone, or give the baseline's results bit for bit. Built with
// -DBASE_ONLY for the control, which has no wide backend in it.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

bool entry_base(const float*, const float*, float*, size_t);
bool entry_wide(const float*, const float*, float*, size_t);

namespace {

constexpr size_t kInputs = 64; // a multiple of every lane count
constexpr size_t kKernels = 37;
constexpr size_t kResults = kInputs * kKernels;

// Every NaN counts as the same value: backends may differ in its bits.
uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  return f != f ? 0x7fc00000u : u;
}

} // namespace

int main() {
  static float a[kInputs], b[kInputs], base[kResults], wide[kResults];
  for (size_t i = 0; i < kInputs; ++i) {
    a[i] = 0.5f + 0.25f * static_cast<float>(i);
    b[i] = 0.125f + 0.5f * static_cast<float>(i % 7);
  }
  for (size_t i = 0; i < kResults; ++i) {
    base[i] = wide[i] = -777.0f;
  }

  if (!entry_base(a, b, base, kInputs)) {
    std::printf("FAIL: the baseline entry point refused to run\n");
    return 1;
  }
  uint64_t hash = 1469598103934665603ull;
  for (size_t i = 0; i < kResults; ++i) {
    hash = (hash ^ bits(base[i])) * 1099511628211ull;
  }
  std::printf("baseline results: %016llx\n", static_cast<unsigned long long>(hash));

#if !defined(BASE_ONLY)
  const bool ran = entry_wide(a, b, wide, kInputs);
  size_t bad = 0;
  for (size_t i = 0; i < kResults; ++i) {
    bad += ran ? bits(wide[i]) != bits(base[i]) : wide[i] != -777.0f;
  }
  if (ran) {
    std::printf("wide entry point ran: %zu of %zu results differ from the baseline's\n", bad, kResults);
  } else {
    std::printf("wide entry point refused, as this CPU cannot run it: %zu results written\n", bad);
  }
  if (bad != 0) {
    std::printf("FAIL\n");
    return 1;
  }
#endif
  return 0;
}
