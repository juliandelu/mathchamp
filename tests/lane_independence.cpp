/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Two invariants max_ulp cannot see, because it feeds consecutive bit
// patterns in full vectors:
//
//   1. Lane independence. A kernel's result for x must not depend on what is
//      in the other lanes. The kernels branch on whole-vector predicates
//      (allLe, allGe, igamma_any), so a lane can be routed down a different
//      path by its neighbours; both paths have to agree bit for bit.
//   2. Tail handling. apply() over n elements must write exactly n outputs,
//      equal to the full-vector results, for every n around the lane count.
//
// Exits non-zero on any violation. NaN results compare equal to each other.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "../tools/functions.h"

namespace {

using mathlib::Vec;
using mathlib::tools::Function;

uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  return u;
}

bool same(float a, float b) {
  return (std::isnan(a) && std::isnan(b)) || bits(a) == bits(b);
}

const float kInf = std::numeric_limits<float>::infinity();
const float kNaN = std::numeric_limits<float>::quiet_NaN();

// Values on both sides of every whole-vector threshold in single.h.
const float kValues[] = {
    0.0f,     -0.0f,     1e-45f,   1e-39f,    1.17549435e-38f, 1e-20f,
    1e-6f,    0.1f,      0.25f,    0.49f,     0.5f,            0.51f,
    0.75f,    0.99f,     1.0f,     1.01f,     1.1f,            1.5f,
    1.99f,    2.0f,      2.01f,    3.0f,      4.0f,            5.5f,
    9.0f,     10.0f,     19.5f,    20.5f,     25.0f,           30.0f,
    88.0f,    89.5f,     100.0f,   128.5f,    700.0f,          65535.0f,
    65537.0f, 1048575.0f, 1048577.0f, 3.0e7f,    1e10f,           1e20f,
    3e38f,    kInf,      kNaN,     -1e-45f,   -1e-6f,          -0.25f,
    -0.5f,    -0.75f,    -1.0f,    -1.5f,     -2.0f,           -2.5f,
    -3.0f,    -10.0f,    -88.5f,   -104.5f,   -151.5f,         -65537.0f,
    -1048577.0f, -1e10f,   -3e38f,   -kInf,
};
constexpr int kNumValues = sizeof kValues / sizeof kValues[0];

int check_lanes(const Function& f) {
  constexpr int L = Vec<float>::size();
  int failures = 0;
  std::vector<float> a(L), b(L), out(L), ref(L);
  for (int xi = 0; xi < kNumValues; ++xi) {
    for (int yi = 0; yi < (f.arity == 2 ? kNumValues : 1); ++yi) {
      const float x = kValues[xi];
      const float y = f.arity == 2 ? kValues[yi] : x;
      // Reference: the pair alone in every lane.
      std::fill(a.begin(), a.end(), x);
      std::fill(b.begin(), b.end(), y);
      f.eval(a.data(), b.data(), ref.data(), L);
      for (int j = 1; j < L; ++j) {
        if (!same(ref[0], ref[j])) {
          if (failures++ < 5) {
            std::printf(
                "  %s(%a, %a): uniform vector, lane 0 = %a but lane %d = %a\n",
                f.name, x, y, ref[0], j, ref[j]);
          }
        }
      }
      // The pair in one lane, every other lane filled with one neighbour
      // pair. Unary kernels see every value as the neighbour. Binary ones
      // see a spread of (a, b) pairs, on and off the diagonal, so that the
      // neighbours land on each side of igamma's x > a split as well.
      const int step = f.arity == 2 ? 4 : 1;
      for (int ni = (xi + yi) % step; ni < kNumValues; ni += step) {
        const float na = kValues[ni];
        const float nb = kValues[(ni * 7 + xi + 3) % kNumValues];
        for (int j = 0; j < L; ++j) {
          std::fill(a.begin(), a.end(), na);
          std::fill(b.begin(), b.end(), f.arity == 2 ? nb : na);
          a[j] = x;
          b[j] = y;
          f.eval(a.data(), b.data(), out.data(), L);
          if (!same(out[j], ref[0])) {
            if (failures++ < 5) {
              std::printf(
                  "  %s(%a, %a) = %a alone, but %a in lane %d next to (%a, %a)\n",
                  f.name, x, y, ref[0], out[j], j, na, nb);
            }
          }
        }
      }
    }
  }
  return failures;
}

int check_tails(const Function& f) {
  constexpr size_t L = Vec<float>::size();
  constexpr size_t kMax = 4 * L + 3;
  constexpr float kCanary = -12345.0f;
  int failures = 0;
  std::vector<float> a(kMax), b(kMax), full(kMax);
  for (size_t i = 0; i < kMax; ++i) {
    a[i] = 0.3f + 0.37f * static_cast<float>(i);
    b[i] = 0.2f + 0.11f * static_cast<float>(i);
  }
  for (size_t i = 0; i < kMax; ++i) {
    float x[L], y[L], o[L];
    std::fill(x, x + L, a[i]);
    std::fill(y, y + L, b[i]);
    f.eval(x, y, o, L);
    full[i] = o[0];
  }
  for (int EvalFnPtr = 0; EvalFnPtr < 2; ++EvalFnPtr) {
    for (size_t n = 0; n <= kMax; ++n) {
      // Exactly-sized heap blocks, so a sanitizer sees any access past n.
      std::vector<float> ta(a.begin(), a.begin() + n), tb(b.begin(), b.begin() + n);
      std::vector<float> out(n + L, kCanary);
      std::vector<float> exact(n);
      (EvalFnPtr ? f.eval_unrolled : f.eval)(ta.data(), tb.data(), exact.data(), n);
      (EvalFnPtr ? f.eval_unrolled : f.eval)(ta.data(), tb.data(), out.data(), n);
      for (size_t i = 0; i < n; ++i) {
        if (!same(out[i], full[i]) || !same(exact[i], full[i])) {
          if (failures++ < 5) {
            std::printf("  %s: n=%zu element %zu = %a, expected %a\n",
                        f.name, n, i, out[i], full[i]);
          }
        }
      }
      for (size_t i = n; i < n + L; ++i) {
        if (bits(out[i]) != bits(kCanary)) {
          if (failures++ < 5) {
            std::printf("  %s: n=%zu wrote past the end, at element %zu\n",
                        f.name, n, i);
          }
        }
      }
    }
  }
  return failures;
}

// Not in main(): the checks are inlined into their caller, and a function
// with vector code in it may execute the extension before its first
// statement, which for main() is before the backend check (see
// backend_usable()).
[[gnu::noinline]] int run() {
  int lane_failures = 0, tail_failures = 0;
  for (const Function& f : mathlib::tools::all_functions()) {
    const int lf = check_lanes(f);
    const int tf = check_tails(f);
    if (lf || tf) {
      std::printf("%-10s lane violations %d, tail violations %d\n", f.name, lf, tf);
    }
    lane_failures += lf;
    tail_failures += tf;
  }
  std::printf(
      "backend %s, %d lanes: %d lane-independence violations, %d tail violations\n",
      mathlib::tools::backend_name(), Vec<float>::size(), lane_failures, tail_failures);
  return lane_failures || tail_failures ? 1 : 0;
}

} // namespace

int main() {
  mathlib::tools::require_backend();
  return run();
}
