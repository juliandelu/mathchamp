/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Prints one hash per kernel over a fixed set of inputs, so that two backends
// can be compared with diff: mathlib promises bitwise-equal results on every
// backend for every result that is not NaN. See backend_agreement.sh.
//
//   backend_hash [log2 of the inputs per kernel, default 20]
//   backend_hash --dump <kernel> [log2]    every input and result of one kernel
//
// The inputs are the same on every backend but are grouped into vectors of a
// different width on each, so this also catches a result that depends on the
// lanes next to it. A quarter of them are raw random bit patterns, half have
// ordinary magnitudes, and a quarter sit within two floats of a value the
// kernels branch on. Every NaN hashes as the same value.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../tools/functions.h"

namespace {

using mathlib::tools::Function;

uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

float from_bits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

uint32_t to_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  return u;
}

const float kInf = std::numeric_limits<float>::infinity();

// Values the kernels compare against, and the special values.
const float kEdges[] = {
    0.0f,     1.17549435e-38f, 0.25f,     0.3f,    0.5f,   0.75f,    1.0f,
    1.1f,     1.5f,            2.0f,      3.0f,    4.0f,   8.0f,     9.0f,
    20.0f,    32.0f,           88.0f,     88.72284f, 89.0f, 104.0f,  129.0f,
    151.0f,   65536.0f,        1048576.0f, 16777216.0f, 3.4028235e38f, kInf,
};
constexpr int kNumEdges = sizeof kEdges / sizeof kEdges[0];

float input(uint64_t i, uint64_t salt) {
  const uint64_t r = splitmix64(i * 0x9E3779B97F4A7C15ULL ^ salt);
  const uint32_t lo = static_cast<uint32_t>(r);
  const uint32_t hi = static_cast<uint32_t>(r >> 32);
  switch (i & 3) {
    case 0: // any bit pattern
      return from_bits(lo);
    case 1: { // sign, exponent in [-10, 10], any mantissa
      const uint32_t e = 127 - 10 + hi % 21;
      return from_bits((lo & 0x807FFFFF) | (e << 23));
    }
    case 2: { // sign, exponent in [-40, 40], any mantissa
      const uint32_t e = 127 - 40 + hi % 81;
      return from_bits((lo & 0x807FFFFF) | (e << 23));
    }
    default: { // within two floats of an edge, either sign
      const uint32_t edge = to_bits(kEdges[hi % kNumEdges]);
      const uint32_t near = edge + (lo >> 8) % 5 - 2;
      return from_bits((edge == 0 && (lo >> 8) % 5 < 2 ? 0 : near) | (lo & 0x80000000));
    }
  }
}

// Not in main(): see run() in lane_independence.cpp.
[[gnu::noinline]] int run(int argc, char** argv) {
  const char* dump = nullptr;
  int log2n = 20;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
      dump = argv[++i];
    } else {
      log2n = std::atoi(argv[i]);
    }
  }
  constexpr size_t kBlock = 4096; // a multiple of every lane count
  const uint64_t n = uint64_t{1} << log2n;
  std::vector<float> a(kBlock), b(kBlock), out(kBlock);
  uint64_t salt = 0;
  for (const Function& f : mathlib::tools::all_functions()) {
    salt += 0x1000;
    if (dump != nullptr && std::strcmp(dump, f.name) != 0) {
      continue;
    }
    uint64_t hash = 0xcbf29ce484222325ULL, nans = 0;
    for (uint64_t base = 0; base < n; base += kBlock) {
      for (size_t j = 0; j < kBlock; ++j) {
        a[j] = input(base + j, salt);
        b[j] = f.arity == 2 ? input(base + j, salt + 1) : a[j];
      }
      f.eval(a.data(), b.data(), out.data(), kBlock);
      for (size_t j = 0; j < kBlock; ++j) {
        const bool nan = std::isnan(out[j]);
        const uint32_t u = nan ? 0x7FC00000 : to_bits(out[j]);
        nans += nan;
        if (dump != nullptr) {
          std::printf("%a %a %08x\n", a[j], f.arity == 2 ? b[j] : 0.0f, u);
        }
        for (int k = 0; k < 4; ++k) {
          hash = (hash ^ ((u >> (8 * k)) & 0xFF)) * 0x100000001b3ULL;
        }
      }
    }
    if (dump == nullptr) {
      std::printf(
          "%-10s %016llx  (%llu NaN of %llu)\n", f.name,
          static_cast<unsigned long long>(hash),
          static_cast<unsigned long long>(nans),
          static_cast<unsigned long long>(n));
    }
  }
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  mathlib::tools::require_backend();
  return run(argc, argv);
}
