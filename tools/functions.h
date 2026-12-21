/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../mathlib.h"

// In the backend's namespace like the kernels: all_functions() and
// require_backend() differ from one backend to the next, so two backends
// linked into one binary must not share them. mathlib::tools:: still names
// them.
namespace mathlib {
inline namespace MATHLIB_ABI {
namespace tools {

// X(name, arity) for every Vec<float> kernel in math/single.h.
#define MATHLIB_TOOL_FUNCTIONS(X) \
  X(ceil, 1)                      \
  X(floor, 1)                     \
  X(round, 1)                     \
  X(log, 1)                       \
  X(log10, 1)                     \
  X(log2, 1)                      \
  X(log1p, 1)                     \
  X(exp, 1)                       \
  X(exp2, 1)                      \
  X(expm1, 1)                     \
  X(sin, 1)                       \
  X(cos, 1)                       \
  X(tan, 1)                       \
  X(asin, 1)                      \
  X(acos, 1)                      \
  X(atan, 1)                      \
  X(sinh, 1)                      \
  X(cosh, 1)                      \
  X(tanh, 1)                      \
  X(asinh, 1)                     \
  X(acosh, 1)                     \
  X(atanh, 1)                     \
  X(erf, 1)                       \
  X(erfc, 1)                      \
  X(erfinv, 1)                    \
  X(lgamma, 1)                    \
  X(digamma, 1)                   \
  X(i0, 1)                        \
  X(i0e, 1)                       \
  X(pow, 2)                       \
  X(atan2, 2)                     \
  X(hypot, 2)                     \
  X(fmod, 2)                      \
  X(copysign, 2)                  \
  X(nextafter, 2)                 \
  X(igamma, 2)                    \
  X(igammac, 2)

using EvalFn = void (*)(const float* a, const float* b, float* out, size_t n);

// out[i] = op(a[i], b[i]) over n elements, n not necessarily a multiple of
// the vector length. kUnroll is the number of vectors per loop iteration, 1
// or 2; 2 matches PyTorch's vectorized_loop.
template <int kUnroll, typename Op>
inline void apply(Op op, const float* a, const float* b, float* out, size_t n) {
  static_assert(kUnroll == 1 || kUnroll == 2);
  constexpr size_t kLanes = Vec<float>::size();
  size_t i = 0;
  if constexpr (kUnroll == 2) {
    for (; i + 2 * kLanes <= n; i += 2 * kLanes) {
      const Vec<float> r0 =
          op(Vec<float>::loadu(a + i), Vec<float>::loadu(b + i));
      const Vec<float> r1 = op(
          Vec<float>::loadu(a + i + kLanes), Vec<float>::loadu(b + i + kLanes));
      r0.store(out + i);
      r1.store(out + i + kLanes);
    }
  }
  for (; i + kLanes <= n; i += kLanes) {
    op(Vec<float>::loadu(a + i), Vec<float>::loadu(b + i)).store(out + i);
  }
  if (i < n) {
    float ta[kLanes], tb[kLanes], to[kLanes];
    for (size_t j = 0; j < kLanes; ++j) {
      ta[j] = i + j < n ? a[i + j] : 1.0f;
      tb[j] = i + j < n ? b[i + j] : 1.0f;
    }
    op(Vec<float>::loadu(ta), Vec<float>::loadu(tb)).store(to);
    std::memcpy(out + i, to, (n - i) * sizeof(float));
  }
}

#define MATHLIB_TOOL_CALL_1(name) x.name()
#define MATHLIB_TOOL_CALL_2(name) x.name(y)

struct Function {
  const char* name;
  int arity;
  // Unary functions ignore b; pass a for it. eval processes one vector per
  // loop iteration, eval_unrolled two.
  EvalFn eval;
  EvalFn eval_unrolled;
};

#define MATHLIB_TOOL_EVAL(name, arity, unroll)               \
  [](const float* a, const float* b, float* out, size_t n) { \
    apply<unroll>(                                           \
        [](Vec<float> x, [[maybe_unused]] Vec<float> y) {    \
          return MATHLIB_TOOL_CALL_##arity(name);            \
        },                                                   \
        a,                                                   \
        b,                                                   \
        out,                                                 \
        n);                                                  \
  }

inline const std::vector<Function>& all_functions() {
  static const std::vector<Function> functions = {
#define MATHLIB_TOOL_ENTRY(name, arity) \
  {#name,                               \
   arity,                               \
   MATHLIB_TOOL_EVAL(name, arity, 1),   \
   MATHLIB_TOOL_EVAL(name, arity, 2)},
      MATHLIB_TOOL_FUNCTIONS(MATHLIB_TOOL_ENTRY)
#undef MATHLIB_TOOL_ENTRY
#undef MATHLIB_TOOL_EVAL
  };
  return functions;
}

// The functions named on the command line, or all of them if none were.
// Exits with the list of valid names on an unknown one.
inline std::vector<const Function*> select_functions(
    const std::vector<std::string>& names) {
  std::vector<const Function*> selected;
  for (const Function& f : all_functions()) {
    if (names.empty()) {
      selected.push_back(&f);
    }
  }
  for (const std::string& name : names) {
    const Function* match = nullptr;
    for (const Function& f : all_functions()) {
      if (name == f.name) {
        match = &f;
      }
    }
    if (match == nullptr) {
      std::fprintf(stderr, "unknown function '%s'; valid names:", name.c_str());
      for (const Function& f : all_functions()) {
        std::fprintf(stderr, " %s", f.name);
      }
      std::fprintf(stderr, "\n");
      std::exit(2);
    }
    selected.push_back(match);
  }
  return selected;
}

// Parses a count written as an integer, in scientific notation (1e6) or as a
// power of two (2^40).
inline unsigned long long parse_count(const char* text) {
  const char* caret = std::strchr(text, '^');
  if (caret != nullptr) {
    const unsigned long long base = std::strtoull(text, nullptr, 10);
    const int exponent = std::atoi(caret + 1);
    unsigned long long value = 1;
    for (int i = 0; i < exponent; ++i) {
      value *= base;
    }
    return value;
  }
  return static_cast<unsigned long long>(std::strtod(text, nullptr));
}

inline const char* backend_name() {
#if defined(CPU_CAPABILITY_AVX512)
  return "AVX512";
#elif defined(CPU_CAPABILITY_AVX2)
  return "AVX2";
#elif defined(CPU_CAPABILITY_SVE)
  return "SVE";
#else
  return "NEON";
#endif
}

// Exits with status 3 unless this CPU can run the backend the tool was built
// for. Call it first in main(): on SVE a vector length other than the build's
// makes every load and store below miss its buffer.
inline void require_backend() {
  if (!backend_usable()) {
#if defined(CPU_CAPABILITY_SVE)
    std::fprintf(
        stderr,
        "built for %d-bit SVE but the CPU is running at %d bits (0: no SVE)\n",
        kSveBits,
        sve_runtime_bits());
#elif defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS != 0
    std::fprintf(
        stderr,
        "built for %d-bit SVE but the CPU is running at %d bits (0: no SVE)\n",
        __ARM_FEATURE_SVE_BITS,
        sve_runtime_bits());
#elif defined(CPU_CAPABILITY_NEON)
    std::fprintf(
        stderr, "built for a CPU with SVE but this CPU has none\n");
#else
    std::fprintf(
        stderr, "this CPU cannot run the %s backend\n", backend_name());
#endif
    std::exit(3);
  }
}

} // namespace tools
} // namespace MATHLIB_ABI
} // namespace mathlib
