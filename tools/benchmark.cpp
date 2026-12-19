/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Single-threaded throughput of mathlib's float kernels, in GB/s.
//
//   benchmark [--elements N] [--samples N] [--unroll 1|2] [fn ...]
//
// Each function runs over N elements (default 1048576; accepts 2^k, 1e6 or
// plain integers) of uniform random inputs drawn from a typical domain for
// that function (see kDomains), repeated until a sample takes at least 20 ms.
// The reported figure is the median sample. Bytes per element count every
// input read plus the output write, so a binary function moves 12 bytes per
// element and a unary one 8. Without function names every function is run.
// By default each loop iteration evaluates two vectors, as PyTorch's
// vectorized_loop does; --unroll 1 evaluates one.
//
// Build with the Makefile in this folder (`make`, `make ISA=avx512`, ...), or
// directly, for example:
//   clang++ -std=c++20 -O2 -mavx2 -mfma benchmark.cpp -o benchmark
//   clang++ -std=c++20 -O2 -march=armv8.2-a+sve -msve-vector-bits=256
//       -DMATHLIB_SVE benchmark.cpp -o benchmark

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "functions.h"

namespace {

using mathlib::tools::EvalFn;
using mathlib::tools::Function;

struct Domain {
  const char* name;
  float a_lo, a_hi;
  float b_lo, b_hi;
};

// Input ranges. They keep the kernels on their common paths (e.g. sin/cos
// below the 2^20 argument-reduction fallback); a kernel's speed can depend on
// its inputs, so compare runs only on the same domains.
constexpr Domain kDomains[] = {
    {"ceil", -1000, 1000, 0, 0},
    {"floor", -1000, 1000, 0, 0},
    {"round", -1000, 1000, 0, 0},
    {"log", 1e-3f, 1e4f, 0, 0},
    {"log10", 1e-3f, 1e4f, 0, 0},
    {"log2", 1e-3f, 1e4f, 0, 0},
    {"log1p", -0.99f, 1e4f, 0, 0},
    {"exp", -80, 80, 0, 0},
    {"exp2", -120, 120, 0, 0},
    {"expm1", -80, 80, 0, 0},
    {"sin", -100, 100, 0, 0},
    {"cos", -100, 100, 0, 0},
    {"tan", -100, 100, 0, 0},
    {"asin", -1, 1, 0, 0},
    {"acos", -1, 1, 0, 0},
    {"atan", -100, 100, 0, 0},
    {"sinh", -10, 10, 0, 0},
    {"cosh", -10, 10, 0, 0},
    {"tanh", -10, 10, 0, 0},
    {"asinh", -100, 100, 0, 0},
    {"acosh", 1, 100, 0, 0},
    {"atanh", -0.999f, 0.999f, 0, 0},
    {"erf", -5, 5, 0, 0},
    {"erfc", -5, 5, 0, 0},
    {"erfinv", -0.999f, 0.999f, 0, 0},
    {"lgamma", -10, 30, 0, 0},
    {"digamma", -10, 30, 0, 0},
    {"i0", -50, 50, 0, 0},
    {"i0e", -50, 50, 0, 0},
    {"pow", 0.01f, 100, -10, 10},
    {"atan2", -100, 100, -100, 100},
    {"hypot", -100, 100, -100, 100},
    {"fmod", -100, 100, -10, 10},
    {"copysign", -100, 100, -100, 100},
    {"nextafter", -100, 100, -100, 100},
    {"igamma", 0.1f, 30, 0.1f, 30},
    {"igammac", 0.1f, 30, 0.1f, 30},
};

const Domain& domain_for(const char* name) {
  for (const Domain& d : kDomains) {
    if (std::strcmp(d.name, name) == 0) {
      return d;
    }
  }
  std::fprintf(stderr, "no benchmark domain for %s\n", name);
  std::exit(1);
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

// Median seconds per pass over n elements.
double time_function(
    EvalFn eval,
    const float* a,
    const float* b,
    float* out,
    size_t n,
    int samples) {
  eval(a, b, out, n); // warm up caches and branch predictors
  int reps = 1;
  for (;;) {
    const auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
      eval(a, b, out, n);
    }
    if (seconds_since(start) >= 0.02 || reps >= (1 << 24)) {
      break;
    }
    reps *= 2;
  }
  std::vector<double> per_pass;
  for (int s = 0; s < samples; ++s) {
    const auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
      eval(a, b, out, n);
    }
    per_pass.push_back(seconds_since(start) / reps);
  }
  std::sort(per_pass.begin(), per_pass.end());
  return per_pass[per_pass.size() / 2];
}

void usage() {
  std::printf(
      "usage: benchmark [--elements N] [--samples N] [--unroll 1|2] [fn ...]\n"
      "  --elements N  elements per pass (default 1048576)\n"
      "  --samples N   timed samples per function; the median is reported\n"
      "                (default 9)\n"
      "  --unroll N    vectors per loop iteration, 1 or 2 (default 2)\n"
      "  --list        print the function names and exit\n");
}

} // namespace

int main(int argc, char** argv) {
  mathlib::tools::require_backend();
  size_t elements = 1048576;
  int samples = 9;
  int unroll = 2;
  std::vector<std::string> names;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      usage();
      return 0;
    } else if (arg == "--list") {
      for (const Function& f : mathlib::tools::all_functions()) {
        std::printf("%s (%s)\n", f.name, f.arity == 1 ? "unary" : "binary");
      }
      return 0;
    } else if (arg == "--elements" && i + 1 < argc) {
      elements = std::max<size_t>(1, mathlib::tools::parse_count(argv[++i]));
    } else if (arg == "--samples" && i + 1 < argc) {
      samples = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--unroll" && i + 1 < argc) {
      unroll = std::atoi(argv[++i]);
      if (unroll != 1 && unroll != 2) {
        usage();
        return 2;
      }
    } else if (arg.rfind("--", 0) == 0) {
      usage();
      return 2;
    } else {
      names.push_back(arg);
    }
  }

  std::printf(
      "backend %s, %d lanes, unroll %d, %zu elements, median of %d samples\n",
      mathlib::tools::backend_name(),
      mathlib::Vec<float>::size(),
      unroll,
      elements,
      samples);
  std::printf(
      "%-10s %10s %12s   %s\n", "function", "GB/s", "ns/element", "domain");

  std::vector<float> a(elements), b(elements), out(elements);
  std::mt19937 rng(42);
  double checksum = 0.0;
  for (const Function* f : mathlib::tools::select_functions(names)) {
    const Domain& d = domain_for(f->name);
    std::uniform_real_distribution<float> da(d.a_lo, d.a_hi);
    std::uniform_real_distribution<float> db(d.b_lo, d.b_hi);
    for (size_t i = 0; i < elements; ++i) {
      a[i] = da(rng);
      b[i] = f->arity == 2 ? db(rng) : a[i];
    }
    const double t = time_function(
        unroll == 2 ? f->eval_unrolled : f->eval,
        a.data(),
        b.data(),
        out.data(),
        elements,
        samples);
    const double bytes = (f->arity + 1) * sizeof(float) * double(elements);
    char domain[64];
    if (f->arity == 1) {
      std::snprintf(domain, sizeof domain, "[%g, %g]", d.a_lo, d.a_hi);
    } else {
      std::snprintf(
          domain,
          sizeof domain,
          "[%g, %g] x [%g, %g]",
          d.a_lo,
          d.a_hi,
          d.b_lo,
          d.b_hi);
    }
    std::printf(
        "%-10s %10.3f %12.3f   %s\n",
        f->name,
        bytes / t * 1e-9,
        t / double(elements) * 1e9,
        domain);
    std::fflush(stdout);
    checksum += out[elements / 2];
  }
  // Keeps the results observable.
  std::fprintf(stderr, "checksum %g\n", checksum);
  return 0;
}
