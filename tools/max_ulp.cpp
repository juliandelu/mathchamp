/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Maximum ULP error of mathlib's float kernels.
//
//   max_ulp [--binary-cases N] [--threads N] [--max-iterations N] [fn ...]
//
// Unary functions are tested on all 2^32 floats. Binary functions are tested
// on a sqrt(N) x sqrt(N) grid spread evenly over the float bit patterns of
// each argument (N defaults to 2^40; accepts 2^k, 1e9 or plain integers).
// Without function names every function is measured.
//
// The error of a result y against a reference r is |y - r| / ulp, with ulp
// taken in the binade of r rounded to float (subnormals use 2^-149, overflow
// is measured against 2^128). References are double-precision libm where it
// has the function, and long-double implementations below for the rest. NaN
// against non-NaN is not a ULP error: it is counted separately as a special
// mismatch, with the first example printed. "!=CR %" is the share of results
// that differ from the correctly rounded value, over the inputs whose
// reference is a number.
//
// Build with the Makefile in this folder (`make`, `make ISA=avx512`, ...), or
// directly, for example:
//   clang++ -std=c++20 -O2 -mavx2 -mfma max_ulp.cpp -o max_ulp -lpthread
//   clang++ -std=c++20 -O2 -march=armv8.2-a+sve -msve-vector-bits=256
//       -DMATHLIB_SVE max_ulp.cpp -o max_ulp -lpthread

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <compare>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "functions.h"

namespace {

using mathlib::tools::Function;

using ld = long double;

long g_max_iterations = 1000000;

// ---------------------------------------------------------------------------
// References. Each returns false when it cannot produce a trustworthy value
// (a series or continued fraction that did not converge); such points are
// skipped and counted.

using RefFn = bool (*)(float a, float b, double* out);

constexpr ld kPi = 3.141592653589793238462643383279502884L;
constexpr ld kEulerGamma = 0.577215664901532860606512090082402431L;
constexpr ld kZeta2 = 1.644934066848226436472415166646025189L;
constexpr ld kZeta3 = 1.202056903159594285399738161511449991L;
constexpr ld kZeta4 = 1.082323233711138191516003696541167903L;

ld eps() {
  return std::numeric_limits<ld>::epsilon();
}

// Giles' single-precision erfinv, only as a starting point for Newton.
ld erfinv_start(ld y) {
  ld w = -std::log((1.0L - y) * (1.0L + y));
  ld p;
  if (w < 5.0L) {
    w -= 2.5L;
    p = 2.81022636e-08L;
    p = 3.43273939e-07L + p * w;
    p = -3.5233877e-06L + p * w;
    p = -4.39150654e-06L + p * w;
    p = 0.00021858087L + p * w;
    p = -0.00125372503L + p * w;
    p = -0.00417768164L + p * w;
    p = 0.246640727L + p * w;
    p = 1.50140941L + p * w;
  } else {
    w = std::sqrt(w) - 3.0L;
    p = -0.000200214257L;
    p = 0.000100950558L + p * w;
    p = 0.00134934322L + p * w;
    p = -0.00367342844L + p * w;
    p = 0.00573950773L + p * w;
    p = -0.0076224613L + p * w;
    p = 0.00943887047L + p * w;
    p = 1.00167406L + p * w;
    p = 2.83297682L + p * w;
  }
  return p * y;
}

bool ref_erfinv(float a, float, double* out) {
  const ld y = a;
  if (std::isnan(a) || std::fabs(a) > 1.0f) {
    *out = std::numeric_limits<double>::quiet_NaN();
    return true;
  }
  if (std::fabs(a) == 1.0f) {
    *out = std::copysign(std::numeric_limits<double>::infinity(), a);
    return true;
  }
  if (a == 0.0f) {
    *out = a;
    return true;
  }
  // Newton on erf(x) = y. Near |y| = 1 the residual is formed from erfc and
  // 1 - |y| (exact for a float y), where erf(x) - y would cancel.
  const ld ay = std::fabs(y);
  const ld t = 1.0L - ay;
  ld x = std::fabs(erfinv_start(y));
  for (int i = 0; i < 8; ++i) {
    const ld slope = 2.0L / std::sqrt(kPi) * std::exp(-x * x);
    const ld residual = ay <= 0.5L ? std::erf(x) - ay : t - std::erfc(x);
    const ld step = residual / slope;
    x -= step;
    if (std::fabs(step) <= eps() * x) {
      break;
    }
  }
  *out = static_cast<double>(std::copysign(x, y));
  return true;
}

bool ref_lgamma(float a, float, double* out) {
  *out = static_cast<double>(std::lgamma(static_cast<ld>(a)));
  return true;
}

// psi(x). Poles: psi(+-0) = -+inf, negative integers and -inf are NaN.
bool ref_digamma(float a, float, double* out) {
  const double inf = std::numeric_limits<double>::infinity();
  if (std::isnan(a) || a == -std::numeric_limits<float>::infinity()) {
    *out = std::numeric_limits<double>::quiet_NaN();
    return true;
  }
  if (a == std::numeric_limits<float>::infinity()) {
    *out = inf;
    return true;
  }
  if (a == 0.0f) {
    *out = std::signbit(a) ? inf : -inf;
    return true;
  }
  ld x = a;
  ld acc = 0.0L;
  if (x < 0.0L) {
    if (x == std::nearbyint(x)) {
      *out = std::numeric_limits<double>::quiet_NaN();
      return true;
    }
    // psi(x) = psi(1 - x) - pi cot(pi x), with the argument reduced exactly.
    const ld r = x - std::nearbyint(x);
    acc = -kPi / std::tan(kPi * r);
    x = 1.0L - x;
  }
  for (; x < 20.0L; x += 1.0L) {
    acc -= 1.0L / x;
  }
  // ln x - 1/(2x) - sum B_2k / (2k x^2k).
  static constexpr ld kB[] = {
      1.0L / 6,
      -1.0L / 30,
      1.0L / 42,
      -1.0L / 30,
      5.0L / 66,
      -691.0L / 2730,
      7.0L / 6,
      -3617.0L / 510,
      43867.0L / 798,
      -174611.0L / 330};
  const ld w = 1.0L / (x * x);
  ld wk = w;
  ld series = 0.0L;
  for (int k = 1; k <= 10; ++k) {
    series += kB[k - 1] / (2 * k) * wk;
    wk *= w;
  }
  *out = static_cast<double>(acc + std::log(x) - 0.5L / x - series);
  return true;
}

// I0(|x|) * e^(-|x|) when scaled, I0(|x|) otherwise.
ld bessel_i0(ld x, bool scaled) {
  x = std::fabs(x);
  if (x <= 40.0L) {
    const ld q = x * x / 4.0L;
    ld term = 1.0L;
    ld sum = 1.0L;
    for (int k = 1; term > eps() * sum; ++k) {
      term *= q / (static_cast<ld>(k) * k);
      sum += term;
    }
    return scaled ? sum * std::exp(-x) : sum;
  }
  // e^x / sqrt(2 pi x) * sum ((2k-1)!!)^2 / (k! 8^k x^k).
  ld term = 1.0L;
  ld sum = 1.0L;
  for (int k = 1; k < 200; ++k) {
    const ld next = term * (2.0L * k - 1) * (2.0L * k - 1) / (8.0L * k * x);
    if (next > term || next <= eps() * sum) {
      break;
    }
    term = next;
    sum += term;
  }
  const ld base = sum / std::sqrt(2.0L * kPi * x);
  return scaled ? base : base * std::exp(x);
}

bool ref_i0(float a, float, double* out) {
  if (std::isinf(a)) {
    *out = std::numeric_limits<double>::infinity();
    return true;
  }
  *out = static_cast<double>(bessel_i0(a, false));
  return true;
}

bool ref_i0e(float a, float, double* out) {
  if (std::isinf(a)) {
    *out = 0.0;
    return true;
  }
  *out = static_cast<double>(bessel_i0(a, true));
  return true;
}

// ln Gamma(1 + a) for a >= 0, relative-accurate as a -> 0, where forming
// 1 + a would round away a.
ld lgamma1p(ld a) {
  if (a < 1e-7L) {
    return a *
        (-kEulerGamma + a * (kZeta2 / 2 + a * (-kZeta3 / 3 + a * kZeta4 / 4)));
  }
  return std::lgamma(1.0L + a);
}

// ln(x^a e^-x / Gamma(a)) for a, x > 0. For large a, a ln x and ln Gamma(a)
// are each ~a ln a and cancel to O(1), which costs up to ~1e-3 of absolute
// accuracy at a ~ 2^53. There it is rewritten as
//   -a (d - log1p(d)) + ln(a / 2 pi) / 2 - S(a),   d = (x - a) / a,
// with S the Stirling series of ln Gamma(a), so nothing large cancels.
ld log_gamma_prefactor(ld a, ld x) {
  if (a < 100.0L) {
    return a * std::log(x) - x - (lgamma1p(a) - std::log(a));
  }
  const ld d = (x - a) / a;
  ld phi;
  if (std::fabs(d) < 0.5L) {
    // log1p(d) = 2 atanh(t), t = d / (2 + d), and d - 2t = d t.
    const ld t = d / (2.0L + d);
    const ld t2 = t * t;
    ld s = 0.0L;
    ld p = t * t2;
    for (int k = 3; std::fabs(p) > eps() * std::fabs(s) / 16; k += 2) {
      s += p / k;
      p *= t2;
    }
    phi = d * t - 2.0L * s;
  } else {
    phi = d - (std::log(x) - std::log(a));
  }
  const ld ia = 1.0L / a;
  const ld ia2 = ia * ia;
  const ld stirling = ia *
      (1.0L / 12 -
       ia2 * (1.0L / 360 - ia2 * (1.0L / 1260 - ia2 * (1.0L / 1680))));
  return -a * phi + 0.5L * std::log(a / (2.0L * kPi)) - stirling;
}

struct Incomplete {
  ld p;
  ld q;
};

// Regularized incomplete gamma P(a, x) and Q(a, x) for finite a, x > 0.
// Returns false if the series or continued fraction did not converge.
bool incomplete_gamma(ld a, ld x, Incomplete* r) {
  const ld lg1 = lgamma1p(a);
  if (x <= 1.5L || x < a + 1.0L) {
    // P = x^a e^-x / Gamma(1+a) * sum x^n / ((a+1)...(a+n)).
    ld term = 1.0L;
    ld sum = 1.0L;
    long n = 1;
    for (; n < g_max_iterations; ++n) {
      term *= x / (a + n);
      sum += term;
      if (term <= eps() * sum) {
        break;
      }
    }
    if (n == g_max_iterations) {
      return false;
    }
    r->p = std::exp(log_gamma_prefactor(a, x)) / a * sum;
    if (x > 1.5L) {
      r->q = 1.0L - r->p;
      return true;
    }
    // Q = -expm1(u) - e^u a T, u = a ln x - ln Gamma(1+a),
    // T = sum_{n>=1} (-x)^n / (n! (a+n)) (DLMF 8.7.3). Direct, so Q stays
    // relative-accurate when P is close to 1.
    const ld u = a * std::log(x) - lg1;
    ld g = 1.0L;
    ld t = 0.0L;
    for (int k = 1; k < 200; ++k) {
      g *= -x / k;
      const ld s = g / (a + k);
      t += s;
      if (std::fabs(s) <= eps() * std::fabs(t)) {
        break;
      }
    }
    r->q = -std::expm1(u) - std::exp(u) * a * t;
    return true;
  }
  // Q by the modified Lentz continued fraction.
  const ld tiny = std::numeric_limits<ld>::min() / eps();
  ld b = x + 1.0L - a;
  ld c = 1.0L / tiny;
  ld d = 1.0L / b;
  ld h = d;
  long i = 1;
  for (; i < g_max_iterations; ++i) {
    const ld an = -i * (i - a);
    b += 2.0L;
    d = an * d + b;
    if (std::fabs(d) < tiny) {
      d = tiny;
    }
    c = b + an / c;
    if (std::fabs(c) < tiny) {
      c = tiny;
    }
    d = 1.0L / d;
    const ld del = d * c;
    h *= del;
    if (std::fabs(del - 1.0L) <= eps()) {
      break;
    }
  }
  if (i == g_max_iterations) {
    return false;
  }
  r->q = std::exp(log_gamma_prefactor(a, x)) * h;
  r->p = 1.0L - r->q;
  return true;
}

// PyTorch's boundary conventions for igamma/igammac: hi is the limit where x
// dominates, lo where a does.
bool incomplete_gamma_ref(float a, float x, bool upper, double* out) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const double hi = upper ? 0.0 : 1.0;
  const double lo = upper ? 1.0 : 0.0;
  if (x == inf && !std::isnan(a) && !(a == inf)) {
    *out = hi;
  } else if (a == inf && !std::isnan(x) && !(x == inf)) {
    *out = lo;
  } else if (
      std::isnan(a) || std::isnan(x) || a < 0 || x < 0 || (a == 0 && x == 0) ||
      (a == inf && x == inf)) {
    *out = (a == inf && std::isnan(x)) ? lo
        : (std::isnan(a) && x == inf)  ? hi
                                       : nan;
  } else if (x == 0) {
    *out = lo;
  } else if (a == 0) {
    *out = hi;
  } else {
    Incomplete r;
    if (!incomplete_gamma(a, x, &r)) {
      return false;
    }
    *out = static_cast<double>(upper ? r.q : r.p);
  }
  return true;
}

bool ref_igamma(float a, float x, double* out) {
  return incomplete_gamma_ref(a, x, false, out);
}

bool ref_igammac(float a, float x, double* out) {
  return incomplete_gamma_ref(a, x, true, out);
}

#define MATHLIB_LIBM_REF_1(name, expr)           \
  bool ref_##name(float a, float, double* out) { \
    const double x = a;                          \
    *out = expr;                                 \
    return true;                                 \
  }
#define MATHLIB_LIBM_REF_2(name, expr)             \
  bool ref_##name(float a, float b, double* out) { \
    const double x = a;                            \
    const double y = b;                            \
    *out = expr;                                   \
    return true;                                   \
  }

MATHLIB_LIBM_REF_1(ceil, std::ceil(x))
MATHLIB_LIBM_REF_1(floor, std::floor(x))
MATHLIB_LIBM_REF_1(round, std::nearbyint(x)) // ties to even
MATHLIB_LIBM_REF_1(log, std::log(x))
MATHLIB_LIBM_REF_1(log10, std::log10(x))
MATHLIB_LIBM_REF_1(log2, std::log2(x))
MATHLIB_LIBM_REF_1(log1p, std::log1p(x))
MATHLIB_LIBM_REF_1(exp, std::exp(x))
MATHLIB_LIBM_REF_1(exp2, std::exp2(x))
MATHLIB_LIBM_REF_1(expm1, std::expm1(x))
MATHLIB_LIBM_REF_1(sin, std::sin(x))
MATHLIB_LIBM_REF_1(cos, std::cos(x))
MATHLIB_LIBM_REF_1(tan, std::tan(x))
MATHLIB_LIBM_REF_1(asin, std::asin(x))
MATHLIB_LIBM_REF_1(acos, std::acos(x))
MATHLIB_LIBM_REF_1(atan, std::atan(x))
MATHLIB_LIBM_REF_1(sinh, std::sinh(x))
MATHLIB_LIBM_REF_1(cosh, std::cosh(x))
MATHLIB_LIBM_REF_1(tanh, std::tanh(x))
MATHLIB_LIBM_REF_1(asinh, std::asinh(x))
MATHLIB_LIBM_REF_1(acosh, std::acosh(x))
MATHLIB_LIBM_REF_1(atanh, std::atanh(x))
MATHLIB_LIBM_REF_1(erf, std::erf(x))
MATHLIB_LIBM_REF_1(erfc, std::erfc(x))
MATHLIB_LIBM_REF_2(pow, std::pow(x, y))
MATHLIB_LIBM_REF_2(atan2, std::atan2(x, y))
MATHLIB_LIBM_REF_2(hypot, std::hypot(x, y))
MATHLIB_LIBM_REF_2(fmod, std::fmod(x, y))
MATHLIB_LIBM_REF_2(copysign, std::copysign(x, y))
#undef MATHLIB_LIBM_REF_1
#undef MATHLIB_LIBM_REF_2

// Exact in float.
bool ref_nextafter(float a, float b, double* out) {
  *out = std::nextafter(a, b);
  return true;
}

RefFn reference_for(const char* name) {
#define MATHLIB_REF_ENTRY(fn, arity) \
  if (std::strcmp(name, #fn) == 0) { \
    return ref_##fn;                 \
  }
  MATHLIB_TOOL_FUNCTIONS(MATHLIB_REF_ENTRY)
#undef MATHLIB_REF_ENTRY
  return nullptr;
}

// ---------------------------------------------------------------------------
// Measurement.

double ulp_error(float y, double r) {
  const float rf = static_cast<float>(r);
  if (std::isinf(rf) && y == rf) {
    return 0.0;
  }
  constexpr double kOverflow = 0x1p128;
  const double yd = std::isinf(y) ? std::copysign(kOverflow, y) : y;
  const double rd = std::fabs(r) > kOverflow ? std::copysign(kOverflow, r) : r;
  const int e = std::isinf(rf) ? 127
      : rf == 0.0f             ? -126
                               : std::max(std::ilogb(rf), -126);
  return std::fabs(yd - rd) / std::ldexp(1.0, e - 23);
}

struct Stats {
  uint64_t tested = 0;
  // Tested inputs whose reference is a number; the denominator of !=CR.
  uint64_t numeric = 0;
  uint64_t not_correctly_rounded = 0;
  uint64_t special = 0;
  uint64_t skipped = 0;
  double max_error = -1.0;
  float worst_a = 0, worst_b = 0, worst_y = 0;
  double worst_r = 0;
  bool has_special_example = false;
  float special_a = 0, special_b = 0, special_y = 0;
  double special_r = 0;

  void add(float a, float b, float y, double r) {
    ++tested;
    if (!std::isnan(r)) {
      ++numeric;
    }
    if (std::isnan(y) || std::isnan(r)) {
      if (std::isnan(y) != std::isnan(r)) {
        ++special;
        ++not_correctly_rounded;
        if (!has_special_example) {
          has_special_example = true;
          special_a = a, special_b = b, special_y = y, special_r = r;
        }
      }
      return;
    }
    if (y != static_cast<float>(r)) {
      ++not_correctly_rounded;
    }
    const double err = ulp_error(y, r);
    if (err > max_error) {
      max_error = err;
      worst_a = a, worst_b = b, worst_y = y, worst_r = r;
    }
  }

  void merge(const Stats& o) {
    tested += o.tested;
    numeric += o.numeric;
    not_correctly_rounded += o.not_correctly_rounded;
    special += o.special;
    skipped += o.skipped;
    if (o.max_error > max_error) {
      max_error = o.max_error;
      worst_a = o.worst_a, worst_b = o.worst_b, worst_y = o.worst_y;
      worst_r = o.worst_r;
    }
    if (!has_special_example && o.has_special_example) {
      has_special_example = true;
      special_a = o.special_a, special_b = o.special_b;
      special_y = o.special_y, special_r = o.special_r;
    }
  }
};

float from_bits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

// Bit pattern i of k spread evenly over [0, 2^32), jittered within its step
// so that structured patterns (exact powers of two, ...) are not favoured.
float grid_point(uint64_t i, uint64_t k, uint64_t salt) {
  const uint64_t step = (uint64_t{1} << 32) / k;
  const uint64_t base = (i << 32) / k;
  const uint64_t jitter = step > 1 ? splitmix64(i ^ salt) % step : 0;
  return from_bits(static_cast<uint32_t>(base + jitter));
}

constexpr size_t kBlock = 1 << 16;

// Runs `units` work items on `threads` threads, printing progress for long
// runs. work(unit, stats, a, b, out) fills one block.
template <typename Work>
Stats run(const char* name, uint64_t units, int threads, Work work) {
  std::atomic<uint64_t> next{0};
  std::atomic<bool> done{false};
  std::vector<Stats> stats(threads);
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      std::vector<float> a(kBlock), b(kBlock), out(kBlock);
      for (uint64_t u; (u = next.fetch_add(1)) < units;) {
        work(u, stats[t], a.data(), b.data(), out.data());
      }
    });
  }
  std::thread monitor([&] {
    const auto start = std::chrono::steady_clock::now();
    auto last = start;
    while (!done.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      const auto now = std::chrono::steady_clock::now();
      if (now - last >= std::chrono::seconds(10)) {
        last = now;
        const double frac =
            std::min<double>(next.load(), units) / static_cast<double>(units);
        const double elapsed =
            std::chrono::duration<double>(now - start).count();
        std::fprintf(
            stderr,
            "  %s: %.1f%%, ~%.0f s left\n",
            name,
            100.0 * frac,
            frac > 0 ? elapsed * (1 - frac) / frac : 0.0);
      }
    }
  });
  for (auto& th : pool) {
    th.join();
  }
  done = true;
  monitor.join();
  Stats total;
  for (const Stats& s : stats) {
    total.merge(s);
  }
  return total;
}

Stats measure_unary(const Function& f, RefFn ref, int threads) {
  const uint64_t units = (uint64_t{1} << 32) / kBlock;
  return run(
      f.name,
      units,
      threads,
      [&](uint64_t u, Stats& s, float* a, float*, float* out) {
        const uint64_t base = u * kBlock;
        for (size_t j = 0; j < kBlock; ++j) {
          a[j] = from_bits(static_cast<uint32_t>(base + j));
        }
        f.eval(a, a, out, kBlock);
        for (size_t j = 0; j < kBlock; ++j) {
          double r;
          if (!ref(a[j], a[j], &r)) {
            ++s.skipped;
            continue;
          }
          s.add(a[j], 0.0f, out[j], r);
        }
      });
}

Stats measure_binary(
    const Function& f,
    RefFn ref,
    uint64_t cases,
    int threads) {
  const uint64_t rows = std::max<uint64_t>(
      1, static_cast<uint64_t>(std::sqrt(static_cast<double>(cases))));
  const uint64_t cols = std::max<uint64_t>(1, cases / rows);
  std::vector<float> ys(cols);
  for (uint64_t j = 0; j < cols; ++j) {
    ys[j] = grid_point(j, cols, 0xB0B);
  }
  const uint64_t blocks_per_row = (cols + kBlock - 1) / kBlock;
  return run(
      f.name,
      rows * blocks_per_row,
      threads,
      [&](uint64_t u, Stats& s, float* a, float* b, float* out) {
        const uint64_t row = u / blocks_per_row;
        const uint64_t first = (u % blocks_per_row) * kBlock;
        const size_t n = std::min<uint64_t>(kBlock, cols - first);
        const float x = grid_point(row, rows, 0xA11CE);
        std::fill(a, a + n, x);
        std::memcpy(b, ys.data() + first, n * sizeof(float));
        f.eval(a, b, out, n);
        for (size_t j = 0; j < n; ++j) {
          double r;
          if (!ref(a[j], b[j], &r)) {
            ++s.skipped;
            continue;
          }
          s.add(a[j], b[j], out[j], r);
        }
      });
}

void usage() {
  std::printf(
      "usage: max_ulp [--binary-cases N] [--threads N] [--max-iterations N] "
      "[fn ...]\n"
      "  --binary-cases N    grid size for binary functions (default 2^40)\n"
      "  --threads N         worker threads (default: all hardware threads)\n"
      "  --max-iterations N  igamma/igammac reference series cap; points\n"
      "                      where it is hit are skipped (default 1000000)\n"
      "  --list              print the function names and exit\n"
      "Unary functions are always tested on all 2^32 inputs.\n");
}

} // namespace

int main(int argc, char** argv) {
  mathlib::tools::require_backend();
  uint64_t binary_cases = uint64_t{1} << 40;
  int threads = std::max(1u, std::thread::hardware_concurrency());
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
    } else if (arg == "--binary-cases" && i + 1 < argc) {
      binary_cases = mathlib::tools::parse_count(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      threads = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--max-iterations" && i + 1 < argc) {
      g_max_iterations =
          static_cast<long>(mathlib::tools::parse_count(argv[++i]));
    } else if (arg.rfind("--", 0) == 0) {
      usage();
      return 2;
    } else {
      names.push_back(arg);
    }
  }

  std::printf(
      "backend %s, %d lanes, %d threads, binary grid %" PRIu64 " cases\n",
      mathlib::tools::backend_name(),
      mathlib::Vec<float>::size(),
      threads,
      binary_cases);
  std::printf(
      "%-10s %10s %8s %16s %16s %16s %24s %10s %10s %8s\n",
      "function",
      "max ulp",
      "!=CR %",
      "worst a",
      "worst b",
      "result",
      "reference",
      "special",
      "skipped",
      "seconds");
  for (const Function* f : mathlib::tools::select_functions(names)) {
    const auto start = std::chrono::steady_clock::now();
    const RefFn ref = reference_for(f->name);
    const Stats s = f->arity == 1
        ? measure_unary(*f, ref, threads)
        : measure_binary(*f, ref, binary_cases, threads);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    char worst_b[32] = "-";
    if (f->arity == 2) {
      std::snprintf(worst_b, sizeof worst_b, "%a", s.worst_b);
    }
    std::printf(
        "%-10s %10.4f %8.4f %16a %16s %16a %24a %10" PRIu64 " %10" PRIu64
        " %8.1f\n",
        f->name,
        s.max_error,
        s.numeric ? 100.0 * s.not_correctly_rounded / s.numeric : 0.0,
        s.worst_a,
        worst_b,
        s.worst_y,
        s.worst_r,
        s.special,
        s.skipped,
        seconds);
    if (s.has_special_example) {
      std::printf(
          "           first special mismatch: f(%a, %a) = %a, reference %a\n",
          s.special_a,
          s.special_b,
          s.special_y,
          s.special_r);
    }
    std::fflush(stdout);
  }
  return 0;
}
