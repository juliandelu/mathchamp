#!/bin/sh
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# mathlib.h must refuse to compile under flags that let the compiler assume
# there is no NaN or infinity, or reorder the arithmetic: the kernels then
# return wrong values for ordinary inputs, with no diagnostic.
# Usage: fast_math_rejected.sh [CXX]
cxx=${1:-c++}; here=$(dirname "$0"); status=0
# x86-64 needs its instruction-set flags before mathlib.h compiles at all.
case $($cxx -dumpmachine) in x86_64* | amd64*) isa="-mavx2 -mfma" ;; *) isa= ;; esac
try() {
  echo '#include "'"$here"'/../mathlib.h"' |
    $cxx -std=c++20 -O2 $isa "$@" -x c++ -fsyntax-only - 2>&1
}
# One flag set per line.
flags="-ffast-math
-Ofast
-ffinite-math-only"
if echo | $cxx -dM -E -x c++ - | grep -q __clang__; then
  # Clang defines a macro for these only on aarch64 (__ARM_FP_FAST), so only
  # there can mathlib.h see them. -ffp-model=fast is the same as -ffast-math
  # up to clang 19 and has been weaker since.
  case $($cxx -dumpmachine) in
    aarch64* | arm64*) flags="$flags
-funsafe-math-optimizations
-ffast-math -fno-finite-math-only
-ffp-model=fast" ;;
  esac
else
  # GCC defines a macro for each of these wherever it takes effect.
  flags="$flags
-fno-signed-zeros
-funsafe-math-optimizations
-ffast-math -fno-finite-math-only
-fassociative-math -fno-signed-zeros -fno-trapping-math"
fi
while read -r f; do
  # Only the fast-math refusal counts: mathlib.h has other #errors, and any
  # of them stops the compile too.
  if out=$(try $f); then
    echo "FAIL: mathlib.h compiles with $f"; status=1
  elif echo "$out" | grep -q "mathlib needs IEEE semantics"; then
    echo "ok: rejected $f"
  else
    echo "FAIL: $f stopped the compile for another reason:"
    echo "$out" | head -5; status=1
  fi
done <<EOF
$flags
EOF
if out=$(try); then
  echo "ok: default flags compile"
else
  echo "FAIL: default flags do not compile:"; echo "$out" | head -5; status=1
fi
exit $status
