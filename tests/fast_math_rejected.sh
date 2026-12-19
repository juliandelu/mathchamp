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
flags="-ffast-math -Ofast -ffinite-math-only"
# GCC also defines a macro for these two; clang defines none, so mathlib.h
# cannot see them there.
echo | $cxx -dM -E -x c++ - | grep -q __clang__ ||
  flags="$flags -fno-signed-zeros -funsafe-math-optimizations"
for f in $flags; do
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
done
if out=$(try); then
  echo "ok: default flags compile"
else
  echo "FAIL: default flags do not compile:"; echo "$out" | head -5; status=1
fi
exit $status
