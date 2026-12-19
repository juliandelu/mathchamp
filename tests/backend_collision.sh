#!/bin/sh
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Two backends linked into one binary must not share any mathlib symbol: each
# defines the same functions over a Vec of a different size, and the linker
# keeps one copy of an inline function, whichever object comes first.
#
# Builds the baseline backend of this machine (NEON or AVX2) and the wide one
# (SVE-256 or AVX512), at -O0 so that nothing is inlined away, fails if their
# objects define a common mathlib symbol, then links them wide-first at -O2
# and runs the baseline entry point, which must work on a CPU that lacks the
# wide extension.
# On aarch64 the wide backend is SVE, which GCC 14 cannot compile: with g++ the
# test is skipped there.
# Usage: backend_collision.sh [CXX]
cxx=${1:-c++}; here=$(dirname "$0"); out=${TMPDIR:-/tmp}/collision.$$; mkdir -p "$out"
std="-std=c++20 -O2"
case $(uname -m) in
  x86_64) wide="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma -DMATHLIB_AVX512"; base="-mavx2 -mfma" ;;
  *) wide="-march=armv8.2-a+sve -msve-vector-bits=256 -DMATHLIB_SVE"; base="" ;;
esac
for o in base wide; do
  [ $o = base ] && flags=$base || flags=$wide
  if ! $cxx -std=c++20 -O0 $flags -DENTRY=entry_$o -c "$here/backend_entry.cpp" -o "$out/$o.O0.o" 2>"$out/err"; then
    case "$o-$(uname -m)-$cxx" in
      wide-aarch64-*g++*) echo "skipped: $cxx cannot compile the SVE backend"; exit 0 ;;
    esac
    cat "$out/err"; exit 2
  fi
  $cxx $std $flags -DENTRY=entry_$o -c "$here/backend_entry.cpp" -o "$out/$o.o" || exit 2
done
$cxx $std -c "$here/backend_collision_main.cpp" -o "$out/main.o" || exit 2
for o in base wide; do
  nm "$out/$o.O0.o" | awk 'NF == 3 && $2 != "U" && $3 ~ /mathlib/ { print $3 }' | sort -u > "$out/$o.syms"
done
common=$(comm -12 "$out/base.syms" "$out/wide.syms")
status=0
if [ -n "$common" ]; then
  echo "FAIL: both backends define:"; echo "$common" | c++filt | sed 's/^/  /'; status=1
else
  echo "ok: no mathlib symbol is defined by both backends"
fi
$cxx "$out/main.o" "$out/wide.o" "$out/base.o" -o "$out/linked" || exit 2
"$out/linked"; rc=$?
if [ $rc -ne 0 ]; then
  echo "FAIL: baseline entry point died with status $rc when linked after the wide backend"; status=1
fi
exit $status
