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
# (SVE-256 or AVX512), each running every kernel, at -O0 so that nothing is
# inlined away, and fails if their objects define a common mathlib symbol.
# Then links them wide-first at -O2 and runs both entry points. The baseline
# one must print the hash it prints when linked alone. The wide one must
# return without running on a CPU that lacks the extension, and where it runs
# its results must equal the baseline's.
# On aarch64 the wide backend is SVE, which GCC 14 cannot compile: with g++ the
# test is skipped there. CXX may be a cross compiler with its flags; EMU, if
# set, is then the emulator to run the binaries under and NM the nm to read
# the objects with.
# Usage: backend_collision.sh [CXX]
cxx=${1:-c++}; here=$(dirname "$0"); out=${TMPDIR:-/tmp}/collision.$$; mkdir -p "$out"
std="-std=c++20 -O2"; link="-lpthread $LDFLAGS"
machine=$($cxx -dumpmachine)
case $machine in
  x86_64* | amd64*) wide="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma -DMATHLIB_AVX512"; base="-mavx2 -mfma" ;;
  *) wide="-march=armv8.2-a+sve -msve-vector-bits=256 -DMATHLIB_SVE"; base="" ;;
esac
for o in base wide; do
  [ $o = base ] && flags=$base || flags=$wide
  if ! $cxx -std=c++20 -O0 $flags -DENTRY=entry_$o -c "$here/backend_entry.cpp" -o "$out/$o.O0.o" 2>"$out/err"; then
    case "$o-$machine-$cxx" in
      wide-aarch64*g++*) echo "skipped: $cxx cannot compile the SVE backend"; exit 0 ;;
    esac
    cat "$out/err"; exit 2
  fi
  $cxx $std $flags -DENTRY=entry_$o -c "$here/backend_entry.cpp" -o "$out/$o.o" || exit 2
done
$cxx $std -c "$here/backend_collision_main.cpp" -o "$out/main.o" || exit 2
$cxx $std -DBASE_ONLY -c "$here/backend_collision_main.cpp" -o "$out/main_base.o" || exit 2
for o in base wide; do
  ${NM:-nm} "$out/$o.O0.o" | awk 'NF == 3 && $2 != "U" && $3 ~ /mathlib/ { print $3 }' | sort -u > "$out/$o.syms"
done
[ -s "$out/base.syms" ] && [ -s "$out/wide.syms" ] || { echo "FAIL: no mathlib symbols found in the objects"; exit 2; }
common=$(comm -12 "$out/base.syms" "$out/wide.syms")
status=0
if [ -n "$common" ]; then
  echo "FAIL: both backends define:"; echo "$common" | c++filt | sed 's/^/  /'; status=1
else
  echo "ok: no mathlib symbol is defined by both backends ($(wc -l < "$out/base.syms" | tr -d ' ') and $(wc -l < "$out/wide.syms" | tr -d ' ') checked)"
fi
$cxx $link "$out/main_base.o" "$out/base.o" -o "$out/alone" || exit 2
$cxx $link "$out/main.o" "$out/wide.o" "$out/base.o" -o "$out/linked" || exit 2
$EMU "$out/alone" > "$out/alone.txt"; rc=$?
if [ $rc -ne 0 ]; then
  cat "$out/alone.txt"; echo "FAIL: the baseline backend alone exited with status $rc"; exit 1
fi
$EMU "$out/linked" > "$out/linked.txt"; rc=$?
cat "$out/linked.txt"
if [ $rc -ne 0 ]; then
  echo "FAIL: exit status $rc with the wide backend linked first"; status=1
elif [ "$(head -1 "$out/alone.txt")" != "$(head -1 "$out/linked.txt")" ]; then
  echo "FAIL: linked alone the baseline backend gives another hash: $(head -1 "$out/alone.txt")"; status=1
else
  echo "ok: the baseline results are the same with and without the wide backend linked first"
fi
exit $status
