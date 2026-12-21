#!/bin/sh
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Every backend must give bitwise-equal results. Builds backend_hash for each
# backend this machine can build and run (natively, or under qemu user-mode
# emulation where qemu is installed, then with the SVE vector length pinned
# to the build's) and compares every kernel's hash with the first backend's.
# For a kernel that differs, prints the first inputs on which the two
# backends disagree. A build this CPU cannot execute is reported as skipped:
# it refuses to run, with exit status 3, or dies of an illegal instruction
# before it gets that far (132).
# Usage: backend_agreement.sh [log2 of the inputs per kernel, default 20]
n=${1:-20}; here=$(dirname "$0"); out=${TMPDIR:-/tmp}/agreement.$$; mkdir -p "$out"
std="-std=c++20 -O2"; src="$here/backend_hash.cpp"; status=0; ref=; refemu=
sve="-march=armv8.2-a+sve"
have() { command -v "$1" >/dev/null 2>&1; }
build_run() { # name, emulator ("" for native), compiler and flags...
  name=$1; emu=$2; shift 2
  have "$1" || { echo "== $name: $1 is not installed (skipped)"; return; }
  if ! "$@" $std "$src" -o "$out/$name" -lpthread 2>"$out/$name.err"; then
    echo "== $name: does not compile (skipped)"; return
  fi
  { $emu "$out/$name" "$n" >"$out/$name.txt"; } 2>/dev/null; rc=$?
  if [ $rc -eq 3 ] || { [ $rc -eq 132 ] && [ -z "$emu" ]; }; then
    echo "== $name: this CPU cannot run it (skipped)"; return
  elif [ $rc -ne 0 ]; then
    echo "== $name: FAILED to run, exit status $rc"; status=1; return
  fi
  if [ -z "$ref" ]; then
    ref=$name; refemu=$emu
    echo "== $name: reference, $(wc -l <"$out/$name.txt" | tr -d " ") kernels x 2^$n inputs"; return
  fi
  if cmp -s "$out/$ref.txt" "$out/$name.txt"; then
    echo "== $name: agrees with $ref"; return
  fi
  status=1
  # Any difference fails, a missing or extra line included: the list below
  # only names the kernels both outputs have with different hashes.
  if [ "$(wc -l <"$out/$ref.txt")" -ne "$(wc -l <"$out/$name.txt")" ]; then
    echo "== $name: FAILED, printed $(wc -l <"$out/$name.txt" | tr -d " ") kernels where $ref printed $(wc -l <"$out/$ref.txt" | tr -d " ")"
  fi
  bad=$(diff "$out/$ref.txt" "$out/$name.txt" | awk '/^>/ { print $2 }')
  echo "== $name: DIFFERS from $ref in:" $bad
  for f in $bad; do
    $refemu "$out/$ref" --dump "$f" "$n" >"$out/a.txt"
    $emu "$out/$name" --dump "$f" "$n" >"$out/b.txt"
    echo "   $f: $(diff "$out/a.txt" "$out/b.txt" | grep -c '^>') of $((1 << n)) results differ; first (input a, input b, $ref bits | $name bits):"
    paste -d'|' "$out/a.txt" "$out/b.txt" | awk -F'|' '$1 != $2 { split($2, t, " "); print "     " $1 " | " t[3]; if (++c == 4) exit }'
  done
}
case $(uname -m) in
  x86_64 | amd64)
    avx512="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma -DMATHLIB_AVX512"
    build_run avx2-clang "" clang++ -mavx2 -mfma
    build_run avx2-gcc "" g++ -mavx2 -mfma
    build_run avx512-clang "" clang++ $avx512
    build_run avx512-gcc "" g++ $avx512 ;;
  aarch64 | arm64)
    build_run neon-clang "" clang++
    build_run neon-gcc "" g++
    if have qemu-aarch64; then
      build_run neon-sve-clang "qemu-aarch64 -cpu max" clang++ $sve
      for b in 128 256 512; do
        build_run sve$b-clang "qemu-aarch64 -cpu max,sve-default-vector-length=$((b / 8))" \
          clang++ $sve -msve-vector-bits=$b -DMATHLIB_SVE
      done
    else
      build_run neon-sve-clang "" clang++ $sve
      for b in 128 256 512; do
        build_run sve$b-clang "" clang++ $sve -msve-vector-bits=$b -DMATHLIB_SVE
      done
    fi
    # AVX2 under emulation, where a cross compiler and qemu are installed.
    # qemu does not emulate AVX512: that backend needs an x86-64 host.
    if have qemu-x86_64; then
      build_run avx2-clang "qemu-x86_64 -cpu max" clang++ --target=x86_64-linux-gnu -mavx2 -mfma -static
      build_run avx2-gcc "qemu-x86_64 -cpu max" x86_64-linux-gnu-g++ -mavx2 -mfma -static
    fi ;;
  *) echo "unsupported machine: $(uname -m)"; exit 2 ;;
esac
[ -n "$ref" ] || { echo "no backend could be built and run"; exit 2; }
exit $status
