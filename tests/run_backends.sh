#!/bin/sh
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Builds one test source for every backend this machine can build and runs
# each build where it can run: natively, or under qemu user-mode emulation
# where qemu is installed (then with the SVE vector length pinned to the
# build's). A build this CPU cannot execute is reported as skipped: it refuses
# to run, with exit status 3, or dies of an illegal instruction before it gets
# that far (132), since the whole program is compiled for the extension.
# Usage: run_backends.sh <test.cpp>
src=$1; out=${TMPDIR:-/tmp}/backends.$$; mkdir -p "$out"; status=0
std="-std=c++20 -O2"
sve="-march=armv8.2-a+sve"
have() { command -v "$1" >/dev/null 2>&1; }
# try <label> <emulator or ""> <expected exit status: 0, 3 or 0or3> <compiler and flags...>
try() {
  label=$1; emu=$2; want=$3; shift 3
  if ! "$@" $std "$src" -o "$out/t" -lpthread 2>"$out/err"; then
    case "$label" in
      g++*sve[0-9]*) echo "== $label: skipped, GCC cannot compile the SVE backend" ;;
      *) echo "== $label: COMPILE FAILED"; head -5 "$out/err"; status=1 ;;
    esac
    return
  fi
  { $emu "$out/t" >"$out/log" 2>&1; } 2>/dev/null; rc=$?
  case "$want-$rc" in
    0-0 | 0or3-0) echo "== $label"; tail -4 "$out/log" ;;
    3-3) echo "== $label: refused to run, as it must" ;;
    0or3-3 | 0or3-132) echo "== $label: skipped, this CPU cannot run it" ;;
    *) echo "== $label: FAILED with exit status $rc"; tail -4 "$out/log"; status=1 ;;
  esac
}
case $(uname -m) in
  x86_64 | amd64)
    for cxx in clang++ g++; do
      have $cxx || { echo "== $cxx: not installed, skipped"; continue; }
      try "$cxx avx2" "" 0or3 $cxx -mavx2 -mfma
      try "$cxx avx512" "" 0or3 $cxx -mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma -DMATHLIB_AVX512
    done ;;
  aarch64 | arm64)
    for cxx in clang++ g++; do
      have $cxx || { echo "== $cxx: not installed, skipped"; continue; }
      try "$cxx neon" "" 0 $cxx
      if have qemu-aarch64; then
        # NEON built for a CPU with SVE: the compiler may use SVE
        # instructions, so the build must refuse on a CPU without SVE.
        try "$cxx neon built with +sve" "qemu-aarch64 -cpu max" 0 $cxx $sve
        try "$cxx neon built with +sve, on a CPU without SVE" "qemu-aarch64 -cpu max,sve=off" 3 $cxx $sve
        for b in 128 256 512; do
          try "$cxx sve$b" "qemu-aarch64 -cpu max,sve-default-vector-length=$((b / 8))" 0 \
            $cxx $sve -msve-vector-bits=$b -DMATHLIB_SVE
        done
        # NEON built for one SVE length: the compiler assumes it wherever
        # it uses SVE, so the build must refuse at any other.
        try "$cxx neon built with +sve at 256 bits" "qemu-aarch64 -cpu max,sve-default-vector-length=32" 0 \
          $cxx $sve -msve-vector-bits=256
        try "$cxx neon built with +sve at 256 bits, on a CPU running at 128" \
          "qemu-aarch64 -cpu max,sve-default-vector-length=16" 3 $cxx $sve -msve-vector-bits=256
      else
        try "$cxx neon built with +sve" "" 0or3 $cxx $sve
        for b in 128 256 512; do
          try "$cxx sve$b" "" 0or3 $cxx $sve -msve-vector-bits=$b -DMATHLIB_SVE
        done
      fi
    done
    # AVX2 under emulation, where a cross compiler and qemu are installed.
    # qemu does not emulate AVX512: that backend needs an x86-64 host.
    if have qemu-x86_64; then
      have clang++ && try "clang++ avx2 (emulated)" "qemu-x86_64 -cpu max" 0 \
        clang++ --target=x86_64-linux-gnu -mavx2 -mfma -static
      have x86_64-linux-gnu-g++ && try "g++ avx2 (emulated)" "qemu-x86_64 -cpu max" 0 \
        x86_64-linux-gnu-g++ -mavx2 -mfma -static
    fi ;;
  *) echo "unsupported machine: $(uname -m)"; exit 2 ;;
esac
exit $status
