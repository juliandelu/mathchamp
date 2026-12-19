#!/bin/sh
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Builds sve_vl_mismatch for each SVE width and runs every build at every
# vector length this machine offers: under qemu-aarch64 (user mode), if it is
# installed, at 128, 256 and 512 bits and on a CPU without SVE; otherwise
# natively, at whatever the CPU runs.
# Usage: run_sve_matrix.sh [CXX] [--skip-guard]
# Needs an aarch64 host and clang: GCC cannot compile the SVE backend.
#
# Expected: exit 0 where the lengths agree, exit 3 (refused) everywhere else.
# With --skip-guard the kernel runs regardless, which shows what the guard
# prevents; that mode always exits 0.
cxx=${1:-c++}; arg=$2; here=$(dirname "$0"); out=${TMPDIR:-/tmp}/sve_matrix.$$
case $(uname -m) in
  aarch64 | arm64) ;;
  *) echo "skipped: needs an aarch64 host"; exit 0 ;;
esac
mkdir -p "$out"; status=0
qemu=; command -v qemu-aarch64 >/dev/null 2>&1 && qemu=qemu-aarch64
if [ -n "$qemu" ]; then
  lengths="128 256 512 none"
else
  # The length this CPU runs at, in bits; "none" without SVE, and wherever
  # the kernel does not say (only Linux does).
  lengths=none
  [ -r /proc/sys/abi/sve_default_vector_length ] &&
    lengths=$(($(cat /proc/sys/abi/sve_default_vector_length) * 8))
fi
$cxx -std=c++20 -O2 -c "$here/sve_vl_mismatch.cpp" -o "$out/main.o" || exit 2
for build in 128 256 512; do
  $cxx -std=c++20 -O2 -march=armv8.2-a+sve -msve-vector-bits=$build -DMATHLIB_SVE \
    -c "$here/sve_vl_kernel.cpp" -o "$out/k$build.o" || exit 2
  $cxx "$out/main.o" "$out/k$build.o" -o "$out/t$build" || exit 2
  for run in $lengths; do
    emu=
    if [ $run = none ]; then
      [ -n "$arg" ] && continue # RDVL without SVE is an illegal instruction
      want=3; [ -n "$qemu" ] && emu="$qemu -cpu max,sve=off"
    else
      [ $run = $build ] && want=0 || want=3
      [ -n "$qemu" ] && emu="$qemu -cpu max,sve-default-vector-length=$((run / 8))"
    fi
    echo "--- built for $build, run at $run"
    $emu "$out/t$build" $arg; rc=$?
    echo "    exit status $rc"
    [ -z "$arg" ] && [ $rc -ne $want ] && { echo "    FAIL: expected $want"; status=1; }
  done
done
exit $status
