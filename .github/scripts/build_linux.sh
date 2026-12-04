#!/usr/bin/env bash
# Builds libopenblas.so + liblapacke.so for Linux with the OpenBLAS Makefile,
# plus the static libopenblas.a + liblapacke.a that the link hook links into
# tree-shaken shared libraries.
#
# Intended to run inside a manylinux_2_28 container (glibc 2.28 baseline) so
# the resulting binaries load on all mainstream distributions from 2019 on,
# but works on any Linux host with gcc and make.
#
# Usage: build_linux.sh <openblas-src-dir> <out-dir> <target-key> <make-args...>
set -euo pipefail

src_dir="$(cd "$1" && pwd)"
out_dir="$2"
target_key="$3"
shift 3

mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
jobs="$(getconf _NPROCESSORS_ONLN)"

gcc --version 2>&1 | sed -n 1p
ldd --version 2>&1 | sed -n 1p

# Run the phases sequentially: they all update libopenblas.a.
make -C "$src_dir" -j"$jobs" "$@" libs
make -C "$src_dir" -j"$jobs" "$@" netlib
make -C "$src_dir" -j"$jobs" "$@" shared

# FIXED_LIBNAME=1 makes OpenBLAS produce libopenblas.so with SONAME
# libopenblas.so (the canonical name used by the Dart build hook).
test -f "$src_dir/libopenblas.so"
cp "$src_dir/libopenblas.so" "$out_dir/libopenblas-${target_key}.so"
# libopenblas.so is linked from the objects in libopenblas.a, so they are
# position independent.
cp "$src_dir/libopenblas.a" "$out_dir/libopenblas-${target_key}.a"

# liblapacke links against the canonical name, so stage it under that name.
stage="$(mktemp -d)"
cp "$src_dir/libopenblas.so" "$stage/libopenblas.so"
CC=gcc STATIC_OUT="$out_dir/liblapacke-${target_key}.a" \
  "$script_dir/build_lapacke.sh" "$src_dir" "$stage" linux \
  "$out_dir/liblapacke-${target_key}.so"
rm -rf "$stage"

strip --strip-unneeded "$out_dir/libopenblas-${target_key}.so" \
  "$out_dir/liblapacke-${target_key}.so"
# Keep the symbols of the static libraries for linking.
strip --strip-debug "$out_dir/libopenblas-${target_key}.a" \
  "$out_dir/liblapacke-${target_key}.a"
ls -la "$out_dir"
