#!/usr/bin/env bash
# Builds libopenblas.dylib + liblapacke.dylib for macOS or iOS with the
# OpenBLAS Makefile, with @rpath install names so that both libraries load
# side by side (and get rewritten correctly when Flutter wraps them into
# frameworks).
#
# Usage:
#   build_apple.sh <openblas-src-dir> <out-dir> <target-key> <cc> <cc-flags> \
#     <make-args...>
#
#   <cc>        C compiler (e.g. clang or the path from `xcrun --find clang`)
#   <cc-flags>  extra compiler/linker flags (e.g. "-target ... -isysroot ...")
set -euo pipefail

src_dir="$(cd "$1" && pwd)"
out_dir="$2"
target_key="$3"
cc="$4"
cc_flags="$5"
shift 5

mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
jobs="$(sysctl -n hw.ncpu)"

full_cc="$cc"
if [[ -n "$cc_flags" ]]; then
  full_cc="$cc $cc_flags"
fi

# Run the phases sequentially: they all update libopenblas.a.
make -C "$src_dir" -j"$jobs" CC="$full_cc" "$@" libs
make -C "$src_dir" -j"$jobs" CC="$full_cc" "$@" netlib
make -C "$src_dir" -j"$jobs" CC="$full_cc" "$@" shared

test -f "$src_dir/libopenblas.dylib"
stage="$(mktemp -d)"
cp "$src_dir/libopenblas.dylib" "$stage/libopenblas.dylib"
install_name_tool -id @rpath/libopenblas.dylib "$stage/libopenblas.dylib"

CC="$cc" EXTRA_CFLAGS="$cc_flags" "$script_dir/build_lapacke.sh" \
  "$src_dir" "$stage" darwin "$stage/liblapacke.dylib"

for lib in libopenblas liblapacke; do
  strip -x "$stage/${lib}.dylib"
  # install_name_tool/strip invalidate the signature; re-sign ad hoc.
  codesign --force --sign - "$stage/${lib}.dylib"
  cp "$stage/${lib}.dylib" "$out_dir/${lib}-${target_key}.dylib"
done
rm -rf "$stage"
ls -la "$out_dir"
