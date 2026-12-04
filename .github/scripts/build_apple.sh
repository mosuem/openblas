#!/usr/bin/env bash
# Builds libopenblas.dylib + liblapacke.dylib for macOS or iOS with the
# OpenBLAS Makefile, with @rpath install names so that both libraries load
# side by side (and get rewritten correctly when Flutter wraps them into
# frameworks), plus the static libopenblas.a + liblapacke.a that the link hook
# links into tree-shaken dynamic libraries.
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

# OpenBLAS derives AR/RANLIB from CC and mishandles compilers with embedded
# flags, so wrap the cross compiler in a flag-free script and pass the
# archiver tools explicitly.
full_cc="$cc"
wrapper_dir="$(mktemp -d)"
if [[ -n "$cc_flags" ]]; then
  full_cc="${wrapper_dir}/cc-wrapper"
  printf '#!/bin/sh\nexec %s %s "$@"\n' "$cc" "$cc_flags" >"$full_cc"
  chmod +x "$full_cc"
fi
tools=(AR="$(xcrun --find ar)" RANLIB="$(xcrun --find ranlib)")

# Run the phases sequentially: they all update libopenblas.a.
# Pass -Wl,-no_deduplicate on the shared link as belt-and-suspenders against
# Apple ld-prime deduplicating local labels in hand-written assembly kernels
# (OpenBLAS upstream issue #6089).
for phase in libs netlib shared; do
  if [[ "$phase" == "shared" ]]; then
    make -C "$src_dir" -j"$jobs" CC="$full_cc" "${tools[@]}" LDFLAGS="-Wl,-no_deduplicate" "$@" "$phase"
  else
    make -C "$src_dir" -j"$jobs" CC="$full_cc" "${tools[@]}" "$@" "$phase"
  fi
done

test -f "$src_dir/libopenblas.dylib"
stage="$(mktemp -d)"
cp "$src_dir/libopenblas.dylib" "$stage/libopenblas.dylib"
install_name_tool -id @rpath/libopenblas.dylib "$stage/libopenblas.dylib"

CC="$cc" EXTRA_CFLAGS="$cc_flags" AR="$(xcrun --find ar)" \
  STATIC_OUT="$out_dir/liblapacke-${target_key}.a" \
  "$script_dir/build_lapacke.sh" "$src_dir" "$stage" darwin \
  "$stage/liblapacke.dylib"

for lib in libopenblas liblapacke; do
  strip -x "$stage/${lib}.dylib"
  # install_name_tool/strip invalidate the signature; re-sign ad hoc.
  codesign --force --sign - "$stage/${lib}.dylib"
  cp "$stage/${lib}.dylib" "$out_dir/${lib}-${target_key}.dylib"
done
# Keep the symbols of the static libraries for linking.
cp "$src_dir/libopenblas.a" "$out_dir/libopenblas-${target_key}.a"
strip -S "$out_dir/libopenblas-${target_key}.a" \
  "$out_dir/liblapacke-${target_key}.a"
rm -rf "$stage" "$wrapper_dir"
ls -la "$out_dir"
