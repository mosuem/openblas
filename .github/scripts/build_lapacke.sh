#!/usr/bin/env bash
# Builds the standalone LAPACKE shared library from the LAPACKE C sources that
# ship inside the OpenBLAS source tree (lapack-netlib/LAPACKE), linked against
# an already-built OpenBLAS shared library (which provides BLAS + LAPACK).
#
# This mirrors the usual Linux distribution layout: liblapacke depends on the
# BLAS/LAPACK provider by its canonical name (libopenblas.so,
# libopenblas.dylib, openblas.dll) and finds it next to itself
# ($ORIGIN / @loader_path rpath).
#
# Usage:
#   build_lapacke.sh <openblas-src-dir> <openblas-lib-dir> <platform> <out-file>
#
#   platform: linux | android | darwin | windows
#
# Environment:
#   CC             C compiler (default: cc)
#   EXTRA_CFLAGS   additional compiler flags (e.g. -arch, -isysroot, --target)
#   EXTRA_LDFLAGS  additional linker flags
#   JOBS           parallel compile jobs (default: number of CPUs)
#   STATIC_OUT     if set, also archive the objects into this static library
#                  (liblapacke.a, for the link hook; not for windows)
#   AR             archiver for STATIC_OUT (default: ar)
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 <openblas-src-dir> <openblas-lib-dir> <platform> <out-file>" >&2
  exit 2
fi

src_dir="$(cd "$1" && pwd)"
lib_dir="$(cd "$2" && pwd)"
platform="$3"
out_file="$4"
out_dir="$(mkdir -p "$(dirname "$out_file")" && cd "$(dirname "$out_file")" && pwd)"
out_file="${out_dir}/$(basename "$out_file")"

CC="${CC:-cc}"
EXTRA_CFLAGS="${EXTRA_CFLAGS:-}"
EXTRA_LDFLAGS="${EXTRA_LDFLAGS:-}"
AR="${AR:-ar}"
static_out="${STATIC_OUT:-}"
if [[ -n "$static_out" ]]; then
  if [[ "$platform" == windows ]]; then
    echo "STATIC_OUT is not supported for windows" >&2
    exit 2
  fi
  static_dir="$(mkdir -p "$(dirname "$static_out")" && cd "$(dirname "$static_out")" && pwd)"
  static_out="${static_dir}/$(basename "$static_out")"
fi
if [[ -z "${JOBS:-}" ]]; then
  JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
fi

lapacke_dir="${src_dir}/lapack-netlib/LAPACKE"
include_dir="${lapacke_dir}/include"
if [[ ! -f "${include_dir}/lapacke_mangling.h" ]]; then
  cp "${include_dir}/lapacke_mangling_with_flags.h.in" \
    "${include_dir}/lapacke_mangling.h"
fi

# Same flags OpenBLAS itself uses for LAPACKE (see LAPACK_CFLAGS in
# Makefile.system), with the 32-bit integer interface (INTERFACE64=0).
cflags="-O2 -DHAVE_LAPACK_CONFIG_H -I${include_dir}"
case "$platform" in
  linux | android | darwin)
    cflags="${cflags} -fPIC"
    ;;
  windows)
    cflags="${cflags} -DOPENBLAS_OS_WINDOWS -DLAPACK_COMPLEX_STRUCTURE"
    ;;
  *)
    echo "unknown platform: $platform" >&2
    exit 2
    ;;
esac
cflags="${cflags} ${EXTRA_CFLAGS}"

obj_dir="$(mktemp -d)"
trap 'rm -rf "$obj_dir"' EXIT

# All LAPACKE wrappers that a regular (non-XBLAS) LAPACKE build contains,
# i.e. lapack-netlib/LAPACKE/src/Makefile without USEXBLAS and without
# LAPACKE_WITH_TMG: skip the extra-precise ?{ge,gb,po,sy,he}{rfsx,svxx}
# wrappers (need XBLAS) and the test matrix generator wrappers
# (?latms, ?lagge, ?laghe, ?lagsy; need the LAPACK testing library).
sources_file="${obj_dir}/sources.txt"
(
  cd "$lapacke_dir"
  ls src/*.c utils/*.c | LC_ALL=C sort |
    grep -Ev '/lapacke_[cdsz]la(tms|gge|ghe|gsy)(_work)?\.c$' |
    grep -Ev '/lapacke_[cdsz](ge|gb|po|sy|he)(rfsx|svxx)(_work)?\.c$'
) >"$sources_file"
count="$(wc -l <"$sources_file" | tr -d ' ')"
echo "Compiling ${count} LAPACKE sources with ${CC} (${JOBS} jobs)"

export CC cflags lapacke_dir obj_dir
# shellcheck disable=SC2016
xargs -P "$JOBS" -n 32 sh -c '
  for f in "$@"; do
    o="$obj_dir/$(echo "$f" | tr "/" "_").o"
    $CC $cflags -c "$lapacke_dir/$f" -o "$o" || exit 255
  done
' sh <"$sources_file"

# The response file lists object paths relative to obj_dir (and the link runs
# from there) so that native Windows toolchains under MSYS2 can read it.
cd "$obj_dir"
objs_rsp="objs.rsp"
ls -- *.o >"$objs_rsp"
obj_count="$(wc -l <"$objs_rsp" | tr -d ' ')"
if [[ "$obj_count" -ne "$count" ]]; then
  echo "expected ${count} objects, got ${obj_count}" >&2
  exit 1
fi

if [[ -n "$static_out" ]]; then
  # The same position-independent objects as the shared library, so the link
  # hook can link them into a shared library with only the used functions.
  echo "Archiving ${static_out}"
  rm -f "$static_out"
  # shellcheck disable=SC2046
  "$AR" rcs "$static_out" $(cat "$objs_rsp")
fi

echo "Linking ${out_file}"
case "$platform" in
  linux | android)
    # shellcheck disable=SC2016
    $CC -shared -o "$out_file" "@${objs_rsp}" \
      -L"$lib_dir" -lopenblas \
      -Wl,-soname,liblapacke.so \
      -Wl,--enable-new-dtags -Wl,-rpath,'$ORIGIN' \
      -Wl,--no-undefined -lm \
      $EXTRA_LDFLAGS
    ;;
  darwin)
    $CC -dynamiclib -o "$out_file" "@${objs_rsp}" \
      -L"$lib_dir" -lopenblas \
      -install_name @rpath/liblapacke.dylib \
      -Wl,-rpath,@loader_path \
      -Wl,-headerpad_max_install_names \
      $EXTRA_CFLAGS $EXTRA_LDFLAGS
    ;;
  windows)
    # Native MinGW toolchains under MSYS2 need Windows-style paths.
    if command -v cygpath >/dev/null 2>&1; then
      lib_dir="$(cygpath -m "$lib_dir")"
      out_file="$(cygpath -m "$out_file")"
    fi
    ls -la "$lib_dir"
    # Link the import library by path: `-static` (used to avoid libgcc /
    # winpthread DLL dependencies) disables the .dll.a search for -l.
    $CC -shared -o "$out_file" "@${objs_rsp}" \
      "$lib_dir/libopenblas.dll.a" \
      -Wl,--export-all-symbols \
      -static-libgcc \
      $EXTRA_LDFLAGS
    ;;
esac
echo "Built ${out_file}"
