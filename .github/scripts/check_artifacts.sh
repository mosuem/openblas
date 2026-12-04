#!/usr/bin/env bash
# Verifies the exported symbols and dynamic linkage of an OpenBLAS + LAPACKE
# artifact pair so that broken binaries are never released.
#
# Usage: check_artifacts.sh <format> <openblas-lib> <lapacke-lib> \
#          [<openblas-static-lib> <lapacke-static-lib>]
#   format: elf | macho | pe
#
# The static libraries (for the link hook) are checked for the same symbols.
#
# Environment:
#   NM        nm-compatible tool (default: nm)
#   READELF   readelf-compatible tool for ELF (default: readelf)
#   OBJDUMP   objdump-compatible tool for PE (default: objdump)
#   MAX_GLIBC maximum allowed GLIBC_x.y symbol version for ELF (optional)
#   PAGE_ALIGN required minimum ELF LOAD segment alignment (optional, e.g. 16384)
set -euo pipefail

format="$1"
openblas="$2"
lapacke="$3"
openblas_static="${4:-}"
lapacke_static="${5:-}"
NM="${NM:-nm}"
READELF="${READELF:-readelf}"
OBJDUMP="${OBJDUMP:-objdump}"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

expect_match() {
  local regex="$1" what="$2"
  shift 2
  local out
  out="$("$@")"
  if grep -Eq -- "$regex" <<<"$out"; then
    echo "OK: $what"
  else
    echo "$out" >&2
    fail "expected: $what"
  fi
}

openblas_required=(
  cblas_sdot cblas_ddot cblas_dgemm cblas_sgemm cblas_zgemm cblas_cgemm
  cblas_daxpy cblas_dgemv cblas_dtrsm cblas_idamax
  openblas_get_config openblas_get_corename openblas_get_num_procs
  openblas_get_num_threads openblas_get_parallel openblas_set_num_threads
  dgesv_ dgetrf_ dpotrf_ dsyevd_ dgesdd_ zheevd_
)
lapacke_required=(
  LAPACKE_sgesv LAPACKE_dgesv LAPACKE_cgesv LAPACKE_zgesv
  LAPACKE_dgetrf LAPACKE_dgetri LAPACKE_dpotrf LAPACKE_dpotrs
  LAPACKE_dgeqrf LAPACKE_dorgqr LAPACKE_zungqr LAPACKE_dsyevd LAPACKE_zheevd
  LAPACKE_dgeev LAPACKE_zgeev LAPACKE_dgesvd LAPACKE_dgesdd LAPACKE_dgelsd
  LAPACKE_dgesv_work LAPACKE_zgesdd_work
)

exported_symbols() {
  case "$format" in
    elf) "$NM" -D --defined-only "$1" | awk '{print $NF}' | sed 's/@.*//' ;;
    macho) "$NM" -gU "$1" | awk '{print $NF}' | sed 's/^_//' ;;
    pe)
      # Works for both GNU objdump and llvm-objdump output: the export table
      # lists each exported name as a separate token (imports are never
      # cblas_*/openblas_*/LAPACKE_* names for these libraries).
      "$OBJDUMP" -p "$1" | tr -s ' \t\r' '\n\n\n'
      ;;
  esac
}

check_exports() {
  local lib="$1"
  shift
  local syms
  syms="$(exported_symbols "$lib" | LC_ALL=C sort -u)"
  local count
  count="$(wc -l <<<"$syms" | tr -d ' ')"
  echo "$lib exports ${count} symbols"
  for s in "$@"; do
    grep -qx "$s" <<<"$syms" || fail "$lib does not export $s"
  done
}

check_exports "$openblas" "${openblas_required[@]}"
check_exports "$lapacke" "${lapacke_required[@]}"

if [[ -n "$openblas_static" ]]; then
  static_symbols() {
    case "$format" in
      elf) "$NM" -g --defined-only "$1" 2>/dev/null | awk 'NF == 3 {print $3}' ;;
      macho) "$NM" -gU "$1" 2>/dev/null | awk 'NF == 3 {print $3}' | sed 's/^_//' ;;
      *) fail "static libraries are not supported for $format" ;;
    esac
  }
  for pair in "$openblas_static:openblas" "$lapacke_static:lapacke"; do
    lib="${pair%:*}"
    syms="$(static_symbols "$lib" | LC_ALL=C sort -u)"
    echo "$lib defines $(wc -l <<<"$syms" | tr -d ' ') symbols"
    if [[ "${pair##*:}" == openblas ]]; then
      required=("${openblas_required[@]}")
    else
      required=("${lapacke_required[@]}")
    fi
    for s in "${required[@]}"; do
      grep -qx "$s" <<<"$syms" || fail "$lib does not define $s"
    done
  done
fi
# The CBLAS asset must not also carry LAPACKE (that lives in its own asset).
if grep -qx 'LAPACKE_dgesv' <<<"$(exported_symbols "$openblas")"; then
  fail "$openblas unexpectedly exports LAPACKE_dgesv"
fi

case "$format" in
  elf)
    expect_match 'SONAME.*\[libopenblas\.so\]' "$openblas SONAME is libopenblas.so" \
      "$READELF" -d "$openblas"
    expect_match 'SONAME.*\[liblapacke\.so\]' "$lapacke SONAME is liblapacke.so" \
      "$READELF" -d "$lapacke"
    expect_match 'NEEDED.*\[libopenblas\.so\]' "$lapacke depends on libopenblas.so" \
      "$READELF" -d "$lapacke"
    expect_match 'RUNPATH.*\[\$ORIGIN\]' "$lapacke RUNPATH is \$ORIGIN" \
      "$READELF" -d "$lapacke"
    if [[ -n "${MAX_GLIBC:-}" ]]; then
      for lib in "$openblas" "$lapacke"; do
        newest="$(
          "$NM" -D "$lib" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' |
            sort -t. -k1,1n -k2,2n -k3,3n | tail -n1
        )"
        echo "$lib newest GLIBC symbol version: ${newest:-none}"
        if [[ -n "$newest" ]] &&
          [[ "$(printf '%s\n%s\n' "$newest" "$MAX_GLIBC" | sort -t. -k1,1n -k2,2n -k3,3n | tail -n1)" != "$MAX_GLIBC" ]]; then
          fail "$lib requires GLIBC_$newest > GLIBC_$MAX_GLIBC"
        fi
      done
    fi
    if [[ -n "${PAGE_ALIGN:-}" ]]; then
      for lib in "$openblas" "$lapacke"; do
        "$READELF" -lW "$lib" | awk '$1=="LOAD"{print $NF}' | while read -r align; do
          if (($((align)) < PAGE_ALIGN)); then
            fail "$lib has LOAD segment alignment $align < $PAGE_ALIGN"
          fi
        done
        echo "$lib LOAD segments are aligned to >= $PAGE_ALIGN"
      done
    fi
    ;;
  macho)
    expect_match '^@rpath/libopenblas\.dylib$' "$openblas install name" otool -D "$openblas"
    expect_match '^@rpath/liblapacke\.dylib$' "$lapacke install name" otool -D "$lapacke"
    expect_match '@rpath/libopenblas\.dylib' "$lapacke depends on @rpath/libopenblas.dylib" \
      otool -L "$lapacke"
    expect_match 'path @loader_path' "$lapacke has an @loader_path rpath" otool -l "$lapacke"
    for lib in "$openblas" "$lapacke"; do
      if otool -L "$lib" | tail -n +2 | awk '{print $1}' |
        grep -Ev '^(@rpath/lib(openblas|lapacke)\.dylib|/usr/lib/|/System/)'; then
        fail "$lib links against non-system libraries (see above)"
      fi
      otool -l "$lib" | grep -A4 LC_BUILD_VERSION || true
      lipo -info "$lib"
      codesign --verify --verbose "$lib"
    done
    ;;
  pe)
    expect_match 'DLL Name: openblas\.dll' "$lapacke imports openblas.dll" \
      "$OBJDUMP" -p "$lapacke"
    for lib in "$openblas" "$lapacke"; do
      if "$OBJDUMP" -p "$lib" | grep 'DLL Name' | awk '{print $3}' |
        grep -Eiv '^(openblas\.dll|kernel32\.dll|msvcrt\.dll|ucrtbase\.dll|api-ms-win-.*\.dll|advapi32\.dll|user32\.dll)$'; then
        fail "$lib imports non-system DLLs (see above)"
      fi
    done
    ;;
  *)
    fail "unknown format: $format"
    ;;
esac

echo "Artifact checks passed for $openblas and $lapacke"
