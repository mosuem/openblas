#!/usr/bin/env bash
# Downloads the pinned upstream OpenBLAS source release and verifies its
# SHA-256 before extracting it.
#
# Usage: fetch_openblas.sh <dest-dir>
# Environment: OPENBLAS_VERSION, OPENBLAS_SHA256 (set by the workflow).
set -euo pipefail

dest="$1"
: "${OPENBLAS_VERSION:?OPENBLAS_VERSION must be set}"
: "${OPENBLAS_SHA256:?OPENBLAS_SHA256 must be set}"

tarball="OpenBLAS-${OPENBLAS_VERSION}.tar.gz"
url="https://github.com/OpenMathLib/OpenBLAS/releases/download/v${OPENBLAS_VERSION}/${tarball}"

curl -fsSL --retry 5 --retry-delay 5 -o "$tarball" "$url"

if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "$tarball" | awk '{print $1}')"
else
  actual="$(shasum -a 256 "$tarball" | awk '{print $1}')"
fi
if [[ "$actual" != "$OPENBLAS_SHA256" ]]; then
  echo "SHA-256 mismatch for ${tarball}: expected ${OPENBLAS_SHA256}, got ${actual}" >&2
  exit 1
fi
echo "Verified ${tarball} (sha256 ${actual})"

rm -rf "$dest"
mkdir -p "$dest"
tar -xzf "$tarball" -C "$dest" --strip-components=1
rm -f "$tarball"

# OpenBLAS 0.3.34 ships leftover debug output in the C translation of SGELSD
# (lapack-netlib/SRC/sgelsd.c, used with C_LAPACK=1): every call writes
# "start of SGELSD" etc. to stdout. Replace those statements with no-ops
# (`;` keeps any unbraced if-bodies valid) and verify none remain.
sgelsd="$dest/lapack-netlib/SRC/sgelsd.c"
if grep -q '^[[:space:]]*fprintf(stdout' "$sgelsd"; then
  sed -i.orig -E 's/^([[:space:]]*)fprintf\(stdout,.*\);[[:space:]]*$/\1;/' "$sgelsd"
  rm -f "$sgelsd.orig"
  if grep -n '^[[:space:]]*fprintf(stdout' "$sgelsd"; then
    echo "failed to remove debug output from $sgelsd" >&2
    exit 1
  fi
  echo "Removed stray SGELSD debug output from $sgelsd"
fi
