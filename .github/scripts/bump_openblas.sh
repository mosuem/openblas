#!/usr/bin/env bash
# Updates the upstream OpenBLAS release that artifacts-build.yml builds from
# (OPENBLAS_VERSION and OPENBLAS_SHA256) to the latest GitHub release of
# OpenMathLib/OpenBLAS, or to the given version.
#
# The tarball's SHA-256 is computed from a fresh download and cross-checked
# against the digest that GitHub publishes for the release asset.
#
# Usage: bump_openblas.sh [<version>]
#
# Writes `previous`, `version` and `changed` (true/false) to $GITHUB_OUTPUT
# when it is set. Set ALLOW_DOWNGRADE=1 to pin an older version.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
workflow=.github/workflows/artifacts-build.yml

api() {
  curl -fsSL --retry 5 --retry-delay 5 \
    -H 'Accept: application/vnd.github+json' \
    ${GH_TOKEN:+-H "Authorization: Bearer ${GH_TOKEN}"} \
    "https://api.github.com/repos/OpenMathLib/OpenBLAS/$1"
}

output() {
  echo "$1=$2"
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    echo "$1=$2" >>"$GITHUB_OUTPUT"
  fi
}

current="$(sed -nE "s/^  OPENBLAS_VERSION: '([^']+)'$/\1/p" "$workflow")"
if [[ -z "$current" ]]; then
  echo "Could not find OPENBLAS_VERSION in $workflow" >&2
  exit 1
fi

version="${1:-}"
if [[ -z "$version" ]]; then
  version="$(api releases/latest | jq -r '.tag_name')"
  version="${version#v}"
fi
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "Unexpected OpenBLAS version '$version'" >&2
  exit 1
fi

output previous "$current"
output version "$version"

if [[ "$version" == "$current" ]]; then
  echo "OpenBLAS is already at $current."
  output changed false
  exit 0
fi
newest="$(printf '%s\n%s\n' "$current" "$version" | sort -V | tail -n1)"
if [[ "$newest" != "$version" && "${ALLOW_DOWNGRADE:-0}" != 1 ]]; then
  echo "Refusing to downgrade OpenBLAS from $current to $version." >&2
  exit 1
fi

tarball="OpenBLAS-${version}.tar.gz"
asset_digest="$(api "releases/tags/v${version}" |
  jq -r --arg name "$tarball" '.assets[] | select(.name == $name) | .digest // empty')"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 5 --retry-delay 5 -o "$tmp/$tarball" \
  "https://github.com/OpenMathLib/OpenBLAS/releases/download/v${version}/${tarball}"
sha256="$(sha256sum "$tmp/$tarball" | awk '{print $1}')"

if [[ -n "$asset_digest" ]]; then
  if [[ "$asset_digest" != "sha256:${sha256}" ]]; then
    echo "SHA-256 of $tarball ($sha256) does not match GitHub's digest ($asset_digest)." >&2
    exit 1
  fi
  echo "Verified $tarball against GitHub's asset digest."
else
  echo "::warning::GitHub publishes no digest for $tarball; pinning the downloaded SHA-256."
fi

sed -i -E \
  -e "s/^  OPENBLAS_VERSION: '[^']+'$/  OPENBLAS_VERSION: '${version}'/" \
  -e "s/^  OPENBLAS_SHA256: '[0-9a-f]+'$/  OPENBLAS_SHA256: '${sha256}'/" \
  "$workflow"
grep -qxF "  OPENBLAS_VERSION: '${version}'" "$workflow"
grep -qxF "  OPENBLAS_SHA256: '${sha256}'" "$workflow"

echo "Updated OpenBLAS from $current to $version (sha256 $sha256)."
output changed true
