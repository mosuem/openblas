#!/usr/bin/env bash
# Runs `dart build cli` on a small app that only uses `solve` and `gemm`, with
# the libraries in <prebuilt-dir> served as if they were a release, so that
# hook/build.dart fetches the static libraries and hook/link.dart links
# tree-shaken dynamic libraries from them. Checks that the app works, that
# both libraries are tree-shaken, and that liblapacke still uses the single
# bundled libopenblas.
#
# Usage: tree_shaking_smoke.sh <package-dir> <prebuilt-dir> <work-dir>
#
#   package-dir   this package (copied, so that its hashes.dart can pin the
#                 libraries in prebuilt-dir)
#   prebuilt-dir  the release artifacts of the current target (dynamic and
#                 static libraries, named like the release assets)
#   work-dir      scratch directory
#
# Needs dart, python3 (to serve the libraries), and a C toolchain.
set -euo pipefail

package_dir="$(cd "$1" && pwd)"
prebuilt_dir="$(cd "$2" && pwd)"
mkdir -p "$3"
work_dir="$(cd "$3" && pwd)"
tag=binaries-smoke

# Runs a command quietly, but prints its output if it fails.
quiet() {
  "$@" >"$work_dir/command.log" 2>&1 || {
    status=$?
    echo "Failed ($status): $*" >&2
    cat "$work_dir/command.log" >&2
    return "$status"
  }
}

rm -rf "$work_dir/release" "$work_dir/openblas" "$work_dir/consumer"
mkdir -p "$work_dir/release/$tag"
cp "$prebuilt_dir"/* "$work_dir/release/$tag/"

# Port 0 picks a free port, which the server prints.
python3 -u -m http.server 0 --bind 127.0.0.1 --directory "$work_dir/release" \
  >"$work_dir/http.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
port=""
# Python can take a while to start on a cold runner.
for _ in $(seq 300); do
  port="$(sed -nE 's/^Serving HTTP on .* port ([0-9]+) .*/\1/p' "$work_dir/http.log")"
  [[ -n "$port" ]] && break
  sleep 0.2
done
if [[ -z "$port" ]]; then
  echo "The HTTP server did not start:" >&2
  cat "$work_dir/http.log" >&2
  exit 1
fi
echo "Serving $work_dir/release on port $port"

# A copy of the package which pins the libraries in prebuilt-dir.
mkdir -p "$work_dir/openblas"
(cd "$package_dir" && tar --exclude=.dart_tool --exclude=build -cf - .) |
  (cd "$work_dir/openblas" && tar -xf -)
(
  cd "$work_dir/openblas"
  quiet dart pub get
  quiet dart run tool/regenerate_hashes.dart --dir "$work_dir/release/$tag" \
    --version "$tag" --allow-partial
)

mkdir -p "$work_dir/consumer/bin"
cat >"$work_dir/consumer/pubspec.yaml" <<EOF
name: openblas_tree_shaking_smoke
publish_to: none
environment:
  sdk: '>=3.10.0 <4.0.0'
dependencies:
  openblas_lapacke:
    path: $work_dir/openblas
hooks:
  user_defines:
    openblas_lapacke:
      releaseBaseUrl: http://127.0.0.1:$port
EOF
cat >"$work_dir/consumer/bin/main.dart" <<'EOF'
import 'dart:io';
import 'dart:typed_data';

import 'package:openblas_lapacke/openblas_lapacke.dart';

void main() {
  setNumThreads(2);
  final a = Matrix.fromList(2, 2, Float64List.fromList([3, 1, 1, 2]));
  final b = Matrix.fromList(2, 1, Float64List.fromList([9, 8]));
  print('solve(A, b) = ${solve(a, b).toList()}');
  print('gemm(A, A) = ${gemm(a, a).toList()}');
  final maps = File('/proc/self/maps');
  if (maps.existsSync()) {
    final libraries = {
      for (final line in maps.readAsLinesSync())
        if (line.split('/').last case final name
            when name.startsWith('libopenblas') ||
                name.startsWith('liblapacke'))
          name,
    }.toList()..sort();
    print('mapped: $libraries');
  }
}
EOF

cd "$work_dir/consumer"
quiet dart pub get
dart build cli
# `dart build` does not print the output of the hooks.
link_log="$(grep -ls 'openblas_lapacke: keeping' .dart_tool/hooks_runner/openblas_lapacke/*/stdout.txt || true)"
if [[ -z "$link_log" ]]; then
  echo "The link hook did not tree-shake the libraries." >&2
  cat .dart_tool/hooks_runner/openblas_lapacke/*/std*.txt >&2 || true
  exit 1
fi
grep '^openblas_lapacke: \|^  ' "$link_log"

bundle="$(dirname "$(find build/cli -type d -name bundle | head -n1)")/bundle"
ls -la "$bundle/lib"
"$bundle/bin/main" | tee output.txt
grep -qF 'solve(A, b) = [2.0, 3.0]' output.txt
grep -qF 'gemm(A, A) = [10.0, 5.0, 5.0, 5.0]' output.txt

case "$(uname -s)" in
  Linux)
    openblas="$bundle/lib/libopenblas.so"
    lapacke="$bundle/lib/liblapacke.so"
    readelf -d "$lapacke" | tee readelf.txt
    grep -qE 'NEEDED.*\[libopenblas\.so\]' readelf.txt
    # One OpenBLAS in the process, used by both bindings.
    grep -qF "mapped: [liblapacke.so, libopenblas.so]" output.txt
    exports() { nm -D --defined-only "$1" | wc -l; }
    ;;
  Darwin)
    openblas="$bundle/lib/libopenblas.dylib"
    lapacke="$bundle/lib/liblapacke.dylib"
    otool -L "$lapacke" | tee otool.txt
    # `dart build` rewrites the install names, for example to
    # @rpath/lib/libopenblas.dylib.
    tail -n +2 otool.txt | grep -qE '@rpath/(.*/)?libopenblas\.dylib'
    exports() { nm -gU "$1" | wc -l; }
    ;;
esac
test "$(find "$bundle/lib" -name '*openblas*' | wc -l | tr -d ' ')" -eq 1

dynamic_openblas="$(find "$prebuilt_dir" -name 'libopenblas-*' ! -name '*.a')"
dynamic_lapacke="$(find "$prebuilt_dir" -name 'liblapacke-*' ! -name '*.a')"
size() { wc -c <"$1" | tr -d ' '; }
echo "libopenblas: $(size "$openblas") bytes, $(exports "$openblas") exports" \
  "(prebuilt: $(size "$dynamic_openblas") bytes)"
echo "liblapacke: $(size "$lapacke") bytes, $(exports "$lapacke") exports" \
  "(prebuilt: $(size "$dynamic_lapacke") bytes)"
if (($(size "$openblas") >= $(size "$dynamic_openblas"))) ||
  (($(size "$lapacke") >= $(size "$dynamic_lapacke"))); then
  echo "The tree-shaken libraries are not smaller than the prebuilt ones." >&2
  exit 1
fi
echo "Tree-shaking smoke test passed."
