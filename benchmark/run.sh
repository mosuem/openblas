#!/usr/bin/env bash
# Copyright (c) 2026, Moritz and openblas Dart package contributors.
# Licensed under the BSD 3-Clause License (see LICENSE).
#
# Reproduces every benchmark and regenerates benchmark/RESULTS.md.
#
# Prerequisites:
#   * Dart SDK >= 3.10 on PATH.
#   * OpenBLAS + LAPACKE loadable by the dynamic linker, because this repo's
#     package runs in `buildMode: system` (e.g. `apt install libopenblas-dev
#     liblapacke-dev`, or `source tools/env.sh` from the repository root for
#     the local sysroot used during development).
#   * Python 3 with numpy and scipy (BENCH_PYTHON, else ORACLE_PYTHON, else
#     python3).
#   * Network access on first run: pub.dev packages, plus the prebuilt
#     OpenBLAS that pub.dev `openblas` 0.1.0 downloads in its `fetch` mode.
#
# Usage: benchmark/run.sh [--quick] [--threads "1 8"] [--ops dgemm,ddot]
#                         [--no-lock] [--report-only]
#
# Every timed runner invocation is serialized with
#   flock "${BENCH_LOCK:-/tmp/dart_scientific_bench.lock}"
# so that concurrent benchmark jobs on the same machine never overlap.

set -euo pipefail

BENCH_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PKG_DIR="$(dirname -- "$BENCH_DIR")"
BUILD_DIR="$BENCH_DIR/build"
RAW_DIR="$BENCH_DIR/results"
WORKLOADS="$BENCH_DIR/workloads.json"
LOCK="${BENCH_LOCK:-/tmp/dart_scientific_bench.lock}"
PYTHON="${BENCH_PYTHON:-${ORACLE_PYTHON:-python3}}"

QUICK=""
THREADS=""
OPS=""
USE_LOCK=1
REPORT_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK="--quick" ;;
    --threads) THREADS="$2"; shift ;;
    --ops) OPS="--ops=$2"; shift ;;
    --no-lock) USE_LOCK=0 ;;
    --report-only) REPORT_ONLY=1 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if [ -z "$THREADS" ]; then
  THREADS="$("$PYTHON" -c 'import json,sys; print(" ".join(map(str, json.load(open(sys.argv[1]))["threads"])))' "$WORKLOADS")"
fi

log() { printf '\n==> %s\n' "$*" >&2; }

locked() {
  if [ "$USE_LOCK" = 1 ] && command -v flock > /dev/null; then
    flock "$LOCK" "$@"
  else
    "$@"
  fi
}

report() {
  log "Generating RESULTS.md"
  (cd "$BENCH_DIR/common" && dart pub get > /dev/null &&
    dart run bin/report.dart --results="$RAW_DIR" --out="$BENCH_DIR/RESULTS.md")
}

if [ "$REPORT_ONLY" = 1 ]; then
  report
  exit 0
fi

# ---------------------------------------------------------------------------
# Build (AOT). `dart build cli` bundles native code assets next to the
# executable; for this repo's package (system mode) nothing is bundled and
# libopenblas/liblapacke are loaded from the dynamic linker search path.
# ---------------------------------------------------------------------------
for runner in common ours pub pure; do
  log "dart pub get ($runner)"
  (cd "$BENCH_DIR/$runner" && dart pub get > /dev/null)
done
for runner in ours pub pure; do
  log "AOT build ($runner)"
  rm -rf "${BUILD_DIR:?}/$runner"
  (cd "$BENCH_DIR/$runner" &&
    dart build cli --target="bin/bench_$runner.dart" \
      --output="$BUILD_DIR/$runner" > /dev/null)
done
exe() { echo "$BUILD_DIR/$1/bundle/bin/bench_$1"; }

# pub.dev `openblas` 0.1.0 ships a libopenblas.so that links against the
# system libgfortran.so.5. If that is not installed system-wide, expose only
# libgfortran (never another OpenBLAS) through a private directory.
PUB_LD_PATH=""
pub_blas="$BUILD_DIR/pub/bundle/lib/libopenblas.so"
if LD_LIBRARY_PATH= ldd "$pub_blas" 2> /dev/null | grep -q 'libgfortran.so.5 => not found'; then
  shim="$BUILD_DIR/libgfortran_shim"
  mkdir -p "$shim"
  found=""
  IFS=':' read -r -a ld_dirs <<< "${LD_LIBRARY_PATH:-}"
  for d in "${ld_dirs[@]}"; do
    if [ -n "$d" ] && [ -e "$d/libgfortran.so.5" ]; then
      found="$d/libgfortran.so.5"
      break
    fi
  done
  if [ -z "$found" ]; then
    echo "pub.dev openblas needs libgfortran.so.5 (e.g. apt install libgfortran5)" >&2
    exit 1
  fi
  ln -sf "$found" "$shim/libgfortran.so.5"
  PUB_LD_PATH="$shim"
  echo "Note: exposing only libgfortran.so.5 to the pub.dev openblas runner." >&2
fi

# ---------------------------------------------------------------------------
# Environment description (no file system paths are recorded).
# ---------------------------------------------------------------------------
mkdir -p "$RAW_DIR"
rm -f "$RAW_DIR"/*.jsonl "$RAW_DIR/env.json"
commit="$(git -C "$PKG_DIR" rev-parse --short HEAD 2> /dev/null || echo unknown)"
if [ -n "$(git -C "$PKG_DIR" status --porcelain 2> /dev/null)" ]; then
  commit="$commit (with uncommitted changes)"
fi
BENCH_COMMIT="$commit" BENCH_DART="$(dart --version 2>&1)" "$PYTHON" - "$RAW_DIR/env.json" << 'EOF'
import json, os, platform, subprocess, sys, datetime
def sh(cmd):
  try:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
  except Exception:
    return ''
lscpu = {}
for line in sh('LC_ALL=C lscpu').splitlines():
  k, _, v = line.partition(':')
  lscpu[k.strip()] = v.strip()
os_name = ''
try:
  for line in open('/etc/os-release'):
    if line.startswith('PRETTY_NAME='):
      os_name = line.split('=', 1)[1].strip().strip('"')
except OSError:
  pass
mem = ''
try:
  for line in open('/proc/meminfo'):
    if line.startswith('MemTotal:'):
      mem = f"{int(line.split()[1]) / 1024 / 1024:.0f} GiB"
except OSError:
  pass
env = {
  'date': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
  'cpu': lscpu.get('Model name', '?') + (
      f" ({lscpu['Hypervisor vendor']} virtual machine)"
      if lscpu.get('Hypervisor vendor') else ''),
  'cores': f"{lscpu.get('Socket(s)', '?')} socket(s) x {lscpu.get('Core(s) per socket', '?')} cores x {lscpu.get('Thread(s) per core', '?')} threads = {lscpu.get('CPU(s)', '?')} logical CPUs; L2 {lscpu.get('L2 cache', '?')}, L3 {lscpu.get('L3 cache', '?')}",
  'os': os_name,
  'kernel': platform.release(),
  'memory': mem,
  'dart': os.environ.get('BENCH_DART', ''),
  'python': platform.python_version(),
  'commit': os.environ.get('BENCH_COMMIT', ''),
}
json.dump(env, open(sys.argv[1], 'w'), indent=2)
EOF

# ---------------------------------------------------------------------------
# Runs.
# ---------------------------------------------------------------------------
for t in $THREADS; do
  common_args=(--threads="$t" --workloads="$WORKLOADS" $QUICK $OPS)
  log "ours, $t thread(s)"
  OPENBLAS_NUM_THREADS="$t" OMP_NUM_THREADS="$t" \
    locked "$(exe ours)" "${common_args[@]}" --out="$RAW_DIR/ours-t$t.jsonl"
  log "pub.dev openblas + ndarray, $t thread(s)"
  OPENBLAS_NUM_THREADS="$t" OMP_NUM_THREADS="$t" LD_LIBRARY_PATH="$PUB_LD_PATH" \
    locked "$(exe pub)" "${common_args[@]}" --out="$RAW_DIR/pub-t$t.jsonl"
  log "NumPy/SciPy, $t thread(s)"
  OPENBLAS_NUM_THREADS="$t" OMP_NUM_THREADS="$t" \
    locked "$PYTHON" "$BENCH_DIR/numpy_bench.py" "${common_args[@]}" \
    --out="$RAW_DIR/numpy-t$t.jsonl"
  if [ "$t" = 1 ]; then
    log "pure Dart + ml_linalg (single-threaded)"
    locked "$(exe pure)" "${common_args[@]}" --out="$RAW_DIR/pure-t1.jsonl"
  fi
done

report
