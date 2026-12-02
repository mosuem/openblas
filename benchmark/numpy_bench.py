# Copyright (c) 2026, Moritz and openblas Dart package contributors.
# Licensed under the BSD 3-Clause License (see LICENSE).
"""NumPy/SciPy reference runner for the openblas Dart benchmarks.

Mirrors the Dart runners: identical deterministic inputs (splitmix64, see
common/lib/src/inputs.dart), identical invariant checks and fingerprints,
and the same warmup/batching/sampling scheme. Thread count is controlled
with OPENBLAS_NUM_THREADS, which must be set before NumPy is imported (the
driver does this); the effective value is read back from NumPy's bundled
OpenBLAS.

Usage: python numpy_bench.py --threads=N --workloads=PATH --out=PATH [--quick]
       [--ops=a,b]
"""

import ctypes
import glob
import json
import os
import platform
import sys
import time

import numpy as np
import scipy
import scipy.linalg

EPS64 = 2.220446049250313e-16
EPS32 = 1.1920928955078125e-7


# --------------------------------------------------------------------------
# Inputs (bit-identical to the Dart side).
# --------------------------------------------------------------------------

def uniform(seed, count):
  idx = np.arange(count, dtype=np.uint64)
  with np.errstate(over='ignore'):
    z = (np.uint64(seed) << np.uint64(32)) + idx
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
  top = (z >> np.uint64(40)).astype(np.int64)
  return (top - 0x800000) / 0x1000000


def spd(seed, n):
  g = uniform(seed, n * n).reshape(n, n)
  return (g + g.T) / 2 + n * np.eye(n)


def mat(seed, n):
  return uniform(seed, n * n).reshape(n, n)


def cmat(seed, n):
  return uniform(seed, 2 * n * n).view(np.complex128).reshape(n, n)


def probe(n):
  return uniform(99, n)


# --------------------------------------------------------------------------
# Checks (same normalisation as common/lib/src/checks.dart).
# --------------------------------------------------------------------------

def nrm(x):
  return float(np.linalg.norm(np.ravel(x)))


def check_gemm(n, a, b, c, single=False):
  if np.iscomplexobj(c):
    r = probe(2 * n).view(np.complex128)
  else:
    r = probe(n)
  a64 = a.astype(np.complex128 if np.iscomplexobj(a) else np.float64)
  b64 = b.astype(a64.dtype)
  c64 = c.astype(a64.dtype)
  err = nrm(c64 @ r - a64 @ (b64 @ r)) / (nrm(a64) * nrm(b64) * nrm(r))
  return err, 64 * n * (EPS32 if single else EPS64), [nrm(c64)]


def check_gemv(n, a, x, y):
  err = nrm(y - a @ x) / (nrm(a) * nrm(x))
  return err, 64 * n * EPS64, [nrm(y)]


def check_dot(x, y, d):
  ref = float(np.sum(x * y))
  err = abs(d - ref) / (nrm(x) * nrm(y))
  return err, 64 * len(x) * EPS64, [float(d)]


def check_solve(n, a, b, x):
  err = nrm(a @ x - b) / (nrm(a) * nrm(x) + nrm(b))
  return err, 64 * n * EPS64, [nrm(x), float(x[0])]


def check_cholesky(n, a, l):
  lower = np.tril(l)
  r = probe(n)
  err = nrm(lower @ (lower.T @ r) - a @ r) / (nrm(a) * nrm(r))
  return err, 64 * n * EPS64, [nrm(lower), float(lower[-1, -1])]


def check_svd(n, a, u, s, vt):
  r = probe(n)
  err = nrm(u @ (s * (vt @ r)) - a @ r) / (nrm(a) * nrm(r))
  orth = nrm(u.T @ (u @ r) - r) / nrm(r)
  err = max(err, orth)
  if np.any(s < 0) or np.any(np.diff(s) > 0):
    err = float('inf')
  return err, 64 * n * EPS64, [float(s[0]), float(s[-1]), float(np.sum(s))]


def check_eigh(n, a, w, v):
  r = probe(n)
  err = nrm(a @ (v @ r) - v @ (w * r)) / (nrm(a) * nrm(r))
  orth = nrm(v.T @ (v @ r) - r) / nrm(r)
  err = max(err, orth)
  if np.any(np.diff(w) < 0):
    err = float('inf')
  return err, 64 * n * EPS64, [float(w[0]), float(w[-1]), float(np.sum(w))]


# --------------------------------------------------------------------------
# Cases.
# --------------------------------------------------------------------------

def make_case(op, n):
  """Returns (run, verify) or None."""
  state = {}
  if op in ('dgemm', 'sgemm'):
    a, b = mat(1, n), mat(2, n)
    single = op == 'sgemm'
    ta, tb = (a.astype(np.float32), b.astype(np.float32)) if single else (a, b)

    def run():
      state['c'] = ta @ tb

    return run, lambda: check_gemm(n, a, b, state['c'], single)
  if op == 'zgemm':
    a, b = cmat(3, n), cmat(4, n)

    def run():
      state['c'] = a @ b

    return run, lambda: check_gemm(n, a, b, state['c'])
  if op == 'dgemv':
    a, x = mat(5, n), uniform(6, n)

    def run():
      state['y'] = a @ x

    return run, lambda: check_gemv(n, a, x, state['y'])
  if op == 'ddot':
    x, y = uniform(7, n), uniform(8, n)

    def run():
      state['d'] = np.dot(x, y)

    return run, lambda: check_dot(x, y, float(state['d']))
  if op == 'dgesv':
    a, b = mat(9, n), uniform(10, n)

    def run():
      state['x'] = np.linalg.solve(a, b)

    return run, lambda: check_solve(n, a, b, state['x'])
  if op == 'dpotrf':
    a = spd(11, n)

    def run():
      state['l'] = np.linalg.cholesky(a)

    return run, lambda: check_cholesky(n, a, state['l'])
  if op == 'dgesdd':
    a = mat(12, n)

    def run():
      state['r'] = np.linalg.svd(a)  # LAPACK gesdd

    return run, lambda: check_svd(n, a, *state['r'])
  if op == 'dgesvd':
    a = mat(12, n)

    def run():
      state['r'] = scipy.linalg.svd(a, lapack_driver='gesvd',
                                    check_finite=False)

    return run, lambda: check_svd(n, a, *state['r'])
  if op == 'dsyevd':
    a = spd(13, n)

    def run():
      state['r'] = np.linalg.eigh(a)  # LAPACK syevd

    return run, lambda: check_eigh(n, a, *state['r'])
  return None


def flop_count(op, n):
  d = float(n)
  return {
      'dgemm': 2 * d ** 3,
      'sgemm': 2 * d ** 3,
      'zgemm': 8 * d ** 3,
      'dgemv': 2 * d * d,
      'ddot': 2 * d,
      'dgesv': 2 / 3 * d ** 3 + 2 * d * d,
      'dpotrf': 1 / 3 * d ** 3,
  }.get(op)


# --------------------------------------------------------------------------
# Timing (same scheme as common/lib/src/harness.dart).
# --------------------------------------------------------------------------

def quantile(sorted_vals, q):
  pos = (len(sorted_vals) - 1) * q
  lo, hi = int(np.floor(pos)), int(np.ceil(pos))
  return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def measure(body, quick):
  warmup, target, min_s, max_s, min_sample = (
      (0.01, 0.05, 2, 10, 0.0002) if quick else (0.2, 1.0, 5, 200, 0.0005))
  t0 = time.perf_counter_ns()
  calls = 0
  while calls < 2 or time.perf_counter_ns() - t0 < warmup * 1e9:
    body()
    calls += 1
  per_call = (time.perf_counter_ns() - t0) / calls
  inner = max(1, int(np.ceil(min_sample * 1e9 / per_call)))
  samples = int(min(max(round(target * 1e9 / (per_call * inner)), min_s),
                    max_s))
  times = []
  for _ in range(samples):
    s = time.perf_counter_ns()
    for _ in range(inner):
      body()
    times.append((time.perf_counter_ns() - s) / inner)
  times.sort()
  return dict(median_ns=quantile(times, 0.5), min_ns=times[0],
              p25_ns=quantile(times, 0.25), p75_ns=quantile(times, 0.75),
              samples=samples, inner=inner)


# --------------------------------------------------------------------------
# OpenBLAS introspection (NumPy and SciPy wheels each bundle their own).
# --------------------------------------------------------------------------

def openblas_info(module, suffix):
  base = os.path.dirname(module.__file__)
  libs = glob.glob(os.path.join(base + '.libs', 'libscipy_openblas*.so'))
  if not libs:
    return None, None
  lib = ctypes.CDLL(libs[0])
  info = [None, None]
  try:
    cfg = getattr(lib, 'scipy_openblas_get_config' + suffix)
    cfg.restype = ctypes.c_char_p
    info[0] = cfg().decode().strip()
  except AttributeError:
    pass
  try:
    info[1] = getattr(lib, 'scipy_openblas_get_num_threads' + suffix)()
  except AttributeError:
    pass
  return info


def main(argv):
  opts = {}
  for a in argv:
    k, _, v = a[2:].partition('=')
    opts[k] = v or 'true'
  threads = int(opts.get('threads', '1'))
  quick = opts.get('quick') == 'true'
  only_ops = set(opts['ops'].split(',')) if 'ops' in opts else None
  with open(opts.get('workloads', 'workloads.json')) as f:
    workloads = json.load(f)
  np_cfg, np_threads = openblas_info(np, '64_')
  sp_cfg, sp_threads = openblas_info(scipy, '')
  out = open(opts.get('out', 'results.jsonl'), 'a')

  def emit(rec):
    out.write(json.dumps(rec) + '\n')
    out.flush()

  emit(dict(type='meta', runner='numpy', threads=threads,
            effective_threads=np_threads, scipy_effective_threads=sp_threads,
            compiled='cpython', quick=quick,
            python=platform.python_version(), numpy=np.__version__,
            scipy=scipy.__version__,
            library=f'NumPy {np.__version__} / SciPy {scipy.__version__}',
            openblas_config=np_cfg, scipy_openblas_config=sp_cfg))
  for op, sizes in workloads['ops'].items():
    if only_ops is not None and op not in only_ops:
      continue
    for n in sizes:
      base = dict(runner='numpy', impl='numpy', op=op, n=n, threads=threads)
      case = make_case(op, n)
      if case is None:
        continue
      run, verify = case
      try:
        run()
        err, tol, fp = verify()
        if not (np.isfinite(err) and err <= tol):
          emit(dict(base, type='failed', reason='verification failed',
                    error=err, tolerance=tol))
          print(f'[numpy] FAIL {op} n={n} err={err}', file=sys.stderr)
          continue
        t = measure(run, quick)
        flops = flop_count(op, n)
        emit(dict(base, type='result', error=err, tolerance=tol, fp=fp,
                  flops=flops, **t))
        print(f"[numpy] {op} n={n} t={threads} "
              f"median={t['median_ns'] / 1e3:.2f}us", file=sys.stderr)
      except Exception as e:  # pylint: disable=broad-except
        emit(dict(base, type='failed', reason=repr(e)))
        print(f'[numpy] ERROR {op} n={n}: {e!r}', file=sys.stderr)
  out.close()


if __name__ == '__main__':
  main(sys.argv[1:])
