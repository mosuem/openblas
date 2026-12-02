// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

// Plain-Dart reference implementations on typed lists (row-major). They are
// intentionally straightforward: what a Dart developer might write without a
// native library. All are single-threaded.

import 'dart:math' as math;
import 'dart:typed_data';

/// Textbook triple loop `C = A * B` in i-k-j order (n x n, row-major).
void matmulNaive(int n, Float64List a, Float64List b, Float64List c) {
  c.fillRange(0, n * n, 0.0);
  for (var i = 0; i < n; i++) {
    final ci = i * n;
    for (var k = 0; k < n; k++) {
      final aik = a[ci + k];
      final bk = k * n;
      for (var j = 0; j < n; j++) {
        c[ci + j] += aik * b[bk + j];
      }
    }
  }
}

/// Cache-blocked `C = A * B` with a 4-wide unrolled inner loop.
void matmulBlocked(int n, Float64List a, Float64List b, Float64List c) {
  const bs = 64;
  c.fillRange(0, n * n, 0.0);
  for (var ii = 0; ii < n; ii += bs) {
    final iEnd = math.min(ii + bs, n);
    for (var kk = 0; kk < n; kk += bs) {
      final kEnd = math.min(kk + bs, n);
      for (var jj = 0; jj < n; jj += bs) {
        final jEnd = math.min(jj + bs, n);
        final jEnd4 = jj + ((jEnd - jj) & ~3);
        for (var i = ii; i < iEnd; i++) {
          final ci = i * n;
          for (var k = kk; k < kEnd; k++) {
            final aik = a[ci + k];
            final bk = k * n;
            var j = jj;
            for (; j < jEnd4; j += 4) {
              c[ci + j] += aik * b[bk + j];
              c[ci + j + 1] += aik * b[bk + j + 1];
              c[ci + j + 2] += aik * b[bk + j + 2];
              c[ci + j + 3] += aik * b[bk + j + 3];
            }
            for (; j < jEnd; j++) {
              c[ci + j] += aik * b[bk + j];
            }
          }
        }
      }
    }
  }
}

/// Float32 triple loop `C = A * B` in i-k-j order.
void matmulNaiveF32(int n, Float32List a, Float32List b, Float32List c) {
  c.fillRange(0, n * n, 0.0);
  for (var i = 0; i < n; i++) {
    final ci = i * n;
    for (var k = 0; k < n; k++) {
      final aik = a[ci + k];
      final bk = k * n;
      for (var j = 0; j < n; j++) {
        c[ci + j] += aik * b[bk + j];
      }
    }
  }
}

/// Complex (interleaved) triple loop `C = A * B` in i-k-j order.
void matmulNaiveComplex(int n, Float64List a, Float64List b, Float64List c) {
  c.fillRange(0, 2 * n * n, 0.0);
  for (var i = 0; i < n; i++) {
    final ci = 2 * i * n;
    for (var k = 0; k < n; k++) {
      final ar = a[ci + 2 * k], ai = a[ci + 2 * k + 1];
      final bk = 2 * k * n;
      for (var j = 0; j < n; j++) {
        final br = b[bk + 2 * j], bi = b[bk + 2 * j + 1];
        c[ci + 2 * j] += ar * br - ai * bi;
        c[ci + 2 * j + 1] += ar * bi + ai * br;
      }
    }
  }
}

/// `y = A * x` (n x n, row-major).
void gemvPure(int n, Float64List a, Float64List x, Float64List y) {
  for (var i = 0; i < n; i++) {
    var s = 0.0;
    final base = i * n;
    for (var j = 0; j < n; j++) {
      s += a[base + j] * x[j];
    }
    y[i] = s;
  }
}

/// Dot product with a 4-way unrolled accumulator.
double dotPure(Float64List x, Float64List y) {
  final n = x.length;
  var s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  var i = 0;
  for (; i + 3 < n; i += 4) {
    s0 += x[i] * y[i];
    s1 += x[i + 1] * y[i + 1];
    s2 += x[i + 2] * y[i + 2];
    s3 += x[i + 3] * y[i + 3];
  }
  for (; i < n; i++) {
    s0 += x[i] * y[i];
  }
  return (s0 + s1) + (s2 + s3);
}

/// Solves `A * x = b` by Gaussian elimination with partial pivoting. [a] and
/// [b] are not modified; [work] (n * n) and the returned vector are scratch.
Float64List gaussianSolve(
  int n,
  Float64List a,
  Float64List b,
  Float64List work,
) {
  work.setRange(0, n * n, a);
  final x = Float64List.fromList(b);
  for (var k = 0; k < n; k++) {
    var p = k;
    var maxAbs = work[k * n + k].abs();
    for (var i = k + 1; i < n; i++) {
      final v = work[i * n + k].abs();
      if (v > maxAbs) {
        maxAbs = v;
        p = i;
      }
    }
    if (maxAbs == 0) throw StateError('Singular matrix');
    if (p != k) {
      for (var j = 0; j < n; j++) {
        final t = work[k * n + j];
        work[k * n + j] = work[p * n + j];
        work[p * n + j] = t;
      }
      final t = x[k];
      x[k] = x[p];
      x[p] = t;
    }
    final pivot = work[k * n + k];
    for (var i = k + 1; i < n; i++) {
      final f = work[i * n + k] / pivot;
      if (f == 0) continue;
      final ri = i * n, rk = k * n;
      for (var j = k + 1; j < n; j++) {
        work[ri + j] -= f * work[rk + j];
      }
      x[i] -= f * x[k];
    }
  }
  for (var i = n - 1; i >= 0; i--) {
    var s = x[i];
    for (var j = i + 1; j < n; j++) {
      s -= work[i * n + j] * x[j];
    }
    x[i] = s / work[i * n + i];
  }
  return x;
}

/// Cholesky–Banachiewicz factorization `A = L * L^T` (lower, row-major).
Float64List choleskyPure(int n, Float64List a) {
  final l = Float64List(n * n);
  for (var i = 0; i < n; i++) {
    final ri = i * n;
    for (var j = 0; j <= i; j++) {
      final rj = j * n;
      var s = a[ri + j];
      for (var k = 0; k < j; k++) {
        s -= l[ri + k] * l[rj + k];
      }
      if (i == j) {
        if (s <= 0) throw StateError('Matrix is not positive definite');
        l[ri + i] = math.sqrt(s);
      } else {
        l[ri + j] = s / l[rj + j];
      }
    }
  }
  return l;
}
