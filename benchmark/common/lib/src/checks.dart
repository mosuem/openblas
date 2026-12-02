// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:math' as math;
import 'dart:typed_data';

import 'inputs.dart';

/// Unit roundoff for float64.
const double eps64 = 2.220446049250313e-16;

/// Unit roundoff for float32.
const double eps32 = 1.1920928955078125e-7;

/// Outcome of verifying one implementation's output.
final class Verdict {
  /// Creates a verdict.
  const Verdict(this.error, this.tolerance, this.fingerprint);

  /// Normalized error of the invariant check.
  final double error;

  /// Allowed normalized error.
  final double tolerance;

  /// Scalars compared across implementations by the report generator.
  final List<double> fingerprint;

  /// Whether [error] is within [tolerance].
  bool get ok => error.isFinite && error <= tolerance;
}

double _norm(List<double> x) {
  var s = 0.0;
  for (final v in x) {
    s += v * v;
  }
  return math.sqrt(s);
}

double _diffNorm(List<double> a, List<double> b) {
  var s = 0.0;
  for (var i = 0; i < a.length; i++) {
    final d = a[i] - b[i];
    s += d * d;
  }
  return math.sqrt(s);
}

/// `y = M * x` for a row-major `rows x cols` real matrix.
Float64List matVec(List<double> m, int rows, int cols, List<double> x) {
  final y = Float64List(rows);
  for (var i = 0; i < rows; i++) {
    var s = 0.0;
    final base = i * cols;
    for (var j = 0; j < cols; j++) {
      s += m[base + j] * x[j];
    }
    y[i] = s;
  }
  return y;
}

/// `y = M^T * x` for a row-major `rows x cols` real matrix.
Float64List matTVec(List<double> m, int rows, int cols, List<double> x) {
  final y = Float64List(cols);
  for (var i = 0; i < rows; i++) {
    final xi = x[i];
    final base = i * cols;
    for (var j = 0; j < cols; j++) {
      y[j] += m[base + j] * xi;
    }
  }
  return y;
}

/// `y = M * x` for a row-major n x n interleaved complex matrix and vector.
Float64List complexMatVec(List<double> m, int n, List<double> x) {
  final y = Float64List(2 * n);
  for (var i = 0; i < n; i++) {
    var sr = 0.0, si = 0.0;
    for (var j = 0; j < n; j++) {
      final k = 2 * (i * n + j);
      final ar = m[k], ai = m[k + 1];
      final xr = x[2 * j], xi = x[2 * j + 1];
      sr += ar * xr - ai * xi;
      si += ar * xi + ai * xr;
    }
    y[2 * i] = sr;
    y[2 * i + 1] = si;
  }
  return y;
}

/// Freivalds check of `C = A * B` (real, row-major n x n).
Verdict checkGemm(
  int n,
  List<double> a,
  List<double> b,
  List<double> c, {
  bool single = false,
}) {
  final r = Inputs.probe(n);
  final lhs = matVec(c, n, n, r);
  final rhs = matVec(a, n, n, matVec(b, n, n, r));
  final err = _diffNorm(lhs, rhs) / (_norm(a) * _norm(b) * _norm(r));
  final eps = single ? eps32 : eps64;
  return Verdict(err, 64 * n * eps, [_norm(c)]);
}

/// Freivalds check of complex `C = A * B` (interleaved, row-major n x n).
Verdict checkZgemm(int n, List<double> a, List<double> b, List<double> c) {
  final r = Inputs.probe(2 * n);
  final lhs = complexMatVec(c, n, r);
  final rhs = complexMatVec(a, n, complexMatVec(b, n, r));
  final err = _diffNorm(lhs, rhs) / (_norm(a) * _norm(b) * _norm(r));
  return Verdict(err, 64 * n * eps64, [_norm(c)]);
}

/// Checks `y = A * x` against a plain-Dart product.
Verdict checkGemv(int n, List<double> a, List<double> x, List<double> y) {
  final ref = matVec(a, n, n, x);
  final err = _diffNorm(y, ref) / (_norm(a) * _norm(x));
  return Verdict(err, 64 * n * eps64, [_norm(y)]);
}

/// Checks a dot product against a plain-Dart sum.
Verdict checkDot(List<double> x, List<double> y, double d) {
  var ref = 0.0;
  for (var i = 0; i < x.length; i++) {
    ref += x[i] * y[i];
  }
  final err = (d - ref).abs() / (_norm(x) * _norm(y));
  return Verdict(err, 64 * x.length * eps64, [d]);
}

/// Backward-error check of `A * x = b`.
Verdict checkSolve(int n, List<double> a, List<double> b, List<double> x) {
  final ax = matVec(a, n, n, x);
  final err = _diffNorm(ax, b) / (_norm(a) * _norm(x) + _norm(b));
  return Verdict(err, 64 * n * eps64, [_norm(x), x[0]]);
}

/// Checks `L * L^T = A`, reading only the lower triangle of row-major [l].
Verdict checkCholesky(int n, List<double> a, List<double> l) {
  final lower = Float64List(n * n);
  for (var i = 0; i < n; i++) {
    for (var j = 0; j <= i; j++) {
      lower[i * n + j] = l[i * n + j];
    }
  }
  final r = Inputs.probe(n);
  final lhs = matVec(lower, n, n, matTVec(lower, n, n, r));
  final rhs = matVec(a, n, n, r);
  final err = _diffNorm(lhs, rhs) / (_norm(a) * _norm(r));
  return Verdict(err, 64 * n * eps64, [_norm(lower), lower[n * n - 1]]);
}

/// Checks `A = U * diag(s) * Vt`, orthogonality of `U`, and ordering of `s`.
Verdict checkSvd(
  int n,
  List<double> a,
  List<double> u,
  List<double> s,
  List<double> vt,
) {
  final r = Inputs.probe(n);
  final t = matVec(vt, n, n, r);
  for (var i = 0; i < n; i++) {
    t[i] *= s[i];
  }
  final lhs = matVec(u, n, n, t);
  final rhs = matVec(a, n, n, r);
  var err = _diffNorm(lhs, rhs) / (_norm(a) * _norm(r));
  final orth = _diffNorm(matTVec(u, n, n, matVec(u, n, n, r)), r) / _norm(r);
  err = math.max(err, orth);
  for (var i = 0; i < n; i++) {
    if (s[i] < 0 || (i > 0 && s[i] > s[i - 1])) err = double.infinity;
  }
  var sum = 0.0;
  for (final v in s) {
    sum += v;
  }
  return Verdict(err, 64 * n * eps64, [s[0], s[n - 1], sum]);
}

/// Checks `A * V = V * diag(w)` and orthogonality of `V` (columns are
/// eigenvectors, row-major storage), with ascending [w].
Verdict checkEigh(int n, List<double> a, List<double> w, List<double> v) {
  final r = Inputs.probe(n);
  final lhs = matVec(a, n, n, matVec(v, n, n, r));
  final wr = Float64List(n);
  for (var i = 0; i < n; i++) {
    wr[i] = w[i] * r[i];
  }
  final rhs = matVec(v, n, n, wr);
  var err = _diffNorm(lhs, rhs) / (_norm(a) * _norm(r));
  final orth = _diffNorm(matTVec(v, n, n, matVec(v, n, n, r)), r) / _norm(r);
  err = math.max(err, orth);
  var sum = 0.0;
  for (var i = 0; i < n; i++) {
    sum += w[i];
    if (i > 0 && w[i] < w[i - 1]) err = double.infinity;
  }
  return Verdict(err, 64 * n * eps64, [w[0], w[n - 1], sum]);
}

/// Transposes a row-major `rows x cols` matrix (returns `cols x rows`).
Float64List transpose(List<double> m, int rows, int cols) {
  final out = Float64List(rows * cols);
  for (var i = 0; i < rows; i++) {
    for (var j = 0; j < cols; j++) {
      out[j * rows + i] = m[i * cols + j];
    }
  }
  return out;
}
