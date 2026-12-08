// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

// Multi-threaded LAPACK drivers once overflowed the stack of the threads Dart
// runs isolates on (dgetrf_parallel kept ~0.5 MB of job arrays on the stack
// per recursion level), so these factorize matrices large enough to take the
// parallel code paths, in the main isolate and in a spawned one.
//
// Tagged `serial` (see dart_test.yaml): forking a process, as the other tests
// do for the oracle, runs OpenBLAS' fork handler, which shuts down its thread
// pool, and hangs a parallel factorization running at the same time.
@Tags(['serial'])
library;

import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

const _n = 512;

/// A symmetric, diagonally dominant (so positive definite) matrix.
Float64List _matrixData() {
  final data = Float64List(_n * _n);
  for (var i = 0; i < _n; i++) {
    for (var j = 0; j < _n; j++) {
      data[i * _n + j] = 1 / (1 + (i - j).abs()) + (i == j ? _n : 0);
    }
  }
  return data;
}

double _maxAbsDiff(List<double> a, List<double> b) {
  var max = 0.0;
  for (var i = 0; i < a.length; i++) {
    max = math.max(max, (a[i] - b[i]).abs());
  }
  return max;
}

/// Runs the parallel LAPACK drivers and returns the largest residual.
double _factorize() {
  final data = _matrixData();
  final a = Matrix.fromList(_n, _n, data);
  final ones = Float64List(_n)..fillRange(0, _n, 1);
  final b = Matrix.fromList(_n, 1, ones);

  final residuals = <double>[];
  // getrf
  final x = solve(a, b);
  residuals.add(_maxAbsDiff(gemm(a, x).toList(), ones));
  final identity = gemm(a, inverse(a)).toList();
  residuals.add(_maxAbsDiff(identity, Matrix.identity(_n).toList()));
  // potrf
  final y = choleskySolve(cholesky(a), b);
  residuals.add(_maxAbsDiff(gemm(a, y).toList(), ones));
  residuals.add(_maxAbsDiff(lstsq(a, b).x.toList(), x.toList()));
  final values = eigh(a).eigenvalues;
  residuals.add(values.every((v) => v > 0 && v.isFinite) ? 0 : double.nan);
  final singular = svd(a).singularValues;
  residuals.add(singular.every((v) => v > 0 && v.isFinite) ? 0 : double.nan);

  // sgetrf
  final a32 = MatrixF32.fromList(_n, _n, Float32List.fromList(data));
  final b32 = MatrixF32.fromList(_n, 1, Float32List.fromList(ones));
  final x32 = solveF32(a32, b32).toList();
  residuals.add(_maxAbsDiff(x32, x.toList()) * 1e-4);
  return residuals.reduce(math.max);
}

void main() {
  late int threads;

  setUp(() {
    threads = getNumThreads();
    // At least four threads, so OpenBLAS takes the parallel code paths also
    // on small machines.
    setNumThreads(math.max(4, getNumProcs()));
  });

  tearDown(() => setNumThreads(threads));

  test('parallel LAPACK drivers run in the main isolate', () {
    expect(_factorize(), lessThan(1e-8));
  });

  test('parallel LAPACK drivers run in a spawned isolate', () async {
    expect(await Isolate.run(_factorize), lessThan(1e-8));
  });

  // The Windows thread server of upstream OpenBLAS crashes or hangs when
  // several threads use it at the same time. The prebuilt libraries let only
  // one thread at a time use it (see .github/scripts/fetch_openblas.sh).
  test(
    'parallel LAPACK drivers run in several isolates at once',
    () async {
      final residuals = await Future.wait([
        for (var i = 0; i < 4; i++) Isolate.run(_factorize),
      ]);
      expect(residuals, everyElement(lessThan(1e-8)));
    },
    // The isolates take turns on the shared thread pool, and its threads spin
    // while they wait, which is slow on small machines.
    timeout: const Timeout(Duration(minutes: 5)),
  );
}
