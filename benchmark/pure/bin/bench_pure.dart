// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

// Pure-Dart baselines (no native code, single-threaded):
//
// * `dart-naive`: textbook loops on typed lists (`common/lib/src/baselines.dart`).
// * `dart-blocked`: cache-blocked, unrolled matmul (dgemm only).
// * `ml_linalg`: `package:ml_linalg` (SIMD `Float32x4` / `Float64x2` based),
//   float64 dtype except for sgemm.
//
// Sizes above `pure_dart_max_n` in workloads.json are skipped (minutes per
// call).

import 'dart:typed_data';

import 'package:bench_common/bench_common.dart';
import 'package:ml_linalg/linalg.dart' as ml;

bool _tooBig(String op, int n, Workloads w) {
  final cap = w.pureDartMaxN[op];
  return cap != null && n > cap;
}

Prepared? _naive(String op, int n, Workloads w) {
  if (_tooBig(op, n, w)) return null;
  switch (op) {
    case 'dgemm':
      final a = Inputs.gemmA(n), b = Inputs.gemmB(n), c = Float64List(n * n);
      return Prepared(
        run: () => matmulNaive(n, a, b, c),
        verify: () => checkGemm(n, a, b, c),
      );
    case 'sgemm':
      final a = Inputs.gemmA(n), b = Inputs.gemmB(n);
      final a32 = toF32(a), b32 = toF32(b), c = Float32List(n * n);
      return Prepared(
        run: () => matmulNaiveF32(n, a32, b32, c),
        verify: () => checkGemm(n, a, b, Float64List.fromList(c), single: true),
      );
    case 'zgemm':
      final a = Inputs.zgemmA(n), b = Inputs.zgemmB(n);
      final c = Float64List(2 * n * n);
      return Prepared(
        run: () => matmulNaiveComplex(n, a, b, c),
        verify: () => checkZgemm(n, a, b, c),
      );
    case 'dgemv':
      final a = Inputs.gemvA(n), x = Inputs.gemvX(n), y = Float64List(n);
      return Prepared(
        run: () => gemvPure(n, a, x, y),
        verify: () => checkGemv(n, a, x, y),
      );
    case 'ddot':
      final x = Inputs.dotX(n), y = Inputs.dotY(n);
      var d = 0.0;
      return Prepared(
        run: () => d = dotPure(x, y),
        verify: () => checkDot(x, y, d),
      );
    case 'dgesv':
      final a = Inputs.solveA(n), b = Inputs.solveB(n);
      final work = Float64List(n * n);
      late Float64List x;
      return Prepared(
        run: () => x = gaussianSolve(n, a, b, work),
        verify: () => checkSolve(n, a, b, x),
      );
    case 'dpotrf':
      final a = Inputs.cholA(n);
      late Float64List l;
      return Prepared(
        run: () => l = choleskyPure(n, a),
        verify: () => checkCholesky(n, a, l),
      );
  }
  return null;
}

Prepared? _blocked(String op, int n, Workloads w) {
  if (op != 'dgemm' || _tooBig(op, n, w)) return null;
  final a = Inputs.gemmA(n), b = Inputs.gemmB(n), c = Float64List(n * n);
  return Prepared(
    run: () => matmulBlocked(n, a, b, c),
    verify: () => checkGemm(n, a, b, c),
  );
}

ml.Matrix _m(
  Float64List d,
  int rows,
  int cols, [
  ml.DType t = ml.DType.float64,
]) => ml.Matrix.fromFlattenedList(d, rows, cols, dtype: t);

Float64List _flat(ml.Matrix m) => Float64List.fromList(m.asFlattenedList);

Prepared? _mlLinalg(String op, int n, Workloads w) {
  if (_tooBig(op, n, w)) return null;
  switch (op) {
    case 'dgemm' || 'sgemm':
      final single = op == 'sgemm';
      final t = single ? ml.DType.float32 : ml.DType.float64;
      final a = Inputs.gemmA(n), b = Inputs.gemmB(n);
      final ma = _m(a, n, n, t), mb = _m(b, n, n, t);
      late ml.Matrix c;
      return Prepared(
        run: () => c = ma * mb,
        verify: () => checkGemm(n, a, b, _flat(c), single: single),
      );
    case 'dgemv':
      final a = Inputs.gemvA(n), x = Inputs.gemvX(n);
      final ma = _m(a, n, n), mx = _m(x, n, 1);
      late ml.Matrix y;
      return Prepared(
        run: () => y = ma * mx,
        verify: () => checkGemv(n, a, x, _flat(y)),
      );
    case 'ddot':
      final x = Inputs.dotX(n), y = Inputs.dotY(n);
      final vx = ml.Vector.fromList(x, dtype: ml.DType.float64);
      final vy = ml.Vector.fromList(y, dtype: ml.DType.float64);
      var d = 0.0;
      return Prepared(
        run: () => d = vx.dot(vy),
        verify: () => checkDot(x, y, d),
      );
    case 'dgesv':
      final a = Inputs.solveA(n), b = Inputs.solveB(n);
      final ma = _m(a, n, n), mb = _m(b, n, 1);
      late ml.Matrix x;
      return Prepared(
        run: () => x = ma.solve(mb),
        verify: () => checkSolve(n, a, b, _flat(x)),
      );
    case 'dpotrf':
      final a = Inputs.cholA(n);
      final ma = _m(a, n, n);
      late ml.Matrix l;
      return Prepared(
        run: () => l = ma.decompose(ml.Decomposition.cholesky).first,
        verify: () => checkCholesky(n, a, _flat(l)),
      );
  }
  return null;
}

void main(List<String> args) {
  runBenchmarks(
    args,
    runner: 'pure',
    impls: {
      'dart-naive': _naive,
      'dart-blocked': _blocked,
      'ml_linalg': _mlLinalg,
    },
    meta: () => {'library': 'pure Dart + package:ml_linalg 13.13.0'},
  );
}
