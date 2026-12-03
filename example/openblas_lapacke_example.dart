// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

// Run from the package root with:
//
//     dart run example/openblas_lapacke_example.dart
//
// The package's own pubspec selects `buildMode: system`, so OpenBLAS and
// LAPACKE must be installed on the machine (for example `libopenblas-dev` and
// `liblapacke-dev` on Debian/Ubuntu).

import 'dart:typed_data';

import 'package:openblas_lapacke/openblas_lapacke.dart';

void main() {
  print('OpenBLAS threads: ${getNumThreads()} (of ${getNumProcs()} procs)');

  // Solve the dense linear system A * x = b.
  final a = Matrix.fromList(2, 2, Float64List.fromList([3, 1, 1, 2]));
  final b = Matrix.fromList(2, 1, Float64List.fromList([9, 8]));
  final x = solve(a, b);
  print('solve(A, b)      = ${x.toList()}'); // [2, 3]

  // BLAS level 1 and level 3.
  final v = Float64List.fromList([3, 4]);
  print('nrm2([3, 4])     = ${nrm2(v)}'); // 5
  print('gemm(A, A)       = ${gemm(a, a).toList()}'); // [10, 5, 5, 5]

  // Decompositions: A is symmetric positive definite.
  final lower = cholesky(a);
  print('cholesky(A)      = ${lower.toList()}');
  print('eigh(A).values   = ${eigh(a).eigenvalues}');
  print('svd(A).values    = ${svd(a).singularValues}');

  // Least squares: fit y = slope * t + intercept through four points.
  final design = Matrix.fromList(
    4,
    2,
    Float64List.fromList([0, 1, 1, 1, 2, 1, 3, 1]),
  );
  final observed = Matrix.fromList(4, 1, Float64List.fromList([1, 3, 5, 7]));
  final fit = lstsq(design, observed);
  print('lstsq slope/icpt = ${fit.x.toList()} (rank ${fit.rank})'); // [2, 1]

  // Singular systems surface as a LapackException rather than garbage.
  final singular = Matrix.fromList(2, 2, Float64List.fromList([1, 2, 2, 4]));
  try {
    solve(singular, b);
  } on LapackException catch (e) {
    print('singular solve   -> ${e.operation} info=${e.info}');
  }

  // Zero-copy native storage: BLAS reads and writes this memory directly.
  // Native matrices are reclaimed by a finalizer, or eagerly via dispose().
  final native = Matrix.native(
    2,
    2,
    initialData: Float64List.fromList([1, 2, 3, 4]),
  );
  scal(2, native.asTypedList());
  print('native * 2       = ${native.toList()}'); // [2, 4, 6, 8]
  native.dispose();
}
