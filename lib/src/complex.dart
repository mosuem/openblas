// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:math' as math;

import 'package:meta/meta.dart';

import 'bindings/cblas_bindings.g.dart' as cblas;
import 'bindings/lapacke_bindings.g.dart' as lapacke;

/// Storage ordering for two-dimensional dense matrices.
enum MatrixLayout {
  /// Row-major (C-style) contiguous rows.
  rowMajor,

  /// Column-major (Fortran-style) contiguous columns.
  colMajor,
}

/// Matrix transpose option for BLAS operations.
enum Transpose {
  /// No transpose (`A`).
  noTrans,

  /// Non-conjugate transpose (`A^T`).
  trans,

  /// Conjugate transpose (`A^H`).
  conjTrans,
}

/// Triangular part selector for symmetric, Hermitian, and triangular routines.
enum Triangle {
  /// Upper triangle.
  upper,

  /// Lower triangle.
  lower,
}

/// Side selector specifying whether matrix `A` multiplies on the left or right.
enum Side {
  /// Multiply on the left (`A * B`).
  left,

  /// Multiply on the right (`B * A`).
  right,
}

/// Diagonal unitarity flag for triangular matrices.
enum Diagonal {
  /// Diagonal elements are stored in the matrix.
  nonUnit,

  /// Diagonal elements are assumed to equal 1 and not read from memory.
  unit,
}

/// Single-precision (`float` real, `float` imag) immutable complex number.
@immutable
final class Complex64 {
  /// Creates a single-precision complex number from [real] and [imag] parts.
  const Complex64(this.real, this.imag);

  /// Real part.
  final double real;

  /// Imaginary part.
  final double imag;

  /// Returns the complex conjugate (`real - imag * i`).
  Complex64 get conjugate => Complex64(real, -imag);

  /// Returns the Euclidean magnitude `sqrt(real^2 + imag^2)`.
  double get abs => _hypot(real, imag);

  /// Adds [other] to `this`.
  Complex64 operator +(Complex64 other) =>
      Complex64(real + other.real, imag + other.imag);

  /// Subtracts [other] from `this`.
  Complex64 operator -(Complex64 other) =>
      Complex64(real - other.real, imag - other.imag);

  /// Multiplies `this` by [other].
  Complex64 operator *(Complex64 other) => Complex64(
    real * other.real - imag * other.imag,
    real * other.imag + imag * other.real,
  );

  /// Negates `this`.
  Complex64 operator -() => Complex64(-real, -imag);

  @override
  bool operator ==(Object other) =>
      other is Complex64 && other.real == real && other.imag == imag;

  @override
  int get hashCode => Object.hash(real, imag);

  @override
  String toString() {
    final sign = imag < 0 ? '-' : '+';
    return 'Complex64($real $sign ${imag.abs()}i)';
  }
}

/// Double-precision (`double` real, `double` imag) immutable complex number.
@immutable
final class Complex128 {
  /// Creates a double-precision complex number from [real] and [imag] parts.
  const Complex128(this.real, this.imag);

  /// Real part.
  final double real;

  /// Imaginary part.
  final double imag;

  /// Returns the complex conjugate (`real - imag * i`).
  Complex128 get conjugate => Complex128(real, -imag);

  /// Returns the Euclidean magnitude `sqrt(real^2 + imag^2)`.
  double get abs => _hypot(real, imag);

  /// Adds [other] to `this`.
  Complex128 operator +(Complex128 other) =>
      Complex128(real + other.real, imag + other.imag);

  /// Subtracts [other] from `this`.
  Complex128 operator -(Complex128 other) =>
      Complex128(real - other.real, imag - other.imag);

  /// Multiplies `this` by [other].
  Complex128 operator *(Complex128 other) => Complex128(
    real * other.real - imag * other.imag,
    real * other.imag + imag * other.real,
  );

  /// Negates `this`.
  Complex128 operator -() => Complex128(-real, -imag);

  @override
  bool operator ==(Object other) =>
      other is Complex128 && other.real == real && other.imag == imag;

  @override
  int get hashCode => Object.hash(real, imag);

  @override
  String toString() {
    final sign = imag < 0 ? '-' : '+';
    return 'Complex128($real $sign ${imag.abs()}i)';
  }
}

/// Exception thrown when a LAPACKE routine returns a non-zero `info` status.
@immutable
final class LapackException implements Exception {
  /// Creates a [LapackException] describing a failed LAPACKE call.
  const LapackException(this.operation, this.info, this.message);

  /// Name of the LAPACKE routine (for example `'dgesv'`).
  final String operation;

  /// Non-zero LAPACK return status (`info`).
  final int info;

  /// Human-readable error explanation.
  final String message;

  @override
  String toString() => 'LapackException($operation, info=$info): $message';
}

double _hypot(double a, double b) {
  final x = a.abs();
  final y = b.abs();
  if (x == 0.0) {
    return y;
  }
  if (y == 0.0) {
    return x;
  }
  if (x >= y) {
    final r = y / x;
    return x * math.sqrt(1.0 + r * r);
  }
  final r = x / y;
  return y * math.sqrt(1.0 + r * r);
}

/// Package-internal CBLAS enum mapping for [MatrixLayout].
int cblasOrder(MatrixLayout layout) => switch (layout) {
  MatrixLayout.rowMajor => cblas.CBLAS_ORDER.CblasRowMajor,
  MatrixLayout.colMajor => cblas.CBLAS_ORDER.CblasColMajor,
};

/// Package-internal CBLAS enum mapping for [Transpose].
int cblasTranspose(Transpose trans) => switch (trans) {
  Transpose.noTrans => cblas.CBLAS_TRANSPOSE.CblasNoTrans,
  Transpose.trans => cblas.CBLAS_TRANSPOSE.CblasTrans,
  Transpose.conjTrans => cblas.CBLAS_TRANSPOSE.CblasConjTrans,
};

/// Package-internal CBLAS enum mapping for [Triangle].
int cblasUplo(Triangle triangle) => switch (triangle) {
  Triangle.upper => cblas.CBLAS_UPLO.CblasUpper,
  Triangle.lower => cblas.CBLAS_UPLO.CblasLower,
};

/// Package-internal CBLAS enum mapping for [Side].
int cblasSide(Side side) => switch (side) {
  Side.left => cblas.CBLAS_SIDE.CblasLeft,
  Side.right => cblas.CBLAS_SIDE.CblasRight,
};

/// Package-internal CBLAS enum mapping for [Diagonal].
int cblasDiag(Diagonal diag) => switch (diag) {
  Diagonal.nonUnit => cblas.CBLAS_DIAG.CblasNonUnit,
  Diagonal.unit => cblas.CBLAS_DIAG.CblasUnit,
};

/// Package-internal LAPACKE matrix layout mapping for [MatrixLayout].
int lapackOrder(MatrixLayout layout) => switch (layout) {
  MatrixLayout.rowMajor => lapacke.LAPACK_ROW_MAJOR,
  MatrixLayout.colMajor => lapacke.LAPACK_COL_MAJOR,
};

/// Package-internal LAPACKE char code for `'U'` / `'L'`.
int lapackUplo(Triangle triangle) => switch (triangle) {
  Triangle.upper => 0x55,
  Triangle.lower => 0x4C,
};

/// ASCII code `'V'` for computing eigenvectors.
const int lapackCharV = 0x56;

/// ASCII code `'N'` for skipping vector computation.
const int lapackCharN = 0x4E;

/// ASCII code `'A'` for full unitary factors.
const int lapackCharA = 0x41;

/// ASCII code `'S'` for reduced singular vector factors.
const int lapackCharS = 0x53;
