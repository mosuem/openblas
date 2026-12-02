// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:ffi' as ffi;
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:meta/meta.dart';

import 'bindings/lapacke_bindings.g.dart' as lapacke;
import 'complex.dart';
import 'matrix.dart';
import 'native_bridge.dart';

/// Result of an LU factorization with partial pivoting (`P * A = L * U`).
@immutable
final class LuResult<M> {
  /// Creates an LU factorization result holding [lu] and 1-based pivot indices
  /// [ipiv].
  const LuResult({required this.lu, required this.ipiv});

  /// Combined unit-lower `L` and upper `U` factors in the input matrix layout.
  final M lu;

  /// 1-based row pivot indices returned by LAPACK `getrf`.
  final Int32List ipiv;
}

/// Result of a QR factorization (`A = Q * R`).
@immutable
final class QrResult<M> {
  /// Creates a QR factorization result holding orthogonal/unitary [q] and upper
  /// triangular [r].
  const QrResult({required this.q, required this.r});

  /// Orthogonal (real) or unitary (complex) factor `Q`.
  final M q;

  /// Upper triangular (trapezoidal) factor `R`.
  final M r;
}

/// Result of a Singular Value Decomposition (`A = U * Sigma * V^T` / `V^H`).
@immutable
final class SvdResult<M, V> {
  /// Creates an SVD result holding [u], [singularValues], and [vt].
  const SvdResult({
    required this.u,
    required this.singularValues,
    required this.vt,
  });

  /// Left singular vectors `U`.
  final M u;

  /// Non-negative singular values in descending order.
  final V singularValues;

  /// Transposed (real) or conjugate-transposed (complex) right singular vectors.
  final M vt;
}

/// Result of a symmetric/Hermitian eigendecomposition (`A * V = V * diag(w)`).
@immutable
final class SymEigResult<M, V> {
  /// Creates a symmetric/Hermitian eigendecomposition result.
  const SymEigResult({required this.eigenvalues, this.eigenvectors});

  /// Real eigenvalues in ascending order.
  final V eigenvalues;

  /// Orthonormal eigenvector matrix `V` (if requested), else `null`.
  final M? eigenvectors;
}

/// Result of a general square eigendecomposition (`A * V = V * diag(w)`).
@immutable
final class EigResult<C, M> {
  /// Creates a general eigendecomposition result.
  const EigResult({required this.eigenvalues, this.rightEigenvectors});

  /// Complex eigenvalues.
  final List<C> eigenvalues;

  /// Right eigenvector matrix `V` where column `j` corresponds to
  /// `eigenvalues[j]` (or `null` when `computeRightVectors: false`).
  final M? rightEigenvectors;
}

/// Result of a minimum-norm linear least-squares solve (`min ||A*X - B||_2`).
@immutable
final class LstsqResult<M, V> {
  /// Creates a least-squares solution result.
  const LstsqResult({
    required this.x,
    required this.singularValues,
    required this.rank,
  });

  /// Solution matrix `X` of shape `(A.cols x B.cols)`.
  final M x;

  /// Singular values of `A` in descending order.
  final V singularValues;

  /// Effective numerical rank of `A` determined via `rcond`.
  final int rank;
}

void _checkInfo(String op, int info, {bool allowPositive = false}) {
  if (info < 0) {
    throw LapackException(
      op,
      info,
      'Illegal parameter at argument position ${-info}.',
    );
  }
  if (!allowPositive && info > 0) {
    throw LapackException(
      op,
      info,
      '$op failed: matrix is singular/non-SPD or algorithm failed to converge '
      '(info=$info).',
    );
  }
}

void _requireSquare(String op, int rows, int cols) {
  if (rows != cols) {
    throw ArgumentError('$op requires a square matrix, got ${rows}x$cols.');
  }
}

void _requireCompatibleRhs(String op, int aRows, int bRows) {
  if (aRows != bRows) {
    throw ArgumentError(
      '$op row mismatch: A has $aRows rows, B has $bRows rows.',
    );
  }
}

void _zeroOppositeTriangleF64(
  Float64List data,
  int n,
  MatrixLayout layout,
  Triangle triangle, {
  int scalarsPerElem = 1,
}) {
  for (var r = 0; r < n; r++) {
    for (var c = 0; c < n; c++) {
      final zeroOut = triangle == Triangle.lower ? (r < c) : (r > c);
      if (zeroOut) {
        final idx =
            (layout == MatrixLayout.rowMajor ? r * n + c : c * n + r) *
            scalarsPerElem;
        for (var k = 0; k < scalarsPerElem; k++) {
          data[idx + k] = 0.0;
        }
      }
    }
  }
}

void _zeroOppositeTriangleF32(
  Float32List data,
  int n,
  MatrixLayout layout,
  Triangle triangle, {
  int scalarsPerElem = 1,
}) {
  for (var r = 0; r < n; r++) {
    for (var c = 0; c < n; c++) {
      final zeroOut = triangle == Triangle.lower ? (r < c) : (r > c);
      if (zeroOut) {
        final idx =
            (layout == MatrixLayout.rowMajor ? r * n + c : c * n + r) *
            scalarsPerElem;
        for (var k = 0; k < scalarsPerElem; k++) {
          data[idx + k] = 0.0;
        }
      }
    }
  }
}

// ===========================================================================
// Linear Solvers: solve, lu, inverse, cholesky, choleskySolve
// ===========================================================================

/// Solves dense linear system `a * x = b` (`f64`).
Matrix solve(Matrix a, Matrix b) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireSquare('solve', a.rows, a.cols);
  _requireCompatibleRhs('solve', a.rows, b.rows);
  final n = a.rows;
  final nrhs = b.cols;
  final layout = a.layout;
  final ldb = minLd(n, nrhs, layout);
  return using((arena) {
    final aPtr = compactCopyF64(arena, a, targetLayout: layout);
    final bPtr = compactCopyF64(arena, b, targetLayout: layout);
    final ipiv = arena<ffi.Int32>(n);
    final info = lapacke.LAPACKE_dgesv(
      lapackOrder(layout),
      n,
      nrhs,
      aPtr,
      n,
      ipiv,
      bPtr,
      ldb,
    );
    _checkInfo('dgesv', info);
    return Matrix.fromList(n, nrhs, bPtr.asTypedList(n * nrhs), layout: layout);
  });
}

/// Solves dense linear system `a * x = b` (`f32`).
MatrixF32 solveF32(MatrixF32 a, MatrixF32 b) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireSquare('solveF32', a.rows, a.cols);
  _requireCompatibleRhs('solveF32', a.rows, b.rows);
  final n = a.rows;
  final nrhs = b.cols;
  final layout = a.layout;
  final ldb = minLd(n, nrhs, layout);
  return using((arena) {
    final aPtr = compactCopyF32(arena, a, targetLayout: layout);
    final bPtr = compactCopyF32(arena, b, targetLayout: layout);
    final ipiv = arena<ffi.Int32>(n);
    final info = lapacke.LAPACKE_sgesv(
      lapackOrder(layout),
      n,
      nrhs,
      aPtr,
      n,
      ipiv,
      bPtr,
      ldb,
    );
    _checkInfo('sgesv', info);
    return MatrixF32.fromList(
      n,
      nrhs,
      bPtr.asTypedList(n * nrhs),
      layout: layout,
    );
  });
}

/// Solves dense linear system `a * x = b` (`c64`).
MatrixC64 solveC64(MatrixC64 a, MatrixC64 b) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireSquare('solveC64', a.rows, a.cols);
  _requireCompatibleRhs('solveC64', a.rows, b.rows);
  final n = a.rows;
  final nrhs = b.cols;
  final layout = a.layout;
  final ldb = minLd(n, nrhs, layout);
  return using((arena) {
    final aPtr = compactCopyC64(arena, a, targetLayout: layout);
    final bPtr = compactCopyC64(arena, b, targetLayout: layout);
    final ipiv = arena<ffi.Int32>(n);
    final info = lapacke.LAPACKE_cgesv(
      lapackOrder(layout),
      n,
      nrhs,
      aPtr,
      n,
      ipiv,
      bPtr,
      ldb,
    );
    _checkInfo('cgesv', info);
    return MatrixC64.fromList(
      n,
      nrhs,
      bPtr.cast<ffi.Float>().asTypedList(2 * n * nrhs),
      layout: layout,
    );
  });
}

/// Solves dense linear system `a * x = b` (`c128`).
MatrixC128 solveC128(MatrixC128 a, MatrixC128 b) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireSquare('solveC128', a.rows, a.cols);
  _requireCompatibleRhs('solveC128', a.rows, b.rows);
  final n = a.rows;
  final nrhs = b.cols;
  final layout = a.layout;
  final ldb = minLd(n, nrhs, layout);
  return using((arena) {
    final aPtr = compactCopyC128(arena, a, targetLayout: layout);
    final bPtr = compactCopyC128(arena, b, targetLayout: layout);
    final ipiv = arena<ffi.Int32>(n);
    final info = lapacke.LAPACKE_zgesv(
      lapackOrder(layout),
      n,
      nrhs,
      aPtr,
      n,
      ipiv,
      bPtr,
      ldb,
    );
    _checkInfo('zgesv', info);
    return MatrixC128.fromList(
      n,
      nrhs,
      bPtr.cast<ffi.Double>().asTypedList(2 * n * nrhs),
      layout: layout,
    );
  });
}

/// Computes pivoted LU factorization of general `m x n` matrix [a] (`f64`).
LuResult<Matrix> lu(Matrix a) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final layout = a.layout;
  final lda = minLd(m, n, layout);
  return using((arena) {
    final aPtr = compactCopyF64(arena, a, targetLayout: layout);
    final ipivPtr = arena<ffi.Int32>(k);
    final info = lapacke.LAPACKE_dgetrf(
      lapackOrder(layout),
      m,
      n,
      aPtr,
      lda,
      ipivPtr,
    );
    _checkInfo('dgetrf', info, allowPositive: true);
    return LuResult<Matrix>(
      lu: Matrix.fromList(m, n, aPtr.asTypedList(m * n), layout: layout),
      ipiv: Int32List.fromList(ipivPtr.asTypedList(k)),
    );
  });
}

/// Computes pivoted LU factorization (`f32`).
LuResult<MatrixF32> luF32(MatrixF32 a) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final layout = a.layout;
  final lda = minLd(m, n, layout);
  return using((arena) {
    final aPtr = compactCopyF32(arena, a, targetLayout: layout);
    final ipivPtr = arena<ffi.Int32>(k);
    final info = lapacke.LAPACKE_sgetrf(
      lapackOrder(layout),
      m,
      n,
      aPtr,
      lda,
      ipivPtr,
    );
    _checkInfo('sgetrf', info, allowPositive: true);
    return LuResult<MatrixF32>(
      lu: MatrixF32.fromList(m, n, aPtr.asTypedList(m * n), layout: layout),
      ipiv: Int32List.fromList(ipivPtr.asTypedList(k)),
    );
  });
}

/// Computes pivoted LU factorization (`c64`).
LuResult<MatrixC64> luC64(MatrixC64 a) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final layout = a.layout;
  final lda = minLd(m, n, layout);
  return using((arena) {
    final aPtr = compactCopyC64(arena, a, targetLayout: layout);
    final ipivPtr = arena<ffi.Int32>(k);
    final info = lapacke.LAPACKE_cgetrf(
      lapackOrder(layout),
      m,
      n,
      aPtr,
      lda,
      ipivPtr,
    );
    _checkInfo('cgetrf', info, allowPositive: true);
    return LuResult<MatrixC64>(
      lu: MatrixC64.fromList(
        m,
        n,
        aPtr.cast<ffi.Float>().asTypedList(2 * m * n),
        layout: layout,
      ),
      ipiv: Int32List.fromList(ipivPtr.asTypedList(k)),
    );
  });
}

/// Computes pivoted LU factorization (`c128`).
LuResult<MatrixC128> luC128(MatrixC128 a) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final layout = a.layout;
  final lda = minLd(m, n, layout);
  return using((arena) {
    final aPtr = compactCopyC128(arena, a, targetLayout: layout);
    final ipivPtr = arena<ffi.Int32>(k);
    final info = lapacke.LAPACKE_zgetrf(
      lapackOrder(layout),
      m,
      n,
      aPtr,
      lda,
      ipivPtr,
    );
    _checkInfo('zgetrf', info, allowPositive: true);
    return LuResult<MatrixC128>(
      lu: MatrixC128.fromList(
        m,
        n,
        aPtr.cast<ffi.Double>().asTypedList(2 * m * n),
        layout: layout,
      ),
      ipiv: Int32List.fromList(ipivPtr.asTypedList(k)),
    );
  });
}

/// Computes matrix inverse `a^-1` via LU factorization (`f64`).
Matrix inverse(Matrix a) {
  a.ensureNotDisposed();
  _requireSquare('inverse', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  final order = lapackOrder(layout);
  return using((arena) {
    final aPtr = compactCopyF64(arena, a, targetLayout: layout);
    final ipiv = arena<ffi.Int32>(n);
    _checkInfo('dgetrf', lapacke.LAPACKE_dgetrf(order, n, n, aPtr, n, ipiv));
    _checkInfo('dgetri', lapacke.LAPACKE_dgetri(order, n, aPtr, n, ipiv));
    return Matrix.fromList(n, n, aPtr.asTypedList(n * n), layout: layout);
  });
}

/// Computes matrix inverse `a^-1` (`f32`).
MatrixF32 inverseF32(MatrixF32 a) {
  a.ensureNotDisposed();
  _requireSquare('inverseF32', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  final order = lapackOrder(layout);
  return using((arena) {
    final aPtr = compactCopyF32(arena, a, targetLayout: layout);
    final ipiv = arena<ffi.Int32>(n);
    _checkInfo('sgetrf', lapacke.LAPACKE_sgetrf(order, n, n, aPtr, n, ipiv));
    _checkInfo('sgetri', lapacke.LAPACKE_sgetri(order, n, aPtr, n, ipiv));
    return MatrixF32.fromList(n, n, aPtr.asTypedList(n * n), layout: layout);
  });
}

/// Computes matrix inverse `a^-1` (`c64`).
MatrixC64 inverseC64(MatrixC64 a) {
  a.ensureNotDisposed();
  _requireSquare('inverseC64', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  final order = lapackOrder(layout);
  return using((arena) {
    final aPtr = compactCopyC64(arena, a, targetLayout: layout);
    final ipiv = arena<ffi.Int32>(n);
    _checkInfo('cgetrf', lapacke.LAPACKE_cgetrf(order, n, n, aPtr, n, ipiv));
    _checkInfo('cgetri', lapacke.LAPACKE_cgetri(order, n, aPtr, n, ipiv));
    return MatrixC64.fromList(
      n,
      n,
      aPtr.cast<ffi.Float>().asTypedList(2 * n * n),
      layout: layout,
    );
  });
}

/// Computes matrix inverse `a^-1` (`c128`).
MatrixC128 inverseC128(MatrixC128 a) {
  a.ensureNotDisposed();
  _requireSquare('inverseC128', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  final order = lapackOrder(layout);
  return using((arena) {
    final aPtr = compactCopyC128(arena, a, targetLayout: layout);
    final ipiv = arena<ffi.Int32>(n);
    _checkInfo('zgetrf', lapacke.LAPACKE_zgetrf(order, n, n, aPtr, n, ipiv));
    _checkInfo('zgetri', lapacke.LAPACKE_zgetri(order, n, aPtr, n, ipiv));
    return MatrixC128.fromList(
      n,
      n,
      aPtr.cast<ffi.Double>().asTypedList(2 * n * n),
      layout: layout,
    );
  });
}

/// Computes Cholesky factorization of symmetric positive-definite [a] (`f64`),
/// zeroing the untouched opposite triangle.
Matrix cholesky(Matrix a, {Triangle triangle = Triangle.lower}) {
  a.ensureNotDisposed();
  _requireSquare('cholesky', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyF64(arena, a, targetLayout: layout);
    final info = lapacke.LAPACKE_dpotrf(
      lapackOrder(layout),
      lapackUplo(triangle),
      n,
      aPtr,
      n,
    );
    _checkInfo('dpotrf', info);
    final out = aPtr.asTypedList(n * n);
    _zeroOppositeTriangleF64(out, n, layout, triangle);
    return Matrix.fromList(n, n, out, layout: layout);
  });
}

/// Computes Cholesky factorization of SPD matrix [a] (`f32`).
MatrixF32 choleskyF32(MatrixF32 a, {Triangle triangle = Triangle.lower}) {
  a.ensureNotDisposed();
  _requireSquare('choleskyF32', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyF32(arena, a, targetLayout: layout);
    final info = lapacke.LAPACKE_spotrf(
      lapackOrder(layout),
      lapackUplo(triangle),
      n,
      aPtr,
      n,
    );
    _checkInfo('spotrf', info);
    final out = aPtr.asTypedList(n * n);
    _zeroOppositeTriangleF32(out, n, layout, triangle);
    return MatrixF32.fromList(n, n, out, layout: layout);
  });
}

/// Computes Cholesky factorization of HPD matrix [a] (`c64`).
MatrixC64 choleskyC64(MatrixC64 a, {Triangle triangle = Triangle.lower}) {
  a.ensureNotDisposed();
  _requireSquare('choleskyC64', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyC64(arena, a, targetLayout: layout);
    final info = lapacke.LAPACKE_cpotrf(
      lapackOrder(layout),
      lapackUplo(triangle),
      n,
      aPtr,
      n,
    );
    _checkInfo('cpotrf', info);
    final out = aPtr.cast<ffi.Float>().asTypedList(2 * n * n);
    _zeroOppositeTriangleF32(out, n, layout, triangle, scalarsPerElem: 2);
    return MatrixC64.fromList(n, n, out, layout: layout);
  });
}

/// Computes Cholesky factorization of HPD matrix [a] (`c128`).
MatrixC128 choleskyC128(MatrixC128 a, {Triangle triangle = Triangle.lower}) {
  a.ensureNotDisposed();
  _requireSquare('choleskyC128', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyC128(arena, a, targetLayout: layout);
    final info = lapacke.LAPACKE_zpotrf(
      lapackOrder(layout),
      lapackUplo(triangle),
      n,
      aPtr,
      n,
    );
    _checkInfo('zpotrf', info);
    final out = aPtr.cast<ffi.Double>().asTypedList(2 * n * n);
    _zeroOppositeTriangleF64(out, n, layout, triangle, scalarsPerElem: 2);
    return MatrixC128.fromList(n, n, out, layout: layout);
  });
}

/// Solves `A * X = b` using Cholesky [factor] returned by [cholesky] (`f64`).
Matrix choleskySolve(
  Matrix factor,
  Matrix b, {
  Triangle triangle = Triangle.lower,
}) {
  factor.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireSquare('choleskySolve', factor.rows, factor.cols);
  _requireCompatibleRhs('choleskySolve', factor.rows, b.rows);
  final n = factor.rows;
  final nrhs = b.cols;
  final layout = factor.layout;
  final ldb = minLd(n, nrhs, layout);
  return using((arena) {
    final fPtr = compactCopyF64(arena, factor, targetLayout: layout);
    final bPtr = compactCopyF64(arena, b, targetLayout: layout);
    final info = lapacke.LAPACKE_dpotrs(
      lapackOrder(layout),
      lapackUplo(triangle),
      n,
      nrhs,
      fPtr,
      n,
      bPtr,
      ldb,
    );
    _checkInfo('dpotrs', info);
    return Matrix.fromList(n, nrhs, bPtr.asTypedList(n * nrhs), layout: layout);
  });
}

/// Solves `A * X = b` using Cholesky [factor] (`f32`).
MatrixF32 choleskySolveF32(
  MatrixF32 factor,
  MatrixF32 b, {
  Triangle triangle = Triangle.lower,
}) {
  factor.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireSquare('choleskySolveF32', factor.rows, factor.cols);
  _requireCompatibleRhs('choleskySolveF32', factor.rows, b.rows);
  final n = factor.rows;
  final nrhs = b.cols;
  final layout = factor.layout;
  final ldb = minLd(n, nrhs, layout);
  return using((arena) {
    final fPtr = compactCopyF32(arena, factor, targetLayout: layout);
    final bPtr = compactCopyF32(arena, b, targetLayout: layout);
    final info = lapacke.LAPACKE_spotrs(
      lapackOrder(layout),
      lapackUplo(triangle),
      n,
      nrhs,
      fPtr,
      n,
      bPtr,
      ldb,
    );
    _checkInfo('spotrs', info);
    return MatrixF32.fromList(
      n,
      nrhs,
      bPtr.asTypedList(n * nrhs),
      layout: layout,
    );
  });
}

/// Solves `A * X = b` using Cholesky [factor] (`c64`).
MatrixC64 choleskySolveC64(
  MatrixC64 factor,
  MatrixC64 b, {
  Triangle triangle = Triangle.lower,
}) {
  factor.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireSquare('choleskySolveC64', factor.rows, factor.cols);
  _requireCompatibleRhs('choleskySolveC64', factor.rows, b.rows);
  final n = factor.rows;
  final nrhs = b.cols;
  final layout = factor.layout;
  final ldb = minLd(n, nrhs, layout);
  return using((arena) {
    final fPtr = compactCopyC64(arena, factor, targetLayout: layout);
    final bPtr = compactCopyC64(arena, b, targetLayout: layout);
    final info = lapacke.LAPACKE_cpotrs(
      lapackOrder(layout),
      lapackUplo(triangle),
      n,
      nrhs,
      fPtr,
      n,
      bPtr,
      ldb,
    );
    _checkInfo('cpotrs', info);
    return MatrixC64.fromList(
      n,
      nrhs,
      bPtr.cast<ffi.Float>().asTypedList(2 * n * nrhs),
      layout: layout,
    );
  });
}

/// Solves `A * X = b` using Cholesky [factor] (`c128`).
MatrixC128 choleskySolveC128(
  MatrixC128 factor,
  MatrixC128 b, {
  Triangle triangle = Triangle.lower,
}) {
  factor.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireSquare('choleskySolveC128', factor.rows, factor.cols);
  _requireCompatibleRhs('choleskySolveC128', factor.rows, b.rows);
  final n = factor.rows;
  final nrhs = b.cols;
  final layout = factor.layout;
  final ldb = minLd(n, nrhs, layout);
  return using((arena) {
    final fPtr = compactCopyC128(arena, factor, targetLayout: layout);
    final bPtr = compactCopyC128(arena, b, targetLayout: layout);
    final info = lapacke.LAPACKE_zpotrs(
      lapackOrder(layout),
      lapackUplo(triangle),
      n,
      nrhs,
      fPtr,
      n,
      bPtr,
      ldb,
    );
    _checkInfo('zpotrs', info);
    return MatrixC128.fromList(
      n,
      nrhs,
      bPtr.cast<ffi.Double>().asTypedList(2 * n * nrhs),
      layout: layout,
    );
  });
}

// ===========================================================================
// QR Factorization
// ===========================================================================

void _extractUpperRAndReflectorsF64({
  required Float64List qrData,
  required int m,
  required int n,
  required int rRows,
  required int qCols,
  required int k,
  required MatrixLayout layout,
  required Float64List rOut,
  required Float64List qOut,
}) {
  final lda = minLd(m, n, layout);
  final ldr = minLd(rRows, n, layout);
  final ldq = minLd(m, qCols, layout);
  for (var r = 0; r < rRows; r++) {
    for (var c = r; c < n; c++) {
      final srcIdx = layout == MatrixLayout.rowMajor
          ? r * lda + c
          : c * lda + r;
      final dstIdx = layout == MatrixLayout.rowMajor
          ? r * ldr + c
          : c * ldr + r;
      rOut[dstIdx] = qrData[srcIdx];
    }
  }
  copyLogicalF64(
    src: qrData,
    rows: m,
    cols: k,
    srcLayout: layout,
    srcLd: lda,
    dst: qOut,
    dstLayout: layout,
    dstLd: ldq,
  );
}

void _extractUpperRAndReflectorsF32({
  required Float32List qrData,
  required int m,
  required int n,
  required int rRows,
  required int qCols,
  required int k,
  required MatrixLayout layout,
  required Float32List rOut,
  required Float32List qOut,
  int scalarsPerElem = 1,
}) {
  final lda = minLd(m, n, layout);
  final ldr = minLd(rRows, n, layout);
  final ldq = minLd(m, qCols, layout);
  for (var r = 0; r < rRows; r++) {
    for (var c = r; c < n; c++) {
      final srcIdx =
          (layout == MatrixLayout.rowMajor ? r * lda + c : c * lda + r) *
          scalarsPerElem;
      final dstIdx =
          (layout == MatrixLayout.rowMajor ? r * ldr + c : c * ldr + r) *
          scalarsPerElem;
      for (var s = 0; s < scalarsPerElem; s++) {
        rOut[dstIdx + s] = qrData[srcIdx + s];
      }
    }
  }
  copyLogicalF32(
    src: qrData,
    rows: m,
    cols: k,
    srcLayout: layout,
    srcLd: lda,
    dst: qOut,
    dstLayout: layout,
    dstLd: ldq,
    scalarsPerElem: scalarsPerElem,
  );
}

void _extractUpperRAndReflectorsC128({
  required Float64List qrData,
  required int m,
  required int n,
  required int rRows,
  required int qCols,
  required int k,
  required MatrixLayout layout,
  required Float64List rOut,
  required Float64List qOut,
}) {
  final lda = minLd(m, n, layout);
  final ldr = minLd(rRows, n, layout);
  final ldq = minLd(m, qCols, layout);
  for (var r = 0; r < rRows; r++) {
    for (var c = r; c < n; c++) {
      final srcIdx =
          (layout == MatrixLayout.rowMajor ? r * lda + c : c * lda + r) * 2;
      final dstIdx =
          (layout == MatrixLayout.rowMajor ? r * ldr + c : c * ldr + r) * 2;
      rOut[dstIdx] = qrData[srcIdx];
      rOut[dstIdx + 1] = qrData[srcIdx + 1];
    }
  }
  copyLogicalF64(
    src: qrData,
    rows: m,
    cols: k,
    srcLayout: layout,
    srcLd: lda,
    dst: qOut,
    dstLayout: layout,
    dstLd: ldq,
    scalarsPerElem: 2,
  );
}

/// Computes QR factorization `A = Q * R` (`f64`).
///
/// When [full] is `false` (default), returns reduced `Q(m x k)` and `R(k x n)`
/// where `k = min(m, n)`. When `full` is `true`, returns full `Q(m x m)` and
/// `R(m x n)`.
QrResult<Matrix> qr(Matrix a, {bool full = false}) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final qCols = full ? m : k;
  final rRows = full ? m : k;
  final layout = a.layout;
  final order = lapackOrder(layout);
  final lda = minLd(m, n, layout);
  final ldq = minLd(m, qCols, layout);
  return using((arena) {
    final aPtr = compactCopyF64(arena, a, targetLayout: layout);
    final tau = arena<ffi.Double>(k);
    _checkInfo('dgeqrf', lapacke.LAPACKE_dgeqrf(order, m, n, aPtr, lda, tau));
    final rData = Float64List(rRows * n);
    final qPtr = arena<ffi.Double>(m * qCols);
    _extractUpperRAndReflectorsF64(
      qrData: aPtr.asTypedList(m * n),
      m: m,
      n: n,
      rRows: rRows,
      qCols: qCols,
      k: k,
      layout: layout,
      rOut: rData,
      qOut: qPtr.asTypedList(m * qCols),
    );
    _checkInfo(
      'dorgqr',
      lapacke.LAPACKE_dorgqr(order, m, qCols, k, qPtr, ldq, tau),
    );
    return QrResult<Matrix>(
      q: Matrix.fromList(m, qCols, qPtr.asTypedList(m * qCols), layout: layout),
      r: Matrix.fromList(rRows, n, rData, layout: layout),
    );
  });
}

/// Computes QR factorization `A = Q * R` (`f32`).
QrResult<MatrixF32> qrF32(MatrixF32 a, {bool full = false}) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final qCols = full ? m : k;
  final rRows = full ? m : k;
  final layout = a.layout;
  final order = lapackOrder(layout);
  final lda = minLd(m, n, layout);
  final ldq = minLd(m, qCols, layout);
  return using((arena) {
    final aPtr = compactCopyF32(arena, a, targetLayout: layout);
    final tau = arena<ffi.Float>(k);
    _checkInfo('sgeqrf', lapacke.LAPACKE_sgeqrf(order, m, n, aPtr, lda, tau));
    final rData = Float32List(rRows * n);
    final qPtr = arena<ffi.Float>(m * qCols);
    _extractUpperRAndReflectorsF32(
      qrData: aPtr.asTypedList(m * n),
      m: m,
      n: n,
      rRows: rRows,
      qCols: qCols,
      k: k,
      layout: layout,
      rOut: rData,
      qOut: qPtr.asTypedList(m * qCols),
    );
    _checkInfo(
      'sorgqr',
      lapacke.LAPACKE_sorgqr(order, m, qCols, k, qPtr, ldq, tau),
    );
    return QrResult<MatrixF32>(
      q: MatrixF32.fromList(
        m,
        qCols,
        qPtr.asTypedList(m * qCols),
        layout: layout,
      ),
      r: MatrixF32.fromList(rRows, n, rData, layout: layout),
    );
  });
}

/// Computes QR factorization `A = Q * R` (`c64`).
QrResult<MatrixC64> qrC64(MatrixC64 a, {bool full = false}) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final qCols = full ? m : k;
  final rRows = full ? m : k;
  final layout = a.layout;
  final order = lapackOrder(layout);
  final lda = minLd(m, n, layout);
  final ldq = minLd(m, qCols, layout);
  return using((arena) {
    final aPtr = compactCopyC64(arena, a, targetLayout: layout);
    final tau = arena<lapacke.lapack_complex_float>(k);
    _checkInfo('cgeqrf', lapacke.LAPACKE_cgeqrf(order, m, n, aPtr, lda, tau));
    final rData = Float32List(2 * rRows * n);
    final qPtr = arena<lapacke.lapack_complex_float>(m * qCols);
    _extractUpperRAndReflectorsF32(
      qrData: aPtr.cast<ffi.Float>().asTypedList(2 * m * n),
      m: m,
      n: n,
      rRows: rRows,
      qCols: qCols,
      k: k,
      layout: layout,
      rOut: rData,
      qOut: qPtr.cast<ffi.Float>().asTypedList(2 * m * qCols),
      scalarsPerElem: 2,
    );
    _checkInfo(
      'cungqr',
      lapacke.LAPACKE_cungqr(order, m, qCols, k, qPtr, ldq, tau),
    );
    return QrResult<MatrixC64>(
      q: MatrixC64.fromList(
        m,
        qCols,
        qPtr.cast<ffi.Float>().asTypedList(2 * m * qCols),
        layout: layout,
      ),
      r: MatrixC64.fromList(rRows, n, rData, layout: layout),
    );
  });
}

/// Computes QR factorization `A = Q * R` (`c128`).
QrResult<MatrixC128> qrC128(MatrixC128 a, {bool full = false}) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final qCols = full ? m : k;
  final rRows = full ? m : k;
  final layout = a.layout;
  final order = lapackOrder(layout);
  final lda = minLd(m, n, layout);
  final ldq = minLd(m, qCols, layout);
  return using((arena) {
    final aPtr = compactCopyC128(arena, a, targetLayout: layout);
    final tau = arena<lapacke.lapack_complex_double>(k);
    _checkInfo('zgeqrf', lapacke.LAPACKE_zgeqrf(order, m, n, aPtr, lda, tau));
    final rData = Float64List(2 * rRows * n);
    final qPtr = arena<lapacke.lapack_complex_double>(m * qCols);
    _extractUpperRAndReflectorsC128(
      qrData: aPtr.cast<ffi.Double>().asTypedList(2 * m * n),
      m: m,
      n: n,
      rRows: rRows,
      qCols: qCols,
      k: k,
      layout: layout,
      rOut: rData,
      qOut: qPtr.cast<ffi.Double>().asTypedList(2 * m * qCols),
    );
    _checkInfo(
      'zungqr',
      lapacke.LAPACKE_zungqr(order, m, qCols, k, qPtr, ldq, tau),
    );
    return QrResult<MatrixC128>(
      q: MatrixC128.fromList(
        m,
        qCols,
        qPtr.cast<ffi.Double>().asTypedList(2 * m * qCols),
        layout: layout,
      ),
      r: MatrixC128.fromList(rRows, n, rData, layout: layout),
    );
  });
}

// ===========================================================================
// Singular Value Decomposition (SVD)
// ===========================================================================

/// Computes Singular Value Decomposition (`A = U * Sigma * V^T`) (`f64`).
SvdResult<Matrix, Float64List> svd(
  Matrix a, {
  bool fullMatrices = true,
  bool divideAndConquer = true,
}) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final uCols = fullMatrices ? m : k;
  final vtRows = fullMatrices ? n : k;
  final layout = a.layout;
  final order = lapackOrder(layout);
  final lda = minLd(m, n, layout);
  final ldu = minLd(m, uCols, layout);
  final ldvt = minLd(vtRows, n, layout);
  final job = fullMatrices ? lapackCharA : lapackCharS;
  return using((arena) {
    final aPtr = compactCopyF64(arena, a, targetLayout: layout);
    final sPtr = arena<ffi.Double>(k);
    final uPtr = arena<ffi.Double>(m * uCols);
    final vtPtr = arena<ffi.Double>(vtRows * n);
    final int info;
    if (divideAndConquer) {
      info = lapacke.LAPACKE_dgesdd(
        order,
        job,
        m,
        n,
        aPtr,
        lda,
        sPtr,
        uPtr,
        ldu,
        vtPtr,
        ldvt,
      );
      _checkInfo('dgesdd', info);
    } else {
      final superb = arena<ffi.Double>(math.max(1, k - 1));
      info = lapacke.LAPACKE_dgesvd(
        order,
        job,
        job,
        m,
        n,
        aPtr,
        lda,
        sPtr,
        uPtr,
        ldu,
        vtPtr,
        ldvt,
        superb,
      );
      _checkInfo('dgesvd', info);
    }
    return SvdResult<Matrix, Float64List>(
      u: Matrix.fromList(m, uCols, uPtr.asTypedList(m * uCols), layout: layout),
      singularValues: Float64List.fromList(sPtr.asTypedList(k)),
      vt: Matrix.fromList(
        vtRows,
        n,
        vtPtr.asTypedList(vtRows * n),
        layout: layout,
      ),
    );
  });
}

/// Computes Singular Value Decomposition (`f32`).
SvdResult<MatrixF32, Float32List> svdF32(
  MatrixF32 a, {
  bool fullMatrices = true,
  bool divideAndConquer = true,
}) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final uCols = fullMatrices ? m : k;
  final vtRows = fullMatrices ? n : k;
  final layout = a.layout;
  final order = lapackOrder(layout);
  final lda = minLd(m, n, layout);
  final ldu = minLd(m, uCols, layout);
  final ldvt = minLd(vtRows, n, layout);
  final job = fullMatrices ? lapackCharA : lapackCharS;
  return using((arena) {
    final aPtr = compactCopyF32(arena, a, targetLayout: layout);
    final sPtr = arena<ffi.Float>(k);
    final uPtr = arena<ffi.Float>(m * uCols);
    final vtPtr = arena<ffi.Float>(vtRows * n);
    final int info;
    if (divideAndConquer) {
      info = lapacke.LAPACKE_sgesdd(
        order,
        job,
        m,
        n,
        aPtr,
        lda,
        sPtr,
        uPtr,
        ldu,
        vtPtr,
        ldvt,
      );
      _checkInfo('sgesdd', info);
    } else {
      final superb = arena<ffi.Float>(math.max(1, k - 1));
      info = lapacke.LAPACKE_sgesvd(
        order,
        job,
        job,
        m,
        n,
        aPtr,
        lda,
        sPtr,
        uPtr,
        ldu,
        vtPtr,
        ldvt,
        superb,
      );
      _checkInfo('sgesvd', info);
    }
    return SvdResult<MatrixF32, Float32List>(
      u: MatrixF32.fromList(
        m,
        uCols,
        uPtr.asTypedList(m * uCols),
        layout: layout,
      ),
      singularValues: Float32List.fromList(sPtr.asTypedList(k)),
      vt: MatrixF32.fromList(
        vtRows,
        n,
        vtPtr.asTypedList(vtRows * n),
        layout: layout,
      ),
    );
  });
}

/// Computes Singular Value Decomposition (`c64`).
SvdResult<MatrixC64, Float32List> svdC64(
  MatrixC64 a, {
  bool fullMatrices = true,
  bool divideAndConquer = true,
}) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final uCols = fullMatrices ? m : k;
  final vtRows = fullMatrices ? n : k;
  final layout = a.layout;
  final order = lapackOrder(layout);
  final lda = minLd(m, n, layout);
  final ldu = minLd(m, uCols, layout);
  final ldvt = minLd(vtRows, n, layout);
  final job = fullMatrices ? lapackCharA : lapackCharS;
  return using((arena) {
    final aPtr = compactCopyC64(arena, a, targetLayout: layout);
    final sPtr = arena<ffi.Float>(k);
    final uPtr = arena<lapacke.lapack_complex_float>(m * uCols);
    final vtPtr = arena<lapacke.lapack_complex_float>(vtRows * n);
    final int info;
    if (divideAndConquer) {
      info = lapacke.LAPACKE_cgesdd(
        order,
        job,
        m,
        n,
        aPtr,
        lda,
        sPtr,
        uPtr,
        ldu,
        vtPtr,
        ldvt,
      );
      _checkInfo('cgesdd', info);
    } else {
      final superb = arena<ffi.Float>(math.max(1, k - 1));
      info = lapacke.LAPACKE_cgesvd(
        order,
        job,
        job,
        m,
        n,
        aPtr,
        lda,
        sPtr,
        uPtr,
        ldu,
        vtPtr,
        ldvt,
        superb,
      );
      _checkInfo('cgesvd', info);
    }
    return SvdResult<MatrixC64, Float32List>(
      u: MatrixC64.fromList(
        m,
        uCols,
        uPtr.cast<ffi.Float>().asTypedList(2 * m * uCols),
        layout: layout,
      ),
      singularValues: Float32List.fromList(sPtr.asTypedList(k)),
      vt: MatrixC64.fromList(
        vtRows,
        n,
        vtPtr.cast<ffi.Float>().asTypedList(2 * vtRows * n),
        layout: layout,
      ),
    );
  });
}

/// Computes Singular Value Decomposition (`c128`).
SvdResult<MatrixC128, Float64List> svdC128(
  MatrixC128 a, {
  bool fullMatrices = true,
  bool divideAndConquer = true,
}) {
  a.ensureNotDisposed();
  final m = a.rows;
  final n = a.cols;
  final k = math.min(m, n);
  final uCols = fullMatrices ? m : k;
  final vtRows = fullMatrices ? n : k;
  final layout = a.layout;
  final order = lapackOrder(layout);
  final lda = minLd(m, n, layout);
  final ldu = minLd(m, uCols, layout);
  final ldvt = minLd(vtRows, n, layout);
  final job = fullMatrices ? lapackCharA : lapackCharS;
  return using((arena) {
    final aPtr = compactCopyC128(arena, a, targetLayout: layout);
    final sPtr = arena<ffi.Double>(k);
    final uPtr = arena<lapacke.lapack_complex_double>(m * uCols);
    final vtPtr = arena<lapacke.lapack_complex_double>(vtRows * n);
    final int info;
    if (divideAndConquer) {
      info = lapacke.LAPACKE_zgesdd(
        order,
        job,
        m,
        n,
        aPtr,
        lda,
        sPtr,
        uPtr,
        ldu,
        vtPtr,
        ldvt,
      );
      _checkInfo('zgesdd', info);
    } else {
      final superb = arena<ffi.Double>(math.max(1, k - 1));
      info = lapacke.LAPACKE_zgesvd(
        order,
        job,
        job,
        m,
        n,
        aPtr,
        lda,
        sPtr,
        uPtr,
        ldu,
        vtPtr,
        ldvt,
        superb,
      );
      _checkInfo('zgesvd', info);
    }
    return SvdResult<MatrixC128, Float64List>(
      u: MatrixC128.fromList(
        m,
        uCols,
        uPtr.cast<ffi.Double>().asTypedList(2 * m * uCols),
        layout: layout,
      ),
      singularValues: Float64List.fromList(sPtr.asTypedList(k)),
      vt: MatrixC128.fromList(
        vtRows,
        n,
        vtPtr.cast<ffi.Double>().asTypedList(2 * vtRows * n),
        layout: layout,
      ),
    );
  });
}

// ===========================================================================
// Symmetric / Hermitian Eigendecomposition
// ===========================================================================

/// Computes eigenvalues (and optional orthonormal eigenvectors) of symmetric
/// matrix [a] (`f64`).
SymEigResult<Matrix, Float64List> eigh(
  Matrix a, {
  Triangle triangle = Triangle.lower,
  bool computeVectors = true,
}) {
  a.ensureNotDisposed();
  _requireSquare('eigh', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyF64(arena, a, targetLayout: layout);
    final wPtr = arena<ffi.Double>(n);
    final info = lapacke.LAPACKE_dsyevd(
      lapackOrder(layout),
      computeVectors ? lapackCharV : lapackCharN,
      lapackUplo(triangle),
      n,
      aPtr,
      n,
      wPtr,
    );
    _checkInfo('dsyevd', info);
    return SymEigResult<Matrix, Float64List>(
      eigenvalues: Float64List.fromList(wPtr.asTypedList(n)),
      eigenvectors: computeVectors
          ? Matrix.fromList(n, n, aPtr.asTypedList(n * n), layout: layout)
          : null,
    );
  });
}

/// Computes eigenvalues/eigenvectors of symmetric matrix [a] (`f32`).
SymEigResult<MatrixF32, Float32List> eighF32(
  MatrixF32 a, {
  Triangle triangle = Triangle.lower,
  bool computeVectors = true,
}) {
  a.ensureNotDisposed();
  _requireSquare('eighF32', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyF32(arena, a, targetLayout: layout);
    final wPtr = arena<ffi.Float>(n);
    final info = lapacke.LAPACKE_ssyevd(
      lapackOrder(layout),
      computeVectors ? lapackCharV : lapackCharN,
      lapackUplo(triangle),
      n,
      aPtr,
      n,
      wPtr,
    );
    _checkInfo('ssyevd', info);
    return SymEigResult<MatrixF32, Float32List>(
      eigenvalues: Float32List.fromList(wPtr.asTypedList(n)),
      eigenvectors: computeVectors
          ? MatrixF32.fromList(n, n, aPtr.asTypedList(n * n), layout: layout)
          : null,
    );
  });
}

/// Computes eigenvalues/eigenvectors of Hermitian matrix [a] (`c64`).
SymEigResult<MatrixC64, Float32List> eighC64(
  MatrixC64 a, {
  Triangle triangle = Triangle.lower,
  bool computeVectors = true,
}) {
  a.ensureNotDisposed();
  _requireSquare('eighC64', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyC64(arena, a, targetLayout: layout);
    final wPtr = arena<ffi.Float>(n);
    final info = lapacke.LAPACKE_cheevd(
      lapackOrder(layout),
      computeVectors ? lapackCharV : lapackCharN,
      lapackUplo(triangle),
      n,
      aPtr,
      n,
      wPtr,
    );
    _checkInfo('cheevd', info);
    return SymEigResult<MatrixC64, Float32List>(
      eigenvalues: Float32List.fromList(wPtr.asTypedList(n)),
      eigenvectors: computeVectors
          ? MatrixC64.fromList(
              n,
              n,
              aPtr.cast<ffi.Float>().asTypedList(2 * n * n),
              layout: layout,
            )
          : null,
    );
  });
}

/// Computes eigenvalues/eigenvectors of Hermitian matrix [a] (`c128`).
SymEigResult<MatrixC128, Float64List> eighC128(
  MatrixC128 a, {
  Triangle triangle = Triangle.lower,
  bool computeVectors = true,
}) {
  a.ensureNotDisposed();
  _requireSquare('eighC128', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyC128(arena, a, targetLayout: layout);
    final wPtr = arena<ffi.Double>(n);
    final info = lapacke.LAPACKE_zheevd(
      lapackOrder(layout),
      computeVectors ? lapackCharV : lapackCharN,
      lapackUplo(triangle),
      n,
      aPtr,
      n,
      wPtr,
    );
    _checkInfo('zheevd', info);
    return SymEigResult<MatrixC128, Float64List>(
      eigenvalues: Float64List.fromList(wPtr.asTypedList(n)),
      eigenvectors: computeVectors
          ? MatrixC128.fromList(
              n,
              n,
              aPtr.cast<ffi.Double>().asTypedList(2 * n * n),
              layout: layout,
            )
          : null,
    );
  });
}

// ===========================================================================
// General Square Eigendecomposition
// ===========================================================================

Float64List _unpackRealEigenvectorsF64(
  Float64List vr,
  Float64List wi,
  int n,
  MatrixLayout layout,
) {
  final out = Float64List(2 * n * n);
  var j = 0;
  while (j < n) {
    if (wi[j] == 0.0 || j + 1 >= n) {
      for (var r = 0; r < n; r++) {
        final srcIdx = layout == MatrixLayout.rowMajor ? r * n + j : j * n + r;
        final dstIdx = srcIdx * 2;
        out[dstIdx] = vr[srcIdx];
        out[dstIdx + 1] = 0.0;
      }
      j += 1;
    } else {
      for (var r = 0; r < n; r++) {
        final srcRe = layout == MatrixLayout.rowMajor ? r * n + j : j * n + r;
        final srcIm = layout == MatrixLayout.rowMajor
            ? r * n + (j + 1)
            : (j + 1) * n + r;
        final dst0 = srcRe * 2;
        final dst1 = srcIm * 2;
        final re = vr[srcRe];
        final im = vr[srcIm];
        out[dst0] = re;
        out[dst0 + 1] = im;
        out[dst1] = re;
        out[dst1 + 1] = -im;
      }
      j += 2;
    }
  }
  return out;
}

Float32List _unpackRealEigenvectorsF32(
  Float32List vr,
  Float32List wi,
  int n,
  MatrixLayout layout,
) {
  final out = Float32List(2 * n * n);
  var j = 0;
  while (j < n) {
    if (wi[j] == 0.0 || j + 1 >= n) {
      for (var r = 0; r < n; r++) {
        final srcIdx = layout == MatrixLayout.rowMajor ? r * n + j : j * n + r;
        final dstIdx = srcIdx * 2;
        out[dstIdx] = vr[srcIdx];
        out[dstIdx + 1] = 0.0;
      }
      j += 1;
    } else {
      for (var r = 0; r < n; r++) {
        final srcRe = layout == MatrixLayout.rowMajor ? r * n + j : j * n + r;
        final srcIm = layout == MatrixLayout.rowMajor
            ? r * n + (j + 1)
            : (j + 1) * n + r;
        final dst0 = srcRe * 2;
        final dst1 = srcIm * 2;
        final re = vr[srcRe];
        final im = vr[srcIm];
        out[dst0] = re;
        out[dst0 + 1] = im;
        out[dst1] = re;
        out[dst1 + 1] = -im;
      }
      j += 2;
    }
  }
  return out;
}

/// Computes complex eigenvalues and optional right eigenvectors of general
/// square matrix [a] (`f64`), unpacking conjugate eigenvector pairs.
EigResult<Complex128, MatrixC128> eig(
  Matrix a, {
  bool computeRightVectors = true,
}) {
  a.ensureNotDisposed();
  _requireSquare('eig', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyF64(arena, a, targetLayout: layout);
    final wrPtr = arena<ffi.Double>(n);
    final wiPtr = arena<ffi.Double>(n);
    final vlDummy = arena<ffi.Double>(1);
    final vrPtr = computeRightVectors
        ? arena<ffi.Double>(n * n)
        : arena<ffi.Double>(1);
    final info = lapacke.LAPACKE_dgeev(
      lapackOrder(layout),
      lapackCharN,
      computeRightVectors ? lapackCharV : lapackCharN,
      n,
      aPtr,
      n,
      wrPtr,
      wiPtr,
      vlDummy,
      1,
      vrPtr,
      computeRightVectors ? n : 1,
    );
    _checkInfo('dgeev', info);
    final wr = wrPtr.asTypedList(n);
    final wi = wiPtr.asTypedList(n);
    final eigenvalues = <Complex128>[
      for (var i = 0; i < n; i++) Complex128(wr[i], wi[i]),
    ];
    final rightVectors = computeRightVectors
        ? MatrixC128.fromList(
            n,
            n,
            _unpackRealEigenvectorsF64(vrPtr.asTypedList(n * n), wi, n, layout),
            layout: layout,
          )
        : null;
    return EigResult<Complex128, MatrixC128>(
      eigenvalues: eigenvalues,
      rightEigenvectors: rightVectors,
    );
  });
}

/// Computes complex eigenvalues and optional right eigenvectors (`f32`).
EigResult<Complex64, MatrixC64> eigF32(
  MatrixF32 a, {
  bool computeRightVectors = true,
}) {
  a.ensureNotDisposed();
  _requireSquare('eigF32', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyF32(arena, a, targetLayout: layout);
    final wrPtr = arena<ffi.Float>(n);
    final wiPtr = arena<ffi.Float>(n);
    final vlDummy = arena<ffi.Float>(1);
    final vrPtr = computeRightVectors
        ? arena<ffi.Float>(n * n)
        : arena<ffi.Float>(1);
    final info = lapacke.LAPACKE_sgeev(
      lapackOrder(layout),
      lapackCharN,
      computeRightVectors ? lapackCharV : lapackCharN,
      n,
      aPtr,
      n,
      wrPtr,
      wiPtr,
      vlDummy,
      1,
      vrPtr,
      computeRightVectors ? n : 1,
    );
    _checkInfo('sgeev', info);
    final wr = wrPtr.asTypedList(n);
    final wi = wiPtr.asTypedList(n);
    final eigenvalues = <Complex64>[
      for (var i = 0; i < n; i++) Complex64(wr[i], wi[i]),
    ];
    final rightVectors = computeRightVectors
        ? MatrixC64.fromList(
            n,
            n,
            _unpackRealEigenvectorsF32(vrPtr.asTypedList(n * n), wi, n, layout),
            layout: layout,
          )
        : null;
    return EigResult<Complex64, MatrixC64>(
      eigenvalues: eigenvalues,
      rightEigenvectors: rightVectors,
    );
  });
}

/// Computes complex eigenvalues and optional right eigenvectors (`c64`).
EigResult<Complex64, MatrixC64> eigC64(
  MatrixC64 a, {
  bool computeRightVectors = true,
}) {
  a.ensureNotDisposed();
  _requireSquare('eigC64', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyC64(arena, a, targetLayout: layout);
    final wPtr = arena<lapacke.lapack_complex_float>(n);
    final vlDummy = arena<lapacke.lapack_complex_float>(1);
    final vrPtr = computeRightVectors
        ? arena<lapacke.lapack_complex_float>(n * n)
        : arena<lapacke.lapack_complex_float>(1);
    final info = lapacke.LAPACKE_cgeev(
      lapackOrder(layout),
      lapackCharN,
      computeRightVectors ? lapackCharV : lapackCharN,
      n,
      aPtr,
      n,
      wPtr,
      vlDummy,
      1,
      vrPtr,
      computeRightVectors ? n : 1,
    );
    _checkInfo('cgeev', info);
    final wFlat = wPtr.cast<ffi.Float>().asTypedList(2 * n);
    final eigenvalues = <Complex64>[
      for (var i = 0; i < n; i++) Complex64(wFlat[2 * i], wFlat[2 * i + 1]),
    ];
    final rightVectors = computeRightVectors
        ? MatrixC64.fromList(
            n,
            n,
            vrPtr.cast<ffi.Float>().asTypedList(2 * n * n),
            layout: layout,
          )
        : null;
    return EigResult<Complex64, MatrixC64>(
      eigenvalues: eigenvalues,
      rightEigenvectors: rightVectors,
    );
  });
}

/// Computes complex eigenvalues and optional right eigenvectors (`c128`).
EigResult<Complex128, MatrixC128> eigC128(
  MatrixC128 a, {
  bool computeRightVectors = true,
}) {
  a.ensureNotDisposed();
  _requireSquare('eigC128', a.rows, a.cols);
  final n = a.rows;
  final layout = a.layout;
  return using((arena) {
    final aPtr = compactCopyC128(arena, a, targetLayout: layout);
    final wPtr = arena<lapacke.lapack_complex_double>(n);
    final vlDummy = arena<lapacke.lapack_complex_double>(1);
    final vrPtr = computeRightVectors
        ? arena<lapacke.lapack_complex_double>(n * n)
        : arena<lapacke.lapack_complex_double>(1);
    final info = lapacke.LAPACKE_zgeev(
      lapackOrder(layout),
      lapackCharN,
      computeRightVectors ? lapackCharV : lapackCharN,
      n,
      aPtr,
      n,
      wPtr,
      vlDummy,
      1,
      vrPtr,
      computeRightVectors ? n : 1,
    );
    _checkInfo('zgeev', info);
    final wFlat = wPtr.cast<ffi.Double>().asTypedList(2 * n);
    final eigenvalues = <Complex128>[
      for (var i = 0; i < n; i++) Complex128(wFlat[2 * i], wFlat[2 * i + 1]),
    ];
    final rightVectors = computeRightVectors
        ? MatrixC128.fromList(
            n,
            n,
            vrPtr.cast<ffi.Double>().asTypedList(2 * n * n),
            layout: layout,
          )
        : null;
    return EigResult<Complex128, MatrixC128>(
      eigenvalues: eigenvalues,
      rightEigenvectors: rightVectors,
    );
  });
}

// ===========================================================================
// Linear Least Squares (gelsd)
// ===========================================================================

/// Solves minimum-norm linear least-squares `min ||a * x - b||_2` using SVD
/// divide-and-conquer (`f64`).
LstsqResult<Matrix, Float64List> lstsq(
  Matrix a,
  Matrix b, {
  double rcond = -1.0,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireCompatibleRhs('lstsq', a.rows, b.rows);
  final m = a.rows;
  final n = a.cols;
  final nrhs = b.cols;
  final k = math.min(m, n);
  final bRows = math.max(m, n);
  final layout = a.layout;
  final lda = minLd(m, n, layout);
  final ldb = minLd(bRows, nrhs, layout);
  return using((arena) {
    final aPtr = compactCopyF64(arena, a, targetLayout: layout);
    final bWorkPtr = arena<ffi.Double>(bRows * nrhs);
    final bWorkList = bWorkPtr.asTypedList(bRows * nrhs);
    copyLogicalF64(
      src: b.asTypedList(),
      rows: m,
      cols: nrhs,
      srcLayout: b.layout,
      srcLd: b.leadingDimension,
      dst: bWorkList,
      dstLayout: layout,
      dstLd: ldb,
    );
    final sPtr = arena<ffi.Double>(k);
    final rankPtr = arena<ffi.Int32>(1);
    final info = lapacke.LAPACKE_dgelsd(
      lapackOrder(layout),
      m,
      n,
      nrhs,
      aPtr,
      lda,
      bWorkPtr,
      ldb,
      sPtr,
      rcond,
      rankPtr,
    );
    _checkInfo('dgelsd', info);
    final xData = Float64List(n * nrhs);
    copyLogicalF64(
      src: bWorkList,
      rows: n,
      cols: nrhs,
      srcLayout: layout,
      srcLd: ldb,
      dst: xData,
      dstLayout: layout,
      dstLd: minLd(n, nrhs, layout),
    );
    return LstsqResult<Matrix, Float64List>(
      x: Matrix.fromList(n, nrhs, xData, layout: layout),
      singularValues: Float64List.fromList(sPtr.asTypedList(k)),
      rank: rankPtr.value,
    );
  });
}

/// Solves minimum-norm linear least-squares (`f32`).
LstsqResult<MatrixF32, Float32List> lstsqF32(
  MatrixF32 a,
  MatrixF32 b, {
  double rcond = -1.0,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireCompatibleRhs('lstsqF32', a.rows, b.rows);
  final m = a.rows;
  final n = a.cols;
  final nrhs = b.cols;
  final k = math.min(m, n);
  final bRows = math.max(m, n);
  final layout = a.layout;
  final lda = minLd(m, n, layout);
  final ldb = minLd(bRows, nrhs, layout);
  return using((arena) {
    final aPtr = compactCopyF32(arena, a, targetLayout: layout);
    final bWorkPtr = arena<ffi.Float>(bRows * nrhs);
    final bWorkList = bWorkPtr.asTypedList(bRows * nrhs);
    copyLogicalF32(
      src: b.asTypedList(),
      rows: m,
      cols: nrhs,
      srcLayout: b.layout,
      srcLd: b.leadingDimension,
      dst: bWorkList,
      dstLayout: layout,
      dstLd: ldb,
    );
    final sPtr = arena<ffi.Float>(k);
    final rankPtr = arena<ffi.Int32>(1);
    final info = lapacke.LAPACKE_sgelsd(
      lapackOrder(layout),
      m,
      n,
      nrhs,
      aPtr,
      lda,
      bWorkPtr,
      ldb,
      sPtr,
      rcond,
      rankPtr,
    );
    _checkInfo('sgelsd', info);
    final xData = Float32List(n * nrhs);
    copyLogicalF32(
      src: bWorkList,
      rows: n,
      cols: nrhs,
      srcLayout: layout,
      srcLd: ldb,
      dst: xData,
      dstLayout: layout,
      dstLd: minLd(n, nrhs, layout),
    );
    return LstsqResult<MatrixF32, Float32List>(
      x: MatrixF32.fromList(n, nrhs, xData, layout: layout),
      singularValues: Float32List.fromList(sPtr.asTypedList(k)),
      rank: rankPtr.value,
    );
  });
}

/// Solves minimum-norm linear least-squares (`c64`).
LstsqResult<MatrixC64, Float32List> lstsqC64(
  MatrixC64 a,
  MatrixC64 b, {
  double rcond = -1.0,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireCompatibleRhs('lstsqC64', a.rows, b.rows);
  final m = a.rows;
  final n = a.cols;
  final nrhs = b.cols;
  final k = math.min(m, n);
  final bRows = math.max(m, n);
  final layout = a.layout;
  final lda = minLd(m, n, layout);
  final ldb = minLd(bRows, nrhs, layout);
  return using((arena) {
    final aPtr = compactCopyC64(arena, a, targetLayout: layout);
    final bWorkPtr = arena<lapacke.lapack_complex_float>(bRows * nrhs);
    final bWorkList = bWorkPtr.cast<ffi.Float>().asTypedList(2 * bRows * nrhs);
    copyLogicalF32(
      src: b.asTypedList(),
      rows: m,
      cols: nrhs,
      srcLayout: b.layout,
      srcLd: b.leadingDimension,
      dst: bWorkList,
      dstLayout: layout,
      dstLd: ldb,
      scalarsPerElem: 2,
    );
    final sPtr = arena<ffi.Float>(k);
    final rankPtr = arena<ffi.Int32>(1);
    final info = lapacke.LAPACKE_cgelsd(
      lapackOrder(layout),
      m,
      n,
      nrhs,
      aPtr,
      lda,
      bWorkPtr,
      ldb,
      sPtr,
      rcond,
      rankPtr,
    );
    _checkInfo('cgelsd', info);
    final xData = Float32List(2 * n * nrhs);
    copyLogicalF32(
      src: bWorkList,
      rows: n,
      cols: nrhs,
      srcLayout: layout,
      srcLd: ldb,
      dst: xData,
      dstLayout: layout,
      dstLd: minLd(n, nrhs, layout),
      scalarsPerElem: 2,
    );
    return LstsqResult<MatrixC64, Float32List>(
      x: MatrixC64.fromList(n, nrhs, xData, layout: layout),
      singularValues: Float32List.fromList(sPtr.asTypedList(k)),
      rank: rankPtr.value,
    );
  });
}

/// Solves minimum-norm linear least-squares (`c128`).
LstsqResult<MatrixC128, Float64List> lstsqC128(
  MatrixC128 a,
  MatrixC128 b, {
  double rcond = -1.0,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _requireCompatibleRhs('lstsqC128', a.rows, b.rows);
  final m = a.rows;
  final n = a.cols;
  final nrhs = b.cols;
  final k = math.min(m, n);
  final bRows = math.max(m, n);
  final layout = a.layout;
  final lda = minLd(m, n, layout);
  final ldb = minLd(bRows, nrhs, layout);
  return using((arena) {
    final aPtr = compactCopyC128(arena, a, targetLayout: layout);
    final bWorkPtr = arena<lapacke.lapack_complex_double>(bRows * nrhs);
    final bWorkList = bWorkPtr.cast<ffi.Double>().asTypedList(2 * bRows * nrhs);
    copyLogicalF64(
      src: b.asTypedList(),
      rows: m,
      cols: nrhs,
      srcLayout: b.layout,
      srcLd: b.leadingDimension,
      dst: bWorkList,
      dstLayout: layout,
      dstLd: ldb,
      scalarsPerElem: 2,
    );
    final sPtr = arena<ffi.Double>(k);
    final rankPtr = arena<ffi.Int32>(1);
    final info = lapacke.LAPACKE_zgelsd(
      lapackOrder(layout),
      m,
      n,
      nrhs,
      aPtr,
      lda,
      bWorkPtr,
      ldb,
      sPtr,
      rcond,
      rankPtr,
    );
    _checkInfo('zgelsd', info);
    final xData = Float64List(2 * n * nrhs);
    copyLogicalF64(
      src: bWorkList,
      rows: n,
      cols: nrhs,
      srcLayout: layout,
      srcLd: ldb,
      dst: xData,
      dstLayout: layout,
      dstLd: minLd(n, nrhs, layout),
      scalarsPerElem: 2,
    );
    return LstsqResult<MatrixC128, Float64List>(
      x: MatrixC128.fromList(n, nrhs, xData, layout: layout),
      singularValues: Float64List.fromList(sPtr.asTypedList(k)),
      rank: rankPtr.value,
    );
  });
}
