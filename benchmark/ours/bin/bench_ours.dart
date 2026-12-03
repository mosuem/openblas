// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

// Benchmarks this repository's `package:openblas_lapacke`:
//
// * `ours-ffi`: raw `cblas_*` / `LAPACKE_*` calls from
//   `package:openblas_lapacke/ffi.dart` on preallocated native buffers.
// * `ours-api-copy`: the high-level API on Dart-heap matrices
//   (`Matrix.fromList`), which marshals inputs/outputs through native scratch
//   memory on every call.
// * `ours-api-native`: the high-level API on zero-copy native matrices
//   (`Matrix.native`, plus a preallocated native output for gemm).

import 'dart:ffi';
import 'dart:typed_data';

import 'package:bench_common/bench_common.dart';
import 'package:bench_common/raw.dart';
import 'package:ffi/ffi.dart';
import 'package:openblas_lapacke/ffi.dart' as ffi;
import 'package:openblas_lapacke/openblas_lapacke.dart';

const int _rowMajor = 101; // CblasRowMajor == LAPACK_ROW_MAJOR
const int _noTrans = 111; // CblasNoTrans
final int _charA = 'A'.codeUnitAt(0);
final int _charV = 'V'.codeUnitAt(0);
final int _charL = 'L'.codeUnitAt(0);

final class _OursRaw implements RawLapack {
  @override
  void dgemm(int n, Pointer<Double> a, Pointer<Double> b, Pointer<Double> c) =>
      ffi.cblas_dgemm(
        _rowMajor,
        _noTrans,
        _noTrans,
        n,
        n,
        n,
        1,
        a,
        n,
        b,
        n,
        0,
        c,
        n,
      );

  @override
  void sgemm(int n, Pointer<Float> a, Pointer<Float> b, Pointer<Float> c) =>
      ffi.cblas_sgemm(
        _rowMajor,
        _noTrans,
        _noTrans,
        n,
        n,
        n,
        1,
        a,
        n,
        b,
        n,
        0,
        c,
        n,
      );

  @override
  void zgemm(
    int n,
    Pointer<Double> alpha,
    Pointer<Double> a,
    Pointer<Double> b,
    Pointer<Double> beta,
    Pointer<Double> c,
  ) => ffi.cblas_zgemm(
    _rowMajor,
    _noTrans,
    _noTrans,
    n,
    n,
    n,
    alpha.cast(),
    a.cast(),
    n,
    b.cast(),
    n,
    beta.cast(),
    c.cast(),
    n,
  );

  @override
  void dgemv(int n, Pointer<Double> a, Pointer<Double> x, Pointer<Double> y) =>
      ffi.cblas_dgemv(_rowMajor, _noTrans, n, n, 1, a, n, x, 1, 0, y, 1);

  @override
  double ddot(int n, Pointer<Double> x, Pointer<Double> y) =>
      ffi.cblas_ddot(n, x, 1, y, 1);

  @override
  int dgesv(int n, Pointer<Double> a, Pointer<Int32> ipiv, Pointer<Double> b) =>
      ffi.LAPACKE_dgesv(_rowMajor, n, 1, a, n, ipiv, b, 1);

  @override
  int dpotrf(int n, Pointer<Double> a) =>
      ffi.LAPACKE_dpotrf(_rowMajor, _charL, n, a, n);

  @override
  int dgesdd(
    int n,
    Pointer<Double> a,
    Pointer<Double> s,
    Pointer<Double> u,
    Pointer<Double> vt,
  ) => ffi.LAPACKE_dgesdd(_rowMajor, _charA, n, n, a, n, s, u, n, vt, n);

  @override
  int dgesvd(
    int n,
    Pointer<Double> a,
    Pointer<Double> s,
    Pointer<Double> u,
    Pointer<Double> vt,
    Pointer<Double> superb,
  ) => ffi.LAPACKE_dgesvd(
    _rowMajor,
    _charA,
    _charA,
    n,
    n,
    a,
    n,
    s,
    u,
    n,
    vt,
    n,
    superb,
  );

  @override
  int dsyevd(int n, Pointer<Double> a, Pointer<Double> w) =>
      ffi.LAPACKE_dsyevd(_rowMajor, _charV, _charL, n, a, n, w);
}

Matrix _mat(int n, int cols, Float64List data, bool native) => native
    ? Matrix.native(n, cols, initialData: data)
    : Matrix.fromList(n, cols, data);

/// High-level API cases. [native] selects `Matrix.native` storage.
CaseFactory _apiCases({required bool native}) {
  return (String op, int n, Workloads w) {
    switch (op) {
      case 'dgemm':
        final a = Inputs.gemmA(n), b = Inputs.gemmB(n);
        final ma = _mat(n, n, a, native), mb = _mat(n, n, b, native);
        final mc = native ? Matrix.zeros(n, n, native: true) : null;
        late Matrix c;
        return Prepared(
          run: () => c = gemm(ma, mb, c: mc),
          verify: () => checkGemm(n, a, b, c.asTypedList()),
        );
      case 'sgemm':
        final a = Inputs.gemmA(n), b = Inputs.gemmB(n);
        MatrixF32 m(Float64List d) => native
            ? MatrixF32.native(n, n, initialData: toF32(d))
            : MatrixF32.fromList(n, n, toF32(d));
        final ma = m(a), mb = m(b);
        final mc = native ? MatrixF32.zeros(n, n, native: true) : null;
        late MatrixF32 c;
        return Prepared(
          run: () => c = gemmF32(ma, mb, c: mc),
          verify: () => checkGemm(
            n,
            a,
            b,
            Float64List.fromList(c.asTypedList()),
            single: true,
          ),
        );
      case 'zgemm':
        final a = Inputs.zgemmA(n), b = Inputs.zgemmB(n);
        MatrixC128 m(Float64List d) => native
            ? MatrixC128.native(n, n, initialData: d)
            : MatrixC128.fromList(n, n, d);
        final ma = m(a), mb = m(b);
        final mc = native ? MatrixC128.zeros(n, n, native: true) : null;
        late MatrixC128 c;
        return Prepared(
          run: () => c = gemmC128(ma, mb, c: mc),
          verify: () => checkZgemm(n, a, b, c.asTypedList()),
        );
      case 'dgemv':
        final a = Inputs.gemvA(n), x = Inputs.gemvX(n);
        final ma = _mat(n, n, a, native);
        final vx = native ? NativeBufferF64.fromList(x) : null;
        final vy = native ? NativeBufferF64(n) : null;
        final xs = vx?.asTypedList() ?? x;
        final ys = vy?.asTypedList();
        late Float64List y;
        return Prepared(
          run: () => y = gemv(ma, xs, y: ys),
          verify: () => checkGemv(n, a, x, y),
          dispose: () {
            vx?.dispose();
            vy?.dispose();
          },
        );
      case 'ddot':
        final x = Inputs.dotX(n), y = Inputs.dotY(n);
        final vx = native ? NativeBufferF64.fromList(x) : null;
        final vy = native ? NativeBufferF64.fromList(y) : null;
        final xs = vx?.asTypedList() ?? x, ys = vy?.asTypedList() ?? y;
        var d = 0.0;
        return Prepared(
          run: () => d = dot(xs, ys),
          verify: () => checkDot(x, y, d),
          dispose: () {
            vx?.dispose();
            vy?.dispose();
          },
        );
      case 'dgesv':
        final a = Inputs.solveA(n), b = Inputs.solveB(n);
        final ma = _mat(n, n, a, native), mb = _mat(n, 1, b, native);
        late Matrix x;
        return Prepared(
          run: () => x = solve(ma, mb),
          verify: () => checkSolve(n, a, b, x.asTypedList()),
        );
      case 'dpotrf':
        final a = Inputs.cholA(n);
        final ma = _mat(n, n, a, native);
        late Matrix l;
        return Prepared(
          run: () => l = cholesky(ma),
          verify: () => checkCholesky(n, a, l.asTypedList()),
        );
      case 'dgesdd' || 'dgesvd':
        final a = Inputs.svdA(n);
        final ma = _mat(n, n, a, native);
        final dd = op == 'dgesdd';
        late SvdResult<Matrix, Float64List> r;
        return Prepared(
          run: () => r = svd(ma, divideAndConquer: dd),
          verify: () => checkSvd(
            n,
            a,
            r.u.asTypedList(),
            r.singularValues,
            r.vt.asTypedList(),
          ),
        );
      case 'dsyevd':
        final a = Inputs.eighA(n);
        final ma = _mat(n, n, a, native);
        late SymEigResult<Matrix, Float64List> r;
        return Prepared(
          run: () => r = eigh(ma),
          verify: () =>
              checkEigh(n, a, r.eigenvalues, r.eigenvectors!.asTypedList()),
        );
    }
    return null;
  };
}

void main(List<String> args) {
  runBenchmarks(
    args,
    runner: 'ours',
    impls: {
      'ours-ffi': rawCases(_OursRaw()),
      'ours-api-copy': _apiCases(native: false),
      'ours-api-native': _apiCases(native: true),
    },
    setThreads: setNumThreads,
    getThreads: getNumThreads,
    meta: () => {
      'library':
          'package:openblas_lapacke (this repository, buildMode: system)',
      'openblas_config': ffi.openblas_get_config().cast<Utf8>().toDartString(),
      'openblas_corename': ffi
          .openblas_get_corename()
          .cast<Utf8>()
          .toDartString(),
      'num_procs': getNumProcs(),
    },
  );
}
