// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

// Benchmarks the pub.dev packages from google/scientific_dart:
//
// * `pub-openblas-ffi`: raw `cblas_*` / `LAPACKE_*` calls from
//   `package:openblas` 0.1.0 (default `fetch` build mode, which downloads
//   that package's own prebuilt OpenBLAS), running the exact same benchmark
//   code as `ours-ffi` (see `common/lib/src/raw_cases.dart`).
// * `ndarray`: the high-level `package:ndarray` 0.3.1 API (`matmul`, `dot`,
//   `solve`, `cholesky`, `svd`, `eigh`) on native-heap `NDArray`s. Results
//   are disposed inside the timed region, as a well-behaved caller must.
//
// The package is named `openblas` like ours, so it lives in its own runner.

import 'dart:ffi';
import 'dart:typed_data';

import 'package:bench_common/bench_common.dart';
import 'package:bench_common/raw.dart';
import 'package:ffi/ffi.dart';
import 'package:ndarray/ndarray.dart' as np;
import 'package:openblas/openblas.dart' as ob;

const int _rowMajor = 101; // CblasRowMajor == LAPACK_ROW_MAJOR
const int _noTrans = 111; // CblasNoTrans
final int _charA = 'A'.codeUnitAt(0);
final int _charV = 'V'.codeUnitAt(0);
final int _charL = 'L'.codeUnitAt(0);

final class _PubRaw implements RawLapack {
  @override
  void dgemm(int n, Pointer<Double> a, Pointer<Double> b, Pointer<Double> c) =>
      ob.cblas_dgemm(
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
      ob.cblas_sgemm(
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
  ) => ob.cblas_zgemm(
    _rowMajor,
    _noTrans,
    _noTrans,
    n,
    n,
    n,
    alpha,
    a,
    n,
    b,
    n,
    beta,
    c,
    n,
  );

  @override
  void dgemv(int n, Pointer<Double> a, Pointer<Double> x, Pointer<Double> y) =>
      ob.cblas_dgemv(_rowMajor, _noTrans, n, n, 1, a, n, x, 1, 0, y, 1);

  @override
  double ddot(int n, Pointer<Double> x, Pointer<Double> y) =>
      ob.cblas_ddot(n, x, 1, y, 1);

  @override
  int dgesv(int n, Pointer<Double> a, Pointer<Int32> ipiv, Pointer<Double> b) =>
      ob.LAPACKE_dgesv(_rowMajor, n, 1, a, n, ipiv.cast(), b, 1);

  @override
  int dpotrf(int n, Pointer<Double> a) =>
      ob.LAPACKE_dpotrf(_rowMajor, _charL, n, a, n);

  @override
  int dgesdd(
    int n,
    Pointer<Double> a,
    Pointer<Double> s,
    Pointer<Double> u,
    Pointer<Double> vt,
  ) => throw UnsupportedError('openblas 0.1.0 does not bind LAPACKE_dgesdd');

  @override
  int dgesvd(
    int n,
    Pointer<Double> a,
    Pointer<Double> s,
    Pointer<Double> u,
    Pointer<Double> vt,
    Pointer<Double> superb,
  ) => ob.LAPACKE_dgesvd(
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
      ob.LAPACKE_dsyevd(_rowMajor, _charV, _charL, n, a, n, w);
}

np.NDArray<np.Float64> _f64(Float64List data, List<int> shape) {
  final arr = np.NDArray<np.Float64>.create(shape, np.DType.float64);
  _doubles(arr).setAll(0, data);
  return arr;
}

void _requireContiguous(np.NDArray<np.DTypeTag> a) {
  if (!a.isContiguous) throw StateError('expected a C-contiguous result');
}

/// Zero-copy float64 view of a contiguous float64/complex128 array.
Float64List _doubles(np.NDArray<np.DTypeTag> a) {
  _requireContiguous(a);
  final scalars = a.dtype == np.DType.complex128 ? 2 * a.size : a.size;
  return a.pointer.cast<Double>().asTypedList(scalars);
}

/// Zero-copy float32 view of a contiguous float32 array.
Float32List _floats(np.NDArray<np.DTypeTag> a) {
  _requireContiguous(a);
  return a.pointer.cast<Float>().asTypedList(a.size);
}

Float64List _view(np.NDArray<np.DTypeTag> a) => a.dtype == np.DType.float32
    ? Float64List.fromList(_floats(a))
    : _doubles(a);

/// Runs [body] and disposes the previously returned result, so that the
/// timed region includes allocation and release of every result.
final class _Last<T extends Object> {
  _Last(this._release);
  final void Function(T) _release;
  T? value;

  void set(T next) {
    final prev = value;
    value = next;
    if (prev != null) _release(prev);
  }

  void dispose() {
    final v = value;
    if (v != null) _release(v);
    value = null;
  }
}

Prepared? _ndarrayCases(String op, int n, Workloads w) {
  switch (op) {
    case 'dgemm' || 'sgemm':
      final a = Inputs.gemmA(n), b = Inputs.gemmB(n);
      if (op == 'sgemm') {
        final ma = np.NDArray<np.Float32>.create([n, n], np.DType.float32);
        final mb = np.NDArray<np.Float32>.create([n, n], np.DType.float32);
        _floats(ma).setAll(0, a);
        _floats(mb).setAll(0, b);
        final last = _Last<np.NDArray<np.Float32>>((x) => x.dispose());
        return Prepared(
          run: () => last.set(np.matmul(ma, mb)),
          verify: () => checkGemm(n, a, b, _view(last.value!), single: true),
          dispose: () {
            last.dispose();
            ma.dispose();
            mb.dispose();
          },
        );
      }
      final ma = _f64(a, [n, n]), mb = _f64(b, [n, n]);
      final last = _Last<np.NDArray<np.Float64>>((x) => x.dispose());
      return Prepared(
        run: () => last.set(np.matmul(ma, mb)),
        verify: () => checkGemm(n, a, b, _view(last.value!)),
        dispose: () {
          last.dispose();
          ma.dispose();
          mb.dispose();
        },
      );
    case 'zgemm':
      final a = Inputs.zgemmA(n), b = Inputs.zgemmB(n);
      final ma = np.NDArray<np.Complex128>.create([n, n], np.DType.complex128);
      final mb = np.NDArray<np.Complex128>.create([n, n], np.DType.complex128);
      _doubles(ma).setAll(0, a);
      _doubles(mb).setAll(0, b);
      final last = _Last<np.NDArray<np.Complex128>>((x) => x.dispose());
      return Prepared(
        run: () => last.set(np.matmul(ma, mb)),
        verify: () => checkZgemm(n, a, b, _doubles(last.value!)),
        dispose: () {
          last.dispose();
          ma.dispose();
          mb.dispose();
        },
      );
    case 'dgemv':
      final a = Inputs.gemvA(n), x = Inputs.gemvX(n);
      final ma = _f64(a, [n, n]), mx = _f64(x, [n]);
      final last = _Last<np.NDArray<np.Float64>>((x) => x.dispose());
      return Prepared(
        run: () => last.set(np.matmul(ma, mx)),
        verify: () => checkGemv(n, a, x, _view(last.value!)),
        dispose: () {
          last.dispose();
          ma.dispose();
          mx.dispose();
        },
      );
    case 'ddot':
      final x = Inputs.dotX(n), y = Inputs.dotY(n);
      final mx = _f64(x, [n]), my = _f64(y, [n]);
      var d = 0.0;
      return Prepared(
        run: () {
          final r = np.dot(mx, my);
          d = _doubles(r)[0];
          r.dispose();
        },
        verify: () => checkDot(x, y, d),
        dispose: () {
          mx.dispose();
          my.dispose();
        },
      );
    case 'dgesv':
      final a = Inputs.solveA(n), b = Inputs.solveB(n);
      final ma = _f64(a, [n, n]), mb = _f64(b, [n]);
      final last = _Last<np.NDArray<np.Float64>>((x) => x.dispose());
      return Prepared(
        run: () => last.set(np.solve(ma, mb)),
        verify: () => checkSolve(n, a, b, _view(last.value!)),
        dispose: () {
          last.dispose();
          ma.dispose();
          mb.dispose();
        },
      );
    case 'dpotrf':
      final a = Inputs.cholA(n);
      final ma = _f64(a, [n, n]);
      final last = _Last<np.NDArray<np.Float64>>((x) => x.dispose());
      return Prepared(
        run: () => last.set(np.cholesky(ma)),
        verify: () => checkCholesky(n, a, _view(last.value!)),
        dispose: () {
          last.dispose();
          ma.dispose();
        },
      );
    case 'dgesvd': // ndarray's svd() is implemented with LAPACKE_dgesvd.
      final a = Inputs.svdA(n);
      final ma = _f64(a, [n, n]);
      final last =
          _Last<
            ({
              np.NDArray<np.Float64> u,
              np.NDArray<np.Float64> s,
              np.NDArray<np.Float64> vh,
            })
          >((r) {
            r.u.dispose();
            r.s.dispose();
            r.vh.dispose();
          });
      return Prepared(
        run: () => last.set(np.svd(ma)),
        verify: () {
          final r = last.value!;
          return checkSvd(n, a, _view(r.u), _view(r.s), _view(r.vh));
        },
        dispose: () {
          last.dispose();
          ma.dispose();
        },
      );
    case 'dsyevd': // ndarray's eigh() is implemented with LAPACKE_dsyevd.
      final a = Inputs.eighA(n);
      final ma = _f64(a, [n, n]);
      final last =
          _Last<
            ({
              np.NDArray<np.Float64> eigenvalues,
              np.NDArray<np.Float64> eigenvectors,
            })
          >((r) {
            r.eigenvalues.dispose();
            r.eigenvectors.dispose();
          });
      return Prepared(
        run: () => last.set(np.eigh(ma)),
        verify: () {
          final r = last.value!;
          return checkEigh(n, a, _view(r.eigenvalues), _view(r.eigenvectors));
        },
        dispose: () {
          last.dispose();
          ma.dispose();
        },
      );
  }
  return null;
}

void main(List<String> args) {
  final raw = rawCases(_PubRaw());
  runBenchmarks(
    args,
    runner: 'pub',
    impls: {
      'pub-openblas-ffi': (op, n, w) => op == 'dgesdd' ? null : raw(op, n, w),
      'ndarray': _ndarrayCases,
    },
    setThreads: (t) {
      // ndarray forces OpenBLAS to one thread when its first array is
      // created, so touch it first and then apply the requested count.
      np.NDArray<np.Float64>.create([1], np.DType.float64).dispose();
      ob.openblas_set_num_threads(t);
    },
    getThreads: ob.openblas_get_num_threads,
    meta: () => {
      'library': 'package:openblas 0.1.0 + package:ndarray 0.3.1 (pub.dev)',
      'openblas_config': ob.openblas_get_config().cast<Utf8>().toDartString(),
    },
  );
}
