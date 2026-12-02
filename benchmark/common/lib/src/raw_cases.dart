// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'checks.dart';
import 'inputs.dart';
import 'runner.dart';
import 'workloads.dart';

/// The raw CBLAS/LAPACKE entry points used by the raw-FFI benchmarks. Each
/// runner implements this with direct calls into the bindings of the package
/// under test, so both `openblas` packages execute identical benchmark code.
/// All matrices are row-major and square.
abstract interface class RawLapack {
  /// `C = A * B` via `cblas_dgemm`.
  void dgemm(int n, Pointer<Double> a, Pointer<Double> b, Pointer<Double> c);

  /// `C = A * B` via `cblas_sgemm`.
  void sgemm(int n, Pointer<Float> a, Pointer<Float> b, Pointer<Float> c);

  /// `C = alpha * A * B + beta * C` via `cblas_zgemm` (interleaved complex).
  void zgemm(
    int n,
    Pointer<Double> alpha,
    Pointer<Double> a,
    Pointer<Double> b,
    Pointer<Double> beta,
    Pointer<Double> c,
  );

  /// `y = A * x` via `cblas_dgemv`.
  void dgemv(int n, Pointer<Double> a, Pointer<Double> x, Pointer<Double> y);

  /// `x . y` via `cblas_ddot`.
  double ddot(int n, Pointer<Double> x, Pointer<Double> y);

  /// `LAPACKE_dgesv` with one right-hand side.
  int dgesv(int n, Pointer<Double> a, Pointer<Int32> ipiv, Pointer<Double> b);

  /// `LAPACKE_dpotrf` (lower).
  int dpotrf(int n, Pointer<Double> a);

  /// `LAPACKE_dgesdd` with `jobz = 'A'`.
  int dgesdd(
    int n,
    Pointer<Double> a,
    Pointer<Double> s,
    Pointer<Double> u,
    Pointer<Double> vt,
  );

  /// `LAPACKE_dgesvd` with `jobu = jobvt = 'A'`.
  int dgesvd(
    int n,
    Pointer<Double> a,
    Pointer<Double> s,
    Pointer<Double> u,
    Pointer<Double> vt,
    Pointer<Double> superb,
  );

  /// `LAPACKE_dsyevd` with `jobz = 'V'`, lower.
  int dsyevd(int n, Pointer<Double> a, Pointer<Double> w);
}

/// Native scratch buffers freed together.
final class _Buffers {
  final _ptrs = <Pointer<NativeType>>[];

  Pointer<Double> f64(int count, [Float64List? init]) {
    final p = calloc<Double>(count);
    if (init != null) p.asTypedList(count).setAll(0, init);
    _ptrs.add(p);
    return p;
  }

  Pointer<Float> f32(int count, [Float64List? init]) {
    final p = calloc<Float>(count);
    if (init != null) p.asTypedList(count).setAll(0, init);
    _ptrs.add(p);
    return p;
  }

  Pointer<Int32> i32(int count) {
    final p = calloc<Int32>(count);
    _ptrs.add(p);
    return p;
  }

  void free() {
    for (final p in _ptrs) {
      calloc.free(p);
    }
    _ptrs.clear();
  }
}

void _check(int info, String what) {
  if (info != 0) throw StateError('$what returned info=$info');
}

/// Raw-FFI benchmark cases over [lib]: inputs live in native memory prepared
/// once; destructive LAPACK routines restore their input inside the timed
/// region (as any non-destructive caller must).
CaseFactory rawCases(RawLapack lib) {
  return (String op, int n, Workloads w) {
    final buf = _Buffers();
    final nn = n * n;
    switch (op) {
      case 'dgemm':
        final a = Inputs.gemmA(n), b = Inputs.gemmB(n);
        final pa = buf.f64(nn, a), pb = buf.f64(nn, b), pc = buf.f64(nn);
        return Prepared(
          run: () => lib.dgemm(n, pa, pb, pc),
          verify: () => checkGemm(n, a, b, pc.asTypedList(nn)),
          dispose: buf.free,
        );
      case 'sgemm':
        final a = Inputs.gemmA(n), b = Inputs.gemmB(n);
        final pa = buf.f32(nn, a), pb = buf.f32(nn, b), pc = buf.f32(nn);
        return Prepared(
          run: () => lib.sgemm(n, pa, pb, pc),
          verify: () => checkGemm(
            n,
            a,
            b,
            Float64List.fromList(pc.asTypedList(nn)),
            single: true,
          ),
          dispose: buf.free,
        );
      case 'zgemm':
        final a = Inputs.zgemmA(n), b = Inputs.zgemmB(n);
        final pa = buf.f64(2 * nn, a), pb = buf.f64(2 * nn, b);
        final pc = buf.f64(2 * nn);
        final alpha = buf.f64(2, Float64List.fromList([1, 0]));
        final beta = buf.f64(2);
        return Prepared(
          run: () => lib.zgemm(n, alpha, pa, pb, beta, pc),
          verify: () => checkZgemm(n, a, b, pc.asTypedList(2 * nn)),
          dispose: buf.free,
        );
      case 'dgemv':
        final a = Inputs.gemvA(n), x = Inputs.gemvX(n);
        final pa = buf.f64(nn, a), px = buf.f64(n, x), py = buf.f64(n);
        return Prepared(
          run: () => lib.dgemv(n, pa, px, py),
          verify: () => checkGemv(n, a, x, py.asTypedList(n)),
          dispose: buf.free,
        );
      case 'ddot':
        final x = Inputs.dotX(n), y = Inputs.dotY(n);
        final px = buf.f64(n, x), py = buf.f64(n, y);
        var d = 0.0;
        return Prepared(
          run: () => d = lib.ddot(n, px, py),
          verify: () => checkDot(x, y, d),
          dispose: buf.free,
        );
      case 'dgesv':
        final a = Inputs.solveA(n), b = Inputs.solveB(n);
        final pa = buf.f64(nn, a), pb = buf.f64(n, b);
        final wa = buf.f64(nn), wb = buf.f64(n), ipiv = buf.i32(n);
        final va = wa.asTypedList(nn), vb = wb.asTypedList(n);
        final sa = pa.asTypedList(nn), sb = pb.asTypedList(n);
        return Prepared(
          run: () {
            va.setAll(0, sa);
            vb.setAll(0, sb);
            _check(lib.dgesv(n, wa, ipiv, wb), 'dgesv');
          },
          verify: () => checkSolve(n, a, b, vb),
          dispose: buf.free,
        );
      case 'dpotrf':
        final a = Inputs.cholA(n);
        final pa = buf.f64(nn, a), wa = buf.f64(nn);
        final va = wa.asTypedList(nn), sa = pa.asTypedList(nn);
        return Prepared(
          run: () {
            va.setAll(0, sa);
            _check(lib.dpotrf(n, wa), 'dpotrf');
          },
          verify: () => checkCholesky(n, a, va),
          dispose: buf.free,
        );
      case 'dgesdd' || 'dgesvd':
        final a = Inputs.svdA(n);
        final pa = buf.f64(nn, a), wa = buf.f64(nn);
        final s = buf.f64(n), u = buf.f64(nn), vt = buf.f64(nn);
        final superb = buf.f64(n);
        final va = wa.asTypedList(nn), sa = pa.asTypedList(nn);
        final dd = op == 'dgesdd';
        return Prepared(
          run: () {
            va.setAll(0, sa);
            _check(
              dd
                  ? lib.dgesdd(n, wa, s, u, vt)
                  : lib.dgesvd(n, wa, s, u, vt, superb),
              op,
            );
          },
          verify: () => checkSvd(
            n,
            a,
            u.asTypedList(nn),
            s.asTypedList(n),
            vt.asTypedList(nn),
          ),
          dispose: buf.free,
        );
      case 'dsyevd':
        final a = Inputs.eighA(n);
        final pa = buf.f64(nn, a), wa = buf.f64(nn), ww = buf.f64(n);
        final va = wa.asTypedList(nn), sa = pa.asTypedList(nn);
        return Prepared(
          run: () {
            va.setAll(0, sa);
            _check(lib.dsyevd(n, wa, ww), 'dsyevd');
          },
          verify: () => checkEigh(n, a, ww.asTypedList(n), va),
          dispose: buf.free,
        );
    }
    buf.free();
    return null;
  };
}
