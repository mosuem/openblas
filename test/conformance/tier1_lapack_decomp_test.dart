@Tags(['tier1'])
library;

import 'dart:ffi';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:openblas_lapacke/ffi.dart' as ffi_blas;
import 'package:test/test.dart';

import 'helpers/ffi_helpers.dart';
import 'helpers/matrix_assertions.dart';
import 'helpers/oracle_client.dart';

Float64List _extractUpperR(
  List<double> qrPacked,
  int rRows,
  int n, {
  bool isComplex = false,
}) {
  final stride = isComplex ? 2 : 1;
  final out = Float64List(rRows * n * stride);
  for (var r = 0; r < rRows; r++) {
    for (var c = r; c < n; c++) {
      final idx = (r * n + c) * stride;
      out[idx] = qrPacked[idx];
      if (isComplex) out[idx + 1] = qrPacked[idx + 1];
    }
  }
  return out;
}

List<double> _diagAbs(List<double> r, int k, int n, {bool isComplex = false}) {
  final out = <double>[];
  for (var i = 0; i < k; i++) {
    if (!isComplex) {
      out.add(r[i * n + i].abs());
    } else {
      final idx = (i * n + i) * 2;
      out.add(math.sqrt(r[idx] * r[idx] + r[idx + 1] * r[idx + 1]));
    }
  }
  return out;
}

void main() {
  const m = 6;
  const n = 4;
  const sq = 5;
  const nrhs = 2;

  final aRect64 = genWellConditionedF64(m, n, 1001);
  final aRect32 = genWellConditionedF32(m, n, 1002);
  final aRectC128 = genWellConditionedC128(m, n, 1003);
  final aRectC64 = genWellConditionedC64(m, n, 1004);

  final bLs64 = genWellConditionedF64(m, nrhs, 1005);
  final bLs32 = genWellConditionedF32(m, nrhs, 1006);
  final bLsC128 = genWellConditionedC128(m, nrhs, 1007);
  final bLsC64 = genWellConditionedC64(m, nrhs, 1008);

  final sym64 = genSymmetricIndefiniteF64(sq, 1010);
  final sym32 = genSymmetricIndefiniteF32(sq, 1011);
  final hem128 = genHermitianIndefiniteC128(sq, 1012);
  final hem64 = genHermitianIndefiniteC64(sq, 1013);

  final nonSym64 = genNonSymmetricComplexEigsF64(sq, 1014);
  final nonSym32 = genNonSymmetricComplexEigsF32(sq, 1015);
  final genC128 = genWellConditionedC128(sq, sq, 1016);
  final genC64 = genWellConditionedC64(sq, sq, 1017);

  late final OracleBatchResult oracle;

  setUpAll(() async {
    final batch = OracleClient().batch();

    batch.add({
      'op': 'qr',
      'dtype': 'f64',
      'layout': 'row',
      'm': m,
      'n': n,
      'a': toJsonDoubles(aRect64),
      'full': false,
    }, key: 'dqr');
    batch.add({
      'op': 'qr',
      'dtype': 'f32',
      'layout': 'row',
      'm': m,
      'n': n,
      'a': toJsonDoubles(aRect32),
      'full': false,
    }, key: 'sqr');
    batch.add({
      'op': 'qr',
      'dtype': 'c128',
      'layout': 'row',
      'm': m,
      'n': n,
      'a': toJsonDoubles(aRectC128),
      'full': false,
    }, key: 'zqr');
    batch.add({
      'op': 'qr',
      'dtype': 'c64',
      'layout': 'row',
      'm': m,
      'n': n,
      'a': toJsonDoubles(aRectC64),
      'full': false,
    }, key: 'cqr');

    batch.add({
      'op': 'svd',
      'dtype': 'f64',
      'layout': 'row',
      'm': m,
      'n': n,
      'a': toJsonDoubles(aRect64),
      'full_matrices': true,
    }, key: 'dsvd');
    batch.add({
      'op': 'svd',
      'dtype': 'f32',
      'layout': 'row',
      'm': m,
      'n': n,
      'a': toJsonDoubles(aRect32),
      'full_matrices': true,
    }, key: 'ssvd');
    batch.add({
      'op': 'svd',
      'dtype': 'c128',
      'layout': 'row',
      'm': m,
      'n': n,
      'a': toJsonDoubles(aRectC128),
      'full_matrices': true,
    }, key: 'zsvd');
    batch.add({
      'op': 'svd',
      'dtype': 'c64',
      'layout': 'row',
      'm': m,
      'n': n,
      'a': toJsonDoubles(aRectC64),
      'full_matrices': true,
    }, key: 'csvd');

    batch.add({
      'op': 'eigh',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'L',
      'n': sq,
      'a': toJsonDoubles(sym64),
    }, key: 'deigh');
    batch.add({
      'op': 'eigh',
      'dtype': 'f32',
      'layout': 'row',
      'uplo': 'L',
      'n': sq,
      'a': toJsonDoubles(sym32),
    }, key: 'seigh');
    batch.add({
      'op': 'eigh',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'L',
      'n': sq,
      'a': toJsonDoubles(hem128),
    }, key: 'zeigh');
    batch.add({
      'op': 'eigh',
      'dtype': 'c64',
      'layout': 'row',
      'uplo': 'L',
      'n': sq,
      'a': toJsonDoubles(hem64),
    }, key: 'ceigh');

    batch.add({
      'op': 'eig',
      'dtype': 'f64',
      'layout': 'row',
      'n': sq,
      'a': toJsonDoubles(nonSym64),
    }, key: 'deig');
    batch.add({
      'op': 'eig',
      'dtype': 'f32',
      'layout': 'row',
      'n': sq,
      'a': toJsonDoubles(nonSym32),
    }, key: 'seig');
    batch.add({
      'op': 'eig',
      'dtype': 'c128',
      'layout': 'row',
      'n': sq,
      'a': toJsonDoubles(genC128),
    }, key: 'zeig');
    batch.add({
      'op': 'eig',
      'dtype': 'c64',
      'layout': 'row',
      'n': sq,
      'a': toJsonDoubles(genC64),
    }, key: 'ceig');

    batch.add({
      'op': 'gelsd',
      'dtype': 'f64',
      'layout': 'row',
      'm': m,
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(aRect64),
      'b': toJsonDoubles(bLs64),
    }, key: 'dgelsd');
    batch.add({
      'op': 'gelsd',
      'dtype': 'f32',
      'layout': 'row',
      'm': m,
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(aRect32),
      'b': toJsonDoubles(bLs32),
    }, key: 'sgelsd');
    batch.add({
      'op': 'gelsd',
      'dtype': 'c128',
      'layout': 'row',
      'm': m,
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(aRectC128),
      'b': toJsonDoubles(bLsC128),
    }, key: 'zgelsd');
    batch.add({
      'op': 'gelsd',
      'dtype': 'c64',
      'layout': 'row',
      'm': m,
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(aRectC64),
      'b': toJsonDoubles(bLsC64),
    }, key: 'cgelsd');

    oracle = await batch.run();
  });

  group('Tier 1 — LAPACKE QR, SVD, Eigen, Least Squares [F10]', () {
    test(
      '[F10] LAPACKE_dgeqrf+dorgqr and sgeqrf+sorgqr QR vs oracle |diag(R)| + A==QR & Q^T*Q==I',
      () {
        final expD = oracleFloat64List(oracle.byKey('dqr'), 'diag_r_abs');
        final expS = oracleFloat64List(oracle.byKey('sqr'), 'diag_r_abs');

        using((arena) {
          final a64 = allocF64(arena, aRect64);
          final tau64 = arena<Double>(n);
          expect(
            ffi_blas.LAPACKE_dgeqrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              a64,
              n,
              tau64,
            ),
            equals(0),
          );
          final r64 = _extractUpperR(readF64(a64, m * n), n, n);
          expectCloseList(_diagAbs(r64, n, n), expD, tol: tolF64);
          expect(
            ffi_blas.LAPACKE_dorgqr(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              n,
              a64,
              n,
              tau64,
            ),
            equals(0),
          );
          expectQrInvariants(
            aRect64,
            readF64(a64, m * n),
            r64,
            m,
            n,
            full: false,
            tol: tolF64,
          );

          final a32 = allocF32(arena, aRect32);
          final tau32 = arena<Float>(n);
          expect(
            ffi_blas.LAPACKE_sgeqrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              a32,
              n,
              tau32,
            ),
            equals(0),
          );
          final r32 = _extractUpperR(readF32(a32, m * n), n, n);
          expectCloseList(_diagAbs(r32, n, n), expS, tol: tolF32);
          expect(
            ffi_blas.LAPACKE_sorgqr(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              n,
              a32,
              n,
              tau32,
            ),
            equals(0),
          );
          expectQrInvariants(
            aRect32,
            readF32(a32, m * n),
            r32,
            m,
            n,
            full: false,
            tol: tolF32,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_zgeqrf+zungqr and cgeqrf+cungqr complex QR + dgeqrf_work/dorgqr_work/zgeqrf_work/zungqr_work (lwork=-1)',
      () {
        final expZ = oracleFloat64List(oracle.byKey('zqr'), 'diag_r_abs');
        final expC = oracleFloat64List(oracle.byKey('cqr'), 'diag_r_abs');

        using((arena) {
          final aZ = allocLapackC128(arena, aRectC128);
          final tauZ = arena<ffi_blas.lapack_complex_double>(n);
          expect(
            ffi_blas.LAPACKE_zgeqrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              aZ,
              n,
              tauZ,
            ),
            equals(0),
          );
          final rZ = _extractUpperR(
            readLapackC128(aZ, m * n),
            n,
            n,
            isComplex: true,
          );
          expectCloseList(
            _diagAbs(rZ, n, n, isComplex: true),
            expZ,
            tol: tolC128,
          );
          expect(
            ffi_blas.LAPACKE_zungqr(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              n,
              aZ,
              n,
              tauZ,
            ),
            equals(0),
          );
          expectQrInvariants(
            aRectC128,
            readLapackC128(aZ, m * n),
            rZ,
            m,
            n,
            full: false,
            isComplex: true,
            tol: tolC128,
          );

          final aC = allocLapackC64(arena, aRectC64);
          final tauC = arena<ffi_blas.lapack_complex_float>(n);
          expect(
            ffi_blas.LAPACKE_cgeqrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              aC,
              n,
              tauC,
            ),
            equals(0),
          );
          final rC = _extractUpperR(
            readLapackC64(aC, m * n),
            n,
            n,
            isComplex: true,
          );
          expectCloseList(
            _diagAbs(rC, n, n, isComplex: true),
            expC,
            tol: tolC64,
          );
          expect(
            ffi_blas.LAPACKE_cungqr(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              n,
              aC,
              n,
              tauC,
            ),
            equals(0),
          );
          expectQrInvariants(
            aRectC64,
            readLapackC64(aC, m * n),
            rC,
            m,
            n,
            full: false,
            isComplex: true,
            tol: tolC64,
          );

          // dgeqrf_work + dorgqr_work
          final aDw = allocF64(arena, aRect64);
          final tauD = arena<Double>(n);
          final dq = arena<Double>(1);
          expect(
            ffi_blas.LAPACKE_dgeqrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              aDw,
              n,
              tauD,
              dq,
              -1,
            ),
            equals(0),
          );
          final dlw1 = math.max(1, dq.value.ceil());
          expect(
            ffi_blas.LAPACKE_dgeqrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              aDw,
              n,
              tauD,
              arena<Double>(dlw1),
              dlw1,
            ),
            equals(0),
          );
          final rDw = _extractUpperR(readF64(aDw, m * n), n, n);
          expect(
            ffi_blas.LAPACKE_dorgqr_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              n,
              aDw,
              n,
              tauD,
              dq,
              -1,
            ),
            equals(0),
          );
          final dlw2 = math.max(1, dq.value.ceil());
          expect(
            ffi_blas.LAPACKE_dorgqr_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              n,
              aDw,
              n,
              tauD,
              arena<Double>(dlw2),
              dlw2,
            ),
            equals(0),
          );
          expectQrInvariants(
            aRect64,
            readF64(aDw, m * n),
            rDw,
            m,
            n,
            full: false,
            tol: tolF64,
          );

          // zgeqrf_work + zungqr_work
          final aZw = allocLapackC128(arena, aRectC128);
          final tauZw = arena<ffi_blas.lapack_complex_double>(n);
          final zq = arena<ffi_blas.lapack_complex_double>(1);
          expect(
            ffi_blas.LAPACKE_zgeqrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              aZw,
              n,
              tauZw,
              zq,
              -1,
            ),
            equals(0),
          );
          final zlw1 = math.max(1, zq.ref.real.ceil());
          expect(
            ffi_blas.LAPACKE_zgeqrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              aZw,
              n,
              tauZw,
              arena<ffi_blas.lapack_complex_double>(zlw1),
              zlw1,
            ),
            equals(0),
          );
          final rZw = _extractUpperR(
            readLapackC128(aZw, m * n),
            n,
            n,
            isComplex: true,
          );
          expect(
            ffi_blas.LAPACKE_zungqr_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              n,
              aZw,
              n,
              tauZw,
              zq,
              -1,
            ),
            equals(0),
          );
          final zlw2 = math.max(1, zq.ref.real.ceil());
          expect(
            ffi_blas.LAPACKE_zungqr_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              n,
              aZw,
              n,
              tauZw,
              arena<ffi_blas.lapack_complex_double>(zlw2),
              zlw2,
            ),
            equals(0),
          );
          expectQrInvariants(
            aRectC128,
            readLapackC128(aZw, m * n),
            rZw,
            m,
            n,
            full: false,
            isComplex: true,
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_dgesdd and sgesdd full & economy SVD vs oracle s + A==U*S*V^T & orthogonality',
      () {
        final expD = oracleFloat64List(oracle.byKey('dsvd'), 's');
        final expS = oracleFloat64List(oracle.byKey('ssvd'), 's');

        using((arena) {
          // Full dgesdd
          final aFull = allocF64(arena, aRect64);
          final sD = arena<Double>(n);
          final uFull = arena<Double>(m * m);
          final vtFull = arena<Double>(n * n);
          expect(
            ffi_blas.LAPACKE_dgesdd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              m,
              n,
              aFull,
              n,
              sD,
              uFull,
              m,
              vtFull,
              n,
            ),
            equals(0),
          );
          expectCloseList(readF64(sD, n), expD, tol: tolF64);
          expectSvdInvariants(
            aRect64,
            readF64(uFull, m * m),
            readF64(sD, n),
            readF64(vtFull, n * n),
            m,
            n,
            fullMatrices: true,
            tol: tolF64,
          );

          // Economy dgesdd ('S')
          final aEco = allocF64(arena, aRect64);
          final uEco = arena<Double>(m * n);
          final vtEco = arena<Double>(n * n);
          expect(
            ffi_blas.LAPACKE_dgesdd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharS,
              m,
              n,
              aEco,
              n,
              sD,
              uEco,
              n,
              vtEco,
              n,
            ),
            equals(0),
          );
          expectCloseList(readF64(sD, n), expD, tol: tolF64);
          expectSvdInvariants(
            aRect64,
            readF64(uEco, m * n),
            readF64(sD, n),
            readF64(vtEco, n * n),
            m,
            n,
            fullMatrices: false,
            tol: tolF64,
          );

          // Full sgesdd
          final a32 = allocF32(arena, aRect32);
          final s32 = arena<Float>(n);
          final u32 = arena<Float>(m * m);
          final vt32 = arena<Float>(n * n);
          expect(
            ffi_blas.LAPACKE_sgesdd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              m,
              n,
              a32,
              n,
              s32,
              u32,
              m,
              vt32,
              n,
            ),
            equals(0),
          );
          expectCloseList(readF32(s32, n), expS, tol: tolF32);
          expectSvdInvariants(
            aRect32,
            readF32(u32, m * m),
            readF32(s32, n),
            readF32(vt32, n * n),
            m,
            n,
            fullMatrices: true,
            tol: tolF32,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_zgesdd and cgesdd complex SVD + dgesdd_work / zgesdd_work (lwork=-1 query)',
      () {
        final expZ = oracleFloat64List(oracle.byKey('zsvd'), 's');
        final expC = oracleFloat64List(oracle.byKey('csvd'), 's');
        final expD = oracleFloat64List(oracle.byKey('dsvd'), 's');

        using((arena) {
          final aZ = allocLapackC128(arena, aRectC128);
          final sZ = arena<Double>(n);
          final uZ = arena<ffi_blas.lapack_complex_double>(m * m);
          final vtZ = arena<ffi_blas.lapack_complex_double>(n * n);
          expect(
            ffi_blas.LAPACKE_zgesdd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              m,
              n,
              aZ,
              n,
              sZ,
              uZ,
              m,
              vtZ,
              n,
            ),
            equals(0),
          );
          expectCloseList(readF64(sZ, n), expZ, tol: tolC128);
          expectSvdInvariants(
            aRectC128,
            readLapackC128(uZ, m * m),
            readF64(sZ, n),
            readLapackC128(vtZ, n * n),
            m,
            n,
            isComplex: true,
            tol: tolC128,
          );

          final aC = allocLapackC64(arena, aRectC64);
          final sC = arena<Float>(n);
          final uC = arena<ffi_blas.lapack_complex_float>(m * m);
          final vtC = arena<ffi_blas.lapack_complex_float>(n * n);
          expect(
            ffi_blas.LAPACKE_cgesdd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              m,
              n,
              aC,
              n,
              sC,
              uC,
              m,
              vtC,
              n,
            ),
            equals(0),
          );
          expectCloseList(readF32(sC, n), expC, tol: tolC64);
          expectSvdInvariants(
            aRectC64,
            readLapackC64(uC, m * m),
            readF32(sC, n),
            readLapackC64(vtC, n * n),
            m,
            n,
            isComplex: true,
            tol: tolC64,
          );

          // dgesdd_work
          final aDw = allocF64(arena, aRect64);
          final sDw = arena<Double>(n);
          final uDw = arena<Double>(m * m);
          final vtDw = arena<Double>(n * n);
          final iwork = arena<Int32>(8 * n);
          final dQ = arena<Double>(1);
          expect(
            ffi_blas.LAPACKE_dgesdd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              m,
              n,
              aDw,
              n,
              sDw,
              uDw,
              m,
              vtDw,
              n,
              dQ,
              -1,
              iwork,
            ),
            equals(0),
          );
          final dlw = math.max(1, dQ.value.ceil());
          expect(
            ffi_blas.LAPACKE_dgesdd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              m,
              n,
              aDw,
              n,
              sDw,
              uDw,
              m,
              vtDw,
              n,
              arena<Double>(dlw),
              dlw,
              iwork,
            ),
            equals(0),
          );
          expectCloseList(readF64(sDw, n), expD, tol: tolF64);

          // zgesdd_work with exact Netlib rwork formula.
          final aZw = allocLapackC128(arena, aRectC128);
          final sZw = arena<Double>(n);
          final uZw = arena<ffi_blas.lapack_complex_double>(m * m);
          final vtZw = arena<ffi_blas.lapack_complex_double>(n * n);
          final lrwork = math.max<int>(
            1,
            n * math.max<int>(5 * n + 7, 2 * m + 2 * n + 1),
          );
          final rwork = arena<Double>(lrwork);
          final zQ = arena<ffi_blas.lapack_complex_double>(1);
          expect(
            ffi_blas.LAPACKE_zgesdd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              m,
              n,
              aZw,
              n,
              sZw,
              uZw,
              m,
              vtZw,
              n,
              zQ,
              -1,
              rwork,
              iwork,
            ),
            equals(0),
          );
          final zlw = math.max(1, zQ.ref.real.ceil());
          expect(
            ffi_blas.LAPACKE_zgesdd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              m,
              n,
              aZw,
              n,
              sZw,
              uZw,
              m,
              vtZw,
              n,
              arena<ffi_blas.lapack_complex_double>(zlw),
              zlw,
              rwork,
              iwork,
            ),
            equals(0),
          );
          expectCloseList(readF64(sZw, n), expZ, tol: tolC128);
          expectSvdInvariants(
            aRectC128,
            readLapackC128(uZw, m * m),
            readF64(sZw, n),
            readLapackC128(vtZw, n * n),
            m,
            n,
            isComplex: true,
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_dgesvd and sgesvd QR-iteration SVD vs oracle s + reconstruction & orthogonality',
      () {
        final expD = oracleFloat64List(oracle.byKey('dsvd'), 's');
        final expS = oracleFloat64List(oracle.byKey('ssvd'), 's');

        using((arena) {
          final aD = allocF64(arena, aRect64);
          final sD = arena<Double>(n);
          final uD = arena<Double>(m * m);
          final vtD = arena<Double>(n * n);
          final superbD = arena<Double>(math.max(1, n - 1));
          expect(
            ffi_blas.LAPACKE_dgesvd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              lapackCharA,
              m,
              n,
              aD,
              n,
              sD,
              uD,
              m,
              vtD,
              n,
              superbD,
            ),
            equals(0),
          );
          expectCloseList(readF64(sD, n), expD, tol: tolF64);
          expectSvdInvariants(
            aRect64,
            readF64(uD, m * m),
            readF64(sD, n),
            readF64(vtD, n * n),
            m,
            n,
            tol: tolF64,
          );

          final aS = allocF32(arena, aRect32);
          final sS = arena<Float>(n);
          final uS = arena<Float>(m * m);
          final vtS = arena<Float>(n * n);
          final superbS = arena<Float>(math.max(1, n - 1));
          expect(
            ffi_blas.LAPACKE_sgesvd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              lapackCharA,
              m,
              n,
              aS,
              n,
              sS,
              uS,
              m,
              vtS,
              n,
              superbS,
            ),
            equals(0),
          );
          expectCloseList(readF32(sS, n), expS, tol: tolF32);
          expectSvdInvariants(
            aRect32,
            readF32(uS, m * m),
            readF32(sS, n),
            readF32(vtS, n * n),
            m,
            n,
            tol: tolF32,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_zgesvd and cgesvd complex SVD + dgesvd_work / zgesvd_work (lwork=-1 query)',
      () {
        final expZ = oracleFloat64List(oracle.byKey('zsvd'), 's');
        final expC = oracleFloat64List(oracle.byKey('csvd'), 's');
        final expD = oracleFloat64List(oracle.byKey('dsvd'), 's');

        using((arena) {
          final aZ = allocLapackC128(arena, aRectC128);
          final sZ = arena<Double>(n);
          final uZ = arena<ffi_blas.lapack_complex_double>(m * m);
          final vtZ = arena<ffi_blas.lapack_complex_double>(n * n);
          final superbZ = arena<Double>(math.max(1, n - 1));
          expect(
            ffi_blas.LAPACKE_zgesvd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              lapackCharA,
              m,
              n,
              aZ,
              n,
              sZ,
              uZ,
              m,
              vtZ,
              n,
              superbZ,
            ),
            equals(0),
          );
          expectCloseList(readF64(sZ, n), expZ, tol: tolC128);
          expectSvdInvariants(
            aRectC128,
            readLapackC128(uZ, m * m),
            readF64(sZ, n),
            readLapackC128(vtZ, n * n),
            m,
            n,
            isComplex: true,
            tol: tolC128,
          );

          final aC = allocLapackC64(arena, aRectC64);
          final sC = arena<Float>(n);
          final uC = arena<ffi_blas.lapack_complex_float>(m * m);
          final vtC = arena<ffi_blas.lapack_complex_float>(n * n);
          final superbC = arena<Float>(math.max(1, n - 1));
          expect(
            ffi_blas.LAPACKE_cgesvd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              lapackCharA,
              m,
              n,
              aC,
              n,
              sC,
              uC,
              m,
              vtC,
              n,
              superbC,
            ),
            equals(0),
          );
          expectCloseList(readF32(sC, n), expC, tol: tolC64);
          expectSvdInvariants(
            aRectC64,
            readLapackC64(uC, m * m),
            readF32(sC, n),
            readLapackC64(vtC, n * n),
            m,
            n,
            isComplex: true,
            tol: tolC64,
          );

          // dgesvd_work
          final aDw = allocF64(arena, aRect64);
          final sDw = arena<Double>(n);
          final uDw = arena<Double>(m * m);
          final vtDw = arena<Double>(n * n);
          final dQ = arena<Double>(1);
          expect(
            ffi_blas.LAPACKE_dgesvd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              lapackCharA,
              m,
              n,
              aDw,
              n,
              sDw,
              uDw,
              m,
              vtDw,
              n,
              dQ,
              -1,
            ),
            equals(0),
          );
          final dlw = math.max(1, dQ.value.ceil());
          expect(
            ffi_blas.LAPACKE_dgesvd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              lapackCharA,
              m,
              n,
              aDw,
              n,
              sDw,
              uDw,
              m,
              vtDw,
              n,
              arena<Double>(dlw),
              dlw,
            ),
            equals(0),
          );
          expectCloseList(readF64(sDw, n), expD, tol: tolF64);

          // zgesvd_work (rwork len 5 * min(m, n))
          final aZw = allocLapackC128(arena, aRectC128);
          final sZw = arena<Double>(n);
          final uZw = arena<ffi_blas.lapack_complex_double>(m * m);
          final vtZw = arena<ffi_blas.lapack_complex_double>(n * n);
          final rwork = arena<Double>(5 * n);
          final zQ = arena<ffi_blas.lapack_complex_double>(1);
          expect(
            ffi_blas.LAPACKE_zgesvd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              lapackCharA,
              m,
              n,
              aZw,
              n,
              sZw,
              uZw,
              m,
              vtZw,
              n,
              zQ,
              -1,
              rwork,
            ),
            equals(0),
          );
          final zlw = math.max(1, zQ.ref.real.ceil());
          expect(
            ffi_blas.LAPACKE_zgesvd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              lapackCharA,
              m,
              n,
              aZw,
              n,
              sZw,
              uZw,
              m,
              vtZw,
              n,
              arena<ffi_blas.lapack_complex_double>(zlw),
              zlw,
              rwork,
            ),
            equals(0),
          );
          expectCloseList(readF64(sZw, n), expZ, tol: tolC128);
        });
      },
    );

    test(
      '[F10] LAPACKE_dsyevd and ssyevd symmetric eigen (Lower & Upper) vs oracle w + A*V==V*W',
      () {
        final expD = oracleFloat64List(oracle.byKey('deigh'), 'w');
        final expS = oracleFloat64List(oracle.byKey('seigh'), 'w');

        using((arena) {
          for (final uplo in [lapackCharL, lapackCharU]) {
            final aPtr = allocF64(arena, sym64);
            final wPtr = arena<Double>(sq);
            expect(
              ffi_blas.LAPACKE_dsyevd(
                ffi_blas.LAPACK_ROW_MAJOR,
                lapackCharV,
                uplo,
                sq,
                aPtr,
                sq,
                wPtr,
              ),
              equals(0),
            );
            final w = readF64(wPtr, sq);
            expectCloseList(w, expD, tol: tolF64);
            expectSymEigInvariants(
              sym64,
              w,
              readF64(aPtr, sq * sq),
              sq,
              tol: tolF64,
            );
          }

          final a32Ptr = allocF32(arena, sym32);
          final w32Ptr = arena<Float>(sq);
          expect(
            ffi_blas.LAPACKE_ssyevd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharL,
              sq,
              a32Ptr,
              sq,
              w32Ptr,
            ),
            equals(0),
          );
          final w32 = readF32(w32Ptr, sq);
          expectCloseList(w32, expS, tol: tolF32);
          expectSymEigInvariants(
            sym32,
            w32,
            readF32(a32Ptr, sq * sq),
            sq,
            tol: tolF32,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_zheevd and cheevd Hermitian eigen (Lower & Upper) vs oracle w + A*V==V*W',
      () {
        final expZ = oracleFloat64List(oracle.byKey('zeigh'), 'w');
        final expC = oracleFloat64List(oracle.byKey('ceigh'), 'w');

        using((arena) {
          for (final uplo in [lapackCharL, lapackCharU]) {
            final aZ = allocLapackC128(arena, hem128);
            final wZ = arena<Double>(sq);
            expect(
              ffi_blas.LAPACKE_zheevd(
                ffi_blas.LAPACK_ROW_MAJOR,
                lapackCharV,
                uplo,
                sq,
                aZ,
                sq,
                wZ,
              ),
              equals(0),
            );
            final w = readF64(wZ, sq);
            expectCloseList(w, expZ, tol: tolC128);
            expectSymEigInvariants(
              hem128,
              w,
              readLapackC128(aZ, sq * sq),
              sq,
              isComplex: true,
              tol: tolC128,
            );
          }

          final aC = allocLapackC64(arena, hem64);
          final wC = arena<Float>(sq);
          expect(
            ffi_blas.LAPACKE_cheevd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharL,
              sq,
              aC,
              sq,
              wC,
            ),
            equals(0),
          );
          final w32 = readF32(wC, sq);
          expectCloseList(w32, expC, tol: tolC64);
          expectSymEigInvariants(
            hem64,
            w32,
            readLapackC64(aC, sq * sq),
            sq,
            isComplex: true,
            tol: tolC64,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_dsyevd_work and zheevd_work explicit lwork/lrwork/liwork=-1 workspace queries',
      () {
        final expD = oracleFloat64List(oracle.byKey('deigh'), 'w');
        final expZ = oracleFloat64List(oracle.byKey('zeigh'), 'w');

        using((arena) {
          // dsyevd_work
          final aD = allocF64(arena, sym64);
          final wD = arena<Double>(sq);
          final dWq = arena<Double>(1);
          final dIq = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_dsyevd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharL,
              sq,
              aD,
              sq,
              wD,
              dWq,
              -1,
              dIq,
              -1,
            ),
            equals(0),
          );
          final dlw = math.max(1, dWq.value.ceil());
          final dliw = math.max(1, dIq.value);
          expect(
            ffi_blas.LAPACKE_dsyevd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharL,
              sq,
              aD,
              sq,
              wD,
              arena<Double>(dlw),
              dlw,
              arena<Int32>(dliw),
              dliw,
            ),
            equals(0),
          );
          expectCloseList(readF64(wD, sq), expD, tol: tolF64);
          expectSymEigInvariants(
            sym64,
            readF64(wD, sq),
            readF64(aD, sq * sq),
            sq,
            tol: tolF64,
          );

          // zheevd_work
          final aZ = allocLapackC128(arena, hem128);
          final wZ = arena<Double>(sq);
          final zWq = arena<ffi_blas.lapack_complex_double>(1);
          final zRq = arena<Double>(1);
          final zIq = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_zheevd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharU,
              sq,
              aZ,
              sq,
              wZ,
              zWq,
              -1,
              zRq,
              -1,
              zIq,
              -1,
            ),
            equals(0),
          );
          final zlw = math.max(1, zWq.ref.real.ceil());
          final zlrw = math.max(1, zRq.value.ceil());
          final zliw = math.max(1, zIq.value);
          expect(
            ffi_blas.LAPACKE_zheevd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharU,
              sq,
              aZ,
              sq,
              wZ,
              arena<ffi_blas.lapack_complex_double>(zlw),
              zlw,
              arena<Double>(zlrw),
              zlrw,
              arena<Int32>(zliw),
              zliw,
            ),
            equals(0),
          );
          expectCloseList(readF64(wZ, sq), expZ, tol: tolC128);
          expectSymEigInvariants(
            hem128,
            readF64(wZ, sq),
            readLapackC128(aZ, sq * sq),
            sq,
            isComplex: true,
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_dgeev and sgeev real general eigen (real + complex conjugate pairs) vs oracle + A*V==V*Lambda',
      () {
        final expD = oracleFloat64List(oracle.byKey('deig'), 'w_sorted');
        final expS = oracleFloat64List(oracle.byKey('seig'), 'w_sorted');

        using((arena) {
          final aD = allocF64(arena, nonSym64);
          final wrD = arena<Double>(sq);
          final wiD = arena<Double>(sq);
          final vlD = arena<Double>(1);
          final vrD = arena<Double>(sq * sq);
          expect(
            ffi_blas.LAPACKE_dgeev(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              sq,
              aD,
              sq,
              wrD,
              wiD,
              vlD,
              1,
              vrD,
              sq,
            ),
            equals(0),
          );
          final wrList = readF64(wrD, sq);
          final wiList = readF64(wiD, sq);
          final wComplex = Float64List(2 * sq);
          for (var i = 0; i < sq; i++) {
            wComplex[2 * i] = wrList[i];
            wComplex[2 * i + 1] = wiList[i];
          }
          expectComplexEigenvaluesClose(wComplex, expD, tol: tolC128);
          final vrUnpacked = unpackRealGeevEigenvectors(
            readF64(vrD, sq * sq),
            wiList,
            sq,
          );
          expectGeneralEigInvariants(
            nonSym64,
            wComplex,
            vrUnpacked,
            sq,
            isAComplex: false,
            tol: tolC128,
          );

          final aS = allocF32(arena, nonSym32);
          final wrS = arena<Float>(sq);
          final wiS = arena<Float>(sq);
          final vlS = arena<Float>(1);
          final vrS = arena<Float>(sq * sq);
          expect(
            ffi_blas.LAPACKE_sgeev(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              sq,
              aS,
              sq,
              wrS,
              wiS,
              vlS,
              1,
              vrS,
              sq,
            ),
            equals(0),
          );
          final wrSList = readF32(wrS, sq);
          final wiSList = readF32(wiS, sq);
          final wSComplex = Float64List(2 * sq);
          for (var i = 0; i < sq; i++) {
            wSComplex[2 * i] = wrSList[i];
            wSComplex[2 * i + 1] = wiSList[i];
          }
          expectComplexEigenvaluesClose(wSComplex, expS, tol: tolC64);
          final vrSUnpacked = unpackRealGeevEigenvectors(
            readF32(vrS, sq * sq),
            wiSList,
            sq,
          );
          expectGeneralEigInvariants(
            nonSym32,
            wSComplex,
            vrSUnpacked,
            sq,
            isAComplex: false,
            tol: tolC64,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_zgeev and cgeev complex general eigen + dgeev_work / zgeev_work (lwork=-1 query)',
      () {
        final expZ = oracleFloat64List(oracle.byKey('zeig'), 'w_sorted');
        final expC = oracleFloat64List(oracle.byKey('ceig'), 'w_sorted');
        final expD = oracleFloat64List(oracle.byKey('deig'), 'w_sorted');

        using((arena) {
          final aZ = allocLapackC128(arena, genC128);
          final wZ = arena<ffi_blas.lapack_complex_double>(sq);
          final vlZ = arena<ffi_blas.lapack_complex_double>(1);
          final vrZ = arena<ffi_blas.lapack_complex_double>(sq * sq);
          expect(
            ffi_blas.LAPACKE_zgeev(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              sq,
              aZ,
              sq,
              wZ,
              vlZ,
              1,
              vrZ,
              sq,
            ),
            equals(0),
          );
          final wZList = readLapackC128(wZ, sq);
          expectComplexEigenvaluesClose(wZList, expZ, tol: tolC128);
          expectGeneralEigInvariants(
            genC128,
            wZList,
            readLapackC128(vrZ, sq * sq),
            sq,
            isAComplex: true,
            tol: tolC128,
          );

          final aC = allocLapackC64(arena, genC64);
          final wC = arena<ffi_blas.lapack_complex_float>(sq);
          final vlC = arena<ffi_blas.lapack_complex_float>(1);
          final vrC = arena<ffi_blas.lapack_complex_float>(sq * sq);
          expect(
            ffi_blas.LAPACKE_cgeev(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              sq,
              aC,
              sq,
              wC,
              vlC,
              1,
              vrC,
              sq,
            ),
            equals(0),
          );
          final wCList = readLapackC64(wC, sq);
          expectComplexEigenvaluesClose(wCList, expC, tol: tolC64);
          expectGeneralEigInvariants(
            genC64,
            wCList,
            readLapackC64(vrC, sq * sq),
            sq,
            isAComplex: true,
            tol: tolC64,
          );

          // dgeev_work
          final aDw = allocF64(arena, nonSym64);
          final wrDw = arena<Double>(sq);
          final wiDw = arena<Double>(sq);
          final vlDw = arena<Double>(1);
          final vrDw = arena<Double>(sq * sq);
          final dQ = arena<Double>(1);
          expect(
            ffi_blas.LAPACKE_dgeev_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              sq,
              aDw,
              sq,
              wrDw,
              wiDw,
              vlDw,
              1,
              vrDw,
              sq,
              dQ,
              -1,
            ),
            equals(0),
          );
          final dlw = math.max(1, dQ.value.ceil());
          expect(
            ffi_blas.LAPACKE_dgeev_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              sq,
              aDw,
              sq,
              wrDw,
              wiDw,
              vlDw,
              1,
              vrDw,
              sq,
              arena<Double>(dlw),
              dlw,
            ),
            equals(0),
          );
          final wDw = Float64List(2 * sq);
          for (var i = 0; i < sq; i++) {
            wDw[2 * i] = wrDw[i];
            wDw[2 * i + 1] = wiDw[i];
          }
          expectComplexEigenvaluesClose(wDw, expD, tol: tolC128);

          // zgeev_work (rwork len 2 * sq)
          final aZw = allocLapackC128(arena, genC128);
          final wZw = arena<ffi_blas.lapack_complex_double>(sq);
          final rwork = arena<Double>(2 * sq);
          final zQ = arena<ffi_blas.lapack_complex_double>(1);
          expect(
            ffi_blas.LAPACKE_zgeev_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              sq,
              aZw,
              sq,
              wZw,
              vlZ,
              1,
              vrZ,
              sq,
              zQ,
              -1,
              rwork,
            ),
            equals(0),
          );
          final zlw = math.max(1, zQ.ref.real.ceil());
          expect(
            ffi_blas.LAPACKE_zgeev_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              sq,
              aZw,
              sq,
              wZw,
              vlZ,
              1,
              vrZ,
              sq,
              arena<ffi_blas.lapack_complex_double>(zlw),
              zlw,
              rwork,
            ),
            equals(0),
          );
          expectComplexEigenvaluesClose(
            readLapackC128(wZw, sq),
            expZ,
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_dgelsd and sgelsd overdetermined least squares (m>n, multi-RHS) vs oracle + optimality',
      () {
        final expD = oracle.byKey('dgelsd');
        final expS = oracle.byKey('sgelsd');

        using((arena) {
          final aD = allocF64(arena, aRect64);
          final bD = allocF64(arena, bLs64);
          final sD = arena<Double>(n);
          final rankD = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_dgelsd(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              nrhs,
              aD,
              n,
              bD,
              nrhs,
              sD,
              -1.0,
              rankD,
            ),
            equals(0),
          );
          final xD = readF64(bD, n * nrhs);
          expect(rankD.value, equals(oracleInt(expD, 'rank')));
          expectCloseList(xD, oracleFloat64List(expD, 'x'), tol: tolF64);
          expectCloseList(
            readF64(sD, n),
            oracleFloat64List(expD, 's'),
            tol: tolF64,
          );
          expectLstsqOptimality(aRect64, xD, bLs64, m, n, nrhs, tol: tolF64);

          final aS = allocF32(arena, aRect32);
          final bS = allocF32(arena, bLs32);
          final sS = arena<Float>(n);
          final rankS = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_sgelsd(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              nrhs,
              aS,
              n,
              bS,
              nrhs,
              sS,
              -1.0,
              rankS,
            ),
            equals(0),
          );
          final xS = readF32(bS, n * nrhs);
          expect(rankS.value, equals(oracleInt(expS, 'rank')));
          expectCloseList(xS, oracleFloat64List(expS, 'x'), tol: tolF32);
          expectLstsqOptimality(aRect32, xS, bLs32, m, n, nrhs, tol: tolF32);
        });
      },
    );

    test(
      '[F10] LAPACKE_zgelsd and cgelsd complex overdetermined least squares vs oracle + optimality',
      () {
        final expZ = oracle.byKey('zgelsd');
        final expC = oracle.byKey('cgelsd');

        using((arena) {
          final aZ = allocLapackC128(arena, aRectC128);
          final bZ = allocLapackC128(arena, bLsC128);
          final sZ = arena<Double>(n);
          final rankZ = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_zgelsd(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              nrhs,
              aZ,
              n,
              bZ,
              nrhs,
              sZ,
              -1.0,
              rankZ,
            ),
            equals(0),
          );
          final xZ = readLapackC128(bZ, n * nrhs);
          expect(rankZ.value, equals(oracleInt(expZ, 'rank')));
          expectCloseComplexList(
            xZ,
            oracleFloat64List(expZ, 'x'),
            tol: tolC128,
          );
          expectLstsqOptimality(
            aRectC128,
            xZ,
            bLsC128,
            m,
            n,
            nrhs,
            isComplex: true,
            tol: tolC128,
          );

          final aC = allocLapackC64(arena, aRectC64);
          final bC = allocLapackC64(arena, bLsC64);
          final sC = arena<Float>(n);
          final rankC = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_cgelsd(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              nrhs,
              aC,
              n,
              bC,
              nrhs,
              sC,
              -1.0,
              rankC,
            ),
            equals(0),
          );
          final xC = readLapackC64(bC, n * nrhs);
          expect(rankC.value, equals(oracleInt(expC, 'rank')));
          expectCloseComplexList(xC, oracleFloat64List(expC, 'x'), tol: tolC64);
          expectLstsqOptimality(
            aRectC64,
            xC,
            bLsC64,
            m,
            n,
            nrhs,
            isComplex: true,
            tol: tolC64,
          );
        });
      },
    );

    test(
      '[F10] LAPACKE_dgelsd_work and zgelsd_work explicit lwork=-1 workspace queries (work/rwork/iwork)',
      () {
        final expD = oracle.byKey('dgelsd');
        final expZ = oracle.byKey('zgelsd');

        using((arena) {
          // dgelsd_work multi-pointer lwork = -1 query.
          final aD = allocF64(arena, aRect64);
          final bD = allocF64(arena, bLs64);
          final sD = arena<Double>(n);
          final rankD = arena<Int32>(1);
          final dWq = arena<Double>(1);
          final dIq = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_dgelsd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              nrhs,
              aD,
              n,
              bD,
              nrhs,
              sD,
              -1.0,
              rankD,
              dWq,
              -1,
              dIq,
            ),
            equals(0),
          );
          final dlw = math.max(1, dWq.value.ceil());
          final dliw = math.max(1, dIq.value);
          expect(
            ffi_blas.LAPACKE_dgelsd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              nrhs,
              aD,
              n,
              bD,
              nrhs,
              sD,
              -1.0,
              rankD,
              arena<Double>(dlw),
              dlw,
              arena<Int32>(dliw),
            ),
            equals(0),
          );
          expect(rankD.value, equals(oracleInt(expD, 'rank')));
          expectCloseList(
            readF64(bD, n * nrhs),
            oracleFloat64List(expD, 'x'),
            tol: tolF64,
          );

          // zgelsd_work multi-pointer lwork = -1 query.
          final aZ = allocLapackC128(arena, aRectC128);
          final bZ = allocLapackC128(arena, bLsC128);
          final sZ = arena<Double>(n);
          final rankZ = arena<Int32>(1);
          final zWq = arena<ffi_blas.lapack_complex_double>(1);
          final zRq = arena<Double>(1);
          final zIq = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_zgelsd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              nrhs,
              aZ,
              n,
              bZ,
              nrhs,
              sZ,
              -1.0,
              rankZ,
              zWq,
              -1,
              zRq,
              zIq,
            ),
            equals(0),
          );
          final zlw = math.max(1, zWq.ref.real.ceil());
          final zlrw = math.max(1, zRq.value.ceil());
          final zliw = math.max(1, zIq.value);
          expect(
            ffi_blas.LAPACKE_zgelsd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              nrhs,
              aZ,
              n,
              bZ,
              nrhs,
              sZ,
              -1.0,
              rankZ,
              arena<ffi_blas.lapack_complex_double>(zlw),
              zlw,
              arena<Double>(zlrw),
              arena<Int32>(zliw),
            ),
            equals(0),
          );
          expect(rankZ.value, equals(oracleInt(expZ, 'rank')));
          expectCloseComplexList(
            readLapackC128(bZ, n * nrhs),
            oracleFloat64List(expZ, 'x'),
            tol: tolC128,
          );
        });
      },
    );
  });
}
