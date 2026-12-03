@Tags(['tier1'])
library;

import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:openblas_lapacke/ffi.dart' as ffi_blas;
import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

import 'helpers/ffi_helpers.dart';
import 'helpers/matrix_assertions.dart';
import 'helpers/oracle_client.dart';

void main() {
  const m = 5;
  const n = 4;

  final a64Rect = genWellConditionedF64(m, n, 701);
  final a32Rect = genWellConditionedF32(m, n, 702);
  final aC128Rect = genWellConditionedC128(m, n, 703);
  final aC64Rect = genWellConditionedC64(m, n, 704);

  final x64N = genVectorF64(n, 705);
  final y64M = genVectorF64(m, 706);
  final x64M = genVectorF64(m, 707);
  final y64N = genVectorF64(n, 708);

  final x32N = genVectorF32(n, 709);
  final y32M = genVectorF32(m, 710);
  final xC128N = genVectorC128(n, 711);
  final yC128M = genVectorC128(m, 712);
  final xC128M = genVectorC128(m, 713);
  final yC128N = genVectorC128(n, 714);
  final xC64N = genVectorC64(n, 715);
  final yC64M = genVectorC64(m, 716);

  final triU64 = genTriangularF64(n, 720, triangle: Triangle.upper);
  final triL64 = genTriangularF64(n, 721, triangle: Triangle.lower);
  final triU32 = genTriangularF32(n, 722, triangle: Triangle.upper);
  final triUC128 = genTriangularC128(n, 723, triangle: Triangle.upper);
  final triLC64 = genTriangularC64(n, 724, triangle: Triangle.lower);

  final sym64 = genSpdF64(n, 730);
  final sym32 = genSpdF32(n, 731);
  final hem128 = genHpdC128(n, 732);
  final hem64 = genHpdC64(n, 733);

  const alphaR = 1.5;
  const betaR = -0.75;
  const alphaC = [1.25, -0.5];
  const betaC = [-0.5, 0.75];

  late final OracleBatchResult oracle;

  setUpAll(() async {
    final batch = OracleClient().batch();

    batch.add({
      'op': 'gemv',
      'dtype': 'f64',
      'layout': 'row',
      'trans': 'N',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(a64Rect),
      'x': toJsonDoubles(x64N),
      'beta': betaR,
      'y': toJsonDoubles(y64M),
    }, key: 'dgemv_N');
    batch.add({
      'op': 'gemv',
      'dtype': 'f64',
      'layout': 'row',
      'trans': 'T',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(a64Rect),
      'x': toJsonDoubles(x64M),
      'beta': betaR,
      'y': toJsonDoubles(y64N),
    }, key: 'dgemv_T');
    batch.add({
      'op': 'gemv',
      'dtype': 'f32',
      'layout': 'row',
      'trans': 'N',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(a32Rect),
      'x': toJsonDoubles(x32N),
      'beta': betaR,
      'y': toJsonDoubles(y32M),
    }, key: 'sgemv_N');

    batch.add({
      'op': 'gemv',
      'dtype': 'c128',
      'layout': 'row',
      'trans': 'N',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(aC128Rect),
      'x': toJsonDoubles(xC128N),
      'beta': betaC,
      'y': toJsonDoubles(yC128M),
    }, key: 'zgemv_N');
    batch.add({
      'op': 'gemv',
      'dtype': 'c128',
      'layout': 'row',
      'trans': 'T',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(aC128Rect),
      'x': toJsonDoubles(xC128M),
      'beta': betaC,
      'y': toJsonDoubles(yC128N),
    }, key: 'zgemv_T');
    batch.add({
      'op': 'gemv',
      'dtype': 'c128',
      'layout': 'row',
      'trans': 'C',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(aC128Rect),
      'x': toJsonDoubles(xC128M),
      'beta': betaC,
      'y': toJsonDoubles(yC128N),
    }, key: 'zgemv_C');
    batch.add({
      'op': 'gemv',
      'dtype': 'c64',
      'layout': 'row',
      'trans': 'N',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(aC64Rect),
      'x': toJsonDoubles(xC64N),
      'beta': betaC,
      'y': toJsonDoubles(yC64M),
    }, key: 'cgemv_N');

    batch.add({
      'op': 'trmv',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'U',
      'trans': 'N',
      'diag': 'N',
      'n': n,
      'a': toJsonDoubles(triU64),
      'x': toJsonDoubles(x64N),
    }, key: 'dtrmv_U');
    batch.add({
      'op': 'trmv',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'L',
      'trans': 'T',
      'diag': 'N',
      'n': n,
      'a': toJsonDoubles(triL64),
      'x': toJsonDoubles(x64N),
    }, key: 'dtrmv_LT');
    batch.add({
      'op': 'trmv',
      'dtype': 'f32',
      'layout': 'row',
      'uplo': 'U',
      'trans': 'N',
      'diag': 'N',
      'n': n,
      'a': toJsonDoubles(triU32),
      'x': toJsonDoubles(x32N),
    }, key: 'strmv_U');

    batch.add({
      'op': 'trmv',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'U',
      'trans': 'C',
      'diag': 'N',
      'n': n,
      'a': toJsonDoubles(triUC128),
      'x': toJsonDoubles(xC128N),
    }, key: 'ztrmv_UC');
    batch.add({
      'op': 'trmv',
      'dtype': 'c64',
      'layout': 'row',
      'uplo': 'L',
      'trans': 'C',
      'diag': 'N',
      'n': n,
      'a': toJsonDoubles(triLC64),
      'x': toJsonDoubles(xC64N),
    }, key: 'ctrmv_LC');

    batch.add({
      'op': 'trsv',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'U',
      'trans': 'N',
      'diag': 'N',
      'n': n,
      'a': toJsonDoubles(triU64),
      'x': toJsonDoubles(x64N),
    }, key: 'dtrsv_U');
    batch.add({
      'op': 'trsv',
      'dtype': 'f32',
      'layout': 'row',
      'uplo': 'U',
      'trans': 'N',
      'diag': 'N',
      'n': n,
      'a': toJsonDoubles(triU32),
      'x': toJsonDoubles(x32N),
    }, key: 'strsv_U');

    batch.add({
      'op': 'trsv',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'U',
      'trans': 'C',
      'diag': 'N',
      'n': n,
      'a': toJsonDoubles(triUC128),
      'x': toJsonDoubles(xC128N),
    }, key: 'ztrsv_UC');
    batch.add({
      'op': 'trsv',
      'dtype': 'c64',
      'layout': 'row',
      'uplo': 'L',
      'trans': 'N',
      'diag': 'N',
      'n': n,
      'a': toJsonDoubles(triLC64),
      'x': toJsonDoubles(xC64N),
    }, key: 'ctrsv_LN');

    batch.add({
      'op': 'ger',
      'dtype': 'f64',
      'layout': 'row',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'x': toJsonDoubles(y64M),
      'y': toJsonDoubles(x64N),
      'a': toJsonDoubles(a64Rect),
    }, key: 'dger');
    batch.add({
      'op': 'ger',
      'dtype': 'f32',
      'layout': 'row',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'x': toJsonDoubles(y32M),
      'y': toJsonDoubles(x32N),
      'a': toJsonDoubles(a32Rect),
    }, key: 'sger');

    batch.add({
      'op': 'geru',
      'dtype': 'c128',
      'layout': 'row',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'x': toJsonDoubles(yC128M),
      'y': toJsonDoubles(xC128N),
      'a': toJsonDoubles(aC128Rect),
    }, key: 'zgeru');
    batch.add({
      'op': 'gerc',
      'dtype': 'c128',
      'layout': 'row',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'x': toJsonDoubles(yC128M),
      'y': toJsonDoubles(xC128N),
      'a': toJsonDoubles(aC128Rect),
    }, key: 'zgerc');
    batch.add({
      'op': 'geru',
      'dtype': 'c64',
      'layout': 'row',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'x': toJsonDoubles(yC64M),
      'y': toJsonDoubles(xC64N),
      'a': toJsonDoubles(aC64Rect),
    }, key: 'cgeru');
    batch.add({
      'op': 'gerc',
      'dtype': 'c64',
      'layout': 'row',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'x': toJsonDoubles(yC64M),
      'y': toJsonDoubles(xC64N),
      'a': toJsonDoubles(aC64Rect),
    }, key: 'cgerc');

    batch.add({
      'op': 'symv',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'U',
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(sym64),
      'x': toJsonDoubles(x64N),
      'beta': betaR,
      'y': toJsonDoubles(y64N),
    }, key: 'dsymv_U');
    batch.add({
      'op': 'symv',
      'dtype': 'f32',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(sym32),
      'x': toJsonDoubles(x32N),
      'beta': betaR,
      'y': toJsonDoubles(genVectorF32(n, 734)),
    }, key: 'ssymv_L');
    batch.add({
      'op': 'hemv',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'U',
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(hem128),
      'x': toJsonDoubles(xC128N),
      'beta': betaC,
      'y': toJsonDoubles(yC128N),
    }, key: 'zhemv_U');
    batch.add({
      'op': 'hemv',
      'dtype': 'c64',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(hem64),
      'x': toJsonDoubles(xC64N),
      'beta': betaC,
      'y': toJsonDoubles(genVectorC64(n, 735)),
    }, key: 'chemv_L');

    oracle = await batch.run();
  });

  group('Tier 1 — BLAS Level 2 [F7]', () {
    test(
      '[F7] gemv real f64 and f32 NoTrans and Trans (raw cblas_dgemv/sgemv and high-level) vs oracle',
      () {
        final expN = oracleFloat64List(oracle.byKey('dgemv_N'), 'y');
        final expT = oracleFloat64List(oracle.byKey('dgemv_T'), 'y');
        final exp32 = oracleFloat64List(oracle.byKey('sgemv_N'), 'y');

        using((arena) {
          final yPtr = allocF64(arena, y64M);
          ffi_blas.cblas_dgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            alphaR,
            allocF64(arena, a64Rect),
            n,
            allocF64(arena, x64N),
            1,
            betaR,
            yPtr,
            1,
          );
          expectCloseList(readF64(yPtr, m), expN, tol: tolF64);

          final yTPtr = allocF64(arena, y64N);
          ffi_blas.cblas_dgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasTrans,
            m,
            n,
            alphaR,
            allocF64(arena, a64Rect),
            n,
            allocF64(arena, x64M),
            1,
            betaR,
            yTPtr,
            1,
          );
          expectCloseList(readF64(yTPtr, n), expT, tol: tolF64);

          final y32Ptr = allocF32(arena, y32M);
          ffi_blas.cblas_sgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            alphaR,
            allocF32(arena, a32Rect),
            n,
            allocF32(arena, x32N),
            1,
            betaR,
            y32Ptr,
            1,
          );
          expectCloseList(readF32(y32Ptr, m), exp32, tol: tolF32);
        });

        final hlN = gemv(
          Matrix.fromList(m, n, a64Rect),
          x64N,
          alpha: alphaR,
          beta: betaR,
          y: Float64List.fromList(y64M),
        );
        expectCloseList(hlN, expN, tol: tolF64);

        final hl32 = gemvF32(
          MatrixF32.fromList(m, n, a32Rect),
          x32N,
          alpha: alphaR,
          beta: betaR,
          y: Float32List.fromList(y32M),
        );
        expectCloseList(hl32, exp32, tol: tolF32);
      },
    );

    test(
      '[F7] gemv complex c128 and c64 NoTrans, Trans, ConjTrans (raw cblas_zgemv/cgemv and high-level) vs oracle',
      () {
        final expN = oracleFloat64List(oracle.byKey('zgemv_N'), 'y');
        final expT = oracleFloat64List(oracle.byKey('zgemv_T'), 'y');
        final expC = oracleFloat64List(oracle.byKey('zgemv_C'), 'y');
        final expC64 = oracleFloat64List(oracle.byKey('cgemv_N'), 'y');

        using((arena) {
          final aPtr = allocC128(arena, aC128Rect);
          final alphaPtr = allocScalarC128(arena, alphaC[0], alphaC[1]);
          final betaPtr = allocScalarC128(arena, betaC[0], betaC[1]);

          final yN = allocC128(arena, yC128M);
          ffi_blas.cblas_zgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            alphaPtr,
            aPtr.cast<Void>(),
            n,
            allocC128(arena, xC128N).cast<Void>(),
            1,
            betaPtr,
            yN.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF64(yN, 2 * m), expN, tol: tolC128);

          final yT = allocC128(arena, yC128N);
          ffi_blas.cblas_zgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasTrans,
            m,
            n,
            alphaPtr,
            aPtr.cast<Void>(),
            n,
            allocC128(arena, xC128M).cast<Void>(),
            1,
            betaPtr,
            yT.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF64(yT, 2 * n), expT, tol: tolC128);

          final yC = allocC128(arena, yC128N);
          ffi_blas.cblas_zgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            m,
            n,
            alphaPtr,
            aPtr.cast<Void>(),
            n,
            allocC128(arena, xC128M).cast<Void>(),
            1,
            betaPtr,
            yC.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF64(yC, 2 * n), expC, tol: tolC128);

          final y64Ptr = allocC64(arena, yC64M);
          ffi_blas.cblas_cgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            allocScalarC64(arena, alphaC[0], alphaC[1]),
            allocC64(arena, aC64Rect).cast<Void>(),
            n,
            allocC64(arena, xC64N).cast<Void>(),
            1,
            allocScalarC64(arena, betaC[0], betaC[1]),
            y64Ptr.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF32(y64Ptr, 2 * m), expC64, tol: tolC64);
        });

        final hlC128 = gemvC128(
          MatrixC128.fromList(m, n, aC128Rect),
          xC128M,
          trans: Transpose.conjTrans,
          alpha: Complex128(alphaC[0], alphaC[1]),
          beta: Complex128(betaC[0], betaC[1]),
          y: Float64List.fromList(yC128N),
        );
        expectCloseComplexList(hlC128, expC, tol: tolC128);

        final hlC64 = gemvC64(
          MatrixC64.fromList(m, n, aC64Rect),
          xC64N,
          alpha: Complex64(alphaC[0], alphaC[1]),
          beta: Complex64(betaC[0], betaC[1]),
          y: Float32List.fromList(yC64M),
        );
        expectCloseComplexList(hlC64, expC64, tol: tolC64);
      },
    );

    test(
      '[F7] trmv real f64 and f32 Upper/Lower non-unit diagonal (raw cblas_dtrmv/strmv and high-level) vs oracle',
      () {
        final expU = oracleFloat64List(oracle.byKey('dtrmv_U'), 'x');
        final expLT = oracleFloat64List(oracle.byKey('dtrmv_LT'), 'x');
        final expU32 = oracleFloat64List(oracle.byKey('strmv_U'), 'x');

        using((arena) {
          final xU = allocF64(arena, x64N);
          ffi_blas.cblas_dtrmv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            allocF64(arena, triU64),
            n,
            xU,
            1,
          );
          expectCloseList(readF64(xU, n), expU, tol: tolF64);

          final xLT = allocF64(arena, x64N);
          ffi_blas.cblas_dtrmv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            allocF64(arena, triL64),
            n,
            xLT,
            1,
          );
          expectCloseList(readF64(xLT, n), expLT, tol: tolF64);

          final x32 = allocF32(arena, x32N);
          ffi_blas.cblas_strmv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            allocF32(arena, triU32),
            n,
            x32,
            1,
          );
          expectCloseList(readF32(x32, n), expU32, tol: tolF32);
        });

        final xHl = Float64List.fromList(x64N);
        trmv(Matrix.fromList(n, n, triU64), xHl, triangle: Triangle.upper);
        expectCloseList(xHl, expU, tol: tolF64);
      },
    );

    test(
      '[F7] trmv complex c128 and c64 Upper/Lower ConjTrans (raw cblas_ztrmv/ctrmv) vs oracle',
      () {
        final exp128 = oracleFloat64List(oracle.byKey('ztrmv_UC'), 'x');
        final exp64 = oracleFloat64List(oracle.byKey('ctrmv_LC'), 'x');

        using((arena) {
          final x128 = allocC128(arena, xC128N);
          ffi_blas.cblas_ztrmv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            allocC128(arena, triUC128).cast<Void>(),
            n,
            x128.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF64(x128, 2 * n), exp128, tol: tolC128);

          final x64Ptr = allocC64(arena, xC64N);
          ffi_blas.cblas_ctrmv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            allocC64(arena, triLC64).cast<Void>(),
            n,
            x64Ptr.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF32(x64Ptr, 2 * n), exp64, tol: tolC64);
        });
      },
    );

    test(
      '[F7] trsv real f64 and f32 triangular solve + forward residual (raw cblas_dtrsv/strsv and high-level) vs oracle',
      () {
        final exp64 = oracleFloat64List(oracle.byKey('dtrsv_U'), 'x');
        final exp32 = oracleFloat64List(oracle.byKey('strsv_U'), 'x');

        using((arena) {
          final x64Ptr = allocF64(arena, x64N);
          ffi_blas.cblas_dtrsv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            allocF64(arena, triU64),
            n,
            x64Ptr,
            1,
          );
          final sol64 = readF64(x64Ptr, n);
          expectCloseList(sol64, exp64, tol: tolF64);
          expectLinearResidual(triU64, sol64, x64N, n, 1, tol: tolF64);

          final x32Ptr = allocF32(arena, x32N);
          ffi_blas.cblas_strsv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            allocF32(arena, triU32),
            n,
            x32Ptr,
            1,
          );
          final sol32 = readF32(x32Ptr, n);
          expectCloseList(sol32, exp32, tol: tolF32);
          expectLinearResidual(triU32, sol32, x32N, n, 1, tol: tolF32);
        });

        final xHl = Float64List.fromList(x64N);
        trsv(Matrix.fromList(n, n, triU64), xHl, triangle: Triangle.upper);
        expectCloseList(xHl, exp64, tol: tolF64);
      },
    );

    test(
      '[F7] trsv complex c128 and c64 triangular solve (raw cblas_ztrsv/ctrsv) vs oracle',
      () {
        final exp128 = oracleFloat64List(oracle.byKey('ztrsv_UC'), 'x');
        final exp64 = oracleFloat64List(oracle.byKey('ctrsv_LN'), 'x');

        using((arena) {
          final x128 = allocC128(arena, xC128N);
          ffi_blas.cblas_ztrsv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            allocC128(arena, triUC128).cast<Void>(),
            n,
            x128.cast<Void>(),
            1,
          );
          final sol128 = readF64(x128, 2 * n);
          expectCloseComplexList(sol128, exp128, tol: tolC128);
          final triH = conjTranspose(triUC128, n, n, isComplex: true);
          expectLinearResidual(
            triH,
            sol128,
            xC128N,
            n,
            1,
            isComplex: true,
            tol: tolC128,
          );

          final x64Ptr = allocC64(arena, xC64N);
          ffi_blas.cblas_ctrsv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            allocC64(arena, triLC64).cast<Void>(),
            n,
            x64Ptr.cast<Void>(),
            1,
          );
          final sol64 = readF32(x64Ptr, 2 * n);
          expectCloseComplexList(sol64, exp64, tol: tolC64);
          expectLinearResidual(
            triLC64,
            sol64,
            xC64N,
            n,
            1,
            isComplex: true,
            tol: tolC64,
          );
        });
      },
    );

    test(
      '[F7] ger real f64 and f32 rank-1 update (raw cblas_dger/sger and high-level) vs oracle',
      () {
        final exp64 = oracleFloat64List(oracle.byKey('dger'), 'a');
        final exp32 = oracleFloat64List(oracle.byKey('sger'), 'a');

        using((arena) {
          final a64Ptr = allocF64(arena, a64Rect);
          ffi_blas.cblas_dger(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            m,
            n,
            alphaR,
            allocF64(arena, y64M),
            1,
            allocF64(arena, x64N),
            1,
            a64Ptr,
            n,
          );
          expectCloseList(readF64(a64Ptr, m * n), exp64, tol: tolF64);

          final a32Ptr = allocF32(arena, a32Rect);
          ffi_blas.cblas_sger(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            m,
            n,
            alphaR,
            allocF32(arena, y32M),
            1,
            allocF32(arena, x32N),
            1,
            a32Ptr,
            n,
          );
          expectCloseList(readF32(a32Ptr, m * n), exp32, tol: tolF32);
        });

        final aMat = Matrix.fromList(m, n, Float64List.fromList(a64Rect));
        ger(aMat, y64M, x64N, alpha: alphaR);
        expectCloseList(aMat.toList(), exp64, tol: tolF64);
      },
    );

    test(
      '[F7] geru and gerc complex c128 and c64 unconjugated vs conjugated rank-1 update vs oracle',
      () {
        final expZu = oracleFloat64List(oracle.byKey('zgeru'), 'a');
        final expZc = oracleFloat64List(oracle.byKey('zgerc'), 'a');
        final expCu = oracleFloat64List(oracle.byKey('cgeru'), 'a');
        final expCc = oracleFloat64List(oracle.byKey('cgerc'), 'a');

        using((arena) {
          final alpha128 = allocScalarC128(arena, alphaC[0], alphaC[1]);
          final aZu = allocC128(arena, aC128Rect);
          ffi_blas.cblas_zgeru(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            m,
            n,
            alpha128,
            allocC128(arena, yC128M).cast<Void>(),
            1,
            allocC128(arena, xC128N).cast<Void>(),
            1,
            aZu.cast<Void>(),
            n,
          );
          expectCloseComplexList(readF64(aZu, 2 * m * n), expZu, tol: tolC128);

          final aZc = allocC128(arena, aC128Rect);
          ffi_blas.cblas_zgerc(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            m,
            n,
            alpha128,
            allocC128(arena, yC128M).cast<Void>(),
            1,
            allocC128(arena, xC128N).cast<Void>(),
            1,
            aZc.cast<Void>(),
            n,
          );
          expectCloseComplexList(readF64(aZc, 2 * m * n), expZc, tol: tolC128);

          final alpha64 = allocScalarC64(arena, alphaC[0], alphaC[1]);
          final aCu = allocC64(arena, aC64Rect);
          ffi_blas.cblas_cgeru(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            m,
            n,
            alpha64,
            allocC64(arena, yC64M).cast<Void>(),
            1,
            allocC64(arena, xC64N).cast<Void>(),
            1,
            aCu.cast<Void>(),
            n,
          );
          expectCloseComplexList(readF32(aCu, 2 * m * n), expCu, tol: tolC64);

          final aCc = allocC64(arena, aC64Rect);
          ffi_blas.cblas_cgerc(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            m,
            n,
            alpha64,
            allocC64(arena, yC64M).cast<Void>(),
            1,
            allocC64(arena, xC64N).cast<Void>(),
            1,
            aCc.cast<Void>(),
            n,
          );
          expectCloseComplexList(readF32(aCc, 2 * m * n), expCc, tol: tolC64);
        });
      },
    );

    test(
      '[F7] symv (f32, f64) and hemv (c64, c128) Upper and Lower triangles (raw and high-level) vs oracle',
      () {
        final expSym64 = oracleFloat64List(oracle.byKey('dsymv_U'), 'y');
        final expSym32 = oracleFloat64List(oracle.byKey('ssymv_L'), 'y');
        final expHem128 = oracleFloat64List(oracle.byKey('zhemv_U'), 'y');
        final expHem64 = oracleFloat64List(oracle.byKey('chemv_L'), 'y');
        final y32N = genVectorF32(n, 734);
        final yC64N = genVectorC64(n, 735);

        using((arena) {
          final y64Ptr = allocF64(arena, y64N);
          ffi_blas.cblas_dsymv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            n,
            alphaR,
            allocF64(arena, sym64),
            n,
            allocF64(arena, x64N),
            1,
            betaR,
            y64Ptr,
            1,
          );
          expectCloseList(readF64(y64Ptr, n), expSym64, tol: tolF64);

          final y32Ptr = allocF32(arena, y32N);
          ffi_blas.cblas_ssymv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            n,
            alphaR,
            allocF32(arena, sym32),
            n,
            allocF32(arena, x32N),
            1,
            betaR,
            y32Ptr,
            1,
          );
          expectCloseList(readF32(y32Ptr, n), expSym32, tol: tolF32);

          final y128Ptr = allocC128(arena, yC128N);
          ffi_blas.cblas_zhemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            n,
            allocScalarC128(arena, alphaC[0], alphaC[1]),
            allocC128(arena, hem128).cast<Void>(),
            n,
            allocC128(arena, xC128N).cast<Void>(),
            1,
            allocScalarC128(arena, betaC[0], betaC[1]),
            y128Ptr.cast<Void>(),
            1,
          );
          expectCloseComplexList(
            readF64(y128Ptr, 2 * n),
            expHem128,
            tol: tolC128,
          );

          final yC64Ptr = allocC64(arena, yC64N);
          ffi_blas.cblas_chemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            n,
            allocScalarC64(arena, alphaC[0], alphaC[1]),
            allocC64(arena, hem64).cast<Void>(),
            n,
            allocC64(arena, xC64N).cast<Void>(),
            1,
            allocScalarC64(arena, betaC[0], betaC[1]),
            yC64Ptr.cast<Void>(),
            1,
          );
          expectCloseComplexList(
            readF32(yC64Ptr, 2 * n),
            expHem64,
            tol: tolC64,
          );
        });

        final hlSym = symv(
          Matrix.fromList(n, n, sym64),
          x64N,
          triangle: Triangle.upper,
          alpha: alphaR,
          beta: betaR,
          y: Float64List.fromList(y64N),
        );
        expectCloseList(hlSym, expSym64, tol: tolF64);

        final hlHem = hemv(
          MatrixC128.fromList(n, n, hem128),
          xC128N,
          triangle: Triangle.upper,
          alpha: Complex128(alphaC[0], alphaC[1]),
          beta: Complex128(betaC[0], betaC[1]),
          y: Float64List.fromList(yC128N),
        );
        expectCloseComplexList(hlHem, expHem128, tol: tolC128);
      },
    );
  });
}
