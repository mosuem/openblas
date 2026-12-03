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
  const m = 4;
  const k = 3;
  const n = 5;

  final a64 = genWellConditionedF64(m, k, 801);
  final b64 = genWellConditionedF64(k, n, 802);
  final c64Init = genWellConditionedF64(m, n, 803);

  final a32 = genWellConditionedF32(m, k, 804);
  final b32 = genWellConditionedF32(k, n, 805);
  final c32Init = genWellConditionedF32(m, n, 806);

  final aC128 = genWellConditionedC128(m, k, 807);
  final bC128T = genWellConditionedC128(n, k, 809);
  final cC128Init = genWellConditionedC128(m, n, 810);

  final aC64 = genWellConditionedC64(m, k, 811);
  final bC64 = genWellConditionedC64(k, n, 812);
  final cC64Init = genWellConditionedC64(m, n, 813);

  final triL64 = genTriangularF64(m, 820, triangle: Triangle.lower);
  final triR64 = genTriangularF64(n, 821, triangle: Triangle.upper);
  final triL32 = genTriangularF32(m, 822, triangle: Triangle.upper);
  final triLC128 = genTriangularC128(m, 823, triangle: Triangle.lower);
  final triRC64 = genTriangularC64(n, 824, triangle: Triangle.upper);

  final bMat64 = genWellConditionedF64(m, n, 825);
  final bMat32 = genWellConditionedF32(m, n, 826);
  final bMatC128 = genWellConditionedC128(m, n, 827);
  final bMatC64 = genWellConditionedC64(m, n, 828);

  final symM64 = genSpdF64(m, 830);
  final symN32 = genSpdF32(n, 831);
  final hemM128 = genHpdC128(m, 832);
  final hemN64 = genHpdC64(n, 833);

  // Symmetric (non-Hermitian) complex matrix for cblas_{c,z}symm.
  final symC128 = Float64List(2 * m * m);
  for (var r = 0; r < m; r++) {
    for (var c = r; c < m; c++) {
      final re = (r == c ? 4.0 : 0.3 * (r + 1)) - 0.1 * c;
      final im = 0.25 * (r - c + 1);
      symC128[(r * m + c) * 2] = re;
      symC128[(r * m + c) * 2 + 1] = im;
      symC128[(c * m + r) * 2] = re;
      symC128[(c * m + r) * 2 + 1] = im;
    }
  }

  final cSq64 = genSpdF64(m, 840);
  final cSq32 = genSpdF32(m, 841);
  final cSqC128 = genHpdC128(m, 842);
  final cSqC64 = genHpdC64(m, 843);

  const alphaR = 1.5;
  const betaR = -0.5;
  const alphaC = [1.25, -0.75];
  const betaC = [0.5, 0.25];

  late final OracleBatchResult oracle;

  setUpAll(() async {
    final batch = OracleClient().batch();

    batch.add({
      'op': 'gemm',
      'dtype': 'f64',
      'layout': 'row',
      'transa': 'N',
      'transb': 'N',
      'm': m,
      'n': n,
      'k': k,
      'alpha': alphaR,
      'a': toJsonDoubles(a64),
      'b': toJsonDoubles(b64),
      'beta': betaR,
      'c': toJsonDoubles(c64Init),
    }, key: 'dgemm');
    batch.add({
      'op': 'gemm',
      'dtype': 'f32',
      'layout': 'row',
      'transa': 'N',
      'transb': 'N',
      'm': m,
      'n': n,
      'k': k,
      'alpha': alphaR,
      'a': toJsonDoubles(a32),
      'b': toJsonDoubles(b32),
      'beta': betaR,
      'c': toJsonDoubles(c32Init),
    }, key: 'sgemm');
    batch.add({
      'op': 'gemm',
      'dtype': 'c128',
      'layout': 'row',
      'transa': 'N',
      'transb': 'C',
      'm': m,
      'n': n,
      'k': k,
      'alpha': alphaC,
      'a': toJsonDoubles(aC128),
      'b': toJsonDoubles(bC128T),
      'beta': betaC,
      'c': toJsonDoubles(cC128Init),
    }, key: 'zgemm_NC');
    batch.add({
      'op': 'gemm',
      'dtype': 'c64',
      'layout': 'row',
      'transa': 'N',
      'transb': 'N',
      'm': m,
      'n': n,
      'k': k,
      'alpha': alphaC,
      'a': toJsonDoubles(aC64),
      'b': toJsonDoubles(bC64),
      'beta': betaC,
      'c': toJsonDoubles(cC64Init),
    }, key: 'cgemm_NN');

    batch.add({
      'op': 'trmm',
      'dtype': 'f64',
      'layout': 'row',
      'side': 'L',
      'uplo': 'L',
      'transa': 'N',
      'diag': 'N',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(triL64),
      'b': toJsonDoubles(bMat64),
    }, key: 'dtrmm_LL');
    batch.add({
      'op': 'trmm',
      'dtype': 'f64',
      'layout': 'row',
      'side': 'R',
      'uplo': 'U',
      'transa': 'T',
      'diag': 'N',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(triR64),
      'b': toJsonDoubles(bMat64),
    }, key: 'dtrmm_RUT');
    batch.add({
      'op': 'trmm',
      'dtype': 'f32',
      'layout': 'row',
      'side': 'L',
      'uplo': 'U',
      'transa': 'N',
      'diag': 'N',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(triL32),
      'b': toJsonDoubles(bMat32),
    }, key: 'strmm_LU');
    batch.add({
      'op': 'trmm',
      'dtype': 'c128',
      'layout': 'row',
      'side': 'L',
      'uplo': 'L',
      'transa': 'C',
      'diag': 'N',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(triLC128),
      'b': toJsonDoubles(bMatC128),
    }, key: 'ztrmm_LLC');
    batch.add({
      'op': 'trmm',
      'dtype': 'c64',
      'layout': 'row',
      'side': 'R',
      'uplo': 'U',
      'transa': 'C',
      'diag': 'N',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(triRC64),
      'b': toJsonDoubles(bMatC64),
    }, key: 'ctrmm_RUC');

    batch.add({
      'op': 'trsm',
      'dtype': 'f64',
      'layout': 'row',
      'side': 'L',
      'uplo': 'L',
      'transa': 'N',
      'diag': 'N',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(triL64),
      'b': toJsonDoubles(bMat64),
    }, key: 'dtrsm_LL');
    batch.add({
      'op': 'trsm',
      'dtype': 'f64',
      'layout': 'row',
      'side': 'R',
      'uplo': 'U',
      'transa': 'N',
      'diag': 'N',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(triR64),
      'b': toJsonDoubles(bMat64),
    }, key: 'dtrsm_RU');
    batch.add({
      'op': 'trsm',
      'dtype': 'f32',
      'layout': 'row',
      'side': 'L',
      'uplo': 'U',
      'transa': 'N',
      'diag': 'N',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(triL32),
      'b': toJsonDoubles(bMat32),
    }, key: 'strsm_LU');
    batch.add({
      'op': 'trsm',
      'dtype': 'c128',
      'layout': 'row',
      'side': 'L',
      'uplo': 'L',
      'transa': 'C',
      'diag': 'N',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(triLC128),
      'b': toJsonDoubles(bMatC128),
    }, key: 'ztrsm_LLC');
    batch.add({
      'op': 'trsm',
      'dtype': 'c64',
      'layout': 'row',
      'side': 'R',
      'uplo': 'U',
      'transa': 'C',
      'diag': 'N',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(triRC64),
      'b': toJsonDoubles(bMatC64),
    }, key: 'ctrsm_RUC');

    batch.add({
      'op': 'syrk',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'L',
      'trans': 'N',
      'n': m,
      'k': k,
      'alpha': alphaR,
      'a': toJsonDoubles(a64),
      'beta': betaR,
      'c': toJsonDoubles(cSq64),
    }, key: 'dsyrk_LN');
    batch.add({
      'op': 'syrk',
      'dtype': 'f32',
      'layout': 'row',
      'uplo': 'U',
      'trans': 'N',
      'n': m,
      'k': k,
      'alpha': alphaR,
      'a': toJsonDoubles(a32),
      'beta': betaR,
      'c': toJsonDoubles(cSq32),
    }, key: 'ssyrk_UN');
    batch.add({
      'op': 'syrk',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'L',
      'trans': 'N',
      'n': m,
      'k': k,
      'alpha': alphaC,
      'a': toJsonDoubles(aC128),
      'beta': betaC,
      'c': toJsonDoubles(cSqC128),
    }, key: 'zsyrk_LN');
    batch.add({
      'op': 'syrk',
      'dtype': 'c64',
      'layout': 'row',
      'uplo': 'U',
      'trans': 'N',
      'n': m,
      'k': k,
      'alpha': alphaC,
      'a': toJsonDoubles(aC64),
      'beta': betaC,
      'c': toJsonDoubles(cSqC64),
    }, key: 'csyrk_UN');

    batch.add({
      'op': 'herk',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'L',
      'trans': 'N',
      'n': m,
      'k': k,
      'alpha': alphaR,
      'a': toJsonDoubles(aC128),
      'beta': betaR,
      'c': toJsonDoubles(cSqC128),
    }, key: 'zherk_LN');
    batch.add({
      'op': 'herk',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'U',
      'trans': 'C',
      'n': k,
      'k': m,
      'alpha': alphaR,
      'a': toJsonDoubles(aC128),
      'beta': betaR,
      'c': toJsonDoubles(genHpdC128(k, 844)),
    }, key: 'zherk_UC');
    batch.add({
      'op': 'herk',
      'dtype': 'c64',
      'layout': 'row',
      'uplo': 'L',
      'trans': 'N',
      'n': m,
      'k': k,
      'alpha': alphaR,
      'a': toJsonDoubles(aC64),
      'beta': betaR,
      'c': toJsonDoubles(cSqC64),
    }, key: 'cherk_LN');

    batch.add({
      'op': 'symm',
      'dtype': 'f64',
      'layout': 'row',
      'side': 'L',
      'uplo': 'U',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(symM64),
      'b': toJsonDoubles(bMat64),
      'beta': betaR,
      'c': toJsonDoubles(c64Init),
    }, key: 'dsymm_LU');
    batch.add({
      'op': 'symm',
      'dtype': 'f32',
      'layout': 'row',
      'side': 'R',
      'uplo': 'L',
      'm': m,
      'n': n,
      'alpha': alphaR,
      'a': toJsonDoubles(symN32),
      'b': toJsonDoubles(bMat32),
      'beta': betaR,
      'c': toJsonDoubles(c32Init),
    }, key: 'ssymm_RL');
    batch.add({
      'op': 'symm',
      'dtype': 'c128',
      'layout': 'row',
      'side': 'L',
      'uplo': 'L',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(symC128),
      'b': toJsonDoubles(bMatC128),
      'beta': betaC,
      'c': toJsonDoubles(cC128Init),
    }, key: 'zsymm_LL');
    batch.add({
      'op': 'hemm',
      'dtype': 'c128',
      'layout': 'row',
      'side': 'L',
      'uplo': 'U',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(hemM128),
      'b': toJsonDoubles(bMatC128),
      'beta': betaC,
      'c': toJsonDoubles(cC128Init),
    }, key: 'zhemm_LU');
    batch.add({
      'op': 'hemm',
      'dtype': 'c64',
      'layout': 'row',
      'side': 'R',
      'uplo': 'L',
      'm': m,
      'n': n,
      'alpha': alphaC,
      'a': toJsonDoubles(hemN64),
      'b': toJsonDoubles(bMatC64),
      'beta': betaC,
      'c': toJsonDoubles(cC64Init),
    }, key: 'chemm_RL');

    oracle = await batch.run();
  });

  group('Tier 1 — BLAS Level 3 [F8]', () {
    test(
      '[F8] gemm real f64 and f32 rectangular with general alpha/beta (raw cblas_dgemm/sgemm and high-level) vs oracle',
      () {
        final exp64 = oracleFloat64List(oracle.byKey('dgemm'), 'c');
        final exp32 = oracleFloat64List(oracle.byKey('sgemm'), 'c');

        using((arena) {
          final c64Ptr = allocF64(arena, c64Init);
          ffi_blas.cblas_dgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            alphaR,
            allocF64(arena, a64),
            k,
            allocF64(arena, b64),
            n,
            betaR,
            c64Ptr,
            n,
          );
          expectCloseList(readF64(c64Ptr, m * n), exp64, tol: tolF64);

          final c32Ptr = allocF32(arena, c32Init);
          ffi_blas.cblas_sgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            alphaR,
            allocF32(arena, a32),
            k,
            allocF32(arena, b32),
            n,
            betaR,
            c32Ptr,
            n,
          );
          expectCloseList(readF32(c32Ptr, m * n), exp32, tol: tolF32);
        });

        final hl64 = gemm(
          Matrix.fromList(m, k, a64),
          Matrix.fromList(k, n, b64),
          alpha: alphaR,
          beta: betaR,
          c: Matrix.fromList(m, n, Float64List.fromList(c64Init)),
        );
        expectCloseList(hl64.toList(), exp64, tol: tolF64);

        final hl32 = gemmF32(
          MatrixF32.fromList(m, k, a32),
          MatrixF32.fromList(k, n, b32),
          alpha: alphaR,
          beta: betaR,
          c: MatrixF32.fromList(m, n, Float32List.fromList(c32Init)),
        );
        expectCloseList(hl32.toList(), exp32, tol: tolF32);
      },
    );

    test(
      '[F8] gemm complex c128 and c64 NoTrans and ConjTrans (raw cblas_zgemm/cgemm and high-level) vs oracle',
      () {
        final exp128 = oracleFloat64List(oracle.byKey('zgemm_NC'), 'c');
        final exp64 = oracleFloat64List(oracle.byKey('cgemm_NN'), 'c');

        using((arena) {
          final c128Ptr = allocC128(arena, cC128Init);
          ffi_blas.cblas_zgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            m,
            n,
            k,
            allocScalarC128(arena, alphaC[0], alphaC[1]),
            allocC128(arena, aC128).cast<Void>(),
            k,
            allocC128(arena, bC128T).cast<Void>(),
            k,
            allocScalarC128(arena, betaC[0], betaC[1]),
            c128Ptr.cast<Void>(),
            n,
          );
          expectCloseComplexList(
            readF64(c128Ptr, 2 * m * n),
            exp128,
            tol: tolC128,
          );

          final c64Ptr = allocC64(arena, cC64Init);
          ffi_blas.cblas_cgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            allocScalarC64(arena, alphaC[0], alphaC[1]),
            allocC64(arena, aC64).cast<Void>(),
            k,
            allocC64(arena, bC64).cast<Void>(),
            n,
            allocScalarC64(arena, betaC[0], betaC[1]),
            c64Ptr.cast<Void>(),
            n,
          );
          expectCloseComplexList(
            readF32(c64Ptr, 2 * m * n),
            exp64,
            tol: tolC64,
          );
        });

        final hl128 = gemmC128(
          MatrixC128.fromList(m, k, aC128),
          MatrixC128.fromList(n, k, bC128T),
          transB: Transpose.conjTrans,
          alpha: Complex128(alphaC[0], alphaC[1]),
          beta: Complex128(betaC[0], betaC[1]),
          c: MatrixC128.fromList(m, n, Float64List.fromList(cC128Init)),
        );
        expectCloseComplexList(hl128.toList(), exp128, tol: tolC128);

        final hl64 = gemmC64(
          MatrixC64.fromList(m, k, aC64),
          MatrixC64.fromList(k, n, bC64),
          alpha: Complex64(alphaC[0], alphaC[1]),
          beta: Complex64(betaC[0], betaC[1]),
          c: MatrixC64.fromList(m, n, Float32List.fromList(cC64Init)),
        );
        expectCloseComplexList(hl64.toList(), exp64, tol: tolC64);
      },
    );

    test(
      '[F8] trmm real f64 and f32 Left/Right Upper/Lower (raw cblas_dtrmm/strmm and high-level) vs oracle',
      () {
        final expLL = oracleFloat64List(oracle.byKey('dtrmm_LL'), 'b');
        final expRUT = oracleFloat64List(oracle.byKey('dtrmm_RUT'), 'b');
        final expLU32 = oracleFloat64List(oracle.byKey('strmm_LU'), 'b');

        using((arena) {
          final bLL = allocF64(arena, bMat64);
          ffi_blas.cblas_dtrmm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            m,
            n,
            alphaR,
            allocF64(arena, triL64),
            m,
            bLL,
            n,
          );
          expectCloseList(readF64(bLL, m * n), expLL, tol: tolF64);

          final bRUT = allocF64(arena, bMat64);
          ffi_blas.cblas_dtrmm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasRight,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            m,
            n,
            alphaR,
            allocF64(arena, triR64),
            n,
            bRUT,
            n,
          );
          expectCloseList(readF64(bRUT, m * n), expRUT, tol: tolF64);

          final b32 = allocF32(arena, bMat32);
          ffi_blas.cblas_strmm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            m,
            n,
            alphaR,
            allocF32(arena, triL32),
            m,
            b32,
            n,
          );
          expectCloseList(readF32(b32, m * n), expLU32, tol: tolF32);
        });

        final bHl = Matrix.fromList(m, n, Float64List.fromList(bMat64));
        trmm(
          Matrix.fromList(m, m, triL64),
          bHl,
          side: Side.left,
          triangle: Triangle.lower,
          alpha: alphaR,
        );
        expectCloseList(bHl.toList(), expLL, tol: tolF64);
      },
    );

    test(
      '[F8] trmm complex c128 and c64 ConjTrans (raw cblas_ztrmm/ctrmm) vs oracle',
      () {
        final exp128 = oracleFloat64List(oracle.byKey('ztrmm_LLC'), 'b');
        final exp64 = oracleFloat64List(oracle.byKey('ctrmm_RUC'), 'b');

        using((arena) {
          final b128 = allocC128(arena, bMatC128);
          ffi_blas.cblas_ztrmm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            m,
            n,
            allocScalarC128(arena, alphaC[0], alphaC[1]),
            allocC128(arena, triLC128).cast<Void>(),
            m,
            b128.cast<Void>(),
            n,
          );
          expectCloseComplexList(
            readF64(b128, 2 * m * n),
            exp128,
            tol: tolC128,
          );

          final b64Ptr = allocC64(arena, bMatC64);
          ffi_blas.cblas_ctrmm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasRight,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            m,
            n,
            allocScalarC64(arena, alphaC[0], alphaC[1]),
            allocC64(arena, triRC64).cast<Void>(),
            n,
            b64Ptr.cast<Void>(),
            n,
          );
          expectCloseComplexList(
            readF32(b64Ptr, 2 * m * n),
            exp64,
            tol: tolC64,
          );
        });
      },
    );

    test(
      '[F8] trsm real f64 and f32 Left/Right solve + A*X==alpha*B check (raw cblas_dtrsm/strsm and high-level) vs oracle',
      () {
        final expLL = oracleFloat64List(oracle.byKey('dtrsm_LL'), 'b');
        final expRU = oracleFloat64List(oracle.byKey('dtrsm_RU'), 'b');
        final expLU32 = oracleFloat64List(oracle.byKey('strsm_LU'), 'b');

        using((arena) {
          final bLL = allocF64(arena, bMat64);
          ffi_blas.cblas_dtrsm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            m,
            n,
            alphaR,
            allocF64(arena, triL64),
            m,
            bLL,
            n,
          );
          final solLL = readF64(bLL, m * n);
          expectCloseList(solLL, expLL, tol: tolF64);
          final scaledB = Float64List.fromList(
            bMat64.map((v) => v * alphaR).toList(),
          );
          expectLinearResidual(triL64, solLL, scaledB, m, n, tol: tolF64);

          final bRU = allocF64(arena, bMat64);
          ffi_blas.cblas_dtrsm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasRight,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            m,
            n,
            alphaR,
            allocF64(arena, triR64),
            n,
            bRU,
            n,
          );
          final solRU = readF64(bRU, m * n);
          expectCloseList(solRU, expRU, tol: tolF64);
          expectCloseList(matMul(solRU, m, n, triR64, n), scaledB, tol: tolF64);

          final b32 = allocF32(arena, bMat32);
          ffi_blas.cblas_strsm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            m,
            n,
            alphaR,
            allocF32(arena, triL32),
            m,
            b32,
            n,
          );
          expectCloseList(readF32(b32, m * n), expLU32, tol: tolF32);
        });

        final bHl = Matrix.fromList(m, n, Float64List.fromList(bMat64));
        trsm(
          Matrix.fromList(m, m, triL64),
          bHl,
          side: Side.left,
          triangle: Triangle.lower,
          alpha: alphaR,
        );
        expectCloseList(bHl.toList(), expLL, tol: tolF64);
      },
    );

    test(
      '[F8] trsm complex c128 and c64 Left/Right ConjTrans (raw cblas_ztrsm/ctrsm) vs oracle',
      () {
        final exp128 = oracleFloat64List(oracle.byKey('ztrsm_LLC'), 'b');
        final exp64 = oracleFloat64List(oracle.byKey('ctrsm_RUC'), 'b');

        using((arena) {
          final b128 = allocC128(arena, bMatC128);
          ffi_blas.cblas_ztrsm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            m,
            n,
            allocScalarC128(arena, alphaC[0], alphaC[1]),
            allocC128(arena, triLC128).cast<Void>(),
            m,
            b128.cast<Void>(),
            n,
          );
          expectCloseComplexList(
            readF64(b128, 2 * m * n),
            exp128,
            tol: tolC128,
          );

          final b64Ptr = allocC64(arena, bMatC64);
          ffi_blas.cblas_ctrsm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasRight,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            m,
            n,
            allocScalarC64(arena, alphaC[0], alphaC[1]),
            allocC64(arena, triRC64).cast<Void>(),
            n,
            b64Ptr.cast<Void>(),
            n,
          );
          expectCloseComplexList(
            readF32(b64Ptr, 2 * m * n),
            exp64,
            tol: tolC64,
          );
        });
      },
    );

    test(
      '[F8] syrk across f32, f64, c64, c128 Upper/Lower NoTrans/Trans (raw and high-level) vs oracle',
      () {
        final exp64 = oracleFloat64List(oracle.byKey('dsyrk_LN'), 'c');
        final exp32 = oracleFloat64List(oracle.byKey('ssyrk_UN'), 'c');
        final exp128 = oracleFloat64List(oracle.byKey('zsyrk_LN'), 'c');
        final expC64 = oracleFloat64List(oracle.byKey('csyrk_UN'), 'c');

        using((arena) {
          final c64Ptr = allocF64(arena, cSq64);
          ffi_blas.cblas_dsyrk(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            k,
            alphaR,
            allocF64(arena, a64),
            k,
            betaR,
            c64Ptr,
            m,
          );
          expectCloseList(readF64(c64Ptr, m * m), exp64, tol: tolF64);

          final c32Ptr = allocF32(arena, cSq32);
          ffi_blas.cblas_ssyrk(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            k,
            alphaR,
            allocF32(arena, a32),
            k,
            betaR,
            c32Ptr,
            m,
          );
          expectCloseList(readF32(c32Ptr, m * m), exp32, tol: tolF32);

          final c128Ptr = allocC128(arena, cSqC128);
          ffi_blas.cblas_zsyrk(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            k,
            allocScalarC128(arena, alphaC[0], alphaC[1]),
            allocC128(arena, aC128).cast<Void>(),
            k,
            allocScalarC128(arena, betaC[0], betaC[1]),
            c128Ptr.cast<Void>(),
            m,
          );
          expectCloseComplexList(
            readF64(c128Ptr, 2 * m * m),
            exp128,
            tol: tolC128,
          );

          final cC64Ptr = allocC64(arena, cSqC64);
          ffi_blas.cblas_csyrk(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            k,
            allocScalarC64(arena, alphaC[0], alphaC[1]),
            allocC64(arena, aC64).cast<Void>(),
            k,
            allocScalarC64(arena, betaC[0], betaC[1]),
            cC64Ptr.cast<Void>(),
            m,
          );
          expectCloseComplexList(
            readF32(cC64Ptr, 2 * m * m),
            expC64,
            tol: tolC64,
          );
        });

        final hlC = syrk(
          Matrix.fromList(m, k, a64),
          triangle: Triangle.lower,
          alpha: alphaR,
          beta: betaR,
          c: Matrix.fromList(m, m, Float64List.fromList(cSq64)),
        );
        expectCloseList(hlC.toList(), exp64, tol: tolF64);
      },
    );

    test(
      '[F8] herk across c64 and c128 with real scalar alpha/beta Upper/Lower NoTrans/ConjTrans vs oracle',
      () {
        final expZLN = oracleFloat64List(oracle.byKey('zherk_LN'), 'c');
        final expZUC = oracleFloat64List(oracle.byKey('zherk_UC'), 'c');
        final expCLN = oracleFloat64List(oracle.byKey('cherk_LN'), 'c');
        final cKC128 = genHpdC128(k, 844);

        using((arena) {
          final cZLN = allocC128(arena, cSqC128);
          ffi_blas.cblas_zherk(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            k,
            alphaR,
            allocC128(arena, aC128).cast<Void>(),
            k,
            betaR,
            cZLN.cast<Void>(),
            m,
          );
          expectCloseComplexList(
            readF64(cZLN, 2 * m * m),
            expZLN,
            tol: tolC128,
          );

          final cZUC = allocC128(arena, cKC128);
          ffi_blas.cblas_zherk(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            k,
            m,
            alphaR,
            allocC128(arena, aC128).cast<Void>(),
            k,
            betaR,
            cZUC.cast<Void>(),
            k,
          );
          expectCloseComplexList(
            readF64(cZUC, 2 * k * k),
            expZUC,
            tol: tolC128,
          );

          final cCLN = allocC64(arena, cSqC64);
          ffi_blas.cblas_cherk(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            k,
            alphaR,
            allocC64(arena, aC64).cast<Void>(),
            k,
            betaR,
            cCLN.cast<Void>(),
            m,
          );
          expectCloseComplexList(readF32(cCLN, 2 * m * m), expCLN, tol: tolC64);
        });

        final hlHerk = herk(
          MatrixC128.fromList(m, k, aC128),
          triangle: Triangle.lower,
          alpha: alphaR,
          beta: betaR,
          c: MatrixC128.fromList(m, m, Float64List.fromList(cSqC128)),
        );
        expectCloseComplexList(hlHerk.toList(), expZLN, tol: tolC128);
      },
    );

    test(
      '[F8] symm (f32, f64, c64, c128) and hemm (c64, c128) Left/Right Upper/Lower vs oracle',
      () {
        final expDsym = oracleFloat64List(oracle.byKey('dsymm_LU'), 'c');
        final expSsym = oracleFloat64List(oracle.byKey('ssymm_RL'), 'c');
        final expZsym = oracleFloat64List(oracle.byKey('zsymm_LL'), 'c');
        final expZhem = oracleFloat64List(oracle.byKey('zhemm_LU'), 'c');
        final expChem = oracleFloat64List(oracle.byKey('chemm_RL'), 'c');

        using((arena) {
          final cD = allocF64(arena, c64Init);
          ffi_blas.cblas_dsymm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            m,
            n,
            alphaR,
            allocF64(arena, symM64),
            m,
            allocF64(arena, bMat64),
            n,
            betaR,
            cD,
            n,
          );
          expectCloseList(readF64(cD, m * n), expDsym, tol: tolF64);

          final cS = allocF32(arena, c32Init);
          ffi_blas.cblas_ssymm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasRight,
            ffi_blas.CBLAS_UPLO.CblasLower,
            m,
            n,
            alphaR,
            allocF32(arena, symN32),
            n,
            allocF32(arena, bMat32),
            n,
            betaR,
            cS,
            n,
          );
          expectCloseList(readF32(cS, m * n), expSsym, tol: tolF32);

          final cZsym = allocC128(arena, cC128Init);
          ffi_blas.cblas_zsymm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasLower,
            m,
            n,
            allocScalarC128(arena, alphaC[0], alphaC[1]),
            allocC128(arena, symC128).cast<Void>(),
            m,
            allocC128(arena, bMatC128).cast<Void>(),
            n,
            allocScalarC128(arena, betaC[0], betaC[1]),
            cZsym.cast<Void>(),
            n,
          );
          expectCloseComplexList(
            readF64(cZsym, 2 * m * n),
            expZsym,
            tol: tolC128,
          );

          final cZhem = allocC128(arena, cC128Init);
          ffi_blas.cblas_zhemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            m,
            n,
            allocScalarC128(arena, alphaC[0], alphaC[1]),
            allocC128(arena, hemM128).cast<Void>(),
            m,
            allocC128(arena, bMatC128).cast<Void>(),
            n,
            allocScalarC128(arena, betaC[0], betaC[1]),
            cZhem.cast<Void>(),
            n,
          );
          expectCloseComplexList(
            readF64(cZhem, 2 * m * n),
            expZhem,
            tol: tolC128,
          );

          final cChem = allocC64(arena, cC64Init);
          ffi_blas.cblas_chemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasRight,
            ffi_blas.CBLAS_UPLO.CblasLower,
            m,
            n,
            allocScalarC64(arena, alphaC[0], alphaC[1]),
            allocC64(arena, hemN64).cast<Void>(),
            n,
            allocC64(arena, bMatC64).cast<Void>(),
            n,
            allocScalarC64(arena, betaC[0], betaC[1]),
            cChem.cast<Void>(),
            n,
          );
          expectCloseComplexList(
            readF32(cChem, 2 * m * n),
            expChem,
            tol: tolC64,
          );
        });

        final hlSymm = symm(
          Matrix.fromList(m, m, symM64),
          Matrix.fromList(m, n, bMat64),
          side: Side.left,
          triangle: Triangle.upper,
          alpha: alphaR,
          beta: betaR,
          c: Matrix.fromList(m, n, Float64List.fromList(c64Init)),
        );
        expectCloseList(hlSymm.toList(), expDsym, tol: tolF64);

        final hlHemm = hemm(
          MatrixC128.fromList(m, m, hemM128),
          MatrixC128.fromList(m, n, bMatC128),
          side: Side.left,
          triangle: Triangle.upper,
          alpha: Complex128(alphaC[0], alphaC[1]),
          beta: Complex128(betaC[0], betaC[1]),
          c: MatrixC128.fromList(m, n, Float64List.fromList(cC128Init)),
        );
        expectCloseComplexList(hlHemm.toList(), expZhem, tol: tolC128);
      },
    );
  });
}
