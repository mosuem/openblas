@Tags(['tier1'])
library;

import 'dart:math' as math;

import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

import 'helpers/ffi_helpers.dart';
import 'helpers/matrix_assertions.dart';
import 'helpers/oracle_client.dart';

void main() {
  const n = 5;
  const nrhs = 2;
  const mRect = 6;
  const nRect = 4;

  final a64 = genWellConditionedF64(n, n, 1101);
  final b64 = genWellConditionedF64(n, nrhs, 1102);
  final a32 = genWellConditionedF32(n, n, 1103);
  final b32 = genWellConditionedF32(n, nrhs, 1104);
  final aC128 = genWellConditionedC128(n, n, 1105);
  final bC128 = genWellConditionedC128(n, nrhs, 1106);
  final aC64 = genWellConditionedC64(n, n, 1107);
  final bC64 = genWellConditionedC64(n, nrhs, 1108);

  final spd64 = genSpdF64(n, 1110);
  final spd32 = genSpdF32(n, 1111);
  final hpd128 = genHpdC128(n, 1112);
  final hpd64 = genHpdC64(n, 1113);

  final rect64 = genWellConditionedF64(mRect, nRect, 1120);
  final rect32 = genWellConditionedF32(mRect, nRect, 1121);
  final rectC128 = genWellConditionedC128(mRect, nRect, 1122);
  final rectC64 = genWellConditionedC64(mRect, nRect, 1123);
  final rhsRect64 = genWellConditionedF64(mRect, nrhs, 1124);
  final rhsRect32 = genWellConditionedF32(mRect, nrhs, 1125);
  final rhsRectC128 = genWellConditionedC128(mRect, nrhs, 1126);
  final rhsRectC64 = genWellConditionedC64(mRect, nrhs, 1127);

  final nonSym64 = genNonSymmetricComplexEigsF64(n, 1130);
  final nonSym32 = genNonSymmetricComplexEigsF32(n, 1131);

  late final OracleBatchResult oracle;

  setUpAll(() async {
    final batch = OracleClient().batch();

    batch.add({
      'op': 'gemm',
      'dtype': 'f64',
      'layout': 'row',
      'transa': 'N',
      'transb': 'N',
      'm': n,
      'n': nrhs,
      'k': n,
      'alpha': 1.0,
      'a': toJsonDoubles(a64),
      'b': toJsonDoubles(b64),
      'beta': 0.0,
      'c': List<double>.filled(n * nrhs, 0.0),
    }, key: 'gemm64');
    batch.add({
      'op': 'gemm',
      'dtype': 'f32',
      'layout': 'row',
      'transa': 'N',
      'transb': 'N',
      'm': n,
      'n': nrhs,
      'k': n,
      'alpha': 1.0,
      'a': toJsonDoubles(a32),
      'b': toJsonDoubles(b32),
      'beta': 0.0,
      'c': List<double>.filled(n * nrhs, 0.0),
    }, key: 'gemm32');
    batch.add({
      'op': 'gemm',
      'dtype': 'c128',
      'layout': 'row',
      'transa': 'N',
      'transb': 'N',
      'm': n,
      'n': nrhs,
      'k': n,
      'alpha': [1.0, 0.0],
      'a': toJsonDoubles(aC128),
      'b': toJsonDoubles(bC128),
      'beta': [0.0, 0.0],
      'c': List<double>.filled(2 * n * nrhs, 0.0),
    }, key: 'gemmC128');
    batch.add({
      'op': 'gemm',
      'dtype': 'c64',
      'layout': 'row',
      'transa': 'N',
      'transb': 'N',
      'm': n,
      'n': nrhs,
      'k': n,
      'alpha': [1.0, 0.0],
      'a': toJsonDoubles(aC64),
      'b': toJsonDoubles(bC64),
      'beta': [0.0, 0.0],
      'c': List<double>.filled(2 * n * nrhs, 0.0),
    }, key: 'gemmC64');

    batch.add({
      'op': 'gesv',
      'dtype': 'f64',
      'layout': 'row',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(a64),
      'b': toJsonDoubles(b64),
    }, key: 'solve64');
    batch.add({
      'op': 'gesv',
      'dtype': 'f32',
      'layout': 'row',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(a32),
      'b': toJsonDoubles(b32),
    }, key: 'solve32');
    batch.add({
      'op': 'gesv',
      'dtype': 'c128',
      'layout': 'row',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(aC128),
      'b': toJsonDoubles(bC128),
    }, key: 'solveC128');
    batch.add({
      'op': 'gesv',
      'dtype': 'c64',
      'layout': 'row',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(aC64),
      'b': toJsonDoubles(bC64),
    }, key: 'solveC64');

    batch.add({
      'op': 'getri',
      'dtype': 'f64',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(a64),
    }, key: 'inv64');
    batch.add({
      'op': 'getri',
      'dtype': 'f32',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(a32),
    }, key: 'inv32');
    batch.add({
      'op': 'getri',
      'dtype': 'c128',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(aC128),
    }, key: 'invC128');
    batch.add({
      'op': 'getri',
      'dtype': 'c64',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(aC64),
    }, key: 'invC64');

    batch.add({
      'op': 'potrf',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'a': toJsonDoubles(spd64),
    }, key: 'chol64L');
    batch.add({
      'op': 'potrf',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'U',
      'n': n,
      'a': toJsonDoubles(spd64),
    }, key: 'chol64U');
    batch.add({
      'op': 'potrs',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(spd64),
      'b': toJsonDoubles(b64),
    }, key: 'cholSolve64');
    batch.add({
      'op': 'potrs',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'U',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(hpd128),
      'b': toJsonDoubles(bC128),
    }, key: 'cholSolveC128');

    batch.add({
      'op': 'svd',
      'dtype': 'f64',
      'layout': 'row',
      'm': mRect,
      'n': nRect,
      'a': toJsonDoubles(rect64),
    }, key: 'svd64');
    batch.add({
      'op': 'svd',
      'dtype': 'f32',
      'layout': 'row',
      'm': mRect,
      'n': nRect,
      'a': toJsonDoubles(rect32),
    }, key: 'svd32');
    batch.add({
      'op': 'svd',
      'dtype': 'c128',
      'layout': 'row',
      'm': mRect,
      'n': nRect,
      'a': toJsonDoubles(rectC128),
    }, key: 'svdC128');
    batch.add({
      'op': 'svd',
      'dtype': 'c64',
      'layout': 'row',
      'm': mRect,
      'n': nRect,
      'a': toJsonDoubles(rectC64),
    }, key: 'svdC64');

    batch.add({
      'op': 'eigh',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'a': toJsonDoubles(spd64),
    }, key: 'eigh64');
    batch.add({
      'op': 'eigh',
      'dtype': 'f32',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'a': toJsonDoubles(spd32),
    }, key: 'eigh32');
    batch.add({
      'op': 'eigh',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'a': toJsonDoubles(hpd128),
    }, key: 'eighC128');
    batch.add({
      'op': 'eigh',
      'dtype': 'c64',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'a': toJsonDoubles(hpd64),
    }, key: 'eighC64');

    batch.add({
      'op': 'eig',
      'dtype': 'f64',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(nonSym64),
    }, key: 'eig64');
    batch.add({
      'op': 'eig',
      'dtype': 'f32',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(nonSym32),
    }, key: 'eig32');
    batch.add({
      'op': 'eig',
      'dtype': 'c128',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(aC128),
    }, key: 'eigC128');
    batch.add({
      'op': 'eig',
      'dtype': 'c64',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(aC64),
    }, key: 'eigC64');

    batch.add({
      'op': 'gelsd',
      'dtype': 'f64',
      'layout': 'row',
      'm': mRect,
      'n': nRect,
      'nrhs': nrhs,
      'a': toJsonDoubles(rect64),
      'b': toJsonDoubles(rhsRect64),
    }, key: 'lstsq64');
    batch.add({
      'op': 'gelsd',
      'dtype': 'f32',
      'layout': 'row',
      'm': mRect,
      'n': nRect,
      'nrhs': nrhs,
      'a': toJsonDoubles(rect32),
      'b': toJsonDoubles(rhsRect32),
    }, key: 'lstsq32');
    batch.add({
      'op': 'gelsd',
      'dtype': 'c128',
      'layout': 'row',
      'm': mRect,
      'n': nRect,
      'nrhs': nrhs,
      'a': toJsonDoubles(rectC128),
      'b': toJsonDoubles(rhsRectC128),
    }, key: 'lstsqC128');
    batch.add({
      'op': 'gelsd',
      'dtype': 'c64',
      'layout': 'row',
      'm': mRect,
      'n': nRect,
      'nrhs': nrhs,
      'a': toJsonDoubles(rectC64),
      'b': toJsonDoubles(rhsRectC64),
    }, key: 'lstsqC64');

    oracle = await batch.run();
  });

  group('Tier 1 — High-Level Matrix & Driver API [F11]', () {
    test(
      '[F11] Matrix, MatrixF32, MatrixC64, MatrixC128 constructors (fromList, native, zeros, identity, copy)',
      () {
        final z64 = Matrix.zeros(3, 4);
        expect(z64.rows, equals(3));
        expect(z64.cols, equals(4));
        expect(z64.leadingDimension, equals(4));
        expect(z64.layout, equals(MatrixLayout.rowMajor));
        expect(z64.toList(), everyElement(equals(0.0)));

        final id64 = Matrix.identity(4, layout: MatrixLayout.colMajor);
        expect(id64.layout, equals(MatrixLayout.colMajor));
        for (var r = 0; r < 4; r++) {
          for (var c = 0; c < 4; c++) {
            expect(id64.toList()[c * 4 + r], equals(r == c ? 1.0 : 0.0));
          }
        }

        final id32 = MatrixF32.identity(3, native: true);
        final idC64 = MatrixC64.identity(3, native: true);
        final idC128 = MatrixC128.identity(3, native: true);
        try {
          expect(id32.isNative, isTrue);
          expect(idC64.isNative, isTrue);
          expect(idC128.isNative, isTrue);
          expect(idC128.toList()[0], equals(1.0));
          expect(idC128.toList()[1], equals(0.0));
          expect(idC128.toList()[8], equals(1.0));

          final copied = idC128.copy(native: false);
          expect(copied.isNative, isFalse);
          expect(copied.toList(), equals(idC128.toList()));
        } finally {
          id32.dispose();
          idC64.dispose();
          idC128.dispose();
        }

        // Alias check: MatrixF64 is typedef for Matrix.
        final MatrixF64 aliasMat = Matrix.zeros(2, 2);
        expect(aliasMat.rows, equals(2));
      },
    );

    test('[F11] high-level gemm, gemmF32, gemmC64, gemmC128 vs oracle', () {
      expectCloseList(
        gemm(
          Matrix.fromList(n, n, a64),
          Matrix.fromList(n, nrhs, b64),
        ).toList(),
        oracleFloat64List(oracle.byKey('gemm64'), 'c'),
        tol: tolF64,
      );
      expectCloseList(
        gemmF32(
          MatrixF32.fromList(n, n, a32),
          MatrixF32.fromList(n, nrhs, b32),
        ).toList(),
        oracleFloat64List(oracle.byKey('gemm32'), 'c'),
        tol: tolF32,
      );
      expectCloseComplexList(
        gemmC128(
          MatrixC128.fromList(n, n, aC128),
          MatrixC128.fromList(n, nrhs, bC128),
        ).toList(),
        oracleFloat64List(oracle.byKey('gemmC128'), 'c'),
        tol: tolC128,
      );
      expectCloseComplexList(
        gemmC64(
          MatrixC64.fromList(n, n, aC64),
          MatrixC64.fromList(n, nrhs, bC64),
        ).toList(),
        oracleFloat64List(oracle.byKey('gemmC64'), 'c'),
        tol: tolC64,
      );
    });

    test(
      '[F11] high-level solve, solveF32, solveC64, solveC128 vs oracle + residual',
      () {
        final x64 = solve(
          Matrix.fromList(n, n, a64),
          Matrix.fromList(n, nrhs, b64),
        );
        expectCloseList(
          x64.toList(),
          oracleFloat64List(oracle.byKey('solve64'), 'x'),
          tol: tolF64,
        );
        expectLinearResidual(a64, x64.toList(), b64, n, nrhs, tol: tolF64);

        final x32 = solveF32(
          MatrixF32.fromList(n, n, a32),
          MatrixF32.fromList(n, nrhs, b32),
        );
        expectCloseList(
          x32.toList(),
          oracleFloat64List(oracle.byKey('solve32'), 'x'),
          tol: tolF32,
        );
        expectLinearResidual(a32, x32.toList(), b32, n, nrhs, tol: tolF32);

        final xC128 = solveC128(
          MatrixC128.fromList(n, n, aC128),
          MatrixC128.fromList(n, nrhs, bC128),
        );
        expectCloseComplexList(
          xC128.toList(),
          oracleFloat64List(oracle.byKey('solveC128'), 'x'),
          tol: tolC128,
        );
        expectLinearResidual(
          aC128,
          xC128.toList(),
          bC128,
          n,
          nrhs,
          isComplex: true,
          tol: tolC128,
        );

        final xC64 = solveC64(
          MatrixC64.fromList(n, n, aC64),
          MatrixC64.fromList(n, nrhs, bC64),
        );
        expectCloseComplexList(
          xC64.toList(),
          oracleFloat64List(oracle.byKey('solveC64'), 'x'),
          tol: tolC64,
        );
        expectLinearResidual(
          aC64,
          xC64.toList(),
          bC64,
          n,
          nrhs,
          isComplex: true,
          tol: tolC64,
        );
      },
    );

    test(
      '[F11] high-level lu, luF32, luC64, luC128 + PA==LU reconstruction',
      () {
        final lu64 = lu(Matrix.fromList(n, n, a64));
        expectLuReconstruction(
          a64,
          lu64.lu.toList(),
          lu64.ipiv,
          n,
          n,
          tol: tolF64,
        );

        final lu32 = luF32(MatrixF32.fromList(n, n, a32));
        expectLuReconstruction(
          a32,
          lu32.lu.toList(),
          lu32.ipiv,
          n,
          n,
          tol: tolF32,
        );

        final lu128 = luC128(MatrixC128.fromList(n, n, aC128));
        expectLuReconstruction(
          aC128,
          lu128.lu.toList(),
          lu128.ipiv,
          n,
          n,
          isComplex: true,
          tol: tolC128,
        );

        final luC = luC64(MatrixC64.fromList(n, n, aC64));
        expectLuReconstruction(
          aC64,
          luC.lu.toList(),
          luC.ipiv,
          n,
          n,
          isComplex: true,
          tol: tolC64,
        );
      },
    );

    test(
      '[F11] high-level inverse, inverseF32, inverseC64, inverseC128 vs oracle + A*A^-1==I',
      () {
        final inv64 = inverse(Matrix.fromList(n, n, a64));
        expectCloseList(
          inv64.toList(),
          oracleFloat64List(oracle.byKey('inv64'), 'inv'),
          tol: tolF64,
        );
        expectInverseResiduals(a64, inv64.toList(), n, tol: tolF64);

        final inv32 = inverseF32(MatrixF32.fromList(n, n, a32));
        expectCloseList(
          inv32.toList(),
          oracleFloat64List(oracle.byKey('inv32'), 'inv'),
          tol: tolF32,
        );
        expectInverseResiduals(a32, inv32.toList(), n, tol: tolF32);

        final inv128 = inverseC128(MatrixC128.fromList(n, n, aC128));
        expectCloseComplexList(
          inv128.toList(),
          oracleFloat64List(oracle.byKey('invC128'), 'inv'),
          tol: tolC128,
        );
        expectInverseResiduals(
          aC128,
          inv128.toList(),
          n,
          isComplex: true,
          tol: tolC128,
        );

        final invC = inverseC64(MatrixC64.fromList(n, n, aC64));
        expectCloseComplexList(
          invC.toList(),
          oracleFloat64List(oracle.byKey('invC64'), 'inv'),
          tol: tolC64,
        );
        expectInverseResiduals(
          aC64,
          invC.toList(),
          n,
          isComplex: true,
          tol: tolC64,
        );
      },
    );

    test(
      '[F11] high-level cholesky and choleskySolve across f64, f32, c64, c128 (Lower & Upper, zeroed opposite triangle)',
      () {
        final l64 = cholesky(
          Matrix.fromList(n, n, spd64),
          triangle: Triangle.lower,
        );
        expectCloseList(
          l64.toList(),
          oracleFloat64List(oracle.byKey('chol64L'), 'factor'),
          tol: tolF64,
        );
        expectCholeskyReconstruction(
          spd64,
          l64.toList(),
          n,
          triangle: Triangle.lower,
          checkZeroedOpposite: true,
          tol: tolF64,
        );
        final x64 = choleskySolve(
          l64,
          Matrix.fromList(n, nrhs, b64),
          triangle: Triangle.lower,
        );
        expectCloseList(
          x64.toList(),
          oracleFloat64List(oracle.byKey('cholSolve64'), 'x'),
          tol: tolF64,
        );

        final u64 = cholesky(
          Matrix.fromList(n, n, spd64),
          triangle: Triangle.upper,
        );
        expectCloseList(
          u64.toList(),
          oracleFloat64List(oracle.byKey('chol64U'), 'factor'),
          tol: tolF64,
        );
        expectCholeskyReconstruction(
          spd64,
          u64.toList(),
          n,
          triangle: Triangle.upper,
          checkZeroedOpposite: true,
          tol: tolF64,
        );

        final l32 = choleskyF32(
          MatrixF32.fromList(n, n, spd32),
          triangle: Triangle.lower,
        );
        expectCholeskyReconstruction(
          spd32,
          l32.toList(),
          n,
          triangle: Triangle.lower,
          checkZeroedOpposite: true,
          tol: tolF32,
        );
        final x32 = choleskySolveF32(
          l32,
          MatrixF32.fromList(n, nrhs, b32),
          triangle: Triangle.lower,
        );
        expectLinearResidual(spd32, x32.toList(), b32, n, nrhs, tol: tolF32);

        final uC128 = choleskyC128(
          MatrixC128.fromList(n, n, hpd128),
          triangle: Triangle.upper,
        );
        expectCholeskyReconstruction(
          hpd128,
          uC128.toList(),
          n,
          triangle: Triangle.upper,
          isComplex: true,
          checkZeroedOpposite: true,
          tol: tolC128,
        );
        final xC128 = choleskySolveC128(
          uC128,
          MatrixC128.fromList(n, nrhs, bC128),
          triangle: Triangle.upper,
        );
        expectCloseComplexList(
          xC128.toList(),
          oracleFloat64List(oracle.byKey('cholSolveC128'), 'x'),
          tol: tolC128,
        );

        final lC64 = choleskyC64(
          MatrixC64.fromList(n, n, hpd64),
          triangle: Triangle.lower,
        );
        expectCholeskyReconstruction(
          hpd64,
          lC64.toList(),
          n,
          triangle: Triangle.lower,
          isComplex: true,
          checkZeroedOpposite: true,
          tol: tolC64,
        );
        final xC64 = choleskySolveC64(
          lC64,
          MatrixC64.fromList(n, nrhs, bC64),
          triangle: Triangle.lower,
        );
        expectLinearResidual(
          hpd64,
          xC64.toList(),
          bC64,
          n,
          nrhs,
          isComplex: true,
          tol: tolC64,
        );
      },
    );

    test(
      '[F11] high-level qr, qrF32, qrC64, qrC128 (reduced & full) + A==QR & Q^H*Q==I',
      () {
        final qrRed64 = qr(Matrix.fromList(mRect, nRect, rect64), full: false);
        expect(qrRed64.q.rows, equals(mRect));
        expect(qrRed64.q.cols, equals(nRect));
        expect(qrRed64.r.rows, equals(nRect));
        expect(qrRed64.r.cols, equals(nRect));
        expectQrInvariants(
          rect64,
          qrRed64.q.toList(),
          qrRed64.r.toList(),
          mRect,
          nRect,
          full: false,
          tol: tolF64,
        );

        final qrFull64 = qr(Matrix.fromList(mRect, nRect, rect64), full: true);
        expect(qrFull64.q.rows, equals(mRect));
        expect(qrFull64.q.cols, equals(mRect));
        expect(qrFull64.r.rows, equals(mRect));
        expect(qrFull64.r.cols, equals(nRect));
        expectQrInvariants(
          rect64,
          qrFull64.q.toList(),
          qrFull64.r.toList(),
          mRect,
          nRect,
          full: true,
          tol: tolF64,
        );

        final qr32 = qrF32(MatrixF32.fromList(mRect, nRect, rect32));
        expectQrInvariants(
          rect32,
          qr32.q.toList(),
          qr32.r.toList(),
          mRect,
          nRect,
          full: false,
          tol: tolF32,
        );

        final qr128 = qrC128(MatrixC128.fromList(mRect, nRect, rectC128));
        expectQrInvariants(
          rectC128,
          qr128.q.toList(),
          qr128.r.toList(),
          mRect,
          nRect,
          full: false,
          isComplex: true,
          tol: tolC128,
        );

        final qrC = qrC64(MatrixC64.fromList(mRect, nRect, rectC64));
        expectQrInvariants(
          rectC64,
          qrC.q.toList(),
          qrC.r.toList(),
          mRect,
          nRect,
          full: false,
          isComplex: true,
          tol: tolC64,
        );
      },
    );

    test(
      '[F11] high-level svd, svdF32, svdC64, svdC128 (divideAndConquer true/false, fullMatrices true/false)',
      () {
        final expS64 = oracleFloat64List(oracle.byKey('svd64'), 's');
        final expS32 = oracleFloat64List(oracle.byKey('svd32'), 's');
        final expSC128 = oracleFloat64List(oracle.byKey('svdC128'), 's');
        final expSC64 = oracleFloat64List(oracle.byKey('svdC64'), 's');

        final svdFull = svd(
          Matrix.fromList(mRect, nRect, rect64),
          fullMatrices: true,
          divideAndConquer: true,
        );
        expectCloseList(svdFull.singularValues, expS64, tol: tolF64);
        expectSvdInvariants(
          rect64,
          svdFull.u.toList(),
          svdFull.singularValues,
          svdFull.vt.toList(),
          mRect,
          nRect,
          fullMatrices: true,
          tol: tolF64,
        );

        final svdEcoQr = svd(
          Matrix.fromList(mRect, nRect, rect64),
          fullMatrices: false,
          divideAndConquer: false,
        );
        expectCloseList(svdEcoQr.singularValues, expS64, tol: tolF64);
        expect(svdEcoQr.u.cols, equals(math.min(mRect, nRect)));
        expectSvdInvariants(
          rect64,
          svdEcoQr.u.toList(),
          svdEcoQr.singularValues,
          svdEcoQr.vt.toList(),
          mRect,
          nRect,
          fullMatrices: false,
          tol: tolF64,
        );

        final svd32 = svdF32(MatrixF32.fromList(mRect, nRect, rect32));
        expectCloseList(svd32.singularValues, expS32, tol: tolF32);
        expectSvdInvariants(
          rect32,
          svd32.u.toList(),
          svd32.singularValues,
          svd32.vt.toList(),
          mRect,
          nRect,
          tol: tolF32,
        );

        final svd128 = svdC128(
          MatrixC128.fromList(mRect, nRect, rectC128),
          divideAndConquer: false,
        );
        expectCloseList(svd128.singularValues, expSC128, tol: tolC128);
        expectSvdInvariants(
          rectC128,
          svd128.u.toList(),
          svd128.singularValues,
          svd128.vt.toList(),
          mRect,
          nRect,
          isComplex: true,
          tol: tolC128,
        );

        final svdC = svdC64(MatrixC64.fromList(mRect, nRect, rectC64));
        expectCloseList(svdC.singularValues, expSC64, tol: tolC64);
        expectSvdInvariants(
          rectC64,
          svdC.u.toList(),
          svdC.singularValues,
          svdC.vt.toList(),
          mRect,
          nRect,
          isComplex: true,
          tol: tolC64,
        );
      },
    );

    test(
      '[F11] high-level eigh, eighF32, eighC64, eighC128 vs oracle + A*V==V*W',
      () {
        final r64 = eigh(Matrix.fromList(n, n, spd64));
        expectCloseList(
          r64.eigenvalues,
          oracleFloat64List(oracle.byKey('eigh64'), 'w'),
          tol: tolF64,
        );
        expectSymEigInvariants(
          spd64,
          r64.eigenvalues,
          r64.eigenvectors!.toList(),
          n,
          tol: tolF64,
        );

        final r32 = eighF32(MatrixF32.fromList(n, n, spd32));
        expectCloseList(
          r32.eigenvalues,
          oracleFloat64List(oracle.byKey('eigh32'), 'w'),
          tol: tolF32,
        );
        expectSymEigInvariants(
          spd32,
          r32.eigenvalues,
          r32.eigenvectors!.toList(),
          n,
          tol: tolF32,
        );

        final r128 = eighC128(MatrixC128.fromList(n, n, hpd128));
        expectCloseList(
          r128.eigenvalues,
          oracleFloat64List(oracle.byKey('eighC128'), 'w'),
          tol: tolC128,
        );
        expectSymEigInvariants(
          hpd128,
          r128.eigenvalues,
          r128.eigenvectors!.toList(),
          n,
          isComplex: true,
          tol: tolC128,
        );

        final rC64 = eighC64(MatrixC64.fromList(n, n, hpd64));
        expectCloseList(
          rC64.eigenvalues,
          oracleFloat64List(oracle.byKey('eighC64'), 'w'),
          tol: tolC64,
        );
        expectSymEigInvariants(
          hpd64,
          rC64.eigenvalues,
          rC64.eigenvectors!.toList(),
          n,
          isComplex: true,
          tol: tolC64,
        );
      },
    );

    test(
      '[F11] high-level eig and lstsq across f64, f32, c64, c128 vs oracle + residuals',
      () {
        final e64 = eig(Matrix.fromList(n, n, nonSym64));
        final w64 = complex128ListToInterleaved(e64.eigenvalues);
        expectComplexEigenvaluesClose(
          w64,
          oracleFloat64List(oracle.byKey('eig64'), 'w_sorted'),
          tol: tolC128,
        );
        expectGeneralEigInvariants(
          nonSym64,
          w64,
          e64.rightEigenvectors!.toList(),
          n,
          isAComplex: false,
          tol: tolC128,
        );

        final e32 = eigF32(MatrixF32.fromList(n, n, nonSym32));
        final w32 = complex64ListToInterleaved(e32.eigenvalues);
        expectComplexEigenvaluesClose(
          w32,
          oracleFloat64List(oracle.byKey('eig32'), 'w_sorted'),
          tol: tolC64,
        );
        expectGeneralEigInvariants(
          nonSym32,
          w32,
          e32.rightEigenvectors!.toList(),
          n,
          isAComplex: false,
          tol: tolC64,
        );

        final eC128 = eigC128(MatrixC128.fromList(n, n, aC128));
        final wC128 = complex128ListToInterleaved(eC128.eigenvalues);
        expectComplexEigenvaluesClose(
          wC128,
          oracleFloat64List(oracle.byKey('eigC128'), 'w_sorted'),
          tol: tolC128,
        );
        expectGeneralEigInvariants(
          aC128,
          wC128,
          eC128.rightEigenvectors!.toList(),
          n,
          isAComplex: true,
          tol: tolC128,
        );

        final eC64 = eigC64(MatrixC64.fromList(n, n, aC64));
        final wC64 = complex64ListToInterleaved(eC64.eigenvalues);
        expectComplexEigenvaluesClose(
          wC64,
          oracleFloat64List(oracle.byKey('eigC64'), 'w_sorted'),
          tol: tolC64,
        );
        expectGeneralEigInvariants(
          aC64,
          wC64,
          eC64.rightEigenvectors!.toList(),
          n,
          isAComplex: true,
          tol: tolC64,
        );

        final ls64 = lstsq(
          Matrix.fromList(mRect, nRect, rect64),
          Matrix.fromList(mRect, nrhs, rhsRect64),
        );
        expect(ls64.rank, equals(oracleInt(oracle.byKey('lstsq64'), 'rank')));
        expectCloseList(
          ls64.x.toList(),
          oracleFloat64List(oracle.byKey('lstsq64'), 'x'),
          tol: tolF64,
        );
        expectLstsqOptimality(
          rect64,
          ls64.x.toList(),
          rhsRect64,
          mRect,
          nRect,
          nrhs,
          tol: tolF64,
        );

        final ls32 = lstsqF32(
          MatrixF32.fromList(mRect, nRect, rect32),
          MatrixF32.fromList(mRect, nrhs, rhsRect32),
        );
        expect(ls32.rank, equals(oracleInt(oracle.byKey('lstsq32'), 'rank')));
        expectCloseList(
          ls32.x.toList(),
          oracleFloat64List(oracle.byKey('lstsq32'), 'x'),
          tol: tolF32,
        );

        final lsC128 = lstsqC128(
          MatrixC128.fromList(mRect, nRect, rectC128),
          MatrixC128.fromList(mRect, nrhs, rhsRectC128),
        );
        expect(
          lsC128.rank,
          equals(oracleInt(oracle.byKey('lstsqC128'), 'rank')),
        );
        expectCloseComplexList(
          lsC128.x.toList(),
          oracleFloat64List(oracle.byKey('lstsqC128'), 'x'),
          tol: tolC128,
        );

        final lsC64 = lstsqC64(
          MatrixC64.fromList(mRect, nRect, rectC64),
          MatrixC64.fromList(mRect, nrhs, rhsRectC64),
        );
        expect(lsC64.rank, equals(oracleInt(oracle.byKey('lstsqC64'), 'rank')));
        expectCloseComplexList(
          lsC64.x.toList(),
          oracleFloat64List(oracle.byKey('lstsqC64'), 'x'),
          tol: tolC64,
        );
      },
    );
  });
}
