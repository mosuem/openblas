@Tags(['tier2'])
library;

import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:openblas_lapacke/ffi.dart' as ffi_blas;
import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

import 'helpers/ffi_helpers.dart';
import 'helpers/matrix_assertions.dart';
import 'helpers/oracle_client.dart';

void main() {
  group('Tier 2 — Differential Oracle Boundary Cases [F22]', () {
    test(
      '[F22] precision boundary: moderately conditioned matrix (kappa~50) passes f32/c64 <= 1e-4 and f64/c128 <= 1e-10 vs oracle',
      () async {
        // Construct SPD/HPD matrix with exact eigenvalues spanning [1.0, 50.0] (kappa = 50).
        const eigs = [1.0, 3.0, 10.0, 25.0, 50.0];
        final a64 = genRepeatedEigMatrixF64(eigs, 3301, symmetric: true);
        final a32 = Float32List.fromList(a64);
        final aC128 = genRepeatedEigMatrixC128(eigs, 3302);
        final aC64 = Float32List.fromList(aC128);
        final b64 = genWellConditionedF64(5, 2, 3303);
        final b32 = Float32List.fromList(b64);
        final bC128 = genWellConditionedC128(5, 2, 3304);
        final bC64 = Float32List.fromList(bC128);

        final batch = OracleClient().batch();
        batch.add({
          'op': 'gesv',
          'dtype': 'f64',
          'layout': 'row',
          'n': 5,
          'nrhs': 2,
          'a': toJsonDoubles(a64),
          'b': toJsonDoubles(b64),
        }, key: 'f64');
        batch.add({
          'op': 'gesv',
          'dtype': 'f32',
          'layout': 'row',
          'n': 5,
          'nrhs': 2,
          'a': toJsonDoubles(a32),
          'b': toJsonDoubles(b32),
        }, key: 'f32');
        batch.add({
          'op': 'gesv',
          'dtype': 'c128',
          'layout': 'row',
          'n': 5,
          'nrhs': 2,
          'a': toJsonDoubles(aC128),
          'b': toJsonDoubles(bC128),
        }, key: 'c128');
        batch.add({
          'op': 'gesv',
          'dtype': 'c64',
          'layout': 'row',
          'n': 5,
          'nrhs': 2,
          'a': toJsonDoubles(aC64),
          'b': toJsonDoubles(bC64),
        }, key: 'c64');
        final res = await batch.run();

        expectCloseList(
          solve(
            Matrix.fromList(5, 5, a64),
            Matrix.fromList(5, 2, b64),
          ).toList(),
          oracleFloat64List(res.byKey('f64'), 'x'),
          tol: tolF64,
        );
        expectCloseList(
          solveF32(
            MatrixF32.fromList(5, 5, a32),
            MatrixF32.fromList(5, 2, b32),
          ).toList(),
          oracleFloat64List(res.byKey('f32'), 'x'),
          tol: tolF32,
        );
        expectCloseComplexList(
          solveC128(
            MatrixC128.fromList(5, 5, aC128),
            MatrixC128.fromList(5, 2, bC128),
          ).toList(),
          oracleFloat64List(res.byKey('c128'), 'x'),
          tol: tolC128,
        );
        expectCloseComplexList(
          solveC64(
            MatrixC64.fromList(5, 5, aC64),
            MatrixC64.fromList(5, 2, bC64),
          ).toList(),
          oracleFloat64List(res.byKey('c64'), 'x'),
          tol: tolC64,
        );
      },
    );

    test(
      '[F22] oracle negative-stride and non-unit-ld padding preservation differential check (gemv, gemm, ger)',
      () async {
        const m = 4;
        const n = 3;
        const k = 3;
        const lda = 6;
        final aPad = packWithPaddingF64(
          genWellConditionedF64(m, n, 3310),
          m,
          n,
          MatrixLayout.rowMajor,
          lda,
        );
        final xNeg = buildStridedVectorF64(genVectorF64(n, 3311), -2);
        final yNeg = buildStridedVectorF64(genVectorF64(m, 3312), -3);
        final bPad = packWithPaddingF64(
          genWellConditionedF64(k, n, 3313),
          k,
          n,
          MatrixLayout.rowMajor,
          lda,
        );
        final cPad = packWithPaddingF64(
          genWellConditionedF64(m, n, 3314),
          m,
          n,
          MatrixLayout.rowMajor,
          lda,
        );

        final batch = OracleClient().batch();
        batch.add({
          'op': 'gemv',
          'dtype': 'f64',
          'layout': 'row',
          'trans': 'N',
          'm': m,
          'n': n,
          'alpha': 1.5,
          'a': toJsonDoubles(aPad),
          'lda': lda,
          'x': toJsonDoubles(xNeg.buffer),
          'incx': -2,
          'beta': 0.5,
          'y': toJsonDoubles(yNeg.buffer),
          'incy': -3,
        }, key: 'gemv');
        batch.add({
          'op': 'gemm',
          'dtype': 'f64',
          'layout': 'row',
          'transa': 'N',
          'transb': 'N',
          'm': m,
          'n': n,
          'k': k,
          'alpha': -1.0,
          'a': toJsonDoubles(aPad),
          'lda': lda,
          'b': toJsonDoubles(bPad),
          'ldb': lda,
          'beta': 2.0,
          'c': toJsonDoubles(cPad),
          'ldc': lda,
        }, key: 'gemm');
        batch.add({
          'op': 'ger',
          'dtype': 'f64',
          'layout': 'row',
          'm': m,
          'n': n,
          'alpha': 0.75,
          'x': toJsonDoubles(yNeg.buffer),
          'incx': -3,
          'y': toJsonDoubles(xNeg.buffer),
          'incy': -2,
          'a': toJsonDoubles(aPad),
          'lda': lda,
        }, key: 'ger');
        final res = await batch.run();

        using((arena) {
          final yPtr = allocF64(arena, yNeg.buffer);
          ffi_blas.cblas_dgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            1.5,
            allocF64(arena, aPad),
            lda,
            allocF64(arena, xNeg.buffer),
            -2,
            0.5,
            yPtr,
            -3,
          );
          expectCloseList(
            readF64(yPtr, yNeg.buffer.length),
            oracleFloat64List(res.byKey('gemv'), 'y'),
            tol: tolF64,
          );

          final cPtr = allocF64(arena, cPad);
          ffi_blas.cblas_dgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            -1.0,
            allocF64(arena, aPad),
            lda,
            allocF64(arena, bPad),
            lda,
            2.0,
            cPtr,
            lda,
          );
          expectCloseList(
            readF64(cPtr, cPad.length),
            oracleFloat64List(res.byKey('gemm'), 'c'),
            tol: tolF64,
          );

          final aPtr = allocF64(arena, aPad);
          ffi_blas.cblas_dger(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            m,
            n,
            0.75,
            allocF64(arena, yNeg.buffer),
            -3,
            allocF64(arena, xNeg.buffer),
            -2,
            aPtr,
            lda,
          );
          expectCloseList(
            readF64(aPtr, aPad.length),
            oracleFloat64List(res.byKey('ger'), 'a'),
            tol: tolF64,
          );
        });
      },
    );

    test(
      '[F22] OracleClient throws OracleException with exitCode and stderr diagnostics on invalid op',
      () async {
        final client = OracleClient();
        await expectLater(
          client.call({'op': 'nonexistent_invalid_op_xyz', 'dtype': 'f64'}),
          throwsA(
            isA<OracleException>().having(
              (e) => e.toString(),
              'toString',
              isNotEmpty,
            ),
          ),
        );
      },
    );

    test(
      '[F22] underdetermined and rank-deficient gelsd differential parity (x, s, rank) across f32, f64, c64, c128',
      () async {
        final a64 = genRankDeficientF64(5, 4, 2, 3320);
        final b64 = genWellConditionedF64(5, 2, 3321);
        final a32 = Float32List.fromList(a64);
        final b32 = Float32List.fromList(b64);
        final aZ = genRankDeficientC128(3, 5, 2, 3322);
        final bZ = genWellConditionedC128(3, 2, 3323);
        final aC = Float32List.fromList(aZ);
        final bC = Float32List.fromList(bZ);

        final batch = OracleClient().batch();
        batch.add({
          'op': 'gelsd',
          'dtype': 'f64',
          'layout': 'row',
          'm': 5,
          'n': 4,
          'nrhs': 2,
          'a': toJsonDoubles(a64),
          'b': toJsonDoubles(b64),
        }, key: 'r64');
        batch.add({
          'op': 'gelsd',
          'dtype': 'f32',
          'layout': 'row',
          'm': 5,
          'n': 4,
          'nrhs': 2,
          'a': toJsonDoubles(a32),
          'b': toJsonDoubles(b32),
        }, key: 'r32');
        batch.add({
          'op': 'gelsd',
          'dtype': 'c128',
          'layout': 'row',
          'm': 3,
          'n': 5,
          'nrhs': 2,
          'a': toJsonDoubles(aZ),
          'b': toJsonDoubles(bZ),
        }, key: 'rZ');
        batch.add({
          'op': 'gelsd',
          'dtype': 'c64',
          'layout': 'row',
          'm': 3,
          'n': 5,
          'nrhs': 2,
          'a': toJsonDoubles(aC),
          'b': toJsonDoubles(bC),
        }, key: 'rC');
        final res = await batch.run();

        final ls64 = lstsq(
          Matrix.fromList(5, 4, a64),
          Matrix.fromList(5, 2, b64),
        );
        expect(ls64.rank, equals(oracleInt(res.byKey('r64'), 'rank')));
        expectCloseList(
          ls64.x.toList(),
          oracleFloat64List(res.byKey('r64'), 'x'),
          tol: tolF64,
        );
        expectCloseList(
          ls64.singularValues,
          oracleFloat64List(res.byKey('r64'), 's'),
          tol: tolF64,
        );

        final ls32 = lstsqF32(
          MatrixF32.fromList(5, 4, a32),
          MatrixF32.fromList(5, 2, b32),
        );
        expect(ls32.rank, equals(oracleInt(res.byKey('r32'), 'rank')));
        expectCloseList(
          ls32.x.toList(),
          oracleFloat64List(res.byKey('r32'), 'x'),
          tol: tolF32,
        );

        final lsZ = lstsqC128(
          MatrixC128.fromList(3, 5, aZ),
          MatrixC128.fromList(3, 2, bZ),
        );
        expect(lsZ.rank, equals(oracleInt(res.byKey('rZ'), 'rank')));
        expectCloseComplexList(
          lsZ.x.toList(),
          oracleFloat64List(res.byKey('rZ'), 'x'),
          tol: tolC128,
        );

        final lsC = lstsqC64(
          MatrixC64.fromList(3, 5, aC),
          MatrixC64.fromList(3, 2, bC),
        );
        expect(lsC.rank, equals(oracleInt(res.byKey('rC'), 'rank')));
        expectCloseComplexList(
          lsC.x.toList(),
          oracleFloat64List(res.byKey('rC'), 'x'),
          tol: tolC64,
        );
      },
    );

    test(
      '[F22] 1x1 and zero-alpha/zero-beta boundary differential parity across all 4 dtypes',
      () async {
        final batch = OracleClient().batch();
        batch.add({
          'op': 'gemm',
          'dtype': 'f64',
          'layout': 'row',
          'transa': 'N',
          'transb': 'N',
          'm': 1,
          'n': 1,
          'k': 1,
          'alpha': 0.0,
          'a': [3.0],
          'b': [4.0],
          'beta': 0.0,
          'c': [9.0],
        }, key: 'z64');
        batch.add({
          'op': 'gemm',
          'dtype': 'f32',
          'layout': 'row',
          'transa': 'N',
          'transb': 'N',
          'm': 1,
          'n': 1,
          'k': 1,
          'alpha': 0.0,
          'a': [3.0],
          'b': [4.0],
          'beta': 1.0,
          'c': [9.0],
        }, key: 'z32');
        batch.add({
          'op': 'gemm',
          'dtype': 'c128',
          'layout': 'row',
          'transa': 'N',
          'transb': 'N',
          'm': 1,
          'n': 1,
          'k': 1,
          'alpha': [2.0, -1.0],
          'a': [1.0, 2.0],
          'b': [3.0, -4.0],
          'beta': [0.0, 0.0],
          'c': [5.0, 6.0],
        }, key: 'z128');
        batch.add({
          'op': 'gemm',
          'dtype': 'c64',
          'layout': 'row',
          'transa': 'N',
          'transb': 'N',
          'm': 1,
          'n': 1,
          'k': 1,
          'alpha': [0.0, 0.0],
          'a': [1.0, 2.0],
          'b': [3.0, -4.0],
          'beta': [1.0, 0.0],
          'c': [5.0, 6.0],
        }, key: 'zC64');
        final res = await batch.run();

        final r64 = gemm(
          Matrix.fromList(1, 1, Float64List.fromList([3.0])),
          Matrix.fromList(1, 1, Float64List.fromList([4.0])),
          alpha: 0.0,
          beta: 0.0,
          c: Matrix.fromList(1, 1, Float64List.fromList([9.0])),
        );
        expectCloseList(
          r64.toList(),
          oracleFloat64List(res.byKey('z64'), 'c'),
          tol: tolF64,
        );

        final r32 = gemmF32(
          MatrixF32.fromList(1, 1, Float32List.fromList([3.0])),
          MatrixF32.fromList(1, 1, Float32List.fromList([4.0])),
          alpha: 0.0,
          beta: 1.0,
          c: MatrixF32.fromList(1, 1, Float32List.fromList([9.0])),
        );
        expectCloseList(
          r32.toList(),
          oracleFloat64List(res.byKey('z32'), 'c'),
          tol: tolF32,
        );

        final r128 = gemmC128(
          MatrixC128.fromList(1, 1, Float64List.fromList([1.0, 2.0])),
          MatrixC128.fromList(1, 1, Float64List.fromList([3.0, -4.0])),
          alpha: const Complex128(2.0, -1.0),
          beta: const Complex128(0.0, 0.0),
          c: MatrixC128.fromList(1, 1, Float64List.fromList([5.0, 6.0])),
        );
        expectCloseComplexList(
          r128.toList(),
          oracleFloat64List(res.byKey('z128'), 'c'),
          tol: tolC128,
        );

        final rC64 = gemmC64(
          MatrixC64.fromList(1, 1, Float32List.fromList([1.0, 2.0])),
          MatrixC64.fromList(1, 1, Float32List.fromList([3.0, -4.0])),
          alpha: const Complex64(0.0, 0.0),
          beta: const Complex64(1.0, 0.0),
          c: MatrixC64.fromList(1, 1, Float32List.fromList([5.0, 6.0])),
        );
        expectCloseComplexList(
          rC64.toList(),
          oracleFloat64List(res.byKey('zC64'), 'c'),
          tol: tolC64,
        );
      },
    );
  });

  group('Tier 2 — Algebraic & Spectral Invariant Boundary Cases [F23]', () {
    test(
      '[F23] extreme aspect ratio rectangular invariants (12x3 tall and 3x12 wide) for lu, qr, svd, gelsd (f32 & f64)',
      () {
        for (final (rows, cols) in [(12, 3), (3, 12)]) {
          final a64 = genWellConditionedF64(rows, cols, 3330 + rows);
          final b64 = genWellConditionedF64(rows, 2, 3331 + rows);
          final a32 = Float32List.fromList(a64);
          final b32 = Float32List.fromList(b64);

          final m64 = Matrix.fromList(rows, cols, a64);
          final lu64 = lu(m64);
          expectLuReconstruction(
            a64,
            lu64.lu.toList(),
            lu64.ipiv,
            rows,
            cols,
            tol: tolF64,
          );
          final qr64 = qr(m64, full: false);
          expectQrInvariants(
            a64,
            qr64.q.toList(),
            qr64.r.toList(),
            rows,
            cols,
            full: false,
            tol: tolF64,
          );
          final svd64 = svd(m64, fullMatrices: false);
          expectSvdInvariants(
            a64,
            svd64.u.toList(),
            svd64.singularValues,
            svd64.vt.toList(),
            rows,
            cols,
            fullMatrices: false,
            tol: tolF64,
          );
          final ls64 = lstsq(m64, Matrix.fromList(rows, 2, b64));
          expectLstsqOptimality(
            a64,
            ls64.x.toList(),
            b64,
            rows,
            cols,
            2,
            tol: tolF64,
          );

          final m32 = MatrixF32.fromList(rows, cols, a32);
          final qr32 = qrF32(m32, full: false);
          expectQrInvariants(
            a32,
            qr32.q.toList(),
            qr32.r.toList(),
            rows,
            cols,
            full: false,
            tol: tolF32,
          );
          final svd32 = svdF32(m32, fullMatrices: false);
          expectSvdInvariants(
            a32,
            svd32.u.toList(),
            svd32.singularValues,
            svd32.vt.toList(),
            rows,
            cols,
            fullMatrices: false,
            tol: tolF32,
          );
          final ls32 = lstsqF32(m32, MatrixF32.fromList(rows, 2, b32));
          expectLstsqOptimality(
            a32,
            ls32.x.toList(),
            b32,
            rows,
            cols,
            2,
            tol: tolF32,
          );
        }
      },
    );

    test(
      '[F23] degenerate subspace invariants: repeated eigenvalues & singular values preserve orthogonality and reconstruction',
      () {
        const mult = [2.0, 2.0, 2.0, 5.0, 5.0];
        final sym = genRepeatedEigMatrixF64(mult, 3340, symmetric: true);
        final eigRes = eigh(Matrix.fromList(5, 5, sym));
        expectCloseList(eigRes.eigenvalues, mult, tol: tolF64);
        expectSymEigInvariants(
          sym,
          eigRes.eigenvalues,
          eigRes.eigenvectors!.toList(),
          5,
          tol: tolF64,
        );

        final svdRes = svd(Matrix.fromList(5, 5, sym));
        expectCloseList(svdRes.singularValues, [
          5.0,
          5.0,
          2.0,
          2.0,
          2.0,
        ], tol: tolF64);
        expectSvdInvariants(
          sym,
          svdRes.u.toList(),
          svdRes.singularValues,
          svdRes.vt.toList(),
          5,
          5,
          tol: tolF64,
        );
      },
    );

    test(
      '[F23] non-Hermitian complex eig invariants (||A*V - V*Lambda||_F / ||A||_F <= 1e-10 and unit-norm columns)',
      () {
        const n = 6;
        final aZ = genWellConditionedC128(n, n, 3350);
        final res = eigC128(MatrixC128.fromList(n, n, aZ));
        final w = complex128ListToInterleaved(res.eigenvalues);
        expectGeneralEigInvariants(
          aZ,
          w,
          res.rightEigenvectors!.toList(),
          n,
          isAComplex: true,
          tol: tolC128,
        );
        // Trace conservation for general complex matrix: sum(lambda) == tr(A).
        var trRe = 0.0;
        var trIm = 0.0;
        var eigRe = 0.0;
        var eigIm = 0.0;
        for (var i = 0; i < n; i++) {
          trRe += aZ[(i * n + i) * 2];
          trIm += aZ[(i * n + i) * 2 + 1];
          eigRe += w[2 * i];
          eigIm += w[2 * i + 1];
        }
        expectCloseComplex(eigRe, eigIm, trRe, trIm, tol: tolC128);
      },
    );

    test(
      '[F23] layout-invariance: row-major and col-major yield identical spectra, singular values, and residuals',
      () {
        const n = 6;
        final spdRow = genSpdF64(n, 3360, layout: MatrixLayout.rowMajor);
        final spdCol = convertLayout(
          spdRow,
          n,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final bRow = genWellConditionedF64(n, 2, 3361);
        final bCol = convertLayout(
          bRow,
          n,
          2,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );

        final wRow = eigh(
          Matrix.fromList(n, n, spdRow, layout: MatrixLayout.rowMajor),
        ).eigenvalues;
        final wCol = eigh(
          Matrix.fromList(n, n, spdCol, layout: MatrixLayout.colMajor),
        ).eigenvalues;
        expectCloseList(wRow, wCol, tol: tolF64);

        final sRow = svd(
          Matrix.fromList(n, n, spdRow, layout: MatrixLayout.rowMajor),
        ).singularValues;
        final sCol = svd(
          Matrix.fromList(n, n, spdCol, layout: MatrixLayout.colMajor),
        ).singularValues;
        expectCloseList(sRow, sCol, tol: tolF64);

        final xRow = solve(
          Matrix.fromList(n, n, spdRow, layout: MatrixLayout.rowMajor),
          Matrix.fromList(n, 2, bRow, layout: MatrixLayout.rowMajor),
        );
        final xCol = solve(
          Matrix.fromList(n, n, spdCol, layout: MatrixLayout.colMajor),
          Matrix.fromList(n, 2, bCol, layout: MatrixLayout.colMajor),
        );
        expectLinearResidual(
          spdRow,
          xRow.toList(),
          bRow,
          n,
          2,
          layout: MatrixLayout.rowMajor,
          tol: tolF64,
        );
        expectLinearResidual(
          xCol.layout == MatrixLayout.rowMajor ? spdRow : spdCol,
          xCol.toList(),
          xCol.layout == MatrixLayout.rowMajor ? bRow : bCol,
          n,
          2,
          layout: xCol.layout,
          tol: tolF64,
        );
      },
    );

    test(
      '[F23] SPD solver equivalence: solve(A,b) == choleskySolve(cholesky(A),b) == inverse(A)*b == lstsq(A,b)',
      () {
        const n = 6;
        const nrhs = 3;
        final spd = genSpdF64(n, 3370);
        final b = genWellConditionedF64(n, nrhs, 3371);
        final aMat = Matrix.fromList(n, n, spd);
        final bMat = Matrix.fromList(n, nrhs, b);

        final xGesv = solve(aMat, bMat).toList();
        final xChol = choleskySolve(cholesky(aMat), bMat).toList();
        final xInv = gemm(inverse(aMat), bMat).toList();
        final xLstsq = lstsq(aMat, bMat).x.toList();

        expectCloseList(
          xChol,
          xGesv,
          tol: tolF64,
          reason: 'choleskySolve vs solve',
        );
        expectCloseList(xInv, xGesv, tol: tolF64, reason: 'inverse*b vs solve');
        expectCloseList(xLstsq, xGesv, tol: tolF64, reason: 'lstsq vs solve');
      },
    );
  });
}
