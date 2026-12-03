@Tags(['tier2'])
library;

import 'dart:typed_data';

import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

import 'helpers/ffi_helpers.dart';
import 'helpers/matrix_assertions.dart';

void main() {
  group('Tier 2 — High-Level Matrix & Driver Boundary & Error Cases [F11]', () {
    test(
      '[F11] Matrix constructors reject zero and negative rows/cols (0x3, 3x0, -1x4, 4x-2) with ArgumentError',
      () {
        expect(() => Matrix.zeros(0, 3), throwsArgumentError);
        expect(() => Matrix.zeros(3, 0), throwsArgumentError);
        expect(() => Matrix.zeros(-1, 4), throwsArgumentError);
        expect(() => Matrix.zeros(4, -2), throwsArgumentError);
        expect(() => Matrix.identity(0), throwsArgumentError);
        expect(() => Matrix.identity(-3), throwsArgumentError);

        expect(
          () => Matrix.fromList(0, 3, Float64List(0)),
          throwsArgumentError,
        );
        expect(() => Matrix.native(3, 0), throwsArgumentError);
        expect(() => MatrixF32.zeros(0, 2), throwsArgumentError);
        expect(() => MatrixC64.zeros(-1, 2), throwsArgumentError);
        expect(() => MatrixC128.zeros(2, 0), throwsArgumentError);
      },
    );

    test(
      '[F11] Matrix constructors reject leadingDimension < minLd (row-major & col-major) with ArgumentError',
      () {
        expect(
          () => Matrix.fromList(
            3,
            5,
            Float64List(20),
            layout: MatrixLayout.rowMajor,
            leadingDimension: 4,
          ),
          throwsArgumentError,
        );
        expect(
          () => Matrix.fromList(
            5,
            3,
            Float64List(20),
            layout: MatrixLayout.colMajor,
            leadingDimension: 4,
          ),
          throwsArgumentError,
        );
        expect(
          () => Matrix.native(
            3,
            5,
            layout: MatrixLayout.rowMajor,
            leadingDimension: 2,
          ),
          throwsArgumentError,
        );
        expect(
          () => MatrixC128.native(
            4,
            3,
            layout: MatrixLayout.colMajor,
            leadingDimension: 3,
          ),
          throwsArgumentError,
        );
      },
    );

    test(
      '[F11] high-level gemm rejects mismatched inner dimensions and output shapes with ArgumentError',
      () {
        final a34 = Matrix.fromList(3, 4, genWellConditionedF64(3, 4, 3101));
        final b52 = Matrix.fromList(5, 2, genWellConditionedF64(5, 2, 3102));
        final b42 = Matrix.fromList(4, 2, genWellConditionedF64(4, 2, 3103));
        final wrongC = Matrix.zeros(3, 3);

        expect(() => gemm(a34, b52), throwsArgumentError);
        expect(() => gemm(a34, b42, c: wrongC), throwsArgumentError);
        expect(
          () => gemm(a34, b42, transA: Transpose.trans),
          throwsArgumentError,
        );
      },
    );

    test(
      '[F11] high-level solve, inverse, cholesky, eig, eigh reject non-square matrices with ArgumentError',
      () {
        final rect = Matrix.fromList(4, 3, genWellConditionedF64(4, 3, 3110));
        final rhs = Matrix.fromList(4, 1, genWellConditionedF64(4, 1, 3111));

        expect(() => solve(rect, rhs), throwsArgumentError);
        expect(() => inverse(rect), throwsArgumentError);
        expect(() => cholesky(rect), throwsArgumentError);
        expect(() => eig(rect), throwsArgumentError);
        expect(() => eigh(rect), throwsArgumentError);
      },
    );

    test(
      '[F11] high-level solve, choleskySolve, lstsq reject mismatched RHS row counts with ArgumentError',
      () {
        final sq = Matrix.fromList(4, 4, genSpdF64(4, 3120));
        final chol = cholesky(sq);
        final rect = Matrix.fromList(6, 4, genWellConditionedF64(6, 4, 3121));
        final badB3 = Matrix.fromList(3, 2, genWellConditionedF64(3, 2, 3122));
        final badB5 = Matrix.fromList(5, 2, genWellConditionedF64(5, 2, 3123));

        expect(() => solve(sq, badB3), throwsArgumentError);
        expect(() => choleskySolve(chol, badB5), throwsArgumentError);
        expect(() => lstsq(rect, badB5), throwsArgumentError);
      },
    );

    test(
      '[F11] high-level Matrix row-major vs col-major parity across all 10 drivers',
      () {
        const n = 5;
        const nrhs = 2;
        final aRow = genWellConditionedF64(n, n, 3130);
        final aCol = convertLayout(
          aRow,
          n,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final bRow = genWellConditionedF64(n, nrhs, 3131);
        final bCol = convertLayout(
          bRow,
          n,
          nrhs,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final spdRow = genSpdF64(n, 3132);
        final spdCol = convertLayout(
          spdRow,
          n,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final nsRow = genNonSymmetricComplexEigsF64(n, 3133);
        final nsCol = convertLayout(
          nsRow,
          n,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );

        final mAR = Matrix.fromList(n, n, aRow, layout: MatrixLayout.rowMajor);
        final mAC = Matrix.fromList(n, n, aCol, layout: MatrixLayout.colMajor);
        final mBR = Matrix.fromList(
          n,
          nrhs,
          bRow,
          layout: MatrixLayout.rowMajor,
        );
        final mBC = Matrix.fromList(
          n,
          nrhs,
          bCol,
          layout: MatrixLayout.colMajor,
        );
        final mSR = Matrix.fromList(
          n,
          n,
          spdRow,
          layout: MatrixLayout.rowMajor,
        );
        final mSC = Matrix.fromList(
          n,
          n,
          spdCol,
          layout: MatrixLayout.colMajor,
        );
        final mNR = Matrix.fromList(n, n, nsRow, layout: MatrixLayout.rowMajor);
        final mNC = Matrix.fromList(n, n, nsCol, layout: MatrixLayout.colMajor);

        // 1. solve
        final xR = solve(mAR, mBR);
        final xC = solve(mAC, mBC);
        expectCloseList(
          xR.toList(),
          xC.layout == MatrixLayout.rowMajor
              ? xC.toList()
              : convertLayout(
                  xC.toList(),
                  n,
                  nrhs,
                  MatrixLayout.colMajor,
                  MatrixLayout.rowMajor,
                ),
          tol: tolF64,
        );

        // 2. lu
        final luR = lu(mAR);
        final luC = lu(mAC);
        expectLuReconstruction(
          aRow,
          luR.lu.toList(),
          luR.ipiv,
          n,
          n,
          layout: luR.lu.layout,
          tol: tolF64,
        );
        expectLuReconstruction(
          luC.lu.layout == MatrixLayout.rowMajor ? aRow : aCol,
          luC.lu.toList(),
          luC.ipiv,
          n,
          n,
          layout: luC.lu.layout,
          tol: tolF64,
        );

        // 3. inverse
        final invR = inverse(mAR);
        final invC = inverse(mAC);
        expectCloseList(
          invR.toList(),
          invC.layout == MatrixLayout.rowMajor
              ? invC.toList()
              : convertLayout(
                  invC.toList(),
                  n,
                  n,
                  MatrixLayout.colMajor,
                  MatrixLayout.rowMajor,
                ),
          tol: tolF64,
        );

        // 4-5. cholesky + choleskySolve
        final cR = cholesky(mSR);
        final cC = cholesky(mSC);
        final csR = choleskySolve(cR, mBR);
        final csC = choleskySolve(cC, mBC);
        expectCloseList(
          csR.toList(),
          csC.layout == MatrixLayout.rowMajor
              ? csC.toList()
              : convertLayout(
                  csC.toList(),
                  n,
                  nrhs,
                  MatrixLayout.colMajor,
                  MatrixLayout.rowMajor,
                ),
          tol: tolF64,
        );

        // 6. qr
        final qrR = qr(mAR);
        final qrC = qr(mAC);
        expectQrInvariants(
          aRow,
          qrR.q.toList(),
          qrR.r.toList(),
          n,
          n,
          layout: qrR.q.layout,
          tol: tolF64,
        );
        final qrCRList = qrC.r.layout == qrC.q.layout
            ? qrC.r.toList()
            : convertLayout(qrC.r.toList(), n, n, qrC.r.layout, qrC.q.layout);
        expectQrInvariants(
          qrC.q.layout == MatrixLayout.rowMajor ? aRow : aCol,
          qrC.q.toList(),
          qrCRList,
          n,
          n,
          layout: qrC.q.layout,
          tol: tolF64,
        );

        // 7. svd
        expectCloseList(
          svd(mAR).singularValues,
          svd(mAC).singularValues,
          tol: tolF64,
        );

        // 8. eigh
        expectCloseList(
          eigh(mSR).eigenvalues,
          eigh(mSC).eigenvalues,
          tol: tolF64,
        );

        // 9. eig
        expectComplexEigenvaluesClose(
          complex128ListToInterleaved(eig(mNR).eigenvalues),
          complex128ListToInterleaved(eig(mNC).eigenvalues),
          tol: tolC128,
        );

        // 10. lstsq
        final lsR = lstsq(mAR, mBR);
        final lsC = lstsq(mAC, mBC);
        expectCloseList(
          lsR.x.toList(),
          lsC.x.layout == MatrixLayout.rowMajor
              ? lsC.x.toList()
              : convertLayout(
                  lsC.x.toList(),
                  n,
                  nrhs,
                  MatrixLayout.colMajor,
                  MatrixLayout.rowMajor,
                ),
          tol: tolF64,
        );
      },
    );

    test(
      '[F11] high-level Matrix with non-unit leadingDimension preserves padding sentinels across gemm, solve, qr, svd',
      () {
        const n = 4;
        const ld = 7;
        final aCompact = genWellConditionedF64(n, n, 3140);
        final bCompact = genWellConditionedF64(n, 2, 3141);
        final aPadded = packWithPaddingF64(
          aCompact,
          n,
          n,
          MatrixLayout.rowMajor,
          ld,
        );
        final bPadded = packWithPaddingF64(
          bCompact,
          n,
          2,
          MatrixLayout.rowMajor,
          5,
        );

        final aMat = Matrix.native(
          n,
          n,
          initialData: aPadded,
          leadingDimension: ld,
        );
        final bMat = Matrix.native(
          n,
          2,
          initialData: bPadded,
          leadingDimension: 5,
        );
        try {
          final g = gemm(aMat, bMat);
          expectCloseList(
            g.toList(),
            matMul(aCompact, n, n, bCompact, 2),
            tol: tolF64,
          );

          final x = solve(aMat, bMat);
          expectLinearResidual(
            aCompact,
            x.toList(),
            bCompact,
            n,
            2,
            tol: tolF64,
          );

          final qrRes = qr(aMat);
          expectQrInvariants(
            aCompact,
            qrRes.q.toList(),
            qrRes.r.toList(),
            n,
            n,
            tol: tolF64,
          );

          final svdRes = svd(aMat);
          expectSvdInvariants(
            aCompact,
            svdRes.u.toList(),
            svdRes.singularValues,
            svdRes.vt.toList(),
            n,
            n,
            tol: tolF64,
          );

          // Caller matrices' padding sentinels must remain completely intact.
          expectUntouchedPadding(
            aMat.asTypedList(),
            n,
            n,
            MatrixLayout.rowMajor,
            ld,
          );
          expectUntouchedPadding(
            bMat.asTypedList(),
            n,
            2,
            MatrixLayout.rowMajor,
            5,
          );
        } finally {
          aMat.dispose();
          bMat.dispose();
        }
      },
    );

    test(
      '[F11] high-level eigh(computeVectors: false) and eig(computeRightVectors: false) return exact eigenvalues',
      () {
        const n = 5;
        final spd = genSpdF64(n, 3150);
        final ns = genNonSymmetricComplexEigsF64(n, 3151);

        final fullEigh = eigh(Matrix.fromList(n, n, spd), computeVectors: true);
        final valsOnlyEigh = eigh(
          Matrix.fromList(n, n, spd),
          computeVectors: false,
        );
        expect(valsOnlyEigh.eigenvectors, isNull);
        expectCloseList(
          valsOnlyEigh.eigenvalues,
          fullEigh.eigenvalues,
          tol: tolF64,
        );

        final fullEig = eig(
          Matrix.fromList(n, n, ns),
          computeRightVectors: true,
        );
        final valsOnlyEig = eig(
          Matrix.fromList(n, n, ns),
          computeRightVectors: false,
        );
        expect(valsOnlyEig.rightEigenvectors, isNull);
        expectComplexEigenvaluesClose(
          complex128ListToInterleaved(valsOnlyEig.eigenvalues),
          complex128ListToInterleaved(fullEig.eigenvalues),
          tol: tolC128,
        );
      },
    );

    test(
      '[F11] high-level cholesky(Lower) vs cholesky(Upper) + choleskySolve parity on same SPD/HPD matrix',
      () {
        const n = 5;
        const nrhs = 3;
        final spd = genSpdF64(n, 3160);
        final b = genWellConditionedF64(n, nrhs, 3161);
        final l = cholesky(
          Matrix.fromList(n, n, spd),
          triangle: Triangle.lower,
        );
        final u = cholesky(
          Matrix.fromList(n, n, spd),
          triangle: Triangle.upper,
        );
        expectCloseList(
          u.toList(),
          conjTranspose(l.toList(), n, n),
          tol: tolF64,
        );
        final xL = choleskySolve(
          l,
          Matrix.fromList(n, nrhs, b),
          triangle: Triangle.lower,
        );
        final xU = choleskySolve(
          u,
          Matrix.fromList(n, nrhs, b),
          triangle: Triangle.upper,
        );
        expectCloseList(xL.toList(), xU.toList(), tol: tolF64);

        final hpd = genHpdC128(n, 3162);
        final bZ = genWellConditionedC128(n, nrhs, 3163);
        final lZ = choleskyC128(
          MatrixC128.fromList(n, n, hpd),
          triangle: Triangle.lower,
        );
        final uZ = choleskyC128(
          MatrixC128.fromList(n, n, hpd),
          triangle: Triangle.upper,
        );
        expectCloseComplexList(
          uZ.toList(),
          conjTranspose(lZ.toList(), n, n, isComplex: true),
          tol: tolC128,
        );
        final xZL = choleskySolveC128(
          lZ,
          MatrixC128.fromList(n, nrhs, bZ),
          triangle: Triangle.lower,
        );
        final xZU = choleskySolveC128(
          uZ,
          MatrixC128.fromList(n, nrhs, bZ),
          triangle: Triangle.upper,
        );
        expectCloseComplexList(xZL.toList(), xZU.toList(), tol: tolC128);
      },
    );

    test(
      '[F11] high-level MatrixF32, MatrixC64, MatrixC128 error paths (singular solve, non-HPD cholesky, bad dims)',
      () {
        final s32 = MatrixF32.fromList(4, 4, genSingularF32(4, 3170));
        final b32 = MatrixF32.fromList(4, 1, genWellConditionedF32(4, 1, 3171));
        expect(() => solveF32(s32, b32), throwsA(isA<LapackException>()));
        expect(() => inverseF32(s32), throwsA(isA<LapackException>()));
        expect(() => gemmF32(s32, MatrixF32.zeros(3, 2)), throwsArgumentError);

        final indefC64 = MatrixC64.fromList(
          4,
          4,
          genHermitianIndefiniteC64(4, 3172),
        );
        expect(() => choleskyC64(indefC64), throwsA(isA<LapackException>()));
        expect(
          () => solveC64(MatrixC64.zeros(3, 4), MatrixC64.zeros(3, 1)),
          throwsArgumentError,
        );

        final indefC128 = MatrixC128.fromList(
          4,
          4,
          genHermitianIndefiniteC128(4, 3173),
        );
        expect(() => choleskyC128(indefC128), throwsA(isA<LapackException>()));
        expect(() => inverseC128(MatrixC128.zeros(2, 3)), throwsArgumentError);
      },
    );
  });
}
