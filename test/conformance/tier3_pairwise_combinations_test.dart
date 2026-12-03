@Tags(['tier3'])
library;

import 'dart:ffi';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:openblas_lapacke/ffi.dart' as ffi_blas;
import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

import 'helpers/ffi_helpers.dart';
import 'helpers/matrix_assertions.dart';
import 'helpers/oracle_client.dart';

void main() {
  group('Tier 3 — Pairwise Cross-Feature Combinations', () {
    test(
      '[F2+F6] raw ffi strided complex BLAS L1 (zdotc_sub, zdscal, izamax, zaxpy) cross-checked with high-level API & oracle',
      () async {
        const n = 5;
        final xLog = genVectorC128(n, 4001);
        final yLog = genVectorC128(n, 4002);
        final xStr = buildStridedVectorF64(xLog, 2, isComplex: true);
        final yStr = buildStridedVectorF64(yLog, -2, isComplex: true);

        final batch = OracleClient().batch();
        batch.add({
          'op': 'dotc',
          'dtype': 'c128',
          'n': n,
          'x': toJsonDoubles(xStr.buffer),
          'incx': 2,
          'y': toJsonDoubles(yStr.buffer),
          'incy': -2,
        }, key: 'dotc');
        batch.add({
          'op': 'scal',
          'dtype': 'c128',
          'n': n,
          'alpha': -1.5,
          'x': toJsonDoubles(xStr.buffer),
          'incx': 2,
        }, key: 'zdscal');
        batch.add({
          'op': 'iamax',
          'dtype': 'c128',
          'n': n,
          'x': toJsonDoubles(xStr.buffer),
          'incx': 2,
        }, key: 'iamax');
        batch.add({
          'op': 'axpy',
          'dtype': 'c128',
          'n': n,
          'alpha': [0.5, -1.0],
          'x': toJsonDoubles(xStr.buffer),
          'incx': 2,
          'y': toJsonDoubles(yStr.buffer),
          'incy': -2,
        }, key: 'axpy');
        final res = await batch.run();

        using((arena) {
          final xPtr = allocC128(arena, xStr.buffer);
          final yPtr = allocC128(arena, yStr.buffer);
          final ret = arena<ffi_blas.openblas_complex_double>();
          ffi_blas.cblas_zdotc_sub(
            n,
            xPtr.cast<Void>(),
            2,
            yPtr.cast<Void>(),
            -2,
            ret.cast<Void>(),
          );
          final oraDot = oracleComplex(res.byKey('dotc'), 'result');
          expectCloseComplex(
            ret.ref.real,
            ret.ref.imag,
            oraDot.real,
            oraDot.imag,
            tol: tolC128,
          );

          // Cross-check with high-level dotcC128 using strided arguments.
          final hlDot = dotcC128(xStr.buffer, yStr.buffer, incX: 2, incY: -2);
          expectCloseComplex(
            hlDot.real,
            hlDot.imag,
            oraDot.real,
            oraDot.imag,
            tol: tolC128,
          );

          expect(
            ffi_blas.cblas_izamax(n, xPtr.cast<Void>(), 2),
            equals(oracleInt(res.byKey('iamax'), 'result')),
          );

          final yAxpy = allocC128(arena, yStr.buffer);
          ffi_blas.cblas_zaxpy(
            n,
            allocScalarC128(arena, 0.5, -1.0),
            xPtr.cast<Void>(),
            2,
            yAxpy.cast<Void>(),
            -2,
          );
          final outAxpy = readF64(yAxpy, yStr.buffer.length);
          expectUntouchedVectorSlots(
            outAxpy,
            yStr.activeSlots,
            isComplex: true,
          );
          expectCloseComplexList(
            outAxpy,
            oracleFloat64List(res.byKey('axpy'), 'y'),
            tol: tolC128,
          );

          ffi_blas.cblas_zdscal(n, -1.5, xPtr.cast<Void>(), 2);
          final outScal = readF64(xPtr, xStr.buffer.length);
          expectUntouchedVectorSlots(
            outScal,
            xStr.activeSlots,
            isComplex: true,
          );
          expectCloseComplexList(
            outScal,
            oracleFloat64List(res.byKey('zdscal'), 'x'),
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F3+F8] mixed TypedData-backed and zero-copy native Matrix operands in gemm/trsm/syrk/herk across row & col-major',
      () {
        const m = 4;
        const k = 3;
        const n = 5;
        for (final layout in MatrixLayout.values) {
          final aData = genWellConditionedF64(m, k, 4010, layout: layout);
          final bData = genWellConditionedF64(k, n, 4011, layout: layout);
          final aCopy = Matrix.fromList(m, k, aData, layout: layout);
          final bNative = Matrix.native(
            k,
            n,
            layout: layout,
            initialData: bData,
          );
          final aNative = Matrix.native(
            m,
            k,
            layout: layout,
            initialData: aData,
          );
          final bCopy = Matrix.fromList(k, n, bData, layout: layout);

          final triData = genTriangularF64(
            m,
            4012,
            triangle: Triangle.lower,
            layout: layout,
          );
          final triNative = Matrix.native(
            m,
            m,
            layout: layout,
            initialData: triData,
          );
          final rhsCopy = Matrix.fromList(
            m,
            n,
            genWellConditionedF64(m, n, 4013, layout: layout),
            layout: layout,
          );

          final aZData = genWellConditionedC128(m, k, 4014, layout: layout);
          final aZNative = MatrixC128.native(
            m,
            k,
            layout: layout,
            initialData: aZData,
          );
          final cZCopy = MatrixC128.fromList(
            m,
            m,
            genHpdC128(m, 4015, layout: layout),
            layout: layout,
          );
          try {
            final g1 = gemm(aCopy, bNative);
            final g2 = gemm(aNative, bCopy);
            expectCloseList(g1.toList(), g2.toList(), tol: tolF64);

            final rhsOrig = rhsCopy.toList();
            trsm(
              triNative,
              rhsCopy,
              side: Side.left,
              triangle: Triangle.lower,
              alpha: 1.5,
            );
            final scaled = Float64List.fromList(
              rhsOrig.map((v) => v * 1.5).toList(),
            );
            expectLinearResidual(
              triData,
              rhsCopy.toList(),
              scaled,
              m,
              n,
              layout: layout,
              tol: tolF64,
            );

            final syrkRes = syrk(
              aNative,
              triangle: Triangle.lower,
              alpha: 1.0,
              beta: 0.0,
            );
            expect(syrkRes.rows, equals(m));
            final prodRef = gemm(aCopy, aCopy, transB: Transpose.trans);
            for (var r = 0; r < m; r++) {
              for (var c = 0; c <= r; c++) {
                expectClose(
                  syrkRes.toList()[matrixIndex(
                    r,
                    c,
                    syrkRes.layout,
                    syrkRes.leadingDimension,
                  )],
                  prodRef.toList()[matrixIndex(
                    r,
                    c,
                    prodRef.layout,
                    prodRef.leadingDimension,
                  )],
                  tol: tolF64,
                );
              }
            }

            final herkRes = herk(
              aZNative,
              triangle: Triangle.lower,
              alpha: 1.0,
              beta: 0.5,
              c: cZCopy,
            );
            for (var i = 0; i < m; i++) {
              final idx =
                  matrixIndex(i, i, herkRes.layout, herkRes.leadingDimension) *
                  2;
              expectClose(herkRes.toList()[idx + 1], 0.0, tol: tolC128);
            }
          } finally {
            bNative.dispose();
            aNative.dispose();
            triNative.dispose();
            aZNative.dispose();
          }
        }
      },
    );

    test(
      '[F9+F11] high-level Matrix LU + Cholesky + inverse + solve chained consistency on SPD/HPD across f32/f64/c64/c128',
      () {
        const n = 5;
        const nrhs = 2;

        // f64
        final spd64 = genSpdF64(n, 4020);
        final b64 = genWellConditionedF64(n, nrhs, 4021);
        final m64 = Matrix.fromList(n, n, spd64);
        final mb64 = Matrix.fromList(n, nrhs, b64);
        final xSolve64 = solve(m64, mb64).toList();
        final xChol64 = choleskySolve(cholesky(m64), mb64).toList();
        final xInv64 = gemm(inverse(m64), mb64).toList();
        final lu64 = lu(m64);
        expectLuReconstruction(
          spd64,
          lu64.lu.toList(),
          lu64.ipiv,
          n,
          n,
          tol: tolF64,
        );
        expectCloseList(xChol64, xSolve64, tol: tolF64);
        expectCloseList(xInv64, xSolve64, tol: tolF64);

        // f32
        final spd32 = genSpdF32(n, 4022);
        final b32 = genWellConditionedF32(n, nrhs, 4023);
        final m32 = MatrixF32.fromList(n, n, spd32);
        final mb32 = MatrixF32.fromList(n, nrhs, b32);
        final xSolve32 = solveF32(m32, mb32).toList();
        final xChol32 = choleskySolveF32(choleskyF32(m32), mb32).toList();
        final xInv32 = gemmF32(inverseF32(m32), mb32).toList();
        expectCloseList(xChol32, xSolve32, tol: tolF32);
        expectCloseList(xInv32, xSolve32, tol: tolF32);

        // c128
        final hpd128 = genHpdC128(n, 4024);
        final b128 = genWellConditionedC128(n, nrhs, 4025);
        final m128 = MatrixC128.fromList(n, n, hpd128);
        final mb128 = MatrixC128.fromList(n, nrhs, b128);
        final xSolve128 = solveC128(m128, mb128).toList();
        final xChol128 = choleskySolveC128(choleskyC128(m128), mb128).toList();
        final xInv128 = gemmC128(inverseC128(m128), mb128).toList();
        expectCloseComplexList(xChol128, xSolve128, tol: tolC128);
        expectCloseComplexList(xInv128, xSolve128, tol: tolC128);

        // c64
        final hpd64 = genHpdC64(n, 4026);
        final bC64 = genWellConditionedC64(n, nrhs, 4027);
        final mC64 = MatrixC64.fromList(n, n, hpd64);
        final mbC64 = MatrixC64.fromList(n, nrhs, bC64);
        final xSolveC64 = solveC64(mC64, mbC64).toList();
        final xCholC64 = choleskySolveC64(choleskyC64(mC64), mbC64).toList();
        final xInvC64 = gemmC64(inverseC64(mC64), mbC64).toList();
        expectCloseComplexList(xCholC64, xSolveC64, tol: tolC64);
        expectCloseComplexList(xInvC64, xSolveC64, tol: tolC64);
      },
    );

    test(
      '[F10+F11] high-level Matrix QR, SVD (gesdd vs gesvd), eigh, eig, and lstsq combined on rectangular & square matrices',
      () {
        final rect = genWellConditionedF64(8, 5, 4030);
        final rhs = genWellConditionedF64(8, 2, 4031);
        final rectMat = Matrix.fromList(8, 5, rect);

        final qrRes = qr(rectMat, full: false);
        expectQrInvariants(
          rect,
          qrRes.q.toList(),
          qrRes.r.toList(),
          8,
          5,
          full: false,
          tol: tolF64,
        );

        final svdDd = svd(rectMat, fullMatrices: false, divideAndConquer: true);
        final svdVd = svd(
          rectMat,
          fullMatrices: false,
          divideAndConquer: false,
        );
        expectCloseList(
          svdDd.singularValues,
          svdVd.singularValues,
          tol: tolF64,
        );

        // Solve least squares via QR: x = R^-1 * Q^T * b, compare against lstsq (gelsd).
        final qtB = gemm(
          qrRes.q,
          Matrix.fromList(8, 2, rhs),
          transA: Transpose.trans,
        );
        final xQr = solve(qrRes.r, qtB);
        final xLstsq = lstsq(rectMat, Matrix.fromList(8, 2, rhs));
        expectCloseList(xQr.toList(), xLstsq.x.toList(), tol: tolF64);

        // On SPD square matrix: eigh eigenvalues == eig real parts == svd singular values (reversed).
        final spd = genSpdF64(5, 4032);
        final spdMat = Matrix.fromList(5, 5, spd);
        final eighVals = eigh(spdMat).eigenvalues;
        final eigVals = eig(spdMat).eigenvalues;
        final eigExpectedComplex = Float64List(10);
        for (var i = 0; i < 5; i++) {
          eigExpectedComplex[2 * i] = eighVals[i];
        }
        expectComplexEigenvaluesClose(
          complex128ListToInterleaved(eigVals),
          eigExpectedComplex,
          tol: tolC128,
        );
        expectCloseList(
          svd(spdMat).singularValues,
          eighVals.reversed.toList(),
          tol: tolF64,
        );
      },
    );

    test(
      '[F4+F12] multi-isolate NativeBuffer & Matrix.native alloc+compute+dispose lifecycle under concurrent Isolate.run',
      () async {
        final saved = getNumThreads();
        try {
          setNumThreads(1);
          final futures = List.generate(4, (worker) {
            return Isolate.run(() {
              var verified = 0;
              for (var i = 0; i < 40; i++) {
                final aData = genSpdF64(5, 4040 + worker * 100 + i);
                final bData = genWellConditionedF64(
                  5,
                  2,
                  4041 + worker * 100 + i,
                );
                final a = Matrix.native(5, 5, initialData: aData);
                final b = Matrix.native(5, 2, initialData: bData);
                final scratch = NativeBufferF64(25);
                try {
                  final l = cholesky(a);
                  final x = choleskySolve(l, b);
                  scratch.asTypedList().setAll(0, l.toList());
                  if (x.toList()[0].isFinite) verified++;
                  l.dispose();
                  x.dispose();
                } finally {
                  a.dispose();
                  b.dispose();
                  scratch.dispose();
                  // Verify idempotent dispose and post-dispose StateError inside isolate.
                  a.dispose();
                  var threw = false;
                  try {
                    a.asTypedList();
                  } on StateError {
                    threw = true;
                  }
                  if (!threw) {
                    throw AssertionError(
                      'Expected StateError after dispose in worker $worker',
                    );
                  }
                }
              }
              return verified;
            });
          });
          final results = await Future.wait(futures);
          expect(results, everyElement(equals(40)));
        } finally {
          setNumThreads(saved);
        }
      },
    );

    test(
      '[F12+F8+F9] multi-isolate thread-controlled BLAS L3 (gemm/syrk) feeding LAPACKE solvers (gesv/potrf/potrs)',
      () async {
        final saved = getNumThreads();
        try {
          setNumThreads(1);
          final futures = List.generate(4, (worker) {
            return Isolate.run(() {
              final raw = genWellConditionedF64(8, 6, 4050 + worker * 13);
              final aMat = Matrix.fromList(8, 6, raw);
              // Form SPD Gram matrix G = A^T A + 2 I via BLAS L3 gemm.
              final gram = gemm(aMat, aMat, transA: Transpose.trans);
              final gList = gram.toList();
              for (var i = 0; i < 6; i++) {
                gList[i * 6 + i] += 2.0;
              }
              final spdMat = Matrix.fromList(6, 6, gList);
              final rhsData = genWellConditionedF64(6, 2, 4051 + worker * 13);
              final rhsMat = Matrix.fromList(6, 2, rhsData);
              final xGesv = solve(spdMat, rhsMat).toList();
              final xPotrs = choleskySolve(cholesky(spdMat), rhsMat).toList();
              return (spd: gList, rhs: rhsData, xGesv: xGesv, xPotrs: xPotrs);
            });
          });
          final outputs = await Future.wait(futures);
          for (final o in outputs) {
            expectCloseList(o.xPotrs, o.xGesv, tol: tolF64);
            expectLinearResidual(o.spd, o.xGesv, o.rhs, 6, 2, tol: tolF64);
          }
        } finally {
          setNumThreads(saved);
        }
      },
    );

    test(
      '[F6+F7] BLAS L1 + L2 modified Gram-Schmidt / residual pipeline (gemv, axpy, dot, nrm2, ger) vs oracle',
      () async {
        const m = 6;
        const n = 4;
        final aData = genWellConditionedF64(m, n, 4060);
        final xData = genVectorF64(n, 4061);
        final bData = genVectorF64(m, 4062);

        final oracleResp = await OracleClient().call({
          'op': 'gemv',
          'dtype': 'f64',
          'layout': 'row',
          'trans': 'N',
          'm': m,
          'n': n,
          'alpha': 1.0,
          'a': toJsonDoubles(aData),
          'x': toJsonDoubles(xData),
          'beta': -1.0,
          'y': toJsonDoubles(bData),
        });

        // Compute residual r = A*x - b via gemv, norm via nrm2, then rank-1 update via ger.
        final r = gemv(
          Matrix.fromList(m, n, aData),
          xData,
          alpha: 1.0,
          beta: -1.0,
          y: Float64List.fromList(bData),
        );
        expectCloseList(r, oracleFloat64List(oracleResp, 'y'), tol: tolF64);
        final rNorm = nrm2(r);
        expectClose(rNorm * rNorm, dot(r, r), tol: tolF64);

        // Modified Gram-Schmidt on columns of A using dot, axpy, scal, nrm2.
        final cols = List.generate(n, (c) {
          final col = Float64List(m);
          for (var row = 0; row < m; row++) {
            col[row] = aData[row * n + c];
          }
          return col;
        });
        for (var j = 0; j < n; j++) {
          for (var i = 0; i < j; i++) {
            final proj = dot(cols[i], cols[j]);
            axpy(-proj, cols[i], cols[j]);
          }
          final colNorm = nrm2(cols[j]);
          scal(1.0 / colNorm, cols[j]);
        }
        // Verify resulting columns are orthonormal, then test rank-1 ger with q0*q1^T.
        for (var i = 0; i < n; i++) {
          for (var j = 0; j < n; j++) {
            expectClose(dot(cols[i], cols[j]), i == j ? 1.0 : 0.0, tol: tolF64);
          }
        }
        final rank1 = Matrix.zeros(m, m);
        ger(rank1, cols[0], cols[1], alpha: 2.5);
        // (2.5 * q0 * q1^T) * q1 == 2.5 * q0
        final mapped = gemv(rank1, cols[1]);
        final expectedMapped = Float64List.fromList(
          cols[0].map((v) => v * 2.5).toList(),
        );
        expectCloseList(mapped, expectedMapped, tol: tolF64);
      },
    );

    test(
      '[F7+F8] BLAS L2 + L3 block triangular & symmetric pipeline (syrk -> symm -> trsm -> trsv -> symv) vs oracle',
      () async {
        const n = 5;
        const k = 4;
        const rhsCols = 3;
        final aData = genWellConditionedF64(n, k, 4070);
        final bData = genWellConditionedF64(n, rhsCols, 4071);
        final xVec = genVectorF64(n, 4072);

        // 1. Form symmetric matrix S = A*A^T + 3*I via syrk.
        final sInit = Matrix.identity(n);
        final sLower = syrk(
          Matrix.fromList(n, k, aData),
          triangle: Triangle.lower,
          alpha: 1.0,
          beta: 3.0,
          c: sInit,
        );
        // Mirror lower triangle into full symmetric matrix for oracle & Cholesky.
        final sFull = Float64List(n * n);
        final sRaw = sLower.toList();
        for (var r = 0; r < n; r++) {
          for (var c = 0; c <= r; c++) {
            final v = sRaw[r * n + c];
            sFull[r * n + c] = v;
            sFull[c * n + r] = v;
          }
        }

        final batch = OracleClient().batch();
        batch.add({
          'op': 'symm',
          'dtype': 'f64',
          'layout': 'row',
          'side': 'L',
          'uplo': 'L',
          'm': n,
          'n': rhsCols,
          'alpha': 1.0,
          'a': toJsonDoubles(sFull),
          'b': toJsonDoubles(bData),
          'beta': 0.0,
          'c': List<double>.filled(n * rhsCols, 0.0),
        }, key: 'symm');
        batch.add({
          'op': 'symv',
          'dtype': 'f64',
          'layout': 'row',
          'uplo': 'L',
          'n': n,
          'alpha': 1.0,
          'a': toJsonDoubles(sFull),
          'x': toJsonDoubles(xVec),
          'beta': 0.0,
          'y': List<double>.filled(n, 0.0),
        }, key: 'symv');
        final res = await batch.run();

        // 2. symm: Y = S * B
        final yMat = symm(
          Matrix.fromList(n, n, sFull),
          Matrix.fromList(n, rhsCols, bData),
          triangle: Triangle.lower,
        );
        expectCloseList(
          yMat.toList(),
          oracleFloat64List(res.byKey('symm'), 'c'),
          tol: tolF64,
        );

        // 3. Cholesky L of S, then solve L * L^T * X == Y via two BLAS L3 trsm calls -> recovers B!
        final lMat = cholesky(
          Matrix.fromList(n, n, sFull),
          triangle: Triangle.lower,
        );
        final workB = yMat.copy();
        trsm(
          lMat,
          workB,
          side: Side.left,
          triangle: Triangle.lower,
          transA: Transpose.noTrans,
        );
        trsm(
          lMat,
          workB,
          side: Side.left,
          triangle: Triangle.lower,
          transA: Transpose.trans,
        );
        expectCloseList(workB.toList(), bData, tol: tolF64);

        // 4. symv + two BLAS L2 trsv calls -> recovers xVec!
        final yVec = symv(
          Matrix.fromList(n, n, sFull),
          xVec,
          triangle: Triangle.lower,
        );
        expectCloseList(
          yVec,
          oracleFloat64List(res.byKey('symv'), 'y'),
          tol: tolF64,
        );
        final workX = Float64List.fromList(yVec);
        trsv(lMat, workX, triangle: Triangle.lower, trans: Transpose.noTrans);
        trsv(lMat, workX, triangle: Triangle.lower, trans: Transpose.trans);
        expectCloseList(workX, xVec, tol: tolF64);
      },
    );

    test(
      '[F8+F9] BLAS L3 + LAPACKE mixed-precision iterative refinement (f32 solve refined via f64 gemm residual to <=1e-10)',
      () {
        const n = 6;
        const nrhs = 2;
        // Moderately conditioned kappa = 200 so f32 initial residual is ~1e-6 while f64 refines to <= 1e-11.
        final a64 = genRepeatedEigMatrixF64(
          [1.0, 5.0, 20.0, 60.0, 120.0, 200.0],
          4080,
          symmetric: true,
        );
        final b64 = genWellConditionedF64(n, nrhs, 4081);
        final a32Mat = MatrixF32.fromList(n, n, Float32List.fromList(a64));
        final b32Mat = MatrixF32.fromList(n, nrhs, Float32List.fromList(b64));
        final a64Mat = Matrix.fromList(n, n, a64);

        // Initial f32 solution promoted to f64.
        final x0 = solveF32(a32Mat, b32Mat).toList();
        final xCur = Float64List.fromList(x0);

        for (var step = 0; step < 3; step++) {
          // Residual in f64: R = B - A * X
          final rMat = gemm(
            a64Mat,
            Matrix.fromList(n, nrhs, xCur),
            alpha: -1.0,
            beta: 1.0,
            c: Matrix.fromList(n, nrhs, Float64List.fromList(b64)),
          );
          final delta32 = solveF32(
            a32Mat,
            MatrixF32.fromList(n, nrhs, Float32List.fromList(rMat.toList())),
          ).toList();
          for (var i = 0; i < xCur.length; i++) {
            xCur[i] += delta32[i];
          }
        }
        expectLinearResidual(a64, xCur, b64, n, nrhs, tol: tolF64);
      },
    );

    test(
      '[F10+F22+F23] cross-driver spectral equivalence: svd singular values == sqrt(eigh(A^H*A) via syrk/herk) vs oracle',
      () async {
        const m = 7;
        const n = 4;
        final a64 = genWellConditionedF64(m, n, 4090);
        final aZ = genWellConditionedC128(m, n, 4091);

        final batch = OracleClient().batch();
        batch.add({
          'op': 'svd',
          'dtype': 'f64',
          'layout': 'row',
          'm': m,
          'n': n,
          'a': toJsonDoubles(a64),
        }, key: 'svd64');
        batch.add({
          'op': 'svd',
          'dtype': 'c128',
          'layout': 'row',
          'm': m,
          'n': n,
          'a': toJsonDoubles(aZ),
        }, key: 'svdZ');
        final res = await batch.run();

        // Real: G = A^T A via syrk(Trans)
        final gReal = syrk(
          Matrix.fromList(m, n, a64),
          triangle: Triangle.lower,
          trans: Transpose.trans,
        );
        final wReal = eigh(gReal, triangle: Triangle.lower).eigenvalues;
        final svFromEigh = wReal.reversed
            .map((v) => math.sqrt(math.max(0.0, v)))
            .toList();
        final svReal = svd(Matrix.fromList(m, n, a64)).singularValues;
        expectCloseList(
          svReal,
          oracleFloat64List(res.byKey('svd64'), 's'),
          tol: tolF64,
        );
        expectCloseList(svFromEigh, svReal, tol: tolF64);

        // Complex: G = A^H A via herk(ConjTrans)
        final gHerm = herk(
          MatrixC128.fromList(m, n, aZ),
          triangle: Triangle.lower,
          trans: Transpose.conjTrans,
        );
        final wHerm = eighC128(gHerm, triangle: Triangle.lower).eigenvalues;
        final svZFromEigh = wHerm.reversed
            .map((v) => math.sqrt(math.max(0.0, v)))
            .toList();
        final svZ = svdC128(MatrixC128.fromList(m, n, aZ)).singularValues;
        expectCloseList(
          svZ,
          oracleFloat64List(res.byKey('svdZ'), 's'),
          tol: tolC128,
        );
        expectCloseList(svZFromEigh, svZ, tol: tolC128);
      },
    );

    test(
      '[F3+F4] zero-copy NativeBuffer & Matrix.native copy/transfer + explicit dispose + finalizer pressure across LAPACK solves',
      () {
        for (var i = 0; i < 150; i++) {
          final aData = genWellConditionedF64(4, 4, 4100 + i);
          final bData = genWellConditionedF64(4, 1, 4200 + i);
          final aNative = Matrix.native(4, 4, initialData: aData);
          final bNative = Matrix.native(4, 1, initialData: bData);
          final copyMat = aNative.copy(native: true);
          final x = solve(copyMat, bNative);
          expectLinearResidual(aData, x.toList(), bData, 4, 1, tol: tolF64);
          if (i.isEven) {
            aNative.dispose();
            bNative.dispose();
            copyMat.dispose();
            x.dispose();
          }
        }
      },
    );

    test(
      '[F2+F10] raw ffi LAPACKE_*_work explicit workspace queries (geqrf/orgqr, gesdd, syevd, geev, gelsd) vs high-level API',
      () {
        const m = 6;
        const n = 4;
        const sq = 5;
        final rect = genWellConditionedF64(m, n, 4110);
        final rhs = genWellConditionedF64(m, 2, 4111);
        final spd = genSpdF64(sq, 4112);
        final ns = genNonSymmetricComplexEigsF64(sq, 4113);

        final hlQr = qr(Matrix.fromList(m, n, rect), full: false);
        final hlSvd = svd(Matrix.fromList(m, n, rect));
        final hlEigh = eigh(Matrix.fromList(sq, sq, spd));
        final hlEig = eig(Matrix.fromList(sq, sq, ns));
        final hlLstsq = lstsq(
          Matrix.fromList(m, n, rect),
          Matrix.fromList(m, 2, rhs),
        );

        using((arena) {
          // 1. geqrf_work + orgqr_work
          final aQr = allocF64(arena, rect);
          final tau = arena<Double>(n);
          final q1 = arena<Double>(1);
          expect(
            ffi_blas.LAPACKE_dgeqrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              aQr,
              n,
              tau,
              q1,
              -1,
            ),
            equals(0),
          );
          final lwQr = math.max(1, q1.value.ceil());
          expect(
            ffi_blas.LAPACKE_dgeqrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              aQr,
              n,
              tau,
              arena<Double>(lwQr),
              lwQr,
            ),
            equals(0),
          );
          final rRaw = readF64(aQr, m * n);
          for (var i = 0; i < n; i++) {
            expectClose(
              rRaw[i * n + i].abs(),
              hlQr.r.toList()[i * n + i].abs(),
              tol: tolF64,
            );
          }
          expect(
            ffi_blas.LAPACKE_dorgqr_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              n,
              aQr,
              n,
              tau,
              q1,
              -1,
            ),
            equals(0),
          );
          final lwOrg = math.max(1, q1.value.ceil());
          expect(
            ffi_blas.LAPACKE_dorgqr_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              n,
              aQr,
              n,
              tau,
              arena<Double>(lwOrg),
              lwOrg,
            ),
            equals(0),
          );
          expectOrthogonalOrUnitary(readF64(aQr, m * n), m, n, tol: tolF64);

          // 2. gesdd_work
          final aSvd = allocF64(arena, rect);
          final sPtr = arena<Double>(n);
          final uPtr = arena<Double>(m * m);
          final vtPtr = arena<Double>(n * n);
          final iwork = arena<Int32>(8 * n);
          expect(
            ffi_blas.LAPACKE_dgesdd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              m,
              n,
              aSvd,
              n,
              sPtr,
              uPtr,
              m,
              vtPtr,
              n,
              q1,
              -1,
              iwork,
            ),
            equals(0),
          );
          final lwSvd = math.max(1, q1.value.ceil());
          expect(
            ffi_blas.LAPACKE_dgesdd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              m,
              n,
              aSvd,
              n,
              sPtr,
              uPtr,
              m,
              vtPtr,
              n,
              arena<Double>(lwSvd),
              lwSvd,
              iwork,
            ),
            equals(0),
          );
          expectCloseList(readF64(sPtr, n), hlSvd.singularValues, tol: tolF64);

          // 3. syevd_work
          final aEig = allocF64(arena, spd);
          final wPtr = arena<Double>(sq);
          final iq = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_dsyevd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharL,
              sq,
              aEig,
              sq,
              wPtr,
              q1,
              -1,
              iq,
              -1,
            ),
            equals(0),
          );
          final lwEigh = math.max(1, q1.value.ceil());
          final liwEigh = math.max(1, iq.value);
          expect(
            ffi_blas.LAPACKE_dsyevd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharL,
              sq,
              aEig,
              sq,
              wPtr,
              arena<Double>(lwEigh),
              lwEigh,
              arena<Int32>(liwEigh),
              liwEigh,
            ),
            equals(0),
          );
          expectCloseList(readF64(wPtr, sq), hlEigh.eigenvalues, tol: tolF64);

          // 4. geev_work
          final aG = allocF64(arena, ns);
          final wr = arena<Double>(sq);
          final wi = arena<Double>(sq);
          final vl = arena<Double>(1);
          final vr = arena<Double>(sq * sq);
          expect(
            ffi_blas.LAPACKE_dgeev_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              sq,
              aG,
              sq,
              wr,
              wi,
              vl,
              1,
              vr,
              sq,
              q1,
              -1,
            ),
            equals(0),
          );
          final lwGeev = math.max(1, q1.value.ceil());
          expect(
            ffi_blas.LAPACKE_dgeev_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              sq,
              aG,
              sq,
              wr,
              wi,
              vl,
              1,
              vr,
              sq,
              arena<Double>(lwGeev),
              lwGeev,
            ),
            equals(0),
          );
          final wRaw = Float64List(2 * sq);
          for (var i = 0; i < sq; i++) {
            wRaw[2 * i] = wr[i];
            wRaw[2 * i + 1] = wi[i];
          }
          expectComplexEigenvaluesClose(
            wRaw,
            complex128ListToInterleaved(hlEig.eigenvalues),
            tol: tolC128,
          );

          // 5. gelsd_work
          final aLs = allocF64(arena, rect);
          final bLs = allocF64(arena, rhs);
          final sLs = arena<Double>(n);
          final rank = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_dgelsd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              2,
              aLs,
              n,
              bLs,
              2,
              sLs,
              -1.0,
              rank,
              q1,
              -1,
              iq,
            ),
            equals(0),
          );
          final lwLs = math.max(1, q1.value.ceil());
          final liwLs = math.max(1, iq.value);
          expect(
            ffi_blas.LAPACKE_dgelsd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              m,
              n,
              2,
              aLs,
              n,
              bLs,
              2,
              sLs,
              -1.0,
              rank,
              arena<Double>(lwLs),
              lwLs,
              arena<Int32>(liwLs),
            ),
            equals(0),
          );
          expect(rank.value, equals(hlLstsq.rank));
          expectCloseList(readF64(bLs, n * 2), hlLstsq.x.toList(), tol: tolF64);
        });
      },
    );
  });
}
