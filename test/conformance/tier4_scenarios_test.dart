@Tags(['tier4'])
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
  group('Tier 4 — End-to-End Real-World Linear Algebra Scenarios (S1–S5)', () {
    test(
      '[S1][F2][F3][F6][F8][F10][F11][F22][F23] PCA & Dimensionality Reduction via SVD',
      () async {
        const samples = 40;
        const features = 8;
        const latentRank = 3;

        // Build synthetic dataset X = Z_latent * W_latent + mean + small noise so top-3 PCs capture >95% variance.
        final rng = math.Random(5001);
        final zLatent = Float64List(samples * latentRank);
        for (var i = 0; i < samples; i++) {
          zLatent[i * latentRank + 0] = (rng.nextDouble() * 2.0 - 1.0) * 6.0;
          zLatent[i * latentRank + 1] = (rng.nextDouble() * 2.0 - 1.0) * 3.5;
          zLatent[i * latentRank + 2] = (rng.nextDouble() * 2.0 - 1.0) * 2.0;
        }
        final wLatent = genWellConditionedF64(latentRank, features, 5002);
        final xRaw = matMul(zLatent, samples, latentRank, wLatent, features);
        final colOffsets = List<double>.generate(
          features,
          (c) => (c - 3.5) * 2.0,
        );
        for (var r = 0; r < samples; r++) {
          for (var c = 0; c < features; c++) {
            xRaw[r * features + c] +=
                colOffsets[c] + (rng.nextDouble() * 2.0 - 1.0) * 0.08;
          }
        }

        // Compute column means mu.
        final means = Float64List(features);
        for (var c = 0; c < features; c++) {
          var s = 0.0;
          for (var r = 0; r < samples; r++) {
            s += xRaw[r * features + c];
          }
          means[c] = s / samples;
        }
        final ones = Float64List.fromList(List<double>.filled(samples, 1.0));

        // Center X_c = X - 1 * mu^T via BLAS L2 ger on native Matrix.
        final xcMat = Matrix.native(samples, features, initialData: xRaw);
        try {
          ger(xcMat, ones, means, alpha: -1.0);
          final xcData = xcMat.toList();

          // Verify zero column means after centering.
          for (var c = 0; c < features; c++) {
            var s = 0.0;
            for (var r = 0; r < samples; r++) {
              s += xcData[r * features + c];
            }
            expectClose(s / samples, 0.0, tol: tolF64);
          }

          // Economy SVD via both gesdd (divideAndConquer: true) and gesvd (false), plus raw LAPACKE_dgesdd.
          final svdDd = svd(xcMat, fullMatrices: false, divideAndConquer: true);
          final svdVd = svd(
            xcMat,
            fullMatrices: false,
            divideAndConquer: false,
          );
          expectCloseList(
            svdDd.singularValues,
            svdVd.singularValues,
            tol: tolF64,
          );

          final rawS = using((arena) {
            final aPtr = allocF64(arena, xcData);
            final sPtr = arena<Double>(features);
            final uPtr = arena<Double>(samples * features);
            final vtPtr = arena<Double>(features * features);
            expect(
              ffi_blas.LAPACKE_dgesdd(
                ffi_blas.LAPACK_ROW_MAJOR,
                lapackCharS,
                samples,
                features,
                aPtr,
                features,
                sPtr,
                uPtr,
                features,
                vtPtr,
                features,
              ),
              equals(0),
            );
            return readF64(sPtr, features);
          });
          expectCloseList(rawS, svdDd.singularValues, tol: tolF64);

          // Sample covariance C = (1 / (m - 1)) * X_c^T * X_c via gemm & syrk.
          final scale = 1.0 / (samples - 1);
          final covGemm = gemm(
            xcMat,
            xcMat,
            transA: Transpose.trans,
            alpha: scale,
          );
          final covSyrk = syrk(
            xcMat,
            triangle: Triangle.lower,
            trans: Transpose.trans,
            alpha: scale,
          );

          // Extract V_3 (features x 3) = transpose of top-3 rows of VT.
          final vtData = svdDd.vt.toList();
          final v3Data = Float64List(features * latentRank);
          for (var pc = 0; pc < latentRank; pc++) {
            for (var f = 0; f < features; f++) {
              v3Data[f * latentRank + pc] = vtData[pc * features + f];
            }
          }
          final v3Mat = Matrix.native(
            features,
            latentRank,
            initialData: v3Data,
          );
          try {
            // Projected scores Z_3 = X_c * V_3 and rank-3 reconstruction X_hat = Z_3 * V_3^T.
            final z3Mat = gemm(xcMat, v3Mat);
            final xHat3 = gemm(z3Mat, v3Mat, transB: Transpose.trans);

            // Differential verification against NumPy/SciPy oracle.
            final batch = OracleClient().batch();
            batch.add({
              'op': 'svd',
              'dtype': 'f64',
              'layout': 'row',
              'm': samples,
              'n': features,
              'a': toJsonDoubles(xcData),
              'full_matrices': false,
            }, key: 'svd');
            batch.add({
              'op': 'gemm',
              'dtype': 'f64',
              'layout': 'row',
              'transa': 'T',
              'transb': 'N',
              'm': features,
              'n': features,
              'k': samples,
              'alpha': scale,
              'a': toJsonDoubles(xcData),
              'b': toJsonDoubles(xcData),
              'beta': 0.0,
              'c': List<double>.filled(features * features, 0.0),
            }, key: 'cov');
            batch.add({
              'op': 'gemm',
              'dtype': 'f64',
              'layout': 'row',
              'transa': 'N',
              'transb': 'N',
              'm': samples,
              'n': latentRank,
              'k': features,
              'alpha': 1.0,
              'a': toJsonDoubles(xcData),
              'b': toJsonDoubles(v3Data),
              'beta': 0.0,
              'c': List<double>.filled(samples * latentRank, 0.0),
            }, key: 'z3');
            final ora = await batch.run();

            expectCloseList(
              svdDd.singularValues,
              oracleFloat64List(ora.byKey('svd'), 's'),
              tol: tolF64,
            );
            expectCloseList(
              covGemm.toList(),
              oracleFloat64List(ora.byKey('cov'), 'c'),
              tol: tolF64,
            );
            expectCloseList(
              z3Mat.toList(),
              oracleFloat64List(ora.byKey('z3'), 'c'),
              tol: tolF64,
            );

            // Verify syrk lower triangle matches covGemm.
            for (var r = 0; r < features; r++) {
              for (var c = 0; c <= r; c++) {
                expectClose(
                  covSyrk.toList()[r * features + c],
                  covGemm.toList()[r * features + c],
                  tol: tolF64,
                );
              }
            }

            // Spectral & variance invariants.
            final covEigs = eigh(covGemm).eigenvalues.reversed.toList();
            final svVar = svdDd.singularValues
                .map((s) => s * s * scale)
                .toList();
            expectCloseList(svVar, covEigs, tol: tolF64);

            final totalSvSq = svdDd.singularValues.fold<double>(
              0.0,
              (a, s) => a + s * s,
            );
            final frobXc = frobeniusNorm(xcData, samples, features);
            var covTrace = 0.0;
            for (var i = 0; i < features; i++) {
              covTrace += covGemm.toList()[i * features + i];
            }
            expectClose(totalSvSq, frobXc * frobXc, tol: tolF64);
            expectClose(totalSvSq, (samples - 1) * covTrace, tol: tolF64);

            // Top-3 variance explained > 95%.
            final top3Var = svVar
                .take(latentRank)
                .fold<double>(0.0, (a, b) => a + b);
            final totalVar = svVar.fold<double>(0.0, (a, b) => a + b);
            expect(top3Var / totalVar, greaterThan(0.95));

            // Eckart-Young exact rank-3 approximation error == sqrt(sum_{i=3..7} sigma_i^2).
            final diff = Float64List(samples * features);
            final xHatData = xHat3.toList();
            for (var i = 0; i < diff.length; i++) {
              diff[i] = xcData[i] - xHatData[i];
            }
            final approxErr = nrm2(diff);
            final tailSv = math.sqrt(
              svdDd.singularValues
                  .skip(latentRank)
                  .fold<double>(0.0, (a, s) => a + s * s),
            );
            expectClose(approxErr, tailSv, tol: tolF64);

            // Orthonormal loadings V^T V == I and uncorrelated scores (1/(m-1)) Z_3^T Z_3 == diag(lambda_0..2).
            expectOrthogonalOrUnitary(
              vtData,
              features,
              features,
              checkRows: true,
              tol: tolF64,
            );
            final scoreCov = gemm(
              z3Mat,
              z3Mat,
              transA: Transpose.trans,
              alpha: scale,
            ).toList();
            for (var r = 0; r < latentRank; r++) {
              for (var c = 0; c < latentRank; c++) {
                expectClose(
                  scoreCov[r * latentRank + c],
                  r == c ? svVar[r] : 0.0,
                  tol: tolF64,
                );
              }
            }

            // Cross-check f32 singular values within tolF32.
            final svd32 = svdF32(
              MatrixF32.fromList(
                samples,
                features,
                Float32List.fromList(xcData),
              ),
              fullMatrices: false,
            );
            expectCloseList(
              svd32.singularValues,
              svdDd.singularValues,
              tol: tolF32,
            );

            z3Mat.dispose();
            xHat3.dispose();
            covGemm.dispose();
            covSyrk.dispose();
            svdDd.u.dispose();
            svdDd.vt.dispose();
          } finally {
            v3Mat.dispose();
          }
        } finally {
          xcMat.dispose();
        }
      },
    );

    test(
      '[S2][F3][F7][F8][F10][F11][F22][F23] Polynomial & Ridge Regression via QR and gelsd',
      () async {
        // (a) Overdetermined degree-4 Vandermonde A (30 x 5) on t_i in [-1, 1].
        const m = 30;
        const p = 5;
        const lambda = 0.5;
        final rng = math.Random(5010);
        final aVand = Float64List(m * p);
        final cTrue = Float64List.fromList([1.2, -0.8, 2.5, -1.1, 0.6]);
        final yObs = Float64List(m);
        for (var i = 0; i < m; i++) {
          final t = -1.0 + 2.0 * i / (m - 1);
          var powT = 1.0;
          var yVal = 0.0;
          for (var j = 0; j < p; j++) {
            aVand[i * p + j] = powT;
            yVal += powT * cTrue[j];
            powT *= t;
          }
          yObs[i] = yVal + (rng.nextDouble() * 2.0 - 1.0) * 0.05;
        }

        // (b) Ridge-augmented system: A_aug = [A; sqrt(lambda) * I_p], y_aug = [y; 0].
        final aAug = Float64List((m + p) * p);
        aAug.setRange(0, m * p, aVand);
        final sqrtLam = math.sqrt(lambda);
        for (var j = 0; j < p; j++) {
          aAug[(m + j) * p + j] = sqrtLam;
        }
        final yAug = Float64List(m + p);
        yAug.setRange(0, m, yObs);

        // (c) Underdetermined system A_u (4 x 10), b_u (4 x 1).
        const mU = 4;
        const nU = 10;
        final aU = genWellConditionedF64(mU, nU, 5011);
        final bU = genWellConditionedF64(mU, 1, 5012);

        final batch = OracleClient().batch();
        batch.add({
          'op': 'gelsd',
          'dtype': 'f64',
          'layout': 'row',
          'm': m,
          'n': p,
          'nrhs': 1,
          'a': toJsonDoubles(aVand),
          'b': toJsonDoubles(yObs),
        }, key: 'ols');
        batch.add({
          'op': 'gelsd',
          'dtype': 'f64',
          'layout': 'row',
          'm': m + p,
          'n': p,
          'nrhs': 1,
          'a': toJsonDoubles(aAug),
          'b': toJsonDoubles(yAug),
        }, key: 'ridge');
        batch.add({
          'op': 'gelsd',
          'dtype': 'f64',
          'layout': 'row',
          'm': mU,
          'n': nU,
          'nrhs': 1,
          'a': toJsonDoubles(aU),
          'b': toJsonDoubles(bU),
        }, key: 'under');
        final ora = await batch.run();

        // Solve OLS via QR + gemv(Trans) + trsv AND via lstsq.
        final aMat = Matrix.fromList(m, p, aVand);
        final yMat = Matrix.fromList(m, 1, yObs);
        final qrRes = qr(aMat, full: false);
        expectQrInvariants(
          aVand,
          qrRes.q.toList(),
          qrRes.r.toList(),
          m,
          p,
          full: false,
          tol: tolF64,
        );
        final qtY = gemv(qrRes.q, yObs, trans: Transpose.trans);
        final xQr = Float64List.fromList(qtY);
        trsv(qrRes.r, xQr, triangle: Triangle.upper);

        final olsRes = lstsq(aMat, yMat);
        final oraOls = oracleFloat64List(ora.byKey('ols'), 'x');
        expectCloseList(xQr, oraOls, tol: tolF64);
        expectCloseList(olsRes.x.toList(), xQr, tol: tolF64);
        expectLstsqOptimality(
          aVand,
          olsRes.x.toList(),
          yObs,
          m,
          p,
          1,
          tol: tolF64,
        );

        // Solve Ridge via augmented lstsq AND via normal equations (A^T A + lambda I) w = A^T y.
        final ridgeLstsq = lstsq(
          Matrix.fromList(m + p, p, aAug),
          Matrix.fromList(m + p, 1, yAug),
        );
        final oraRidge = oracleFloat64List(ora.byKey('ridge'), 'x');
        expectCloseList(ridgeLstsq.x.toList(), oraRidge, tol: tolF64);

        final ata = syrk(
          aMat,
          triangle: Triangle.lower,
          trans: Transpose.trans,
          alpha: 1.0,
          beta: lambda,
          c: Matrix.identity(p),
        );
        final aty = gemv(aMat, yObs, trans: Transpose.trans);
        final cholAta = cholesky(ata, triangle: Triangle.lower);
        final ridgeChol = choleskySolve(
          cholAta,
          Matrix.fromList(p, 1, aty),
          triangle: Triangle.lower,
        );
        expectCloseList(ridgeChol.toList(), ridgeLstsq.x.toList(), tol: tolF64);
        // L2 shrinkage invariant: ||w_ridge||_2 < ||w_ols||_2.
        expect(nrm2(ridgeLstsq.x.toList()), lessThan(nrm2(olsRes.x.toList())));

        // Underdetermined minimum-norm solution via lstsq.
        final underRes = lstsq(
          Matrix.fromList(mU, nU, aU),
          Matrix.fromList(mU, 1, bU),
        );
        final xMin = underRes.x.toList();
        expectCloseList(
          xMin,
          oracleFloat64List(ora.byKey('under'), 'x'),
          tol: tolF64,
        );
        expectCloseList(matMul(aU, mU, nU, xMin, 1), bU, tol: tolF64);

        // Extract a nullspace vector z = VT[mU, :] from full SVD of A_u and confirm ||xMin||_2 < ||xMin + z||_2.
        final svdU = svd(Matrix.fromList(mU, nU, aU), fullMatrices: true);
        final vtU = svdU.vt.toList();
        final zNull = Float64List.fromList(vtU.sublist(mU * nU, (mU + 1) * nU));
        expectCloseList(
          matMul(aU, mU, nU, zNull, 1),
          List<double>.filled(mU, 0.0),
          tol: tolF64,
        );
        final xAlt = Float64List.fromList(
          List.generate(nU, (i) => xMin[i] + zNull[i]),
        );
        expectCloseList(matMul(aU, mU, nU, xAlt, 1), bU, tol: tolF64);
        expect(nrm2(xMin), lessThan(nrm2(xAlt)));
      },
    );

    test(
      '[S3][F3][F7][F8][F9][F11][F22][F23] Multivariate Gaussian Cholesky Whitening, Log-Det & SPD Solve',
      () async {
        const samples = 50;
        const d = 6;
        final lTrue = genTriangularF64(d, 5020, triangle: Triangle.lower);
        final rng = math.Random(5021);
        final zDraw = Float64List(samples * d);
        for (var i = 0; i < zDraw.length; i++) {
          zDraw[i] = (rng.nextDouble() * 2.0 - 1.0) * 1.8;
        }
        // X = Z * L_true^T + shift -> correlated non-singular samples.
        final xRaw = matMul(zDraw, samples, d, conjTranspose(lTrue, d, d), d);
        for (var r = 0; r < samples; r++) {
          for (var c = 0; c < d; c++) {
            xRaw[r * d + c] += (c + 1) * 0.5;
          }
        }
        // Center X_c.
        final means = Float64List(d);
        for (var c = 0; c < d; c++) {
          var s = 0.0;
          for (var r = 0; r < samples; r++) {
            s += xRaw[r * d + c];
          }
          means[c] = s / samples;
        }
        final xcData = Float64List.fromList(xRaw);
        for (var r = 0; r < samples; r++) {
          for (var c = 0; c < d; c++) {
            xcData[r * d + c] -= means[c];
          }
        }

        // Empirical covariance Sigma = (1 / (m - 1)) * X_c^T * X_c via syrk.
        const scale = 1.0 / (samples - 1);
        final xcMat = Matrix.native(samples, d, initialData: xcData);
        final hpdC128 = genHpdC128(d, 5022);
        final rhsC128 = genWellConditionedC128(d, 2, 5023);
        try {
          final covLower = syrk(
            xcMat,
            triangle: Triangle.lower,
            trans: Transpose.trans,
            alpha: scale,
          );
          final covLowerList = covLower.toList();
          final sigmaFull = Float64List(d * d);
          for (var r = 0; r < d; r++) {
            for (var c = 0; c <= r; c++) {
              final v = covLowerList[r * d + c];
              sigmaFull[r * d + c] = v;
              sigmaFull[c * d + r] = v;
            }
          }
          final sigmaMat = Matrix.fromList(d, d, sigmaFull);
          final lMat = cholesky(sigmaMat, triangle: Triangle.lower);
          final uMat = cholesky(sigmaMat, triangle: Triangle.upper);
          expectCholeskyReconstruction(
            sigmaFull,
            lMat.toList(),
            d,
            triangle: Triangle.lower,
            checkZeroedOpposite: true,
            tol: tolF64,
          );
          expectCholeskyReconstruction(
            sigmaFull,
            uMat.toList(),
            d,
            triangle: Triangle.upper,
            checkZeroedOpposite: true,
            tol: tolF64,
          );
          expectCloseList(
            uMat.toList(),
            conjTranspose(lMat.toList(), d, d),
            tol: tolF64,
          );

          // Log-determinant via Cholesky vs eigh.
          final lData = lMat.toList();
          var logDetChol = 0.0;
          for (var i = 0; i < d; i++) {
            logDetChol += 2.0 * math.log(lData[i * d + i]);
          }
          final eigs = eigh(sigmaMat).eigenvalues;
          final logDetEigh = eigs.fold<double>(
            0.0,
            (a, lam) => a + math.log(lam),
          );
          expectClose(logDetChol, logDetEigh, tol: tolF64);

          // Whiten samples: solve L * W^T = X_c^T via BLAS L3 trsm.
          final xcTData = conjTranspose(xcData, samples, d); // d x samples
          final wtMat = Matrix.fromList(
            d,
            samples,
            Float64List.fromList(xcTData),
          );
          trsm(lMat, wtMat, side: Side.left, triangle: Triangle.lower);

          // Whitened empirical covariance (1/(m-1)) * W^T * W == (1/(m-1)) * wtMat * wtMat^T == I_d!
          final whiteCov = gemm(
            wtMat,
            wtMat,
            transB: Transpose.trans,
            alpha: scale,
          );
          expectCloseList(
            whiteCov.toList(),
            Matrix.identity(d).toList(),
            tol: tolF64,
          );

          // Mahalanobis squared distances via ||w_j||_2^2 vs (x_j - mu)^T * choleskySolve(L, x_j - mu).
          final invSigmaXcT = choleskySolve(
            lMat,
            Matrix.fromList(d, samples, xcTData),
            triangle: Triangle.lower,
          ).toList();
          final wtData = wtMat.toList();
          for (var j = 0; j < samples; j++) {
            var mahaWhite = 0.0;
            var mahaPotrs = 0.0;
            for (var r = 0; r < d; r++) {
              final wVal = wtData[r * samples + j];
              mahaWhite += wVal * wVal;
              mahaPotrs +=
                  xcTData[r * samples + j] * invSigmaXcT[r * samples + j];
            }
            expectClose(mahaWhite, mahaPotrs, tol: tolF64);
          }

          // Complex HPD cholesky + choleskySolve.
          final lZ = choleskyC128(
            MatrixC128.fromList(d, d, hpdC128),
            triangle: Triangle.lower,
          );
          final xZ = choleskySolveC128(
            lZ,
            MatrixC128.fromList(d, 2, rhsC128),
            triangle: Triangle.lower,
          );
          expectCholeskyReconstruction(
            hpdC128,
            lZ.toList(),
            d,
            triangle: Triangle.lower,
            isComplex: true,
            tol: tolC128,
          );
          expectLinearResidual(
            hpdC128,
            xZ.toList(),
            rhsC128,
            d,
            2,
            isComplex: true,
            tol: tolC128,
          );

          // Differential oracle batch checks.
          final batch = OracleClient().batch();
          batch.add({
            'op': 'syrk',
            'dtype': 'f64',
            'layout': 'row',
            'uplo': 'L',
            'trans': 'T',
            'n': d,
            'k': samples,
            'alpha': scale,
            'a': toJsonDoubles(xcData),
            'beta': 0.0,
            'c': List<double>.filled(d * d, 0.0),
          }, key: 'syrk');
          batch.add({
            'op': 'potrf',
            'dtype': 'f64',
            'layout': 'row',
            'uplo': 'L',
            'n': d,
            'a': toJsonDoubles(sigmaFull),
          }, key: 'potrf');
          batch.add({
            'op': 'trsm',
            'dtype': 'f64',
            'layout': 'row',
            'side': 'L',
            'uplo': 'L',
            'transa': 'N',
            'diag': 'N',
            'm': d,
            'n': samples,
            'alpha': 1.0,
            'a': toJsonDoubles(lData),
            'b': toJsonDoubles(xcTData),
          }, key: 'trsm');
          batch.add({
            'op': 'potrs',
            'dtype': 'c128',
            'layout': 'row',
            'uplo': 'L',
            'n': d,
            'nrhs': 2,
            'a': toJsonDoubles(hpdC128),
            'b': toJsonDoubles(rhsC128),
          }, key: 'zpotrs');
          final ora = await batch.run();

          final oraSyrk = oracleFloat64List(ora.byKey('syrk'), 'c');
          for (var r = 0; r < d; r++) {
            for (var c = 0; c <= r; c++) {
              expectClose(
                covLowerList[r * d + c],
                oraSyrk[r * d + c],
                tol: tolF64,
              );
            }
          }
          expectCloseList(
            lData,
            oracleFloat64List(ora.byKey('potrf'), 'factor'),
            tol: tolF64,
          );
          expectCloseList(
            wtData,
            oracleFloat64List(ora.byKey('trsm'), 'b'),
            tol: tolF64,
          );
          expectCloseComplexList(
            xZ.toList(),
            oracleFloat64List(ora.byKey('zpotrs'), 'x'),
            tol: tolC128,
          );
        } finally {
          xcMat.dispose();
        }
      },
    );

    test(
      '[S4][F2][F3][F10][F11][F22][F23] Spectral Graph Clustering & Non-Symmetric Damped Modal Analysis',
      () async {
        // (a) 10-node 2-community weighted graph: {0..4} and {5..9}, intra=2.0, bridges=0.15.
        const nNodes = 10;
        final wGraph = Float64List(nNodes * nNodes);
        for (var i = 0; i < 5; i++) {
          for (var j = i + 1; j < 5; j++) {
            wGraph[i * nNodes + j] = 2.0;
            wGraph[j * nNodes + i] = 2.0;
            wGraph[(i + 5) * nNodes + (j + 5)] = 2.0;
            wGraph[(j + 5) * nNodes + (i + 5)] = 2.0;
          }
        }
        // Two weak inter-community bridges: (0,5) and (4,9).
        wGraph[0 * nNodes + 5] = 0.15;
        wGraph[5 * nNodes + 0] = 0.15;
        wGraph[4 * nNodes + 9] = 0.15;
        wGraph[9 * nNodes + 4] = 0.15;

        final laplacian = Float64List(nNodes * nNodes);
        for (var i = 0; i < nNodes; i++) {
          var deg = 0.0;
          for (var j = 0; j < nNodes; j++) {
            deg += wGraph[i * nNodes + j];
            laplacian[i * nNodes + j] = -wGraph[i * nNodes + j];
          }
          laplacian[i * nNodes + i] = deg;
        }

        // (b) 6x6 complex Hermitian Hamiltonian.
        const nH = 6;
        final hamiltonian = genHermitianIndefiniteC128(nH, 5030);

        // (c) 3-DOF underdamped spring-mass-damper state matrix A = [0, I; -K, -0.2*I] (6x6).
        const nState = 6;
        final aModal = Float64List(nState * nState);
        // Upper-right I_3
        for (var i = 0; i < 3; i++) {
          aModal[i * nState + (3 + i)] = 1.0;
        }
        // Lower-left -K (K = tridiag(-0.5, 2.5, -0.5), eigenvalues in [1.8, 3.2])
        for (var i = 0; i < 3; i++) {
          aModal[(3 + i) * nState + i] = -2.5;
          if (i > 0) aModal[(3 + i) * nState + (i - 1)] = 0.5;
          if (i < 2) aModal[(3 + i) * nState + (i + 1)] = 0.5;
          // Lower-right -0.2 * I_3
          aModal[(3 + i) * nState + (3 + i)] = -0.2;
        }
        final aModalCol = convertLayout(
          aModal,
          nState,
          nState,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );

        final batch = OracleClient().batch();
        batch.add({
          'op': 'eigh',
          'dtype': 'f64',
          'layout': 'row',
          'uplo': 'L',
          'n': nNodes,
          'a': toJsonDoubles(laplacian),
        }, key: 'lap');
        batch.add({
          'op': 'eigh',
          'dtype': 'c128',
          'layout': 'row',
          'uplo': 'L',
          'n': nH,
          'a': toJsonDoubles(hamiltonian),
        }, key: 'ham');
        batch.add({
          'op': 'eig',
          'dtype': 'f64',
          'layout': 'row',
          'n': nState,
          'a': toJsonDoubles(aModal),
        }, key: 'modal');
        final ora = await batch.run();

        // Graph Laplacian spectral clustering verification.
        final lapRes = eigh(Matrix.fromList(nNodes, nNodes, laplacian));
        expectCloseList(
          lapRes.eigenvalues,
          oracleFloat64List(ora.byKey('lap'), 'w'),
          tol: tolF64,
        );
        expectClose(lapRes.eigenvalues[0], 0.0, tol: tolF64);
        expect(lapRes.eigenvalues[1], greaterThan(0.0));
        expectSymEigInvariants(
          laplacian,
          lapRes.eigenvalues,
          lapRes.eigenvectors!.toList(),
          nNodes,
          tol: tolF64,
        );

        // Fiedler eigenvector (column 1) cleanly partitions {0..4} vs {5..9}.
        final vecs = lapRes.eigenvectors!.toList();
        final signC0 = vecs[0 * nNodes + 1] >= 0.0 ? 1.0 : -1.0;
        for (var i = 0; i < 5; i++) {
          expect(
            vecs[i * nNodes + 1] * signC0,
            greaterThan(0.1),
            reason: 'Node $i should be in cluster 0',
          );
        }
        for (var i = 5; i < 10; i++) {
          expect(
            vecs[i * nNodes + 1] * signC0,
            lessThan(-0.1),
            reason: 'Node $i should be in cluster 1',
          );
        }

        // Complex Hermitian Hamiltonian.
        final hamRes = eighC128(MatrixC128.fromList(nH, nH, hamiltonian));
        expectCloseList(
          hamRes.eigenvalues,
          oracleFloat64List(ora.byKey('ham'), 'w'),
          tol: tolC128,
        );
        expectSymEigInvariants(
          hamiltonian,
          hamRes.eigenvalues,
          hamRes.eigenvectors!.toList(),
          nH,
          isComplex: true,
          tol: tolC128,
        );

        // Underdamped 3-DOF modal analysis in row-major, col-major, and raw LAPACKE_dgeev.
        final oraModalW = oracleFloat64List(ora.byKey('modal'), 'w_sorted');
        final eigRow = eig(
          Matrix.fromList(
            nState,
            nState,
            aModal,
            layout: MatrixLayout.rowMajor,
          ),
        );
        final wRow = complex128ListToInterleaved(eigRow.eigenvalues);
        expectComplexEigenvaluesClose(wRow, oraModalW, tol: tolC128);
        expectGeneralEigInvariants(
          aModal,
          wRow,
          eigRow.rightEigenvectors!.toList(),
          nState,
          isAComplex: false,
          tol: tolC128,
        );

        // All 6 eigenvalues must be stable (Re == -0.1 < 0) and oscillatory (|Im| > 1.0) in 3 conjugate pairs.
        for (final lam in eigRow.eigenvalues) {
          expectClose(lam.real, -0.1, tol: tolC128);
          expect(lam.imag.abs(), greaterThan(1.0));
        }

        final eigCol = eig(
          Matrix.fromList(
            nState,
            nState,
            aModalCol,
            layout: MatrixLayout.colMajor,
          ),
        );
        final wCol = complex128ListToInterleaved(eigCol.eigenvalues);
        expectComplexEigenvaluesClose(wCol, oraModalW, tol: tolC128);
        expectGeneralEigInvariants(
          aModalCol,
          wCol,
          eigCol.rightEigenvectors!.toList(),
          nState,
          layoutA: MatrixLayout.colMajor,
          layoutVr: eigCol.rightEigenvectors!.layout,
          isAComplex: false,
          tol: tolC128,
        );

        // Cross-check raw LAPACKE_dgeev with unpackRealGeevEigenvectors.
        using((arena) {
          final wr = arena<Double>(nState);
          final wi = arena<Double>(nState);
          final vl = arena<Double>(1);
          final vr = arena<Double>(nState * nState);
          expect(
            ffi_blas.LAPACKE_dgeev(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              nState,
              allocF64(arena, aModal),
              nState,
              wr,
              wi,
              vl,
              1,
              vr,
              nState,
            ),
            equals(0),
          );
          final rawW = Float64List(2 * nState);
          for (var i = 0; i < nState; i++) {
            rawW[2 * i] = wr[i];
            rawW[2 * i + 1] = wi[i];
          }
          expectComplexEigenvaluesClose(rawW, oraModalW, tol: tolC128);
          final vrUnpacked = unpackRealGeevEigenvectors(
            readF64(vr, nState * nState),
            readF64(wi, nState),
            nState,
          );
          expectGeneralEigInvariants(
            aModal,
            rawW,
            vrUnpacked,
            nState,
            isAComplex: false,
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[S5][F2][F3][F4][F6][F8][F9][F11][F12][F22][F23] Multi-Precision Linear System & Inversion Pipeline + Multi-Isolate Threading',
      () async {
        const n = 8;
        const nrhs = 3;

        final a64 = genWellConditionedF64(n, n, 5040);
        final b64 = genWellConditionedF64(n, nrhs, 5041);
        final a32 = genWellConditionedF32(n, n, 5042);
        final b32 = genWellConditionedF32(n, nrhs, 5043);
        final aC128 = genWellConditionedC128(n, n, 5044);
        final bC128 = genWellConditionedC128(n, nrhs, 5045);
        final aC64 = genWellConditionedC64(n, n, 5046);
        final bC64 = genWellConditionedC64(n, nrhs, 5047);

        final batch = OracleClient().batch();
        batch.add({
          'op': 'gesv',
          'dtype': 'f64',
          'layout': 'row',
          'n': n,
          'nrhs': nrhs,
          'a': toJsonDoubles(a64),
          'b': toJsonDoubles(b64),
        }, key: 'x64');
        batch.add({
          'op': 'getri',
          'dtype': 'f64',
          'layout': 'row',
          'n': n,
          'a': toJsonDoubles(a64),
        }, key: 'inv64');
        batch.add({
          'op': 'gesv',
          'dtype': 'f32',
          'layout': 'row',
          'n': n,
          'nrhs': nrhs,
          'a': toJsonDoubles(a32),
          'b': toJsonDoubles(b32),
        }, key: 'x32');
        batch.add({
          'op': 'getri',
          'dtype': 'f32',
          'layout': 'row',
          'n': n,
          'a': toJsonDoubles(a32),
        }, key: 'inv32');
        batch.add({
          'op': 'gesv',
          'dtype': 'c128',
          'layout': 'row',
          'n': n,
          'nrhs': nrhs,
          'a': toJsonDoubles(aC128),
          'b': toJsonDoubles(bC128),
        }, key: 'xC128');
        batch.add({
          'op': 'getri',
          'dtype': 'c128',
          'layout': 'row',
          'n': n,
          'a': toJsonDoubles(aC128),
        }, key: 'invC128');
        batch.add({
          'op': 'gesv',
          'dtype': 'c64',
          'layout': 'row',
          'n': n,
          'nrhs': nrhs,
          'a': toJsonDoubles(aC64),
          'b': toJsonDoubles(bC64),
        }, key: 'xC64');
        batch.add({
          'op': 'getri',
          'dtype': 'c64',
          'layout': 'row',
          'n': n,
          'a': toJsonDoubles(aC64),
        }, key: 'invC64');
        final ora = await batch.run();

        // Part A: All 4 precisions solve, lu, inverse, and gemm(A^-1, B) consistency.
        final m64 = Matrix.fromList(n, n, a64);
        final mb64 = Matrix.fromList(n, nrhs, b64);
        final x64 = solve(m64, mb64);
        final inv64 = inverse(m64);
        final lu64 = lu(m64);
        expectCloseList(
          x64.toList(),
          oracleFloat64List(ora.byKey('x64'), 'x'),
          tol: tolF64,
        );
        expectCloseList(
          inv64.toList(),
          oracleFloat64List(ora.byKey('inv64'), 'inv'),
          tol: tolF64,
        );
        expectCloseList(gemm(inv64, mb64).toList(), x64.toList(), tol: tolF64);
        expectLuReconstruction(
          a64,
          lu64.lu.toList(),
          lu64.ipiv,
          n,
          n,
          tol: tolF64,
        );
        expectInverseResiduals(a64, inv64.toList(), n, tol: tolF64);

        final m32 = MatrixF32.fromList(n, n, a32);
        final mb32 = MatrixF32.fromList(n, nrhs, b32);
        final x32 = solveF32(m32, mb32);
        final inv32 = inverseF32(m32);
        expectCloseList(
          x32.toList(),
          oracleFloat64List(ora.byKey('x32'), 'x'),
          tol: tolF32,
        );
        expectCloseList(
          inv32.toList(),
          oracleFloat64List(ora.byKey('inv32'), 'inv'),
          tol: tolF32,
        );
        expectCloseList(
          gemmF32(inv32, mb32).toList(),
          x32.toList(),
          tol: tolF32,
        );

        final mZ = MatrixC128.fromList(n, n, aC128);
        final mbZ = MatrixC128.fromList(n, nrhs, bC128);
        final xZ = solveC128(mZ, mbZ);
        final invZ = inverseC128(mZ);
        expectCloseComplexList(
          xZ.toList(),
          oracleFloat64List(ora.byKey('xC128'), 'x'),
          tol: tolC128,
        );
        expectCloseComplexList(
          invZ.toList(),
          oracleFloat64List(ora.byKey('invC128'), 'inv'),
          tol: tolC128,
        );
        expectCloseComplexList(
          gemmC128(invZ, mbZ).toList(),
          xZ.toList(),
          tol: tolC128,
        );

        final mC = MatrixC64.fromList(n, n, aC64);
        final mbC = MatrixC64.fromList(n, nrhs, bC64);
        final xC = solveC64(mC, mbC);
        final invC = inverseC64(mC);
        expectCloseComplexList(
          xC.toList(),
          oracleFloat64List(ora.byKey('xC64'), 'x'),
          tol: tolC64,
        );
        expectCloseComplexList(
          invC.toList(),
          oracleFloat64List(ora.byKey('invC64'), 'inv'),
          tol: tolC64,
        );
        expectCloseComplexList(
          gemmC64(invC, mbC).toList(),
          xC.toList(),
          tol: tolC64,
        );

        // Part B: Mixed-precision iterative refinement on kappa = 1000 f64 system.
        final aCond = genRepeatedEigMatrixF64(
          [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 600.0, 1000.0],
          5048,
          symmetric: true,
        );
        final bVec = genVectorF64(n, 5049);
        final aCondMat = Matrix.fromList(n, n, aCond);
        final aCond32 = MatrixF32.fromList(n, n, Float32List.fromList(aCond));
        final xRef = Float64List.fromList(
          solveF32(
            aCond32,
            MatrixF32.fromList(n, 1, Float32List.fromList(bVec)),
          ).toList(),
        );
        final initResidual = nrm2(
          gemv(
            aCondMat,
            xRef,
            alpha: -1.0,
            beta: 1.0,
            y: Float64List.fromList(bVec),
          ),
        );
        expect(initResidual, greaterThan(1e-10));

        for (var iter = 0; iter < 3; iter++) {
          final r = gemv(
            aCondMat,
            xRef,
            alpha: -1.0,
            beta: 1.0,
            y: Float64List.fromList(bVec),
          );
          final corr = solveF32(
            aCond32,
            MatrixF32.fromList(n, 1, Float32List.fromList(r)),
          ).toList();
          axpy(1.0, Float64List.fromList(corr), xRef);
        }
        final finalResidual = expectLinearResidual(
          aCond,
          xRef,
          bVec,
          n,
          1,
          tol: 1e-11,
        );
        expect(finalResidual, lessThan(initResidual * 1e-4));

        // Part C: Multi-isolate thread-capped concurrent native-buffer pipeline across all 4 precisions.
        final origThreads = getNumThreads();
        try {
          setNumThreads(1);
          expect(getNumThreads(), equals(1));

          final f64Work = Isolate.run(() {
            final a = Matrix.native(n, n, initialData: a64);
            final b = Matrix.native(n, nrhs, initialData: b64);
            try {
              final x = solve(a, b);
              final out = x.toList();
              x.dispose();
              return out;
            } finally {
              a.dispose();
              b.dispose();
            }
          });

          final f32Work = Isolate.run(() {
            final a = MatrixF32.native(n, n, initialData: a32);
            final b = MatrixF32.native(n, nrhs, initialData: b32);
            try {
              final x = solveF32(a, b);
              final out = x.toList();
              x.dispose();
              return out;
            } finally {
              a.dispose();
              b.dispose();
            }
          });

          final c128Work = Isolate.run(() {
            final a = MatrixC128.native(n, n, initialData: aC128);
            final b = MatrixC128.native(n, nrhs, initialData: bC128);
            try {
              final x = solveC128(a, b);
              final out = x.toList();
              x.dispose();
              return out;
            } finally {
              a.dispose();
              b.dispose();
            }
          });

          final c64Work = Isolate.run(() {
            final a = MatrixC64.native(n, n, initialData: aC64);
            final b = MatrixC64.native(n, nrhs, initialData: bC64);
            try {
              final x = solveC64(a, b);
              final out = x.toList();
              x.dispose();
              return out;
            } finally {
              a.dispose();
              b.dispose();
            }
          });

          expectCloseList(
            await f64Work,
            oracleFloat64List(ora.byKey('x64'), 'x'),
            tol: tolF64,
          );
          expectCloseList(
            await f32Work,
            oracleFloat64List(ora.byKey('x32'), 'x'),
            tol: tolF32,
          );
          expectCloseComplexList(
            await c128Work,
            oracleFloat64List(ora.byKey('xC128'), 'x'),
            tol: tolC128,
          );
          expectCloseComplexList(
            await c64Work,
            oracleFloat64List(ora.byKey('xC64'), 'x'),
            tol: tolC64,
          );
        } finally {
          setNumThreads(origThreads);
        }
        expect(getNumThreads(), equals(origThreads));
      },
    );
  });
}
