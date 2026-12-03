@Tags(['tier2'])
library;

import 'dart:ffi';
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
  const mUnder = 3;
  const nUnder = 6;
  const nrhs = 2;

  final aUnder64 = genWellConditionedF64(mUnder, nUnder, 3001);
  final bUnder64 = genWellConditionedF64(mUnder, nrhs, 3002);
  final aUnder32 = genWellConditionedF32(mUnder, nUnder, 3003);
  final bUnder32 = genWellConditionedF32(mUnder, nrhs, 3004);
  final aUnderZ = genWellConditionedC128(mUnder, nUnder, 3005);
  final bUnderZ = genWellConditionedC128(mUnder, nrhs, 3006);
  final aUnderC = genWellConditionedC64(mUnder, nUnder, 3007);
  final bUnderC = genWellConditionedC64(mUnder, nrhs, 3008);

  final aRankDef = genRankDeficientF64(6, 4, 2, 3010);
  final bRankDef = genWellConditionedF64(6, 2, 3011);

  late final OracleBatchResult oracle;

  setUpAll(() async {
    final batch = OracleClient().batch();
    batch.add({
      'op': 'gelsd',
      'dtype': 'f64',
      'layout': 'row',
      'm': mUnder,
      'n': nUnder,
      'nrhs': nrhs,
      'a': toJsonDoubles(aUnder64),
      'b': toJsonDoubles(bUnder64),
    }, key: 'under64');
    batch.add({
      'op': 'gelsd',
      'dtype': 'f32',
      'layout': 'row',
      'm': mUnder,
      'n': nUnder,
      'nrhs': nrhs,
      'a': toJsonDoubles(aUnder32),
      'b': toJsonDoubles(bUnder32),
    }, key: 'under32');
    batch.add({
      'op': 'gelsd',
      'dtype': 'c128',
      'layout': 'row',
      'm': mUnder,
      'n': nUnder,
      'nrhs': nrhs,
      'a': toJsonDoubles(aUnderZ),
      'b': toJsonDoubles(bUnderZ),
    }, key: 'underZ');
    batch.add({
      'op': 'gelsd',
      'dtype': 'c64',
      'layout': 'row',
      'm': mUnder,
      'n': nUnder,
      'nrhs': nrhs,
      'a': toJsonDoubles(aUnderC),
      'b': toJsonDoubles(bUnderC),
    }, key: 'underC');
    batch.add({
      'op': 'gelsd',
      'dtype': 'f64',
      'layout': 'row',
      'm': 6,
      'n': 4,
      'nrhs': 2,
      'a': toJsonDoubles(aRankDef),
      'b': toJsonDoubles(bRankDef),
    }, key: 'rankDef');
    oracle = await batch.run();
  });

  group('Tier 2 — LAPACKE Decomposition Boundary & Corner Cases [F10]', () {
    test(
      '[F10] qr tall rectangular (8x4): full (8x8, 8x4) vs reduced (8x4, 4x4) row-major & col-major',
      () {
        for (final layout in MatrixLayout.values) {
          final aData = genWellConditionedF64(8, 4, 3020, layout: layout);
          final aMat = Matrix.fromList(8, 4, aData, layout: layout);

          final full = qr(aMat, full: true);
          expect(full.q.rows, equals(8));
          expect(full.q.cols, equals(8));
          expect(full.r.rows, equals(8));
          expect(full.r.cols, equals(4));
          expectQrInvariants(
            aData,
            full.q.toList(),
            full.r.toList(),
            8,
            4,
            full: true,
            layout: layout,
            tol: tolF64,
          );

          final red = qr(aMat, full: false);
          expect(red.q.rows, equals(8));
          expect(red.q.cols, equals(4));
          expect(red.r.rows, equals(4));
          expect(red.r.cols, equals(4));
          expectQrInvariants(
            aData,
            red.q.toList(),
            red.r.toList(),
            8,
            4,
            full: false,
            layout: layout,
            tol: tolF64,
          );
        }
      },
    );

    test(
      '[F10] qr wide rectangular (4x8): Q (4x4), R (4x8) upper trapezoidal row-major & col-major (f64 & c128)',
      () {
        for (final layout in MatrixLayout.values) {
          final a64 = genWellConditionedF64(4, 8, 3030, layout: layout);
          final qr64 = qr(
            Matrix.fromList(4, 8, a64, layout: layout),
            full: false,
          );
          expect(qr64.q.rows, equals(4));
          expect(qr64.q.cols, equals(4));
          expect(qr64.r.rows, equals(4));
          expect(qr64.r.cols, equals(8));
          expectQrInvariants(
            a64,
            qr64.q.toList(),
            qr64.r.toList(),
            4,
            8,
            full: false,
            layout: layout,
            tol: tolF64,
          );

          final aZ = genWellConditionedC128(4, 8, 3031, layout: layout);
          final qrZ = qrC128(
            MatrixC128.fromList(4, 8, aZ, layout: layout),
            full: true,
          );
          expect(qrZ.q.rows, equals(4));
          expect(qrZ.q.cols, equals(4));
          expect(qrZ.r.rows, equals(4));
          expect(qrZ.r.cols, equals(8));
          expectQrInvariants(
            aZ,
            qrZ.q.toList(),
            qrZ.r.toList(),
            4,
            8,
            full: true,
            layout: layout,
            isComplex: true,
            tol: tolC128,
          );
        }
      },
    );

    test(
      '[F10] svd (gesdd & gesvd) tall (7x3) and wide (3x7) full vs economy row-major & col-major',
      () {
        for (final (rows, cols) in [(7, 3), (3, 7)]) {
          for (final layout in MatrixLayout.values) {
            final aData = genWellConditionedF64(
              rows,
              cols,
              3040 + rows,
              layout: layout,
            );
            final aMat = Matrix.fromList(rows, cols, aData, layout: layout);
            for (final full in [true, false]) {
              for (final dc in [true, false]) {
                final res = svd(aMat, fullMatrices: full, divideAndConquer: dc);
                expectSvdInvariants(
                  aData,
                  res.u.toList(),
                  res.singularValues,
                  res.vt.toList(),
                  rows,
                  cols,
                  fullMatrices: full,
                  layout: layout,
                  tol: tolF64,
                );
              }
            }
          }
        }
      },
    );

    test(
      '[F10] gesvd with min(m,n)==1 (5x1 & 1x5) verifying superb len>=1 safety (raw & high-level, f32/f64/c64/c128)',
      () {
        for (final (rows, cols) in [(5, 1), (1, 5)]) {
          final a64 = genWellConditionedF64(rows, cols, 3050 + rows);
          final a32 = genWellConditionedF32(rows, cols, 3051 + rows);
          final aZ = genWellConditionedC128(rows, cols, 3052 + rows);
          final aC = genWellConditionedC64(rows, cols, 3053 + rows);

          using((arena) {
            // superb MUST have length >= 1 even though min(m,n) - 1 == 0!
            final sD = arena<Double>(1);
            final uD = arena<Double>(rows * rows);
            final vtD = arena<Double>(cols * cols);
            final superbD = arena<Double>(1);
            expect(
              ffi_blas.LAPACKE_dgesvd(
                ffi_blas.LAPACK_ROW_MAJOR,
                lapackCharA,
                lapackCharA,
                rows,
                cols,
                allocF64(arena, a64),
                cols,
                sD,
                uD,
                rows,
                vtD,
                cols,
                superbD,
              ),
              equals(0),
            );
            expectClose(sD.value, frobeniusNorm(a64, rows, cols), tol: tolF64);

            final sS = arena<Float>(1);
            final uS = arena<Float>(rows * rows);
            final vtS = arena<Float>(cols * cols);
            final superbS = arena<Float>(1);
            expect(
              ffi_blas.LAPACKE_sgesvd(
                ffi_blas.LAPACK_ROW_MAJOR,
                lapackCharA,
                lapackCharA,
                rows,
                cols,
                allocF32(arena, a32),
                cols,
                sS,
                uS,
                rows,
                vtS,
                cols,
                superbS,
              ),
              equals(0),
            );
            expectClose(sS.value, frobeniusNorm(a32, rows, cols), tol: tolF32);

            final sZ = arena<Double>(1);
            final uZ = arena<ffi_blas.lapack_complex_double>(rows * rows);
            final vtZ = arena<ffi_blas.lapack_complex_double>(cols * cols);
            expect(
              ffi_blas.LAPACKE_zgesvd(
                ffi_blas.LAPACK_ROW_MAJOR,
                lapackCharA,
                lapackCharA,
                rows,
                cols,
                allocLapackC128(arena, aZ),
                cols,
                sZ,
                uZ,
                rows,
                vtZ,
                cols,
                superbD,
              ),
              equals(0),
            );
            expectClose(
              sZ.value,
              frobeniusNorm(aZ, rows, cols, isComplex: true),
              tol: tolC128,
            );

            final sC = arena<Float>(1);
            final uC = arena<ffi_blas.lapack_complex_float>(rows * rows);
            final vtC = arena<ffi_blas.lapack_complex_float>(cols * cols);
            expect(
              ffi_blas.LAPACKE_cgesvd(
                ffi_blas.LAPACK_ROW_MAJOR,
                lapackCharA,
                lapackCharA,
                rows,
                cols,
                allocLapackC64(arena, aC),
                cols,
                sC,
                uC,
                rows,
                vtC,
                cols,
                superbS,
              ),
              equals(0),
            );
            expectClose(
              sC.value,
              frobeniusNorm(aC, rows, cols, isComplex: true),
              tol: tolC64,
            );
          });

          // High-level gesvd path (divideAndConquer: false)
          final hl64 = svd(
            Matrix.fromList(rows, cols, a64),
            divideAndConquer: false,
          );
          expectClose(
            hl64.singularValues[0],
            frobeniusNorm(a64, rows, cols),
            tol: tolF64,
          );
          final hl32 = svdF32(
            MatrixF32.fromList(rows, cols, a32),
            divideAndConquer: false,
          );
          expectClose(
            hl32.singularValues[0],
            frobeniusNorm(a32, rows, cols),
            tol: tolF32,
          );
          final hlZ = svdC128(
            MatrixC128.fromList(rows, cols, aZ),
            divideAndConquer: false,
          );
          expectClose(
            hlZ.singularValues[0],
            frobeniusNorm(aZ, rows, cols, isComplex: true),
            tol: tolC128,
          );
          final hlC = svdC64(
            MatrixC64.fromList(rows, cols, aC),
            divideAndConquer: false,
          );
          expectClose(
            hlC.singularValues[0],
            frobeniusNorm(aC, rows, cols, isComplex: true),
            tol: tolC64,
          );
        }
      },
    );

    test(
      '[F10] raw LAPACKE_dgesdd jobz=\'N\' (singular values only) in row-major (ldvt>=n) and col-major vs full SVD',
      () {
        const rows = 5;
        const cols = 4;
        final aRow = genWellConditionedF64(rows, cols, 3060);
        final aCol = convertLayout(
          aRow,
          rows,
          cols,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final fullS = svd(Matrix.fromList(rows, cols, aRow)).singularValues;

        using((arena) {
          final sRow = arena<Double>(cols);
          final dummy = arena<Double>(1);
          // Per lapacke_dgesdd_work.c:76, row-major requires ldvt >= n even when jobz == 'N'!
          expect(
            ffi_blas.LAPACKE_dgesdd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              rows,
              cols,
              allocF64(arena, aRow),
              cols,
              sRow,
              dummy,
              1,
              dummy,
              cols,
            ),
            equals(0),
          );
          expectCloseList(readF64(sRow, cols), fullS, tol: tolF64);

          final sCol = arena<Double>(cols);
          expect(
            ffi_blas.LAPACKE_dgesdd(
              ffi_blas.LAPACK_COL_MAJOR,
              lapackCharN,
              rows,
              cols,
              allocF64(arena, aCol),
              rows,
              sCol,
              dummy,
              1,
              dummy,
              1,
            ),
            equals(0),
          );
          expectCloseList(readF64(sCol, cols), fullS, tol: tolF64);
        });
      },
    );

    test(
      '[F10] gelsd underdetermined system (m=3 < n=6, nrhs=2) verifying max(m,n) RHS buffer & min-norm solution (f32/f64/c64/c128)',
      () {
        final exp64 = oracleFloat64List(oracle.byKey('under64'), 'x');
        final exp32 = oracleFloat64List(oracle.byKey('under32'), 'x');
        final expZ = oracleFloat64List(oracle.byKey('underZ'), 'x');
        final expC = oracleFloat64List(oracle.byKey('underC'), 'x');

        // Raw LAPACKE_*gelsd with zeroed max(m, n) * nrhs buffer (required by lapacke_dgelsd.c NaN check).
        using((arena) {
          final maxMn = math.max(mUnder, nUnder);
          final bBuf64 = arena<Double>(
            maxMn * nrhs,
          ); // calloc -> zero-initialized!
          bBuf64.asTypedList(mUnder * nrhs).setAll(0, bUnder64);
          final s64 = arena<Double>(mUnder);
          final rank = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_dgelsd(
              ffi_blas.LAPACK_ROW_MAJOR,
              mUnder,
              nUnder,
              nrhs,
              allocF64(arena, aUnder64),
              nUnder,
              bBuf64,
              nrhs,
              s64,
              -1.0,
              rank,
            ),
            equals(0),
          );
          expect(rank.value, equals(mUnder));
          final rawX64 = readF64(bBuf64, nUnder * nrhs);
          expectCloseList(rawX64, exp64, tol: tolF64);
          // Exact interpolation A*X == B for full-row-rank underdetermined system.
          expectCloseList(
            matMul(aUnder64, mUnder, nUnder, rawX64, nrhs),
            bUnder64,
            tol: tolF64,
          );

          final bBufZ = arena<ffi_blas.lapack_complex_double>(maxMn * nrhs);
          bBufZ
              .cast<Double>()
              .asTypedList(2 * mUnder * nrhs)
              .setAll(0, bUnderZ);
          expect(
            ffi_blas.LAPACKE_zgelsd(
              ffi_blas.LAPACK_ROW_MAJOR,
              mUnder,
              nUnder,
              nrhs,
              allocLapackC128(arena, aUnderZ),
              nUnder,
              bBufZ,
              nrhs,
              s64,
              -1.0,
              rank,
            ),
            equals(0),
          );
          expectCloseComplexList(
            readLapackC128(bBufZ, nUnder * nrhs),
            expZ,
            tol: tolC128,
          );
        });

        // High-level lstsq across all 4 dtypes.
        expectCloseList(
          lstsq(
            Matrix.fromList(mUnder, nUnder, aUnder64),
            Matrix.fromList(mUnder, nrhs, bUnder64),
          ).x.toList(),
          exp64,
          tol: tolF64,
        );
        expectCloseList(
          lstsqF32(
            MatrixF32.fromList(mUnder, nUnder, aUnder32),
            MatrixF32.fromList(mUnder, nrhs, bUnder32),
          ).x.toList(),
          exp32,
          tol: tolF32,
        );
        expectCloseComplexList(
          lstsqC128(
            MatrixC128.fromList(mUnder, nUnder, aUnderZ),
            MatrixC128.fromList(mUnder, nrhs, bUnderZ),
          ).x.toList(),
          expZ,
          tol: tolC128,
        );
        expectCloseComplexList(
          lstsqC64(
            MatrixC64.fromList(mUnder, nUnder, aUnderC),
            MatrixC64.fromList(mUnder, nrhs, bUnderC),
          ).x.toList(),
          expC,
          tol: tolC64,
        );
      },
    );

    test(
      '[F10] gelsd rank-deficient rectangular system (6x4, rank=2) verifies exact rank, singular values, and min-norm solution',
      () {
        final exp = oracle.byKey('rankDef');
        final res = lstsq(
          Matrix.fromList(6, 4, aRankDef),
          Matrix.fromList(6, 2, bRankDef),
        );
        expect(res.rank, equals(2));
        expect(res.rank, equals(oracleInt(exp, 'rank')));
        expectCloseList(
          res.singularValues,
          oracleFloat64List(exp, 's'),
          tol: tolF64,
        );
        expectCloseList(
          res.x.toList(),
          oracleFloat64List(exp, 'x'),
          tol: tolF64,
        );
        expectLstsqOptimality(
          aRankDef,
          res.x.toList(),
          bRankDef,
          6,
          4,
          2,
          tol: tolF64,
        );
      },
    );

    test(
      '[F10] geev non-symmetric real matrix with complex conjugate pairs in BOTH row-major and col-major (sgeev & dgeev)',
      () {
        const n = 5;
        final aRow64 = genNonSymmetricComplexEigsF64(
          n,
          3070,
          layout: MatrixLayout.rowMajor,
        );
        final aCol64 = convertLayout(
          aRow64,
          n,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final aRow32 = Float32List.fromList(aRow64);
        final aCol32 = Float32List.fromList(aCol64);

        using((arena) {
          for (final layout in MatrixLayout.values) {
            final lCode = lapackLayout(layout);
            final a64 = layout == MatrixLayout.rowMajor ? aRow64 : aCol64;
            final wr = arena<Double>(n);
            final wi = arena<Double>(n);
            final vl = arena<Double>(1);
            final vr = arena<Double>(n * n);
            expect(
              ffi_blas.LAPACKE_dgeev(
                lCode,
                lapackCharN,
                lapackCharV,
                n,
                allocF64(arena, a64),
                n,
                wr,
                wi,
                vl,
                1,
                vr,
                n,
              ),
              equals(0),
            );
            final wiList = readF64(wi, n);
            // Confirm genuine complex conjugate eigenvalues exist.
            expect(wiList.any((v) => v.abs() > 1.0), isTrue);
            final wC = Float64List(2 * n);
            for (var i = 0; i < n; i++) {
              wC[2 * i] = wr[i];
              wC[2 * i + 1] = wiList[i];
            }
            final vrUnpacked = unpackRealGeevEigenvectors(
              readF64(vr, n * n),
              wiList,
              n,
              layout: layout,
            );
            expectGeneralEigInvariants(
              a64,
              wC,
              vrUnpacked,
              n,
              layoutA: layout,
              layoutVr: MatrixLayout.rowMajor,
              isAComplex: false,
              tol: tolC128,
            );

            final a32 = layout == MatrixLayout.rowMajor ? aRow32 : aCol32;
            final wrS = arena<Float>(n);
            final wiS = arena<Float>(n);
            final vlS = arena<Float>(1);
            final vrS = arena<Float>(n * n);
            expect(
              ffi_blas.LAPACKE_sgeev(
                lCode,
                lapackCharN,
                lapackCharV,
                n,
                allocF32(arena, a32),
                n,
                wrS,
                wiS,
                vlS,
                1,
                vrS,
                n,
              ),
              equals(0),
            );
            final wiSList = readF32(wiS, n);
            final wSC = Float64List(2 * n);
            for (var i = 0; i < n; i++) {
              wSC[2 * i] = wrS[i];
              wSC[2 * i + 1] = wiSList[i];
            }
            final vrSUnpacked = unpackRealGeevEigenvectors(
              readF32(vrS, n * n),
              wiSList,
              n,
              layout: layout,
            );
            expectGeneralEigInvariants(
              a32,
              wSC,
              vrSUnpacked,
              n,
              layoutA: layout,
              layoutVr: MatrixLayout.rowMajor,
              isAComplex: false,
              tol: tolC64,
            );
          }
        });
      },
    );

    test(
      '[F10] syevd and heevd with repeated (degenerate) eigenvalues verify exact spectrum & orthonormal eigenspace',
      () {
        const expectedReal = [-3.0, -3.0, 1.5, 1.5, 1.5, 4.0];
        final symRep = genRepeatedEigMatrixF64(
          expectedReal,
          3080,
          symmetric: true,
        );
        final resReal = eigh(Matrix.fromList(6, 6, symRep));
        expectCloseList(resReal.eigenvalues, expectedReal, tol: tolF64);
        expectSymEigInvariants(
          symRep,
          resReal.eigenvalues,
          resReal.eigenvectors!.toList(),
          6,
          tol: tolF64,
        );

        const expectedHerm = [-2.0, -2.0, 3.5, 3.5, 5.0];
        final hemRep = genRepeatedEigMatrixC128(expectedHerm, 3081);
        final resHerm = eighC128(MatrixC128.fromList(5, 5, hemRep));
        expectCloseList(resHerm.eigenvalues, expectedHerm, tol: tolC128);
        expectSymEigInvariants(
          hemRep,
          resHerm.eigenvalues,
          resHerm.eigenvectors!.toList(),
          5,
          isComplex: true,
          tol: tolC128,
        );
      },
    );

    test(
      '[F10] geev with repeated eigenvalues and negative/zero eigenvalues (raw & high-level, real & complex)',
      () {
        const eigVals = [-2.5, -2.5, 0.0, 3.0, 3.0];
        final aNonSym = genRepeatedEigMatrixF64(
          eigVals,
          3090,
          symmetric: false,
        );
        final expectedComplex = Float64List(10);
        for (var i = 0; i < 5; i++) {
          expectedComplex[2 * i] = eigVals[i];
        }

        final hlRes = eig(Matrix.fromList(5, 5, aNonSym));
        final gotW = complex128ListToInterleaved(hlRes.eigenvalues);
        expectComplexEigenvaluesClose(gotW, expectedComplex, tol: tolC128);
        expectGeneralEigInvariants(
          aNonSym,
          gotW,
          hlRes.rightEigenvectors!.toList(),
          5,
          isAComplex: false,
          tol: tolC128,
        );

        // Complex Hermitian with repeated & zero eigenvalues via raw zgeev.
        final zMat = genRepeatedEigMatrixC128(eigVals, 3091);
        using((arena) {
          final wZ = arena<ffi_blas.lapack_complex_double>(5);
          final vlZ = arena<ffi_blas.lapack_complex_double>(1);
          final vrZ = arena<ffi_blas.lapack_complex_double>(25);
          expect(
            ffi_blas.LAPACKE_zgeev(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              5,
              allocLapackC128(arena, zMat),
              5,
              wZ,
              vlZ,
              1,
              vrZ,
              5,
            ),
            equals(0),
          );
          final gotZ = readLapackC128(wZ, 5);
          expectComplexEigenvaluesClose(gotZ, expectedComplex, tol: tolC128);
          expectGeneralEigInvariants(
            zMat,
            gotZ,
            readLapackC128(vrZ, 25),
            5,
            isAComplex: true,
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F10] 1x1 decomposition edge cases across qr, gesdd, gesvd, syevd, heevd, geev, gelsd',
      () {
        final a1 = Matrix.fromList(1, 1, Float64List.fromList([-5.0]));
        final b1 = Matrix.fromList(1, 1, Float64List.fromList([15.0]));
        final h1 = MatrixC128.fromList(1, 1, Float64List.fromList([7.0, 0.0]));

        final qr1 = qr(a1);
        expectQrInvariants(
          [-5.0],
          qr1.q.toList(),
          qr1.r.toList(),
          1,
          1,
          tol: tolF64,
        );

        final svdDd = svd(a1, divideAndConquer: true);
        expectClose(svdDd.singularValues[0], 5.0, tol: tolF64);
        final svdVd = svd(a1, divideAndConquer: false);
        expectClose(svdVd.singularValues[0], 5.0, tol: tolF64);

        final eigh1 = eigh(a1);
        expectClose(eigh1.eigenvalues[0], -5.0, tol: tolF64);
        final heevd1 = eighC128(h1);
        expectClose(heevd1.eigenvalues[0], 7.0, tol: tolC128);

        final eig1 = eig(a1);
        expectCloseComplex(
          eig1.eigenvalues[0].real,
          eig1.eigenvalues[0].imag,
          -5.0,
          0.0,
          tol: tolC128,
        );

        final ls1 = lstsq(a1, b1);
        expect(ls1.rank, equals(1));
        expectClose(ls1.x.toList()[0], -3.0, tol: tolF64);
      },
    );

    test(
      '[F10] raw LAPACKE_dgeqrf, dgesdd, dsyevd, dgeev, dgelsd with non-unit lda/ldb preserve sentinel padding',
      () {
        const n = 4;
        const lda = 7;
        const ldb = 5;
        final aPad = packWithPaddingF64(
          genWellConditionedF64(n, n, 3100),
          n,
          n,
          MatrixLayout.rowMajor,
          lda,
        );
        final spdPad = packWithPaddingF64(
          genSpdF64(n, 3101),
          n,
          n,
          MatrixLayout.rowMajor,
          lda,
        );
        final bPad = packWithPaddingF64(
          genWellConditionedF64(n, 2, 3102),
          n,
          2,
          MatrixLayout.rowMajor,
          ldb,
        );

        using((arena) {
          final aQr = allocF64(arena, aPad);
          expect(
            ffi_blas.LAPACKE_dgeqrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aQr,
              lda,
              arena<Double>(n),
            ),
            equals(0),
          );
          expectUntouchedPadding(
            readF64(aQr, aPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );

          final aSvd = allocF64(arena, aPad);
          final uPad = packWithPaddingF64(
            Float64List(n * n),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );
          final uPtr = allocF64(arena, uPad);
          expect(
            ffi_blas.LAPACKE_dgesdd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharA,
              n,
              n,
              aSvd,
              lda,
              arena<Double>(n),
              uPtr,
              lda,
              arena<Double>(n * n),
              n,
            ),
            equals(0),
          );
          expectUntouchedPadding(
            readF64(aSvd, aPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );
          expectUntouchedPadding(
            readF64(uPtr, uPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );

          final aEig = allocF64(arena, spdPad);
          expect(
            ffi_blas.LAPACKE_dsyevd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharL,
              n,
              aEig,
              lda,
              arena<Double>(n),
            ),
            equals(0),
          );
          expectUntouchedPadding(
            readF64(aEig, spdPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );

          final aGeev = allocF64(arena, aPad);
          final vrPad = packWithPaddingF64(
            Float64List(n * n),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );
          final vrPtr = allocF64(arena, vrPad);
          expect(
            ffi_blas.LAPACKE_dgeev(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              n,
              aGeev,
              lda,
              arena<Double>(n),
              arena<Double>(n),
              arena<Double>(1),
              1,
              vrPtr,
              lda,
            ),
            equals(0),
          );
          expectUntouchedPadding(
            readF64(aGeev, aPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );
          expectUntouchedPadding(
            readF64(vrPtr, vrPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );

          final aLs = allocF64(arena, aPad);
          final bLs = allocF64(arena, bPad);
          expect(
            ffi_blas.LAPACKE_dgelsd(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              2,
              aLs,
              lda,
              bLs,
              ldb,
              arena<Double>(n),
              -1.0,
              arena<Int32>(1),
            ),
            equals(0),
          );
          expectUntouchedPadding(
            readF64(aLs, aPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );
          expectUntouchedPadding(
            readF64(bLs, bPad.length),
            n,
            2,
            MatrixLayout.rowMajor,
            ldb,
          );
        });
      },
    );

    test(
      '[F10] syevd and heevd jobz=\'N\' (eigenvalues only) matches jobz=\'V\' eigenvalues identically (Upper & Lower)',
      () {
        const n = 5;
        final sym = genSymmetricIndefiniteF64(n, 3110);
        final hem = genHermitianIndefiniteC128(n, 3111);
        final refSym = eigh(Matrix.fromList(n, n, sym)).eigenvalues;
        final refHem = eighC128(MatrixC128.fromList(n, n, hem)).eigenvalues;

        using((arena) {
          for (final uplo in [lapackCharL, lapackCharU]) {
            final wD = arena<Double>(n);
            expect(
              ffi_blas.LAPACKE_dsyevd(
                ffi_blas.LAPACK_ROW_MAJOR,
                lapackCharN,
                uplo,
                n,
                allocF64(arena, sym),
                n,
                wD,
              ),
              equals(0),
            );
            expectCloseList(readF64(wD, n), refSym, tol: tolF64);

            final wZ = arena<Double>(n);
            expect(
              ffi_blas.LAPACKE_zheevd(
                ffi_blas.LAPACK_ROW_MAJOR,
                lapackCharN,
                uplo,
                n,
                allocLapackC128(arena, hem),
                n,
                wZ,
              ),
              equals(0),
            );
            expectCloseList(readF64(wZ, n), refHem, tol: tolC128);
          }
        });
      },
    );

    test(
      '[F10] gelsd explicit rcond cutoff truncates small singular values and lowers reported rank deterministically',
      () {
        // Construct 6x4 matrix with exact known singular values [10.0, 5.0, 1e-3, 1e-6].
        final aData = Float64List(6 * 4);
        aData[0 * 4 + 0] = 10.0;
        aData[1 * 4 + 1] = 5.0;
        aData[2 * 4 + 2] = 1e-3;
        aData[3 * 4 + 3] = 1e-6;
        final bData = Float64List.fromList([20.0, 15.0, 2e-3, 3e-6, 1.0, -1.0]);

        final tight = lstsq(
          Matrix.fromList(6, 4, aData),
          Matrix.fromList(6, 1, bData),
          rcond: 1e-2,
        );
        expect(tight.rank, equals(2));
        expectCloseList(tight.x.toList(), [2.0, 3.0, 0.0, 0.0], tol: tolF64);

        final loose = lstsq(
          Matrix.fromList(6, 4, aData),
          Matrix.fromList(6, 1, bData),
          rcond: 1e-8,
        );
        expect(loose.rank, equals(4));
        expectCloseList(loose.x.toList(), [2.0, 3.0, 2.0, 3.0], tol: tolF64);
      },
    );
  });
}
