@Tags(['tier2'])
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
  const n = 5;
  const ldaPad = 8;

  final a64 = genWellConditionedF64(m, n, 2701);
  final a64Pad = packWithPaddingF64(a64, m, n, MatrixLayout.rowMajor, ldaPad);
  final xLogN = genVectorF64(n, 2702);
  final yLogM = genVectorF64(m, 2703);
  final xStrided = buildStridedVectorF64(xLogN, 2);
  final yStrided = buildStridedVectorF64(yLogM, -2);

  final tri64Pad = packWithPaddingF64(
    genTriangularF64(n, 2710, triangle: Triangle.lower),
    n,
    n,
    MatrixLayout.rowMajor,
    ldaPad,
  );
  final xTrsvNeg = buildStridedVectorF64(xLogN, -2);

  final gerA64Pad = packWithPaddingF64(
    a64,
    m,
    n,
    MatrixLayout.rowMajor,
    ldaPad,
  );
  final gerXNeg = buildStridedVectorF64(yLogM, -2);
  final gerYPos = buildStridedVectorF64(xLogN, 3);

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
      'alpha': 1.25,
      'a': toJsonDoubles(a64Pad),
      'lda': ldaPad,
      'x': toJsonDoubles(xStrided.buffer),
      'incx': 2,
      'beta': -0.5,
      'y': toJsonDoubles(yStrided.buffer),
      'incy': -2,
    }, key: 'gemv_pad');

    batch.add({
      'op': 'trsv',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'L',
      'trans': 'N',
      'diag': 'N',
      'n': n,
      'a': toJsonDoubles(tri64Pad),
      'lda': ldaPad,
      'x': toJsonDoubles(xTrsvNeg.buffer),
      'incx': -2,
    }, key: 'trsv_pad');

    batch.add({
      'op': 'ger',
      'dtype': 'f64',
      'layout': 'row',
      'm': m,
      'n': n,
      'alpha': 1.5,
      'x': toJsonDoubles(gerXNeg.buffer),
      'incx': -2,
      'y': toJsonDoubles(gerYPos.buffer),
      'incy': 3,
      'a': toJsonDoubles(gerA64Pad),
      'lda': ldaPad,
    }, key: 'ger_pad');

    oracle = await batch.run();
  });

  group('Tier 2 — BLAS Level 2 Boundary & Corner Cases [F7]', () {
    test(
      '[F7] gemv row-major vs col-major parity across NoTrans, Trans, ConjTrans (f64 & c128)',
      () {
        final a64Col = convertLayout(
          a64,
          m,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final aZRow = genWellConditionedC128(m, n, 2720);
        final aZCol = convertLayout(
          aZRow,
          m,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
          isComplex: true,
        );
        final xZM = genVectorC128(m, 2721);
        final xZN = genVectorC128(n, 2722);
        final yZM = genVectorC128(m, 2723);
        final yZN = genVectorC128(n, 2724);

        using((arena) {
          for (final isTrans in [false, true]) {
            final trans = isTrans
                ? ffi_blas.CBLAS_TRANSPOSE.CblasTrans
                : ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans;
            final xVec = isTrans ? yLogM : xLogN;
            final yInit = isTrans ? xLogN : yLogM;
            final yRow = allocF64(arena, yInit);
            final yCol = allocF64(arena, yInit);
            ffi_blas.cblas_dgemv(
              ffi_blas.CBLAS_ORDER.CblasRowMajor,
              trans,
              m,
              n,
              1.5,
              allocF64(arena, a64),
              n,
              allocF64(arena, xVec),
              1,
              -0.5,
              yRow,
              1,
            );
            ffi_blas.cblas_dgemv(
              ffi_blas.CBLAS_ORDER.CblasColMajor,
              trans,
              m,
              n,
              1.5,
              allocF64(arena, a64Col),
              m,
              allocF64(arena, xVec),
              1,
              -0.5,
              yCol,
              1,
            );
            expectCloseList(
              readF64(yRow, yInit.length),
              readF64(yCol, yInit.length),
              tol: tolF64,
            );
          }

          final alphaZ = allocScalarC128(arena, 1.25, -0.5);
          final betaZ = allocScalarC128(arena, 0.5, 0.25);
          for (final mode in Transpose.values) {
            final trans = switch (mode) {
              Transpose.noTrans => ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
              Transpose.trans => ffi_blas.CBLAS_TRANSPOSE.CblasTrans,
              Transpose.conjTrans => ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            };
            final xVec = mode == Transpose.noTrans ? xZN : xZM;
            final yInit = mode == Transpose.noTrans ? yZM : yZN;
            final yRow = allocC128(arena, yInit);
            final yCol = allocC128(arena, yInit);
            ffi_blas.cblas_zgemv(
              ffi_blas.CBLAS_ORDER.CblasRowMajor,
              trans,
              m,
              n,
              alphaZ,
              allocC128(arena, aZRow).cast<Void>(),
              n,
              allocC128(arena, xVec).cast<Void>(),
              1,
              betaZ,
              yRow.cast<Void>(),
              1,
            );
            ffi_blas.cblas_zgemv(
              ffi_blas.CBLAS_ORDER.CblasColMajor,
              trans,
              m,
              n,
              alphaZ,
              allocC128(arena, aZCol).cast<Void>(),
              m,
              allocC128(arena, xVec).cast<Void>(),
              1,
              betaZ,
              yCol.cast<Void>(),
              1,
            );
            expectCloseComplexList(
              readF64(yRow, yInit.length),
              readF64(yCol, yInit.length),
              tol: tolC128,
            );
          }
        });
      },
    );

    test(
      '[F7] gemv non-unit lda > minLd with sentinel padding + incx=2, incy=-2 preserving all sentinels',
      () {
        using((arena) {
          final aPtr = allocF64(arena, a64Pad);
          final yPtr = allocF64(arena, yStrided.buffer);
          ffi_blas.cblas_dgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            1.25,
            aPtr,
            ldaPad,
            allocF64(arena, xStrided.buffer),
            2,
            -0.5,
            yPtr,
            -2,
          );
          expectUntouchedPadding(
            readF64(aPtr, a64Pad.length),
            m,
            n,
            MatrixLayout.rowMajor,
            ldaPad,
          );
          final yOut = readF64(yPtr, yStrided.buffer.length);
          expectUntouchedVectorSlots(yOut, yStrided.activeSlots);
          expectCloseList(
            yOut,
            oracleFloat64List(oracle.byKey('gemv_pad'), 'y'),
            tol: tolF64,
          );
        });
      },
    );

    test(
      '[F7] gemv alpha=0, beta=0 (zeroes active y, preserves skipped slots) and alpha=0, beta=1 (preserves y)',
      () {
        using((arena) {
          final yZero = allocF64(arena, yStrided.buffer);
          ffi_blas.cblas_dgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            0.0,
            allocF64(arena, a64),
            n,
            allocF64(arena, xStrided.buffer),
            2,
            0.0,
            yZero,
            -2,
          );
          final outZero = readF64(yZero, yStrided.buffer.length);
          expectUntouchedVectorSlots(outZero, yStrided.activeSlots);
          for (final slot in yStrided.activeSlots) {
            expect(outZero[slot], equals(0.0));
          }

          final yKeep = allocF64(arena, yStrided.buffer);
          ffi_blas.cblas_dgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            0.0,
            allocF64(arena, a64),
            n,
            allocF64(arena, xStrided.buffer),
            2,
            1.0,
            yKeep,
            -2,
          );
          expect(
            readF64(yKeep, yStrided.buffer.length),
            equals(yStrided.buffer),
          );
        });
      },
    );

    test(
      '[F7] trmv and trsv Diagonal.unit ignores sentinel garbage on diagonal and untouched opposite triangle',
      () {
        final unitClean = genTriangularF64(
          n,
          2730,
          triangle: Triangle.upper,
          diag: Diagonal.unit,
          fillGarbageInIgnored: false,
        );
        final unitDirty = genTriangularF64(
          n,
          2730,
          triangle: Triangle.upper,
          diag: Diagonal.unit,
          fillGarbageInIgnored: true,
        );
        using((arena) {
          final xClean = allocF64(arena, xLogN);
          final xDirty = allocF64(arena, xLogN);
          ffi_blas.cblas_dtrmv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasUnit,
            n,
            allocF64(arena, unitClean),
            n,
            xClean,
            1,
          );
          ffi_blas.cblas_dtrmv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasUnit,
            n,
            allocF64(arena, unitDirty),
            n,
            xDirty,
            1,
          );
          expectCloseList(readF64(xDirty, n), readF64(xClean, n), tol: tolF64);

          // Now invert via trsv with dirty matrix -> recovers exact xLogN!
          ffi_blas.cblas_dtrsv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasUnit,
            n,
            allocF64(arena, unitDirty),
            n,
            xDirty,
            1,
          );
          expectCloseList(readF64(xDirty, n), xLogN, tol: tolF64);
        });
      },
    );

    test(
      '[F7] trmv and trsv row-major vs col-major parity across Upper/Lower x NoTrans/Trans/ConjTrans (f32/f64/c64/c128)',
      () {
        using((arena) {
          for (final tri in [Triangle.upper, Triangle.lower]) {
            final uplo = tri == Triangle.upper
                ? ffi_blas.CBLAS_UPLO.CblasUpper
                : ffi_blas.CBLAS_UPLO.CblasLower;
            final aRow64 = genTriangularF64(n, 2740 + tri.index, triangle: tri);
            final aCol64 = convertLayout(
              aRow64,
              n,
              n,
              MatrixLayout.rowMajor,
              MatrixLayout.colMajor,
            );
            final aRow32 = Float32List.fromList(aRow64);
            final aCol32 = Float32List.fromList(aCol64);
            final aRowZ = genTriangularC128(n, 2750 + tri.index, triangle: tri);
            final aColZ = convertLayout(
              aRowZ,
              n,
              n,
              MatrixLayout.rowMajor,
              MatrixLayout.colMajor,
              isComplex: true,
            );
            final aRowC = Float32List.fromList(aRowZ);
            final aColC = Float32List.fromList(aColZ);

            for (final tr in Transpose.values) {
              final trans = switch (tr) {
                Transpose.noTrans => ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
                Transpose.trans => ffi_blas.CBLAS_TRANSPOSE.CblasTrans,
                Transpose.conjTrans => ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
              };
              if (tr != Transpose.conjTrans) {
                final xR = allocF64(arena, xLogN);
                final xC = allocF64(arena, xLogN);
                ffi_blas.cblas_dtrmv(
                  ffi_blas.CBLAS_ORDER.CblasRowMajor,
                  uplo,
                  trans,
                  ffi_blas.CBLAS_DIAG.CblasNonUnit,
                  n,
                  allocF64(arena, aRow64),
                  n,
                  xR,
                  1,
                );
                ffi_blas.cblas_dtrmv(
                  ffi_blas.CBLAS_ORDER.CblasColMajor,
                  uplo,
                  trans,
                  ffi_blas.CBLAS_DIAG.CblasNonUnit,
                  n,
                  allocF64(arena, aCol64),
                  n,
                  xC,
                  1,
                );
                expectCloseList(readF64(xR, n), readF64(xC, n), tol: tolF64);

                final sR = allocF32(arena, Float32List.fromList(xLogN));
                final sC = allocF32(arena, Float32List.fromList(xLogN));
                ffi_blas.cblas_strsv(
                  ffi_blas.CBLAS_ORDER.CblasRowMajor,
                  uplo,
                  trans,
                  ffi_blas.CBLAS_DIAG.CblasNonUnit,
                  n,
                  allocF32(arena, aRow32),
                  n,
                  sR,
                  1,
                );
                ffi_blas.cblas_strsv(
                  ffi_blas.CBLAS_ORDER.CblasColMajor,
                  uplo,
                  trans,
                  ffi_blas.CBLAS_DIAG.CblasNonUnit,
                  n,
                  allocF32(arena, aCol32),
                  n,
                  sC,
                  1,
                );
                expectCloseList(readF32(sR, n), readF32(sC, n), tol: tolF32);
              }
              final zVec = genVectorC128(n, 2760);
              final zR = allocC128(arena, zVec);
              final zC = allocC128(arena, zVec);
              ffi_blas.cblas_ztrsv(
                ffi_blas.CBLAS_ORDER.CblasRowMajor,
                uplo,
                trans,
                ffi_blas.CBLAS_DIAG.CblasNonUnit,
                n,
                allocC128(arena, aRowZ).cast<Void>(),
                n,
                zR.cast<Void>(),
                1,
              );
              ffi_blas.cblas_ztrsv(
                ffi_blas.CBLAS_ORDER.CblasColMajor,
                uplo,
                trans,
                ffi_blas.CBLAS_DIAG.CblasNonUnit,
                n,
                allocC128(arena, aColZ).cast<Void>(),
                n,
                zC.cast<Void>(),
                1,
              );
              expectCloseComplexList(
                readF64(zR, 2 * n),
                readF64(zC, 2 * n),
                tol: tolC128,
              );

              final cVec = Float32List.fromList(zVec);
              final cR = allocC64(arena, cVec);
              final cC = allocC64(arena, cVec);
              ffi_blas.cblas_ctrmv(
                ffi_blas.CBLAS_ORDER.CblasRowMajor,
                uplo,
                trans,
                ffi_blas.CBLAS_DIAG.CblasNonUnit,
                n,
                allocC64(arena, aRowC).cast<Void>(),
                n,
                cR.cast<Void>(),
                1,
              );
              ffi_blas.cblas_ctrmv(
                ffi_blas.CBLAS_ORDER.CblasColMajor,
                uplo,
                trans,
                ffi_blas.CBLAS_DIAG.CblasNonUnit,
                n,
                allocC64(arena, aColC).cast<Void>(),
                n,
                cC.cast<Void>(),
                1,
              );
              expectCloseComplexList(
                readF32(cR, 2 * n),
                readF32(cC, 2 * n),
                tol: tolC64,
              );
            }
          }
        });
      },
    );

    test(
      '[F7] trsv non-unit lda with sentinel padding and negative stride incx=-2 preserves all sentinels',
      () {
        using((arena) {
          final aPtr = allocF64(arena, tri64Pad);
          final xPtr = allocF64(arena, xTrsvNeg.buffer);
          ffi_blas.cblas_dtrsv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            aPtr,
            ldaPad,
            xPtr,
            -2,
          );
          expectUntouchedPadding(
            readF64(aPtr, tri64Pad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            ldaPad,
          );
          final outX = readF64(xPtr, xTrsvNeg.buffer.length);
          expectUntouchedVectorSlots(outX, xTrsvNeg.activeSlots);
          expectCloseList(
            outX,
            oracleFloat64List(oracle.byKey('trsv_pad'), 'x'),
            tol: tolF64,
          );
        });
      },
    );

    test(
      '[F7] ger, geru, gerc row-major vs col-major parity with non-unit lda, incx=-2, incy=3 preserving padding sentinels',
      () {
        final colLd = m + 3;
        final aColPad = packWithPaddingF64(
          convertLayout(
            a64,
            m,
            n,
            MatrixLayout.rowMajor,
            MatrixLayout.colMajor,
          ),
          m,
          n,
          MatrixLayout.colMajor,
          colLd,
        );
        final aZRow = genWellConditionedC128(m, n, 2770);
        final aZCol = convertLayout(
          aZRow,
          m,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
          isComplex: true,
        );
        final xZ = buildStridedVectorF64(
          genVectorC128(m, 2771),
          -2,
          isComplex: true,
        );
        final yZ = buildStridedVectorF64(
          genVectorC128(n, 2772),
          3,
          isComplex: true,
        );

        using((arena) {
          final aRowPtr = allocF64(arena, gerA64Pad);
          ffi_blas.cblas_dger(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            m,
            n,
            1.5,
            allocF64(arena, gerXNeg.buffer),
            -2,
            allocF64(arena, gerYPos.buffer),
            3,
            aRowPtr,
            ldaPad,
          );
          final outRow = readF64(aRowPtr, gerA64Pad.length);
          expectUntouchedPadding(outRow, m, n, MatrixLayout.rowMajor, ldaPad);
          expectCloseList(
            outRow,
            oracleFloat64List(oracle.byKey('ger_pad'), 'a'),
            tol: tolF64,
          );

          final aColPtr = allocF64(arena, aColPad);
          ffi_blas.cblas_dger(
            ffi_blas.CBLAS_ORDER.CblasColMajor,
            m,
            n,
            1.5,
            allocF64(arena, gerXNeg.buffer),
            -2,
            allocF64(arena, gerYPos.buffer),
            3,
            aColPtr,
            colLd,
          );
          final outCol = readF64(aColPtr, aColPad.length);
          expectUntouchedPadding(outCol, m, n, MatrixLayout.colMajor, colLd);
          final colAsRow = convertLayout(
            extractActiveSubmatrix(outCol, m, n, MatrixLayout.colMajor, colLd),
            m,
            n,
            MatrixLayout.colMajor,
            MatrixLayout.rowMajor,
          );
          expectCloseList(
            colAsRow,
            extractActiveSubmatrix(outRow, m, n, MatrixLayout.rowMajor, ldaPad),
            tol: tolF64,
          );

          // Complex geru & gerc row vs col parity.
          final alphaZ = allocScalarC128(arena, 0.75, -1.25);
          final zuRow = allocC128(arena, aZRow);
          final zuCol = allocC128(arena, aZCol);
          ffi_blas.cblas_zgeru(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            m,
            n,
            alphaZ,
            allocC128(arena, xZ.buffer).cast<Void>(),
            -2,
            allocC128(arena, yZ.buffer).cast<Void>(),
            3,
            zuRow.cast<Void>(),
            n,
          );
          ffi_blas.cblas_zgeru(
            ffi_blas.CBLAS_ORDER.CblasColMajor,
            m,
            n,
            alphaZ,
            allocC128(arena, xZ.buffer).cast<Void>(),
            -2,
            allocC128(arena, yZ.buffer).cast<Void>(),
            3,
            zuCol.cast<Void>(),
            m,
          );
          expectCloseComplexList(
            readF64(zuRow, 2 * m * n),
            convertLayout(
              readF64(zuCol, 2 * m * n),
              m,
              n,
              MatrixLayout.colMajor,
              MatrixLayout.rowMajor,
              isComplex: true,
            ),
            tol: tolC128,
          );

          final zcRow = allocC128(arena, aZRow);
          final zcCol = allocC128(arena, aZCol);
          ffi_blas.cblas_zgerc(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            m,
            n,
            alphaZ,
            allocC128(arena, xZ.buffer).cast<Void>(),
            -2,
            allocC128(arena, yZ.buffer).cast<Void>(),
            3,
            zcRow.cast<Void>(),
            n,
          );
          ffi_blas.cblas_zgerc(
            ffi_blas.CBLAS_ORDER.CblasColMajor,
            m,
            n,
            alphaZ,
            allocC128(arena, xZ.buffer).cast<Void>(),
            -2,
            allocC128(arena, yZ.buffer).cast<Void>(),
            3,
            zcCol.cast<Void>(),
            m,
          );
          expectCloseComplexList(
            readF64(zcRow, 2 * m * n),
            convertLayout(
              readF64(zcCol, 2 * m * n),
              m,
              n,
              MatrixLayout.colMajor,
              MatrixLayout.rowMajor,
              isComplex: true,
            ),
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F7] symv (f32, f64) and hemv (c64, c128) ignore garbage in opposite triangle and preserve non-unit lda padding',
      () {
        final spd = genSpdF64(n, 2780);
        final spdDirty = Float64List.fromList(spd);
        for (var r = 1; r < n; r++) {
          for (var c = 0; c < r; c++) {
            spdDirty[r * n + c] =
                sentinelReal; // poison strict lower while using Upper
          }
        }
        final spdDirtyPad = packWithPaddingF64(
          spdDirty,
          n,
          n,
          MatrixLayout.rowMajor,
          ldaPad,
        );

        final hpd = genHpdC128(n, 2781);
        final hpdDirty = Float64List.fromList(hpd);
        for (var r = 0; r < n; r++) {
          hpdDirty[(r * n + r) * 2 + 1] =
              sentinelImag; // imaginary diagonal must be ignored by hemv
          for (var c = r + 1; c < n; c++) {
            hpdDirty[(r * n + c) * 2] = sentinelReal;
            hpdDirty[(r * n + c) * 2 + 1] =
                sentinelImag; // poison strict upper while using Lower
          }
        }
        final hpdDirtyPad = packWithPaddingF64(
          hpdDirty,
          n,
          n,
          MatrixLayout.rowMajor,
          ldaPad,
          isComplex: true,
        );
        final xZ = genVectorC128(n, 2782);
        final yZInit = genVectorC128(n, 2783);

        using((arena) {
          final yClean = allocF64(arena, xLogN);
          final yDirty = allocF64(arena, xLogN);
          final aPadPtr = allocF64(arena, spdDirtyPad);
          ffi_blas.cblas_dsymv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            n,
            1.5,
            allocF64(arena, spd),
            n,
            allocF64(arena, xLogN),
            1,
            0.5,
            yClean,
            1,
          );
          ffi_blas.cblas_dsymv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            n,
            1.5,
            aPadPtr,
            ldaPad,
            allocF64(arena, xLogN),
            1,
            0.5,
            yDirty,
            1,
          );
          expectCloseList(readF64(yDirty, n), readF64(yClean, n), tol: tolF64);
          expectUntouchedPadding(
            readF64(aPadPtr, spdDirtyPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            ldaPad,
          );

          final yClean32 = allocF32(arena, Float32List.fromList(xLogN));
          final yDirty32 = allocF32(arena, Float32List.fromList(xLogN));
          ffi_blas.cblas_ssymv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            n,
            1.5,
            allocF32(arena, spd),
            n,
            allocF32(arena, xLogN),
            1,
            0.5,
            yClean32,
            1,
          );
          ffi_blas.cblas_ssymv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            n,
            1.5,
            allocF32(arena, spdDirty),
            n,
            allocF32(arena, xLogN),
            1,
            0.5,
            yDirty32,
            1,
          );
          expectCloseList(
            readF32(yDirty32, n),
            readF32(yClean32, n),
            tol: tolF32,
          );

          final yZClean = allocC128(arena, yZInit);
          final yZDirty = allocC128(arena, yZInit);
          final hPadPtr = allocC128(arena, hpdDirtyPad);
          final alpha = allocScalarC128(arena, 1.0, 0.5);
          final beta = allocScalarC128(arena, -0.5, 0.25);
          ffi_blas.cblas_zhemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            n,
            alpha,
            allocC128(arena, hpd).cast<Void>(),
            n,
            allocC128(arena, xZ).cast<Void>(),
            1,
            beta,
            yZClean.cast<Void>(),
            1,
          );
          ffi_blas.cblas_zhemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            n,
            alpha,
            hPadPtr.cast<Void>(),
            ldaPad,
            allocC128(arena, xZ).cast<Void>(),
            1,
            beta,
            yZDirty.cast<Void>(),
            1,
          );
          expectCloseComplexList(
            readF64(yZDirty, 2 * n),
            readF64(yZClean, 2 * n),
            tol: tolC128,
          );
          expectUntouchedPadding(
            readF64(hPadPtr, hpdDirtyPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            ldaPad,
            isComplex: true,
          );

          final yCClean = allocC64(arena, Float32List.fromList(yZInit));
          final yCDirty = allocC64(arena, Float32List.fromList(yZInit));
          final alphaC = allocScalarC64(arena, 1.0, 0.5);
          final betaC = allocScalarC64(arena, -0.5, 0.25);
          ffi_blas.cblas_chemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            n,
            alphaC,
            allocC64(arena, hpd).cast<Void>(),
            n,
            allocC64(arena, xZ).cast<Void>(),
            1,
            betaC,
            yCClean.cast<Void>(),
            1,
          );
          ffi_blas.cblas_chemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            n,
            alphaC,
            allocC64(arena, hpdDirty).cast<Void>(),
            n,
            allocC64(arena, xZ).cast<Void>(),
            1,
            betaC,
            yCDirty.cast<Void>(),
            1,
          );
          expectCloseComplexList(
            readF32(yCDirty, 2 * n),
            readF32(yCClean, 2 * n),
            tol: tolC64,
          );
        });
      },
    );

    test(
      '[F7] BLAS L2 1x1 matrix edge cases across gemv, trmv, trsv, ger, symv, hemv',
      () {
        using((arena) {
          final a1 = allocF64(arena, [4.0]);
          final x1 = allocF64(arena, [3.0]);
          final y1 = allocF64(arena, [2.0]);
          ffi_blas.cblas_dgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            1,
            1,
            2.0,
            a1,
            1,
            x1,
            1,
            0.5,
            y1,
            1,
          );
          expectClose(y1.value, 25.0, tol: tolF64); // 2*4*3 + 0.5*2

          final xt = allocF64(arena, [3.0]);
          ffi_blas.cblas_dtrmv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            1,
            a1,
            1,
            xt,
            1,
          );
          expectClose(xt.value, 12.0, tol: tolF64);
          ffi_blas.cblas_dtrsv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            1,
            a1,
            1,
            xt,
            1,
          );
          expectClose(xt.value, 3.0, tol: tolF64);

          final aGer = allocF64(arena, [1.0]);
          ffi_blas.cblas_dger(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            1,
            1,
            2.0,
            x1,
            1,
            y1,
            1,
            aGer,
            1,
          );
          expectClose(aGer.value, 1.0 + 2.0 * 3.0 * 25.0, tol: tolF64);

          final ySym = allocF64(arena, [1.0]);
          ffi_blas.cblas_dsymv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            1,
            2.0,
            a1,
            1,
            x1,
            1,
            3.0,
            ySym,
            1,
          );
          expectClose(ySym.value, 27.0, tol: tolF64);

          final h1 = allocC128(arena, [5.0, 99.0]); // imag diag ignored
          final xz1 = allocC128(arena, [2.0, -1.0]);
          final yz1 = allocC128(arena, [1.0, 1.0]);
          ffi_blas.cblas_zhemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasUpper,
            1,
            allocScalarC128(arena, 1.0, 0.0),
            h1.cast<Void>(),
            1,
            xz1.cast<Void>(),
            1,
            allocScalarC128(arena, 2.0, 0.0),
            yz1.cast<Void>(),
            1,
          );
          // 5*(2 - i) + 2*(1 + i) = 12 - 3i
          expectCloseComplex(yz1[0], yz1[1], 12.0, -3.0, tol: tolC128);
        });
      },
    );
  });
}
