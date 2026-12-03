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
  const k = 3;
  const n = 5;
  const padExtra = 3;

  final a64 = genWellConditionedF64(m, k, 2801);
  final b64 = genWellConditionedF64(k, n, 2802);
  final c64 = genWellConditionedF64(m, n, 2803);
  final a64Pad = packWithPaddingF64(
    a64,
    m,
    k,
    MatrixLayout.rowMajor,
    k + padExtra,
  );
  final b64Pad = packWithPaddingF64(
    b64,
    k,
    n,
    MatrixLayout.rowMajor,
    n + padExtra,
  );
  final c64Pad = packWithPaddingF64(
    c64,
    m,
    n,
    MatrixLayout.rowMajor,
    n + padExtra,
  );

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
      'alpha': 1.25,
      'a': toJsonDoubles(a64Pad),
      'lda': k + padExtra,
      'b': toJsonDoubles(b64Pad),
      'ldb': n + padExtra,
      'beta': -0.5,
      'c': toJsonDoubles(c64Pad),
      'ldc': n + padExtra,
    }, key: 'gemm_pad_f64');
    oracle = await batch.run();
  });

  group('Tier 2 — BLAS Level 3 Boundary & Corner Cases [F8]', () {
    test(
      '[F8] gemm row-major vs col-major parity across all 9 transpose combos (NoTrans/Trans/ConjTrans^2) for c128',
      () {
        const dimM = 3;
        const dimN = 4;
        const dimK = 5;
        final cInitRow = genWellConditionedC128(dimM, dimN, 2810);
        final cInitCol = convertLayout(
          cInitRow,
          dimM,
          dimN,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
          isComplex: true,
        );

        using((arena) {
          final alpha = allocScalarC128(arena, 1.25, -0.5);
          final beta = allocScalarC128(arena, -0.25, 0.75);

          for (final ta in Transpose.values) {
            final aRows = ta == Transpose.noTrans ? dimM : dimK;
            final aCols = ta == Transpose.noTrans ? dimK : dimM;
            final aRow = genWellConditionedC128(aRows, aCols, 2811 + ta.index);
            final aCol = convertLayout(
              aRow,
              aRows,
              aCols,
              MatrixLayout.rowMajor,
              MatrixLayout.colMajor,
              isComplex: true,
            );
            final transA = switch (ta) {
              Transpose.noTrans => ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
              Transpose.trans => ffi_blas.CBLAS_TRANSPOSE.CblasTrans,
              Transpose.conjTrans => ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
            };

            for (final tb in Transpose.values) {
              final bRows = tb == Transpose.noTrans ? dimK : dimN;
              final bCols = tb == Transpose.noTrans ? dimN : dimK;
              final bRow = genWellConditionedC128(
                bRows,
                bCols,
                2820 + tb.index,
              );
              final bCol = convertLayout(
                bRow,
                bRows,
                bCols,
                MatrixLayout.rowMajor,
                MatrixLayout.colMajor,
                isComplex: true,
              );
              final transB = switch (tb) {
                Transpose.noTrans => ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
                Transpose.trans => ffi_blas.CBLAS_TRANSPOSE.CblasTrans,
                Transpose.conjTrans => ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
              };

              final cRowPtr = allocC128(arena, cInitRow);
              final cColPtr = allocC128(arena, cInitCol);
              ffi_blas.cblas_zgemm(
                ffi_blas.CBLAS_ORDER.CblasRowMajor,
                transA,
                transB,
                dimM,
                dimN,
                dimK,
                alpha,
                allocC128(arena, aRow).cast<Void>(),
                aCols,
                allocC128(arena, bRow).cast<Void>(),
                bCols,
                beta,
                cRowPtr.cast<Void>(),
                dimN,
              );
              ffi_blas.cblas_zgemm(
                ffi_blas.CBLAS_ORDER.CblasColMajor,
                transA,
                transB,
                dimM,
                dimN,
                dimK,
                alpha,
                allocC128(arena, aCol).cast<Void>(),
                aRows,
                allocC128(arena, bCol).cast<Void>(),
                bRows,
                beta,
                cColPtr.cast<Void>(),
                dimM,
              );
              final colAsRow = convertLayout(
                readF64(cColPtr, 2 * dimM * dimN),
                dimM,
                dimN,
                MatrixLayout.colMajor,
                MatrixLayout.rowMajor,
                isComplex: true,
              );
              expectCloseComplexList(
                readF64(cRowPtr, 2 * dimM * dimN),
                colAsRow,
                tol: tolC128,
                reason: 'zgemm parity failed for transA=$ta transB=$tb',
              );
            }
          }
        });
      },
    );

    test(
      '[F8] gemm non-unit lda, ldb, ldc > minLd preserving sentinel padding across f32, f64, c64, c128',
      () {
        const lda = k + padExtra;
        const ldb = n + padExtra;
        const ldc = n + padExtra;

        final a32Pad = packWithPaddingF32(
          genWellConditionedF32(m, k, 2830),
          m,
          k,
          MatrixLayout.rowMajor,
          lda,
        );
        final b32Pad = packWithPaddingF32(
          genWellConditionedF32(k, n, 2831),
          k,
          n,
          MatrixLayout.rowMajor,
          ldb,
        );
        final c32Pad = packWithPaddingF32(
          genWellConditionedF32(m, n, 2832),
          m,
          n,
          MatrixLayout.rowMajor,
          ldc,
        );

        final aZPad = packWithPaddingF64(
          genWellConditionedC128(m, k, 2833),
          m,
          k,
          MatrixLayout.rowMajor,
          lda,
          isComplex: true,
        );
        final bZPad = packWithPaddingF64(
          genWellConditionedC128(k, n, 2834),
          k,
          n,
          MatrixLayout.rowMajor,
          ldb,
          isComplex: true,
        );
        final cZPad = packWithPaddingF64(
          genWellConditionedC128(m, n, 2835),
          m,
          n,
          MatrixLayout.rowMajor,
          ldc,
          isComplex: true,
        );

        final aCPad = packWithPaddingF32(
          genWellConditionedC64(m, k, 2836),
          m,
          k,
          MatrixLayout.rowMajor,
          lda,
          isComplex: true,
        );
        final bCPad = packWithPaddingF32(
          genWellConditionedC64(k, n, 2837),
          k,
          n,
          MatrixLayout.rowMajor,
          ldb,
          isComplex: true,
        );
        final cCPad = packWithPaddingF32(
          genWellConditionedC64(m, n, 2838),
          m,
          n,
          MatrixLayout.rowMajor,
          ldc,
          isComplex: true,
        );

        using((arena) {
          final cD = allocF64(arena, c64Pad);
          ffi_blas.cblas_dgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            1.25,
            allocF64(arena, a64Pad),
            lda,
            allocF64(arena, b64Pad),
            ldb,
            -0.5,
            cD,
            ldc,
          );
          final outD = readF64(cD, c64Pad.length);
          expectUntouchedPadding(outD, m, n, MatrixLayout.rowMajor, ldc);
          expectCloseList(
            outD,
            oracleFloat64List(oracle.byKey('gemm_pad_f64'), 'c'),
            tol: tolF64,
          );

          final cS = allocF32(arena, c32Pad);
          ffi_blas.cblas_sgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            1.0,
            allocF32(arena, a32Pad),
            lda,
            allocF32(arena, b32Pad),
            ldb,
            0.0,
            cS,
            ldc,
          );
          final outS = readF32(cS, c32Pad.length);
          expectUntouchedPadding(outS, m, n, MatrixLayout.rowMajor, ldc);
          expectCloseList(
            extractActiveSubmatrix(outS, m, n, MatrixLayout.rowMajor, ldc),
            matMul(
              extractActiveSubmatrix(a32Pad, m, k, MatrixLayout.rowMajor, lda),
              m,
              k,
              extractActiveSubmatrix(b32Pad, k, n, MatrixLayout.rowMajor, ldb),
              n,
            ),
            tol: tolF32,
          );

          final cZ = allocC128(arena, cZPad);
          ffi_blas.cblas_zgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            allocScalarC128(arena, 1.0, 0.0),
            allocC128(arena, aZPad).cast<Void>(),
            lda,
            allocC128(arena, bZPad).cast<Void>(),
            ldb,
            allocScalarC128(arena, 0.0, 0.0),
            cZ.cast<Void>(),
            ldc,
          );
          final outZ = readF64(cZ, cZPad.length);
          expectUntouchedPadding(
            outZ,
            m,
            n,
            MatrixLayout.rowMajor,
            ldc,
            isComplex: true,
          );
          expectCloseComplexList(
            extractActiveSubmatrix(
              outZ,
              m,
              n,
              MatrixLayout.rowMajor,
              ldc,
              isComplex: true,
            ),
            matMul(
              extractActiveSubmatrix(
                aZPad,
                m,
                k,
                MatrixLayout.rowMajor,
                lda,
                isComplex: true,
              ),
              m,
              k,
              extractActiveSubmatrix(
                bZPad,
                k,
                n,
                MatrixLayout.rowMajor,
                ldb,
                isComplex: true,
              ),
              n,
              isComplex: true,
            ),
            tol: tolC128,
          );

          final cC = allocC64(arena, cCPad);
          ffi_blas.cblas_cgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            allocScalarC64(arena, 1.0, 0.0),
            allocC64(arena, aCPad).cast<Void>(),
            lda,
            allocC64(arena, bCPad).cast<Void>(),
            ldb,
            allocScalarC64(arena, 0.0, 0.0),
            cC.cast<Void>(),
            ldc,
          );
          final outC = readF32(cC, cCPad.length);
          expectUntouchedPadding(
            outC,
            m,
            n,
            MatrixLayout.rowMajor,
            ldc,
            isComplex: true,
          );
          expectCloseComplexList(
            extractActiveSubmatrix(
              outC,
              m,
              n,
              MatrixLayout.rowMajor,
              ldc,
              isComplex: true,
            ),
            matMul(
              extractActiveSubmatrix(
                aCPad,
                m,
                k,
                MatrixLayout.rowMajor,
                lda,
                isComplex: true,
              ),
              m,
              k,
              extractActiveSubmatrix(
                bCPad,
                k,
                n,
                MatrixLayout.rowMajor,
                ldb,
                isComplex: true,
              ),
              n,
              isComplex: true,
            ),
            tol: tolC64,
          );
        });
      },
    );

    test(
      '[F8] gemm alpha=0, beta=0 (zeroes active C, preserves padding) and alpha=0, beta=1 (preserves C)',
      () {
        const ldc = n + padExtra;
        using((arena) {
          final cZero = allocF64(arena, c64Pad);
          ffi_blas.cblas_dgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            0.0,
            allocF64(arena, a64),
            k,
            allocF64(arena, b64),
            n,
            0.0,
            cZero,
            ldc,
          );
          final outZero = readF64(cZero, c64Pad.length);
          expectUntouchedPadding(outZero, m, n, MatrixLayout.rowMajor, ldc);
          expect(
            extractActiveSubmatrix(outZero, m, n, MatrixLayout.rowMajor, ldc),
            everyElement(equals(0.0)),
          );

          final cKeep = allocF64(arena, c64Pad);
          ffi_blas.cblas_dgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            0.0,
            allocF64(arena, a64),
            k,
            allocF64(arena, b64),
            n,
            1.0,
            cKeep,
            ldc,
          );
          expect(readF64(cKeep, c64Pad.length), equals(c64Pad));
        });
      },
    );

    test(
      '[F8] trmm and trsm row-major vs col-major parity across Left/Right x Upper/Lower x NoTrans/Trans/ConjTrans x Unit/NonUnit',
      () {
        const dm = 3;
        const dn = 4;
        final bRow = genWellConditionedC128(dm, dn, 2840);
        final bCol = convertLayout(
          bRow,
          dm,
          dn,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
          isComplex: true,
        );

        using((arena) {
          final alpha = allocScalarC128(arena, 1.5, -0.5);
          for (final side in Side.values) {
            final aDim = side == Side.left ? dm : dn;
            final cSide = side == Side.left
                ? ffi_blas.CBLAS_SIDE.CblasLeft
                : ffi_blas.CBLAS_SIDE.CblasRight;
            for (final tri in Triangle.values) {
              final cUplo = tri == Triangle.upper
                  ? ffi_blas.CBLAS_UPLO.CblasUpper
                  : ffi_blas.CBLAS_UPLO.CblasLower;
              for (final diag in Diagonal.values) {
                final cDiag = diag == Diagonal.unit
                    ? ffi_blas.CBLAS_DIAG.CblasUnit
                    : ffi_blas.CBLAS_DIAG.CblasNonUnit;
                final aRow = genTriangularC128(
                  aDim,
                  2841 + side.index * 4 + tri.index * 2 + diag.index,
                  triangle: tri,
                  diag: diag,
                );
                final aCol = convertLayout(
                  aRow,
                  aDim,
                  aDim,
                  MatrixLayout.rowMajor,
                  MatrixLayout.colMajor,
                  isComplex: true,
                );
                for (final tr in Transpose.values) {
                  final cTrans = switch (tr) {
                    Transpose.noTrans => ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
                    Transpose.trans => ffi_blas.CBLAS_TRANSPOSE.CblasTrans,
                    Transpose.conjTrans =>
                      ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans,
                  };
                  // trmm parity
                  final bR = allocC128(arena, bRow);
                  final bC = allocC128(arena, bCol);
                  ffi_blas.cblas_ztrmm(
                    ffi_blas.CBLAS_ORDER.CblasRowMajor,
                    cSide,
                    cUplo,
                    cTrans,
                    cDiag,
                    dm,
                    dn,
                    alpha,
                    allocC128(arena, aRow).cast<Void>(),
                    aDim,
                    bR.cast<Void>(),
                    dn,
                  );
                  ffi_blas.cblas_ztrmm(
                    ffi_blas.CBLAS_ORDER.CblasColMajor,
                    cSide,
                    cUplo,
                    cTrans,
                    cDiag,
                    dm,
                    dn,
                    alpha,
                    allocC128(arena, aCol).cast<Void>(),
                    aDim,
                    bC.cast<Void>(),
                    dm,
                  );
                  expectCloseComplexList(
                    readF64(bR, 2 * dm * dn),
                    convertLayout(
                      readF64(bC, 2 * dm * dn),
                      dm,
                      dn,
                      MatrixLayout.colMajor,
                      MatrixLayout.rowMajor,
                      isComplex: true,
                    ),
                    tol: tolC128,
                  );

                  // trsm parity
                  final sR = allocC128(arena, bRow);
                  final sC = allocC128(arena, bCol);
                  ffi_blas.cblas_ztrsm(
                    ffi_blas.CBLAS_ORDER.CblasRowMajor,
                    cSide,
                    cUplo,
                    cTrans,
                    cDiag,
                    dm,
                    dn,
                    alpha,
                    allocC128(arena, aRow).cast<Void>(),
                    aDim,
                    sR.cast<Void>(),
                    dn,
                  );
                  ffi_blas.cblas_ztrsm(
                    ffi_blas.CBLAS_ORDER.CblasColMajor,
                    cSide,
                    cUplo,
                    cTrans,
                    cDiag,
                    dm,
                    dn,
                    alpha,
                    allocC128(arena, aCol).cast<Void>(),
                    aDim,
                    sC.cast<Void>(),
                    dm,
                  );
                  expectCloseComplexList(
                    readF64(sR, 2 * dm * dn),
                    convertLayout(
                      readF64(sC, 2 * dm * dn),
                      dm,
                      dn,
                      MatrixLayout.colMajor,
                      MatrixLayout.rowMajor,
                      isComplex: true,
                    ),
                    tol: tolC128,
                  );
                }
              }
            }
          }
        });
      },
    );

    test(
      '[F8] trmm and trsm non-unit lda/ldb preserving padding sentinels and Diagonal.unit ignoring sentinel diagonal',
      () {
        const lda = m + padExtra;
        const ldb = n + padExtra;
        final triDirty = genTriangularF64(
          m,
          2860,
          triangle: Triangle.lower,
          diag: Diagonal.unit,
          fillGarbageInIgnored: true,
        );
        final triPad = packWithPaddingF64(
          triDirty,
          m,
          m,
          MatrixLayout.rowMajor,
          lda,
        );
        final bCompact = genWellConditionedF64(m, n, 2861);
        final bPad = packWithPaddingF64(
          bCompact,
          m,
          n,
          MatrixLayout.rowMajor,
          ldb,
        );

        using((arena) {
          final bPtr = allocF64(arena, bPad);
          final aPtr = allocF64(arena, triPad);
          ffi_blas.cblas_dtrmm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasUnit,
            m,
            n,
            2.0,
            aPtr,
            lda,
            bPtr,
            ldb,
          );
          expectUntouchedPadding(
            readF64(bPtr, bPad.length),
            m,
            n,
            MatrixLayout.rowMajor,
            ldb,
          );

          // Invert with trsm alpha = 0.5 -> recovers exact original bCompact and preserves padding.
          ffi_blas.cblas_dtrsm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasUnit,
            m,
            n,
            0.5,
            aPtr,
            lda,
            bPtr,
            ldb,
          );
          final recovered = readF64(bPtr, bPad.length);
          expectUntouchedPadding(recovered, m, n, MatrixLayout.rowMajor, ldb);
          expectCloseList(
            extractActiveSubmatrix(recovered, m, n, MatrixLayout.rowMajor, ldb),
            bCompact,
            tol: tolF64,
          );
        });
      },
    );

    test(
      '[F8] syrk row-major vs col-major parity + untouched opposite triangle + non-unit lda/ldc sentinel preservation',
      () {
        const lda = k + padExtra;
        const ldc = m + padExtra;
        final cOrig = genWellConditionedF64(
          m,
          m,
          2870,
        ); // asymmetric so opposite triangle differs!
        final cRowPad = packWithPaddingF64(
          cOrig,
          m,
          m,
          MatrixLayout.rowMajor,
          ldc,
        );
        final cColOrig = convertLayout(
          cOrig,
          m,
          m,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final aCol = convertLayout(
          a64,
          m,
          k,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );

        using((arena) {
          final cRowPtr = allocF64(arena, cRowPad);
          ffi_blas.cblas_dsyrk(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            k,
            1.5,
            allocF64(arena, a64Pad),
            lda,
            -0.5,
            cRowPtr,
            ldc,
          );
          final outRow = readF64(cRowPtr, cRowPad.length);
          expectUntouchedPadding(outRow, m, m, MatrixLayout.rowMajor, ldc);
          expectUntouchedTriangle(
            outRow,
            cRowPad,
            m,
            MatrixLayout.rowMajor,
            Triangle.lower,
            ld: ldc,
          );

          final cColPtr = allocF64(arena, cColOrig);
          ffi_blas.cblas_dsyrk(
            ffi_blas.CBLAS_ORDER.CblasColMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            k,
            1.5,
            allocF64(arena, aCol),
            m,
            -0.5,
            cColPtr,
            m,
          );
          final outColAsRow = convertLayout(
            readF64(cColPtr, m * m),
            m,
            m,
            MatrixLayout.colMajor,
            MatrixLayout.rowMajor,
          );
          final activeRow = extractActiveSubmatrix(
            outRow,
            m,
            m,
            MatrixLayout.rowMajor,
            ldc,
          );
          expectCloseList(activeRow, outColAsRow, tol: tolF64);
        });
      },
    );

    test(
      '[F8] herk real scalar alpha/beta=0 and beta!=0 preserves untouched opposite triangle, real diagonal, and padding sentinels (c64 & c128)',
      () {
        const ldc = m + padExtra;
        final aZ = genWellConditionedC128(m, k, 2880);
        final cZOrig = genWellConditionedC128(
          m,
          m,
          2881,
        ); // has non-zero imag on diagonal & distinct triangles
        final cZPad = packWithPaddingF64(
          cZOrig,
          m,
          m,
          MatrixLayout.rowMajor,
          ldc,
          isComplex: true,
        );
        final aC = Float32List.fromList(aZ);
        final cCPad = packWithPaddingF32(
          cZOrig,
          m,
          m,
          MatrixLayout.rowMajor,
          ldc,
          isComplex: true,
        );

        using((arena) {
          for (final betaVal in [0.0, 0.75]) {
            final cZPtr = allocC128(arena, cZPad);
            ffi_blas.cblas_zherk(
              ffi_blas.CBLAS_ORDER.CblasRowMajor,
              ffi_blas.CBLAS_UPLO.CblasUpper,
              ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
              m,
              k,
              1.5,
              allocC128(arena, aZ).cast<Void>(),
              k,
              betaVal,
              cZPtr.cast<Void>(),
              ldc,
            );
            final outZ = readF64(cZPtr, cZPad.length);
            expectUntouchedPadding(
              outZ,
              m,
              m,
              MatrixLayout.rowMajor,
              ldc,
              isComplex: true,
            );
            expectUntouchedTriangle(
              outZ,
              cZPad,
              m,
              MatrixLayout.rowMajor,
              Triangle.upper,
              ld: ldc,
              isComplex: true,
            );
            for (var i = 0; i < m; i++) {
              expectClose(
                outZ[(i * ldc + i) * 2 + 1],
                0.0,
                tol: tolC128,
                reason: 'zherk diagonal must be real',
              );
            }

            final cCPtr = allocC64(arena, cCPad);
            ffi_blas.cblas_cherk(
              ffi_blas.CBLAS_ORDER.CblasRowMajor,
              ffi_blas.CBLAS_UPLO.CblasUpper,
              ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
              m,
              k,
              1.5,
              allocC64(arena, aC).cast<Void>(),
              k,
              betaVal,
              cCPtr.cast<Void>(),
              ldc,
            );
            final outC = readF32(cCPtr, cCPad.length);
            expectUntouchedPadding(
              outC,
              m,
              m,
              MatrixLayout.rowMajor,
              ldc,
              isComplex: true,
            );
            expectUntouchedTriangle(
              outC,
              cCPad,
              m,
              MatrixLayout.rowMajor,
              Triangle.upper,
              ld: ldc,
              isComplex: true,
            );
            for (var i = 0; i < m; i++) {
              expectClose(
                outC[(i * ldc + i) * 2 + 1],
                0.0,
                tol: tolC64,
                reason: 'cherk diagonal must be real',
              );
            }
          }
        });
      },
    );

    test(
      '[F8] symm and hemm row-major vs col-major parity across Left/Right x Upper/Lower ignoring opposite triangle garbage',
      () {
        final bRow = genWellConditionedF64(m, n, 2890);
        final bCol = convertLayout(
          bRow,
          m,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final cRow = genWellConditionedF64(m, n, 2891);
        final cCol = convertLayout(
          cRow,
          m,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );

        final bZRow = genWellConditionedC128(m, n, 2892);
        final bZCol = convertLayout(
          bZRow,
          m,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
          isComplex: true,
        );
        final cZRow = genWellConditionedC128(m, n, 2893);
        final cZCol = convertLayout(
          cZRow,
          m,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
          isComplex: true,
        );

        using((arena) {
          for (final side in Side.values) {
            final aDim = side == Side.left ? m : n;
            final cSide = side == Side.left
                ? ffi_blas.CBLAS_SIDE.CblasLeft
                : ffi_blas.CBLAS_SIDE.CblasRight;
            for (final tri in Triangle.values) {
              final cUplo = tri == Triangle.upper
                  ? ffi_blas.CBLAS_UPLO.CblasUpper
                  : ffi_blas.CBLAS_UPLO.CblasLower;

              final symClean = genSpdF64(
                aDim,
                2894 + side.index * 2 + tri.index,
              );
              final symDirty = Float64List.fromList(symClean);
              for (var r = 0; r < aDim; r++) {
                for (var c = 0; c < aDim; c++) {
                  if ((tri == Triangle.upper && r > c) ||
                      (tri == Triangle.lower && r < c)) {
                    symDirty[r * aDim + c] = sentinelReal;
                  }
                }
              }
              final symCol = convertLayout(
                symClean,
                aDim,
                aDim,
                MatrixLayout.rowMajor,
                MatrixLayout.colMajor,
              );
              final cR = allocF64(arena, cRow);
              final cC = allocF64(arena, cCol);
              ffi_blas.cblas_dsymm(
                ffi_blas.CBLAS_ORDER.CblasRowMajor,
                cSide,
                cUplo,
                m,
                n,
                1.5,
                allocF64(arena, symDirty),
                aDim,
                allocF64(arena, bRow),
                n,
                -0.5,
                cR,
                n,
              );
              ffi_blas.cblas_dsymm(
                ffi_blas.CBLAS_ORDER.CblasColMajor,
                cSide,
                cUplo,
                m,
                n,
                1.5,
                allocF64(arena, symCol),
                aDim,
                allocF64(arena, bCol),
                m,
                -0.5,
                cC,
                m,
              );
              expectCloseList(
                readF64(cR, m * n),
                convertLayout(
                  readF64(cC, m * n),
                  m,
                  n,
                  MatrixLayout.colMajor,
                  MatrixLayout.rowMajor,
                ),
                tol: tolF64,
              );

              final hClean = genHpdC128(
                aDim,
                2898 + side.index * 2 + tri.index,
              );
              final hDirty = Float64List.fromList(hClean);
              for (var r = 0; r < aDim; r++) {
                hDirty[(r * aDim + r) * 2 + 1] = sentinelImag;
                for (var c = 0; c < aDim; c++) {
                  if ((tri == Triangle.upper && r > c) ||
                      (tri == Triangle.lower && r < c)) {
                    hDirty[(r * aDim + c) * 2] = sentinelReal;
                    hDirty[(r * aDim + c) * 2 + 1] = sentinelImag;
                  }
                }
              }
              final hCol = convertLayout(
                hClean,
                aDim,
                aDim,
                MatrixLayout.rowMajor,
                MatrixLayout.colMajor,
                isComplex: true,
              );
              final cZR = allocC128(arena, cZRow);
              final cZC = allocC128(arena, cZCol);
              final alpha = allocScalarC128(arena, 1.25, -0.5);
              final beta = allocScalarC128(arena, 0.5, 0.25);
              ffi_blas.cblas_zhemm(
                ffi_blas.CBLAS_ORDER.CblasRowMajor,
                cSide,
                cUplo,
                m,
                n,
                alpha,
                allocC128(arena, hDirty).cast<Void>(),
                aDim,
                allocC128(arena, bZRow).cast<Void>(),
                n,
                beta,
                cZR.cast<Void>(),
                n,
              );
              ffi_blas.cblas_zhemm(
                ffi_blas.CBLAS_ORDER.CblasColMajor,
                cSide,
                cUplo,
                m,
                n,
                alpha,
                allocC128(arena, hCol).cast<Void>(),
                aDim,
                allocC128(arena, bZCol).cast<Void>(),
                m,
                beta,
                cZC.cast<Void>(),
                m,
              );
              expectCloseComplexList(
                readF64(cZR, 2 * m * n),
                convertLayout(
                  readF64(cZC, 2 * m * n),
                  m,
                  n,
                  MatrixLayout.colMajor,
                  MatrixLayout.rowMajor,
                  isComplex: true,
                ),
                tol: tolC128,
              );
            }
          }
        });
      },
    );

    test(
      '[F8] BLAS L3 degenerate shapes: 1x1, 1xN, Mx1, outer product (k=1), inner product (m=n=1)',
      () {
        // 1x1
        final r1 = gemm(
          Matrix.fromList(1, 1, Float64List.fromList([3.5])),
          Matrix.fromList(1, 1, Float64List.fromList([-2.0])),
        );
        expectCloseList(r1.toList(), [-7.0], tol: tolF64);

        // 1xN: (1x4) * (4x5) -> (1x5)
        final a14 = genWellConditionedF64(1, 4, 2901);
        final b45 = genWellConditionedF64(4, 5, 2902);
        expectCloseList(
          gemm(Matrix.fromList(1, 4, a14), Matrix.fromList(4, 5, b45)).toList(),
          matMul(a14, 1, 4, b45, 5),
          tol: tolF64,
        );

        // Mx1: (5x4) * (4x1) -> (5x1)
        final a54 = genWellConditionedF64(5, 4, 2903);
        final b41 = genWellConditionedF64(4, 1, 2904);
        expectCloseList(
          gemm(Matrix.fromList(5, 4, a54), Matrix.fromList(4, 1, b41)).toList(),
          matMul(a54, 5, 4, b41, 1),
          tol: tolF64,
        );

        // Outer product (k=1): (4x1) * (1x5) -> (4x5)
        final u = genVectorF64(4, 2905);
        final v = genVectorF64(5, 2906);
        expectCloseList(
          gemm(Matrix.fromList(4, 1, u), Matrix.fromList(1, 5, v)).toList(),
          matMul(u, 4, 1, v, 5),
          tol: tolF64,
        );

        // Inner product (m=n=1): (1x6) * (6x1) -> (1x1)
        final x = genVectorF64(6, 2907);
        final y = genVectorF64(6, 2908);
        final inner = gemm(Matrix.fromList(1, 6, x), Matrix.fromList(6, 1, y));
        expectClose(inner.toList()[0], dot(x, y), tol: tolF64);
      },
    );
  });
}
