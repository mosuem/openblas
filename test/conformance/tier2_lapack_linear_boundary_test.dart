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

void main() {
  group('Tier 2 — LAPACKE Linear Solvers Boundary & Error Cases [F9]', () {
    test(
      '[F9] gesv on exact singular matrix returns info>0 (raw) and throws LapackException(info>0) (high-level, f32/f64/c64/c128)',
      () {
        const n = 4;
        final s64 = genSingularF64(n, 2910);
        final s32 = genSingularF32(n, 2911);
        final sC128 = genSingularC128(n, 2912);
        final sC64 = genSingularC64(n, 2913);
        final b64 = genWellConditionedF64(n, 1, 2914);
        final b32 = genWellConditionedF32(n, 1, 2915);
        final bC128 = genWellConditionedC128(n, 1, 2916);
        final bC64 = genWellConditionedC64(n, 1, 2917);

        using((arena) {
          final ipiv = arena<Int32>(n);
          expect(
            ffi_blas.LAPACKE_dgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              1,
              allocF64(arena, s64),
              n,
              ipiv,
              allocF64(arena, b64),
              1,
            ),
            greaterThan(0),
          );
          expect(
            ffi_blas.LAPACKE_sgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              1,
              allocF32(arena, s32),
              n,
              ipiv,
              allocF32(arena, b32),
              1,
            ),
            greaterThan(0),
          );
          expect(
            ffi_blas.LAPACKE_zgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              1,
              allocLapackC128(arena, sC128),
              n,
              ipiv,
              allocLapackC128(arena, bC128),
              1,
            ),
            greaterThan(0),
          );
          expect(
            ffi_blas.LAPACKE_cgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              1,
              allocLapackC64(arena, sC64),
              n,
              ipiv,
              allocLapackC64(arena, bC64),
              1,
            ),
            greaterThan(0),
          );
        });

        expect(
          () => solve(Matrix.fromList(n, n, s64), Matrix.fromList(n, 1, b64)),
          throwsA(
            isA<LapackException>().having(
              (e) => e.info,
              'info',
              greaterThan(0),
            ),
          ),
        );
        expect(
          () => solveF32(
            MatrixF32.fromList(n, n, s32),
            MatrixF32.fromList(n, 1, b32),
          ),
          throwsA(
            isA<LapackException>().having(
              (e) => e.info,
              'info',
              greaterThan(0),
            ),
          ),
        );
        expect(
          () => solveC128(
            MatrixC128.fromList(n, n, sC128),
            MatrixC128.fromList(n, 1, bC128),
          ),
          throwsA(
            isA<LapackException>().having(
              (e) => e.info,
              'info',
              greaterThan(0),
            ),
          ),
        );
        expect(
          () => solveC64(
            MatrixC64.fromList(n, n, sC64),
            MatrixC64.fromList(n, 1, bC64),
          ),
          throwsA(
            isA<LapackException>().having(
              (e) => e.info,
              'info',
              greaterThan(0),
            ),
          ),
        );
      },
    );

    test(
      '[F9] getri on singular LU factor returns info>0 (raw) and throws LapackException(info>0) (high-level)',
      () {
        const n = 4;
        final s64 = genSingularF64(n, 2920);
        final sZ = genSingularC128(n, 2921);

        using((arena) {
          final ipiv = arena<Int32>(n);
          final aD = allocF64(arena, s64);
          final rfInfo = ffi_blas.LAPACKE_dgetrf(
            ffi_blas.LAPACK_ROW_MAJOR,
            n,
            n,
            aD,
            n,
            ipiv,
          );
          expect(rfInfo, greaterThan(0));
          final riInfo = ffi_blas.LAPACKE_dgetri(
            ffi_blas.LAPACK_ROW_MAJOR,
            n,
            aD,
            n,
            ipiv,
          );
          expect(riInfo, greaterThan(0));

          final aZ = allocLapackC128(arena, sZ);
          expect(
            ffi_blas.LAPACKE_zgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aZ,
              n,
              ipiv,
            ),
            greaterThan(0),
          );
          expect(
            ffi_blas.LAPACKE_zgetri(ffi_blas.LAPACK_ROW_MAJOR, n, aZ, n, ipiv),
            greaterThan(0),
          );
        });

        expect(
          () => inverse(Matrix.fromList(n, n, s64)),
          throwsA(
            isA<LapackException>().having(
              (e) => e.info,
              'info',
              greaterThan(0),
            ),
          ),
        );
        expect(
          () => inverseC128(MatrixC128.fromList(n, n, sZ)),
          throwsA(
            isA<LapackException>().having(
              (e) => e.info,
              'info',
              greaterThan(0),
            ),
          ),
        );
      },
    );

    test(
      '[F9] potrf on non-SPD real symmetric indefinite matrix returns info>0 (raw) and throws LapackException(info>0)',
      () {
        const n = 4;
        final indef64 = genSymmetricIndefiniteF64(n, 2930);
        final indef32 = genSymmetricIndefiniteF32(n, 2931);

        using((arena) {
          expect(
            ffi_blas.LAPACKE_dpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              allocF64(arena, indef64),
              n,
            ),
            greaterThan(0),
          );
          expect(
            ffi_blas.LAPACKE_dpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              n,
              allocF64(arena, indef64),
              n,
            ),
            greaterThan(0),
          );
          expect(
            ffi_blas.LAPACKE_spotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              allocF32(arena, indef32),
              n,
            ),
            greaterThan(0),
          );
        });

        expect(
          () => cholesky(Matrix.fromList(n, n, indef64)),
          throwsA(
            isA<LapackException>().having(
              (e) => e.info,
              'info',
              greaterThan(0),
            ),
          ),
        );
        expect(
          () => choleskyF32(MatrixF32.fromList(n, n, indef32)),
          throwsA(
            isA<LapackException>().having(
              (e) => e.info,
              'info',
              greaterThan(0),
            ),
          ),
        );
      },
    );

    test(
      '[F9] potrf on non-HPD complex Hermitian indefinite matrix returns info>0 (raw) and throws LapackException(info>0)',
      () {
        const n = 4;
        final indefZ = genHermitianIndefiniteC128(n, 2940);
        final indefC = genHermitianIndefiniteC64(n, 2941);

        using((arena) {
          expect(
            ffi_blas.LAPACKE_zpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              allocLapackC128(arena, indefZ),
              n,
            ),
            greaterThan(0),
          );
          expect(
            ffi_blas.LAPACKE_cpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              n,
              allocLapackC64(arena, indefC),
              n,
            ),
            greaterThan(0),
          );
        });

        expect(
          () => choleskyC128(MatrixC128.fromList(n, n, indefZ)),
          throwsA(
            isA<LapackException>().having(
              (e) => e.info,
              'info',
              greaterThan(0),
            ),
          ),
        );
        expect(
          () => choleskyC64(MatrixC64.fromList(n, n, indefC)),
          throwsA(
            isA<LapackException>().having(
              (e) => e.info,
              'info',
              greaterThan(0),
            ),
          ),
        );
      },
    );

    test(
      '[F9] getrf rectangular tall (7x4) and wide (4x7) row-major & col-major + PA==LU reconstruction',
      () {
        for (final (rows, cols) in [(7, 4), (4, 7)]) {
          final k = rows < cols ? rows : cols;
          final aRow = genWellConditionedF64(rows, cols, 2950 + rows);
          final aCol = convertLayout(
            aRow,
            rows,
            cols,
            MatrixLayout.rowMajor,
            MatrixLayout.colMajor,
          );

          using((arena) {
            final ipiv = arena<Int32>(k);

            final ptrRow = allocF64(arena, aRow);
            expect(
              ffi_blas.LAPACKE_dgetrf(
                ffi_blas.LAPACK_ROW_MAJOR,
                rows,
                cols,
                ptrRow,
                cols,
                ipiv,
              ),
              equals(0),
            );
            expectLuReconstruction(
              aRow,
              readF64(ptrRow, rows * cols),
              readInt32List(ipiv, k),
              rows,
              cols,
              layout: MatrixLayout.rowMajor,
              tol: tolF64,
            );

            final ptrCol = allocF64(arena, aCol);
            expect(
              ffi_blas.LAPACKE_dgetrf(
                ffi_blas.LAPACK_COL_MAJOR,
                rows,
                cols,
                ptrCol,
                rows,
                ipiv,
              ),
              equals(0),
            );
            expectLuReconstruction(
              aCol,
              readF64(ptrCol, rows * cols),
              readInt32List(ipiv, k),
              rows,
              cols,
              layout: MatrixLayout.colMajor,
              tol: tolF64,
            );
          });
        }
      },
    );

    test(
      '[F9] gesv, getrf, getri, potrf, potrs row-major vs col-major parity (f64 & c128)',
      () {
        const n = 5;
        const nrhs = 2;
        final aRow = genWellConditionedF64(n, n, 2960);
        final aCol = convertLayout(
          aRow,
          n,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final bRow = genWellConditionedF64(n, nrhs, 2961);
        final bCol = convertLayout(
          bRow,
          n,
          nrhs,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
        final spdRow = genSpdF64(n, 2962);
        final spdCol = convertLayout(
          spdRow,
          n,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );

        final hpdRow = genHpdC128(n, 2963);
        final hpdCol = convertLayout(
          hpdRow,
          n,
          n,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
          isComplex: true,
        );
        final bzRow = genWellConditionedC128(n, nrhs, 2964);
        final bzCol = convertLayout(
          bzRow,
          n,
          nrhs,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
          isComplex: true,
        );

        using((arena) {
          final ipiv = arena<Int32>(n);

          // gesv
          final br = allocF64(arena, bRow);
          final bc = allocF64(arena, bCol);
          expect(
            ffi_blas.LAPACKE_dgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              nrhs,
              allocF64(arena, aRow),
              n,
              ipiv,
              br,
              nrhs,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_dgesv(
              ffi_blas.LAPACK_COL_MAJOR,
              n,
              nrhs,
              allocF64(arena, aCol),
              n,
              ipiv,
              bc,
              n,
            ),
            equals(0),
          );
          expectCloseList(
            readF64(br, n * nrhs),
            convertLayout(
              readF64(bc, n * nrhs),
              n,
              nrhs,
              MatrixLayout.colMajor,
              MatrixLayout.rowMajor,
            ),
            tol: tolF64,
          );

          // getrf + getri
          final ar = allocF64(arena, aRow);
          final ac = allocF64(arena, aCol);
          expect(
            ffi_blas.LAPACKE_dgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              ar,
              n,
              ipiv,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_dgetri(ffi_blas.LAPACK_ROW_MAJOR, n, ar, n, ipiv),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_dgetrf(
              ffi_blas.LAPACK_COL_MAJOR,
              n,
              n,
              ac,
              n,
              ipiv,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_dgetri(ffi_blas.LAPACK_COL_MAJOR, n, ac, n, ipiv),
            equals(0),
          );
          expectCloseList(
            readF64(ar, n * n),
            convertLayout(
              readF64(ac, n * n),
              n,
              n,
              MatrixLayout.colMajor,
              MatrixLayout.rowMajor,
            ),
            tol: tolF64,
          );

          // potrf + potrs (real & complex)
          final sr = allocF64(arena, spdRow);
          final sc = allocF64(arena, spdCol);
          final pbr = allocF64(arena, bRow);
          final pbc = allocF64(arena, bCol);
          expect(
            ffi_blas.LAPACKE_dpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              sr,
              n,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_dpotrs(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              nrhs,
              sr,
              n,
              pbr,
              nrhs,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_dpotrf(
              ffi_blas.LAPACK_COL_MAJOR,
              lapackCharL,
              n,
              sc,
              n,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_dpotrs(
              ffi_blas.LAPACK_COL_MAJOR,
              lapackCharL,
              n,
              nrhs,
              sc,
              n,
              pbc,
              n,
            ),
            equals(0),
          );
          expectCloseList(
            readF64(pbr, n * nrhs),
            convertLayout(
              readF64(pbc, n * nrhs),
              n,
              nrhs,
              MatrixLayout.colMajor,
              MatrixLayout.rowMajor,
            ),
            tol: tolF64,
          );

          final hr = allocLapackC128(arena, hpdRow);
          final hc = allocLapackC128(arena, hpdCol);
          final bzr = allocLapackC128(arena, bzRow);
          final bzc = allocLapackC128(arena, bzCol);
          expect(
            ffi_blas.LAPACKE_zpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              n,
              hr,
              n,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_zpotrs(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              n,
              nrhs,
              hr,
              n,
              bzr,
              nrhs,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_zpotrf(
              ffi_blas.LAPACK_COL_MAJOR,
              lapackCharU,
              n,
              hc,
              n,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_zpotrs(
              ffi_blas.LAPACK_COL_MAJOR,
              lapackCharU,
              n,
              nrhs,
              hc,
              n,
              bzc,
              n,
            ),
            equals(0),
          );
          expectCloseComplexList(
            readLapackC128(bzr, n * nrhs),
            convertLayout(
              readLapackC128(bzc, n * nrhs),
              n,
              nrhs,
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
      '[F9] raw LAPACKE_dgesv, dgetrf, dpotrf, dpotrs with non-unit lda/ldb preserve sentinel padding',
      () {
        const n = 4;
        const nrhs = 2;
        const lda = 7;
        const ldb = 5;
        final aPad = packWithPaddingF64(
          genWellConditionedF64(n, n, 2970),
          n,
          n,
          MatrixLayout.rowMajor,
          lda,
        );
        final bPad = packWithPaddingF64(
          genWellConditionedF64(n, nrhs, 2971),
          n,
          nrhs,
          MatrixLayout.rowMajor,
          ldb,
        );
        final spdPad = packWithPaddingF64(
          genSpdF64(n, 2972),
          n,
          n,
          MatrixLayout.rowMajor,
          lda,
        );

        using((arena) {
          final ipiv = arena<Int32>(n);

          final a1 = allocF64(arena, aPad);
          final b1 = allocF64(arena, bPad);
          expect(
            ffi_blas.LAPACKE_dgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              nrhs,
              a1,
              lda,
              ipiv,
              b1,
              ldb,
            ),
            equals(0),
          );
          expectUntouchedPadding(
            readF64(a1, aPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );
          expectUntouchedPadding(
            readF64(b1, bPad.length),
            n,
            nrhs,
            MatrixLayout.rowMajor,
            ldb,
          );

          final a2 = allocF64(arena, aPad);
          expect(
            ffi_blas.LAPACKE_dgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              a2,
              lda,
              ipiv,
            ),
            equals(0),
          );
          expectUntouchedPadding(
            readF64(a2, aPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );

          final s1 = allocF64(arena, spdPad);
          final b2 = allocF64(arena, bPad);
          expect(
            ffi_blas.LAPACKE_dpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              s1,
              lda,
            ),
            equals(0),
          );
          expectUntouchedPadding(
            readF64(s1, spdPad.length),
            n,
            n,
            MatrixLayout.rowMajor,
            lda,
          );
          expect(
            ffi_blas.LAPACKE_dpotrs(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              nrhs,
              s1,
              lda,
              b2,
              ldb,
            ),
            equals(0),
          );
          expectUntouchedPadding(
            readF64(b2, bPad.length),
            n,
            nrhs,
            MatrixLayout.rowMajor,
            ldb,
          );
        });
      },
    );

    test(
      '[F9] raw LAPACKE_dpotrf preserves opposite triangle while high-level cholesky zeroes opposite triangle (Upper & Lower, f64 & c128)',
      () {
        const n = 4;
        final spd = genSpdF64(n, 2980);
        final hpd = genHpdC128(n, 2981);

        using((arena) {
          // Raw dpotrf Lower leaves strict upper equal to original spd.
          final aL = allocF64(arena, spd);
          expect(
            ffi_blas.LAPACKE_dpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              aL,
              n,
            ),
            equals(0),
          );
          expectUntouchedTriangle(
            readF64(aL, n * n),
            spd,
            n,
            MatrixLayout.rowMajor,
            Triangle.lower,
          );

          final aU = allocF64(arena, spd);
          expect(
            ffi_blas.LAPACKE_dpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              n,
              aU,
              n,
            ),
            equals(0),
          );
          expectUntouchedTriangle(
            readF64(aU, n * n),
            spd,
            n,
            MatrixLayout.rowMajor,
            Triangle.upper,
          );
        });

        // High-level cholesky MUST zero opposite triangle explicitly.
        final hlL64 = cholesky(
          Matrix.fromList(n, n, spd),
          triangle: Triangle.lower,
        );
        expectZeroedOppositeTriangle(
          hlL64.toList(),
          n,
          MatrixLayout.rowMajor,
          Triangle.lower,
        );
        final hlU64 = cholesky(
          Matrix.fromList(n, n, spd),
          triangle: Triangle.upper,
        );
        expectZeroedOppositeTriangle(
          hlU64.toList(),
          n,
          MatrixLayout.rowMajor,
          Triangle.upper,
        );

        final hlLZ = choleskyC128(
          MatrixC128.fromList(n, n, hpd),
          triangle: Triangle.lower,
        );
        expectZeroedOppositeTriangle(
          hlLZ.toList(),
          n,
          MatrixLayout.rowMajor,
          Triangle.lower,
          isComplex: true,
        );
        final hlUZ = choleskyC128(
          MatrixC128.fromList(n, n, hpd),
          triangle: Triangle.upper,
        );
        expectZeroedOppositeTriangle(
          hlUZ.toList(),
          n,
          MatrixLayout.rowMajor,
          Triangle.upper,
          isComplex: true,
        );
      },
    );

    test(
      '[F9] 1x1 linear algebra edge cases across gesv, getrf, getri, potrf, potrs (real & complex)',
      () {
        using((arena) {
          final ipiv = arena<Int32>(1);

          final a = allocF64(arena, [4.0]);
          final b = allocF64(arena, [10.0]);
          expect(
            ffi_blas.LAPACKE_dgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              1,
              1,
              a,
              1,
              ipiv,
              b,
              1,
            ),
            equals(0),
          );
          expectClose(b.value, 2.5, tol: tolF64);

          final aLu = allocF64(arena, [4.0]);
          expect(
            ffi_blas.LAPACKE_dgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              1,
              1,
              aLu,
              1,
              ipiv,
            ),
            equals(0),
          );
          expect(ipiv.value, equals(1));
          expect(
            ffi_blas.LAPACKE_dgetri(ffi_blas.LAPACK_ROW_MAJOR, 1, aLu, 1, ipiv),
            equals(0),
          );
          expectClose(aLu.value, 0.25, tol: tolF64);

          final aChol = allocF64(arena, [9.0]);
          final bChol = allocF64(arena, [27.0]);
          expect(
            ffi_blas.LAPACKE_dpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              1,
              aChol,
              1,
            ),
            equals(0),
          );
          expectClose(aChol.value, 3.0, tol: tolF64);
          expect(
            ffi_blas.LAPACKE_dpotrs(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              1,
              1,
              aChol,
              1,
              bChol,
              1,
            ),
            equals(0),
          );
          expectClose(bChol.value, 3.0, tol: tolF64);

          // Complex 1x1
          final zA = allocLapackC128(arena, [9.0, 0.0]);
          final zB = allocLapackC128(arena, [18.0, -9.0]);
          expect(
            ffi_blas.LAPACKE_zpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              1,
              zA,
              1,
            ),
            equals(0),
          );
          expectCloseComplex(zA.ref.real, zA.ref.imag, 3.0, 0.0, tol: tolC128);
          expect(
            ffi_blas.LAPACKE_zpotrs(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              1,
              1,
              zA,
              1,
              zB,
              1,
            ),
            equals(0),
          );
          expectCloseComplex(zB.ref.real, zB.ref.imag, 2.0, -1.0, tol: tolC128);
        });
      },
    );

    test(
      '[F9] gesv and potrs with multi-RHS (nrhs=5) and zero-diagonal permutation-heavy nonsingular matrix',
      () {
        const n = 5;
        const nrhs = 5;
        // Cyclic permutation matrix scaled + perturbed with exact zeros on diagonal (forces row swaps).
        final permA = Float64List(n * n);
        for (var i = 0; i < n; i++) {
          permA[i * n + ((i + 1) % n)] = 2.0 + i * 0.5;
          permA[i * n + ((i + 2) % n)] = -0.25;
        }
        final b = genWellConditionedF64(n, nrhs, 2990);
        final x = solve(
          Matrix.fromList(n, n, permA),
          Matrix.fromList(n, nrhs, b),
        );
        expectLinearResidual(permA, x.toList(), b, n, nrhs, tol: tolF64);

        final luRes = lu(Matrix.fromList(n, n, permA));
        expectLuReconstruction(
          permA,
          luRes.lu.toList(),
          luRes.ipiv,
          n,
          n,
          tol: tolF64,
        );
        // Confirm actual non-trivial pivoting occurred.
        var swaps = 0;
        for (var i = 0; i < n; i++) {
          if (luRes.ipiv[i] != i + 1) swaps++;
        }
        expect(swaps, greaterThan(0));

        // Multi-RHS potrs
        final spd = genSpdF64(n, 2991);
        final factor = cholesky(Matrix.fromList(n, n, spd));
        final xSpd = choleskySolve(factor, Matrix.fromList(n, nrhs, b));
        expectLinearResidual(spd, xSpd.toList(), b, n, nrhs, tol: tolF64);
      },
    );
  });
}
