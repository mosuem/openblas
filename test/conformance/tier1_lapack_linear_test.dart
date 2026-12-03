@Tags(['tier1'])
library;

import 'dart:ffi';
import 'dart:math' as math;

import 'package:ffi/ffi.dart';
import 'package:openblas_lapacke/ffi.dart' as ffi_blas;
import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

import 'helpers/ffi_helpers.dart';
import 'helpers/matrix_assertions.dart';
import 'helpers/oracle_client.dart';

void main() {
  const n = 5;
  const nrhs = 3;

  final a64 = genWellConditionedF64(n, n, 901);
  final b64 = genWellConditionedF64(n, nrhs, 902);
  final a64Col = convertLayout(
    a64,
    n,
    n,
    MatrixLayout.rowMajor,
    MatrixLayout.colMajor,
  );
  final b64Col = convertLayout(
    b64,
    n,
    nrhs,
    MatrixLayout.rowMajor,
    MatrixLayout.colMajor,
  );

  final a32 = genWellConditionedF32(n, n, 903);
  final b32 = genWellConditionedF32(n, nrhs, 904);
  final aC128 = genWellConditionedC128(n, n, 905);
  final bC128 = genWellConditionedC128(n, nrhs, 906);
  final aC64 = genWellConditionedC64(n, n, 907);
  final bC64 = genWellConditionedC64(n, nrhs, 908);

  final spd64 = genSpdF64(n, 910);
  final spd32 = genSpdF32(n, 911);
  final hpd128 = genHpdC128(n, 912);
  final hpd64 = genHpdC64(n, 913);

  late final OracleBatchResult oracle;

  setUpAll(() async {
    final batch = OracleClient().batch();

    batch.add({
      'op': 'gesv',
      'dtype': 'f64',
      'layout': 'row',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(a64),
      'b': toJsonDoubles(b64),
    }, key: 'dgesv_row');
    batch.add({
      'op': 'gesv',
      'dtype': 'f64',
      'layout': 'col',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(a64Col),
      'b': toJsonDoubles(b64Col),
    }, key: 'dgesv_col');
    batch.add({
      'op': 'gesv',
      'dtype': 'f32',
      'layout': 'row',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(a32),
      'b': toJsonDoubles(b32),
    }, key: 'sgesv');
    batch.add({
      'op': 'gesv',
      'dtype': 'c128',
      'layout': 'row',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(aC128),
      'b': toJsonDoubles(bC128),
    }, key: 'zgesv');
    batch.add({
      'op': 'gesv',
      'dtype': 'c64',
      'layout': 'row',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(aC64),
      'b': toJsonDoubles(bC64),
    }, key: 'cgesv');

    batch.add({
      'op': 'getri',
      'dtype': 'f64',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(a64),
    }, key: 'dgetri');
    batch.add({
      'op': 'getri',
      'dtype': 'f32',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(a32),
    }, key: 'sgetri');
    batch.add({
      'op': 'getri',
      'dtype': 'c128',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(aC128),
    }, key: 'zgetri');
    batch.add({
      'op': 'getri',
      'dtype': 'c64',
      'layout': 'row',
      'n': n,
      'a': toJsonDoubles(aC64),
    }, key: 'cgetri');

    batch.add({
      'op': 'potrf',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'a': toJsonDoubles(spd64),
    }, key: 'dpotrf_L');
    batch.add({
      'op': 'potrf',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'U',
      'n': n,
      'a': toJsonDoubles(spd64),
    }, key: 'dpotrf_U');
    batch.add({
      'op': 'potrf',
      'dtype': 'f32',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'a': toJsonDoubles(spd32),
    }, key: 'spotrf_L');
    batch.add({
      'op': 'potrf',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'a': toJsonDoubles(hpd128),
    }, key: 'zpotrf_L');
    batch.add({
      'op': 'potrf',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'U',
      'n': n,
      'a': toJsonDoubles(hpd128),
    }, key: 'zpotrf_U');
    batch.add({
      'op': 'potrf',
      'dtype': 'c64',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'a': toJsonDoubles(hpd64),
    }, key: 'cpotrf_L');

    batch.add({
      'op': 'potrs',
      'dtype': 'f64',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(spd64),
      'b': toJsonDoubles(b64),
    }, key: 'dpotrs');
    batch.add({
      'op': 'potrs',
      'dtype': 'f32',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(spd32),
      'b': toJsonDoubles(b32),
    }, key: 'spotrs');
    batch.add({
      'op': 'potrs',
      'dtype': 'c128',
      'layout': 'row',
      'uplo': 'U',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(hpd128),
      'b': toJsonDoubles(bC128),
    }, key: 'zpotrs');
    batch.add({
      'op': 'potrs',
      'dtype': 'c64',
      'layout': 'row',
      'uplo': 'L',
      'n': n,
      'nrhs': nrhs,
      'a': toJsonDoubles(hpd64),
      'b': toJsonDoubles(bC64),
    }, key: 'cpotrs');

    oracle = await batch.run();
  });

  group('Tier 1 — LAPACKE Linear Solvers & Factorizations [F9]', () {
    test(
      '[F9] LAPACKE_dgesv and sgesv multi-RHS solve (row-major & col-major) vs oracle + linear residual',
      () {
        final expRow = oracleFloat64List(oracle.byKey('dgesv_row'), 'x');
        final expCol = oracleFloat64List(oracle.byKey('dgesv_col'), 'x');
        final exp32 = oracleFloat64List(oracle.byKey('sgesv'), 'x');

        using((arena) {
          final aPtr = allocF64(arena, a64);
          final bPtr = allocF64(arena, b64);
          final ipiv = arena<Int32>(n);
          expect(
            ffi_blas.LAPACKE_dgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              nrhs,
              aPtr,
              n,
              ipiv,
              bPtr,
              nrhs,
            ),
            equals(0),
          );
          final sol = readF64(bPtr, n * nrhs);
          expectCloseList(sol, expRow, tol: tolF64);
          expectLinearResidual(a64, sol, b64, n, nrhs, tol: tolF64);

          final aColPtr = allocF64(arena, a64Col);
          final bColPtr = allocF64(arena, b64Col);
          expect(
            ffi_blas.LAPACKE_dgesv(
              ffi_blas.LAPACK_COL_MAJOR,
              n,
              nrhs,
              aColPtr,
              n,
              ipiv,
              bColPtr,
              n,
            ),
            equals(0),
          );
          final solCol = readF64(bColPtr, n * nrhs);
          expectCloseList(solCol, expCol, tol: tolF64);
          expectLinearResidual(
            a64Col,
            solCol,
            b64Col,
            n,
            nrhs,
            layout: MatrixLayout.colMajor,
            tol: tolF64,
          );

          final a32Ptr = allocF32(arena, a32);
          final b32Ptr = allocF32(arena, b32);
          expect(
            ffi_blas.LAPACKE_sgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              nrhs,
              a32Ptr,
              n,
              ipiv,
              b32Ptr,
              nrhs,
            ),
            equals(0),
          );
          final sol32 = readF32(b32Ptr, n * nrhs);
          expectCloseList(sol32, exp32, tol: tolF32);
          expectLinearResidual(a32, sol32, b32, n, nrhs, tol: tolF32);
        });
      },
    );

    test(
      '[F9] LAPACKE_zgesv and cgesv complex multi-RHS solve + LAPACKE_dgesv_work / zgesv_work',
      () {
        final exp128 = oracleFloat64List(oracle.byKey('zgesv'), 'x');
        final exp64 = oracleFloat64List(oracle.byKey('cgesv'), 'x');
        final expD = oracleFloat64List(oracle.byKey('dgesv_row'), 'x');

        using((arena) {
          final ipiv = arena<Int32>(n);
          final aZ = allocLapackC128(arena, aC128);
          final bZ = allocLapackC128(arena, bC128);
          expect(
            ffi_blas.LAPACKE_zgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              nrhs,
              aZ,
              n,
              ipiv,
              bZ,
              nrhs,
            ),
            equals(0),
          );
          final solZ = readLapackC128(bZ, n * nrhs);
          expectCloseComplexList(solZ, exp128, tol: tolC128);
          expectLinearResidual(
            aC128,
            solZ,
            bC128,
            n,
            nrhs,
            isComplex: true,
            tol: tolC128,
          );

          final aC = allocLapackC64(arena, aC64);
          final bC = allocLapackC64(arena, bC64);
          expect(
            ffi_blas.LAPACKE_cgesv(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              nrhs,
              aC,
              n,
              ipiv,
              bC,
              nrhs,
            ),
            equals(0),
          );
          final solC = readLapackC64(bC, n * nrhs);
          expectCloseComplexList(solC, exp64, tol: tolC64);
          expectLinearResidual(
            aC64,
            solC,
            bC64,
            n,
            nrhs,
            isComplex: true,
            tol: tolC64,
          );

          // *_work variants (gesv_work has identical signature, no work arrays).
          final aDw = allocF64(arena, a64);
          final bDw = allocF64(arena, b64);
          expect(
            ffi_blas.LAPACKE_dgesv_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              nrhs,
              aDw,
              n,
              ipiv,
              bDw,
              nrhs,
            ),
            equals(0),
          );
          expectCloseList(readF64(bDw, n * nrhs), expD, tol: tolF64);

          final aZw = allocLapackC128(arena, aC128);
          final bZw = allocLapackC128(arena, bC128);
          expect(
            ffi_blas.LAPACKE_zgesv_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              nrhs,
              aZw,
              n,
              ipiv,
              bZw,
              nrhs,
            ),
            equals(0),
          );
          expectCloseComplexList(
            readLapackC128(bZw, n * nrhs),
            exp128,
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F9] LAPACKE_dgetrf and sgetrf LU factorization + 1-based ipiv PA==LU reconstruction',
      () {
        using((arena) {
          final ipiv = arena<Int32>(n);

          final aPtr = allocF64(arena, a64);
          expect(
            ffi_blas.LAPACKE_dgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aPtr,
              n,
              ipiv,
            ),
            equals(0),
          );
          final piv64 = readInt32List(ipiv, n);
          for (final p in piv64) {
            expect(p, inInclusiveRange(1, n));
          }
          expectLuReconstruction(
            a64,
            readF64(aPtr, n * n),
            piv64,
            n,
            n,
            tol: tolF64,
          );

          final a32Ptr = allocF32(arena, a32);
          expect(
            ffi_blas.LAPACKE_sgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              a32Ptr,
              n,
              ipiv,
            ),
            equals(0),
          );
          expectLuReconstruction(
            a32,
            readF32(a32Ptr, n * n),
            readInt32List(ipiv, n),
            n,
            n,
            tol: tolF32,
          );
        });
      },
    );

    test(
      '[F9] LAPACKE_zgetrf and cgetrf complex LU factorization + LAPACKE_dgetrf_work / zgetrf_work',
      () {
        using((arena) {
          final ipiv = arena<Int32>(n);

          final aZ = allocLapackC128(arena, aC128);
          expect(
            ffi_blas.LAPACKE_zgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aZ,
              n,
              ipiv,
            ),
            equals(0),
          );
          expectLuReconstruction(
            aC128,
            readLapackC128(aZ, n * n),
            readInt32List(ipiv, n),
            n,
            n,
            isComplex: true,
            tol: tolC128,
          );

          final aC = allocLapackC64(arena, aC64);
          expect(
            ffi_blas.LAPACKE_cgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aC,
              n,
              ipiv,
            ),
            equals(0),
          );
          expectLuReconstruction(
            aC64,
            readLapackC64(aC, n * n),
            readInt32List(ipiv, n),
            n,
            n,
            isComplex: true,
            tol: tolC64,
          );

          final aDw = allocF64(arena, a64);
          expect(
            ffi_blas.LAPACKE_dgetrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aDw,
              n,
              ipiv,
            ),
            equals(0),
          );
          expectLuReconstruction(
            a64,
            readF64(aDw, n * n),
            readInt32List(ipiv, n),
            n,
            n,
            tol: tolF64,
          );

          final aZw = allocLapackC128(arena, aC128);
          expect(
            ffi_blas.LAPACKE_zgetrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aZw,
              n,
              ipiv,
            ),
            equals(0),
          );
          expectLuReconstruction(
            aC128,
            readLapackC128(aZw, n * n),
            readInt32List(ipiv, n),
            n,
            n,
            isComplex: true,
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F9] LAPACKE_dgetri and sgetri matrix inverse via getrf+getri vs oracle + A*A^-1==I',
      () {
        final exp64 = oracleFloat64List(oracle.byKey('dgetri'), 'inv');
        final exp32 = oracleFloat64List(oracle.byKey('sgetri'), 'inv');

        using((arena) {
          final ipiv = arena<Int32>(n);

          final a64Ptr = allocF64(arena, a64);
          expect(
            ffi_blas.LAPACKE_dgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              a64Ptr,
              n,
              ipiv,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_dgetri(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              a64Ptr,
              n,
              ipiv,
            ),
            equals(0),
          );
          final inv64 = readF64(a64Ptr, n * n);
          expectCloseList(inv64, exp64, tol: tolF64);
          expectInverseResiduals(a64, inv64, n, tol: tolF64);

          final a32Ptr = allocF32(arena, a32);
          expect(
            ffi_blas.LAPACKE_sgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              a32Ptr,
              n,
              ipiv,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_sgetri(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              a32Ptr,
              n,
              ipiv,
            ),
            equals(0),
          );
          final inv32 = readF32(a32Ptr, n * n);
          expectCloseList(inv32, exp32, tol: tolF32);
          expectInverseResiduals(a32, inv32, n, tol: tolF32);
        });
      },
    );

    test(
      '[F9] LAPACKE_zgetri and cgetri complex inverse + LAPACKE_dgetri_work / zgetri_work (lwork=-1 query)',
      () {
        final exp128 = oracleFloat64List(oracle.byKey('zgetri'), 'inv');
        final exp64 = oracleFloat64List(oracle.byKey('cgetri'), 'inv');
        final expD = oracleFloat64List(oracle.byKey('dgetri'), 'inv');

        using((arena) {
          final ipiv = arena<Int32>(n);

          final aZ = allocLapackC128(arena, aC128);
          expect(
            ffi_blas.LAPACKE_zgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aZ,
              n,
              ipiv,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_zgetri(ffi_blas.LAPACK_ROW_MAJOR, n, aZ, n, ipiv),
            equals(0),
          );
          final invZ = readLapackC128(aZ, n * n);
          expectCloseComplexList(invZ, exp128, tol: tolC128);
          expectInverseResiduals(aC128, invZ, n, isComplex: true, tol: tolC128);

          final aC = allocLapackC64(arena, aC64);
          expect(
            ffi_blas.LAPACKE_cgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aC,
              n,
              ipiv,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_cgetri(ffi_blas.LAPACK_ROW_MAJOR, n, aC, n, ipiv),
            equals(0),
          );
          final invC = readLapackC64(aC, n * n);
          expectCloseComplexList(invC, exp64, tol: tolC64);
          expectInverseResiduals(aC64, invC, n, isComplex: true, tol: tolC64);

          // dgetri_work with lwork = -1 query.
          final aDw = allocF64(arena, a64);
          expect(
            ffi_blas.LAPACKE_dgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aDw,
              n,
              ipiv,
            ),
            equals(0),
          );
          final dWorkQ = arena<Double>(1);
          expect(
            ffi_blas.LAPACKE_dgetri_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              aDw,
              n,
              ipiv,
              dWorkQ,
              -1,
            ),
            equals(0),
          );
          final dLwork = math.max(1, dWorkQ.value.ceil());
          final dWork = arena<Double>(dLwork);
          expect(
            ffi_blas.LAPACKE_dgetri_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              aDw,
              n,
              ipiv,
              dWork,
              dLwork,
            ),
            equals(0),
          );
          expectCloseList(readF64(aDw, n * n), expD, tol: tolF64);

          // zgetri_work with lwork = -1 query.
          final aZw = allocLapackC128(arena, aC128);
          expect(
            ffi_blas.LAPACKE_zgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aZw,
              n,
              ipiv,
            ),
            equals(0),
          );
          final zWorkQ = arena<ffi_blas.lapack_complex_double>(1);
          expect(
            ffi_blas.LAPACKE_zgetri_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              aZw,
              n,
              ipiv,
              zWorkQ,
              -1,
            ),
            equals(0),
          );
          final zLwork = math.max(1, zWorkQ.ref.real.ceil());
          final zWork = arena<ffi_blas.lapack_complex_double>(zLwork);
          expect(
            ffi_blas.LAPACKE_zgetri_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              aZw,
              n,
              ipiv,
              zWork,
              zLwork,
            ),
            equals(0),
          );
          expectCloseComplexList(
            readLapackC128(aZw, n * n),
            exp128,
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F9] LAPACKE_dpotrf and spotrf SPD Cholesky Lower/Upper vs oracle + L*L^T / U^T*U reconstruction',
      () {
        final expL = oracleFloat64List(oracle.byKey('dpotrf_L'), 'factor');
        final expU = oracleFloat64List(oracle.byKey('dpotrf_U'), 'factor');
        final exp32 = oracleFloat64List(oracle.byKey('spotrf_L'), 'factor');

        using((arena) {
          final aL = allocF64(arena, spd64);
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
          final facL = readF64(aL, n * n);
          expectCholeskyReconstruction(
            spd64,
            facL,
            n,
            triangle: Triangle.lower,
            checkZeroedOpposite: false,
            tol: tolF64,
          );
          for (var r = 0; r < n; r++) {
            for (var c = 0; c <= r; c++) {
              expectClose(facL[r * n + c], expL[r * n + c], tol: tolF64);
            }
          }

          final aU = allocF64(arena, spd64);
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
          final facU = readF64(aU, n * n);
          expectCholeskyReconstruction(
            spd64,
            facU,
            n,
            triangle: Triangle.upper,
            checkZeroedOpposite: false,
            tol: tolF64,
          );
          for (var r = 0; r < n; r++) {
            for (var c = r; c < n; c++) {
              expectClose(facU[r * n + c], expU[r * n + c], tol: tolF64);
            }
          }

          final a32Ptr = allocF32(arena, spd32);
          expect(
            ffi_blas.LAPACKE_spotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              a32Ptr,
              n,
            ),
            equals(0),
          );
          final fac32 = readF32(a32Ptr, n * n);
          expectCholeskyReconstruction(
            spd32,
            fac32,
            n,
            triangle: Triangle.lower,
            checkZeroedOpposite: false,
            tol: tolF32,
          );
          for (var r = 0; r < n; r++) {
            for (var c = 0; c <= r; c++) {
              expectClose(fac32[r * n + c], exp32[r * n + c], tol: tolF32);
            }
          }
        });
      },
    );

    test(
      '[F9] LAPACKE_zpotrf and cpotrf HPD Cholesky Lower/Upper + LAPACKE_dpotrf_work / zpotrf_work',
      () {
        final expZL = oracleFloat64List(oracle.byKey('zpotrf_L'), 'factor');
        final expZU = oracleFloat64List(oracle.byKey('zpotrf_U'), 'factor');
        final expCL = oracleFloat64List(oracle.byKey('cpotrf_L'), 'factor');

        using((arena) {
          final aZL = allocLapackC128(arena, hpd128);
          expect(
            ffi_blas.LAPACKE_zpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              aZL,
              n,
            ),
            equals(0),
          );
          final facZL = readLapackC128(aZL, n * n);
          expectCholeskyReconstruction(
            hpd128,
            facZL,
            n,
            triangle: Triangle.lower,
            isComplex: true,
            checkZeroedOpposite: false,
            tol: tolC128,
          );
          for (var r = 0; r < n; r++) {
            for (var c = 0; c <= r; c++) {
              final idx = (r * n + c) * 2;
              expectCloseComplex(
                facZL[idx],
                facZL[idx + 1],
                expZL[idx],
                expZL[idx + 1],
                tol: tolC128,
              );
            }
          }

          final aZU = allocLapackC128(arena, hpd128);
          expect(
            ffi_blas.LAPACKE_zpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              n,
              aZU,
              n,
            ),
            equals(0),
          );
          final facZU = readLapackC128(aZU, n * n);
          expectCholeskyReconstruction(
            hpd128,
            facZU,
            n,
            triangle: Triangle.upper,
            isComplex: true,
            checkZeroedOpposite: false,
            tol: tolC128,
          );
          for (var r = 0; r < n; r++) {
            for (var c = r; c < n; c++) {
              final idx = (r * n + c) * 2;
              expectCloseComplex(
                facZU[idx],
                facZU[idx + 1],
                expZU[idx],
                expZU[idx + 1],
                tol: tolC128,
              );
            }
          }

          final aCL = allocLapackC64(arena, hpd64);
          expect(
            ffi_blas.LAPACKE_cpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              aCL,
              n,
            ),
            equals(0),
          );
          final facCL = readLapackC64(aCL, n * n);
          expectCholeskyReconstruction(
            hpd64,
            facCL,
            n,
            triangle: Triangle.lower,
            isComplex: true,
            checkZeroedOpposite: false,
            tol: tolC64,
          );
          for (var r = 0; r < n; r++) {
            for (var c = 0; c <= r; c++) {
              final idx = (r * n + c) * 2;
              expectCloseComplex(
                facCL[idx],
                facCL[idx + 1],
                expCL[idx],
                expCL[idx + 1],
                tol: tolC64,
              );
            }
          }

          // *_work variants.
          final aDw = allocF64(arena, spd64);
          expect(
            ffi_blas.LAPACKE_dpotrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              aDw,
              n,
            ),
            equals(0),
          );
          expectCholeskyReconstruction(
            spd64,
            readF64(aDw, n * n),
            n,
            triangle: Triangle.lower,
            checkZeroedOpposite: false,
            tol: tolF64,
          );

          final aZw = allocLapackC128(arena, hpd128);
          expect(
            ffi_blas.LAPACKE_zpotrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              aZw,
              n,
            ),
            equals(0),
          );
          expectCholeskyReconstruction(
            hpd128,
            readLapackC128(aZw, n * n),
            n,
            triangle: Triangle.lower,
            isComplex: true,
            checkZeroedOpposite: false,
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F9] LAPACKE_dpotrs and spotrs SPD multi-RHS solve via potrf factor vs oracle + residual',
      () {
        final exp64 = oracleFloat64List(oracle.byKey('dpotrs'), 'x');
        final exp32 = oracleFloat64List(oracle.byKey('spotrs'), 'x');

        using((arena) {
          final a64Ptr = allocF64(arena, spd64);
          final b64Ptr = allocF64(arena, b64);
          expect(
            ffi_blas.LAPACKE_dpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              a64Ptr,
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
              a64Ptr,
              n,
              b64Ptr,
              nrhs,
            ),
            equals(0),
          );
          final sol64 = readF64(b64Ptr, n * nrhs);
          expectCloseList(sol64, exp64, tol: tolF64);
          expectLinearResidual(spd64, sol64, b64, n, nrhs, tol: tolF64);

          final a32Ptr = allocF32(arena, spd32);
          final b32Ptr = allocF32(arena, b32);
          expect(
            ffi_blas.LAPACKE_spotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              a32Ptr,
              n,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_spotrs(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              nrhs,
              a32Ptr,
              n,
              b32Ptr,
              nrhs,
            ),
            equals(0),
          );
          final sol32 = readF32(b32Ptr, n * nrhs);
          expectCloseList(sol32, exp32, tol: tolF32);
          expectLinearResidual(spd32, sol32, b32, n, nrhs, tol: tolF32);
        });
      },
    );

    test(
      '[F9] LAPACKE_zpotrs and cpotrs HPD multi-RHS solve + LAPACKE_dpotrs_work / zpotrs_work',
      () {
        final exp128 = oracleFloat64List(oracle.byKey('zpotrs'), 'x');
        final exp64 = oracleFloat64List(oracle.byKey('cpotrs'), 'x');
        final expD = oracleFloat64List(oracle.byKey('dpotrs'), 'x');

        using((arena) {
          final aZ = allocLapackC128(arena, hpd128);
          final bZ = allocLapackC128(arena, bC128);
          expect(
            ffi_blas.LAPACKE_zpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              n,
              aZ,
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
              aZ,
              n,
              bZ,
              nrhs,
            ),
            equals(0),
          );
          final solZ = readLapackC128(bZ, n * nrhs);
          expectCloseComplexList(solZ, exp128, tol: tolC128);
          expectLinearResidual(
            hpd128,
            solZ,
            bC128,
            n,
            nrhs,
            isComplex: true,
            tol: tolC128,
          );

          final aC = allocLapackC64(arena, hpd64);
          final bC = allocLapackC64(arena, bC64);
          expect(
            ffi_blas.LAPACKE_cpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              aC,
              n,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_cpotrs(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              nrhs,
              aC,
              n,
              bC,
              nrhs,
            ),
            equals(0),
          );
          final solC = readLapackC64(bC, n * nrhs);
          expectCloseComplexList(solC, exp64, tol: tolC64);
          expectLinearResidual(
            hpd64,
            solC,
            bC64,
            n,
            nrhs,
            isComplex: true,
            tol: tolC64,
          );

          // *_work variants.
          final aDw = allocF64(arena, spd64);
          final bDw = allocF64(arena, b64);
          expect(
            ffi_blas.LAPACKE_dpotrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              aDw,
              n,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_dpotrs_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              n,
              nrhs,
              aDw,
              n,
              bDw,
              nrhs,
            ),
            equals(0),
          );
          expectCloseList(readF64(bDw, n * nrhs), expD, tol: tolF64);

          final aZw = allocLapackC128(arena, hpd128);
          final bZw = allocLapackC128(arena, bC128);
          expect(
            ffi_blas.LAPACKE_zpotrf_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              n,
              aZw,
              n,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_zpotrs_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharU,
              n,
              nrhs,
              aZw,
              n,
              bZw,
              nrhs,
            ),
            equals(0),
          );
          expectCloseComplexList(
            readLapackC128(bZw, n * nrhs),
            exp128,
            tol: tolC128,
          );
        });
      },
    );
  });
}
