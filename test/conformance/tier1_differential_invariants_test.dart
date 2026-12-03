@Tags(['tier1'])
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
  group('Tier 1 — NumPy/SciPy Differential Verification [F22]', () {
    test(
      '[F22] oracle single-request JSON call verifies f64 gemm and c128 gesv within 1e-10',
      () async {
        final client = OracleClient();
        final a64 = genWellConditionedF64(4, 3, 2201);
        final b64 = genWellConditionedF64(3, 5, 2202);
        final gemmResp = await client.call({
          'op': 'gemm',
          'dtype': 'f64',
          'layout': 'row',
          'transa': 'N',
          'transb': 'N',
          'm': 4,
          'n': 5,
          'k': 3,
          'alpha': 1.0,
          'a': toJsonDoubles(a64),
          'b': toJsonDoubles(b64),
          'beta': 0.0,
          'c': List<double>.filled(20, 0.0),
        });
        final actualGemm = gemm(
          Matrix.fromList(4, 3, a64),
          Matrix.fromList(3, 5, b64),
        );
        expectCloseList(
          actualGemm.toList(),
          oracleFloat64List(gemmResp, 'c'),
          tol: tolF64,
        );

        final aZ = genWellConditionedC128(4, 4, 2203);
        final bZ = genWellConditionedC128(4, 2, 2204);
        final gesvResp = await client.call({
          'op': 'gesv',
          'dtype': 'c128',
          'layout': 'row',
          'n': 4,
          'nrhs': 2,
          'a': toJsonDoubles(aZ),
          'b': toJsonDoubles(bZ),
        });
        final actualSolve = solveC128(
          MatrixC128.fromList(4, 4, aZ),
          MatrixC128.fromList(4, 2, bZ),
        );
        expectCloseComplexList(
          actualSolve.toList(),
          oracleFloat64List(gesvResp, 'x'),
          tol: tolC128,
        );
      },
    );

    test(
      '[F22] oracle batch-request JSON call verifies f32, f64, c64, c128 within 1e-4 / 1e-10',
      () async {
        final a32 = genWellConditionedF32(4, 4, 2210);
        final b32 = genWellConditionedF32(4, 2, 2211);
        final a64 = genWellConditionedF64(4, 4, 2212);
        final b64 = genWellConditionedF64(4, 2, 2213);
        final aC64 = genWellConditionedC64(4, 4, 2214);
        final bC64 = genWellConditionedC64(4, 2, 2215);
        final aC128 = genWellConditionedC128(4, 4, 2216);
        final bC128 = genWellConditionedC128(4, 2, 2217);

        final batch = OracleClient().batch();
        batch.add({
          'op': 'gesv',
          'dtype': 'f32',
          'layout': 'row',
          'n': 4,
          'nrhs': 2,
          'a': toJsonDoubles(a32),
          'b': toJsonDoubles(b32),
        }, key: 'f32');
        batch.add({
          'op': 'gesv',
          'dtype': 'f64',
          'layout': 'row',
          'n': 4,
          'nrhs': 2,
          'a': toJsonDoubles(a64),
          'b': toJsonDoubles(b64),
        }, key: 'f64');
        batch.add({
          'op': 'gesv',
          'dtype': 'c64',
          'layout': 'row',
          'n': 4,
          'nrhs': 2,
          'a': toJsonDoubles(aC64),
          'b': toJsonDoubles(bC64),
        }, key: 'c64');
        batch.add({
          'op': 'gesv',
          'dtype': 'c128',
          'layout': 'row',
          'n': 4,
          'nrhs': 2,
          'a': toJsonDoubles(aC128),
          'b': toJsonDoubles(bC128),
        }, key: 'c128');
        final res = await batch.run();

        expectCloseList(
          solveF32(
            MatrixF32.fromList(4, 4, a32),
            MatrixF32.fromList(4, 2, b32),
          ).toList(),
          oracleFloat64List(res.byKey('f32'), 'x'),
          tol: tolF32,
        );
        expectCloseList(
          solve(
            Matrix.fromList(4, 4, a64),
            Matrix.fromList(4, 2, b64),
          ).toList(),
          oracleFloat64List(res.byKey('f64'), 'x'),
          tol: tolF64,
        );
        expectCloseComplexList(
          solveC64(
            MatrixC64.fromList(4, 4, aC64),
            MatrixC64.fromList(4, 2, bC64),
          ).toList(),
          oracleFloat64List(res.byKey('c64'), 'x'),
          tol: tolC64,
        );
        expectCloseComplexList(
          solveC128(
            MatrixC128.fromList(4, 4, aC128),
            MatrixC128.fromList(4, 2, bC128),
          ).toList(),
          oracleFloat64List(res.byKey('c128'), 'x'),
          tol: tolC128,
        );
      },
    );

    test(
      '[F22] non-unique decomposition differential verification (qr |diag(R)|, svd s, eigh w, eig w_sorted) vs SciPy',
      () async {
        final rect = genWellConditionedF64(6, 4, 2220);
        final spd = genSpdF64(5, 2221);
        final nonSym = genNonSymmetricComplexEigsF64(5, 2222);

        final batch = OracleClient().batch();
        batch.add({
          'op': 'qr',
          'dtype': 'f64',
          'layout': 'row',
          'm': 6,
          'n': 4,
          'a': toJsonDoubles(rect),
          'full': false,
        }, key: 'qr');
        batch.add({
          'op': 'svd',
          'dtype': 'f64',
          'layout': 'row',
          'm': 6,
          'n': 4,
          'a': toJsonDoubles(rect),
        }, key: 'svd');
        batch.add({
          'op': 'eigh',
          'dtype': 'f64',
          'layout': 'row',
          'uplo': 'L',
          'n': 5,
          'a': toJsonDoubles(spd),
        }, key: 'eigh');
        batch.add({
          'op': 'eig',
          'dtype': 'f64',
          'layout': 'row',
          'n': 5,
          'a': toJsonDoubles(nonSym),
        }, key: 'eig');
        final res = await batch.run();

        final qrRes = qr(Matrix.fromList(6, 4, rect));
        final rList = qrRes.r.toList();
        final diagAbs = List<double>.generate(4, (i) => rList[i * 4 + i].abs());
        expectCloseList(
          diagAbs,
          oracleFloat64List(res.byKey('qr'), 'diag_r_abs'),
          tol: tolF64,
        );

        final svdRes = svd(Matrix.fromList(6, 4, rect));
        expectCloseList(
          svdRes.singularValues,
          oracleFloat64List(res.byKey('svd'), 's'),
          tol: tolF64,
        );

        final eighRes = eigh(Matrix.fromList(5, 5, spd));
        expectCloseList(
          eighRes.eigenvalues,
          oracleFloat64List(res.byKey('eigh'), 'w'),
          tol: tolF64,
        );

        final eigRes = eig(Matrix.fromList(5, 5, nonSym));
        expectComplexEigenvaluesClose(
          complex128ListToInterleaved(eigRes.eigenvalues),
          oracleFloat64List(res.byKey('eig'), 'w_sorted'),
          tol: tolC128,
        );
      },
    );

    test(
      '[F22] 3-way parity raw ffi.dart vs high-level openblas.dart vs NumPy/SciPy (trsm, potrf, gelsd)',
      () async {
        final tri = genTriangularF64(4, 2230, triangle: Triangle.lower);
        final rhs = genWellConditionedF64(4, 3, 2231);
        final spd = genSpdF64(4, 2232);
        final aLs = genWellConditionedF64(6, 4, 2233);
        final bLs = genWellConditionedF64(6, 2, 2234);

        final batch = OracleClient().batch();
        batch.add({
          'op': 'trsm',
          'dtype': 'f64',
          'layout': 'row',
          'side': 'L',
          'uplo': 'L',
          'transa': 'N',
          'diag': 'N',
          'm': 4,
          'n': 3,
          'alpha': 2.0,
          'a': toJsonDoubles(tri),
          'b': toJsonDoubles(rhs),
        }, key: 'trsm');
        batch.add({
          'op': 'potrf',
          'dtype': 'f64',
          'layout': 'row',
          'uplo': 'L',
          'n': 4,
          'a': toJsonDoubles(spd),
        }, key: 'potrf');
        batch.add({
          'op': 'gelsd',
          'dtype': 'f64',
          'layout': 'row',
          'm': 6,
          'n': 4,
          'nrhs': 2,
          'a': toJsonDoubles(aLs),
          'b': toJsonDoubles(bLs),
        }, key: 'gelsd');
        final res = await batch.run();

        // 1. trsm 3-way
        final rawTrsm = using((arena) {
          final bPtr = allocF64(arena, rhs);
          ffi_blas.cblas_dtrsm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            4,
            3,
            2.0,
            allocF64(arena, tri),
            4,
            bPtr,
            3,
          );
          return readF64(bPtr, 12);
        });
        final hlTrsm = Matrix.fromList(4, 3, Float64List.fromList(rhs));
        trsm(
          Matrix.fromList(4, 4, tri),
          hlTrsm,
          side: Side.left,
          triangle: Triangle.lower,
          alpha: 2.0,
        );
        final oraTrsm = oracleFloat64List(res.byKey('trsm'), 'b');
        expectCloseList(rawTrsm, oraTrsm, tol: tolF64);
        expectCloseList(hlTrsm.toList(), rawTrsm, tol: tolF64);

        // 2. potrf 3-way
        final rawPotrf = using((arena) {
          final aPtr = allocF64(arena, spd);
          expect(
            ffi_blas.LAPACKE_dpotrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharL,
              4,
              aPtr,
              4,
            ),
            equals(0),
          );
          return readF64(aPtr, 16);
        });
        final hlChol = cholesky(
          Matrix.fromList(4, 4, spd),
          triangle: Triangle.lower,
        ).toList();
        final oraChol = oracleFloat64List(res.byKey('potrf'), 'factor');
        expectCloseList(hlChol, oraChol, tol: tolF64);
        for (var r = 0; r < 4; r++) {
          for (var c = 0; c <= r; c++) {
            expectClose(rawPotrf[r * 4 + c], hlChol[r * 4 + c], tol: tolF64);
          }
        }

        // 3. gelsd 3-way
        final rawGelsd = using((arena) {
          final aPtr = allocF64(arena, aLs);
          final bPtr = allocF64(arena, bLs);
          final sPtr = arena<Double>(4);
          final rank = arena<Int32>(1);
          expect(
            ffi_blas.LAPACKE_dgelsd(
              ffi_blas.LAPACK_ROW_MAJOR,
              6,
              4,
              2,
              aPtr,
              4,
              bPtr,
              2,
              sPtr,
              -1.0,
              rank,
            ),
            equals(0),
          );
          return readF64(bPtr, 8);
        });
        final hlLstsq = lstsq(
          Matrix.fromList(6, 4, aLs),
          Matrix.fromList(6, 2, bLs),
        );
        final oraLstsq = oracleFloat64List(res.byKey('gelsd'), 'x');
        expectCloseList(rawGelsd, oraLstsq, tol: tolF64);
        expectCloseList(hlLstsq.x.toList(), rawGelsd, tol: tolF64);
      },
    );

    test(
      '[F22] differential complex conjugate conventions (dotc vs dotu, gerc vs geru, herk vs syrk) vs oracle',
      () async {
        final x = genVectorC128(5, 2240);
        final y = genVectorC128(5, 2241);
        final aMat = genWellConditionedC128(5, 5, 2242);
        final rect = genWellConditionedC128(4, 3, 2243);
        final cInit = genHpdC128(4, 2244);

        final batch = OracleClient().batch();
        batch.add({
          'op': 'dotu',
          'dtype': 'c128',
          'n': 5,
          'x': toJsonDoubles(x),
          'y': toJsonDoubles(y),
        }, key: 'dotu');
        batch.add({
          'op': 'dotc',
          'dtype': 'c128',
          'n': 5,
          'x': toJsonDoubles(x),
          'y': toJsonDoubles(y),
        }, key: 'dotc');
        batch.add({
          'op': 'geru',
          'dtype': 'c128',
          'layout': 'row',
          'm': 5,
          'n': 5,
          'alpha': [1.0, 0.5],
          'x': toJsonDoubles(x),
          'y': toJsonDoubles(y),
          'a': toJsonDoubles(aMat),
        }, key: 'geru');
        batch.add({
          'op': 'gerc',
          'dtype': 'c128',
          'layout': 'row',
          'm': 5,
          'n': 5,
          'alpha': [1.0, 0.5],
          'x': toJsonDoubles(x),
          'y': toJsonDoubles(y),
          'a': toJsonDoubles(aMat),
        }, key: 'gerc');
        batch.add({
          'op': 'syrk',
          'dtype': 'c128',
          'layout': 'row',
          'uplo': 'L',
          'trans': 'N',
          'n': 4,
          'k': 3,
          'alpha': [1.5, 0.0],
          'a': toJsonDoubles(rect),
          'beta': [0.5, 0.0],
          'c': toJsonDoubles(cInit),
        }, key: 'syrk');
        batch.add({
          'op': 'herk',
          'dtype': 'c128',
          'layout': 'row',
          'uplo': 'L',
          'trans': 'N',
          'n': 4,
          'k': 3,
          'alpha': 1.5,
          'a': toJsonDoubles(rect),
          'beta': 0.5,
          'c': toJsonDoubles(cInit),
        }, key: 'herk');
        final res = await batch.run();

        final du = dotuC128(x, y);
        final dc = dotcC128(x, y);
        final oraDu = oracleComplex(res.byKey('dotu'), 'result');
        final oraDc = oracleComplex(res.byKey('dotc'), 'result');
        expectCloseComplex(
          du.real,
          du.imag,
          oraDu.real,
          oraDu.imag,
          tol: tolC128,
        );
        expectCloseComplex(
          dc.real,
          dc.imag,
          oraDc.real,
          oraDc.imag,
          tol: tolC128,
        );
        // Ensure conjugated and unconjugated dot products actually differ on complex inputs.
        expect(
          (du.real - dc.real).abs() + (du.imag - dc.imag).abs(),
          greaterThan(1e-2),
        );

        using((arena) {
          final aGu = allocC128(arena, aMat);
          ffi_blas.cblas_zgeru(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            5,
            5,
            allocScalarC128(arena, 1.0, 0.5),
            allocC128(arena, x).cast<Void>(),
            1,
            allocC128(arena, y).cast<Void>(),
            1,
            aGu.cast<Void>(),
            5,
          );
          expectCloseComplexList(
            readF64(aGu, 50),
            oracleFloat64List(res.byKey('geru'), 'a'),
            tol: tolC128,
          );

          final aGc = allocC128(arena, aMat);
          ffi_blas.cblas_zgerc(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            5,
            5,
            allocScalarC128(arena, 1.0, 0.5),
            allocC128(arena, x).cast<Void>(),
            1,
            allocC128(arena, y).cast<Void>(),
            1,
            aGc.cast<Void>(),
            5,
          );
          expectCloseComplexList(
            readF64(aGc, 50),
            oracleFloat64List(res.byKey('gerc'), 'a'),
            tol: tolC128,
          );

          final cSyrk = allocC128(arena, cInit);
          ffi_blas.cblas_zsyrk(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            4,
            3,
            allocScalarC128(arena, 1.5, 0.0),
            allocC128(arena, rect).cast<Void>(),
            3,
            allocScalarC128(arena, 0.5, 0.0),
            cSyrk.cast<Void>(),
            4,
          );
          expectCloseComplexList(
            readF64(cSyrk, 32),
            oracleFloat64List(res.byKey('syrk'), 'c'),
            tol: tolC128,
          );

          final cHerk = allocC128(arena, cInit);
          ffi_blas.cblas_zherk(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            4,
            3,
            1.5,
            allocC128(arena, rect).cast<Void>(),
            3,
            0.5,
            cHerk.cast<Void>(),
            4,
          );
          expectCloseComplexList(
            readF64(cHerk, 32),
            oracleFloat64List(res.byKey('herk'), 'c'),
            tol: tolC128,
          );
        });
      },
    );
  });

  group('Tier 1 — Algebraic & Spectral Invariant Verification [F23]', () {
    test(
      '[F23] factorization reconstruction suite (PA==LU, A==LL^H, A==U^H*U, A==QR, A==U*S*V^H) across f64 & c128',
      () {
        const n = 5;
        final a64 = genWellConditionedF64(n, n, 2301);
        final spd64 = genSpdF64(n, 2302);
        final aZ = genWellConditionedC128(n, n, 2303);
        final hpdZ = genHpdC128(n, 2304);

        final lu64 = lu(Matrix.fromList(n, n, a64));
        expectLuReconstruction(
          a64,
          lu64.lu.toList(),
          lu64.ipiv,
          n,
          n,
          tol: tolF64,
        );
        final luZ = luC128(MatrixC128.fromList(n, n, aZ));
        expectLuReconstruction(
          aZ,
          luZ.lu.toList(),
          luZ.ipiv,
          n,
          n,
          isComplex: true,
          tol: tolC128,
        );

        expectCholeskyReconstruction(
          spd64,
          cholesky(
            Matrix.fromList(n, n, spd64),
            triangle: Triangle.lower,
          ).toList(),
          n,
          triangle: Triangle.lower,
          tol: tolF64,
        );
        expectCholeskyReconstruction(
          spd64,
          cholesky(
            Matrix.fromList(n, n, spd64),
            triangle: Triangle.upper,
          ).toList(),
          n,
          triangle: Triangle.upper,
          tol: tolF64,
        );
        expectCholeskyReconstruction(
          hpdZ,
          choleskyC128(
            MatrixC128.fromList(n, n, hpdZ),
            triangle: Triangle.lower,
          ).toList(),
          n,
          triangle: Triangle.lower,
          isComplex: true,
          tol: tolC128,
        );
        expectCholeskyReconstruction(
          hpdZ,
          choleskyC128(
            MatrixC128.fromList(n, n, hpdZ),
            triangle: Triangle.upper,
          ).toList(),
          n,
          triangle: Triangle.upper,
          isComplex: true,
          tol: tolC128,
        );

        final qr64 = qr(Matrix.fromList(n, n, a64));
        expectQrInvariants(
          a64,
          qr64.q.toList(),
          qr64.r.toList(),
          n,
          n,
          tol: tolF64,
        );
        final qrZ = qrC128(MatrixC128.fromList(n, n, aZ));
        expectQrInvariants(
          aZ,
          qrZ.q.toList(),
          qrZ.r.toList(),
          n,
          n,
          isComplex: true,
          tol: tolC128,
        );

        final svd64 = svd(Matrix.fromList(n, n, a64));
        expectSvdInvariants(
          a64,
          svd64.u.toList(),
          svd64.singularValues,
          svd64.vt.toList(),
          n,
          n,
          tol: tolF64,
        );
        final svdZ = svdC128(MatrixC128.fromList(n, n, aZ));
        expectSvdInvariants(
          aZ,
          svdZ.u.toList(),
          svdZ.singularValues,
          svdZ.vt.toList(),
          n,
          n,
          isComplex: true,
          tol: tolC128,
        );
      },
    );

    test(
      '[F23] orthogonality and unitarity suite (Q^H*Q==I, U^H*U==I, V^H*V==I, V_eigh^H*V_eigh==I)',
      () {
        final rect64 = genWellConditionedF64(7, 4, 2310);
        final rectZ = genWellConditionedC128(7, 4, 2311);
        final spd64 = genSpdF64(5, 2312);
        final hpdZ = genHpdC128(5, 2313);

        final qr64 = qr(Matrix.fromList(7, 4, rect64), full: true);
        expectOrthogonalOrUnitary(qr64.q.toList(), 7, 7, tol: tolF64);

        final qrZ = qrC128(MatrixC128.fromList(7, 4, rectZ), full: false);
        expectOrthogonalOrUnitary(
          qrZ.q.toList(),
          7,
          4,
          isComplex: true,
          tol: tolC128,
        );

        final svd64 = svd(Matrix.fromList(7, 4, rect64), fullMatrices: false);
        expectOrthogonalOrUnitary(svd64.u.toList(), 7, 4, tol: tolF64);
        expectOrthogonalOrUnitary(
          svd64.vt.toList(),
          4,
          4,
          checkRows: true,
          tol: tolF64,
        );

        final svdZ = svdC128(
          MatrixC128.fromList(7, 4, rectZ),
          fullMatrices: true,
        );
        expectOrthogonalOrUnitary(
          svdZ.u.toList(),
          7,
          7,
          isComplex: true,
          tol: tolC128,
        );
        expectOrthogonalOrUnitary(
          svdZ.vt.toList(),
          4,
          4,
          isComplex: true,
          checkRows: true,
          tol: tolC128,
        );

        final eigh64 = eigh(Matrix.fromList(5, 5, spd64));
        expectOrthogonalOrUnitary(
          eigh64.eigenvectors!.toList(),
          5,
          5,
          tol: tolF64,
        );

        final eighZ = eighC128(MatrixC128.fromList(5, 5, hpdZ));
        expectOrthogonalOrUnitary(
          eighZ.eigenvectors!.toList(),
          5,
          5,
          isComplex: true,
          tol: tolC128,
        );
      },
    );

    test(
      '[F23] linear system, matrix inverse, and least-squares normal-equation residual suite',
      () {
        final a = genWellConditionedF64(6, 6, 2320);
        final b = genWellConditionedF64(6, 3, 2321);
        final x = solve(Matrix.fromList(6, 6, a), Matrix.fromList(6, 3, b));
        expectLinearResidual(a, x.toList(), b, 6, 3, tol: tolF64);

        final aInv = inverse(Matrix.fromList(6, 6, a));
        expectInverseResiduals(a, aInv.toList(), 6, tol: tolF64);

        final aTall = genWellConditionedF64(9, 4, 2322);
        final bTall = genWellConditionedF64(9, 2, 2323);
        final ls = lstsq(
          Matrix.fromList(9, 4, aTall),
          Matrix.fromList(9, 2, bTall),
        );
        expectLstsqOptimality(
          aTall,
          ls.x.toList(),
          bTall,
          9,
          4,
          2,
          tol: tolF64,
        );
      },
    );

    test(
      '[F23] spectral conservation invariants: tr(A)==sum(lambda), ||A||_F^2==sum(sigma^2), det(SPD)==prod(L_ii^2)',
      () {
        const n = 5;
        final spd = genSpdF64(n, 2330);
        var trace = 0.0;
        for (var i = 0; i < n; i++) {
          trace += spd[i * n + i];
        }
        final eighRes = eigh(Matrix.fromList(n, n, spd));
        final eigSum = eighRes.eigenvalues.fold<double>(0.0, (a, b) => a + b);
        expectClose(eigSum, trace, tol: tolF64, reason: 'tr(A) == sum(lambda)');

        final svdRes = svd(Matrix.fromList(n, n, spd));
        final svSqSum = svdRes.singularValues.fold<double>(
          0.0,
          (a, s) => a + s * s,
        );
        final frobSq = math.pow(frobeniusNorm(spd, n, n), 2).toDouble();
        expectClose(
          svSqSum,
          frobSq,
          tol: tolF64,
          reason: '||A||_F^2 == sum(sigma^2)',
        );

        final chol = cholesky(
          Matrix.fromList(n, n, spd),
          triangle: Triangle.lower,
        ).toList();
        var logDetChol = 0.0;
        var logDetEig = 0.0;
        for (var i = 0; i < n; i++) {
          logDetChol += 2.0 * math.log(chol[i * n + i]);
          logDetEig += math.log(eighRes.eigenvalues[i]);
        }
        expectClose(
          logDetChol,
          logDetEig,
          tol: tolF64,
          reason: 'log det(SPD) == 2*sum(log L_ii)',
        );
      },
    );

    test(
      '[F23] BLAS gemm associativity (A*B)*C == A*(B*C) and distributivity A*(B+C) == A*B + A*C',
      () {
        final a = Matrix.fromList(4, 3, genWellConditionedF64(4, 3, 2340));
        final b = Matrix.fromList(3, 5, genWellConditionedF64(3, 5, 2341));
        final c = Matrix.fromList(5, 4, genWellConditionedF64(5, 4, 2342));

        final leftAssoc = gemm(gemm(a, b), c);
        final rightAssoc = gemm(a, gemm(b, c));
        expectCloseList(
          leftAssoc.toList(),
          rightAssoc.toList(),
          tol: tolF64,
          reason: '(A*B)*C == A*(B*C)',
        );

        final b2Data = genWellConditionedF64(3, 5, 2343);
        final b1Data = b.toList();
        final bSumData = Float64List(15);
        for (var i = 0; i < 15; i++) {
          bSumData[i] = b1Data[i] + b2Data[i];
        }
        final lhs = gemm(a, Matrix.fromList(3, 5, bSumData)).toList();
        final ab1 = gemm(a, b).toList();
        final ab2 = gemm(a, Matrix.fromList(3, 5, b2Data)).toList();
        final rhs = Float64List(20);
        for (var i = 0; i < 20; i++) {
          rhs[i] = ab1[i] + ab2[i];
        }
        expectCloseList(
          lhs,
          rhs,
          tol: tolF64,
          reason: 'A*(B1+B2) == A*B1 + A*B2',
        );
      },
    );
  });
}
