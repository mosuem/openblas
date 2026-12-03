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

void main() {
  group('Tier 1 — Two-Tier API Surface [F2]', () {
    test(
      '[F2] raw ffi CBLAS and LAPACKE layout/enum constants and complex struct ABI sizes',
      () {
        expect(cblasEnumInt(ffi_blas.CBLAS_ORDER.CblasRowMajor), equals(101));
        expect(cblasEnumInt(ffi_blas.CBLAS_ORDER.CblasColMajor), equals(102));
        expect(
          cblasEnumInt(ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans),
          equals(111),
        );
        expect(cblasEnumInt(ffi_blas.CBLAS_TRANSPOSE.CblasTrans), equals(112));
        expect(
          cblasEnumInt(ffi_blas.CBLAS_TRANSPOSE.CblasConjTrans),
          equals(113),
        );
        expect(cblasEnumInt(ffi_blas.CBLAS_UPLO.CblasUpper), equals(121));
        expect(cblasEnumInt(ffi_blas.CBLAS_UPLO.CblasLower), equals(122));
        expect(cblasEnumInt(ffi_blas.CBLAS_DIAG.CblasNonUnit), equals(131));
        expect(cblasEnumInt(ffi_blas.CBLAS_DIAG.CblasUnit), equals(132));
        expect(cblasEnumInt(ffi_blas.CBLAS_SIDE.CblasLeft), equals(141));
        expect(cblasEnumInt(ffi_blas.CBLAS_SIDE.CblasRight), equals(142));

        expect(ffi_blas.LAPACK_ROW_MAJOR, equals(101));
        expect(ffi_blas.LAPACK_COL_MAJOR, equals(102));

        expect(sizeOf<ffi_blas.openblas_complex_float>(), equals(8));
        expect(sizeOf<ffi_blas.openblas_complex_double>(), equals(16));
        expect(sizeOf<ffi_blas.lapack_complex_float>(), equals(8));
        expect(sizeOf<ffi_blas.lapack_complex_double>(), equals(16));
      },
    );

    test(
      '[F2] raw ffi cblas_dgemm and cblas_zdotc_sub match high-level gemm and dotcC128',
      () {
        const m = 4;
        const k = 3;
        const n = 5;
        final aData = genWellConditionedF64(m, k, 201);
        final bData = genWellConditionedF64(k, n, 202);
        final cInit = genWellConditionedF64(m, n, 203);

        final rawC = using((arena) {
          final aPtr = allocF64(arena, aData);
          final bPtr = allocF64(arena, bData);
          final cPtr = allocF64(arena, cInit);
          ffi_blas.cblas_dgemm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            k,
            1.75,
            aPtr,
            k,
            bPtr,
            n,
            -0.5,
            cPtr,
            n,
          );
          return readF64(cPtr, m * n);
        });

        final aMat = Matrix.fromList(m, k, aData);
        final bMat = Matrix.fromList(k, n, bData);
        final cMat = Matrix.fromList(m, n, Float64List.fromList(cInit));
        final hlC = gemm(aMat, bMat, alpha: 1.75, beta: -0.5, c: cMat);
        expectCloseList(hlC.toList(), rawC, tol: tolF64);

        // Complex dotc_sub vs high-level dotcC128.
        final xC = genVectorC128(6, 204);
        final yC = genVectorC128(6, 205);
        final rawDot = using((arena) {
          final xPtr = allocC128(arena, xC);
          final yPtr = allocC128(arena, yC);
          final retPtr = arena<ffi_blas.openblas_complex_double>();
          ffi_blas.cblas_zdotc_sub(
            6,
            xPtr.cast<Void>(),
            1,
            yPtr.cast<Void>(),
            1,
            retPtr.cast<Void>(),
          );
          return Complex128(retPtr.ref.real, retPtr.ref.imag);
        });
        final hlDot = dotcC128(xC, yC);
        expectCloseComplex(
          hlDot.real,
          hlDot.imag,
          rawDot.real,
          rawDot.imag,
          tol: tolC128,
        );
      },
    );

    test('[F2] raw ffi LAPACKE_dgesv matches high-level solve', () {
      const n = 5;
      const nrhs = 2;
      final aData = genWellConditionedF64(n, n, 210);
      final bData = genWellConditionedF64(n, nrhs, 211);

      final rawX = using((arena) {
        final aPtr = allocF64(arena, aData);
        final bPtr = allocF64(arena, bData);
        final ipiv = arena<Int32>(n);
        final info = ffi_blas.LAPACKE_dgesv(
          ffi_blas.LAPACK_ROW_MAJOR,
          n,
          nrhs,
          aPtr,
          n,
          ipiv,
          bPtr,
          nrhs,
        );
        expect(info, equals(0));
        return readF64(bPtr, n * nrhs);
      });

      final hlX = solve(
        Matrix.fromList(n, n, aData),
        Matrix.fromList(n, nrhs, bData),
      );
      expectCloseList(hlX.toList(), rawX, tol: tolF64);
      expectLinearResidual(aData, hlX.toList(), bData, n, nrhs, tol: tolF64);
    });

    test(
      '[F2] high-level Complex64, Complex128, enums, and LapackException public contract',
      () {
        const c64 = Complex64(1.5, -2.25);
        expect(c64.real, equals(1.5));
        expect(c64.imag, equals(-2.25));

        const c128 = Complex128(-3.125, 4.75);
        expect(c128.real, equals(-3.125));
        expect(c128.imag, equals(4.75));

        expect(
          MatrixLayout.values,
          containsAll([MatrixLayout.rowMajor, MatrixLayout.colMajor]),
        );
        expect(
          Transpose.values,
          containsAll([
            Transpose.noTrans,
            Transpose.trans,
            Transpose.conjTrans,
          ]),
        );
        expect(Triangle.values, containsAll([Triangle.upper, Triangle.lower]));
        expect(Side.values, containsAll([Side.left, Side.right]));
        expect(Diagonal.values, containsAll([Diagonal.nonUnit, Diagonal.unit]));

        final ex = LapackException('dgesv', 3, 'Matrix is singular at U(3,3)');
        expect(ex, isA<Exception>());
        expect(ex.operation, equals('dgesv'));
        expect(ex.info, equals(3));
        expect(ex.message, contains('singular'));
      },
    );

    test(
      '[F2] raw ffi LAPACKE_dgesdd_work workspace query (lwork=-1) matches high-level svd',
      () {
        const m = 6;
        const n = 4;
        const k = 4;
        final aData = genWellConditionedF64(m, n, 220);

        final rawS = using((arena) {
          final aPtr = allocF64(arena, aData);
          final sPtr = arena<Double>(k);
          final uPtr = arena<Double>(m * m);
          final vtPtr = arena<Double>(n * n);
          final iwork = arena<Int32>(8 * k);
          final workQuery = arena<Double>(1);

          final qInfo = ffi_blas.LAPACKE_dgesdd_work(
            ffi_blas.LAPACK_ROW_MAJOR,
            lapackCharA,
            m,
            n,
            aPtr,
            n,
            sPtr,
            uPtr,
            m,
            vtPtr,
            n,
            workQuery,
            -1,
            iwork,
          );
          expect(qInfo, equals(0));
          final lwork = math.max(1, workQuery.value.ceil());
          final work = arena<Double>(lwork);

          final info = ffi_blas.LAPACKE_dgesdd_work(
            ffi_blas.LAPACK_ROW_MAJOR,
            lapackCharA,
            m,
            n,
            aPtr,
            n,
            sPtr,
            uPtr,
            m,
            vtPtr,
            n,
            work,
            lwork,
            iwork,
          );
          expect(info, equals(0));
          expectSvdInvariants(
            aData,
            readF64(uPtr, m * m),
            readF64(sPtr, k),
            readF64(vtPtr, n * n),
            m,
            n,
            tol: tolF64,
          );
          return readF64(sPtr, k);
        });

        final hlRes = svd(Matrix.fromList(m, n, aData));
        expectCloseList(hlRes.singularValues, rawS, tol: tolF64);
        expectSvdInvariants(
          aData,
          hlRes.u.toList(),
          hlRes.singularValues,
          hlRes.vt.toList(),
          m,
          n,
          tol: tolF64,
        );
      },
    );
  });

  group('Tier 1 — Dual Buffer Modes [F3]', () {
    test(
      '[F3] TypedData copy path (Matrix.fromList / MatrixF32.fromList) leaves caller input untouched',
      () {
        final aOrig = genWellConditionedF64(4, 4, 301);
        final bOrig = genWellConditionedF64(4, 2, 302);
        final aSnap = Float64List.fromList(aOrig);
        final bSnap = Float64List.fromList(bOrig);

        final aMat = Matrix.fromList(4, 4, aOrig);
        final bMat = Matrix.fromList(4, 2, bOrig);
        expect(aMat.isNative, isFalse);
        expect(bMat.isNative, isFalse);

        final xMat = solve(aMat, bMat);
        expect(aOrig, equals(aSnap));
        expect(bOrig, equals(bSnap));
        expectLinearResidual(aOrig, xMat.toList(), bOrig, 4, 2, tol: tolF64);

        final a32 = genWellConditionedF32(3, 3, 303);
        final b32 = genWellConditionedF32(3, 1, 304);
        final a32Snap = Float32List.fromList(a32);
        final b32Snap = Float32List.fromList(b32);
        final x32 = solveF32(
          MatrixF32.fromList(3, 3, a32),
          MatrixF32.fromList(3, 1, b32),
        );
        expect(a32, equals(a32Snap));
        expect(b32, equals(b32Snap));
        expectLinearResidual(a32, x32.toList(), b32, 3, 1, tol: tolF32);
      },
    );

    test(
      '[F3] zero-copy NativeBufferF64 allocation, asTypedList view, and raw cblas_dgemv',
      () {
        const m = 4;
        const n = 3;
        final aData = genWellConditionedF64(m, n, 310);
        final xData = genVectorF64(n, 311);
        final yInit = genVectorF64(m, 312);

        final aBuf = NativeBufferF64.fromList(aData);
        final xBuf = NativeBufferF64.fromList(xData);
        final yBuf = NativeBufferF64(m);
        try {
          expect(aBuf.length, equals(m * n));
          expect(yBuf.length, equals(m));
          expect(yBuf.isDisposed, isFalse);
          yBuf.asTypedList().setAll(0, yInit);

          ffi_blas.cblas_dgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            2.0,
            aBuf.pointer,
            n,
            xBuf.pointer,
            1,
            0.5,
            yBuf.pointer,
            1,
          );

          final expected = Float64List(m);
          for (var r = 0; r < m; r++) {
            var acc = 0.0;
            for (var c = 0; c < n; c++) {
              acc += aData[r * n + c] * xData[c];
            }
            expected[r] = 2.0 * acc + 0.5 * yInit[r];
          }
          expectCloseList(yBuf.asTypedList(), expected, tol: tolF64);
        } finally {
          aBuf.dispose();
          xBuf.dispose();
          yBuf.dispose();
        }
      },
    );

    test(
      '[F3] zero-copy NativeBufferF32 allocation, asTypedList view, and raw cblas_sgemv',
      () {
        const m = 3;
        const n = 4;
        final aData = genWellConditionedF32(m, n, 320);
        final xData = genVectorF32(n, 321);
        final yInit = genVectorF32(m, 322);

        final aBuf = NativeBufferF32.fromList(aData);
        final xBuf = NativeBufferF32.fromList(xData);
        final yBuf = NativeBufferF32(m);
        try {
          expect(aBuf.length, equals(m * n));
          expect(yBuf.length, equals(m));
          yBuf.asTypedList().setAll(0, yInit);

          ffi_blas.cblas_sgemv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            m,
            n,
            1.5,
            aBuf.pointer,
            n,
            xBuf.pointer,
            1,
            -0.25,
            yBuf.pointer,
            1,
          );

          final expected = Float64List(m);
          for (var r = 0; r < m; r++) {
            var acc = 0.0;
            for (var c = 0; c < n; c++) {
              acc += aData[r * n + c] * xData[c];
            }
            expected[r] = 1.5 * acc - 0.25 * yInit[r];
          }
          expectCloseList(yBuf.asTypedList(), expected, tol: tolF32);
        } finally {
          aBuf.dispose();
          xBuf.dispose();
          yBuf.dispose();
        }
      },
    );

    test(
      '[F3] zero-copy Matrix.native across f64, f32, c64, c128 in gemm and solve',
      () {
        const n = 4;
        final a64 = Matrix.native(
          n,
          n,
          initialData: genWellConditionedF64(n, n, 330),
        );
        final b64 = Matrix.native(
          n,
          2,
          initialData: genWellConditionedF64(n, 2, 331),
        );
        final a32 = MatrixF32.native(
          n,
          n,
          initialData: genWellConditionedF32(n, n, 332),
        );
        final b32 = MatrixF32.native(
          n,
          2,
          initialData: genWellConditionedF32(n, 2, 333),
        );
        final aC64 = MatrixC64.native(
          n,
          n,
          initialData: genWellConditionedC64(n, n, 334),
        );
        final bC64 = MatrixC64.native(
          n,
          2,
          initialData: genWellConditionedC64(n, 2, 335),
        );
        final aC128 = MatrixC128.native(
          n,
          n,
          initialData: genWellConditionedC128(n, n, 336),
        );
        final bC128 = MatrixC128.native(
          n,
          2,
          initialData: genWellConditionedC128(n, 2, 337),
        );
        try {
          expect(a64.isNative, isTrue);
          expect(a32.isNative, isTrue);
          expect(aC64.isNative, isTrue);
          expect(aC128.isNative, isTrue);

          final x64 = solve(a64, b64);
          final prod64 = gemm(a64, x64);
          expectCloseList(prod64.toList(), b64.toList(), tol: tolF64);

          final x32 = solveF32(a32, b32);
          final prod32 = gemmF32(a32, x32);
          expectCloseList(prod32.toList(), b32.toList(), tol: tolF32);

          final xC64 = solveC64(aC64, bC64);
          final prodC64 = gemmC64(aC64, xC64);
          expectCloseComplexList(prodC64.toList(), bC64.toList(), tol: tolC64);

          final xC128 = solveC128(aC128, bC128);
          final prodC128 = gemmC128(aC128, xC128);
          expectCloseComplexList(
            prodC128.toList(),
            bC128.toList(),
            tol: tolC128,
          );
        } finally {
          a64.dispose();
          b64.dispose();
          a32.dispose();
          b32.dispose();
          aC64.dispose();
          bC64.dispose();
          aC128.dispose();
          bC128.dispose();
        }
      },
    );

    test(
      '[F3] TypedData copy path and zero-copy native path agree identically across gemm, qr, svd, solve',
      () {
        const n = 5;
        final aData = genWellConditionedF64(n, n, 340);
        final bData = genWellConditionedF64(n, 3, 341);

        final aCopy = Matrix.fromList(n, n, aData);
        final bCopy = Matrix.fromList(n, 3, bData);
        final aNative = Matrix.native(n, n, initialData: aData);
        final bNative = Matrix.native(n, 3, initialData: bData);
        try {
          expectCloseList(
            gemm(aCopy, bCopy).toList(),
            gemm(aNative, bNative).toList(),
            tol: tolF64,
          );
          expectCloseList(
            solve(aCopy, bCopy).toList(),
            solve(aNative, bNative).toList(),
            tol: tolF64,
          );
          final qrCopy = qr(aCopy);
          final qrNative = qr(aNative);
          expectCloseList(qrCopy.q.toList(), qrNative.q.toList(), tol: tolF64);
          expectCloseList(qrCopy.r.toList(), qrNative.r.toList(), tol: tolF64);

          final svdCopy = svd(aCopy);
          final svdNative = svd(aNative);
          expectCloseList(
            svdCopy.singularValues,
            svdNative.singularValues,
            tol: tolF64,
          );
        } finally {
          aNative.dispose();
          bNative.dispose();
        }
      },
    );
  });

  group('Tier 1 — NativeFinalizer & Idempotent Dispose [F4]', () {
    test(
      '[F4] NativeBufferF64 and NativeBufferF32 explicit dispose transitions isDisposed cleanly',
      () {
        final buf64 = NativeBufferF64(16);
        final buf32 = NativeBufferF32(16);
        expect(buf64.isDisposed, isFalse);
        expect(buf32.isDisposed, isFalse);
        buf64.asTypedList()[0] = 42.5;
        buf32.asTypedList()[0] = -12.25;
        expect(buf64.asTypedList()[0], equals(42.5));
        expect(buf32.asTypedList()[0], equals(-12.25));

        buf64.dispose();
        buf32.dispose();
        expect(buf64.isDisposed, isTrue);
        expect(buf32.isDisposed, isTrue);
      },
    );

    test(
      '[F4] Matrix.native, MatrixF32.native, MatrixC64.native, MatrixC128.native explicit dispose',
      () {
        final m64 = Matrix.native(3, 3);
        final m32 = MatrixF32.native(3, 3);
        final mC64 = MatrixC64.native(3, 3);
        final mC128 = MatrixC128.native(3, 3);

        expect(m64.isDisposed, isFalse);
        expect(m32.isDisposed, isFalse);
        expect(mC64.isDisposed, isFalse);
        expect(mC128.isDisposed, isFalse);

        m64.dispose();
        m32.dispose();
        mC64.dispose();
        mC128.dispose();

        expect(m64.isDisposed, isTrue);
        expect(m32.isDisposed, isTrue);
        expect(mC64.isDisposed, isTrue);
        expect(mC128.isDisposed, isTrue);
      },
    );

    test(
      '[F4] explicit dispose is idempotent (2x and 3x calls) on NativeBuffer and Matrix.native',
      () {
        final buf64 = NativeBufferF64(32);
        final buf32 = NativeBufferF32(32);
        final mat = Matrix.native(4, 4);
        final matC = MatrixC128.native(4, 4);

        for (var i = 0; i < 3; i++) {
          buf64.dispose();
          buf32.dispose();
          mat.dispose();
          matC.dispose();
        }
        expect(buf64.isDisposed, isTrue);
        expect(buf32.isDisposed, isTrue);
        expect(mat.isDisposed, isTrue);
        expect(matC.isDisposed, isTrue);
      },
    );

    test(
      '[F4] NativeFinalizer reclaims 500 dropped NativeBuffer and Matrix.native instances without crash',
      () {
        var checksum = 0.0;
        for (var i = 0; i < 500; i++) {
          final b64 = NativeBufferF64(64);
          b64.asTypedList()[0] = i.toDouble();
          checksum += b64.asTypedList()[0];

          final b32 = NativeBufferF32(64);
          b32.asTypedList()[0] = 1.0;

          final m = Matrix.native(4, 4);
          m.asTypedList()[0] = 2.0;
          checksum += m.asTypedList()[0];
        }
        expect(checksum, greaterThan(0.0));
      },
    );

    test(
      '[F4] driver result matrices from lu, qr, svd, cholesky, eig, eigh, lstsq dispose cleanly',
      () {
        final a = Matrix.fromList(4, 4, genWellConditionedF64(4, 4, 410));
        final spd = Matrix.fromList(4, 4, genSpdF64(4, 411));
        final b = Matrix.fromList(4, 2, genWellConditionedF64(4, 2, 412));

        final luRes = lu(a);
        final qrRes = qr(a);
        final svdRes = svd(a);
        final cholRes = cholesky(spd);
        final eighRes = eigh(spd);
        final eigRes = eig(a);
        final lstsqRes = lstsq(a, b);

        luRes.lu.dispose();
        expect(luRes.lu.isDisposed, isTrue);

        qrRes.q.dispose();
        expect(qrRes.q.isDisposed, isTrue);
        qrRes.r.dispose();
        expect(qrRes.r.isDisposed, isTrue);

        svdRes.u.dispose();
        expect(svdRes.u.isDisposed, isTrue);
        svdRes.vt.dispose();
        expect(svdRes.vt.isDisposed, isTrue);

        cholRes.dispose();
        expect(cholRes.isDisposed, isTrue);

        final eighVecs = eighRes.eigenvectors;
        expect(eighVecs, isNotNull);
        if (eighVecs != null) {
          eighVecs.dispose();
          expect(eighVecs.isDisposed, isTrue);
        }

        final eigVecs = eigRes.rightEigenvectors;
        expect(eigVecs, isNotNull);
        if (eigVecs != null) {
          eigVecs.dispose();
          expect(eigVecs.isDisposed, isTrue);
        }

        lstsqRes.x.dispose();
        expect(lstsqRes.x.isDisposed, isTrue);

        // Second dispose must also be idempotent regardless of backing storage.
        luRes.lu.dispose();
        expect(luRes.lu.isDisposed, isTrue);
        qrRes.q.dispose();
        expect(qrRes.q.isDisposed, isTrue);
        qrRes.r.dispose();
        expect(qrRes.r.isDisposed, isTrue);
        svdRes.u.dispose();
        expect(svdRes.u.isDisposed, isTrue);
        svdRes.vt.dispose();
        expect(svdRes.vt.isDisposed, isTrue);
        cholRes.dispose();
        expect(cholRes.isDisposed, isTrue);
        eighVecs?.dispose();
        expect(eighVecs?.isDisposed, isTrue);
        eigVecs?.dispose();
        expect(eigVecs?.isDisposed, isTrue);
        lstsqRes.x.dispose();
        expect(lstsqRes.x.isDisposed, isTrue);
      },
    );
  });
}
