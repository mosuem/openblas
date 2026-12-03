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

void main() {
  group('Tier 2 — Two-Tier API Surface Boundary & ABI [F2]', () {
    test(
      '[F2] raw ffi LAPACKE invalid matrix_layout returns info==-1 and invalid lda returns negative info',
      () {
        using((arena) {
          final a = allocF64(arena, genWellConditionedF64(4, 4, 2201));
          final b = allocF64(arena, genWellConditionedF64(4, 1, 2202));
          final ipiv = arena<Int32>(4);

          final badLayoutInfo = ffi_blas.LAPACKE_dgesv(
            999,
            4,
            1,
            a,
            4,
            ipiv,
            b,
            1,
          );
          expect(badLayoutInfo, equals(-1));

          final badLdaInfo = ffi_blas.LAPACKE_dgesv(
            ffi_blas.LAPACK_ROW_MAJOR,
            4,
            1,
            a,
            1, // lda < 4
            ipiv,
            b,
            1,
          );
          expect(badLdaInfo, lessThan(0));
        });
      },
    );

    test(
      '[F2] raw ffi cblas_idamax and cblas_izamax 0-based size_t return on n=1 and max-at-last-index',
      () {
        using((arena) {
          final single64 = allocF64(arena, [-42.5]);
          expect(ffi_blas.cblas_idamax(1, single64, 1), equals(0));

          final singleZ = allocC128(arena, [1.5, -2.5]);
          expect(ffi_blas.cblas_izamax(1, singleZ.cast<Void>(), 1), equals(0));

          final last64 = allocF64(arena, [1.0, -2.0, 3.0, -4.0, 99.5]);
          expect(ffi_blas.cblas_idamax(5, last64, 1), equals(4));

          final lastZ = allocC128(arena, [
            1.0,
            1.0,
            2.0,
            -1.0,
            -3.0,
            0.5,
            10.0,
            -10.0,
          ]);
          expect(ffi_blas.cblas_izamax(4, lastZ.cast<Void>(), 1), equals(3));
        });
      },
    );

    test(
      '[F2] raw ffi openblas_complex_double and lapack_complex_double struct fields align bit-for-bit with Float64List',
      () {
        using((arena) {
          final ob = arena<ffi_blas.openblas_complex_double>(2);
          ob[0].real = 1.25;
          ob[0].imag = -3.5;
          ob[1].real = 7.75;
          ob[1].imag = 0.125;
          final obView = ob.cast<Double>().asTypedList(4);
          expect(obView, equals([1.25, -3.5, 7.75, 0.125]));

          final lp = arena<ffi_blas.lapack_complex_double>(2);
          lp[0].real = -9.5;
          lp[0].imag = 4.25;
          lp[1].real = 0.5;
          lp[1].imag = -6.75;
          final lpView = lp.cast<Double>().asTypedList(4);
          expect(lpView, equals([-9.5, 4.25, 0.5, -6.75]));

          final obF = arena<ffi_blas.openblas_complex_float>(1);
          obF[0].real = 2.5;
          obF[0].imag = -1.25;
          expect(obF.cast<Float>().asTypedList(2), equals([2.5, -1.25]));

          final lpF = arena<ffi_blas.lapack_complex_float>(1);
          lpF[0].real = -4.5;
          lpF[0].imag = 8.25;
          expect(lpF.cast<Float>().asTypedList(2), equals([-4.5, 8.25]));
        });
      },
    );

    test(
      '[F2] raw ffi vs high-level parity for f32 and c64 across trsv, trsm, getri, heevd',
      () {
        const n = 4;
        final tri32 = genTriangularF32(n, 2210, triangle: Triangle.lower);
        final x32 = genVectorF32(n, 2211);
        final b32 = genWellConditionedF32(n, 3, 2212);
        final a32 = genWellConditionedF32(n, n, 2213);
        final hpd64 = genHpdC64(n, 2214);

        // Raw strsv vs high-level solve (via exact trsv check).
        final rawTrsv = using((arena) {
          final xPtr = allocF32(arena, x32);
          ffi_blas.cblas_strsv(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            allocF32(arena, tri32),
            n,
            xPtr,
            1,
          );
          return readF32(xPtr, n);
        });
        final hlTrsv = solveF32(
          MatrixF32.fromList(n, n, tri32),
          MatrixF32.fromList(n, 1, x32),
        );
        expectCloseList(rawTrsv, hlTrsv.toList(), tol: tolF32);

        // Raw strsm vs high-level solveF32.
        final rawTrsm = using((arena) {
          final bPtr = allocF32(arena, b32);
          ffi_blas.cblas_strsm(
            ffi_blas.CBLAS_ORDER.CblasRowMajor,
            ffi_blas.CBLAS_SIDE.CblasLeft,
            ffi_blas.CBLAS_UPLO.CblasLower,
            ffi_blas.CBLAS_TRANSPOSE.CblasNoTrans,
            ffi_blas.CBLAS_DIAG.CblasNonUnit,
            n,
            3,
            1.0,
            allocF32(arena, tri32),
            n,
            bPtr,
            3,
          );
          return readF32(bPtr, n * 3);
        });
        final hlTrsm = solveF32(
          MatrixF32.fromList(n, n, tri32),
          MatrixF32.fromList(n, 3, b32),
        );
        expectCloseList(rawTrsm, hlTrsm.toList(), tol: tolF32);

        // Raw sgetri vs high-level inverseF32.
        final rawInv = using((arena) {
          final aPtr = allocF32(arena, a32);
          final ipiv = arena<Int32>(n);
          expect(
            ffi_blas.LAPACKE_sgetrf(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              n,
              aPtr,
              n,
              ipiv,
            ),
            equals(0),
          );
          expect(
            ffi_blas.LAPACKE_sgetri(
              ffi_blas.LAPACK_ROW_MAJOR,
              n,
              aPtr,
              n,
              ipiv,
            ),
            equals(0),
          );
          return readF32(aPtr, n * n);
        });
        expectCloseList(
          rawInv,
          inverseF32(MatrixF32.fromList(n, n, a32)).toList(),
          tol: tolF32,
        );

        // Raw cheevd vs high-level eighC64.
        final rawW = using((arena) {
          final aPtr = allocLapackC64(arena, hpd64);
          final wPtr = arena<Float>(n);
          expect(
            ffi_blas.LAPACKE_cheevd(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharL,
              n,
              aPtr,
              n,
              wPtr,
            ),
            equals(0),
          );
          return readF32(wPtr, n);
        });
        final hlEigh = eighC64(MatrixC64.fromList(n, n, hpd64));
        expectCloseList(rawW, hlEigh.eigenvalues, tol: tolC64);
      },
    );

    test(
      '[F2] raw ffi LAPACKE_dgeev_work and zheevd_work minimal vs optimal lwork match high-level eig/eigh',
      () {
        const n = 5;
        final nonSym = genNonSymmetricComplexEigsF64(n, 2220);
        final hpd = genHpdC128(n, 2221);

        final hlEig = eig(Matrix.fromList(n, n, nonSym));
        final hlW = complex128ListToInterleaved(hlEig.eigenvalues);

        // Minimal lwork for dgeev with jobvr='V' is 4*n.
        using((arena) {
          final aMin = allocF64(arena, nonSym);
          final wr = arena<Double>(n);
          final wi = arena<Double>(n);
          final vl = arena<Double>(1);
          final vr = arena<Double>(n * n);
          const minLwork = 4 * n;
          expect(
            ffi_blas.LAPACKE_dgeev_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              n,
              aMin,
              n,
              wr,
              wi,
              vl,
              1,
              vr,
              n,
              arena<Double>(minLwork),
              minLwork,
            ),
            equals(0),
          );
          final wMin = Float64List(2 * n);
          for (var i = 0; i < n; i++) {
            wMin[2 * i] = wr[i];
            wMin[2 * i + 1] = wi[i];
          }
          expectComplexEigenvaluesClose(wMin, hlW, tol: tolC128);

          // Optimal lwork via query.
          final aOpt = allocF64(arena, nonSym);
          final q = arena<Double>(1);
          expect(
            ffi_blas.LAPACKE_dgeev_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              n,
              aOpt,
              n,
              wr,
              wi,
              vl,
              1,
              vr,
              n,
              q,
              -1,
            ),
            equals(0),
          );
          final optLwork = math.max(minLwork, q.value.ceil());
          expect(
            ffi_blas.LAPACKE_dgeev_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharN,
              lapackCharV,
              n,
              aOpt,
              n,
              wr,
              wi,
              vl,
              1,
              vr,
              n,
              arena<Double>(optLwork),
              optLwork,
            ),
            equals(0),
          );
          final wOpt = Float64List(2 * n);
          for (var i = 0; i < n; i++) {
            wOpt[2 * i] = wr[i];
            wOpt[2 * i + 1] = wi[i];
          }
          expectComplexEigenvaluesClose(wOpt, hlW, tol: tolC128);
        });

        // zheevd_work minimal (lwork=2*n+n*n, lrwork=1+5*n+2*n*n, liwork=3+5*n) vs optimal.
        final hlEigh = eighC128(MatrixC128.fromList(n, n, hpd));
        using((arena) {
          final aMin = allocLapackC128(arena, hpd);
          final wMin = arena<Double>(n);
          const minLw = 2 * n + n * n;
          const minLrw = 1 + 5 * n + 2 * n * n;
          const minLiw = 3 + 5 * n;
          expect(
            ffi_blas.LAPACKE_zheevd_work(
              ffi_blas.LAPACK_ROW_MAJOR,
              lapackCharV,
              lapackCharL,
              n,
              aMin,
              n,
              wMin,
              arena<ffi_blas.lapack_complex_double>(minLw),
              minLw,
              arena<Double>(minLrw),
              minLrw,
              arena<Int32>(minLiw),
              minLiw,
            ),
            equals(0),
          );
          expectCloseList(readF64(wMin, n), hlEigh.eigenvalues, tol: tolC128);
        });
      },
    );
  });

  group('Tier 2 — Dual Buffer Modes Boundary & Safety [F3]', () {
    test(
      '[F3] zero-copy NativeBufferF64 and Matrix.native live aliasing between asTypedList() and pointer',
      () {
        final buf = NativeBufferF64(4);
        final mat = Matrix.native(2, 2);
        try {
          buf.asTypedList().setAll(0, [1.0, 2.0, 3.0, 4.0]);
          ffi_blas.cblas_dscal(4, 3.0, buf.pointer, 1);
          expect(buf.asTypedList(), equals([3.0, 6.0, 9.0, 12.0]));

          final view = mat.asTypedList();
          view.setAll(0, [2.0, 0.0, 0.0, 5.0]);
          final sq = gemm(mat, mat);
          expectCloseList(sq.toList(), [4.0, 0.0, 0.0, 25.0], tol: tolF64);
          view[0] = 7.0;
          expect(mat.asTypedList()[0], equals(7.0));
        } finally {
          buf.dispose();
          mat.dispose();
        }
      },
    );

    test(
      '[F3] copy isolation: mutating caller Float64List after fromList/native(initialData:) or toList() does not corrupt Matrix',
      () {
        final src = Float64List.fromList([1.0, 2.0, 3.0, 4.0]);
        final mCopy = Matrix.fromList(2, 2, src);
        final mNative = Matrix.native(2, 2, initialData: src);
        try {
          src[0] = -999.0;
          src[3] = -888.0;
          expect(mCopy.toList(), equals([1.0, 2.0, 3.0, 4.0]));
          expect(mNative.toList(), equals([1.0, 2.0, 3.0, 4.0]));

          final exported = mNative.toList();
          exported[1] = 777.0;
          expect(mNative.toList()[1], equals(2.0));
        } finally {
          mNative.dispose();
        }
      },
    );

    test(
      '[F3] Matrix.copy(native: true) and Matrix.copy(native: false) preserve data, layout, and non-unit leadingDimension',
      () {
        const rows = 3;
        const cols = 4;
        const ld = 6;
        final padded = packWithPaddingF64(
          genWellConditionedF64(rows, cols, 2301),
          rows,
          cols,
          MatrixLayout.rowMajor,
          ld,
        );
        final src = Matrix.fromList(
          rows,
          cols,
          padded,
          layout: MatrixLayout.rowMajor,
          leadingDimension: ld,
        );
        final asNative = src.copy(native: true);
        final backToCopy = asNative.copy(native: false);
        try {
          expect(asNative.isNative, isTrue);
          expect(asNative.rows, equals(rows));
          expect(asNative.cols, equals(cols));
          expect(asNative.layout, equals(MatrixLayout.rowMajor));
          expect(asNative.leadingDimension, greaterThanOrEqualTo(cols));
          expect(
            extractActiveSubmatrix(
              asNative.toList(),
              rows,
              cols,
              asNative.layout,
              asNative.leadingDimension,
            ),
            equals(
              extractActiveSubmatrix(
                padded,
                rows,
                cols,
                MatrixLayout.rowMajor,
                ld,
              ),
            ),
          );

          expect(backToCopy.isNative, isFalse);
          expect(backToCopy.layout, equals(MatrixLayout.rowMajor));
          expect(
            extractActiveSubmatrix(
              backToCopy.toList(),
              rows,
              cols,
              backToCopy.layout,
              backToCopy.leadingDimension,
            ),
            equals(
              extractActiveSubmatrix(
                padded,
                rows,
                cols,
                MatrixLayout.rowMajor,
                ld,
              ),
            ),
          );
        } finally {
          asNative.dispose();
        }
      },
    );

    test(
      '[F3] NativeBufferF64 and NativeBufferF32 reject zero and negative lengths with ArgumentError',
      () {
        expect(() => NativeBufferF64(0), throwsArgumentError);
        expect(() => NativeBufferF64(-1), throwsArgumentError);
        expect(() => NativeBufferF64(-100), throwsArgumentError);
        expect(() => NativeBufferF32(0), throwsArgumentError);
        expect(() => NativeBufferF32(-5), throwsArgumentError);
      },
    );

    test(
      '[F3] Matrix.fromList and Matrix.native(initialData:) reject undersized TypedData buffer with ArgumentError',
      () {
        expect(
          () => Matrix.fromList(3, 3, Float64List(8)),
          throwsArgumentError,
        );
        expect(
          () => Matrix.native(3, 3, initialData: Float64List(5)),
          throwsArgumentError,
        );
        expect(
          () => MatrixF32.fromList(2, 4, Float32List(7)),
          throwsArgumentError,
        );
        expect(
          () => MatrixC128.fromList(2, 2, Float64List(6)),
          throwsArgumentError,
        );
        expect(
          () => MatrixC64.fromList(2, 2, Float32List(7)),
          throwsArgumentError,
        );
      },
    );
  });

  group('Tier 2 — NativeFinalizer & Dispose Boundary Safety [F4]', () {
    test(
      '[F4] NativeBufferF64 and NativeBufferF32 throw StateError on pointer and asTypedList() after dispose()',
      () {
        final b64 = NativeBufferF64(8);
        b64.dispose();
        expect(b64.isDisposed, isTrue);
        expect(() => b64.pointer, throwsStateError);
        expect(() => b64.asTypedList(), throwsStateError);

        final b32 = NativeBufferF32(8);
        b32.dispose();
        expect(b32.isDisposed, isTrue);
        expect(() => b32.pointer, throwsStateError);
        expect(() => b32.asTypedList(), throwsStateError);
      },
    );

    test(
      '[F4] Matrix.native throws StateError on asTypedList(), toList(), copy(), and gemm/solve/svd after dispose()',
      () {
        final a = Matrix.native(
          3,
          3,
          initialData: genWellConditionedF64(3, 3, 2401),
        );
        final b = Matrix.identity(3);
        a.dispose();
        expect(a.isDisposed, isTrue);
        expect(() => a.asTypedList(), throwsStateError);
        expect(() => a.toList(), throwsStateError);
        expect(() => a.copy(), throwsStateError);
        expect(() => gemm(a, b), throwsStateError);
        expect(() => solve(a, b), throwsStateError);
        expect(() => svd(a), throwsStateError);
      },
    );

    test(
      '[F4] MatrixF32.native, MatrixC64.native, MatrixC128.native throw StateError on post-dispose access',
      () {
        final m32 = MatrixF32.native(2, 2);
        final mC64 = MatrixC64.native(2, 2);
        final mC128 = MatrixC128.native(2, 2);

        m32.dispose();
        mC64.dispose();
        mC128.dispose();

        expect(() => m32.asTypedList(), throwsStateError);
        expect(() => m32.toList(), throwsStateError);
        expect(() => mC64.asTypedList(), throwsStateError);
        expect(() => mC64.toList(), throwsStateError);
        expect(() => mC128.asTypedList(), throwsStateError);
        expect(() => mC128.toList(), throwsStateError);
      },
    );

    test(
      '[F4] TypedData-backed Matrix.fromList handles repeated dispose() idempotently without error',
      () {
        final m = Matrix.fromList(3, 3, genWellConditionedF64(3, 3, 2410));
        expect(m.isNative, isFalse);
        m.dispose();
        m.dispose();
        m.dispose();
        expect(m.isDisposed, isTrue);
      },
    );

    test(
      '[F4] interleaved explicit dispose() and dropped NativeFinalizer buffers over 1000 iterations (detach prevents double-free)',
      () {
        var acc = 0.0;
        for (var i = 0; i < 1000; i++) {
          final b = NativeBufferF64(16);
          b.asTypedList()[0] = i.toDouble();
          acc += b.asTypedList()[0];
          if (i.isEven) {
            b.dispose();
            b.dispose(); // idempotent check after detach
          }
          final m = Matrix.native(3, 3);
          m.asTypedList()[0] = 1.0;
          if (i % 3 == 0) {
            m.dispose();
          }
        }
        expect(acc, equals(999.0 * 1000.0 / 2.0));
      },
    );
  });
}
