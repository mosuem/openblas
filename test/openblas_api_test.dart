// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

void main() {
  group('NativeBuffer and Matrix lifecycle', () {
    test('NativeBufferF64 and NativeBufferF32 allocate, copy, and dispose', () {
      final b64 = NativeBufferF64.fromList(Float64List.fromList([1.5, -2.5]));
      expect(b64.length, equals(2));
      expect(b64.isDisposed, isFalse);
      expect(b64.toList(), equals([1.5, -2.5]));
      b64.asTypedList()[0] = 4.0;
      expect(b64.toList()[0], equals(4.0));
      b64.dispose();
      b64.dispose();
      expect(b64.isDisposed, isTrue);
      expect(() => b64.pointer, throwsStateError);
      expect(b64.asTypedList, throwsStateError);
      expect(b64.toList, throwsStateError);

      final b32 = NativeBufferF32(3);
      expect(b32.length, equals(3));
      b32.dispose();
      expect(b32.isDisposed, isTrue);
      expect(() => NativeBufferF64(0), throwsArgumentError);
      expect(() => NativeBufferF32(-1), throwsArgumentError);
    });

    test('Matrix constructors, padding, layout, and defensive copying', () {
      final raw = Float64List.fromList([1.0, 2.0, 3.0, 4.0]);
      final mat = Matrix.fromList(2, 2, raw);
      raw[0] = 99.0;
      expect(mat.at(0, 0), equals(1.0));
      expect(mat.at(1, 0), equals(3.0));
      mat.setAt(1, 1, 8.0);
      expect(mat.toList(), equals([1.0, 2.0, 3.0, 8.0]));

      final nat = mat.copy(native: true);
      expect(nat.isNative, isTrue);
      expect(nat.toList(), equals(mat.toList()));
      nat.dispose();
      expect(nat.isDisposed, isTrue);
      expect(() => solve(nat, mat), throwsStateError);

      final id = MatrixC128.identity(2, native: true);
      expect(id.at(0, 0), equals(const Complex128(1.0, 0.0)));
      expect(id.at(0, 1), equals(const Complex128(0.0, 0.0)));
      id.dispose();
    });
  });

  group('BLAS Level 1-3', () {
    test('L1 vector ops match analytical values', () {
      final x = Float64List.fromList([3.0, 4.0]);
      final y = Float64List.fromList([1.0, -2.0]);
      expect(dot(x, y), closeTo(-5.0, 1e-12));
      expect(nrm2(x), closeTo(5.0, 1e-12));
      expect(asum(y), closeTo(3.0, 1e-12));
      expect(iamax(Float64List.fromList([-1.0, 7.0, 2.0])), equals(1));

      final z = Float64List.fromList([1.0, 2.0, 3.0, -1.0]);
      final w = Float64List.fromList([2.0, 1.0, -1.0, 4.0]);
      final d = dotcC128(z, w);
      expect(d.real, closeTo(-3.0, 1e-12));
      expect(d.imag, closeTo(8.0, 1e-12));
    });

    test('L2 and L3 matrix operations match exact algebra', () {
      final a = Matrix.fromList(
        2,
        2,
        Float64List.fromList([1.0, 2.0, 3.0, 4.0]),
      );
      final b = Matrix.fromList(
        2,
        2,
        Float64List.fromList([5.0, 7.0, 6.0, 8.0]),
        layout: MatrixLayout.colMajor,
      );
      final prod = gemm(a, b);
      expect(prod.toList()[0], closeTo(19.0, 1e-12));
      expect(prod.toList()[1], closeTo(22.0, 1e-12));
      expect(prod.toList()[2], closeTo(43.0, 1e-12));
      expect(prod.toList()[3], closeTo(50.0, 1e-12));

      final y = gemv(a, Float64List.fromList([2.0, -1.0]));
      expect(y[0], closeTo(0.0, 1e-12));
      expect(y[1], closeTo(2.0, 1e-12));
    });
  });

  group('LAPACK solvers and decompositions', () {
    test('solve, lu, inverse, cholesky, qr, svd, eigh, eig, lstsq', () {
      final a = Matrix.fromList(
        2,
        2,
        Float64List.fromList([4.0, 1.0, 1.0, 3.0]),
      );
      final b = Matrix.fromList(2, 1, Float64List.fromList([1.0, 2.0]));
      final x = solve(a, b);
      expect(x.toList()[0], closeTo(1.0 / 11.0, 1e-12));
      expect(x.toList()[1], closeTo(7.0 / 11.0, 1e-12));

      final chol = cholesky(a, triangle: Triangle.lower);
      expect(chol.at(0, 1), equals(0.0));
      final xChol = choleskySolve(chol, b, triangle: Triangle.lower);
      expect(xChol.toList()[0], closeTo(1.0 / 11.0, 1e-12));
      expect(xChol.toList()[1], closeTo(7.0 / 11.0, 1e-12));

      final invA = inverse(a);
      final eye = gemm(a, invA);
      expect(eye.at(0, 0), closeTo(1.0, 1e-12));
      expect(eye.at(0, 1), closeTo(0.0, 1e-12));
      expect(eye.at(1, 0), closeTo(0.0, 1e-12));
      expect(eye.at(1, 1), closeTo(1.0, 1e-12));

      final luRes = lu(a);
      expect(luRes.ipiv.length, equals(2));

      final qrRes = qr(a);
      final qrt = gemm(qrRes.q, qrRes.r);
      for (var i = 0; i < 4; i++) {
        expect(qrt.toList()[i], closeTo(a.toList()[i], 1e-12));
      }

      final svdRes = svd(a);
      final eigRes = eigh(a);
      expect(svdRes.singularValues[0], closeTo(eigRes.eigenvalues[1], 1e-12));

      final rot = Matrix.fromList(
        2,
        2,
        Float64List.fromList([0.0, -1.0, 1.0, 0.0]),
      );
      final genEig = eig(rot);
      expect(
        genEig.eigenvalues.map((e) => e.imag.abs()),
        everyElement(closeTo(1.0, 1e-12)),
      );
      expect(genEig.rightEigenvectors, isNotNull);

      final rect = Matrix.fromList(
        3,
        2,
        Float64List.fromList([1.0, 0.0, 0.0, 2.0, 0.0, 0.0]),
      );
      final rhs = Matrix.fromList(3, 1, Float64List.fromList([3.0, 8.0, 5.0]));
      final ls = lstsq(rect, rhs);
      expect(ls.rank, equals(2));
      expect(ls.x.toList()[0], closeTo(3.0, 1e-12));
      expect(ls.x.toList()[1], closeTo(4.0, 1e-12));
    });

    test('threading control and concurrent Isolate.run solves', () async {
      expect(getNumProcs(), greaterThan(0));
      final orig = getNumThreads();
      setNumThreads(1);
      expect(getNumThreads(), equals(1));
      setNumThreads(orig);

      final results = await Future.wait<double>(<Future<double>>[
        for (var i = 0; i < 4; i++)
          Isolate.run(() {
            final a = Matrix.fromList(
              2,
              2,
              Float64List.fromList([4.0, 1.0, 1.0, 3.0]),
            );
            final b = Matrix.fromList(2, 1, Float64List.fromList([5.0, 4.0]));
            return math.sqrt(solve(a, b).toList()[0]);
          }),
      ]);
      expect(results, everyElement(closeTo(1.0, 1e-12)));
    });
  });
}
