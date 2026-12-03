@Tags(['tier2'])
library;

import 'dart:isolate';
import 'dart:math' as math;

import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

import 'helpers/matrix_assertions.dart';

void main() {
  int? initialThreads;

  setUpAll(() {
    initialThreads = getNumThreads();
  });

  tearDownAll(() {
    final saved = initialThreads;
    if (saved != null) {
      setNumThreads(saved);
    }
  });

  group('Tier 2 — OpenBLAS Thread Control Boundary & Stress [F12]', () {
    test(
      '[F12] setNumThreads(0), setNumThreads(-1), and setNumThreads(-100) throw ArgumentError',
      () {
        expect(() => setNumThreads(0), throwsArgumentError);
        expect(() => setNumThreads(-1), throwsArgumentError);
        expect(() => setNumThreads(-100), throwsArgumentError);
        expect(getNumThreads(), greaterThanOrEqualTo(1));
      },
    );

    test(
      '[F12] rapid thread count toggling 1 -> 4 -> 1 -> 2 maintains consistent getNumThreads() and restores cleanly',
      () {
        final saved = getNumThreads();
        final procs = getNumProcs();
        final seq = [1, math.min(4, procs), 1, math.min(2, procs), 1];
        try {
          for (var round = 0; round < 5; round++) {
            for (final count in seq) {
              setNumThreads(count);
              expect(getNumThreads(), equals(count));
              final a = Matrix.fromList(
                8,
                8,
                genWellConditionedF64(8, 8, 3200 + round),
              );
              final b = Matrix.fromList(
                8,
                8,
                genWellConditionedF64(8, 8, 3210 + round),
              );
              final prod = gemm(a, b);
              expectCloseList(
                prod.toList(),
                matMul(a.toList(), 8, 8, b.toList(), 8),
                tol: tolF64,
              );
            }
          }
        } finally {
          setNumThreads(saved);
        }
        expect(getNumThreads(), equals(saved));
      },
    );

    test(
      '[F12] setNumThreads with huge count (9999) clamps safely without crash and returns >= 1',
      () {
        final saved = getNumThreads();
        try {
          setNumThreads(9999);
          final actual = getNumThreads();
          expect(actual, greaterThanOrEqualTo(1));
          // Verify BLAS still runs cleanly at clamped max thread count.
          final a = Matrix.fromList(
            12,
            12,
            genWellConditionedF64(12, 12, 3220),
          );
          final inv = inverse(a);
          expectInverseResiduals(a.toList(), inv.toList(), 12, tol: tolF64);
        } finally {
          setNumThreads(saved);
        }
      },
    );

    test(
      '[F12] 8 concurrent Isolate.run workers executing gemm, solve, qr, svd simultaneously under setNumThreads(1)',
      () async {
        final saved = getNumThreads();
        try {
          setNumThreads(1);
          final futures = List.generate(8, (id) {
            final aData = genWellConditionedF64(10, 10, 3230 + id * 7);
            final bData = genWellConditionedF64(10, 3, 3231 + id * 7);
            return Isolate.run(() {
              final a = Matrix.fromList(10, 10, aData);
              final b = Matrix.fromList(10, 3, bData);
              final prod = gemm(a, b);
              final x = solve(a, b);
              final qrRes = qr(a);
              final svdRes = svd(a);
              return (
                a: aData,
                b: bData,
                prod: prod.toList(),
                x: x.toList(),
                q: qrRes.q.toList(),
                r: qrRes.r.toList(),
                u: svdRes.u.toList(),
                s: svdRes.singularValues,
                vt: svdRes.vt.toList(),
              );
            });
          });
          final results = await Future.wait(futures);
          for (final r in results) {
            expectCloseList(r.prod, matMul(r.a, 10, 10, r.b, 3), tol: tolF64);
            expectLinearResidual(r.a, r.x, r.b, 10, 3, tol: tolF64);
            expectQrInvariants(r.a, r.q, r.r, 10, 10, tol: tolF64);
            expectSvdInvariants(r.a, r.u, r.s, r.vt, 10, 10, tol: tolF64);
          }
        } finally {
          setNumThreads(saved);
        }
      },
    );

    test(
      '[F12] 4 concurrent Isolate.run workers executing f32, f64, c64, c128 mixed BLAS+LAPACK under setNumThreads(2)',
      () async {
        final saved = getNumThreads();
        try {
          setNumThreads(math.min(2, getNumProcs()));
          final f64Future = Isolate.run(() {
            final a = genWellConditionedF64(8, 8, 3250);
            final b = genWellConditionedF64(8, 2, 3251);
            final x = solve(Matrix.fromList(8, 8, a), Matrix.fromList(8, 2, b));
            return (a: a, b: b, x: x.toList());
          });
          final f32Future = Isolate.run(() {
            final a = genWellConditionedF32(8, 8, 3252);
            final b = genWellConditionedF32(8, 2, 3253);
            final x = solveF32(
              MatrixF32.fromList(8, 8, a),
              MatrixF32.fromList(8, 2, b),
            );
            return (a: a, b: b, x: x.toList());
          });
          final c128Future = Isolate.run(() {
            final a = genWellConditionedC128(8, 8, 3254);
            final b = genWellConditionedC128(8, 2, 3255);
            final x = solveC128(
              MatrixC128.fromList(8, 8, a),
              MatrixC128.fromList(8, 2, b),
            );
            return (a: a, b: b, x: x.toList());
          });
          final c64Future = Isolate.run(() {
            final a = genWellConditionedC64(8, 8, 3256);
            final b = genWellConditionedC64(8, 2, 3257);
            final x = solveC64(
              MatrixC64.fromList(8, 8, a),
              MatrixC64.fromList(8, 2, b),
            );
            return (a: a, b: b, x: x.toList());
          });

          final r64 = await f64Future;
          final r32 = await f32Future;
          final rC128 = await c128Future;
          final rC64 = await c64Future;

          expectLinearResidual(r64.a, r64.x, r64.b, 8, 2, tol: tolF64);
          expectLinearResidual(r32.a, r32.x, r32.b, 8, 2, tol: tolF32);
          expectLinearResidual(
            rC128.a,
            rC128.x,
            rC128.b,
            8,
            2,
            isComplex: true,
            tol: tolC128,
          );
          expectLinearResidual(
            rC64.a,
            rC64.x,
            rC64.b,
            8,
            2,
            isComplex: true,
            tol: tolC64,
          );
        } finally {
          setNumThreads(saved);
        }
      },
    );

    test(
      '[F12] concurrent isolates allocating and disposing NativeBuffer and Matrix.native during BLAS L3',
      () async {
        final saved = getNumThreads();
        try {
          setNumThreads(1);
          final futures = List.generate(6, (worker) {
            return Isolate.run(() {
              var okCount = 0;
              for (var iter = 0; iter < 50; iter++) {
                final a = Matrix.native(
                  6,
                  6,
                  initialData: genWellConditionedF64(
                    6,
                    6,
                    3270 + worker * 100 + iter,
                  ),
                );
                final b = Matrix.native(
                  6,
                  6,
                  initialData: genWellConditionedF64(
                    6,
                    6,
                    3280 + worker * 100 + iter,
                  ),
                );
                final buf = NativeBufferF64(36);
                try {
                  final prod = gemm(a, b);
                  buf.asTypedList().setAll(0, prod.toList());
                  if (buf.asTypedList()[0].isFinite) okCount++;
                  prod.dispose();
                } finally {
                  buf.dispose();
                  a.dispose();
                  b.dispose();
                }
              }
              return okCount;
            });
          });
          final counts = await Future.wait(futures);
          expect(counts, everyElement(equals(50)));
        } finally {
          setNumThreads(saved);
        }
      },
    );
  });
}
