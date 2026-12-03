// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:ffi' as ffi;
import 'dart:math' as math;

import 'package:ffi/ffi.dart';
import 'package:openblas_lapacke/ffi.dart';
import 'package:test/test.dart';

import 'src/oracle_helper.dart';

void main() {
  group('ABI sizes and CBLAS/LAPACKE constants', () {
    test('32-bit BLAS/LAPACK ints and struct-based complex ABI sizes', () {
      expect(ffi.sizeOf<blasint>(), equals(4));
      expect(ffi.sizeOf<ffi.Int32>(), equals(4));
      expect(ffi.sizeOf<ffi.Size>(), equals(ffi.sizeOf<ffi.IntPtr>()));
      expect(ffi.sizeOf<openblas_complex_float>(), equals(8));
      expect(ffi.sizeOf<openblas_complex_double>(), equals(16));
      expect(ffi.sizeOf<lapack_complex_float>(), equals(8));
      expect(ffi.sizeOf<lapack_complex_double>(), equals(16));
    });

    test('enum constants and layout macros match C headers', () {
      expect(CBLAS_ORDER.CblasRowMajor, equals(101));
      expect(CBLAS_ORDER.CblasColMajor, equals(102));
      expect(CBLAS_TRANSPOSE.CblasNoTrans, equals(111));
      expect(CBLAS_TRANSPOSE.CblasTrans, equals(112));
      expect(CBLAS_TRANSPOSE.CblasConjTrans, equals(113));
      expect(CBLAS_TRANSPOSE.CblasConjNoTrans, equals(114));
      expect(CBLAS_UPLO.CblasUpper, equals(121));
      expect(CBLAS_UPLO.CblasLower, equals(122));
      expect(CBLAS_DIAG.CblasNonUnit, equals(131));
      expect(CBLAS_DIAG.CblasUnit, equals(132));
      expect(CBLAS_SIDE.CblasLeft, equals(141));
      expect(CBLAS_SIDE.CblasRight, equals(142));

      expect(LAPACK_ROW_MAJOR, equals(101));
      expect(LAPACK_COL_MAJOR, equals(102));
      expect(LAPACK_WORK_MEMORY_ERROR, equals(-1010));
      expect(LAPACK_TRANSPOSE_MEMORY_ERROR, equals(-1011));

      expect(OPENBLAS_SEQUENTIAL, equals(0));
      expect(OPENBLAS_THREAD, equals(1));
      expect(OPENBLAS_OPENMP, equals(2));
    });
  });

  group('CBLAS and OpenBLAS runtime bindings', () {
    test('cblas_dgemm computes row-major 2x3 * 3x2 product accurately', () {
      using((arena) {
        // A = [[1, 2, 3], [4, 5, 6]] (2x3)
        // B = [[7, 8], [9, 10], [11, 12]] (3x2)
        // C = A * B = [[58, 64], [139, 154]]
        final a = arena<ffi.Double>(6)
          ..asTypedList(6).setAll(0, <double>[1, 2, 3, 4, 5, 6]);
        final b = arena<ffi.Double>(6)
          ..asTypedList(6).setAll(0, <double>[7, 8, 9, 10, 11, 12]);
        final c = arena<ffi.Double>(4);

        cblas_dgemm(
          CBLAS_ORDER.CblasRowMajor,
          CBLAS_TRANSPOSE.CblasNoTrans,
          CBLAS_TRANSPOSE.CblasNoTrans,
          2,
          2,
          3,
          1.0,
          a,
          3,
          b,
          2,
          0.0,
          c,
          2,
        );

        final out = c.asTypedList(4);
        expect(out[0], closeTo(58.0, 1e-12));
        expect(out[1], closeTo(64.0, 1e-12));
        expect(out[2], closeTo(139.0, 1e-12));
        expect(out[3], closeTo(154.0, 1e-12));
      });
    });

    test(
      'cblas_zdotc_sub computes conjugate dot product via complex struct',
      () {
        using((arena) {
          // x = [1 + 2i, 3 - 4i], y = [5 + 6i, 7 + 8i]
          // conj(x) . y = (1 - 2i)(5 + 6i) + (3 + 4i)(7 + 8i)
          //             = (17 - 4i) + (-11 + 52i) = 6 + 48i
          final x = arena<openblas_complex_double>(2);
          x[0]
            ..real = 1.0
            ..imag = 2.0;
          x[1]
            ..real = 3.0
            ..imag = -4.0;

          final y = arena<openblas_complex_double>(2);
          y[0]
            ..real = 5.0
            ..imag = 6.0;
          y[1]
            ..real = 7.0
            ..imag = 8.0;

          final ret = arena<openblas_complex_double>();
          cblas_zdotc_sub(2, x.cast(), 1, y.cast(), 1, ret.cast());

          expect(ret.ref.real, closeTo(6.0, 1e-12));
          expect(ret.ref.imag, closeTo(48.0, 1e-12));
        });
      },
    );

    test('cblas_idamax returns 0-based index of maximum absolute element', () {
      using((arena) {
        final x = arena<ffi.Double>(5)
          ..asTypedList(5).setAll(0, <double>[1.5, -9.25, 4.0, 9.24, -2.0]);
        final idx = cblas_idamax(5, x, 1);
        expect(idx, equals(1));
      });
    });

    test('OpenBLAS thread control and runtime info symbols work', () {
      final originalThreads = openblas_get_num_threads();
      try {
        expect(originalThreads, greaterThanOrEqualTo(1));
        expect(openblas_get_num_procs(), greaterThanOrEqualTo(1));

        openblas_set_num_threads(1);
        expect(openblas_get_num_threads(), equals(1));

        final parallel = openblas_get_parallel();
        expect(
          parallel,
          anyOf(OPENBLAS_SEQUENTIAL, OPENBLAS_THREAD, OPENBLAS_OPENMP),
        );

        final configPtr = openblas_get_config();
        expect(configPtr, isNot(equals(ffi.nullptr)));
        expect(configPtr.cast<Utf8>().toDartString(), isNotEmpty);

        final corePtr = openblas_get_corename();
        expect(corePtr, isNot(equals(ffi.nullptr)));
        expect(corePtr.cast<Utf8>().toDartString(), isNotEmpty);
      } finally {
        openblas_set_num_threads(originalThreads);
      }
      expect(openblas_get_num_threads(), equals(originalThreads));
    });
  });

  group('LAPACKE bindings', () {
    test('LAPACKE_dgesv solves 2x2 real linear system', () {
      using((arena) {
        // [[3, 1], [1, 2]] * x = [9, 8] => x = [2, 3]
        final a = arena<ffi.Double>(4)
          ..asTypedList(4).setAll(0, <double>[3.0, 1.0, 1.0, 2.0]);
        final b = arena<ffi.Double>(2)
          ..asTypedList(2).setAll(0, <double>[9.0, 8.0]);
        final ipiv = arena<ffi.Int32>(2);

        final info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, 2, 1, a, 2, ipiv, b, 1);
        expect(info, equals(0));
        expect(b[0], closeTo(2.0, 1e-12));
        expect(b[1], closeTo(3.0, 1e-12));
      });
    });

    test(
      'LAPACKE_zgesv solves 2x2 complex linear system via complex struct',
      () {
        using((arena) {
          // A = [[2 + i, 1], [i, 3 - i]]
          // x_true = [1 + i, 2 + i]
          // b = A * x_true = [(2+i)(1+i) + (2+i), i(1+i) + (3-i)(2+i)]
          //                = [(1+3i) + (2+i), (-1+i) + (7+i)]
          //                = [3 + 4i, 6 + 2i]
          final a = arena<lapack_complex_double>(4);
          a[0]
            ..real = 2.0
            ..imag = 1.0;
          a[1]
            ..real = 1.0
            ..imag = 0.0;
          a[2]
            ..real = 0.0
            ..imag = 1.0;
          a[3]
            ..real = 3.0
            ..imag = -1.0;

          final b = arena<lapack_complex_double>(2);
          b[0]
            ..real = 3.0
            ..imag = 4.0;
          b[1]
            ..real = 6.0
            ..imag = 2.0;

          final ipiv = arena<ffi.Int32>(2);
          final info = LAPACKE_zgesv(LAPACK_ROW_MAJOR, 2, 1, a, 2, ipiv, b, 1);
          expect(info, equals(0));
          expect(b[0].real, closeTo(1.0, 1e-12));
          expect(b[0].imag, closeTo(1.0, 1e-12));
          expect(b[1].real, closeTo(2.0, 1e-12));
          expect(b[1].imag, closeTo(1.0, 1e-12));
        });
      },
    );

    test(
      'LAPACKE_dgesdd_work performs lwork=-1 query, executes SVD, and reconstructs A',
      () {
        using((arena) {
          const m = 3;
          const n = 2;
          const minMn = 2;
          final aOrig = <double>[1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

          final a = arena<ffi.Double>(m * n)
            ..asTypedList(m * n).setAll(0, aOrig);
          final s = arena<ffi.Double>(minMn);
          final u = arena<ffi.Double>(m * m);
          final vt = arena<ffi.Double>(n * n);
          final iwork = arena<ffi.Int32>(8 * minMn);
          final workQuery = arena<ffi.Double>(1);

          final jobz = 'A'.codeUnitAt(0);
          final queryInfo = LAPACKE_dgesdd_work(
            LAPACK_ROW_MAJOR,
            jobz,
            m,
            n,
            a,
            n,
            s,
            u,
            m,
            vt,
            n,
            workQuery,
            -1,
            iwork,
          );
          expect(queryInfo, equals(0));

          final lwork = math.max(1, workQuery.value.ceil());
          final work = arena<ffi.Double>(lwork);
          final execInfo = LAPACKE_dgesdd_work(
            LAPACK_ROW_MAJOR,
            jobz,
            m,
            n,
            a,
            n,
            s,
            u,
            m,
            vt,
            n,
            work,
            lwork,
            iwork,
          );
          expect(execInfo, equals(0));

          // Reconstruct A = U[:, 0..minMn) * diag(S) * Vt.
          final sList = s.asTypedList(minMn);
          final uList = u.asTypedList(m * m);
          final vtList = vt.asTypedList(n * n);
          expect(sList[0], greaterThan(sList[1]));
          expect(sList[1], greaterThan(0.0));

          for (var r = 0; r < m; r++) {
            for (var c = 0; c < n; c++) {
              var acc = 0.0;
              for (var k = 0; k < minMn; k++) {
                acc += uList[r * m + k] * sList[k] * vtList[k * n + c];
              }
              expect(acc, closeTo(aOrig[r * n + c], 1e-12));
            }
          }
        });
      },
    );
  });

  group('Oracle helper and NumPy cross-check', () {
    test('sanitizedOracleEnvironment strips sanitizer preload vars only', () {
      final sanitized = sanitizedOracleEnvironment(<String, String>{
        'PATH': '/usr/bin',
        'LD_PRELOAD': '/usr/lib/x86_64-linux-gnu/libasan.so.8',
        'ASAN_OPTIONS': 'detect_leaks=1',
        'LSAN_OPTIONS': 'suppressions=foo',
        'DYLD_INSERT_LIBRARIES': '/tmp/libasan.dylib',
        'CUSTOM_VAR': 'keep-me',
      });

      expect(sanitized.containsKey('LD_PRELOAD'), isFalse);
      expect(sanitized.containsKey('ASAN_OPTIONS'), isFalse);
      expect(sanitized.containsKey('LSAN_OPTIONS'), isFalse);
      expect(sanitized.containsKey('DYLD_INSERT_LIBRARIES'), isFalse);
      expect(sanitized['PATH'], equals('/usr/bin'));
      expect(sanitized['CUSTOM_VAR'], equals('keep-me'));
    });

    test(
      'LAPACKE_dgesv matches numpy.linalg.solve via one-shot and session oracle',
      () async {
        final aMatrix = <List<double>>[
          <double>[4.0, 1.5, -0.5],
          <double>[1.0, 5.0, 2.0],
          <double>[-0.25, 1.0, 6.0],
        ];
        final bVec = <double>[7.25, 19.0, 19.75];

        final dartSolution = using((arena) {
          final a = arena<ffi.Double>(9)
            ..asTypedList(9).setAll(0, aMatrix.expand((row) => row));
          final b = arena<ffi.Double>(3)..asTypedList(3).setAll(0, bVec);
          final ipiv = arena<ffi.Int32>(3);

          final info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, 3, 1, a, 3, ipiv, b, 1);
          expect(info, equals(0));
          return List<double>.of(b.asTypedList(3));
        });

        const body = '''
a = np.array(payload['a'], dtype=np.float64)
b = np.array(payload['b'], dtype=np.float64)
x = np.linalg.solve(a, b)
result = {'x': x.tolist()}
''';
        final payload = <String, Object?>{'a': aMatrix, 'b': bVec};

        final oneShot = await runOracleJson(body, payload);
        final oneShotX = (oneShot['x']! as List<Object?>)
            .map((v) => (v! as num).toDouble())
            .toList();

        final session = await OracleSession.start();
        try {
          final sessionOut = await session.run(body, payload);
          final sessionX = (sessionOut['x']! as List<Object?>)
              .map((v) => (v! as num).toDouble())
              .toList();

          for (var i = 0; i < 3; i++) {
            expect(dartSolution[i], closeTo(oneShotX[i], 1e-12));
            expect(dartSolution[i], closeTo(sessionX[i], 1e-12));
          }
        } finally {
          await session.close();
        }
      },
    );

    test(
      'oracle helper isolates Python stdout and handles broken pipe / NaN cleanly',
      () async {
        // Print noise to stdout inside snippet: protocol JSON must remain valid.
        final noisy = await runOracleJson(
          "print('NOISY_STDOUT')\nresult = {'val': 42}",
          const <String, Object?>{},
        );
        expect(noisy['val'], equals(42));

        // NaN output must raise OracleException (never raw FormatException).
        await expectLater(
          () => runOracleJson(
            "result = {'bad': float('nan')}",
            const <String, Object?>{},
          ),
          throwsA(isA<OracleException>()),
        );

        final session = await OracleSession.start();
        try {
          final noisySession = await session.run(
            "print('SESSION_NOISE')\nresult = {'ok_val': 7}",
            const <String, Object?>{},
          );
          expect(noisySession['ok_val'], equals(7));

          await expectLater(
            () => session.run(
              "result = {'bad': float('inf')}",
              const <String, Object?>{},
            ),
            throwsA(isA<OracleException>()),
          );

          // Session remains healthy after caught NaN/Inf error.
          final recovered = await session.run(
            "result = {'recovered': True}",
            const <String, Object?>{},
          );
          expect(recovered['recovered'], isTrue);
        } finally {
          await session.close();
        }
      },
    );
  });
}
