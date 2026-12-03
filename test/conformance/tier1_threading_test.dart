@Tags(['tier1'])
library;

import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:openblas_lapacke/ffi.dart' as ffi_blas;
import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

import 'helpers/matrix_assertions.dart';
import 'helpers/oracle_client.dart';

void main() {
  const n = 24;
  final a64 = genWellConditionedF64(n, n, 1201);
  final b64 = genWellConditionedF64(n, n, 1202);
  late final OracleBatchResult oracle;
  int? initialThreads;

  setUpAll(() async {
    initialThreads = getNumThreads();
    final batch = OracleClient().batch();
    batch.add({
      'op': 'gemm',
      'dtype': 'f64',
      'layout': 'row',
      'transa': 'N',
      'transb': 'N',
      'm': n,
      'n': n,
      'k': n,
      'alpha': 1.0,
      'a': toJsonDoubles(a64),
      'b': toJsonDoubles(b64),
      'beta': 0.0,
      'c': List<double>.filled(n * n, 0.0),
    }, key: 'gemm24');
    oracle = await batch.run();
  });

  tearDownAll(() {
    final saved = initialThreads;
    if (saved != null) {
      setNumThreads(saved);
    }
  });

  group('Tier 1 — OpenBLAS Thread Control & Multi-Isolate Concurrency [F12]', () {
    test(
      '[F12] raw openblas_get_num_procs and high-level getNumProcs return positive count',
      () {
        final rawProcs = ffi_blas.openblas_get_num_procs();
        final hlProcs = getNumProcs();
        expect(rawProcs, greaterThanOrEqualTo(1));
        expect(hlProcs, equals(rawProcs));
      },
    );

    test(
      '[F12] raw openblas_set_num_threads and openblas_get_num_threads set 1, 2 and restore',
      () {
        final saved = ffi_blas.openblas_get_num_threads();
        try {
          ffi_blas.openblas_set_num_threads(1);
          expect(ffi_blas.openblas_get_num_threads(), equals(1));
          final target = math.min(2, ffi_blas.openblas_get_num_procs());
          ffi_blas.openblas_set_num_threads(target);
          expect(ffi_blas.openblas_get_num_threads(), equals(target));
        } finally {
          ffi_blas.openblas_set_num_threads(saved);
        }
        expect(ffi_blas.openblas_get_num_threads(), equals(saved));
      },
    );

    test(
      '[F12] high-level setNumThreads and getNumThreads set 1, 2, min(4, numProcs) and restore',
      () {
        final saved = getNumThreads();
        final maxProcs = getNumProcs();
        try {
          setNumThreads(1);
          expect(getNumThreads(), equals(1));

          final two = math.min(2, maxProcs);
          setNumThreads(two);
          expect(getNumThreads(), equals(two));

          final four = math.min(4, maxProcs);
          setNumThreads(four);
          expect(getNumThreads(), equals(four));
        } finally {
          setNumThreads(saved);
        }
        expect(getNumThreads(), equals(saved));
      },
    );

    test(
      '[F12] BLAS gemm accuracy matches oracle identically under 1, 2, and 4 threads',
      () {
        final expected = oracleFloat64List(oracle.byKey('gemm24'), 'c');
        final saved = getNumThreads();
        final maxProcs = getNumProcs();
        try {
          for (final t in [1, math.min(2, maxProcs), math.min(4, maxProcs)]) {
            setNumThreads(t);
            final res = gemm(
              Matrix.fromList(n, n, a64),
              Matrix.fromList(n, n, b64),
            );
            expectCloseList(res.toList(), expected, tol: tolF64);
          }
        } finally {
          setNumThreads(saved);
        }
      },
    );

    test(
      '[F12] 4 concurrent Isolate.run workers running gemm with setNumThreads(1) match oracle',
      () async {
        final expected = oracleFloat64List(oracle.byKey('gemm24'), 'c');
        final saved = getNumThreads();
        try {
          setNumThreads(1);
          final futures = List.generate(4, (workerId) {
            final aCopy = Float64List.fromList(a64);
            final bCopy = Float64List.fromList(b64);
            return Isolate.run(() {
              final res = gemm(
                Matrix.fromList(n, n, aCopy),
                Matrix.fromList(n, n, bCopy),
              );
              return res.toList();
            });
          });
          final results = await Future.wait(futures);
          for (var i = 0; i < results.length; i++) {
            expectCloseList(
              results[i],
              expected,
              tol: tolF64,
              reason: 'Worker $i gemm mismatch',
            );
          }
        } finally {
          setNumThreads(saved);
        }
      },
    );

    test(
      '[F12] 4 concurrent Isolate.run workers running LAPACK solve and svd complete cleanly',
      () async {
        final saved = getNumThreads();
        try {
          setNumThreads(1);
          final futures = List.generate(4, (workerId) {
            final aData = genWellConditionedF64(8, 8, 1250 + workerId * 10);
            final bData = genWellConditionedF64(8, 2, 1251 + workerId * 10);
            return Isolate.run(() {
              final aMat = Matrix.fromList(8, 8, aData);
              final bMat = Matrix.fromList(8, 2, bData);
              final x = solve(aMat, bMat);
              final s = svd(aMat);
              return (
                a: aData,
                b: bData,
                x: x.toList(),
                u: s.u.toList(),
                sv: Float64List.fromList(s.singularValues),
                vt: s.vt.toList(),
              );
            });
          });
          final outputs = await Future.wait(futures);
          for (var i = 0; i < outputs.length; i++) {
            final out = outputs[i];
            expectLinearResidual(out.a, out.x, out.b, 8, 2, tol: tolF64);
            expectSvdInvariants(
              out.a,
              out.u,
              out.sv,
              out.vt,
              8,
              8,
              tol: tolF64,
            );
          }
        } finally {
          setNumThreads(saved);
        }
      },
    );
  });
}
