// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

// Upstream OpenBLAS shuts down its thread pool in a fork handler, so starting
// a process while another isolate is inside a multi-threaded BLAS/LAPACK call
// hung that call. The prebuilt libraries patch the handler (see
// .github/scripts/fetch_openblas.sh); system libraries are not patched, so
// this is tagged `prebuilt` (see dart_test.yaml) and only run against the
// prebuilt libraries. Windows has no fork, but there it still checks that
// the solving isolate does not crash or hang.
@Tags(['prebuilt'])
library;

import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

const _n = 512;

/// Solves a system with the parallel LU factorization [repetitions] times.
int _solve(int repetitions) {
  // At least four threads, so OpenBLAS takes the parallel code paths also on
  // small machines.
  setNumThreads(math.max(4, getNumProcs()));
  final data = Float64List(_n * _n);
  for (var i = 0; i < _n; i++) {
    for (var j = 0; j < _n; j++) {
      data[i * _n + j] = 1 / (1 + (i - j).abs()) + (i == j ? _n : 0);
    }
  }
  final a = Matrix.fromList(_n, _n, data);
  final b = Matrix.fromList(_n, 1, Float64List(_n)..fillRange(0, _n, 1));
  for (var i = 0; i < repetitions; i++) {
    solve(a, b);
  }
  return repetitions;
}

void main() {
  test(
    'starting processes while another isolate solves does not hang',
    () async {
      final solving = Isolate.run(() => _solve(200));
      var done = false;
      unawaited(solving.whenComplete(() => done = true));
      var processes = 0;
      while (!done) {
        final result = await Process.run(Platform.resolvedExecutable, [
          '--version',
        ]);
        expect(result.exitCode, 0);
        processes++;
      }
      expect(await solving, 200);
      // Otherwise the test would not have tested anything.
      expect(processes, greaterThan(0));
    },
    // Other test files may solve in several isolates at the same time, which
    // slows this down a lot on small machines.
    timeout: const Timeout(Duration(minutes: 5)),
  );
}
