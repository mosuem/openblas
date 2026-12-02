// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:convert';
import 'dart:io';

/// Benchmark sizes loaded from `benchmark/workloads.json`.
final class Workloads {
  Workloads._(this.threads, this.ops, this.pureDartMaxN);

  /// Loads the workload file at [path].
  factory Workloads.load(String path) {
    final json =
        jsonDecode(File(path).readAsStringSync()) as Map<String, Object?>;
    final threads = (json['threads']! as List).cast<int>();
    final ops = <String, List<int>>{
      for (final e in (json['ops']! as Map<String, Object?>).entries)
        e.key: (e.value! as List).cast<int>(),
    };
    final caps = <String, int>{
      for (final e
          in (json['pure_dart_max_n']! as Map<String, Object?>).entries)
        e.key: e.value! as int,
    };
    return Workloads._(threads, ops, caps);
  }

  /// Thread counts measured by the driver.
  final List<int> threads;

  /// Sizes per operation.
  final Map<String, List<int>> ops;

  /// Largest size the (slow) pure-Dart baselines run, per operation.
  final Map<String, int> pureDartMaxN;

  /// Sizes for [op] (empty if unknown).
  List<int> sizes(String op) => ops[op] ?? const [];
}

/// Floating-point operation counts (real flops) used for GFLOP/s, matching
/// the conventional LAPACK operation counts. `null` means GFLOP/s is not
/// reported (iterative algorithms with data-dependent work).
double? flopCount(String op, int n) {
  final d = n.toDouble();
  return switch (op) {
    'dgemm' || 'sgemm' => 2 * d * d * d,
    'zgemm' => 8 * d * d * d,
    'dgemv' => 2 * d * d,
    'ddot' => 2 * d,
    'dgesv' => 2 / 3 * d * d * d + 2 * d * d,
    'dpotrf' => 1 / 3 * d * d * d,
    _ => null,
  };
}
