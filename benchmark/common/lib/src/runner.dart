// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:convert';
import 'dart:io';

import 'checks.dart';
import 'harness.dart';
import 'workloads.dart';

/// A benchmark case prepared outside the timed region.
final class Prepared {
  /// Creates a prepared case.
  Prepared({required this.run, required this.verify, this.dispose});

  /// The timed body. Must perform the complete operation, including any
  /// marshalling the API path inherently does.
  final void Function() run;

  /// Verifies the output of the most recent [run].
  final Verdict Function() verify;

  /// Releases resources after timing.
  final void Function()? dispose;
}

/// Creates a [Prepared] case for `(op, n)`, or returns `null` if the
/// implementation does not support it.
typedef CaseFactory = Prepared? Function(String op, int n, Workloads w);

/// Whether the program was AOT-compiled (`dart compile exe` / `dart build`).
const bool isAot = bool.fromEnvironment('dart.vm.product');

/// Parses runner arguments, runs every supported case of every
/// implementation, verifies outputs, and appends JSON lines to `--out`.
///
/// Arguments: `--threads=N --workloads=PATH --out=PATH [--quick]
/// [--ops=a,b] [--impls=x,y]`.
void runBenchmarks(
  List<String> args, {
  required String runner,
  required Map<String, CaseFactory> impls,
  Map<String, Object?> Function()? meta,
  void Function(int threads)? setThreads,
  int Function()? getThreads,
}) {
  final opts = <String, String>{};
  for (final a in args) {
    if (!a.startsWith('--')) throw ArgumentError('Unexpected argument: $a');
    final eq = a.indexOf('=');
    if (eq < 0) {
      opts[a.substring(2)] = 'true';
    } else {
      opts[a.substring(2, eq)] = a.substring(eq + 1);
    }
  }
  final threads = int.parse(opts['threads'] ?? '1');
  final workloads = Workloads.load(opts['workloads'] ?? 'workloads.json');
  final out = File(opts['out'] ?? 'results.jsonl');
  final quick = opts['quick'] == 'true';
  final onlyOps = opts['ops']?.split(',').toSet();
  final onlyImpls = opts['impls']?.split(',').toSet();
  final cfg = quick ? const TimingConfig.quick() : const TimingConfig();

  setThreads?.call(threads);
  final sink = out.openSync(mode: FileMode.append);
  void emit(Map<String, Object?> record) {
    sink.writeStringSync('${jsonEncode(record)}\n');
    sink.flushSync();
  }

  emit({
    'type': 'meta',
    'runner': runner,
    'threads': threads,
    'effective_threads': getThreads?.call(),
    'compiled': isAot ? 'aot' : 'jit',
    'dart': Platform.version,
    'quick': quick,
    ...?meta?.call(),
  });

  for (final MapEntry(key: op, value: sizes) in workloads.ops.entries) {
    if (onlyOps != null && !onlyOps.contains(op)) continue;
    for (final n in sizes) {
      for (final MapEntry(key: impl, value: factory) in impls.entries) {
        if (onlyImpls != null && !onlyImpls.contains(impl)) continue;
        final base = <String, Object?>{
          'runner': runner,
          'impl': impl,
          'op': op,
          'n': n,
          'threads': threads,
        };
        Prepared? prepared;
        try {
          prepared = factory(op, n, workloads);
          if (prepared == null) continue;
          prepared.run();
          final verdict = prepared.verify();
          if (!verdict.ok) {
            stderr.writeln(
              '[$runner] FAIL $impl $op n=$n err=${verdict.error} '
              'tol=${verdict.tolerance}',
            );
            emit({
              ...base,
              'type': 'failed',
              'reason': 'verification failed',
              'error': verdict.error,
              'tolerance': verdict.tolerance,
            });
            continue;
          }
          final t = measure(prepared.run, cfg);
          final flops = flopCount(op, n);
          emit({
            ...base,
            'type': 'result',
            'error': verdict.error,
            'tolerance': verdict.tolerance,
            'fp': verdict.fingerprint,
            'median_ns': t.median,
            'min_ns': t.min,
            'p25_ns': t.p25,
            'p75_ns': t.p75,
            'samples': t.samples,
            'inner': t.inner,
            'flops': flops,
          });
          final gf = flops == null ? '' : ' ${flops / t.median} GFLOP/s';
          stderr.writeln(
            '[$runner] $impl $op n=$n t=$threads '
            'median=${(t.median / 1e3).toStringAsFixed(2)}us$gf',
          );
        } on Object catch (e) {
          stderr.writeln('[$runner] ERROR $impl $op n=$n: $e');
          emit({...base, 'type': 'failed', 'reason': '$e'});
        } finally {
          prepared?.dispose?.call();
        }
      }
    }
  }
  sink.closeSync();
}
