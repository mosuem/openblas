// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:math' as math;

/// Timing parameters shared by all Dart runners (mirrored in
/// `numpy_bench.py`).
final class TimingConfig {
  /// Creates a timing configuration.
  const TimingConfig({
    this.warmupSeconds = 0.2,
    this.targetSeconds = 1.0,
    this.minSamples = 5,
    this.maxSamples = 200,
    this.minSampleSeconds = 0.0005,
  });

  /// Quick configuration for debug runs.
  const TimingConfig.quick()
    : warmupSeconds = 0.01,
      targetSeconds = 0.05,
      minSamples = 2,
      maxSamples = 10,
      minSampleSeconds = 0.0002;

  /// Minimum wall time spent in warmup calls (at least 2 calls).
  final double warmupSeconds;

  /// Approximate total wall time for timed samples.
  final double targetSeconds;

  /// Minimum number of timed samples.
  final int minSamples;

  /// Maximum number of timed samples.
  final int maxSamples;

  /// Each sample batches enough calls to last at least this long, so that
  /// timer resolution does not dominate sub-microsecond operations.
  final double minSampleSeconds;
}

/// Per-call timing statistics, in nanoseconds.
final class Timing {
  /// Creates timing statistics.
  const Timing({
    required this.median,
    required this.min,
    required this.p25,
    required this.p75,
    required this.samples,
    required this.inner,
  });

  /// Median per-call time.
  final double median;

  /// Fastest per-call time.
  final double min;

  /// 25th percentile per-call time.
  final double p25;

  /// 75th percentile per-call time.
  final double p75;

  /// Number of timed samples.
  final int samples;

  /// Calls per sample.
  final int inner;
}

/// Prevents the compiler from discarding benchmarked results.
Object? benchSink;

double _ns(Stopwatch sw) => sw.elapsedTicks * 1e9 / sw.frequency;

double _quantile(List<double> sorted, double q) {
  final pos = (sorted.length - 1) * q;
  final lo = pos.floor();
  final hi = pos.ceil();
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/// Warms up [body], then times it in batched samples.
Timing measure(void Function() body, TimingConfig cfg) {
  // Warmup: at least two calls and at least warmupSeconds.
  final sw = Stopwatch()..start();
  var calls = 0;
  while (calls < 2 || _ns(sw) < cfg.warmupSeconds * 1e9) {
    body();
    calls++;
  }
  final perCall = _ns(sw) / calls;
  final inner = math.max(1, (cfg.minSampleSeconds * 1e9 / perCall).ceil());
  final samples = (cfg.targetSeconds * 1e9 / (perCall * inner)).round().clamp(
    cfg.minSamples,
    cfg.maxSamples,
  );
  final times = <double>[];
  for (var s = 0; s < samples; s++) {
    sw
      ..reset()
      ..start();
    for (var i = 0; i < inner; i++) {
      body();
    }
    sw.stop();
    times.add(_ns(sw) / inner);
  }
  times.sort();
  return Timing(
    median: _quantile(times, 0.5),
    min: times.first,
    p25: _quantile(times, 0.25),
    p75: _quantile(times, 0.75),
    samples: samples,
    inner: inner,
  );
}
