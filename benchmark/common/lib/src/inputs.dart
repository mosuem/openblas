// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:typed_data';

/// Deterministic input value for element [index] of stream [seed].
///
/// splitmix64 of `(seed << 32) + index`, mapped to a dyadic rational in
/// `[-0.5, 0.5)` with 24 significant bits, so the value is exactly
/// representable in both float64 and float32 and is bit-identical in the
/// NumPy reference script (`numpy_bench.py`).
double unitValue(int seed, int index) {
  var z = (seed << 32) + index;
  z = z + 0x9E3779B97F4A7C15;
  z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9;
  z = (z ^ (z >>> 27)) * 0x94D049BB133111EB;
  z = z ^ (z >>> 31);
  final top = z >>> 40; // 24 bits.
  return (top - 0x800000) / 0x1000000;
}

/// [count] deterministic values from stream [seed].
Float64List uniform(int seed, int count) {
  final out = Float64List(count);
  for (var i = 0; i < count; i++) {
    out[i] = unitValue(seed, i);
  }
  return out;
}

/// Row-major symmetric positive definite matrix `(G + G^T) / 2 + n * I` with
/// `G = uniform(seed, n * n)`. Diagonally dominant, hence SPD.
Float64List spd(int seed, int n) {
  final g = uniform(seed, n * n);
  final out = Float64List(n * n);
  for (var i = 0; i < n; i++) {
    for (var j = 0; j < n; j++) {
      out[i * n + j] = (g[i * n + j] + g[j * n + i]) / 2;
    }
    out[i * n + i] += n;
  }
  return out;
}

/// Converts to float32 (exact for values produced by [unitValue]).
Float32List toF32(Float64List x) => Float32List.fromList(x);

/// Canonical inputs per operation. Seeds are mirrored in `numpy_bench.py`.
abstract final class Inputs {
  /// gemm `A` (row-major n x n); sgemm uses the same values in float32.
  static Float64List gemmA(int n) => uniform(1, n * n);

  /// gemm `B`.
  static Float64List gemmB(int n) => uniform(2, n * n);

  /// zgemm `A`, interleaved complex (re, im), row-major n x n.
  static Float64List zgemmA(int n) => uniform(3, 2 * n * n);

  /// zgemm `B`.
  static Float64List zgemmB(int n) => uniform(4, 2 * n * n);

  /// gemv matrix.
  static Float64List gemvA(int n) => uniform(5, n * n);

  /// gemv vector.
  static Float64List gemvX(int n) => uniform(6, n);

  /// dot `x`.
  static Float64List dotX(int n) => uniform(7, n);

  /// dot `y`.
  static Float64List dotY(int n) => uniform(8, n);

  /// Linear-solve matrix (general, row-major).
  static Float64List solveA(int n) => uniform(9, n * n);

  /// Linear-solve right-hand side (single column).
  static Float64List solveB(int n) => uniform(10, n);

  /// Cholesky input (SPD).
  static Float64List cholA(int n) => spd(11, n);

  /// SVD input (general).
  static Float64List svdA(int n) => uniform(12, n * n);

  /// Symmetric eigendecomposition input.
  static Float64List eighA(int n) => spd(13, n);

  /// Random probe vector used by Freivalds-style checks.
  static Float64List probe(int n) => uniform(99, n);
}
