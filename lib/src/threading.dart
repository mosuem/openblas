// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'bindings/cblas_bindings.g.dart' as cblas;

/// Sets the maximum number of threads OpenBLAS uses for computation.
///
/// Throws [ArgumentError] if [numThreads] is less than 1.
void setNumThreads(int numThreads) {
  if (numThreads < 1) {
    throw ArgumentError.value(numThreads, 'numThreads', 'Must be >= 1.');
  }
  cblas.openblas_set_num_threads(numThreads);
}

/// Returns the current number of OpenBLAS worker threads configured.
int getNumThreads() => cblas.openblas_get_num_threads();

/// Returns the number of physical/logical processors visible to OpenBLAS.
int getNumProcs() => cblas.openblas_get_num_procs();
