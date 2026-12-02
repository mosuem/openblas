# openblas

Idiomatic Dart linear algebra and raw FFI bindings for **OpenBLAS** (CBLAS + thread control) and **LAPACKE**, built on Dart Native Code Assets (BSD-3-Clause).

## Features

- **High-level Dart API** (`package:openblas/openblas.dart`) supporting real (`f64`, `f32`) and interleaved complex (`c128`, `c64`) dense matrices in both `MatrixLayout.rowMajor` and `MatrixLayout.colMajor`.
- **Zero-copy native memory** via `NativeBufferF64`, `NativeBufferF32`, `Matrix.native`, `MatrixF32.native`, `MatrixC64.native`, and `MatrixC128.native` with automatic `NativeFinalizer` reclamation and idempotent `dispose()`.
- **BLAS Levels 1–3**: `dot`, `nrm2`, `asum`, `iamax`, `axpy`, `scal`, `copyVector`, `swapVector`, `gemv`, `trmv`, `trsv`, `ger`, `symv`, `hemv`, `gemm`, `trmm`, `trsm`, `syrk`, `herk`, `symm`, `hemm`.
- **LAPACK Linear Solvers & Decompositions**: `solve`, `lu`, `inverse`, `cholesky`, `choleskySolve`, `qr`, `svd` (`gesdd` divide-and-conquer and `gesvd`), `eigh`, `eig`, and `lstsq` (`gelsd`).
- **Thread Control**: `setNumThreads`, `getNumThreads`, and `getNumProcs`.
- **Raw FFI Bindings** (`package:openblas/ffi.dart`) exposing CBLAS and LAPACKE functions directly.

## Native Assets & Build Hook Modes

Configured under `hooks.user_defines.openblas`:

- `fetch` (default): Downloads SHA-256 verified prebuilt shared libraries from GitHub Releases (`mosuem/openblas`).
- `system`: Dynamically loads system `openblas` / `lapacke` libraries (`DynamicLoadingSystem`).
- `local`: Bundles local libraries specified via `localOpenblasPath` / `localLapackePath` or `localPath`.

## Example

```dart
import 'dart:typed_data';
import 'package:openblas/openblas.dart';

void main() {
  final a = Matrix.fromList(
    2,
    2,
    Float64List.fromList([3.0, 1.0, 1.0, 2.0]),
  );
  final b = Matrix.fromList(2, 1, Float64List.fromList([9.0, 8.0]));
  final x = solve(a, b);
  print(x.toList()); // [2.0, 3.0]
}
```
