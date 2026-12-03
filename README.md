# openblas_lapacke

Idiomatic Dart linear algebra and raw FFI bindings for **OpenBLAS** (CBLAS + thread control) and **LAPACKE**, built on Dart Native Code Assets (BSD-3-Clause).

## Features

- **High-level Dart API** (`package:openblas_lapacke/openblas_lapacke.dart`) supporting real (`f64`, `f32`) and interleaved complex (`c128`, `c64`) dense matrices in both `MatrixLayout.rowMajor` and `MatrixLayout.colMajor`.
- **Zero-copy native memory** via `NativeBufferF64`, `NativeBufferF32`, `Matrix.native`, `MatrixF32.native`, `MatrixC64.native`, and `MatrixC128.native` with automatic `NativeFinalizer` reclamation and idempotent `dispose()`.
- **BLAS Levels 1–3**: `dot`, `nrm2`, `asum`, `iamax`, `axpy`, `scal`, `copyVector`, `swapVector`, `gemv`, `trmv`, `trsv`, `ger`, `symv`, `hemv`, `gemm`, `trmm`, `trsm`, `syrk`, `herk`, `symm`, `hemm`.
- **LAPACK Linear Solvers & Decompositions**: `solve`, `lu`, `inverse`, `cholesky`, `choleskySolve`, `qr`, `svd` (`gesdd` divide-and-conquer and `gesvd`), `eigh`, `eig`, and `lstsq` (`gelsd`).
- **Thread Control**: `setNumThreads`, `getNumThreads`, and `getNumProcs`.
- **Raw FFI Bindings** (`package:openblas_lapacke/ffi.dart`) exposing CBLAS and LAPACKE functions directly.

## Native Assets & Build Hook Modes

Configured under `hooks.user_defines.openblas_lapacke`:

- `fetch` (default): Downloads SHA-256 verified prebuilt shared libraries from GitHub Releases (`mosuem/openblas`).
- `system`: Dynamically loads system `openblas` / `lapacke` libraries (`DynamicLoadingSystem`).
- `local`: Bundles local libraries specified via `localOpenblasPath` / `localLapackePath` or `localPath`.

### Using a system install

```yaml
# pubspec.yaml of the application (or workspace root)
hooks:
  user_defines:
    openblas_lapacke:
      buildMode: system
      # Optional overrides (library name or absolute path), e.g. Homebrew:
      # cblasLibrary: /opt/homebrew/opt/openblas/lib/libopenblas.dylib
      # lapackeLibrary: /opt/homebrew/opt/openblas/lib/libopenblas.dylib
```

## Status

Pre-release. Prebuilt OpenBLAS (`libopenblas`, with BLAS, CBLAS, and LAPACK
via `C_LAPACK`) and standalone LAPACKE (`liblapacke`, linked against
`libopenblas` by canonical name with `$ORIGIN` / `@loader_path` rpath) shared
libraries for all 11 supported targets (22 binaries plus `SHA256SUMS.txt`) are
published as [GitHub releases](https://github.com/mosuem/openblas/releases)
and pinned by tag and SHA-256 in `lib/src/hook_helpers/hashes.dart`. The
default `fetch` mode downloads and verifies them automatically; `system` and
`local` modes are also supported.

## Automated updates

- `upstream-update.yml` checks for a new OpenBLAS release every week and opens
  a pull request that updates the pinned upstream tarball (version and
  SHA-256) and the changelog. `artifacts-build.yml` builds and smoke-tests all
  11 targets on that pull request.
- Once merged, `artifacts-build.yml` publishes the libraries as an immutable
  `binaries-<openblas version>-<date>-<commit>` release and opens a pull
  request that pins their hashes in `lib/src/hook_helpers/hashes.dart`.
- On every pull request, `health.yaml` runs
  [dart_apitool](https://pub.dev/packages/dart_apitool) against the latest
  version on pub.dev to check that the version in `pubspec.yaml` is high
  enough for the API changes, and checks the changelog.
- `ci.yml` fails a release version whose pinned libraries were built from an
  older OpenBLAS release than the one `artifacts-build.yml` pins.

Bot pull requests only trigger CI when the `PR_TOKEN` repository secret holds
a token with contents and pull-requests write access.

## Example

See [`example/openblas_lapacke_example.dart`](example/openblas_lapacke_example.dart) for a
runnable tour (`dart run example/openblas_lapacke_example.dart`).


```dart
import 'dart:typed_data';
import 'package:openblas_lapacke/openblas_lapacke.dart';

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

## Benchmarks

[`benchmark/RESULTS.md`](benchmark/RESULTS.md) compares this package's raw FFI
bindings and high-level API (copying `Matrix.fromList` and zero-copy
`Matrix.native` paths) against pub.dev `openblas` 0.1.0 and `ndarray`,
pure-Dart baselines (plain loops and `ml_linalg`), and NumPy/SciPy, for
gemm, gemv, dot, solve, Cholesky, SVD and symmetric eigendecomposition with
1 and 8 threads. Every implementation's output is verified before it is
timed. To reproduce (Linux, needs OpenBLAS/LAPACKE and Python with NumPy and
SciPy):

```sh
benchmark/run.sh            # builds AOT runners, runs everything, writes RESULTS.md
benchmark/run.sh --quick    # fast smoke run
```

In short: the zero-copy API path matches the raw `cblas_*`/`LAPACKE_*` calls
for medium and large problems and adds well under a microsecond for tiny
ones; single-threaded, both are on par with pub.dev `openblas` and NumPy
(with 8 threads about 2x faster than pub.dev `openblas`, whose build caps
threads at 4). The copying `Matrix.fromList` path pays noticeably for
marshalling on memory-bound operations and with many threads. All
BLAS-backed paths are one to two orders of magnitude faster than pure Dart.

## Testing and conformance

`dart test` runs three layers:

- `test/hook_test.dart`: build-hook modes, download/caching, SHA-256 checks.
- `test/ffi_smoke_test.dart`, `test/openblas_api_test.dart`: binding ABI and
  API smoke tests.
- `test/conformance/`: a differential suite (tags `tier1`..`tier4`) that
  compares every BLAS/LAPACK entry point, in all four precisions and both
  layouts, against NumPy/SciPy via `tool/oracle/oracle.py`, plus algebraic
  invariants (reconstruction, orthogonality, residuals).

The conformance layer needs Python 3 with `numpy` and `scipy`. Point
`ORACLE_PYTHON` at the interpreter if it is not the `python3` on `PATH`:

```sh
python3 -m pip install numpy scipy
ORACLE_PYTHON="$(command -v python3)" dart test
dart test -t tier1          # a single tier
```
