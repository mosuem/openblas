# openblas_lapacke

[![pub package](https://img.shields.io/pub/v/openblas_lapacke.svg)](https://pub.dev/packages/openblas_lapacke)
[![pub points](https://img.shields.io/pub/points/openblas_lapacke)](https://pub.dev/packages/openblas_lapacke/score)
[![CI](https://github.com/mosuem/openblas/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mosuem/openblas/actions/workflows/ci.yml)
[![Binaries](https://github.com/mosuem/openblas/actions/workflows/artifacts-build.yml/badge.svg?branch=main)](https://github.com/mosuem/openblas/actions/workflows/artifacts-build.yml)
[![Update OpenBLAS](https://github.com/mosuem/openblas/actions/workflows/upstream-update.yml/badge.svg)](https://github.com/mosuem/openblas/actions/workflows/upstream-update.yml)
[![Publish](https://github.com/mosuem/openblas/actions/workflows/publish.yaml/badge.svg)](https://github.com/mosuem/openblas/actions/workflows/publish.yaml)

Dart bindings for [OpenBLAS](https://www.openblas.net/) (CBLAS and thread
control) and LAPACKE, plus a linear algebra API on top of them. The native
libraries are shipped through Dart native code assets. Licensed under
BSD-3-Clause.

## Features

- A high-level API in `package:openblas_lapacke/openblas_lapacke.dart` for
  dense real (`f64`, `f32`) and interleaved complex (`c128`, `c64`) matrices,
  in both `MatrixLayout.rowMajor` and `MatrixLayout.colMajor`.
- Zero-copy native memory through `NativeBufferF64`, `NativeBufferF32`,
  `Matrix.native`, `MatrixF32.native`, `MatrixC64.native`, and
  `MatrixC128.native`. Memory is freed by a `NativeFinalizer`, or earlier by
  calling `dispose()`, which is safe to call more than once.
- BLAS levels 1-3: `dot`, `nrm2`, `asum`, `iamax`, `axpy`, `scal`,
  `copyVector`, `swapVector`, `gemv`, `trmv`, `trsv`, `ger`, `symv`, `hemv`,
  `gemm`, `trmm`, `trsm`, `syrk`, `herk`, `symm`, `hemm`.
- LAPACK solvers and decompositions: `solve`, `lu`, `inverse`, `cholesky`,
  `choleskySolve`, `qr`, `svd` (`gesdd` divide-and-conquer and `gesvd`),
  `eigh`, `eig`, and `lstsq` (`gelsd`).
- Thread control: `setNumThreads`, `getNumThreads`, and `getNumProcs`.
- Raw FFI bindings for all CBLAS and LAPACKE functions in
  `package:openblas_lapacke/ffi.dart`.

## Build hook modes

The build hook is configured under `hooks.user_defines.openblas_lapacke`:

- `fetch` (default) downloads prebuilt shared libraries from the
  `mosuem/openblas` GitHub releases and verifies their SHA-256.
- `system` loads the `openblas` and `lapacke` libraries installed on the
  system (`DynamicLoadingSystem`).
- `local` bundles libraries from `localOpenblasPath` / `localLapackePath`, or
  from `localPath`.

To use a system install:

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

Pre-release. The prebuilt libraries are OpenBLAS (`libopenblas`, containing
BLAS, CBLAS, and LAPACK via `C_LAPACK`) and a standalone LAPACKE
(`liblapacke`), which links against `libopenblas` by its canonical name with
an `$ORIGIN` / `@loader_path` rpath.

They are built for all 11 supported targets (22 binaries plus
`SHA256SUMS.txt`), published as
[GitHub releases](https://github.com/mosuem/openblas/releases), and pinned by
tag and SHA-256 in `lib/src/hook_helpers/hashes.dart`. The default `fetch`
mode downloads and verifies them for you.

## Automated updates

Updating to a new OpenBLAS release needs no manual steps until publishing:

- `upstream-update.yml` runs weekly and opens a PR when there is a new
  OpenBLAS release. The PR updates the pinned upstream tarball (version and
  SHA-256) and the changelog. `artifacts-build.yml` builds and smoke-tests
  all 11 targets on that PR.
- Once that PR is merged, `artifacts-build.yml` publishes the libraries as an
  immutable `binaries-<openblas version>-<date>-<commit>` release and opens a
  second PR which pins their hashes in `lib/src/hook_helpers/hashes.dart`.
- Both bot PRs merge themselves through GitHub auto-merge once the required
  checks pass.
- On every PR, `health.yaml` runs
  [dart_apitool](https://pub.dev/packages/dart_apitool) against the latest
  version on pub.dev to check that the version in `pubspec.yaml` is bumped
  enough for the API changes. It also checks the changelog.
- `ci.yml` fails for a release version whose pinned binaries do not match the
  pinned OpenBLAS version.

The bot PRs need the `PR_TOKEN` repository secret, a token with contents,
pull-requests, and workflows write access. Without it, the update PR cannot
be pushed (it edits a workflow file), and the PRs do not trigger CI and
cannot be auto-merged.

Releases happen the same way. Once a pin PR lands, `release.yml` opens a PR
which turns the `-wip` version into a release version, and it merges itself
like the others. The release version on main then gets a `v<version>` tag, and
`publish.yaml` publishes that tag to pub.dev through pub.dev's automated
publishing. To release other changes, run `release.yml` by hand.

## Example

A runnable tour is in
[`example/openblas_lapacke_example.dart`](example/openblas_lapacke_example.dart)
(`dart run example/openblas_lapacke_example.dart`).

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

[`benchmark/RESULTS.md`](benchmark/RESULTS.md) compares the raw FFI bindings
and the high-level API of this package (both the copying `Matrix.fromList`
and the zero-copy `Matrix.native` paths) against pub.dev `openblas` 0.1.0 and
`ndarray`, pure-Dart baselines (plain loops and `ml_linalg`), and
NumPy/SciPy. It covers gemm, gemv, dot, solve, Cholesky, SVD, and symmetric
eigendecomposition with 1 and 8 threads. The output of every implementation
is verified before it is timed.

To reproduce (Linux, needs OpenBLAS/LAPACKE and Python with NumPy and SciPy):

```sh
benchmark/run.sh            # builds AOT runners, runs everything, writes RESULTS.md
benchmark/run.sh --quick    # fast smoke run
```

The short version:

- For medium and large problems, the zero-copy API is as fast as calling
  `cblas_*`/`LAPACKE_*` directly. For tiny ones it adds well under a
  microsecond.
- Single-threaded, both are on par with pub.dev `openblas` and NumPy. With 8
  threads they are ~2x faster than pub.dev `openblas`, as its build caps the
  thread count at 4.
- The copying `Matrix.fromList` path pays noticeably for marshalling on
  memory-bound operations and with many threads.
- All BLAS-backed paths are one to two orders of magnitude faster than pure
  Dart.

## Testing

`dart test` runs three layers of tests:

- `test/hook_test.dart` covers the build hook modes, downloading and caching,
  and the SHA-256 checks.
- `test/ffi_smoke_test.dart` and `test/openblas_api_test.dart` are smoke tests
  for the binding ABI and the API.
- `test/conformance/` is a differential suite (tags `tier1`..`tier4`). It
  compares every BLAS/LAPACK entry point, in all four precisions and both
  layouts, against NumPy/SciPy via `tool/oracle/oracle.py`, and checks
  algebraic invariants (reconstruction, orthogonality, residuals).

The conformance tests need Python 3 with `numpy` and `scipy`. If that is not
the `python3` on `PATH`, point `ORACLE_PYTHON` at the right interpreter:

```sh
python3 -m pip install numpy scipy
ORACLE_PYTHON="$(command -v python3)" dart test
dart test -t tier1          # a single tier
```
