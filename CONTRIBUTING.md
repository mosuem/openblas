# Contributing to openblas_lapacke

## Setup

The package's own `pubspec.yaml` uses `buildMode: system`, so the tests and
examples need OpenBLAS and LAPACKE installed on the machine:

```bash
sudo apt install libopenblas-dev liblapacke-dev   # Debian/Ubuntu
brew install openblas                             # macOS, includes LAPACKE
dart pub get
```

Homebrew does not put its OpenBLAS on the library search path. Point the build
hook at it in `pubspec.yaml` (see `.github/workflows/ci.yml`, which does the
same on macOS):

```yaml
hooks:
  user_defines:
    openblas_lapacke:
      buildMode: system
      cblasLibrary: /opt/homebrew/opt/openblas/lib/libopenblas.dylib
      lapackeLibrary: /opt/homebrew/opt/openblas/lib/libopenblas.dylib
```

## Tests

`dart test` runs three layers of tests:

- `test/hook_test.dart` covers the build hook modes, downloading and caching,
  and the SHA-256 checks. `test/link_hook_test.dart` covers which functions the
  link hook keeps when tree-shaking.
- `test/ffi_smoke_test.dart` and `test/openblas_api_test.dart` are smoke tests
  for the binding ABI and the API.
- `test/conformance/` is a differential suite (tags `tier1`..`tier4`). It
  compares every BLAS/LAPACK entry point, in all four precisions and both
  layouts, against NumPy/SciPy via `tool/oracle/oracle.py`, and checks
  algebraic invariants (reconstruction, orthogonality, residuals).

`test/thread_stack_test.dart` runs the multi-threaded LAPACK drivers on large
matrices, also in several isolates at once. It is tagged `serial` and skipped
by `dart test`, as forking a process in another test (such as the oracle)
while it runs shuts down the OpenBLAS thread pool and hangs it. Run it
separately with `dart test --run-skipped -t serial`.

`test/fork_test.dart` checks that starting a process does not hang a
multi-threaded call in another isolate. It is tagged `prebuilt`, as only the
prebuilt libraries patch the fork handler of OpenBLAS, and `artifacts-build.yml`
runs it against them.

The conformance tests need Python 3 with `numpy` and `scipy`. If that is not
the `python3` on `PATH`, point `ORACLE_PYTHON` at the right interpreter:

```bash
python3 -m pip install numpy scipy
ORACLE_PYTHON="$(command -v python3)" dart test
dart test -t tier1          # a single tier
```

## Bindings

`dart run tool/ffigen.dart` regenerates the raw bindings in
`lib/src/bindings/` from the headers in `third_party/headers/`. The bound
functions are annotated with `@RecordUse()`, so that the link hook knows which
of them an app uses.

## Benchmarks

[`benchmark/RESULTS.md`](benchmark/RESULTS.md) compares the raw FFI bindings
and the high-level API of this package (both the copying `Matrix.fromList` and
the zero-copy `Matrix.native` paths) against pub.dev `openblas` 0.1.0 and
`ndarray`, pure-Dart baselines (plain loops and `ml_linalg`), and NumPy/SciPy.
It covers gemm, gemv, dot, solve, Cholesky, SVD, and symmetric
eigendecomposition with 1 and 8 threads. The output of every implementation is
verified before it is timed.

To reproduce (Linux, needs OpenBLAS/LAPACKE and Python with NumPy and SciPy):

```bash
benchmark/run.sh            # builds AOT runners, runs everything, writes RESULTS.md
benchmark/run.sh --quick    # fast smoke run
```

## Pull requests

- Add an entry to `CHANGELOG.md` for changes to published files, under a
  `-wip` version (`dart run tool/update_changelog.dart --entry '...'` opens
  one if needed).
- The `Health` workflow runs [dart_apitool](https://pub.dev/packages/dart_apitool)
  against the latest version on pub.dev and fails if the version in
  `pubspec.yaml` is too low for the API changes.
- `main` requires CI, the health checks, and the native builds to pass.
