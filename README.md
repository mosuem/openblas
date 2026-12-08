# openblas_lapacke

[![pub package](https://img.shields.io/pub/v/openblas_lapacke.svg)](https://pub.dev/packages/openblas_lapacke)
[![pub points](https://img.shields.io/pub/points/openblas_lapacke)](https://pub.dev/packages/openblas_lapacke/score)
[![CI](https://github.com/mosuem/openblas/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mosuem/openblas/actions/workflows/ci.yml)
[![Binaries](https://github.com/mosuem/openblas/actions/workflows/artifacts-build.yml/badge.svg?branch=main)](https://github.com/mosuem/openblas/actions/workflows/artifacts-build.yml)
[![Update OpenBLAS](https://github.com/mosuem/openblas/actions/workflows/upstream-update.yml/badge.svg)](https://github.com/mosuem/openblas/actions/workflows/upstream-update.yml)
[![Publish](https://github.com/mosuem/openblas/actions/workflows/publish.yaml/badge.svg)](https://github.com/mosuem/openblas/actions/workflows/publish.yaml)

Linear algebra for Dart, backed by [OpenBLAS](https://www.openblas.net/) and
LAPACKE. Prebuilt libraries for all platforms ship through Dart native assets,
so `dart pub add openblas_lapacke` is all it takes - no system install needed.

## Why openblas_lapacke?

- It is fast. In [the benchmarks](benchmark/RESULTS.md), the zero-copy API is
  as fast as calling `cblas_*`/`LAPACKE_*` directly for medium and large
  problems, on par with NumPy single-threaded, and one to two orders of
  magnitude faster than pure Dart.
- Dense real and complex matrices (`f64`, `f32`, `c128`, `c64`) in row- or
  column-major layout.
- BLAS levels 1-3 and the common LAPACK drivers: `solve`, `lu`, `inverse`,
  `cholesky`, `qr`, `svd`, `eigh`, `eig`, and `lstsq`.
- Zero-copy native buffers, freed by a finalizer or earlier with `dispose()`.
- Control over the number of OpenBLAS threads.
- Raw bindings to CBLAS and LAPACKE in `package:openblas_lapacke/ffi.dart`.
- A differential test suite checks every BLAS and LAPACK entry point against
  NumPy and SciPy.

## Quick start

```bash
dart pub add openblas_lapacke
```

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

`Matrix.fromList` copies the data into native memory. For large matrices or
memory-bound operations, allocate with `Matrix.native` instead and fill the
native buffer directly.

[`example/openblas_lapacke_example.dart`](example/openblas_lapacke_example.dart)
has a longer tour, and the
[API reference](https://pub.dev/documentation/openblas_lapacke/latest/) covers
everything else.

## Platforms

The package ships prebuilt OpenBLAS and LAPACKE libraries for Android (arm64,
x64), iOS (arm64, arm64 and x64 simulators), Linux (arm64, x64), macOS (arm64,
x64), and Windows (arm64, x64). They are downloaded during the first build,
checked against pinned SHA-256 hashes, and cached.

To use an OpenBLAS installed on the system instead, set the build mode in the
`pubspec.yaml` of your app:

```yaml
hooks:
  user_defines:
    openblas_lapacke:
      buildMode: system
      # Optional, library name or absolute path, for example for Homebrew:
      # cblasLibrary: /opt/homebrew/opt/openblas/lib/libopenblas.dylib
      # lapackeLibrary: /opt/homebrew/opt/openblas/lib/libopenblas.dylib
```

`buildMode: local` bundles your own builds instead, from `localCblasPath`
and `localLapackePath`, or from a `localPath` directory.

## Isolates

All isolates share one OpenBLAS with one thread pool, and `setNumThreads`
applies to all of them. Any number of isolates can call OpenBLAS at the same
time. On Windows, the prebuilt libraries let only one multi-threaded call at a
time use the thread pool, and the others wait for their turn, as the upstream
Windows thread server crashes or hangs otherwise. The OpenBLAS `NUM_PARALLEL`
build option does not help there, as only the OpenMP thread server uses it.
To run calls in parallel on Windows, use `setNumThreads(1)` in all isolates.

## Tree-shaking

When linking is enabled (`dart build cli`, and Flutter profile and release
builds), the package links its native libraries from static libraries with only
the OpenBLAS and LAPACKE functions your app uses. The Dart compiler records
which bindings the app calls, and the link hook keeps those plus what they need
internally. For an app using only `solve` and `gemm`, the bundled libraries
shrink from 36.9 MB to 21.6 MB on Linux x64. Most of what remains are the
CPU-specific OpenBLAS kernels, which are all kept to select the fastest at
runtime.

- Linking needs a C toolchain for the target (Clang or GCC, Xcode, or the
  Android NDK). Without one, for example when cross-compiling, the package
  bundles the prebuilt dynamic libraries instead and prints a warning.
- Windows is not tree-shaken, as the prebuilt libraries are built with MinGW,
  whose static libraries the MSVC linker cannot use.
- Only the default `fetch` build mode is tree-shaken, `system` and `local`
  always use the given dynamic libraries.
- Without recorded uses, for example with `flutter config
  --no-enable-record-use`, all functions are kept.

## License

BSD-3-Clause, same as OpenBLAS.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for running the tests and benchmarks,
and [RELEASING.md](RELEASING.md) for how OpenBLAS updates and releases are
automated.
