## 0.1.7-wip

- Use the prebuilt libraries of `binaries-0.3.34-20261208-3cf6debfd561`.

## 0.1.6

- Fix the name of the `localCblasPath` user-define in the README.
- Fix crashes and hangs on Windows when several isolates make multi-threaded calls at the same time: the prebuilt OpenBLAS now lets only one calling thread at a time use its thread pool.
- Use the prebuilt libraries of `binaries-0.3.34-20261208-db05424706a3`.

## 0.1.5

- Move `path` to `dev_dependencies`, as only the tests and tools use it.
- Add topics to the pubspec.

## 0.1.4

- Tree-shake the native libraries when linking is enabled (`dart build cli`, and Flutter profile and release builds): the build hook downloads static libraries, and the new link hook links them with only the functions the app uses. This needs a C toolchain, and falls back to the prebuilt dynamic libraries otherwise. Windows is not tree-shaken. The prebuilt binaries now include the static libraries.
- Fix a crash in `solve`, `inverse`, `lu`, and other LU-based functions on matrices larger than ~100x100 with more than one OpenBLAS thread (the default), where the parallel LU factorization overflowed the stack of the thread running the isolate. The prebuilt OpenBLAS now allocates its job arrays on the heap.
- Fix a hang when an app starts a process while another isolate is in a multi-threaded OpenBLAS call: the prebuilt OpenBLAS no longer shuts down its thread pool when the process forks.
- Document that on Windows, multi-threaded calls from several isolates at the same time can crash or hang in the OpenBLAS thread server.
- Use the prebuilt libraries of `binaries-0.3.34-20261207-557d13cc77a5`.

## 0.1.3

- Restructure the README, and move the development and release docs to CONTRIBUTING.md and RELEASING.md.

## 0.1.2

- Add status badges to the README.
- Use the prebuilt libraries of `binaries-0.3.34-20261203-01dd0ff88df8`.

## 0.1.1

- Reword the README, changelog, and package description.
- Publish new versions to pub.dev automatically after new prebuilt binaries land.

## 0.1.0

- Initial release. The package is called `openblas_lapacke`, as the name
  `openblas` on pub.dev is taken by an unrelated package.
- Raw FFI bindings for CBLAS, OpenBLAS thread control, and LAPACKE in
  `package:openblas_lapacke/ffi.dart`.
- A high-level API in `package:openblas_lapacke/openblas_lapacke.dart`, with
  `Matrix` types for `f64`/`f32`/`c128`/`c64` in row- or column-major layout,
  zero-copy native buffers, BLAS levels 1-3, and the LAPACK drivers `solve`,
  `lu`, `inverse`, `cholesky`, `qr`, `svd`, `eigh`, `eig`, and `lstsq`.
- A native assets build hook with `fetch`, `system`, and `local` modes.
- A differential conformance suite against NumPy/SciPy in `test/conformance/`.
