## 0.1.0

- Initial release, as `openblas_lapacke` (the `openblas` name on pub.dev
  belongs to an unrelated package).
- Raw FFI bindings for CBLAS, OpenBLAS thread control, and LAPACKE
  (`package:openblas_lapacke/ffi.dart`).
- High-level API (`package:openblas_lapacke/openblas_lapacke.dart`): `Matrix`
  types for `f64`/`f32`/`c128`/`c64` in row- or column-major layout, zero-copy
  native buffers, BLAS levels 1-3, and LAPACK drivers (`solve`, `lu`,
  `inverse`, `cholesky`, `qr`, `svd`, `eigh`, `eig`, `lstsq`).
- Native-assets build hook with `fetch`, `system`, and `local` modes.
- NumPy/SciPy differential conformance suite in `test/conformance/`.
