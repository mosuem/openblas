## 0.1.1-wip

- Automate upstream OpenBLAS updates, binary releases, and hash pinning, and check the package version with dart_apitool on pull requests.

## 0.1.0

- Initial release.
- Raw FFI bindings for CBLAS, OpenBLAS thread control, and LAPACKE
  (`package:openblas/ffi.dart`).
- High-level API (`package:openblas/openblas.dart`): `Matrix` types for
  `f64`/`f32`/`c128`/`c64` in row- or column-major layout, zero-copy native
  buffers, BLAS levels 1-3, and LAPACK drivers (`solve`, `lu`, `inverse`,
  `cholesky`, `qr`, `svd`, `eigh`, `eig`, `lstsq`).
- Native-assets build hook with `fetch`, `system`, and `local` modes.
- NumPy/SciPy differential conformance suite in `test/conformance/`.
