# openblas benchmark results

This page compares `package:openblas_lapacke` (this repository) against other
ways of doing dense linear algebra from Dart, with NumPy/SciPy as an external
reference. To reproduce it (needs `libopenblas-dev` and `liblapacke-dev`, or
another OpenBLAS/LAPACKE on the library search path):

```sh
benchmark/run.sh              # ~17 minutes; rewrites the generated section below
benchmark/run.sh --quick      # smoke run (seconds per runner, noisy numbers)
```

The generated section below comes from the run described in its Environment
table. The raw per-case JSON lines are in [`results/`](results/).

## What is compared

| id | what | how it is called |
|---|---|---|
| `ours-ffi` | this package, raw bindings (`package:openblas_lapacke/ffi.dart`) | `cblas_*` / `LAPACKE_*` on preallocated native buffers |
| `ours-api-native` | this package, high-level API on zero-copy storage | `Matrix.native` inputs (and a native output `c:` for gemm), `NativeBufferF64` vectors |
| `ours-api-copy` | this package, high-level API on Dart-heap storage | `Matrix.fromList` inputs (built once, outside the timed region), results allocated per call |
| `pub-openblas-ffi` | pub.dev [`openblas`](https://pub.dev/packages/openblas) 0.1.0 (google/scientific_dart), raw bindings | exactly the same benchmark code as `ours-ffi` (shared `RawLapack` interface) |
| `ndarray` | pub.dev [`ndarray`](https://pub.dev/packages/ndarray) 0.3.1, high-level API on top of it | `matmul`, `dot`, `solve`, `cholesky`, `svd` (gesvd), `eigh` (syevd); results disposed per call |
| `numpy` | NumPy 2.5.5 / SciPy 1.18.1 from CPython | `a @ b`, `np.dot`, `np.linalg.{solve,cholesky,svd,eigh}`; dgesvd via `scipy.linalg.svd(lapack_driver='gesvd', check_finite=False)` |
| `ml_linalg` | pub.dev [`ml_linalg`](https://pub.dev/packages/ml_linalg) 13.13.0 (pure Dart, SIMD; last published 2026-11) | `Matrix * Matrix`, `Vector.dot`, `Matrix.solve`, `decompose(cholesky)`; float64 dtype except sgemm |
| `dart-naive` | plain Dart loops on `Float64List` (i-k-j matmul, Gaussian elimination with partial pivoting, Cholesky-Banachiewicz) | [`common/lib/src/baselines.dart`](common/lib/src/baselines.dart) |
| `dart-blocked` | cache-blocked, 4× unrolled plain-Dart matmul | same file |

Both `openblas` packages have the same package name, so each one gets its own
runner package (`ours/`, `pub/`). Workloads, inputs, checks, and timing are
shared through `common/` (package `bench_common`). `pure/` holds the
pure-Dart runners, and `numpy_bench.py` does the same in Python.

The workloads (sizes in [`workloads.json`](workloads.json)) are dgemm, sgemm,
and zgemm (square, row-major, `C = A·B`), dgemv, ddot, dgesv (one right-hand
side), dpotrf (lower), dgesdd and dgesvd (full `U`, `S`, `Vᵀ`), and dsyevd
(values and vectors). The small sizes (n = 8, 32) are there on purpose, as
they show the per-call overhead.

## Methodology

Inputs are generated from `(seed, index)` with splitmix64 into dyadic values
in [-0.5, 0.5). These are exactly representable in float32 and float64, so
every runner, including NumPy, sees bit-identical inputs. Cholesky and eigh
use the SPD matrix `(G + Gᵀ)/2 + n·I`.

Every case is run once and verified before it is timed. The check is an
invariant with a tolerance of `64·n·ε`: a Freivalds-style random probe for
products and factorizations, the normalized backward error for solves, and
reconstruction, orthogonality, and ordering for SVD/eigh. A case which fails
is not timed and is listed under "Cases not timed". The report generator also
compares fingerprints (‖C‖_F, solution norms, extreme and summed
singular/eigenvalues) across all implementations.

Timing uses `Stopwatch` (Dart) and `perf_counter_ns` (Python). After a warmup
of at least 2 calls and 0.2 s, there are 5 to 200 samples of batched calls,
aiming for ~1 s per case. Each sample lasts at least 0.5 ms, so timer
resolution does not matter. The tables show the median per call, min, and
p25-p75, plus GFLOP/s from the conventional LAPACK flop counts where the
count is fixed. Destructive LAPACK routines in the raw paths copy their input
into a work buffer inside the timed region. Any non-destructive caller has to
do that, and it is the same work the high-level APIs do.

All Dart runners are AOT-compiled with `dart build cli`, which also bundles
native code assets. NumPy runs on CPython.

Every runner process gets `OPENBLAS_NUM_THREADS=T`, and the Dart runners also
call `openblas_set_num_threads(T)` (`setNumThreads`). The effective count is
read back and shown in the Environment table. The runs use T = 1 and T = 8.
The pure-Dart baselines are single-threaded and only run with T = 1.

Every timed runner invocation is wrapped in
`flock /tmp/dart_scientific_bench.lock`, so benchmark jobs never overlap. The
machine is a shared VM with other (non-benchmark) work running, so expect a
few percent of noise. The median IQR across all cases was ~2%, with a handful
of small or memory-bound cases above 10% (see the full statistics).

## Interpretation

### Where this package is on par

The raw FFI paths of this package and of pub.dev `openblas` run identical
Dart code against two builds of the same OpenBLAS version (0.3.33, SkylakeX
kernels). Single-threaded, they are within a few percent of each other across
BLAS-3 (dgemm 2048: 234 ms vs 235 ms, 73 GFLOP/s), SVD, and eigh. NumPy is in
the same range for large problems.

Calling OpenBLAS from Dart through `@Native` FFI costs a few tens of
nanoseconds per call. A raw 8×8 dgemm takes ~75-95 ns and an 8-element ddot
28 ns, compared to ~1.2-2 µs per call in NumPy and ndarray.

### Where this package is faster

- With threads. The pub.dev `openblas` 0.1.0 build has `MAX_THREADS=4`, so
  asking for 8 threads gives 4 (see the Environment table). With 8 threads,
  the raw and zero-copy paths of this package are ~2× faster than
  `pub-openblas-ffi`/`ndarray` on BLAS-3 (dgemm 2048: 30.6 ms vs 60.8 ms;
  zgemm 512: 2.37 ms vs 4.72 ms) and on parallel BLAS-2/1, and they match
  NumPy (33.4 ms).
- Single-threaded LU. dgesv is ~1.5-2× faster than the pub.dev build at
  1 thread (n = 1024: 33.8 ms vs 49.6 ms; n = 32: 10.1 µs vs 21.5 µs). Both
  call `LAPACKE_dgesv` from the same Dart code, so this comes from the two
  OpenBLAS/LAPACK builds (here: Debian's OpenBLAS LAPACK with the reference
  LAPACKE 3.12.1 wrappers), not from the bindings. With 4 or more threads the
  gap closes.
- Small problems through the API. The zero-copy API adds ~70-230 ns per call
  on top of the raw call (8×8 dgemm: 169 ns), far less than `ndarray`
  (1.5 µs) and NumPy (1.2 µs). Even the copying API (565 ns) is cheaper than
  both.
- Compared to pure Dart. Every BLAS-backed path is 20-50× faster than plain
  or blocked Dart loops and `ml_linalg` for dgemm at n ≥ 64 single-threaded
  (and much more with threads), and ~10× faster for Cholesky and LU at
  n ≥ 256. Plain Dart only wins at the tiniest sizes (8-element ddot 11 ns,
  8×8 dgesv 500 ns vs 880 ns), where any FFI call costs more than the
  arithmetic. Single-threaded ddot on 10M elements is a tie for everyone
  (~10-12 ms), as it is bound by DRAM bandwidth.

### Where this package is slower, and why

- The copying API on memory-bound work. `ours-api-copy` pays for
  marshalling, and so does `ours-api-native` for vectors, as `dot`/`gemv`
  take `Float64List`s and always copy them into native scratch memory. ddot
  on 10M elements takes 43.7 ms vs 10.1 ms raw (1 thread) and ~35 ms vs
  1.34 ms (8 threads); dgemv 4096 with copying takes 36.4 ms vs 8.23 ms. The
  zero-copy *matrix* path for gemv does not have this cost (8.40 ms).
  Cholesky through the API is ~1.5× the raw call at n = 256-512, as
  `cholesky` copies the input, zeroes the opposite triangle, and copies the
  result into a new `Matrix`.
- The copying API on BLAS-3 with threads. Marshalling the `Matrix.fromList`
  operands costs ~1 ms per call at n = 256 and ~10 ms at n = 1024 (dgemm
  1 thread: 1.72 ms vs 0.61 ms; 41.4 ms vs 31.7 ms). That is much more than a
  `memcpy` of the same bytes, and it dominates once BLAS itself is parallel
  (8 threads, n = 1024: 17.7 ms vs 4.32 ms). It is not glibc `malloc`/`mmap`
  behavior, as raising the mmap/trim thresholds did not change it. The
  Dart-side copy loops in the marshalling layer are probably the cost and
  worth profiling. If this matters to you, use `Matrix.native` with a
  preallocated output, which matched the raw path everywhere we measured.
- NumPy on multi-threaded LU. NumPy's newer OpenBLAS (0.3.34, 64-bit
  integers) is faster for dgesv with 8 threads at n = 256-1024 (n = 1024:
  10.5 ms vs 14.5 ms). Single-threaded, this package is faster (33.8 ms vs
  36.4 ms). We did not look into the difference - it might be the OpenBLAS
  version, or the row-major transposition that LAPACKE does for row-major
  calls.
- Noise at small sizes. For n ≤ 32 single-threaded, the raw paths of the two
  `openblas` packages differ by up to ~25% in either direction from case to
  case (e.g. dgemm 64: 9.50 µs ours vs 6.92 µs pub at 1 thread, but equal at
  8 threads). This is most likely due to build differences and run-to-run
  noise rather than the bindings.

## Comparisons dropped or limited

- `pub-openblas-ffi` has no dgesdd row, as pub.dev `openblas` 0.1.0 does not
  bind `LAPACKE_dgesdd`. The `svd` of `ndarray` uses gesvd, so it is listed
  under dgesvd.
- The prebuilt `libopenblas.so` of pub.dev `openblas` 0.1.0 needs the system
  `libgfortran.so.5`, which is not installed system-wide on this machine.
  `run.sh` therefore exposes only that one library through a private
  `LD_LIBRARY_PATH` directory (never another OpenBLAS). Its build caps the
  thread count at 4 (`MAX_THREADS=4`), as mentioned above.
- `ml_linalg` dgesv at n = 256 and 1024 is not timed. `Matrix.solve` computes
  an explicit inverse and multiplies, and its backward error (7.9e-12 and
  3.6e-9) is above the `64·n·ε` tolerance. `ml_linalg` also has no SVD or
  symmetric eigensolver comparable to LAPACK (only power iteration), and no
  complex matrices, so those rows are empty.
- The pure-Dart baselines skip sizes above `pure_dart_max_n` (e.g. dgemm 2048
  would take ~10 s per call) and have no SVD/eigh implementations.
- The pure-Dart baselines are single-threaded. They could be parallelized
  with isolates, which we did not try.
- The OpenBLAS used here is Debian's `libopenblas0-pthread` 0.3.33 build with
  the reference LAPACKE 3.12.1 wrappers (`buildMode: system`). It is not the
  prebuilt binaries which the default `fetch` mode of this package will
  download once released, so absolute numbers with `fetch` may differ.

## Results

<!-- BEGIN GENERATED -->

_Generated by `benchmark/run.sh` on 2026-12-02 14:57 UTC. Do not edit this section by hand, as the next run overwrites it._

### Environment

| | |
|---|---|
| cpu | Intel(R) Xeon(R) CPU @ 2.60GHz (KVM virtual machine) |
| cores | 1 socket(s) x 24 cores x 2 threads = 48 logical CPUs; L2 30 MiB (24 instances), L3 54 MiB (1 instance) |
| os | Debian GNU/Linux rodete |
| kernel | 7.1.6-1rodete1-amd64 |
| memory | 118 GiB |
| dart | Dart SDK version: 3.14.0-5.0.dev (dev) (Thu Jul 9 05:02:12 2026 -0700) on "linux_x64" |
| python | 3.13.18 |
| commit | 2a8546c (with uncommitted changes) |

| runner | threads requested | effective | compiled | library | OpenBLAS build |
|---|---|---|---|---|---|
| numpy | 1 | 1 | cpython | NumPy 2.5.5 / SciPy 1.18.1 | OpenBLAS 0.3.34.237.2  USE64BITINT DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=64 (NumPy); OpenBLAS 0.3.31.dev DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=64 (SciPy) |
| numpy | 8 | 8 | cpython | NumPy 2.5.5 / SciPy 1.18.1 | OpenBLAS 0.3.34.237.2  USE64BITINT DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=64 (NumPy); OpenBLAS 0.3.31.dev DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=64 (SciPy) |
| ours | 1 | 1 | aot | package:openblas_lapacke (this repository, buildMode: system) | OpenBLAS 0.3.33 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=128 |
| ours | 8 | 8 | aot | package:openblas_lapacke (this repository, buildMode: system) | OpenBLAS 0.3.33 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=128 |
| pub | 1 | 1 | aot | package:openblas 0.1.0 + package:ndarray 0.3.1 (pub.dev) | OpenBLAS 0.3.33 DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=4 |
| pub | 8 | 4 | aot | package:openblas 0.1.0 + package:ndarray 0.3.1 (pub.dev) | OpenBLAS 0.3.33 DYNAMIC_ARCH NO_AFFINITY SkylakeX MAX_THREADS=4 |
| pure | 1 | n/a | aot | pure Dart + package:ml_linalg 13.13.0 | - |

### Headline: 1 thread

Median time per call, with the ratio to `ours-ffi` in brackets (> 1 means slower than the raw FFI path of this package). The pure-Dart baselines are single-threaded, so they only appear in the 1-thread tables.

| op | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy | ml_linalg | dart-blocked | dart-naive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dgemm | 8 | 96 ns (×1.00) | 169 ns (×1.77) | 565 ns (×5.90) | 81 ns (×0.85) | 1.51 µs (×16) | 1.20 µs (×12) | 2.26 µs (×24) | 915 ns (×9.55) | 993 ns (×10) |
| dgemm | 64 | 9.50 µs (×1.00) | 9.59 µs (×1.01) | 18.5 µs (×1.95) | 6.92 µs (×0.73) | 9.29 µs (×0.98) | 11.1 µs (×1.16) | 227 µs (×24) | 295 µs (×31) | 366 µs (×39) |
| dgemm | 1024 | 31.7 ms (×1.00) | 31.2 ms (×0.98) | 41.4 ms (×1.31) | 31.5 ms (×0.99) | 32.2 ms (×1.02) | 32.2 ms (×1.02) | 689 ms (×22) | 1.18 s (×37) | 1.45 s (×46) |
| dgemm | 2048 | 234 ms (×1.00) | 234 ms (×1.00) | 264 ms (×1.13) | 235 ms (×1.00) | 242 ms (×1.03) | 240 ms (×1.03) | - | - | - |
| sgemm | 2048 | 129 ms (×1.00) | 125 ms (×0.97) | 143 ms (×1.11) | 129 ms (×1.00) | 130 ms (×1.01) | 127 ms (×0.99) | - | - | - |
| zgemm | 512 | 17.9 ms (×1.00) | 18.0 ms (×1.01) | 22.0 ms (×1.23) | 18.6 ms (×1.04) | 19.5 ms (×1.09) | 28.1 ms (×1.57) | - | - | - |
| dgemv | 4096 | 8.23 ms (×1.00) | 8.40 ms (×1.02) | 36.4 ms (×4.42) | 9.14 ms (×1.11) | 9.02 ms (×1.10) | 11.3 ms (×1.38) | 15.6 ms (×1.89) | - | 22.5 ms (×2.73) |
| ddot | 10M | 10.1 ms (×1.00) | 44.3 ms (×4.40) | 43.7 ms (×4.33) | 12.6 ms (×1.25) | 12.4 ms (×1.23) | 12.0 ms (×1.19) | 10.2 ms (×1.02) | - | 10.6 ms (×1.06) |
| dgesv | 32 | 10.1 µs (×1.00) | 10.8 µs (×1.07) | 10.9 µs (×1.08) | 21.5 µs (×2.13) | 24.1 µs (×2.39) | 23.8 µs (×2.36) | 137 µs (×14) | - | 16.5 µs (×1.64) |
| dgesv | 1024 | 33.8 ms (×1.00) | 33.3 ms (×0.98) | 33.0 ms (×0.98) | 49.6 ms (×1.47) | 46.7 ms (×1.38) | 36.4 ms (×1.08) | - | - | 448 ms (×13) |
| dpotrf | 512 | 3.15 ms (×1.00) | 4.69 ms (×1.49) | 4.73 ms (×1.50) | 3.10 ms (×0.99) | 3.35 ms (×1.06) | 3.88 ms (×1.23) | 35.5 ms (×11) | - | 29.9 ms (×9.51) |
| dgesdd | 512 | 92.4 ms (×1.00) | 94.1 ms (×1.02) | 93.7 ms (×1.02) | - | - | 91.7 ms (×0.99) | - | - | - |
| dgesvd | 512 | 634 ms (×1.00) | 638 ms (×1.01) | 639 ms (×1.01) | 607 ms (×0.96) | 610 ms (×0.96) | 621 ms (×0.98) | - | - | - |
| dsyevd | 512 | 36.0 ms (×1.00) | 37.0 ms (×1.03) | 37.2 ms (×1.04) | 37.0 ms (×1.03) | 37.4 ms (×1.04) | 38.1 ms (×1.06) | - | - | - |

### Headline: 8 threads

Median time per call, with the ratio to `ours-ffi` in brackets (> 1 means slower than the raw FFI path of this package). The pure-Dart baselines are single-threaded, so they only appear in the 1-thread tables.

| op | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy | ml_linalg | dart-blocked | dart-naive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dgemm | 8 | 75 ns (×1.00) | 161 ns (×2.15) | 545 ns (×7.28) | 82 ns (×1.09) | 1.50 µs (×20) | 1.19 µs (×16) | - | - | - |
| dgemm | 64 | 9.45 µs (×1.00) | 9.56 µs (×1.01) | 18.2 µs (×1.93) | 9.42 µs (×1.00) | 12.0 µs (×1.27) | 8.26 µs (×0.87) | - | - | - |
| dgemm | 1024 | 4.32 ms (×1.00) | 4.48 ms (×1.04) | 17.7 ms (×4.10) | 8.25 ms (×1.91) | 8.86 ms (×2.05) | 4.56 ms (×1.06) | - | - | - |
| dgemm | 2048 | 30.6 ms (×1.00) | 31.0 ms (×1.01) | 67.2 ms (×2.19) | 60.8 ms (×1.99) | 63.1 ms (×2.06) | 33.4 ms (×1.09) | - | - | - |
| sgemm | 2048 | 16.7 ms (×1.00) | 16.8 ms (×1.00) | 38.4 ms (×2.30) | 33.2 ms (×1.98) | 34.6 ms (×2.07) | 17.1 ms (×1.02) | - | - | - |
| zgemm | 512 | 2.37 ms (×1.00) | 2.38 ms (×1.00) | 11.2 ms (×4.74) | 4.72 ms (×1.99) | 5.01 ms (×2.11) | 2.42 ms (×1.02) | - | - | - |
| dgemv | 4096 | 1.20 ms (×1.00) | 1.24 ms (×1.03) | 28.3 ms (×24) | 2.06 ms (×1.71) | 2.16 ms (×1.80) | 1.24 ms (×1.03) | - | - | - |
| ddot | 10M | 1.34 ms (×1.00) | 34.5 ms (×26) | 35.6 ms (×27) | 2.40 ms (×1.79) | 2.33 ms (×1.74) | 1.38 ms (×1.03) | - | - | - |
| dgesv | 32 | 10.1 µs (×1.00) | 10.9 µs (×1.07) | 10.8 µs (×1.06) | 10.3 µs (×1.02) | 12.0 µs (×1.19) | 13.9 µs (×1.37) | - | - | - |
| dgesv | 1024 | 14.5 ms (×1.00) | 15.6 ms (×1.08) | 15.3 ms (×1.06) | 18.5 ms (×1.28) | 18.7 ms (×1.29) | 10.5 ms (×0.72) | - | - | - |
| dpotrf | 512 | 2.25 ms (×1.00) | 3.76 ms (×1.67) | 3.68 ms (×1.63) | 2.36 ms (×1.05) | 2.58 ms (×1.14) | 2.89 ms (×1.28) | - | - | - |
| dgesdd | 512 | 73.1 ms (×1.00) | 78.3 ms (×1.07) | 79.6 ms (×1.09) | - | - | 75.4 ms (×1.03) | - | - | - |
| dgesvd | 512 | 621 ms (×1.00) | 618 ms (×0.99) | 640 ms (×1.03) | 633 ms (×1.02) | 622 ms (×1.00) | 619 ms (×1.00) | - | - | - |
| dsyevd | 512 | 18.7 ms (×1.00) | 20.0 ms (×1.06) | 20.4 ms (×1.09) | 21.4 ms (×1.14) | 21.4 ms (×1.14) | 20.0 ms (×1.07) | - | - | - |

### All results

Median time per call, with GFLOP/s in brackets for operations with a fixed flop count. `-` means the case did not run - either the implementation does not support it, the size is above the pure-Dart cap, or it failed verification (see below).

#### dgemm: C = A·B, float64

| threads | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy | ml_linalg | dart-blocked | dart-naive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 96 ns (10.7) | 169 ns (6.05) | 565 ns (1.81) | 81 ns (12.6) | 1.51 µs (0.676) | 1.20 µs (0.856) | 2.26 µs (0.453) | 915 ns (1.12) | 993 ns (1.03) |
| 1 | 32 | 931 ns (70.4) | 1.02 µs (64.1) | 3.18 µs (20.6) | 912 ns (71.9) | 2.82 µs (23.2) | 2.43 µs (26.9) | 38.2 µs (1.72) | 39.4 µs (1.66) | 48.1 µs (1.36) |
| 1 | 64 | 9.50 µs (55.2) | 9.59 µs (54.7) | 18.5 µs (28.3) | 6.92 µs (75.7) | 9.29 µs (56.4) | 11.1 µs (47.4) | 227 µs (2.31) | 295 µs (1.78) | 366 µs (1.43) |
| 1 | 256 | 614 µs (54.7) | 611 µs (54.9) | 1.72 ms (19.5) | 609 µs (55.1) | 632 µs (53.1) | 608 µs (55.2) | 11.3 ms (2.96) | 18.5 ms (1.82) | 23.1 ms (1.45) |
| 1 | 1024 | 31.7 ms (67.7) | 31.2 ms (68.8) | 41.4 ms (51.9) | 31.5 ms (68.3) | 32.2 ms (66.7) | 32.2 ms (66.7) | 689 ms (3.12) | 1.18 s (1.82) | 1.45 s (1.48) |
| 1 | 2048 | 234 ms (73.6) | 234 ms (73.6) | 264 ms (65.1) | 235 ms (73.2) | 242 ms (71.1) | 240 ms (71.6) | - | - | - |
| 8 | 8 | 75 ns (13.7) | 161 ns (6.37) | 545 ns (1.88) | 82 ns (12.5) | 1.50 µs (0.684) | 1.19 µs (0.861) | - | - | - |
| 8 | 32 | 911 ns (72.0) | 1.35 µs (48.6) | 3.18 µs (20.6) | 913 ns (71.8) | 2.67 µs (24.6) | 2.76 µs (23.8) | - | - | - |
| 8 | 64 | 9.45 µs (55.5) | 9.56 µs (54.8) | 18.2 µs (28.8) | 9.42 µs (55.7) | 12.0 µs (43.8) | 8.26 µs (63.5) | - | - | - |
| 8 | 256 | 115 µs (291) | 116 µs (288) | 2.07 ms (16.2) | 183 µs (183) | 217 µs (154) | 118 µs (284) | - | - | - |
| 8 | 1024 | 4.32 ms (498) | 4.48 ms (479) | 17.7 ms (121) | 8.25 ms (260) | 8.86 ms (242) | 4.56 ms (471) | - | - | - |
| 8 | 2048 | 30.6 ms (561) | 31.0 ms (554) | 67.2 ms (256) | 60.8 ms (282) | 63.1 ms (272) | 33.4 ms (514) | - | - | - |

#### sgemm: C = A·B, float32

| threads | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy | ml_linalg | dart-naive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 75 ns (13.7) | 151 ns (6.77) | 478 ns (2.14) | 80 ns (12.8) | 1.52 µs (0.674) | 1.20 µs (0.851) | 2.25 µs (0.454) | 1.22 µs (0.839) |
| 1 | 64 | 4.53 µs (116) | 4.63 µs (113) | 8.60 µs (61.0) | 4.57 µs (115) | 6.83 µs (76.7) | 4.94 µs (106) | 157 µs (3.35) | 483 µs (1.09) |
| 1 | 256 | 292 µs (115) | 298 µs (113) | 653 µs (51.4) | 294 µs (114) | 306 µs (110) | 300 µs (112) | 6.36 ms (5.28) | 30.5 ms (1.10) |
| 1 | 1024 | 16.7 ms (129) | 16.7 ms (129) | 20.8 ms (103) | 17.2 ms (125) | 17.5 ms (123) | 17.1 ms (125) | 355 ms (6.04) | 1.93 s (1.11) |
| 1 | 2048 | 129 ms (133) | 125 ms (137) | 143 ms (120) | 129 ms (133) | 130 ms (132) | 127 ms (135) | - | - |
| 8 | 8 | 84 ns (12.2) | 152 ns (6.73) | 490 ns (2.09) | 81 ns (12.7) | 1.43 µs (0.716) | 1.20 µs (0.851) | - | - |
| 8 | 64 | 4.50 µs (116) | 4.59 µs (114) | 8.70 µs (60.2) | 4.47 µs (117) | 6.68 µs (78.5) | 6.18 µs (84.8) | - | - |
| 8 | 256 | 54.3 µs (617) | 54.1 µs (620) | 1.01 ms (33.1) | 86.8 µs (387) | 107 µs (315) | 53.4 µs (628) | - | - |
| 8 | 1024 | 2.26 ms (948) | 2.23 ms (965) | 10.9 ms (198) | 4.23 ms (508) | 4.51 ms (476) | 2.26 ms (950) | - | - |
| 8 | 2048 | 16.7 ms (1.03e+3) | 16.8 ms (1.02e+3) | 38.4 ms (447) | 33.2 ms (518) | 34.6 ms (496) | 17.1 ms (1.00e+3) | - | - |

#### zgemm: C = A·B, complex128

| threads | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy | dart-naive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 349 ns (11.7) | 579 ns (7.08) | 1.19 µs (3.44) | 329 ns (12.4) | 2.18 µs (1.88) | 1.81 µs (2.26) | 1.91 µs (2.15) |
| 1 | 64 | 45.6 µs (46.0) | 45.9 µs (45.7) | 66.0 µs (31.8) | 46.5 µs (45.1) | 49.4 µs (42.4) | 66.1 µs (31.7) | 761 µs (2.76) |
| 1 | 256 | 2.56 ms (52.5) | 2.55 ms (52.6) | 4.11 ms (32.7) | 2.57 ms (52.2) | 2.60 ms (51.6) | 3.76 ms (35.7) | 47.6 ms (2.82) |
| 1 | 512 | 17.9 ms (60.0) | 18.0 ms (59.6) | 22.0 ms (48.7) | 18.6 ms (57.6) | 19.5 ms (54.9) | 28.1 ms (38.2) | - |
| 8 | 8 | 350 ns (11.7) | 588 ns (6.96) | 1.10 µs (3.72) | 332 ns (12.3) | 2.20 µs (1.86) | 1.83 µs (2.23) | - |
| 8 | 64 | 18.6 µs (113) | 18.8 µs (112) | 45.3 µs (46.3) | 18.0 µs (117) | 24.0 µs (87.4) | 20.3 µs (103) | - |
| 8 | 256 | 364 µs (369) | 365 µs (368) | 4.25 ms (31.6) | 644 µs (208) | 722 µs (186) | 367 µs (365) | - |
| 8 | 512 | 2.37 ms (453) | 2.38 ms (451) | 11.2 ms (95.5) | 4.72 ms (228) | 5.01 ms (214) | 2.42 ms (443) | - |

#### dgemv: y = A·x, float64

| threads | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy | ml_linalg | dart-naive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 76 ns (1.68) | 291 ns (0.440) | 390 ns (0.328) | 71 ns (1.81) | 3.07 µs (0.0416) | 2.23 µs (0.0574) | 1.05 µs (0.122) | 88 ns (1.46) |
| 1 | 256 | 9.07 µs (14.5) | 9.29 µs (14.1) | 30.9 µs (4.24) | 8.81 µs (14.9) | 12.1 µs (10.8) | 12.8 µs (10.3) | 65.2 µs (2.01) | 79.7 µs (1.64) |
| 1 | 1024 | 247 µs (8.48) | 249 µs (8.41) | 1.03 ms (2.04) | 285 µs (7.35) | 251 µs (8.36) | 337 µs (6.23) | 755 µs (2.78) | 1.25 ms (1.68) |
| 1 | 4096 | 8.23 ms (4.08) | 8.40 ms (3.99) | 36.4 ms (0.922) | 9.14 ms (3.67) | 9.02 ms (3.72) | 11.3 ms (2.96) | 15.6 ms (2.15) | 22.5 ms (1.49) |
| 8 | 8 | 77 ns (1.66) | 292 ns (0.439) | 388 ns (0.330) | 68 ns (1.87) | 3.02 µs (0.0424) | 1.04 µs (0.123) | - | - |
| 8 | 256 | 6.54 µs (20.0) | 7.13 µs (18.4) | 28.2 µs (4.65) | 6.36 µs (20.6) | 9.84 µs (13.3) | 7.52 µs (17.4) | - | - |
| 8 | 1024 | 15.1 µs (139) | 22.2 µs (94.5) | 1.06 ms (1.97) | 71.4 µs (29.4) | 102 µs (20.6) | 23.1 µs (91.0) | - | - |
| 8 | 4096 | 1.20 ms (28.0) | 1.24 ms (27.1) | 28.3 ms (1.18) | 2.06 ms (16.3) | 2.16 ms (15.6) | 1.24 ms (27.1) | - | - |

#### ddot: x·y, float64 (n = vector length)

| threads | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy | ml_linalg | dart-naive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 28 ns (0.570) | 197 ns (0.0811) | 192 ns (0.0835) | 31 ns (0.512) | 2.05 µs (0.00782) | 1.46 µs (0.0109) | 15 ns (1.08) | 11 ns (1.46) |
| 1 | 1000 | 133 ns (15.0) | 707 ns (2.83) | 663 ns (3.02) | 221 ns (9.05) | 2.24 µs (0.892) | 1.79 µs (1.12) | 610 ns (3.28) | 751 ns (2.66) |
| 1 | 1M | 489 µs (4.09) | 2.37 ms (0.844) | 2.19 ms (0.914) | 686 µs (2.91) | 621 µs (3.22) | 649 µs (3.08) | 641 µs (3.12) | 751 µs (2.66) |
| 1 | 10M | 10.1 ms (1.98) | 44.3 ms (0.451) | 43.7 ms (0.458) | 12.6 ms (1.58) | 12.4 ms (1.61) | 12.0 ms (1.67) | 10.2 ms (1.95) | 10.6 ms (1.88) |
| 8 | 8 | 28 ns (0.575) | 198 ns (0.0808) | 193 ns (0.0831) | 27 ns (0.585) | 860 ns (0.0186) | 701 ns (0.0228) | - | - |
| 8 | 1000 | 163 ns (12.3) | 687 ns (2.91) | 693 ns (2.88) | 149 ns (13.4) | 1.02 µs (1.96) | 888 ns (2.25) | - | - |
| 8 | 1M | 72.7 µs (27.5) | 2.07 ms (0.965) | 2.16 ms (0.924) | 135 µs (14.8) | 166 µs (12.1) | 70.2 µs (28.5) | - | - |
| 8 | 10M | 1.34 ms (15.0) | 34.5 ms (0.580) | 35.6 ms (0.562) | 2.40 ms (8.34) | 2.33 ms (8.60) | 1.38 ms (14.5) | - | - |

#### dgesv: solve A·x = b (LU with partial pivoting, 1 RHS)

| threads | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy | ml_linalg | dart-naive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 880 ns (0.533) | 1.21 µs (0.388) | 1.20 µs (0.393) | 1.92 µs (0.244) | 4.21 µs (0.111) | 6.35 µs (0.0739) | 7.04 µs (0.0667) | 500 ns (0.940) |
| 1 | 32 | 10.1 µs (2.37) | 10.8 µs (2.21) | 10.9 µs (2.19) | 21.5 µs (1.11) | 24.1 µs (0.992) | 23.8 µs (1.01) | 137 µs (0.174) | 16.5 µs (1.45) |
| 1 | 256 | 889 µs (12.7) | 901 µs (12.6) | 897 µs (12.6) | 1.44 ms (7.84) | 1.43 ms (7.90) | 1.23 ms (9.19) | - | 7.16 ms (1.58) |
| 1 | 1024 | 33.8 ms (21.2) | 33.3 ms (21.6) | 33.0 ms (21.7) | 49.6 ms (14.5) | 46.7 ms (15.4) | 36.4 ms (19.7) | - | 448 ms (1.60) |
| 8 | 8 | 892 ns (0.526) | 1.22 µs (0.384) | 1.21 µs (0.389) | 922 ns (0.509) | 2.12 µs (0.222) | 5.15 µs (0.0911) | - | - |
| 8 | 32 | 10.1 µs (2.36) | 10.9 µs (2.20) | 10.8 µs (2.21) | 10.3 µs (2.32) | 12.0 µs (1.98) | 13.9 µs (1.72) | - | - |
| 8 | 256 | 822 µs (13.8) | 823 µs (13.8) | 831 µs (13.6) | 723 µs (15.7) | 741 µs (15.3) | 684 µs (16.6) | - | - |
| 8 | 1024 | 14.5 ms (49.6) | 15.6 ms (45.9) | 15.3 ms (47.0) | 18.5 ms (38.8) | 18.7 ms (38.3) | 10.5 ms (68.6) | - | - |

#### dpotrf: Cholesky factorization

| threads | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy | ml_linalg | dart-naive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 3.37 µs (3.24) | 6.41 µs (1.70) | 6.33 µs (1.73) | 7.04 µs (1.55) | 12.4 µs (0.884) | 9.56 µs (1.14) | 10.9 µs (1.01) | 8.28 µs (1.32) |
| 1 | 256 | 562 µs (9.95) | 1.26 ms (4.42) | 1.25 ms (4.48) | 735 µs (7.61) | 796 µs (7.03) | 627 µs (8.93) | 4.64 ms (1.20) | 3.78 ms (1.48) |
| 1 | 512 | 3.15 ms (14.2) | 4.69 ms (9.54) | 4.73 ms (9.47) | 3.10 ms (14.4) | 3.35 ms (13.4) | 3.88 ms (11.5) | 35.5 ms (1.26) | 29.9 ms (1.49) |
| 8 | 32 | 3.45 µs (3.17) | 6.57 µs (1.66) | 6.35 µs (1.72) | 3.30 µs (3.31) | 6.50 µs (1.68) | 7.77 µs (1.41) | - | - |
| 8 | 256 | 555 µs (10.1) | 1.05 ms (5.33) | 1.02 ms (5.46) | 552 µs (10.1) | 589 µs (9.50) | 605 µs (9.24) | - | - |
| 8 | 512 | 2.25 ms (19.8) | 3.76 ms (11.9) | 3.68 ms (12.1) | 2.36 ms (18.9) | 2.58 ms (17.4) | 2.89 ms (15.5) | - | - |

#### dgesdd: SVD, divide-and-conquer (U, S, Vᵀ)

| threads | n | ours-ffi | ours-api-native | ours-api-copy | numpy |
|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 157 µs | 160 µs | 162 µs | 164 µs |
| 1 | 256 | 13.2 ms | 13.7 ms | 13.9 ms | 13.3 ms |
| 1 | 512 | 92.4 ms | 94.1 ms | 93.7 ms | 91.7 ms |
| 8 | 32 | 157 µs | 160 µs | 159 µs | 164 µs |
| 8 | 256 | 12.5 ms | 13.5 ms | 13.3 ms | 12.5 ms |
| 8 | 512 | 73.1 ms | 78.3 ms | 79.6 ms | 75.4 ms |

#### dgesvd: SVD, QR iteration (U, S, Vᵀ)

| threads | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256 | 71.0 ms | 71.3 ms | 71.5 ms | 70.8 ms | 70.8 ms | 61.0 ms |
| 1 | 512 | 634 ms | 638 ms | 639 ms | 607 ms | 610 ms | 621 ms |
| 8 | 256 | 71.6 ms | 72.2 ms | 72.0 ms | 71.7 ms | 59.4 ms | 67.5 ms |
| 8 | 512 | 621 ms | 618 ms | 640 ms | 633 ms | 622 ms | 619 ms |

#### dsyevd: symmetric eigendecomposition (values + vectors)

| threads | n | ours-ffi | ours-api-native | ours-api-copy | pub-openblas-ffi | ndarray | numpy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 103 µs | 104 µs | 105 µs | 104 µs | 108 µs | 110 µs |
| 1 | 256 | 6.77 ms | 7.68 ms | 7.59 ms | 6.78 ms | 6.97 ms | 6.94 ms |
| 1 | 512 | 36.0 ms | 37.0 ms | 37.2 ms | 37.0 ms | 37.4 ms | 38.1 ms |
| 8 | 32 | 93.0 µs | 94.8 µs | 98.7 µs | 98.1 µs | 103 µs | 112 µs |
| 8 | 256 | 4.75 ms | 5.34 ms | 5.39 ms | 5.01 ms | 5.07 ms | 4.94 ms |
| 8 | 512 | 18.7 ms | 20.0 ms | 20.4 ms | 21.4 ms | 21.4 ms | 20.0 ms |

### Correctness cross-check

Every case was checked with an invariant before it was timed (a Freivalds-style probe for products and factorizations, the backward error for solves, orthogonality and ordering for SVD/eigh). On top of that, the table below compares fingerprints of all implementations (such as ‖C‖_F, extreme singular values, eigenvalue sums) for each (op, n, threads).

| op | cases | implementations compared | max relative fingerprint difference | tolerance | worst invariant error / tolerance |
|---|---:|---:|---:|---:|---:|
| dgemm | 12 | 9 | 2.7e-14 | 1e-8 | 1.9e-4 |
| sgemm | 10 | 8 | 1.5e-8 | 1e-3 | 1.3e-4 |
| zgemm | 8 | 7 | 5.9e-15 | 1e-8 | 2.3e-4 |
| dgemv | 8 | 8 | 5.0e-16 | 1e-8 | 0.0e+0 |
| ddot | 8 | 8 | 8.6e-14 | 1e-8 | 3.2e-9 |
| dgesv | 8 | 8 | 5.2e-14 | 1e-8 | 2.7e-3 |
| dpotrf | 6 | 8 | 1.3e-15 | 1e-8 | 1.3e-4 |
| dgesdd | 6 | 4 | 1.9e-15 | 1e-8 | 2.6e-3 |
| dgesvd | 4 | 6 | 2.2e-15 | 1e-8 | 9.7e-4 |
| dsyevd | 6 | 6 | 4.4e-16 | 1e-8 | 3.2e-3 |

All implementations agree within tolerance.

#### Cases not timed

| impl | op | n | threads | reason |
|---|---|---:|---:|---|
| ml_linalg | dgesv | 256 | 1 | verification failed (error 7.86e-12 > tolerance 3.64e-12) |
| ml_linalg | dgesv | 1024 | 1 | verification failed (error 3.60e-9 > tolerance 1.46e-11) |

<details>
<summary>Full statistics (min, interquartile range, samples)</summary>

| impl | op | n | threads | median | min | p25 - p75 | IQR/median | samples × calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ours-ffi | dgemm | 8 | 1 | 96 ns | 95 ns | 95 ns - 96 ns | 1.3% | 200 × 3636 |
| ours-api-native | dgemm | 8 | 1 | 169 ns | 158 ns | 161 ns - 177 ns | 9.3% | 200 × 2276 |
| ours-api-copy | dgemm | 8 | 1 | 565 ns | 511 ns | 532 ns - 622 ns | 16.0% | 200 × 787 |
| pub-openblas-ffi | dgemm | 8 | 1 | 81 ns | 80 ns | 80 ns - 82 ns | 2.1% | 200 × 3683 |
| ndarray | dgemm | 8 | 1 | 1.51 µs | 1.38 µs | 1.41 µs - 1.60 µs | 12.5% | 200 × 296 |
| numpy | dgemm | 8 | 1 | 1.20 µs | 1.18 µs | 1.19 µs - 1.20 µs | 1.3% | 200 × 354 |
| ml_linalg | dgemm | 8 | 1 | 2.26 µs | 2.09 µs | 2.14 µs - 2.40 µs | 11.6% | 200 × 210 |
| dart-blocked | dgemm | 8 | 1 | 915 ns | 876 ns | 910 ns - 921 ns | 1.2% | 200 × 522 |
| dart-naive | dgemm | 8 | 1 | 993 ns | 971 ns | 988 ns - 999 ns | 1.1% | 200 × 473 |
| ours-ffi | dgemm | 32 | 1 | 931 ns | 922 ns | 926 ns - 935 ns | 1.0% | 200 × 499 |
| ours-api-native | dgemm | 32 | 1 | 1.02 µs | 1.00 µs | 1.02 µs - 1.04 µs | 2.6% | 200 × 446 |
| ours-api-copy | dgemm | 32 | 1 | 3.18 µs | 2.85 µs | 2.99 µs - 3.31 µs | 10.0% | 200 × 154 |
| pub-openblas-ffi | dgemm | 32 | 1 | 912 ns | 902 ns | 908 ns - 922 ns | 1.6% | 200 × 507 |
| ndarray | dgemm | 32 | 1 | 2.82 µs | 2.72 µs | 2.78 µs - 3.00 µs | 7.9% | 200 × 165 |
| numpy | dgemm | 32 | 1 | 2.43 µs | 2.40 µs | 2.42 µs - 2.45 µs | 1.2% | 200 × 182 |
| ml_linalg | dgemm | 32 | 1 | 38.2 µs | 37.2 µs | 37.8 µs - 42.7 µs | 12.8% | 200 × 13 |
| dart-blocked | dgemm | 32 | 1 | 39.4 µs | 38.6 µs | 39.2 µs - 40.0 µs | 1.9% | 200 × 13 |
| dart-naive | dgemm | 32 | 1 | 48.1 µs | 47.9 µs | 47.9 µs - 48.2 µs | 0.6% | 200 × 11 |
| ours-ffi | dgemm | 64 | 1 | 9.50 µs | 9.43 µs | 9.45 µs - 9.52 µs | 0.7% | 200 × 53 |
| ours-api-native | dgemm | 64 | 1 | 9.59 µs | 9.48 µs | 9.54 µs - 9.63 µs | 1.0% | 200 × 52 |
| ours-api-copy | dgemm | 64 | 1 | 18.5 µs | 17.3 µs | 17.6 µs - 19.9 µs | 12.3% | 200 × 27 |
| pub-openblas-ffi | dgemm | 64 | 1 | 6.92 µs | 6.86 µs | 6.89 µs - 6.94 µs | 0.7% | 200 × 71 |
| ndarray | dgemm | 64 | 1 | 9.29 µs | 9.05 µs | 9.20 µs - 9.37 µs | 1.9% | 200 × 52 |
| numpy | dgemm | 64 | 1 | 11.1 µs | 10.9 µs | 11.0 µs - 11.1 µs | 1.3% | 200 × 44 |
| ml_linalg | dgemm | 64 | 1 | 227 µs | 222 µs | 226 µs - 230 µs | 1.8% | 200 × 3 |
| dart-blocked | dgemm | 64 | 1 | 295 µs | 283 µs | 293 µs - 303 µs | 3.6% | 200 × 2 |
| dart-naive | dgemm | 64 | 1 | 366 µs | 365 µs | 366 µs - 367 µs | 0.4% | 200 × 2 |
| ours-ffi | dgemm | 256 | 1 | 614 µs | 607 µs | 611 µs - 625 µs | 2.4% | 200 × 1 |
| ours-api-native | dgemm | 256 | 1 | 611 µs | 606 µs | 608 µs - 618 µs | 1.6% | 200 × 1 |
| ours-api-copy | dgemm | 256 | 1 | 1.72 ms | 1.25 ms | 1.49 ms - 2.26 ms | 44.7% | 200 × 1 |
| pub-openblas-ffi | dgemm | 256 | 1 | 609 µs | 603 µs | 608 µs - 618 µs | 1.7% | 200 × 1 |
| ndarray | dgemm | 256 | 1 | 632 µs | 614 µs | 626 µs - 641 µs | 2.3% | 200 × 1 |
| numpy | dgemm | 256 | 1 | 608 µs | 602 µs | 604 µs - 610 µs | 1.0% | 200 × 1 |
| ml_linalg | dgemm | 256 | 1 | 11.3 ms | 11.2 ms | 11.3 ms - 11.5 ms | 2.1% | 84 × 1 |
| dart-blocked | dgemm | 256 | 1 | 18.5 ms | 18.2 ms | 18.4 ms - 18.5 ms | 0.6% | 54 × 1 |
| dart-naive | dgemm | 256 | 1 | 23.1 ms | 23.0 ms | 23.1 ms - 23.2 ms | 0.6% | 43 × 1 |
| ours-ffi | dgemm | 1024 | 1 | 31.7 ms | 31.4 ms | 31.6 ms - 31.8 ms | 0.8% | 31 × 1 |
| ours-api-native | dgemm | 1024 | 1 | 31.2 ms | 30.9 ms | 31.1 ms - 31.3 ms | 0.6% | 32 × 1 |
| ours-api-copy | dgemm | 1024 | 1 | 41.4 ms | 40.4 ms | 41.1 ms - 41.6 ms | 1.3% | 24 × 1 |
| pub-openblas-ffi | dgemm | 1024 | 1 | 31.5 ms | 31.3 ms | 31.4 ms - 31.7 ms | 1.0% | 32 × 1 |
| ndarray | dgemm | 1024 | 1 | 32.2 ms | 31.6 ms | 31.8 ms - 32.3 ms | 1.5% | 30 × 1 |
| numpy | dgemm | 1024 | 1 | 32.2 ms | 31.5 ms | 31.9 ms - 33.2 ms | 4.0% | 31 × 1 |
| ml_linalg | dgemm | 1024 | 1 | 689 ms | 687 ms | 688 ms - 689 ms | 0.1% | 5 × 1 |
| dart-blocked | dgemm | 1024 | 1 | 1.18 s | 1.18 s | 1.18 s - 1.18 s | 0.2% | 5 × 1 |
| dart-naive | dgemm | 1024 | 1 | 1.45 s | 1.45 s | 1.45 s - 1.46 s | 0.3% | 5 × 1 |
| ours-ffi | dgemm | 2048 | 1 | 234 ms | 233 ms | 234 ms - 236 ms | 1.0% | 5 × 1 |
| ours-api-native | dgemm | 2048 | 1 | 234 ms | 233 ms | 233 ms - 234 ms | 0.5% | 5 × 1 |
| ours-api-copy | dgemm | 2048 | 1 | 264 ms | 263 ms | 263 ms - 264 ms | 0.2% | 5 × 1 |
| pub-openblas-ffi | dgemm | 2048 | 1 | 235 ms | 233 ms | 234 ms - 235 ms | 0.5% | 5 × 1 |
| ndarray | dgemm | 2048 | 1 | 242 ms | 241 ms | 242 ms - 243 ms | 0.5% | 5 × 1 |
| numpy | dgemm | 2048 | 1 | 240 ms | 239 ms | 239 ms - 242 ms | 1.0% | 5 × 1 |
| ours-ffi | dgemm | 8 | 8 | 75 ns | 73 ns | 74 ns - 76 ns | 2.1% | 200 × 3906 |
| ours-api-native | dgemm | 8 | 8 | 161 ns | 153 ns | 155 ns - 167 ns | 7.5% | 200 × 2290 |
| ours-api-copy | dgemm | 8 | 8 | 545 ns | 503 ns | 514 ns - 585 ns | 13.1% | 200 × 810 |
| pub-openblas-ffi | dgemm | 8 | 8 | 82 ns | 80 ns | 82 ns - 83 ns | 1.5% | 200 × 3562 |
| ndarray | dgemm | 8 | 8 | 1.50 µs | 1.38 µs | 1.40 µs - 1.63 µs | 15.0% | 200 × 292 |
| numpy | dgemm | 8 | 8 | 1.19 µs | 1.16 µs | 1.17 µs - 1.21 µs | 3.2% | 200 × 348 |
| ours-ffi | dgemm | 32 | 8 | 911 ns | 902 ns | 906 ns - 914 ns | 1.0% | 200 × 506 |
| ours-api-native | dgemm | 32 | 8 | 1.35 µs | 1.33 µs | 1.34 µs - 1.35 µs | 1.1% | 200 × 351 |
| ours-api-copy | dgemm | 32 | 8 | 3.18 µs | 2.77 µs | 2.98 µs - 3.31 µs | 10.2% | 200 × 157 |
| pub-openblas-ffi | dgemm | 32 | 8 | 913 ns | 903 ns | 910 ns - 926 ns | 1.8% | 200 × 504 |
| ndarray | dgemm | 32 | 8 | 2.67 µs | 2.58 µs | 2.63 µs - 2.77 µs | 5.4% | 200 × 167 |
| numpy | dgemm | 32 | 8 | 2.76 µs | 2.72 µs | 2.74 µs - 2.77 µs | 1.1% | 200 × 163 |
| ours-ffi | dgemm | 64 | 8 | 9.45 µs | 9.38 µs | 9.40 µs - 9.50 µs | 1.1% | 200 × 53 |
| ours-api-native | dgemm | 64 | 8 | 9.56 µs | 9.49 µs | 9.50 µs - 9.59 µs | 0.9% | 200 × 52 |
| ours-api-copy | dgemm | 64 | 8 | 18.2 µs | 17.1 µs | 17.4 µs - 19.6 µs | 12.5% | 200 × 28 |
| pub-openblas-ffi | dgemm | 64 | 8 | 9.42 µs | 9.34 µs | 9.37 µs - 9.48 µs | 1.1% | 200 × 53 |
| ndarray | dgemm | 64 | 8 | 12.0 µs | 11.7 µs | 11.9 µs - 12.1 µs | 2.1% | 200 × 41 |
| numpy | dgemm | 64 | 8 | 8.26 µs | 8.17 µs | 8.22 µs - 8.40 µs | 2.2% | 200 × 57 |
| ours-ffi | dgemm | 256 | 8 | 115 µs | 113 µs | 114 µs - 118 µs | 3.0% | 200 × 5 |
| ours-api-native | dgemm | 256 | 8 | 116 µs | 114 µs | 115 µs - 118 µs | 2.6% | 200 × 5 |
| ours-api-copy | dgemm | 256 | 8 | 2.07 ms | 1.95 ms | 2.01 ms - 2.18 ms | 8.0% | 200 × 1 |
| pub-openblas-ffi | dgemm | 256 | 8 | 183 µs | 179 µs | 181 µs - 186 µs | 2.6% | 200 × 3 |
| ndarray | dgemm | 256 | 8 | 217 µs | 212 µs | 216 µs - 220 µs | 2.2% | 200 × 3 |
| numpy | dgemm | 256 | 8 | 118 µs | 116 µs | 117 µs - 120 µs | 2.4% | 200 × 5 |
| ours-ffi | dgemm | 1024 | 8 | 4.32 ms | 4.26 ms | 4.29 ms - 4.37 ms | 1.8% | 200 × 1 |
| ours-api-native | dgemm | 1024 | 8 | 4.48 ms | 4.28 ms | 4.33 ms - 4.72 ms | 8.7% | 200 × 1 |
| ours-api-copy | dgemm | 1024 | 8 | 17.7 ms | 11.6 ms | 17.4 ms - 17.9 ms | 2.4% | 60 × 1 |
| pub-openblas-ffi | dgemm | 1024 | 8 | 8.25 ms | 8.07 ms | 8.14 ms - 8.31 ms | 2.0% | 122 × 1 |
| ndarray | dgemm | 1024 | 8 | 8.86 ms | 8.62 ms | 8.76 ms - 8.98 ms | 2.4% | 107 × 1 |
| numpy | dgemm | 1024 | 8 | 4.56 ms | 4.39 ms | 4.49 ms - 4.64 ms | 3.2% | 200 × 1 |
| ours-ffi | dgemm | 2048 | 8 | 30.6 ms | 30.4 ms | 30.5 ms - 30.9 ms | 1.1% | 32 × 1 |
| ours-api-native | dgemm | 2048 | 8 | 31.0 ms | 30.6 ms | 30.7 ms - 31.5 ms | 2.6% | 31 × 1 |
| ours-api-copy | dgemm | 2048 | 8 | 67.2 ms | 59.9 ms | 66.2 ms - 69.1 ms | 4.4% | 15 × 1 |
| pub-openblas-ffi | dgemm | 2048 | 8 | 60.8 ms | 60.5 ms | 60.6 ms - 61.5 ms | 1.5% | 16 × 1 |
| ndarray | dgemm | 2048 | 8 | 63.1 ms | 62.6 ms | 62.8 ms - 63.8 ms | 1.6% | 15 × 1 |
| numpy | dgemm | 2048 | 8 | 33.4 ms | 32.5 ms | 33.0 ms - 33.9 ms | 2.7% | 28 × 1 |
| ours-ffi | sgemm | 8 | 1 | 75 ns | 74 ns | 75 ns - 76 ns | 1.3% | 200 × 3968 |
| ours-api-native | sgemm | 8 | 1 | 151 ns | 140 ns | 143 ns - 166 ns | 15.0% | 200 × 2424 |
| ours-api-copy | sgemm | 8 | 1 | 478 ns | 449 ns | 456 ns - 514 ns | 12.2% | 200 × 887 |
| pub-openblas-ffi | sgemm | 8 | 1 | 80 ns | 79 ns | 80 ns - 81 ns | 0.9% | 200 × 3974 |
| ndarray | sgemm | 8 | 1 | 1.52 µs | 1.37 µs | 1.42 µs - 1.64 µs | 14.6% | 200 × 309 |
| numpy | sgemm | 8 | 1 | 1.20 µs | 1.19 µs | 1.20 µs - 1.21 µs | 1.4% | 200 × 344 |
| ml_linalg | sgemm | 8 | 1 | 2.25 µs | 2.15 µs | 2.21 µs - 2.30 µs | 4.0% | 200 × 214 |
| dart-naive | sgemm | 8 | 1 | 1.22 µs | 1.20 µs | 1.22 µs - 1.23 µs | 0.6% | 200 × 395 |
| ours-ffi | sgemm | 64 | 1 | 4.53 µs | 4.48 µs | 4.50 µs - 4.54 µs | 0.9% | 200 × 108 |
| ours-api-native | sgemm | 64 | 1 | 4.63 µs | 4.58 µs | 4.61 µs - 4.66 µs | 1.1% | 200 × 107 |
| ours-api-copy | sgemm | 64 | 1 | 8.60 µs | 8.18 µs | 8.31 µs - 8.95 µs | 7.5% | 200 × 56 |
| pub-openblas-ffi | sgemm | 64 | 1 | 4.57 µs | 4.54 µs | 4.55 µs - 4.61 µs | 1.3% | 200 × 107 |
| ndarray | sgemm | 64 | 1 | 6.83 µs | 6.68 µs | 6.78 µs - 6.93 µs | 2.2% | 200 × 72 |
| numpy | sgemm | 64 | 1 | 4.94 µs | 4.89 µs | 4.92 µs - 4.96 µs | 1.0% | 200 × 95 |
| ml_linalg | sgemm | 64 | 1 | 157 µs | 153 µs | 156 µs - 158 µs | 1.5% | 200 × 4 |
| dart-naive | sgemm | 64 | 1 | 483 µs | 481 µs | 482 µs - 485 µs | 0.6% | 200 × 2 |
| ours-ffi | sgemm | 256 | 1 | 292 µs | 290 µs | 291 µs - 294 µs | 1.0% | 200 × 2 |
| ours-api-native | sgemm | 256 | 1 | 298 µs | 291 µs | 294 µs - 309 µs | 5.1% | 200 × 2 |
| ours-api-copy | sgemm | 256 | 1 | 653 µs | 631 µs | 644 µs - 818 µs | 26.6% | 200 × 1 |
| pub-openblas-ffi | sgemm | 256 | 1 | 294 µs | 292 µs | 292 µs - 296 µs | 1.5% | 200 × 2 |
| ndarray | sgemm | 256 | 1 | 306 µs | 303 µs | 305 µs - 309 µs | 1.4% | 200 × 2 |
| numpy | sgemm | 256 | 1 | 300 µs | 297 µs | 298 µs - 302 µs | 1.3% | 200 × 2 |
| ml_linalg | sgemm | 256 | 1 | 6.36 ms | 6.23 ms | 6.33 ms - 6.43 ms | 1.5% | 148 × 1 |
| dart-naive | sgemm | 256 | 1 | 30.5 ms | 30.5 ms | 30.5 ms - 30.5 ms | 0.2% | 33 × 1 |
| ours-ffi | sgemm | 1024 | 1 | 16.7 ms | 16.4 ms | 16.5 ms - 16.8 ms | 1.4% | 60 × 1 |
| ours-api-native | sgemm | 1024 | 1 | 16.7 ms | 16.5 ms | 16.6 ms - 16.8 ms | 1.1% | 59 × 1 |
| ours-api-copy | sgemm | 1024 | 1 | 20.8 ms | 19.2 ms | 20.5 ms - 21.1 ms | 2.8% | 48 × 1 |
| pub-openblas-ffi | sgemm | 1024 | 1 | 17.2 ms | 17.0 ms | 17.1 ms - 17.2 ms | 0.8% | 58 × 1 |
| ndarray | sgemm | 1024 | 1 | 17.5 ms | 16.7 ms | 17.2 ms - 17.9 ms | 4.3% | 57 × 1 |
| numpy | sgemm | 1024 | 1 | 17.1 ms | 17.0 ms | 17.1 ms - 17.2 ms | 1.0% | 57 × 1 |
| ml_linalg | sgemm | 1024 | 1 | 355 ms | 352 ms | 355 ms - 356 ms | 0.3% | 5 × 1 |
| dart-naive | sgemm | 1024 | 1 | 1.93 s | 1.93 s | 1.93 s - 1.94 s | 0.4% | 5 × 1 |
| ours-ffi | sgemm | 2048 | 1 | 129 ms | 128 ms | 129 ms - 129 ms | 0.5% | 8 × 1 |
| ours-api-native | sgemm | 2048 | 1 | 125 ms | 125 ms | 125 ms - 126 ms | 0.7% | 8 × 1 |
| ours-api-copy | sgemm | 2048 | 1 | 143 ms | 142 ms | 143 ms - 144 ms | 0.8% | 7 × 1 |
| pub-openblas-ffi | sgemm | 2048 | 1 | 129 ms | 129 ms | 129 ms - 130 ms | 0.4% | 8 × 1 |
| ndarray | sgemm | 2048 | 1 | 130 ms | 128 ms | 129 ms - 131 ms | 1.4% | 8 × 1 |
| numpy | sgemm | 2048 | 1 | 127 ms | 125 ms | 125 ms - 128 ms | 2.3% | 8 × 1 |
| ours-ffi | sgemm | 8 | 8 | 84 ns | 82 ns | 83 ns - 84 ns | 1.3% | 200 × 3406 |
| ours-api-native | sgemm | 8 | 8 | 152 ns | 141 ns | 143 ns - 166 ns | 14.5% | 200 × 2288 |
| ours-api-copy | sgemm | 8 | 8 | 490 ns | 457 ns | 469 ns - 527 ns | 11.9% | 200 × 895 |
| pub-openblas-ffi | sgemm | 8 | 8 | 81 ns | 80 ns | 80 ns - 81 ns | 1.0% | 200 × 3733 |
| ndarray | sgemm | 8 | 8 | 1.43 µs | 1.37 µs | 1.39 µs - 1.56 µs | 12.3% | 200 × 303 |
| numpy | sgemm | 8 | 8 | 1.20 µs | 1.18 µs | 1.20 µs - 1.21 µs | 1.1% | 200 × 355 |
| ours-ffi | sgemm | 64 | 8 | 4.50 µs | 4.46 µs | 4.48 µs - 4.53 µs | 1.1% | 200 × 110 |
| ours-api-native | sgemm | 64 | 8 | 4.59 µs | 4.54 µs | 4.56 µs - 4.62 µs | 1.4% | 200 × 107 |
| ours-api-copy | sgemm | 64 | 8 | 8.70 µs | 8.13 µs | 8.26 µs - 9.35 µs | 12.5% | 200 × 57 |
| pub-openblas-ffi | sgemm | 64 | 8 | 4.47 µs | 4.43 µs | 4.44 µs - 4.47 µs | 0.7% | 200 × 108 |
| ndarray | sgemm | 64 | 8 | 6.68 µs | 6.52 µs | 6.61 µs - 6.78 µs | 2.6% | 200 × 71 |
| numpy | sgemm | 64 | 8 | 6.18 µs | 6.12 µs | 6.14 µs - 6.21 µs | 1.1% | 200 × 77 |
| ours-ffi | sgemm | 256 | 8 | 54.3 µs | 52.2 µs | 53.6 µs - 55.8 µs | 4.0% | 200 × 10 |
| ours-api-native | sgemm | 256 | 8 | 54.1 µs | 52.3 µs | 53.3 µs - 55.6 µs | 4.2% | 200 × 10 |
| ours-api-copy | sgemm | 256 | 8 | 1.01 ms | 984 µs | 1.00 ms - 1.03 ms | 2.9% | 200 × 1 |
| pub-openblas-ffi | sgemm | 256 | 8 | 86.8 µs | 85.7 µs | 86.4 µs - 87.3 µs | 1.1% | 200 × 6 |
| ndarray | sgemm | 256 | 8 | 107 µs | 105 µs | 106 µs - 108 µs | 1.5% | 200 × 5 |
| numpy | sgemm | 256 | 8 | 53.4 µs | 51.5 µs | 52.9 µs - 54.0 µs | 2.2% | 200 × 10 |
| ours-ffi | sgemm | 1024 | 8 | 2.26 ms | 2.19 ms | 2.22 ms - 2.71 ms | 21.5% | 200 × 1 |
| ours-api-native | sgemm | 1024 | 8 | 2.23 ms | 2.18 ms | 2.21 ms - 2.26 ms | 2.5% | 200 × 1 |
| ours-api-copy | sgemm | 1024 | 8 | 10.9 ms | 4.99 ms | 10.6 ms - 11.1 ms | 4.3% | 89 × 1 |
| pub-openblas-ffi | sgemm | 1024 | 8 | 4.23 ms | 4.20 ms | 4.21 ms - 4.24 ms | 0.7% | 200 × 1 |
| ndarray | sgemm | 1024 | 8 | 4.51 ms | 4.38 ms | 4.45 ms - 4.56 ms | 2.5% | 200 × 1 |
| numpy | sgemm | 1024 | 8 | 2.26 ms | 2.15 ms | 2.22 ms - 2.30 ms | 3.6% | 200 × 1 |
| ours-ffi | sgemm | 2048 | 8 | 16.7 ms | 16.5 ms | 16.5 ms - 17.2 ms | 4.0% | 57 × 1 |
| ours-api-native | sgemm | 2048 | 8 | 16.8 ms | 16.4 ms | 16.5 ms - 17.0 ms | 3.4% | 58 × 1 |
| ours-api-copy | sgemm | 2048 | 8 | 38.4 ms | 31.6 ms | 37.7 ms - 39.1 ms | 3.7% | 27 × 1 |
| pub-openblas-ffi | sgemm | 2048 | 8 | 33.2 ms | 32.8 ms | 32.9 ms - 33.4 ms | 1.5% | 28 × 1 |
| ndarray | sgemm | 2048 | 8 | 34.6 ms | 33.4 ms | 33.7 ms - 34.9 ms | 3.3% | 29 × 1 |
| numpy | sgemm | 2048 | 8 | 17.1 ms | 16.5 ms | 16.8 ms - 18.5 ms | 9.9% | 55 × 1 |
| ours-ffi | zgemm | 8 | 1 | 349 ns | 345 ns | 346 ns - 357 ns | 3.0% | 200 × 1158 |
| ours-api-native | zgemm | 8 | 1 | 579 ns | 567 ns | 571 ns - 619 ns | 8.4% | 200 × 733 |
| ours-api-copy | zgemm | 8 | 1 | 1.19 µs | 1.06 µs | 1.14 µs - 1.25 µs | 9.0% | 200 × 377 |
| pub-openblas-ffi | zgemm | 8 | 1 | 329 ns | 323 ns | 328 ns - 331 ns | 1.1% | 200 × 1272 |
| ndarray | zgemm | 8 | 1 | 2.18 µs | 2.13 µs | 2.16 µs - 2.39 µs | 10.7% | 200 × 214 |
| numpy | zgemm | 8 | 1 | 1.81 µs | 1.77 µs | 1.80 µs - 1.83 µs | 1.8% | 200 × 236 |
| dart-naive | zgemm | 8 | 1 | 1.91 µs | 1.88 µs | 1.90 µs - 1.92 µs | 1.3% | 200 × 255 |
| ours-ffi | zgemm | 64 | 1 | 45.6 µs | 45.3 µs | 45.3 µs - 45.6 µs | 0.6% | 200 × 11 |
| ours-api-native | zgemm | 64 | 1 | 45.9 µs | 45.6 µs | 45.7 µs - 46.0 µs | 0.6% | 200 × 11 |
| ours-api-copy | zgemm | 64 | 1 | 66.0 µs | 64.0 µs | 65.5 µs - 67.1 µs | 2.4% | 200 × 8 |
| pub-openblas-ffi | zgemm | 64 | 1 | 46.5 µs | 46.1 µs | 46.2 µs - 46.6 µs | 0.8% | 200 × 11 |
| ndarray | zgemm | 64 | 1 | 49.4 µs | 49.0 µs | 49.2 µs - 49.7 µs | 1.1% | 200 × 10 |
| numpy | zgemm | 64 | 1 | 66.1 µs | 49.9 µs | 63.9 µs - 69.3 µs | 8.2% | 200 × 8 |
| dart-naive | zgemm | 64 | 1 | 761 µs | 743 µs | 755 µs - 766 µs | 1.5% | 200 × 1 |
| ours-ffi | zgemm | 256 | 1 | 2.56 ms | 2.54 ms | 2.55 ms - 2.56 ms | 0.5% | 200 × 1 |
| ours-api-native | zgemm | 256 | 1 | 2.55 ms | 2.53 ms | 2.54 ms - 2.56 ms | 0.6% | 200 × 1 |
| ours-api-copy | zgemm | 256 | 1 | 4.11 ms | 3.82 ms | 3.97 ms - 4.32 ms | 8.5% | 200 × 1 |
| pub-openblas-ffi | zgemm | 256 | 1 | 2.57 ms | 2.55 ms | 2.56 ms - 2.58 ms | 0.6% | 200 × 1 |
| ndarray | zgemm | 256 | 1 | 2.60 ms | 2.58 ms | 2.59 ms - 2.61 ms | 0.7% | 200 × 1 |
| numpy | zgemm | 256 | 1 | 3.76 ms | 3.18 ms | 3.67 ms - 4.07 ms | 10.7% | 200 × 1 |
| dart-naive | zgemm | 256 | 1 | 47.6 ms | 47.4 ms | 47.5 ms - 47.9 ms | 0.6% | 21 × 1 |
| ours-ffi | zgemm | 512 | 1 | 17.9 ms | 17.8 ms | 17.8 ms - 18.0 ms | 0.6% | 56 × 1 |
| ours-api-native | zgemm | 512 | 1 | 18.0 ms | 17.8 ms | 17.9 ms - 18.1 ms | 1.4% | 55 × 1 |
| ours-api-copy | zgemm | 512 | 1 | 22.0 ms | 20.8 ms | 21.8 ms - 22.2 ms | 2.1% | 45 × 1 |
| pub-openblas-ffi | zgemm | 512 | 1 | 18.6 ms | 18.5 ms | 18.6 ms - 18.7 ms | 0.4% | 53 × 1 |
| ndarray | zgemm | 512 | 1 | 19.5 ms | 19.2 ms | 19.4 ms - 19.9 ms | 2.3% | 50 × 1 |
| numpy | zgemm | 512 | 1 | 28.1 ms | 25.0 ms | 26.9 ms - 29.1 ms | 7.7% | 38 × 1 |
| ours-ffi | zgemm | 8 | 8 | 350 ns | 344 ns | 348 ns - 353 ns | 1.5% | 200 × 1172 |
| ours-api-native | zgemm | 8 | 8 | 588 ns | 576 ns | 581 ns - 618 ns | 6.2% | 200 × 725 |
| ours-api-copy | zgemm | 8 | 8 | 1.10 µs | 1.07 µs | 1.08 µs - 1.24 µs | 13.9% | 200 × 401 |
| pub-openblas-ffi | zgemm | 8 | 8 | 332 ns | 323 ns | 332 ns - 335 ns | 0.9% | 200 × 1254 |
| ndarray | zgemm | 8 | 8 | 2.20 µs | 2.15 µs | 2.18 µs - 2.32 µs | 6.1% | 200 × 210 |
| numpy | zgemm | 8 | 8 | 1.83 µs | 1.77 µs | 1.82 µs - 1.85 µs | 1.5% | 200 × 230 |
| ours-ffi | zgemm | 64 | 8 | 18.6 µs | 18.0 µs | 18.3 µs - 19.5 µs | 6.3% | 200 × 27 |
| ours-api-native | zgemm | 64 | 8 | 18.8 µs | 18.3 µs | 18.7 µs - 19.0 µs | 2.1% | 200 × 26 |
| ours-api-copy | zgemm | 64 | 8 | 45.3 µs | 44.3 µs | 44.8 µs - 46.1 µs | 2.7% | 200 × 11 |
| pub-openblas-ffi | zgemm | 64 | 8 | 18.0 µs | 17.6 µs | 17.9 µs - 18.1 µs | 1.5% | 200 × 27 |
| ndarray | zgemm | 64 | 8 | 24.0 µs | 23.6 µs | 23.9 µs - 24.2 µs | 1.6% | 200 × 21 |
| numpy | zgemm | 64 | 8 | 20.3 µs | 19.7 µs | 19.9 µs - 20.8 µs | 4.4% | 200 × 25 |
| ours-ffi | zgemm | 256 | 8 | 364 µs | 359 µs | 362 µs - 368 µs | 1.7% | 200 × 2 |
| ours-api-native | zgemm | 256 | 8 | 365 µs | 360 µs | 363 µs - 369 µs | 1.8% | 200 × 2 |
| ours-api-copy | zgemm | 256 | 8 | 4.25 ms | 4.00 ms | 4.15 ms - 4.37 ms | 5.2% | 200 × 1 |
| pub-openblas-ffi | zgemm | 256 | 8 | 644 µs | 638 µs | 643 µs - 650 µs | 1.2% | 200 × 1 |
| ndarray | zgemm | 256 | 8 | 722 µs | 697 µs | 707 µs - 730 µs | 3.2% | 200 × 1 |
| numpy | zgemm | 256 | 8 | 367 µs | 357 µs | 363 µs - 373 µs | 2.8% | 200 × 2 |
| ours-ffi | zgemm | 512 | 8 | 2.37 ms | 2.34 ms | 2.36 ms - 2.39 ms | 1.2% | 200 × 1 |
| ours-api-native | zgemm | 512 | 8 | 2.38 ms | 2.36 ms | 2.37 ms - 2.40 ms | 1.4% | 200 × 1 |
| ours-api-copy | zgemm | 512 | 8 | 11.2 ms | 5.12 ms | 11.1 ms - 11.5 ms | 3.8% | 96 × 1 |
| pub-openblas-ffi | zgemm | 512 | 8 | 4.72 ms | 4.68 ms | 4.69 ms - 4.81 ms | 2.4% | 200 × 1 |
| ndarray | zgemm | 512 | 8 | 5.01 ms | 4.87 ms | 4.93 ms - 5.06 ms | 2.5% | 197 × 1 |
| numpy | zgemm | 512 | 8 | 2.42 ms | 2.31 ms | 2.36 ms - 2.47 ms | 4.2% | 200 × 1 |
| ours-ffi | dgemv | 8 | 1 | 76 ns | 74 ns | 76 ns - 77 ns | 1.3% | 200 × 3942 |
| ours-api-native | dgemv | 8 | 1 | 291 ns | 285 ns | 288 ns - 295 ns | 2.3% | 200 × 1201 |
| ours-api-copy | dgemv | 8 | 1 | 390 ns | 382 ns | 385 ns - 395 ns | 2.6% | 200 × 961 |
| pub-openblas-ffi | dgemv | 8 | 1 | 71 ns | 70 ns | 70 ns - 71 ns | 1.2% | 200 × 4070 |
| ndarray | dgemv | 8 | 1 | 3.07 µs | 2.84 µs | 2.99 µs - 3.22 µs | 7.5% | 200 × 157 |
| numpy | dgemv | 8 | 1 | 2.23 µs | 1.84 µs | 2.13 µs - 2.43 µs | 13.6% | 200 × 194 |
| ml_linalg | dgemv | 8 | 1 | 1.05 µs | 1.00 µs | 1.03 µs - 1.07 µs | 3.5% | 200 × 439 |
| dart-naive | dgemv | 8 | 1 | 88 ns | 87 ns | 87 ns - 88 ns | 0.8% | 200 × 3947 |
| ours-ffi | dgemv | 256 | 1 | 9.07 µs | 9.00 µs | 9.03 µs - 9.09 µs | 0.6% | 200 × 55 |
| ours-api-native | dgemv | 256 | 1 | 9.29 µs | 9.18 µs | 9.25 µs - 9.32 µs | 0.8% | 200 × 52 |
| ours-api-copy | dgemv | 256 | 1 | 30.9 µs | 29.9 µs | 30.4 µs - 31.6 µs | 3.9% | 200 × 17 |
| pub-openblas-ffi | dgemv | 256 | 1 | 8.81 µs | 8.75 µs | 8.76 µs - 8.84 µs | 0.9% | 200 × 56 |
| ndarray | dgemv | 256 | 1 | 12.1 µs | 11.9 µs | 12.1 µs - 12.3 µs | 2.4% | 200 × 40 |
| numpy | dgemv | 256 | 1 | 12.8 µs | 9.90 µs | 11.1 µs - 15.5 µs | 34.3% | 200 × 36 |
| ml_linalg | dgemv | 256 | 1 | 65.2 µs | 63.1 µs | 64.4 µs - 66.3 µs | 2.9% | 200 × 8 |
| dart-naive | dgemv | 256 | 1 | 79.7 µs | 79.3 µs | 79.4 µs - 80.1 µs | 0.8% | 200 × 7 |
| ours-ffi | dgemv | 1024 | 1 | 247 µs | 245 µs | 247 µs - 249 µs | 0.8% | 200 × 3 |
| ours-api-native | dgemv | 1024 | 1 | 249 µs | 246 µs | 248 µs - 252 µs | 1.3% | 200 × 2 |
| ours-api-copy | dgemv | 1024 | 1 | 1.03 ms | 1.02 ms | 1.02 ms - 1.04 ms | 1.3% | 200 × 1 |
| pub-openblas-ffi | dgemv | 1024 | 1 | 285 µs | 282 µs | 284 µs - 290 µs | 2.1% | 200 × 2 |
| ndarray | dgemv | 1024 | 1 | 251 µs | 248 µs | 249 µs - 253 µs | 1.6% | 200 × 2 |
| numpy | dgemv | 1024 | 1 | 337 µs | 265 µs | 310 µs - 374 µs | 19.0% | 200 × 2 |
| ml_linalg | dgemv | 1024 | 1 | 755 µs | 739 µs | 750 µs - 762 µs | 1.6% | 200 × 1 |
| dart-naive | dgemv | 1024 | 1 | 1.25 ms | 1.25 ms | 1.25 ms - 1.26 ms | 1.0% | 200 × 1 |
| ours-ffi | dgemv | 4096 | 1 | 8.23 ms | 7.93 ms | 8.13 ms - 8.32 ms | 2.4% | 116 × 1 |
| ours-api-native | dgemv | 4096 | 1 | 8.40 ms | 8.11 ms | 8.29 ms - 8.50 ms | 2.5% | 119 × 1 |
| ours-api-copy | dgemv | 4096 | 1 | 36.4 ms | 35.6 ms | 36.0 ms - 36.7 ms | 1.8% | 28 × 1 |
| pub-openblas-ffi | dgemv | 4096 | 1 | 9.14 ms | 8.26 ms | 9.03 ms - 9.28 ms | 2.7% | 119 × 1 |
| ndarray | dgemv | 4096 | 1 | 9.02 ms | 8.18 ms | 8.82 ms - 9.15 ms | 3.6% | 117 × 1 |
| numpy | dgemv | 4096 | 1 | 11.3 ms | 10.2 ms | 11.0 ms - 11.7 ms | 6.1% | 87 × 1 |
| ml_linalg | dgemv | 4096 | 1 | 15.6 ms | 15.3 ms | 15.5 ms - 15.8 ms | 1.9% | 63 × 1 |
| dart-naive | dgemv | 4096 | 1 | 22.5 ms | 22.3 ms | 22.4 ms - 22.5 ms | 0.5% | 45 × 1 |
| ours-ffi | dgemv | 8 | 8 | 77 ns | 75 ns | 76 ns - 77 ns | 1.3% | 200 × 3932 |
| ours-api-native | dgemv | 8 | 8 | 292 ns | 286 ns | 289 ns - 294 ns | 1.9% | 200 × 1408 |
| ours-api-copy | dgemv | 8 | 8 | 388 ns | 381 ns | 385 ns - 392 ns | 1.8% | 200 × 1111 |
| pub-openblas-ffi | dgemv | 8 | 8 | 68 ns | 67 ns | 68 ns - 69 ns | 1.0% | 200 × 4118 |
| ndarray | dgemv | 8 | 8 | 3.02 µs | 2.84 µs | 2.98 µs - 3.19 µs | 7.2% | 200 × 153 |
| numpy | dgemv | 8 | 8 | 1.04 µs | 1.02 µs | 1.03 µs - 1.05 µs | 1.8% | 200 × 396 |
| ours-ffi | dgemv | 256 | 8 | 6.54 µs | 6.50 µs | 6.51 µs - 6.56 µs | 0.6% | 200 × 76 |
| ours-api-native | dgemv | 256 | 8 | 7.13 µs | 7.07 µs | 7.10 µs - 7.18 µs | 1.2% | 200 × 69 |
| ours-api-copy | dgemv | 256 | 8 | 28.2 µs | 27.8 µs | 28.0 µs - 28.4 µs | 1.5% | 200 × 18 |
| pub-openblas-ffi | dgemv | 256 | 8 | 6.36 µs | 6.31 µs | 6.33 µs - 6.37 µs | 0.6% | 200 × 78 |
| ndarray | dgemv | 256 | 8 | 9.84 µs | 9.50 µs | 9.64 µs - 10.5 µs | 9.1% | 200 × 50 |
| numpy | dgemv | 256 | 8 | 7.52 µs | 7.43 µs | 7.48 µs - 7.59 µs | 1.5% | 200 × 64 |
| ours-ffi | dgemv | 1024 | 8 | 15.1 µs | 14.7 µs | 14.9 µs - 15.5 µs | 4.0% | 200 × 33 |
| ours-api-native | dgemv | 1024 | 8 | 22.2 µs | 21.7 µs | 22.0 µs - 22.7 µs | 2.9% | 200 × 23 |
| ours-api-copy | dgemv | 1024 | 8 | 1.06 ms | 1.01 ms | 1.04 ms - 1.09 ms | 4.9% | 200 × 1 |
| pub-openblas-ffi | dgemv | 1024 | 8 | 71.4 µs | 69.5 µs | 70.1 µs - 72.7 µs | 3.6% | 200 × 7 |
| ndarray | dgemv | 1024 | 8 | 102 µs | 100 µs | 101 µs - 102 µs | 1.2% | 200 × 6 |
| numpy | dgemv | 1024 | 8 | 23.1 µs | 22.6 µs | 22.9 µs - 23.3 µs | 1.9% | 200 × 21 |
| ours-ffi | dgemv | 4096 | 8 | 1.20 ms | 1.13 ms | 1.18 ms - 1.22 ms | 3.1% | 200 × 1 |
| ours-api-native | dgemv | 4096 | 8 | 1.24 ms | 1.17 ms | 1.21 ms - 1.27 ms | 4.4% | 200 × 1 |
| ours-api-copy | dgemv | 4096 | 8 | 28.3 ms | 27.7 ms | 28.0 ms - 29.2 ms | 4.3% | 36 × 1 |
| pub-openblas-ffi | dgemv | 4096 | 8 | 2.06 ms | 1.98 ms | 2.03 ms - 2.08 ms | 2.7% | 200 × 1 |
| ndarray | dgemv | 4096 | 8 | 2.16 ms | 2.05 ms | 2.11 ms - 2.22 ms | 5.0% | 200 × 1 |
| numpy | dgemv | 4096 | 8 | 1.24 ms | 1.15 ms | 1.21 ms - 1.28 ms | 5.8% | 200 × 1 |
| ours-ffi | ddot | 8 | 1 | 28 ns | 28 ns | 28 ns - 28 ns | 1.8% | 200 × 6351 |
| ours-api-native | ddot | 8 | 1 | 197 ns | 193 ns | 195 ns - 201 ns | 2.9% | 200 × 1934 |
| ours-api-copy | ddot | 8 | 1 | 192 ns | 186 ns | 189 ns - 195 ns | 2.8% | 200 × 1996 |
| pub-openblas-ffi | ddot | 8 | 1 | 31 ns | 30 ns | 31 ns - 33 ns | 5.6% | 200 × 6012 |
| ndarray | ddot | 8 | 1 | 2.05 µs | 1.54 µs | 1.83 µs - 2.36 µs | 25.9% | 200 × 367 |
| numpy | ddot | 8 | 1 | 1.46 µs | 1.21 µs | 1.41 µs - 1.59 µs | 12.1% | 200 × 268 |
| ml_linalg | ddot | 8 | 1 | 15 ns | 14 ns | 15 ns - 16 ns | 6.3% | 200 × 8005 |
| dart-naive | ddot | 8 | 1 | 11 ns | 10 ns | 11 ns - 11 ns | 2.7% | 200 × 8931 |
| ours-ffi | ddot | 1000 | 1 | 133 ns | 131 ns | 132 ns - 135 ns | 1.9% | 200 × 2542 |
| ours-api-native | ddot | 1000 | 1 | 707 ns | 689 ns | 702 ns - 714 ns | 1.6% | 200 × 644 |
| ours-api-copy | ddot | 1000 | 1 | 663 ns | 650 ns | 658 ns - 668 ns | 1.6% | 200 × 688 |
| pub-openblas-ffi | ddot | 1000 | 1 | 221 ns | 161 ns | 216 ns - 230 ns | 6.3% | 200 × 1477 |
| ndarray | ddot | 1000 | 1 | 2.24 µs | 1.73 µs | 2.16 µs - 2.39 µs | 10.3% | 200 × 190 |
| numpy | ddot | 1000 | 1 | 1.79 µs | 1.11 µs | 1.73 µs - 1.89 µs | 9.0% | 200 × 219 |
| ml_linalg | ddot | 1000 | 1 | 610 ns | 606 ns | 607 ns - 611 ns | 0.7% | 200 × 769 |
| dart-naive | ddot | 1000 | 1 | 751 ns | 722 ns | 746 ns - 755 ns | 1.2% | 200 × 628 |
| ours-ffi | ddot | 1M | 1 | 489 µs | 470 µs | 475 µs - 536 µs | 12.4% | 200 × 1 |
| ours-api-native | ddot | 1M | 1 | 2.37 ms | 2.17 ms | 2.32 ms - 2.48 ms | 6.8% | 200 × 1 |
| ours-api-copy | ddot | 1M | 1 | 2.19 ms | 1.99 ms | 2.12 ms - 2.28 ms | 7.2% | 200 × 1 |
| pub-openblas-ffi | ddot | 1M | 1 | 686 µs | 530 µs | 632 µs - 765 µs | 19.4% | 200 × 1 |
| ndarray | ddot | 1M | 1 | 621 µs | 504 µs | 575 µs - 668 µs | 15.0% | 200 × 1 |
| numpy | ddot | 1M | 1 | 649 µs | 509 µs | 609 µs - 709 µs | 15.5% | 200 × 1 |
| ml_linalg | ddot | 1M | 1 | 641 µs | 633 µs | 638 µs - 665 µs | 4.2% | 200 × 1 |
| dart-naive | ddot | 1M | 1 | 751 µs | 729 µs | 744 µs - 757 µs | 1.6% | 200 × 1 |
| ours-ffi | ddot | 10M | 1 | 10.1 ms | 9.75 ms | 9.95 ms - 10.2 ms | 2.2% | 97 × 1 |
| ours-api-native | ddot | 10M | 1 | 44.3 ms | 43.2 ms | 44.2 ms - 44.8 ms | 1.4% | 23 × 1 |
| ours-api-copy | ddot | 10M | 1 | 43.7 ms | 43.2 ms | 43.4 ms - 44.9 ms | 3.4% | 22 × 1 |
| pub-openblas-ffi | ddot | 10M | 1 | 12.6 ms | 11.5 ms | 12.3 ms - 13.1 ms | 6.5% | 79 × 1 |
| ndarray | ddot | 10M | 1 | 12.4 ms | 11.3 ms | 12.0 ms - 12.7 ms | 5.5% | 81 × 1 |
| numpy | ddot | 10M | 1 | 12.0 ms | 11.0 ms | 11.7 ms - 12.3 ms | 4.9% | 83 × 1 |
| ml_linalg | ddot | 10M | 1 | 10.2 ms | 9.85 ms | 10.1 ms - 10.4 ms | 2.7% | 100 × 1 |
| dart-naive | ddot | 10M | 1 | 10.6 ms | 10.4 ms | 10.5 ms - 10.8 ms | 2.4% | 93 × 1 |
| ours-ffi | ddot | 8 | 8 | 28 ns | 27 ns | 28 ns - 28 ns | 1.7% | 200 × 6373 |
| ours-api-native | ddot | 8 | 8 | 198 ns | 192 ns | 196 ns - 202 ns | 2.8% | 200 × 1936 |
| ours-api-copy | ddot | 8 | 8 | 193 ns | 188 ns | 190 ns - 196 ns | 3.0% | 200 × 1990 |
| pub-openblas-ffi | ddot | 8 | 8 | 27 ns | 27 ns | 27 ns - 28 ns | 2.6% | 200 × 6425 |
| ndarray | ddot | 8 | 8 | 860 ns | 818 ns | 831 ns - 935 ns | 12.1% | 200 × 519 |
| numpy | ddot | 8 | 8 | 701 ns | 672 ns | 694 ns - 708 ns | 2.0% | 200 × 517 |
| ours-ffi | ddot | 1000 | 8 | 163 ns | 161 ns | 162 ns - 164 ns | 1.6% | 200 × 2220 |
| ours-api-native | ddot | 1000 | 8 | 687 ns | 678 ns | 682 ns - 691 ns | 1.3% | 200 × 670 |
| ours-api-copy | ddot | 1000 | 8 | 693 ns | 677 ns | 688 ns - 704 ns | 2.2% | 200 × 657 |
| pub-openblas-ffi | ddot | 1000 | 8 | 149 ns | 147 ns | 148 ns - 151 ns | 1.6% | 200 × 2419 |
| ndarray | ddot | 1000 | 8 | 1.02 µs | 993 ns | 1.00 µs - 1.12 µs | 11.8% | 200 × 449 |
| numpy | ddot | 1000 | 8 | 888 ns | 856 ns | 879 ns - 903 ns | 2.6% | 200 × 417 |
| ours-ffi | ddot | 1M | 8 | 72.7 µs | 70.7 µs | 72.1 µs - 74.2 µs | 2.9% | 200 × 7 |
| ours-api-native | ddot | 1M | 8 | 2.07 ms | 1.94 ms | 2.04 ms - 2.12 ms | 4.0% | 200 × 1 |
| ours-api-copy | ddot | 1M | 8 | 2.16 ms | 2.06 ms | 2.12 ms - 2.21 ms | 4.2% | 200 × 1 |
| pub-openblas-ffi | ddot | 1M | 8 | 135 µs | 133 µs | 134 µs - 136 µs | 1.6% | 200 × 4 |
| ndarray | ddot | 1M | 8 | 166 µs | 129 µs | 136 µs - 167 µs | 18.9% | 200 × 4 |
| numpy | ddot | 1M | 8 | 70.2 µs | 68.2 µs | 69.5 µs - 72.3 µs | 4.0% | 200 × 6 |
| ours-ffi | ddot | 10M | 8 | 1.34 ms | 1.29 ms | 1.32 ms - 1.36 ms | 2.8% | 200 × 1 |
| ours-api-native | ddot | 10M | 8 | 34.5 ms | 33.3 ms | 33.7 ms - 35.7 ms | 5.9% | 29 × 1 |
| ours-api-copy | ddot | 10M | 8 | 35.6 ms | 34.2 ms | 35.0 ms - 36.1 ms | 3.3% | 28 × 1 |
| pub-openblas-ffi | ddot | 10M | 8 | 2.40 ms | 2.30 ms | 2.37 ms - 2.43 ms | 2.5% | 200 × 1 |
| ndarray | ddot | 10M | 8 | 2.33 ms | 2.24 ms | 2.30 ms - 2.38 ms | 3.5% | 200 × 1 |
| numpy | ddot | 10M | 8 | 1.38 ms | 1.30 ms | 1.35 ms - 1.41 ms | 4.2% | 200 × 1 |
| ours-ffi | dgesv | 8 | 1 | 880 ns | 855 ns | 863 ns - 917 ns | 6.1% | 200 × 506 |
| ours-api-native | dgesv | 8 | 1 | 1.21 µs | 1.19 µs | 1.20 µs - 1.24 µs | 3.0% | 200 × 352 |
| ours-api-copy | dgesv | 8 | 1 | 1.20 µs | 1.17 µs | 1.19 µs - 1.23 µs | 4.0% | 200 × 343 |
| pub-openblas-ffi | dgesv | 8 | 1 | 1.92 µs | 915 ns | 1.77 µs - 2.08 µs | 15.7% | 200 × 228 |
| ndarray | dgesv | 8 | 1 | 4.21 µs | 3.38 µs | 4.11 µs - 4.36 µs | 6.1% | 200 × 102 |
| numpy | dgesv | 8 | 1 | 6.35 µs | 5.03 µs | 5.37 µs - 8.74 µs | 53.2% | 200 × 63 |
| ml_linalg | dgesv | 8 | 1 | 7.04 µs | 6.75 µs | 6.91 µs - 7.17 µs | 3.7% | 200 × 70 |
| dart-naive | dgesv | 8 | 1 | 500 ns | 471 ns | 494 ns - 506 ns | 2.3% | 200 × 882 |
| ours-ffi | dgesv | 32 | 1 | 10.1 µs | 9.99 µs | 10.0 µs - 10.1 µs | 0.9% | 200 × 49 |
| ours-api-native | dgesv | 32 | 1 | 10.8 µs | 10.6 µs | 10.7 µs - 10.9 µs | 1.5% | 200 × 45 |
| ours-api-copy | dgesv | 32 | 1 | 10.9 µs | 10.8 µs | 10.9 µs - 11.0 µs | 1.1% | 200 × 45 |
| pub-openblas-ffi | dgesv | 32 | 1 | 21.5 µs | 13.7 µs | 20.6 µs - 22.0 µs | 6.5% | 200 × 24 |
| ndarray | dgesv | 32 | 1 | 24.1 µs | 12.7 µs | 23.1 µs - 25.1 µs | 8.3% | 200 × 21 |
| numpy | dgesv | 32 | 1 | 23.8 µs | 13.7 µs | 16.7 µs - 26.6 µs | 41.4% | 200 × 25 |
| ml_linalg | dgesv | 32 | 1 | 137 µs | 133 µs | 136 µs - 139 µs | 2.0% | 200 × 4 |
| dart-naive | dgesv | 32 | 1 | 16.5 µs | 16.4 µs | 16.5 µs - 16.6 µs | 0.8% | 200 × 31 |
| ours-ffi | dgesv | 256 | 1 | 889 µs | 882 µs | 887 µs - 895 µs | 0.9% | 200 × 1 |
| ours-api-native | dgesv | 256 | 1 | 901 µs | 892 µs | 898 µs - 910 µs | 1.3% | 200 × 1 |
| ours-api-copy | dgesv | 256 | 1 | 897 µs | 890 µs | 896 µs - 906 µs | 1.1% | 200 × 1 |
| pub-openblas-ffi | dgesv | 256 | 1 | 1.44 ms | 1.28 ms | 1.41 ms - 1.50 ms | 6.6% | 200 × 1 |
| ndarray | dgesv | 256 | 1 | 1.43 ms | 1.09 ms | 1.40 ms - 1.48 ms | 5.0% | 200 × 1 |
| numpy | dgesv | 256 | 1 | 1.23 ms | 745 µs | 1.19 ms - 1.27 ms | 7.2% | 200 × 1 |
| dart-naive | dgesv | 256 | 1 | 7.16 ms | 7.14 ms | 7.16 ms - 7.18 ms | 0.3% | 139 × 1 |
| ours-ffi | dgesv | 1024 | 1 | 33.8 ms | 33.1 ms | 33.6 ms - 34.5 ms | 2.5% | 28 × 1 |
| ours-api-native | dgesv | 1024 | 1 | 33.3 ms | 32.8 ms | 33.2 ms - 33.6 ms | 1.5% | 30 × 1 |
| ours-api-copy | dgesv | 1024 | 1 | 33.0 ms | 32.4 ms | 32.8 ms - 34.0 ms | 3.8% | 29 × 1 |
| pub-openblas-ffi | dgesv | 1024 | 1 | 49.6 ms | 43.0 ms | 47.7 ms - 50.8 ms | 6.2% | 22 × 1 |
| ndarray | dgesv | 1024 | 1 | 46.7 ms | 41.0 ms | 43.8 ms - 49.8 ms | 12.7% | 21 × 1 |
| numpy | dgesv | 1024 | 1 | 36.4 ms | 34.2 ms | 35.2 ms - 40.8 ms | 15.6% | 25 × 1 |
| dart-naive | dgesv | 1024 | 1 | 448 ms | 441 ms | 443 ms - 448 ms | 1.2% | 5 × 1 |
| ours-ffi | dgesv | 8 | 8 | 892 ns | 867 ns | 874 ns - 929 ns | 6.2% | 200 × 495 |
| ours-api-native | dgesv | 8 | 8 | 1.22 µs | 1.21 µs | 1.22 µs - 1.25 µs | 2.7% | 200 × 377 |
| ours-api-copy | dgesv | 8 | 8 | 1.21 µs | 1.19 µs | 1.20 µs - 1.26 µs | 5.0% | 200 × 360 |
| pub-openblas-ffi | dgesv | 8 | 8 | 922 ns | 913 ns | 917 ns - 927 ns | 1.1% | 200 × 501 |
| ndarray | dgesv | 8 | 8 | 2.12 µs | 2.08 µs | 2.11 µs - 2.15 µs | 2.1% | 200 × 222 |
| numpy | dgesv | 8 | 8 | 5.15 µs | 5.05 µs | 5.12 µs - 5.23 µs | 2.1% | 200 × 91 |
| ours-ffi | dgesv | 32 | 8 | 10.1 µs | 10.0 µs | 10.1 µs - 10.2 µs | 0.9% | 200 × 49 |
| ours-api-native | dgesv | 32 | 8 | 10.9 µs | 10.7 µs | 10.8 µs - 10.9 µs | 1.2% | 200 × 46 |
| ours-api-copy | dgesv | 32 | 8 | 10.8 µs | 10.7 µs | 10.7 µs - 10.9 µs | 1.1% | 200 × 46 |
| pub-openblas-ffi | dgesv | 32 | 8 | 10.3 µs | 10.2 µs | 10.2 µs - 10.5 µs | 2.2% | 200 × 49 |
| ndarray | dgesv | 32 | 8 | 12.0 µs | 11.9 µs | 12.0 µs - 12.2 µs | 1.4% | 200 × 41 |
| numpy | dgesv | 32 | 8 | 13.9 µs | 13.6 µs | 13.8 µs - 14.0 µs | 1.5% | 200 × 34 |
| ours-ffi | dgesv | 256 | 8 | 822 µs | 805 µs | 817 µs - 830 µs | 1.6% | 200 × 1 |
| ours-api-native | dgesv | 256 | 8 | 823 µs | 807 µs | 817 µs - 828 µs | 1.3% | 200 × 1 |
| ours-api-copy | dgesv | 256 | 8 | 831 µs | 807 µs | 823 µs - 841 µs | 2.1% | 200 × 1 |
| pub-openblas-ffi | dgesv | 256 | 8 | 723 µs | 712 µs | 719 µs - 726 µs | 1.0% | 200 × 1 |
| ndarray | dgesv | 256 | 8 | 741 µs | 725 µs | 735 µs - 769 µs | 4.7% | 200 × 1 |
| numpy | dgesv | 256 | 8 | 684 µs | 664 µs | 677 µs - 693 µs | 2.3% | 200 × 1 |
| ours-ffi | dgesv | 1024 | 8 | 14.5 ms | 14.1 ms | 14.3 ms - 14.6 ms | 2.3% | 70 × 1 |
| ours-api-native | dgesv | 1024 | 8 | 15.6 ms | 14.8 ms | 15.4 ms - 16.1 ms | 4.3% | 63 × 1 |
| ours-api-copy | dgesv | 1024 | 8 | 15.3 ms | 14.9 ms | 15.1 ms - 15.5 ms | 2.8% | 65 × 1 |
| pub-openblas-ffi | dgesv | 1024 | 8 | 18.5 ms | 17.9 ms | 18.3 ms - 18.9 ms | 3.3% | 53 × 1 |
| ndarray | dgesv | 1024 | 8 | 18.7 ms | 17.6 ms | 18.4 ms - 19.1 ms | 3.9% | 53 × 1 |
| numpy | dgesv | 1024 | 8 | 10.5 ms | 9.82 ms | 10.1 ms - 10.7 ms | 5.7% | 96 × 1 |
| ours-ffi | dpotrf | 32 | 1 | 3.37 µs | 3.34 µs | 3.36 µs - 3.38 µs | 0.7% | 200 × 146 |
| ours-api-native | dpotrf | 32 | 1 | 6.41 µs | 6.24 µs | 6.35 µs - 6.53 µs | 2.8% | 200 × 75 |
| ours-api-copy | dpotrf | 32 | 1 | 6.33 µs | 6.13 µs | 6.24 µs - 6.58 µs | 5.3% | 200 × 76 |
| pub-openblas-ffi | dpotrf | 32 | 1 | 7.04 µs | 5.44 µs | 6.83 µs - 8.04 µs | 17.3% | 200 × 72 |
| ndarray | dpotrf | 32 | 1 | 12.4 µs | 6.57 µs | 11.6 µs - 12.7 µs | 9.1% | 200 × 41 |
| numpy | dpotrf | 32 | 1 | 9.56 µs | 7.55 µs | 8.15 µs - 12.3 µs | 43.7% | 200 × 48 |
| ml_linalg | dpotrf | 32 | 1 | 10.9 µs | 10.3 µs | 10.6 µs - 11.2 µs | 5.1% | 200 × 43 |
| dart-naive | dpotrf | 32 | 1 | 8.28 µs | 8.14 µs | 8.23 µs - 8.36 µs | 1.6% | 200 × 60 |
| ours-ffi | dpotrf | 256 | 1 | 562 µs | 555 µs | 558 µs - 574 µs | 3.0% | 200 × 1 |
| ours-api-native | dpotrf | 256 | 1 | 1.26 ms | 960 µs | 1.14 ms - 1.36 ms | 17.5% | 200 × 1 |
| ours-api-copy | dpotrf | 256 | 1 | 1.25 ms | 948 µs | 1.09 ms - 1.30 ms | 16.4% | 200 × 1 |
| pub-openblas-ffi | dpotrf | 256 | 1 | 735 µs | 682 µs | 728 µs - 746 µs | 2.4% | 200 × 1 |
| ndarray | dpotrf | 256 | 1 | 796 µs | 744 µs | 784 µs - 818 µs | 4.2% | 200 × 1 |
| numpy | dpotrf | 256 | 1 | 627 µs | 614 µs | 620 µs - 641 µs | 3.3% | 200 × 1 |
| ml_linalg | dpotrf | 256 | 1 | 4.64 ms | 4.47 ms | 4.56 ms - 4.91 ms | 7.4% | 200 × 1 |
| dart-naive | dpotrf | 256 | 1 | 3.78 ms | 3.74 ms | 3.76 ms - 3.89 ms | 3.3% | 200 × 1 |
| ours-ffi | dpotrf | 512 | 1 | 3.15 ms | 3.06 ms | 3.11 ms - 3.44 ms | 10.5% | 200 × 1 |
| ours-api-native | dpotrf | 512 | 1 | 4.69 ms | 4.14 ms | 4.52 ms - 4.85 ms | 7.0% | 200 × 1 |
| ours-api-copy | dpotrf | 512 | 1 | 4.73 ms | 4.49 ms | 4.64 ms - 4.86 ms | 4.5% | 200 × 1 |
| pub-openblas-ffi | dpotrf | 512 | 1 | 3.10 ms | 3.01 ms | 3.07 ms - 3.19 ms | 3.7% | 200 × 1 |
| ndarray | dpotrf | 512 | 1 | 3.35 ms | 3.19 ms | 3.28 ms - 3.74 ms | 13.9% | 200 × 1 |
| numpy | dpotrf | 512 | 1 | 3.88 ms | 3.74 ms | 3.83 ms - 4.01 ms | 4.5% | 200 × 1 |
| ml_linalg | dpotrf | 512 | 1 | 35.5 ms | 34.8 ms | 35.1 ms - 35.8 ms | 2.0% | 28 × 1 |
| dart-naive | dpotrf | 512 | 1 | 29.9 ms | 29.0 ms | 29.2 ms - 30.4 ms | 3.7% | 33 × 1 |
| ours-ffi | dpotrf | 32 | 8 | 3.45 µs | 3.41 µs | 3.43 µs - 3.46 µs | 0.9% | 200 × 129 |
| ours-api-native | dpotrf | 32 | 8 | 6.57 µs | 6.28 µs | 6.45 µs - 6.71 µs | 4.0% | 200 × 74 |
| ours-api-copy | dpotrf | 32 | 8 | 6.35 µs | 6.20 µs | 6.29 µs - 6.45 µs | 2.6% | 200 × 76 |
| pub-openblas-ffi | dpotrf | 32 | 8 | 3.30 µs | 3.26 µs | 3.28 µs - 3.32 µs | 1.2% | 200 × 145 |
| ndarray | dpotrf | 32 | 8 | 6.50 µs | 6.41 µs | 6.47 µs - 6.60 µs | 2.0% | 200 × 74 |
| numpy | dpotrf | 32 | 8 | 7.77 µs | 7.56 µs | 7.70 µs - 7.90 µs | 2.5% | 200 × 62 |
| ours-ffi | dpotrf | 256 | 8 | 555 µs | 538 µs | 551 µs - 562 µs | 2.0% | 200 × 1 |
| ours-api-native | dpotrf | 256 | 8 | 1.05 ms | 935 µs | 1.01 ms - 1.13 ms | 11.4% | 200 × 1 |
| ours-api-copy | dpotrf | 256 | 8 | 1.02 ms | 905 µs | 965 µs - 1.06 ms | 9.6% | 200 × 1 |
| pub-openblas-ffi | dpotrf | 256 | 8 | 552 µs | 539 µs | 548 µs - 557 µs | 1.5% | 200 × 1 |
| ndarray | dpotrf | 256 | 8 | 589 µs | 575 µs | 585 µs - 594 µs | 1.5% | 200 × 1 |
| numpy | dpotrf | 256 | 8 | 605 µs | 592 µs | 600 µs - 611 µs | 1.8% | 200 × 1 |
| ours-ffi | dpotrf | 512 | 8 | 2.25 ms | 2.14 ms | 2.23 ms - 2.29 ms | 2.7% | 200 × 1 |
| ours-api-native | dpotrf | 512 | 8 | 3.76 ms | 3.57 ms | 3.68 ms - 3.86 ms | 4.8% | 200 × 1 |
| ours-api-copy | dpotrf | 512 | 8 | 3.68 ms | 3.16 ms | 3.56 ms - 3.81 ms | 6.6% | 200 × 1 |
| pub-openblas-ffi | dpotrf | 512 | 8 | 2.36 ms | 2.22 ms | 2.33 ms - 2.53 ms | 8.6% | 200 × 1 |
| ndarray | dpotrf | 512 | 8 | 2.58 ms | 2.39 ms | 2.53 ms - 2.78 ms | 9.8% | 200 × 1 |
| numpy | dpotrf | 512 | 8 | 2.89 ms | 2.67 ms | 2.81 ms - 3.04 ms | 7.8% | 200 × 1 |
| ours-ffi | dgesdd | 32 | 1 | 157 µs | 156 µs | 156 µs - 157 µs | 0.6% | 200 × 4 |
| ours-api-native | dgesdd | 32 | 1 | 160 µs | 158 µs | 160 µs - 161 µs | 1.0% | 200 × 4 |
| ours-api-copy | dgesdd | 32 | 1 | 162 µs | 160 µs | 161 µs - 163 µs | 1.5% | 200 × 4 |
| numpy | dgesdd | 32 | 1 | 164 µs | 162 µs | 163 µs - 165 µs | 1.1% | 200 × 4 |
| ours-ffi | dgesdd | 256 | 1 | 13.2 ms | 12.7 ms | 13.0 ms - 13.6 ms | 4.3% | 76 × 1 |
| ours-api-native | dgesdd | 256 | 1 | 13.7 ms | 13.1 ms | 13.5 ms - 14.1 ms | 4.6% | 71 × 1 |
| ours-api-copy | dgesdd | 256 | 1 | 13.9 ms | 13.3 ms | 13.7 ms - 14.2 ms | 4.1% | 70 × 1 |
| numpy | dgesdd | 256 | 1 | 13.3 ms | 12.8 ms | 13.1 ms - 13.5 ms | 2.7% | 75 × 1 |
| ours-ffi | dgesdd | 512 | 1 | 92.4 ms | 90.7 ms | 91.7 ms - 92.9 ms | 1.3% | 11 × 1 |
| ours-api-native | dgesdd | 512 | 1 | 94.1 ms | 92.1 ms | 92.6 ms - 94.7 ms | 2.3% | 10 × 1 |
| ours-api-copy | dgesdd | 512 | 1 | 93.7 ms | 92.2 ms | 93.0 ms - 94.4 ms | 1.5% | 11 × 1 |
| numpy | dgesdd | 512 | 1 | 91.7 ms | 91.3 ms | 91.5 ms - 92.4 ms | 1.0% | 11 × 1 |
| ours-ffi | dgesdd | 32 | 8 | 157 µs | 155 µs | 156 µs - 157 µs | 0.8% | 200 × 4 |
| ours-api-native | dgesdd | 32 | 8 | 160 µs | 158 µs | 159 µs - 161 µs | 0.9% | 200 × 4 |
| ours-api-copy | dgesdd | 32 | 8 | 159 µs | 158 µs | 159 µs - 160 µs | 0.7% | 200 × 4 |
| numpy | dgesdd | 32 | 8 | 164 µs | 162 µs | 163 µs - 165 µs | 1.2% | 200 × 4 |
| ours-ffi | dgesdd | 256 | 8 | 12.5 ms | 12.0 ms | 12.2 ms - 12.8 ms | 4.7% | 79 × 1 |
| ours-api-native | dgesdd | 256 | 8 | 13.5 ms | 12.8 ms | 13.1 ms - 13.9 ms | 5.5% | 74 × 1 |
| ours-api-copy | dgesdd | 256 | 8 | 13.3 ms | 12.6 ms | 13.0 ms - 13.6 ms | 4.1% | 76 × 1 |
| numpy | dgesdd | 256 | 8 | 12.5 ms | 12.1 ms | 12.3 ms - 12.8 ms | 4.0% | 80 × 1 |
| ours-ffi | dgesdd | 512 | 8 | 73.1 ms | 71.8 ms | 72.6 ms - 73.5 ms | 1.2% | 13 × 1 |
| ours-api-native | dgesdd | 512 | 8 | 78.3 ms | 76.1 ms | 77.1 ms - 78.7 ms | 2.0% | 13 × 1 |
| ours-api-copy | dgesdd | 512 | 8 | 79.6 ms | 76.7 ms | 78.9 ms - 80.8 ms | 2.3% | 13 × 1 |
| numpy | dgesdd | 512 | 8 | 75.4 ms | 74.5 ms | 75.0 ms - 75.7 ms | 0.9% | 13 × 1 |
| ours-ffi | dgesvd | 256 | 1 | 71.0 ms | 70.4 ms | 70.7 ms - 71.3 ms | 0.8% | 14 × 1 |
| ours-api-native | dgesvd | 256 | 1 | 71.3 ms | 70.7 ms | 71.0 ms - 71.5 ms | 0.7% | 14 × 1 |
| ours-api-copy | dgesvd | 256 | 1 | 71.5 ms | 71.1 ms | 71.4 ms - 72.0 ms | 0.9% | 14 × 1 |
| pub-openblas-ffi | dgesvd | 256 | 1 | 70.8 ms | 69.9 ms | 70.3 ms - 71.1 ms | 1.2% | 14 × 1 |
| ndarray | dgesvd | 256 | 1 | 70.8 ms | 70.5 ms | 70.6 ms - 71.2 ms | 0.7% | 14 × 1 |
| numpy | dgesvd | 256 | 1 | 61.0 ms | 60.5 ms | 60.7 ms - 61.8 ms | 1.8% | 16 × 1 |
| ours-ffi | dgesvd | 512 | 1 | 634 ms | 633 ms | 634 ms - 635 ms | 0.3% | 5 × 1 |
| ours-api-native | dgesvd | 512 | 1 | 638 ms | 635 ms | 636 ms - 639 ms | 0.6% | 5 × 1 |
| ours-api-copy | dgesvd | 512 | 1 | 639 ms | 636 ms | 637 ms - 639 ms | 0.3% | 5 × 1 |
| pub-openblas-ffi | dgesvd | 512 | 1 | 607 ms | 606 ms | 606 ms - 608 ms | 0.3% | 5 × 1 |
| ndarray | dgesvd | 512 | 1 | 610 ms | 609 ms | 609 ms - 612 ms | 0.4% | 5 × 1 |
| numpy | dgesvd | 512 | 1 | 621 ms | 620 ms | 621 ms - 622 ms | 0.2% | 5 × 1 |
| ours-ffi | dgesvd | 256 | 8 | 71.6 ms | 71.1 ms | 71.4 ms - 72.2 ms | 1.1% | 14 × 1 |
| ours-api-native | dgesvd | 256 | 8 | 72.2 ms | 71.5 ms | 71.7 ms - 72.6 ms | 1.2% | 14 × 1 |
| ours-api-copy | dgesvd | 256 | 8 | 72.0 ms | 71.1 ms | 71.8 ms - 72.4 ms | 0.8% | 14 × 1 |
| pub-openblas-ffi | dgesvd | 256 | 8 | 71.7 ms | 70.9 ms | 71.6 ms - 72.5 ms | 1.3% | 14 × 1 |
| ndarray | dgesvd | 256 | 8 | 59.4 ms | 57.7 ms | 58.6 ms - 59.9 ms | 2.1% | 17 × 1 |
| numpy | dgesvd | 256 | 8 | 67.5 ms | 65.9 ms | 66.6 ms - 67.8 ms | 1.8% | 15 × 1 |
| ours-ffi | dgesvd | 512 | 8 | 621 ms | 610 ms | 613 ms - 630 ms | 2.6% | 5 × 1 |
| ours-api-native | dgesvd | 512 | 8 | 618 ms | 609 ms | 617 ms - 619 ms | 0.4% | 5 × 1 |
| ours-api-copy | dgesvd | 512 | 8 | 640 ms | 627 ms | 627 ms - 644 ms | 2.5% | 5 × 1 |
| pub-openblas-ffi | dgesvd | 512 | 8 | 633 ms | 611 ms | 632 ms - 636 ms | 0.8% | 5 × 1 |
| ndarray | dgesvd | 512 | 8 | 622 ms | 603 ms | 616 ms - 629 ms | 2.0% | 5 × 1 |
| numpy | dgesvd | 512 | 8 | 619 ms | 607 ms | 610 ms - 625 ms | 2.5% | 5 × 1 |
| ours-ffi | dsyevd | 32 | 1 | 103 µs | 102 µs | 102 µs - 103 µs | 0.9% | 200 × 5 |
| ours-api-native | dsyevd | 32 | 1 | 104 µs | 103 µs | 104 µs - 105 µs | 0.9% | 200 × 5 |
| ours-api-copy | dsyevd | 32 | 1 | 105 µs | 104 µs | 104 µs - 105 µs | 0.8% | 200 × 5 |
| pub-openblas-ffi | dsyevd | 32 | 1 | 104 µs | 102 µs | 103 µs - 104 µs | 0.9% | 200 × 5 |
| ndarray | dsyevd | 32 | 1 | 108 µs | 107 µs | 108 µs - 109 µs | 1.0% | 200 × 5 |
| numpy | dsyevd | 32 | 1 | 110 µs | 109 µs | 110 µs - 111 µs | 1.0% | 200 × 5 |
| ours-ffi | dsyevd | 256 | 1 | 6.77 ms | 6.64 ms | 6.71 ms - 6.87 ms | 2.4% | 146 × 1 |
| ours-api-native | dsyevd | 256 | 1 | 7.68 ms | 7.03 ms | 7.37 ms - 8.13 ms | 9.9% | 126 × 1 |
| ours-api-copy | dsyevd | 256 | 1 | 7.59 ms | 7.08 ms | 7.33 ms - 8.06 ms | 9.7% | 133 × 1 |
| pub-openblas-ffi | dsyevd | 256 | 1 | 6.78 ms | 6.61 ms | 6.71 ms - 6.91 ms | 2.9% | 144 × 1 |
| ndarray | dsyevd | 256 | 1 | 6.97 ms | 6.75 ms | 6.90 ms - 7.10 ms | 3.0% | 139 × 1 |
| numpy | dsyevd | 256 | 1 | 6.94 ms | 6.77 ms | 6.86 ms - 7.39 ms | 7.7% | 142 × 1 |
| ours-ffi | dsyevd | 512 | 1 | 36.0 ms | 35.1 ms | 35.6 ms - 36.3 ms | 1.8% | 28 × 1 |
| ours-api-native | dsyevd | 512 | 1 | 37.0 ms | 36.1 ms | 36.6 ms - 37.3 ms | 1.8% | 27 × 1 |
| ours-api-copy | dsyevd | 512 | 1 | 37.2 ms | 36.7 ms | 37.0 ms - 37.7 ms | 1.9% | 27 × 1 |
| pub-openblas-ffi | dsyevd | 512 | 1 | 37.0 ms | 36.0 ms | 36.6 ms - 37.7 ms | 3.0% | 27 × 1 |
| ndarray | dsyevd | 512 | 1 | 37.4 ms | 36.7 ms | 37.3 ms - 37.9 ms | 1.6% | 27 × 1 |
| numpy | dsyevd | 512 | 1 | 38.1 ms | 37.0 ms | 37.7 ms - 38.3 ms | 1.5% | 27 × 1 |
| ours-ffi | dsyevd | 32 | 8 | 93.0 µs | 92.0 µs | 92.6 µs - 93.7 µs | 1.2% | 200 × 6 |
| ours-api-native | dsyevd | 32 | 8 | 94.8 µs | 93.6 µs | 94.4 µs - 95.9 µs | 1.7% | 200 × 6 |
| ours-api-copy | dsyevd | 32 | 8 | 98.7 µs | 97.2 µs | 98.2 µs - 99.6 µs | 1.4% | 200 × 5 |
| pub-openblas-ffi | dsyevd | 32 | 8 | 98.1 µs | 96.4 µs | 97.6 µs - 99.0 µs | 1.5% | 200 × 6 |
| ndarray | dsyevd | 32 | 8 | 103 µs | 101 µs | 102 µs - 103 µs | 1.1% | 200 × 5 |
| numpy | dsyevd | 32 | 8 | 112 µs | 111 µs | 112 µs - 114 µs | 1.8% | 200 × 5 |
| ours-ffi | dsyevd | 256 | 8 | 4.75 ms | 4.67 ms | 4.73 ms - 4.80 ms | 1.5% | 200 × 1 |
| ours-api-native | dsyevd | 256 | 8 | 5.34 ms | 5.01 ms | 5.18 ms - 5.60 ms | 8.0% | 185 × 1 |
| ours-api-copy | dsyevd | 256 | 8 | 5.39 ms | 4.97 ms | 5.19 ms - 5.69 ms | 9.2% | 182 × 1 |
| pub-openblas-ffi | dsyevd | 256 | 8 | 5.01 ms | 4.95 ms | 4.99 ms - 5.05 ms | 1.2% | 200 × 1 |
| ndarray | dsyevd | 256 | 8 | 5.07 ms | 4.99 ms | 5.04 ms - 5.13 ms | 1.7% | 198 × 1 |
| numpy | dsyevd | 256 | 8 | 4.94 ms | 4.84 ms | 4.90 ms - 5.07 ms | 3.3% | 198 × 1 |
| ours-ffi | dsyevd | 512 | 8 | 18.7 ms | 18.0 ms | 18.5 ms - 19.0 ms | 2.7% | 53 × 1 |
| ours-api-native | dsyevd | 512 | 8 | 20.0 ms | 19.0 ms | 19.5 ms - 20.3 ms | 4.0% | 50 × 1 |
| ours-api-copy | dsyevd | 512 | 8 | 20.4 ms | 19.2 ms | 19.8 ms - 20.7 ms | 4.5% | 50 × 1 |
| pub-openblas-ffi | dsyevd | 512 | 8 | 21.4 ms | 20.6 ms | 21.1 ms - 21.7 ms | 2.4% | 46 × 1 |
| ndarray | dsyevd | 512 | 8 | 21.4 ms | 20.7 ms | 21.1 ms - 21.9 ms | 3.7% | 46 × 1 |
| numpy | dsyevd | 512 | 8 | 20.0 ms | 19.3 ms | 19.7 ms - 20.4 ms | 3.6% | 48 × 1 |

</details>

<!-- END GENERATED -->
