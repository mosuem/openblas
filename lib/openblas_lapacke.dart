// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

/// Idiomatic Dart linear algebra API powered by OpenBLAS (CBLAS) and LAPACKE.
library;

export 'src/blas.dart';
export 'src/complex.dart'
    show
        Complex128,
        Complex64,
        Diagonal,
        LapackException,
        MatrixLayout,
        Side,
        Transpose,
        Triangle;
export 'src/lapack.dart';
export 'src/matrix.dart'
    show Matrix, MatrixC128, MatrixC64, MatrixF32, MatrixF64;
export 'src/native_buffer.dart' show NativeBufferF32, NativeBufferF64;
export 'src/threading.dart' show getNumProcs, getNumThreads, setNumThreads;
