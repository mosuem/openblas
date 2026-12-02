// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'bindings/cblas_bindings.g.dart' as cblas;
import 'complex.dart';
import 'matrix.dart';
import 'native_bridge.dart';

int _binaryVectorCount({
  required int scalarLenX,
  required int scalarLenY,
  required int incX,
  required int incY,
  required int scalarsPerElem,
}) {
  if (incX == 0) {
    throw ArgumentError.value(incX, 'incX', 'Must not be zero.');
  }
  if (incY == 0) {
    throw ArgumentError.value(incY, 'incY', 'Must not be zero.');
  }
  if (scalarsPerElem == 2 && scalarLenX.isOdd) {
    throw ArgumentError.value(
      scalarLenX,
      'x',
      'Complex vector buffer length must be even.',
    );
  }
  if (scalarsPerElem == 2 && scalarLenY.isOdd) {
    throw ArgumentError.value(
      scalarLenY,
      'y',
      'Complex vector buffer length must be even.',
    );
  }
  final elemX = scalarLenX ~/ scalarsPerElem;
  final elemY = scalarLenY ~/ scalarsPerElem;
  final nX = elemX == 0 ? 0 : (elemX - 1) ~/ incX.abs() + 1;
  final nY = elemY == 0 ? 0 : (elemY - 1) ~/ incY.abs() + 1;
  if (nX != nY) {
    throw ArgumentError(
      'Vector logical lengths must match (x=$nX elements, y=$nY elements).',
    );
  }
  return nX;
}

int _unaryVectorCount({
  required int scalarLen,
  required int incX,
  required int scalarsPerElem,
}) {
  if (incX <= 0) {
    throw ArgumentError.value(incX, 'incX', 'Must be positive.');
  }
  if (scalarsPerElem == 2 && scalarLen.isOdd) {
    throw ArgumentError.value(
      scalarLen,
      'x',
      'Complex vector buffer length must be even.',
    );
  }
  final elemCount = scalarLen ~/ scalarsPerElem;
  return elemCount == 0 ? 0 : (elemCount - 1) ~/ incX + 1;
}

void _validateMatrixVector(
  String argName,
  int scalarLen,
  int expectedElems,
  int inc,
  int scalarsPerElem,
) {
  if (inc == 0) {
    throw ArgumentError.value(inc, 'inc', 'Must not be zero.');
  }
  if (scalarsPerElem == 2 && scalarLen.isOdd) {
    throw ArgumentError.value(
      scalarLen,
      argName,
      'Complex vector buffer length must be even.',
    );
  }
  final minElems = 1 + (expectedElems - 1) * inc.abs();
  final actualElems = scalarLen ~/ scalarsPerElem;
  if (actualElems < minElems) {
    throw ArgumentError.value(
      actualElems,
      argName,
      'Expected at least $minElems elements for stride $inc, got $actualElems.',
    );
  }
}

void _validateSquare(String name, int rows, int cols) {
  if (rows != cols) {
    throw ArgumentError('$name must be square, got ${rows}x$cols.');
  }
}

// ===========================================================================
// BLAS Level 1
// ===========================================================================

/// Double-precision dot product `x^T * y`.
double dot(Float64List x, Float64List y, {int incX = 1, int incY = 1}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return 0.0;
  }
  return using((arena) {
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, y);
    return cblas.cblas_ddot(n, xPtr, incX, yPtr, incY);
  });
}

/// Single-precision dot product `x^T * y`.
double dotF32(Float32List x, Float32List y, {int incX = 1, int incY = 1}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return 0.0;
  }
  return using((arena) {
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, y);
    return cblas.cblas_sdot(n, xPtr, incX, yPtr, incY);
  });
}

/// Unconjugated single-precision complex dot product `x^T * y`.
Complex64 dotuC64(Float32List x, Float32List y, {int incX = 1, int incY = 1}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return const Complex64(0.0, 0.0);
  }
  return using((arena) {
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, y);
    final outPtr = arena<cblas.openblas_complex_float>();
    cblas.cblas_cdotu_sub(
      n,
      xPtr.cast<ffi.Void>(),
      incX,
      yPtr.cast<ffi.Void>(),
      incY,
      outPtr.cast<ffi.Void>(),
    );
    return Complex64(outPtr.ref.real, outPtr.ref.imag);
  });
}

/// Conjugated single-precision complex dot product `x^H * y`.
Complex64 dotcC64(Float32List x, Float32List y, {int incX = 1, int incY = 1}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return const Complex64(0.0, 0.0);
  }
  return using((arena) {
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, y);
    final outPtr = arena<cblas.openblas_complex_float>();
    cblas.cblas_cdotc_sub(
      n,
      xPtr.cast<ffi.Void>(),
      incX,
      yPtr.cast<ffi.Void>(),
      incY,
      outPtr.cast<ffi.Void>(),
    );
    return Complex64(outPtr.ref.real, outPtr.ref.imag);
  });
}

/// Unconjugated double-precision complex dot product `x^T * y`.
Complex128 dotuC128(
  Float64List x,
  Float64List y, {
  int incX = 1,
  int incY = 1,
}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return const Complex128(0.0, 0.0);
  }
  return using((arena) {
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, y);
    final outPtr = arena<cblas.openblas_complex_double>();
    cblas.cblas_zdotu_sub(
      n,
      xPtr.cast<ffi.Void>(),
      incX,
      yPtr.cast<ffi.Void>(),
      incY,
      outPtr.cast<ffi.Void>(),
    );
    return Complex128(outPtr.ref.real, outPtr.ref.imag);
  });
}

/// Conjugated double-precision complex dot product `x^H * y`.
Complex128 dotcC128(
  Float64List x,
  Float64List y, {
  int incX = 1,
  int incY = 1,
}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return const Complex128(0.0, 0.0);
  }
  return using((arena) {
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, y);
    final outPtr = arena<cblas.openblas_complex_double>();
    cblas.cblas_zdotc_sub(
      n,
      xPtr.cast<ffi.Void>(),
      incX,
      yPtr.cast<ffi.Void>(),
      incY,
      outPtr.cast<ffi.Void>(),
    );
    return Complex128(outPtr.ref.real, outPtr.ref.imag);
  });
}

/// Double-precision Euclidean (L2) norm `||x||_2`.
double nrm2(Float64List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return 0.0;
  }
  return using((arena) => cblas.cblas_dnrm2(n, allocF64(arena, x), incX));
}

/// Single-precision Euclidean (L2) norm `||x||_2`.
double nrm2F32(Float32List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return 0.0;
  }
  return using((arena) => cblas.cblas_snrm2(n, allocF32(arena, x), incX));
}

/// Single-precision complex Euclidean norm `||x||_2`.
double nrm2C64(Float32List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return 0.0;
  }
  return using(
    (arena) => cblas.cblas_scnrm2(n, allocF32(arena, x).cast<ffi.Void>(), incX),
  );
}

/// Double-precision complex Euclidean norm `||x||_2`.
double nrm2C128(Float64List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return 0.0;
  }
  return using(
    (arena) => cblas.cblas_dznrm2(n, allocF64(arena, x).cast<ffi.Void>(), incX),
  );
}

/// Double-precision sum of absolute values `||x||_1`.
double asum(Float64List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return 0.0;
  }
  return using((arena) => cblas.cblas_dasum(n, allocF64(arena, x), incX));
}

/// Single-precision sum of absolute values `||x||_1`.
double asumF32(Float32List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return 0.0;
  }
  return using((arena) => cblas.cblas_sasum(n, allocF32(arena, x), incX));
}

/// Single-precision complex L1 norm `sum(|Re(x_i)| + |Im(x_i)|)`.
double asumC64(Float32List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return 0.0;
  }
  return using(
    (arena) => cblas.cblas_scasum(n, allocF32(arena, x).cast<ffi.Void>(), incX),
  );
}

/// Double-precision complex L1 norm `sum(|Re(x_i)| + |Im(x_i)|)`.
double asumC128(Float64List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return 0.0;
  }
  return using(
    (arena) => cblas.cblas_dzasum(n, allocF64(arena, x).cast<ffi.Void>(), incX),
  );
}

/// Zero-based index of the element with maximum absolute value in [x].
int iamax(Float64List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return 0;
  }
  return using((arena) => cblas.cblas_idamax(n, allocF64(arena, x), incX));
}

/// Single-precision zero-based index of the element with maximum magnitude.
int iamaxF32(Float32List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return 0;
  }
  return using((arena) => cblas.cblas_isamax(n, allocF32(arena, x), incX));
}

/// Single-precision complex 0-based index maximizing `|Re| + |Im|`.
int iamaxC64(Float32List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return 0;
  }
  return using(
    (arena) => cblas.cblas_icamax(n, allocF32(arena, x).cast<ffi.Void>(), incX),
  );
}

/// Double-precision complex 0-based index maximizing `|Re| + |Im|`.
int iamaxC128(Float64List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return 0;
  }
  return using(
    (arena) => cblas.cblas_izamax(n, allocF64(arena, x).cast<ffi.Void>(), incX),
  );
}

/// Performs in-place vector update `y = alpha * x + y`.
void axpy(
  double alpha,
  Float64List x,
  Float64List y, {
  int incX = 1,
  int incY = 1,
}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, y);
    cblas.cblas_daxpy(n, alpha, xPtr, incX, yPtr, incY);
    y.setRange(0, y.length, yPtr.asTypedList(y.length));
  });
}

/// Single-precision in-place vector update `y = alpha * x + y`.
void axpyF32(
  double alpha,
  Float32List x,
  Float32List y, {
  int incX = 1,
  int incY = 1,
}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, y);
    cblas.cblas_saxpy(n, alpha, xPtr, incX, yPtr, incY);
    y.setRange(0, y.length, yPtr.asTypedList(y.length));
  });
}

/// Single-precision complex in-place update `y = alpha * x + y`.
void axpyC64(
  Complex64 alpha,
  Float32List x,
  Float32List y, {
  int incX = 1,
  int incY = 1,
}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, y);
    final aPtr = allocScalarC64(arena, alpha);
    cblas.cblas_caxpy(
      n,
      aPtr.cast<ffi.Void>(),
      xPtr.cast<ffi.Void>(),
      incX,
      yPtr.cast<ffi.Void>(),
      incY,
    );
    y.setRange(0, y.length, yPtr.asTypedList(y.length));
  });
}

/// Double-precision complex in-place update `y = alpha * x + y`.
void axpyC128(
  Complex128 alpha,
  Float64List x,
  Float64List y, {
  int incX = 1,
  int incY = 1,
}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, y);
    final aPtr = allocScalarC128(arena, alpha);
    cblas.cblas_zaxpy(
      n,
      aPtr.cast<ffi.Void>(),
      xPtr.cast<ffi.Void>(),
      incX,
      yPtr.cast<ffi.Void>(),
      incY,
    );
    y.setRange(0, y.length, yPtr.asTypedList(y.length));
  });
}

/// Scales vector [x] in-place: `x = alpha * x`.
void scal(double alpha, Float64List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF64(arena, x);
    cblas.cblas_dscal(n, alpha, xPtr, incX);
    x.setRange(0, x.length, xPtr.asTypedList(x.length));
  });
}

/// Single-precision in-place scaling `x = alpha * x`.
void scalF32(double alpha, Float32List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF32(arena, x);
    cblas.cblas_sscal(n, alpha, xPtr, incX);
    x.setRange(0, x.length, xPtr.asTypedList(x.length));
  });
}

/// Single-precision complex in-place scaling `x = alpha * x`.
void scalC64(Complex64 alpha, Float32List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF32(arena, x);
    final aPtr = allocScalarC64(arena, alpha);
    cblas.cblas_cscal(n, aPtr.cast<ffi.Void>(), xPtr.cast<ffi.Void>(), incX);
    x.setRange(0, x.length, xPtr.asTypedList(x.length));
  });
}

/// Double-precision complex in-place scaling `x = alpha * x`.
void scalC128(Complex128 alpha, Float64List x, {int incX = 1}) {
  final n = _unaryVectorCount(
    scalarLen: x.length,
    incX: incX,
    scalarsPerElem: 2,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF64(arena, x);
    final aPtr = allocScalarC128(arena, alpha);
    cblas.cblas_zscal(n, aPtr.cast<ffi.Void>(), xPtr.cast<ffi.Void>(), incX);
    x.setRange(0, x.length, xPtr.asTypedList(x.length));
  });
}

/// Copies vector [src] into [dst] honoring strides [incSrc] and [incDst].
void copyVector(
  Float64List src,
  Float64List dst, {
  int incSrc = 1,
  int incDst = 1,
}) {
  final n = _binaryVectorCount(
    scalarLenX: src.length,
    scalarLenY: dst.length,
    incX: incSrc,
    incY: incDst,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF64(arena, src);
    final yPtr = allocF64(arena, dst);
    cblas.cblas_dcopy(n, xPtr, incSrc, yPtr, incDst);
    dst.setRange(0, dst.length, yPtr.asTypedList(dst.length));
  });
}

/// Single-precision vector copy from [src] to [dst].
void copyVectorF32(
  Float32List src,
  Float32List dst, {
  int incSrc = 1,
  int incDst = 1,
}) {
  final n = _binaryVectorCount(
    scalarLenX: src.length,
    scalarLenY: dst.length,
    incX: incSrc,
    incY: incDst,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF32(arena, src);
    final yPtr = allocF32(arena, dst);
    cblas.cblas_scopy(n, xPtr, incSrc, yPtr, incDst);
    dst.setRange(0, dst.length, yPtr.asTypedList(dst.length));
  });
}

/// Swaps elements of vectors [x] and [y] in-place.
void swapVector(Float64List x, Float64List y, {int incX = 1, int incY = 1}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, y);
    cblas.cblas_dswap(n, xPtr, incX, yPtr, incY);
    x.setRange(0, x.length, xPtr.asTypedList(x.length));
    y.setRange(0, y.length, yPtr.asTypedList(y.length));
  });
}

/// Single-precision vector swap between [x] and [y].
void swapVectorF32(Float32List x, Float32List y, {int incX = 1, int incY = 1}) {
  final n = _binaryVectorCount(
    scalarLenX: x.length,
    scalarLenY: y.length,
    incX: incX,
    incY: incY,
    scalarsPerElem: 1,
  );
  if (n == 0) {
    return;
  }
  using((arena) {
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, y);
    cblas.cblas_sswap(n, xPtr, incX, yPtr, incY);
    x.setRange(0, x.length, xPtr.asTypedList(x.length));
    y.setRange(0, y.length, yPtr.asTypedList(y.length));
  });
}

// ===========================================================================
// BLAS Level 2
// ===========================================================================

/// Double-precision matrix-vector multiply `y = alpha * op(a) * x + beta * y`.
Float64List gemv(
  Matrix a,
  Float64List x, {
  Transpose trans = Transpose.noTrans,
  double alpha = 1.0,
  double beta = 0.0,
  Float64List? y,
  int incX = 1,
  int incY = 1,
}) {
  a.ensureNotDisposed();
  final lenX = trans == Transpose.noTrans ? a.cols : a.rows;
  final lenY = trans == Transpose.noTrans ? a.rows : a.cols;
  _validateMatrixVector('x', x.length, lenX, incX, 1);
  if (incY == 0) {
    throw ArgumentError.value(incY, 'incY', 'Must not be zero.');
  }
  final out = y ?? Float64List(1 + (lenY - 1) * incY.abs());
  _validateMatrixVector('y', out.length, lenY, incY, 1);
  return using((arena) {
    final aView = borrowMatrixF64(arena, a);
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, out);
    cblas.cblas_dgemv(
      cblasOrder(aView.layout),
      cblasTranspose(trans),
      a.rows,
      a.cols,
      alpha,
      aView.ptr,
      aView.ld,
      xPtr,
      incX,
      beta,
      yPtr,
      incY,
    );
    keepAlive(a);
    out.setRange(0, out.length, yPtr.asTypedList(out.length));
    return out;
  });
}

/// Single-precision matrix-vector multiply `y = alpha * op(a) * x + beta * y`.
Float32List gemvF32(
  MatrixF32 a,
  Float32List x, {
  Transpose trans = Transpose.noTrans,
  double alpha = 1.0,
  double beta = 0.0,
  Float32List? y,
  int incX = 1,
  int incY = 1,
}) {
  a.ensureNotDisposed();
  final lenX = trans == Transpose.noTrans ? a.cols : a.rows;
  final lenY = trans == Transpose.noTrans ? a.rows : a.cols;
  _validateMatrixVector('x', x.length, lenX, incX, 1);
  if (incY == 0) {
    throw ArgumentError.value(incY, 'incY', 'Must not be zero.');
  }
  final out = y ?? Float32List(1 + (lenY - 1) * incY.abs());
  _validateMatrixVector('y', out.length, lenY, incY, 1);
  return using((arena) {
    final aView = borrowMatrixF32(arena, a);
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, out);
    cblas.cblas_sgemv(
      cblasOrder(aView.layout),
      cblasTranspose(trans),
      a.rows,
      a.cols,
      alpha,
      aView.ptr,
      aView.ld,
      xPtr,
      incX,
      beta,
      yPtr,
      incY,
    );
    keepAlive(a);
    out.setRange(0, out.length, yPtr.asTypedList(out.length));
    return out;
  });
}

/// Single-precision complex matrix-vector multiply
/// `y = alpha * op(a) * x + beta * y`.
Float32List gemvC64(
  MatrixC64 a,
  Float32List x, {
  Transpose trans = Transpose.noTrans,
  Complex64 alpha = const Complex64(1.0, 0.0),
  Complex64 beta = const Complex64(0.0, 0.0),
  Float32List? y,
  int incX = 1,
  int incY = 1,
}) {
  a.ensureNotDisposed();
  final lenX = trans == Transpose.noTrans ? a.cols : a.rows;
  final lenY = trans == Transpose.noTrans ? a.rows : a.cols;
  _validateMatrixVector('x', x.length, lenX, incX, 2);
  if (incY == 0) {
    throw ArgumentError.value(incY, 'incY', 'Must not be zero.');
  }
  final out = y ?? Float32List((1 + (lenY - 1) * incY.abs()) * 2);
  _validateMatrixVector('y', out.length, lenY, incY, 2);
  return using((arena) {
    final aView = borrowMatrixC64(arena, a);
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, out);
    cblas.cblas_cgemv(
      cblasOrder(aView.layout),
      cblasTranspose(trans),
      a.rows,
      a.cols,
      allocScalarC64(arena, alpha).cast<ffi.Void>(),
      aView.ptr.cast<ffi.Void>(),
      aView.ld,
      xPtr.cast<ffi.Void>(),
      incX,
      allocScalarC64(arena, beta).cast<ffi.Void>(),
      yPtr.cast<ffi.Void>(),
      incY,
    );
    keepAlive(a);
    out.setRange(0, out.length, yPtr.asTypedList(out.length));
    return out;
  });
}

/// Double-precision complex matrix-vector multiply
/// `y = alpha * op(a) * x + beta * y`.
Float64List gemvC128(
  MatrixC128 a,
  Float64List x, {
  Transpose trans = Transpose.noTrans,
  Complex128 alpha = const Complex128(1.0, 0.0),
  Complex128 beta = const Complex128(0.0, 0.0),
  Float64List? y,
  int incX = 1,
  int incY = 1,
}) {
  a.ensureNotDisposed();
  final lenX = trans == Transpose.noTrans ? a.cols : a.rows;
  final lenY = trans == Transpose.noTrans ? a.rows : a.cols;
  _validateMatrixVector('x', x.length, lenX, incX, 2);
  if (incY == 0) {
    throw ArgumentError.value(incY, 'incY', 'Must not be zero.');
  }
  final out = y ?? Float64List((1 + (lenY - 1) * incY.abs()) * 2);
  _validateMatrixVector('y', out.length, lenY, incY, 2);
  return using((arena) {
    final aView = borrowMatrixC128(arena, a);
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, out);
    cblas.cblas_zgemv(
      cblasOrder(aView.layout),
      cblasTranspose(trans),
      a.rows,
      a.cols,
      allocScalarC128(arena, alpha).cast<ffi.Void>(),
      aView.ptr.cast<ffi.Void>(),
      aView.ld,
      xPtr.cast<ffi.Void>(),
      incX,
      allocScalarC128(arena, beta).cast<ffi.Void>(),
      yPtr.cast<ffi.Void>(),
      incY,
    );
    keepAlive(a);
    out.setRange(0, out.length, yPtr.asTypedList(out.length));
    return out;
  });
}

/// In-place triangular matrix-vector product `x = op(a) * x`.
Float64List trmv(
  Matrix a,
  Float64List x, {
  Triangle triangle = Triangle.upper,
  Transpose trans = Transpose.noTrans,
  Diagonal diag = Diagonal.nonUnit,
  int incX = 1,
}) {
  a.ensureNotDisposed();
  _validateSquare('a', a.rows, a.cols);
  _validateMatrixVector('x', x.length, a.rows, incX, 1);
  return using((arena) {
    final aView = borrowMatrixF64(arena, a);
    final xPtr = allocF64(arena, x);
    cblas.cblas_dtrmv(
      cblasOrder(aView.layout),
      cblasUplo(triangle),
      cblasTranspose(trans),
      cblasDiag(diag),
      a.rows,
      aView.ptr,
      aView.ld,
      xPtr,
      incX,
    );
    keepAlive(a);
    x.setRange(0, x.length, xPtr.asTypedList(x.length));
    return x;
  });
}

/// In-place single-precision triangular matrix-vector product `x = op(a) * x`.
Float32List trmvF32(
  MatrixF32 a,
  Float32List x, {
  Triangle triangle = Triangle.upper,
  Transpose trans = Transpose.noTrans,
  Diagonal diag = Diagonal.nonUnit,
  int incX = 1,
}) {
  a.ensureNotDisposed();
  _validateSquare('a', a.rows, a.cols);
  _validateMatrixVector('x', x.length, a.rows, incX, 1);
  return using((arena) {
    final aView = borrowMatrixF32(arena, a);
    final xPtr = allocF32(arena, x);
    cblas.cblas_strmv(
      cblasOrder(aView.layout),
      cblasUplo(triangle),
      cblasTranspose(trans),
      cblasDiag(diag),
      a.rows,
      aView.ptr,
      aView.ld,
      xPtr,
      incX,
    );
    keepAlive(a);
    x.setRange(0, x.length, xPtr.asTypedList(x.length));
    return x;
  });
}

/// In-place triangular solve `op(a) * x_new = x_old`.
Float64List trsv(
  Matrix a,
  Float64List x, {
  Triangle triangle = Triangle.upper,
  Transpose trans = Transpose.noTrans,
  Diagonal diag = Diagonal.nonUnit,
  int incX = 1,
}) {
  a.ensureNotDisposed();
  _validateSquare('a', a.rows, a.cols);
  _validateMatrixVector('x', x.length, a.rows, incX, 1);
  return using((arena) {
    final aView = borrowMatrixF64(arena, a);
    final xPtr = allocF64(arena, x);
    cblas.cblas_dtrsv(
      cblasOrder(aView.layout),
      cblasUplo(triangle),
      cblasTranspose(trans),
      cblasDiag(diag),
      a.rows,
      aView.ptr,
      aView.ld,
      xPtr,
      incX,
    );
    keepAlive(a);
    x.setRange(0, x.length, xPtr.asTypedList(x.length));
    return x;
  });
}

/// In-place single-precision triangular solve `op(a) * x_new = x_old`.
Float32List trsvF32(
  MatrixF32 a,
  Float32List x, {
  Triangle triangle = Triangle.upper,
  Transpose trans = Transpose.noTrans,
  Diagonal diag = Diagonal.nonUnit,
  int incX = 1,
}) {
  a.ensureNotDisposed();
  _validateSquare('a', a.rows, a.cols);
  _validateMatrixVector('x', x.length, a.rows, incX, 1);
  return using((arena) {
    final aView = borrowMatrixF32(arena, a);
    final xPtr = allocF32(arena, x);
    cblas.cblas_strsv(
      cblasOrder(aView.layout),
      cblasUplo(triangle),
      cblasTranspose(trans),
      cblasDiag(diag),
      a.rows,
      aView.ptr,
      aView.ld,
      xPtr,
      incX,
    );
    keepAlive(a);
    x.setRange(0, x.length, xPtr.asTypedList(x.length));
    return x;
  });
}

/// In-place rank-1 update `a = alpha * x * y^T + a`.
void ger(
  Matrix a,
  Float64List x,
  Float64List y, {
  double alpha = 1.0,
  int incX = 1,
  int incY = 1,
}) {
  a.ensureNotDisposed();
  _validateMatrixVector('x', x.length, a.rows, incX, 1);
  _validateMatrixVector('y', y.length, a.cols, incY, 1);
  using((arena) {
    final aView = borrowMatrixF64(arena, a);
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, y);
    cblas.cblas_dger(
      cblasOrder(aView.layout),
      a.rows,
      a.cols,
      alpha,
      xPtr,
      incX,
      yPtr,
      incY,
      aView.ptr,
      aView.ld,
    );
    syncMatrixF64(a, aView);
  });
}

/// Single-precision in-place rank-1 update `a = alpha * x * y^T + a`.
void gerF32(
  MatrixF32 a,
  Float32List x,
  Float32List y, {
  double alpha = 1.0,
  int incX = 1,
  int incY = 1,
}) {
  a.ensureNotDisposed();
  _validateMatrixVector('x', x.length, a.rows, incX, 1);
  _validateMatrixVector('y', y.length, a.cols, incY, 1);
  using((arena) {
    final aView = borrowMatrixF32(arena, a);
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, y);
    cblas.cblas_sger(
      cblasOrder(aView.layout),
      a.rows,
      a.cols,
      alpha,
      xPtr,
      incX,
      yPtr,
      incY,
      aView.ptr,
      aView.ld,
    );
    syncMatrixF32(a, aView);
  });
}

/// Double-precision symmetric matrix-vector product `y = alpha * a * x + beta * y`.
Float64List symv(
  Matrix a,
  Float64List x, {
  Triangle triangle = Triangle.upper,
  double alpha = 1.0,
  double beta = 0.0,
  Float64List? y,
  int incX = 1,
  int incY = 1,
}) {
  a.ensureNotDisposed();
  _validateSquare('a', a.rows, a.cols);
  _validateMatrixVector('x', x.length, a.rows, incX, 1);
  if (incY == 0) {
    throw ArgumentError.value(incY, 'incY', 'Must not be zero.');
  }
  final out = y ?? Float64List(1 + (a.rows - 1) * incY.abs());
  _validateMatrixVector('y', out.length, a.rows, incY, 1);
  return using((arena) {
    final aView = borrowMatrixF64(arena, a);
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, out);
    cblas.cblas_dsymv(
      cblasOrder(aView.layout),
      cblasUplo(triangle),
      a.rows,
      alpha,
      aView.ptr,
      aView.ld,
      xPtr,
      incX,
      beta,
      yPtr,
      incY,
    );
    keepAlive(a);
    out.setRange(0, out.length, yPtr.asTypedList(out.length));
    return out;
  });
}

/// Single-precision symmetric matrix-vector product.
Float32List symvF32(
  MatrixF32 a,
  Float32List x, {
  Triangle triangle = Triangle.upper,
  double alpha = 1.0,
  double beta = 0.0,
  Float32List? y,
  int incX = 1,
  int incY = 1,
}) {
  a.ensureNotDisposed();
  _validateSquare('a', a.rows, a.cols);
  _validateMatrixVector('x', x.length, a.rows, incX, 1);
  if (incY == 0) {
    throw ArgumentError.value(incY, 'incY', 'Must not be zero.');
  }
  final out = y ?? Float32List(1 + (a.rows - 1) * incY.abs());
  _validateMatrixVector('y', out.length, a.rows, incY, 1);
  return using((arena) {
    final aView = borrowMatrixF32(arena, a);
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, out);
    cblas.cblas_ssymv(
      cblasOrder(aView.layout),
      cblasUplo(triangle),
      a.rows,
      alpha,
      aView.ptr,
      aView.ld,
      xPtr,
      incX,
      beta,
      yPtr,
      incY,
    );
    keepAlive(a);
    out.setRange(0, out.length, yPtr.asTypedList(out.length));
    return out;
  });
}

/// Double-precision complex Hermitian matrix-vector product
/// `y = alpha * a * x + beta * y`.
Float64List hemv(
  MatrixC128 a,
  Float64List x, {
  Triangle triangle = Triangle.upper,
  Complex128 alpha = const Complex128(1.0, 0.0),
  Complex128 beta = const Complex128(0.0, 0.0),
  Float64List? y,
  int incX = 1,
  int incY = 1,
}) {
  a.ensureNotDisposed();
  _validateSquare('a', a.rows, a.cols);
  _validateMatrixVector('x', x.length, a.rows, incX, 2);
  if (incY == 0) {
    throw ArgumentError.value(incY, 'incY', 'Must not be zero.');
  }
  final out = y ?? Float64List((1 + (a.rows - 1) * incY.abs()) * 2);
  _validateMatrixVector('y', out.length, a.rows, incY, 2);
  return using((arena) {
    final aView = borrowMatrixC128(arena, a);
    final xPtr = allocF64(arena, x);
    final yPtr = allocF64(arena, out);
    cblas.cblas_zhemv(
      cblasOrder(aView.layout),
      cblasUplo(triangle),
      a.rows,
      allocScalarC128(arena, alpha).cast<ffi.Void>(),
      aView.ptr.cast<ffi.Void>(),
      aView.ld,
      xPtr.cast<ffi.Void>(),
      incX,
      allocScalarC128(arena, beta).cast<ffi.Void>(),
      yPtr.cast<ffi.Void>(),
      incY,
    );
    keepAlive(a);
    out.setRange(0, out.length, yPtr.asTypedList(out.length));
    return out;
  });
}

/// Single-precision complex Hermitian matrix-vector product.
Float32List hemvC64(
  MatrixC64 a,
  Float32List x, {
  Triangle triangle = Triangle.upper,
  Complex64 alpha = const Complex64(1.0, 0.0),
  Complex64 beta = const Complex64(0.0, 0.0),
  Float32List? y,
  int incX = 1,
  int incY = 1,
}) {
  a.ensureNotDisposed();
  _validateSquare('a', a.rows, a.cols);
  _validateMatrixVector('x', x.length, a.rows, incX, 2);
  if (incY == 0) {
    throw ArgumentError.value(incY, 'incY', 'Must not be zero.');
  }
  final out = y ?? Float32List((1 + (a.rows - 1) * incY.abs()) * 2);
  _validateMatrixVector('y', out.length, a.rows, incY, 2);
  return using((arena) {
    final aView = borrowMatrixC64(arena, a);
    final xPtr = allocF32(arena, x);
    final yPtr = allocF32(arena, out);
    cblas.cblas_chemv(
      cblasOrder(aView.layout),
      cblasUplo(triangle),
      a.rows,
      allocScalarC64(arena, alpha).cast<ffi.Void>(),
      aView.ptr.cast<ffi.Void>(),
      aView.ld,
      xPtr.cast<ffi.Void>(),
      incX,
      allocScalarC64(arena, beta).cast<ffi.Void>(),
      yPtr.cast<ffi.Void>(),
      incY,
    );
    keepAlive(a);
    out.setRange(0, out.length, yPtr.asTypedList(out.length));
    return out;
  });
}

// ===========================================================================
// BLAS Level 3
// ===========================================================================

({int m, int n, int k}) _validateGemmDims(
  int aRows,
  int aCols,
  int bRows,
  int bCols,
  Transpose transA,
  Transpose transB,
  int? cRows,
  int? cCols,
) {
  final m = transA == Transpose.noTrans ? aRows : aCols;
  final kA = transA == Transpose.noTrans ? aCols : aRows;
  final kB = transB == Transpose.noTrans ? bRows : bCols;
  final n = transB == Transpose.noTrans ? bCols : bRows;
  if (kA != kB) {
    throw ArgumentError(
      'Inner gemm dimensions do not match: op(A) is ${m}x$kA, '
      'op(B) is ${kB}x$n.',
    );
  }
  if (cRows != null && cCols != null && (cRows != m || cCols != n)) {
    throw ArgumentError(
      'Output matrix c must have shape ${m}x$n, got ${cRows}x$cCols.',
    );
  }
  return (m: m, n: n, k: kA);
}

/// Double-precision matrix-matrix product
/// `c = alpha * op(a) * op(b) + beta * c`.
Matrix gemm(
  Matrix a,
  Matrix b, {
  Transpose transA = Transpose.noTrans,
  Transpose transB = Transpose.noTrans,
  double alpha = 1.0,
  double beta = 0.0,
  Matrix? c,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  c?.ensureNotDisposed();
  final dims = _validateGemmDims(
    a.rows,
    a.cols,
    b.rows,
    b.cols,
    transA,
    transB,
    c?.rows,
    c?.cols,
  );
  final out = c ?? Matrix.zeros(dims.m, dims.n, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixF64(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixF64(arena, b, targetLayout: orderLayout);
    final cView = borrowMatrixF64(arena, out, targetLayout: orderLayout);
    cblas.cblas_dgemm(
      cblasOrder(orderLayout),
      cblasTranspose(transA),
      cblasTranspose(transB),
      dims.m,
      dims.n,
      dims.k,
      alpha,
      aView.ptr,
      aView.ld,
      bView.ptr,
      bView.ld,
      beta,
      cView.ptr,
      cView.ld,
    );
    keepAlive(a);
    keepAlive(b);
    syncMatrixF64(out, cView);
    return out;
  });
}

/// Single-precision matrix-matrix product
/// `c = alpha * op(a) * op(b) + beta * c`.
MatrixF32 gemmF32(
  MatrixF32 a,
  MatrixF32 b, {
  Transpose transA = Transpose.noTrans,
  Transpose transB = Transpose.noTrans,
  double alpha = 1.0,
  double beta = 0.0,
  MatrixF32? c,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  c?.ensureNotDisposed();
  final dims = _validateGemmDims(
    a.rows,
    a.cols,
    b.rows,
    b.cols,
    transA,
    transB,
    c?.rows,
    c?.cols,
  );
  final out = c ?? MatrixF32.zeros(dims.m, dims.n, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixF32(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixF32(arena, b, targetLayout: orderLayout);
    final cView = borrowMatrixF32(arena, out, targetLayout: orderLayout);
    cblas.cblas_sgemm(
      cblasOrder(orderLayout),
      cblasTranspose(transA),
      cblasTranspose(transB),
      dims.m,
      dims.n,
      dims.k,
      alpha,
      aView.ptr,
      aView.ld,
      bView.ptr,
      bView.ld,
      beta,
      cView.ptr,
      cView.ld,
    );
    keepAlive(a);
    keepAlive(b);
    syncMatrixF32(out, cView);
    return out;
  });
}

/// Single-precision complex matrix-matrix product.
MatrixC64 gemmC64(
  MatrixC64 a,
  MatrixC64 b, {
  Transpose transA = Transpose.noTrans,
  Transpose transB = Transpose.noTrans,
  Complex64 alpha = const Complex64(1.0, 0.0),
  Complex64 beta = const Complex64(0.0, 0.0),
  MatrixC64? c,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  c?.ensureNotDisposed();
  final dims = _validateGemmDims(
    a.rows,
    a.cols,
    b.rows,
    b.cols,
    transA,
    transB,
    c?.rows,
    c?.cols,
  );
  final out = c ?? MatrixC64.zeros(dims.m, dims.n, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixC64(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixC64(arena, b, targetLayout: orderLayout);
    final cView = borrowMatrixC64(arena, out, targetLayout: orderLayout);
    cblas.cblas_cgemm(
      cblasOrder(orderLayout),
      cblasTranspose(transA),
      cblasTranspose(transB),
      dims.m,
      dims.n,
      dims.k,
      allocScalarC64(arena, alpha).cast<ffi.Void>(),
      aView.ptr.cast<ffi.Void>(),
      aView.ld,
      bView.ptr.cast<ffi.Void>(),
      bView.ld,
      allocScalarC64(arena, beta).cast<ffi.Void>(),
      cView.ptr.cast<ffi.Void>(),
      cView.ld,
    );
    keepAlive(a);
    keepAlive(b);
    syncMatrixC64(out, cView);
    return out;
  });
}

/// Double-precision complex matrix-matrix product.
MatrixC128 gemmC128(
  MatrixC128 a,
  MatrixC128 b, {
  Transpose transA = Transpose.noTrans,
  Transpose transB = Transpose.noTrans,
  Complex128 alpha = const Complex128(1.0, 0.0),
  Complex128 beta = const Complex128(0.0, 0.0),
  MatrixC128? c,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  c?.ensureNotDisposed();
  final dims = _validateGemmDims(
    a.rows,
    a.cols,
    b.rows,
    b.cols,
    transA,
    transB,
    c?.rows,
    c?.cols,
  );
  final out = c ?? MatrixC128.zeros(dims.m, dims.n, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixC128(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixC128(arena, b, targetLayout: orderLayout);
    final cView = borrowMatrixC128(arena, out, targetLayout: orderLayout);
    cblas.cblas_zgemm(
      cblasOrder(orderLayout),
      cblasTranspose(transA),
      cblasTranspose(transB),
      dims.m,
      dims.n,
      dims.k,
      allocScalarC128(arena, alpha).cast<ffi.Void>(),
      aView.ptr.cast<ffi.Void>(),
      aView.ld,
      bView.ptr.cast<ffi.Void>(),
      bView.ld,
      allocScalarC128(arena, beta).cast<ffi.Void>(),
      cView.ptr.cast<ffi.Void>(),
      cView.ld,
    );
    keepAlive(a);
    keepAlive(b);
    syncMatrixC128(out, cView);
    return out;
  });
}

void _validateSideSquare(
  String op,
  int aRows,
  int aCols,
  int bRows,
  int bCols,
  Side side,
) {
  _validateSquare('a', aRows, aCols);
  final expected = side == Side.left ? bRows : bCols;
  if (aRows != expected) {
    throw ArgumentError(
      '$op dimension mismatch: for $side with B(${bRows}x$bCols), '
      'A must be ${expected}x$expected, got ${aRows}x$aCols.',
    );
  }
}

/// In-place triangular matrix-matrix multiply `b = alpha * op(a) * b` (or
/// `b = alpha * b * op(a)` when [side] is [Side.right]).
Matrix trmm(
  Matrix a,
  Matrix b, {
  Side side = Side.left,
  Triangle triangle = Triangle.upper,
  Transpose transA = Transpose.noTrans,
  Diagonal diag = Diagonal.nonUnit,
  double alpha = 1.0,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _validateSideSquare('trmm', a.rows, a.cols, b.rows, b.cols, side);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixF64(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixF64(arena, b, targetLayout: orderLayout);
    cblas.cblas_dtrmm(
      cblasOrder(orderLayout),
      cblasSide(side),
      cblasUplo(triangle),
      cblasTranspose(transA),
      cblasDiag(diag),
      b.rows,
      b.cols,
      alpha,
      aView.ptr,
      aView.ld,
      bView.ptr,
      bView.ld,
    );
    keepAlive(a);
    syncMatrixF64(b, bView);
    return b;
  });
}

/// Single-precision in-place triangular matrix-matrix multiply.
MatrixF32 trmmF32(
  MatrixF32 a,
  MatrixF32 b, {
  Side side = Side.left,
  Triangle triangle = Triangle.upper,
  Transpose transA = Transpose.noTrans,
  Diagonal diag = Diagonal.nonUnit,
  double alpha = 1.0,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _validateSideSquare('trmmF32', a.rows, a.cols, b.rows, b.cols, side);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixF32(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixF32(arena, b, targetLayout: orderLayout);
    cblas.cblas_strmm(
      cblasOrder(orderLayout),
      cblasSide(side),
      cblasUplo(triangle),
      cblasTranspose(transA),
      cblasDiag(diag),
      b.rows,
      b.cols,
      alpha,
      aView.ptr,
      aView.ld,
      bView.ptr,
      bView.ld,
    );
    keepAlive(a);
    syncMatrixF32(b, bView);
    return b;
  });
}

/// In-place triangular matrix solve `op(a) * x = alpha * b` (or
/// `x * op(a) = alpha * b` when [side] is [Side.right]).
Matrix trsm(
  Matrix a,
  Matrix b, {
  Side side = Side.left,
  Triangle triangle = Triangle.upper,
  Transpose transA = Transpose.noTrans,
  Diagonal diag = Diagonal.nonUnit,
  double alpha = 1.0,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _validateSideSquare('trsm', a.rows, a.cols, b.rows, b.cols, side);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixF64(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixF64(arena, b, targetLayout: orderLayout);
    cblas.cblas_dtrsm(
      cblasOrder(orderLayout),
      cblasSide(side),
      cblasUplo(triangle),
      cblasTranspose(transA),
      cblasDiag(diag),
      b.rows,
      b.cols,
      alpha,
      aView.ptr,
      aView.ld,
      bView.ptr,
      bView.ld,
    );
    keepAlive(a);
    syncMatrixF64(b, bView);
    return b;
  });
}

/// Single-precision in-place triangular matrix solve.
MatrixF32 trsmF32(
  MatrixF32 a,
  MatrixF32 b, {
  Side side = Side.left,
  Triangle triangle = Triangle.upper,
  Transpose transA = Transpose.noTrans,
  Diagonal diag = Diagonal.nonUnit,
  double alpha = 1.0,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  _validateSideSquare('trsmF32', a.rows, a.cols, b.rows, b.cols, side);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixF32(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixF32(arena, b, targetLayout: orderLayout);
    cblas.cblas_strsm(
      cblasOrder(orderLayout),
      cblasSide(side),
      cblasUplo(triangle),
      cblasTranspose(transA),
      cblasDiag(diag),
      b.rows,
      b.cols,
      alpha,
      aView.ptr,
      aView.ld,
      bView.ptr,
      bView.ld,
    );
    keepAlive(a);
    syncMatrixF32(b, bView);
    return b;
  });
}

/// Symmetric rank-k update:
/// `c = alpha * a * a^T + beta * c` ([Transpose.noTrans]) or
/// `c = alpha * a^T * a + beta * c` ([Transpose.trans]).
Matrix syrk(
  Matrix a, {
  Triangle triangle = Triangle.lower,
  Transpose trans = Transpose.noTrans,
  double alpha = 1.0,
  double beta = 0.0,
  Matrix? c,
}) {
  a.ensureNotDisposed();
  c?.ensureNotDisposed();
  final n = trans == Transpose.noTrans ? a.rows : a.cols;
  final k = trans == Transpose.noTrans ? a.cols : a.rows;
  if (c != null && (c.rows != n || c.cols != n)) {
    throw ArgumentError('c must be ${n}x$n, got ${c.rows}x${c.cols}.');
  }
  final out = c ?? Matrix.zeros(n, n, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixF64(arena, a, targetLayout: orderLayout);
    final cView = borrowMatrixF64(arena, out, targetLayout: orderLayout);
    cblas.cblas_dsyrk(
      cblasOrder(orderLayout),
      cblasUplo(triangle),
      cblasTranspose(trans),
      n,
      k,
      alpha,
      aView.ptr,
      aView.ld,
      beta,
      cView.ptr,
      cView.ld,
    );
    keepAlive(a);
    syncMatrixF64(out, cView);
    return out;
  });
}

/// Single-precision symmetric rank-k update.
MatrixF32 syrkF32(
  MatrixF32 a, {
  Triangle triangle = Triangle.lower,
  Transpose trans = Transpose.noTrans,
  double alpha = 1.0,
  double beta = 0.0,
  MatrixF32? c,
}) {
  a.ensureNotDisposed();
  c?.ensureNotDisposed();
  final n = trans == Transpose.noTrans ? a.rows : a.cols;
  final k = trans == Transpose.noTrans ? a.cols : a.rows;
  if (c != null && (c.rows != n || c.cols != n)) {
    throw ArgumentError('c must be ${n}x$n, got ${c.rows}x${c.cols}.');
  }
  final out = c ?? MatrixF32.zeros(n, n, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixF32(arena, a, targetLayout: orderLayout);
    final cView = borrowMatrixF32(arena, out, targetLayout: orderLayout);
    cblas.cblas_ssyrk(
      cblasOrder(orderLayout),
      cblasUplo(triangle),
      cblasTranspose(trans),
      n,
      k,
      alpha,
      aView.ptr,
      aView.ld,
      beta,
      cView.ptr,
      cView.ld,
    );
    keepAlive(a);
    syncMatrixF32(out, cView);
    return out;
  });
}

/// Hermitian rank-k update (`c = alpha * a * a^H + beta * c` or
/// `alpha * a^H * a + beta * c`) with real scalars [alpha] and [beta].
MatrixC128 herk(
  MatrixC128 a, {
  Triangle triangle = Triangle.lower,
  Transpose trans = Transpose.noTrans,
  double alpha = 1.0,
  double beta = 0.0,
  MatrixC128? c,
}) {
  a.ensureNotDisposed();
  c?.ensureNotDisposed();
  if (trans == Transpose.trans) {
    throw ArgumentError.value(
      trans,
      'trans',
      'herk only supports Transpose.noTrans or Transpose.conjTrans.',
    );
  }
  final n = trans == Transpose.noTrans ? a.rows : a.cols;
  final k = trans == Transpose.noTrans ? a.cols : a.rows;
  if (c != null && (c.rows != n || c.cols != n)) {
    throw ArgumentError('c must be ${n}x$n, got ${c.rows}x${c.cols}.');
  }
  final out = c ?? MatrixC128.zeros(n, n, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixC128(arena, a, targetLayout: orderLayout);
    final cView = borrowMatrixC128(arena, out, targetLayout: orderLayout);
    cblas.cblas_zherk(
      cblasOrder(orderLayout),
      cblasUplo(triangle),
      cblasTranspose(trans),
      n,
      k,
      alpha,
      aView.ptr.cast<ffi.Void>(),
      aView.ld,
      beta,
      cView.ptr.cast<ffi.Void>(),
      cView.ld,
    );
    keepAlive(a);
    syncMatrixC128(out, cView);
    return out;
  });
}

/// Single-precision complex Hermitian rank-k update.
MatrixC64 herkC64(
  MatrixC64 a, {
  Triangle triangle = Triangle.lower,
  Transpose trans = Transpose.noTrans,
  double alpha = 1.0,
  double beta = 0.0,
  MatrixC64? c,
}) {
  a.ensureNotDisposed();
  c?.ensureNotDisposed();
  if (trans == Transpose.trans) {
    throw ArgumentError.value(
      trans,
      'trans',
      'herkC64 only supports Transpose.noTrans or Transpose.conjTrans.',
    );
  }
  final n = trans == Transpose.noTrans ? a.rows : a.cols;
  final k = trans == Transpose.noTrans ? a.cols : a.rows;
  if (c != null && (c.rows != n || c.cols != n)) {
    throw ArgumentError('c must be ${n}x$n, got ${c.rows}x${c.cols}.');
  }
  final out = c ?? MatrixC64.zeros(n, n, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixC64(arena, a, targetLayout: orderLayout);
    final cView = borrowMatrixC64(arena, out, targetLayout: orderLayout);
    cblas.cblas_cherk(
      cblasOrder(orderLayout),
      cblasUplo(triangle),
      cblasTranspose(trans),
      n,
      k,
      alpha,
      aView.ptr.cast<ffi.Void>(),
      aView.ld,
      beta,
      cView.ptr.cast<ffi.Void>(),
      cView.ld,
    );
    keepAlive(a);
    syncMatrixC64(out, cView);
    return out;
  });
}

/// Double-precision symmetric matrix-matrix product
/// `c = alpha * a * b + beta * c` (or `b * a` for [Side.right]).
Matrix symm(
  Matrix a,
  Matrix b, {
  Side side = Side.left,
  Triangle triangle = Triangle.upper,
  double alpha = 1.0,
  double beta = 0.0,
  Matrix? c,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  c?.ensureNotDisposed();
  _validateSideSquare('symm', a.rows, a.cols, b.rows, b.cols, side);
  if (c != null && (c.rows != b.rows || c.cols != b.cols)) {
    throw ArgumentError(
      'c must be ${b.rows}x${b.cols}, got ${c.rows}x${c.cols}.',
    );
  }
  final out = c ?? Matrix.zeros(b.rows, b.cols, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixF64(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixF64(arena, b, targetLayout: orderLayout);
    final cView = borrowMatrixF64(arena, out, targetLayout: orderLayout);
    cblas.cblas_dsymm(
      cblasOrder(orderLayout),
      cblasSide(side),
      cblasUplo(triangle),
      b.rows,
      b.cols,
      alpha,
      aView.ptr,
      aView.ld,
      bView.ptr,
      bView.ld,
      beta,
      cView.ptr,
      cView.ld,
    );
    keepAlive(a);
    keepAlive(b);
    syncMatrixF64(out, cView);
    return out;
  });
}

/// Single-precision symmetric matrix-matrix product.
MatrixF32 symmF32(
  MatrixF32 a,
  MatrixF32 b, {
  Side side = Side.left,
  Triangle triangle = Triangle.upper,
  double alpha = 1.0,
  double beta = 0.0,
  MatrixF32? c,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  c?.ensureNotDisposed();
  _validateSideSquare('symmF32', a.rows, a.cols, b.rows, b.cols, side);
  if (c != null && (c.rows != b.rows || c.cols != b.cols)) {
    throw ArgumentError(
      'c must be ${b.rows}x${b.cols}, got ${c.rows}x${c.cols}.',
    );
  }
  final out = c ?? MatrixF32.zeros(b.rows, b.cols, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixF32(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixF32(arena, b, targetLayout: orderLayout);
    final cView = borrowMatrixF32(arena, out, targetLayout: orderLayout);
    cblas.cblas_ssymm(
      cblasOrder(orderLayout),
      cblasSide(side),
      cblasUplo(triangle),
      b.rows,
      b.cols,
      alpha,
      aView.ptr,
      aView.ld,
      bView.ptr,
      bView.ld,
      beta,
      cView.ptr,
      cView.ld,
    );
    keepAlive(a);
    keepAlive(b);
    syncMatrixF32(out, cView);
    return out;
  });
}

/// Double-precision Hermitian matrix-matrix product
/// `c = alpha * a * b + beta * c` (or `b * a` for [Side.right]).
MatrixC128 hemm(
  MatrixC128 a,
  MatrixC128 b, {
  Side side = Side.left,
  Triangle triangle = Triangle.upper,
  Complex128 alpha = const Complex128(1.0, 0.0),
  Complex128 beta = const Complex128(0.0, 0.0),
  MatrixC128? c,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  c?.ensureNotDisposed();
  _validateSideSquare('hemm', a.rows, a.cols, b.rows, b.cols, side);
  if (c != null && (c.rows != b.rows || c.cols != b.cols)) {
    throw ArgumentError(
      'c must be ${b.rows}x${b.cols}, got ${c.rows}x${c.cols}.',
    );
  }
  final out = c ?? MatrixC128.zeros(b.rows, b.cols, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixC128(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixC128(arena, b, targetLayout: orderLayout);
    final cView = borrowMatrixC128(arena, out, targetLayout: orderLayout);
    cblas.cblas_zhemm(
      cblasOrder(orderLayout),
      cblasSide(side),
      cblasUplo(triangle),
      b.rows,
      b.cols,
      allocScalarC128(arena, alpha).cast<ffi.Void>(),
      aView.ptr.cast<ffi.Void>(),
      aView.ld,
      bView.ptr.cast<ffi.Void>(),
      bView.ld,
      allocScalarC128(arena, beta).cast<ffi.Void>(),
      cView.ptr.cast<ffi.Void>(),
      cView.ld,
    );
    keepAlive(a);
    keepAlive(b);
    syncMatrixC128(out, cView);
    return out;
  });
}

/// Single-precision Hermitian matrix-matrix product.
MatrixC64 hemmC64(
  MatrixC64 a,
  MatrixC64 b, {
  Side side = Side.left,
  Triangle triangle = Triangle.upper,
  Complex64 alpha = const Complex64(1.0, 0.0),
  Complex64 beta = const Complex64(0.0, 0.0),
  MatrixC64? c,
}) {
  a.ensureNotDisposed();
  b.ensureNotDisposed();
  c?.ensureNotDisposed();
  _validateSideSquare('hemmC64', a.rows, a.cols, b.rows, b.cols, side);
  if (c != null && (c.rows != b.rows || c.cols != b.cols)) {
    throw ArgumentError(
      'c must be ${b.rows}x${b.cols}, got ${c.rows}x${c.cols}.',
    );
  }
  final out = c ?? MatrixC64.zeros(b.rows, b.cols, layout: a.layout);
  final orderLayout = a.layout;
  return using((arena) {
    final aView = borrowMatrixC64(arena, a, targetLayout: orderLayout);
    final bView = borrowMatrixC64(arena, b, targetLayout: orderLayout);
    final cView = borrowMatrixC64(arena, out, targetLayout: orderLayout);
    cblas.cblas_chemm(
      cblasOrder(orderLayout),
      cblasSide(side),
      cblasUplo(triangle),
      b.rows,
      b.cols,
      allocScalarC64(arena, alpha).cast<ffi.Void>(),
      aView.ptr.cast<ffi.Void>(),
      aView.ld,
      bView.ptr.cast<ffi.Void>(),
      bView.ld,
      allocScalarC64(arena, beta).cast<ffi.Void>(),
      cView.ptr.cast<ffi.Void>(),
      cView.ld,
    );
    keepAlive(a);
    keepAlive(b);
    syncMatrixC64(out, cView);
    return out;
  });
}
