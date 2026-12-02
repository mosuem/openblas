// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'bindings/lapacke_bindings.g.dart' as lapacke;
import 'complex.dart';
import 'matrix.dart';

/// Minimum valid leading dimension for [rows] x [cols] in [layout].
int minLd(int rows, int cols, MatrixLayout layout) =>
    layout == MatrixLayout.rowMajor ? cols : rows;

int _majorCount(int rows, int cols, MatrixLayout layout) =>
    layout == MatrixLayout.rowMajor ? rows : cols;

/// Allocates and copies [data] into [arena].
ffi.Pointer<ffi.Double> allocF64(Arena arena, Float64List data) {
  final ptr = arena<ffi.Double>(data.length);
  ptr.asTypedList(data.length).setRange(0, data.length, data);
  return ptr;
}

/// Allocates and copies [data] into [arena].
ffi.Pointer<ffi.Float> allocF32(Arena arena, Float32List data) {
  final ptr = arena<ffi.Float>(data.length);
  ptr.asTypedList(data.length).setRange(0, data.length, data);
  return ptr;
}

/// Allocates a `c64` complex scalar in [arena].
ffi.Pointer<ffi.Float> allocScalarC64(Arena arena, Complex64 value) {
  final ptr = arena<ffi.Float>(2);
  ptr[0] = value.real;
  ptr[1] = value.imag;
  return ptr;
}

/// Allocates a `c128` complex scalar in [arena].
ffi.Pointer<ffi.Double> allocScalarC128(Arena arena, Complex128 value) {
  final ptr = arena<ffi.Double>(2);
  ptr[0] = value.real;
  ptr[1] = value.imag;
  return ptr;
}

/// Copies logical ([rows] x [cols]) elements from a possibly padded buffer in
/// [srcLayout] with [srcLd] to a destination buffer in [dstLayout] with
/// [dstLd]. Leaves destination padding elements untouched.
void copyLogicalF64({
  required Float64List src,
  required int rows,
  required int cols,
  required MatrixLayout srcLayout,
  required int srcLd,
  required Float64List dst,
  required MatrixLayout dstLayout,
  required int dstLd,
  int scalarsPerElem = 1,
}) {
  if (srcLayout == dstLayout) {
    final major = _majorCount(rows, cols, srcLayout);
    final minor = srcLayout == MatrixLayout.rowMajor ? cols : rows;
    final rowScalars = minor * scalarsPerElem;
    final srcStride = srcLd * scalarsPerElem;
    final dstStride = dstLd * scalarsPerElem;
    if (srcStride == dstStride && src.length >= major * srcStride) {
      dst.setRange(0, major * dstStride, src);
      return;
    }
    for (var i = 0; i < major; i++) {
      final sOff = i * srcStride;
      final dOff = i * dstStride;
      dst.setRange(dOff, dOff + rowScalars, src, sOff);
    }
    return;
  }
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      final sIdx =
          (srcLayout == MatrixLayout.rowMajor ? r * srcLd + c : c * srcLd + r) *
          scalarsPerElem;
      final dIdx =
          (dstLayout == MatrixLayout.rowMajor ? r * dstLd + c : c * dstLd + r) *
          scalarsPerElem;
      for (var k = 0; k < scalarsPerElem; k++) {
        dst[dIdx + k] = src[sIdx + k];
      }
    }
  }
}

/// Copies logical ([rows] x [cols]) float32 elements from a possibly padded
/// buffer in [srcLayout] with [srcLd] to [dstLayout] with [dstLd].
void copyLogicalF32({
  required Float32List src,
  required int rows,
  required int cols,
  required MatrixLayout srcLayout,
  required int srcLd,
  required Float32List dst,
  required MatrixLayout dstLayout,
  required int dstLd,
  int scalarsPerElem = 1,
}) {
  if (srcLayout == dstLayout) {
    final major = _majorCount(rows, cols, srcLayout);
    final minor = srcLayout == MatrixLayout.rowMajor ? cols : rows;
    final rowScalars = minor * scalarsPerElem;
    final srcStride = srcLd * scalarsPerElem;
    final dstStride = dstLd * scalarsPerElem;
    if (srcStride == dstStride && src.length >= major * srcStride) {
      dst.setRange(0, major * dstStride, src);
      return;
    }
    for (var i = 0; i < major; i++) {
      final sOff = i * srcStride;
      final dOff = i * dstStride;
      dst.setRange(dOff, dOff + rowScalars, src, sOff);
    }
    return;
  }
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      final sIdx =
          (srcLayout == MatrixLayout.rowMajor ? r * srcLd + c : c * srcLd + r) *
          scalarsPerElem;
      final dIdx =
          (dstLayout == MatrixLayout.rowMajor ? r * dstLd + c : c * dstLd + r) *
          scalarsPerElem;
      for (var k = 0; k < scalarsPerElem; k++) {
        dst[dIdx + k] = src[sIdx + k];
      }
    }
  }
}

/// Native pointer + leading dimension obtained for a [Matrix] or [MatrixC128].
typedef F64MatrixView = ({
  ffi.Pointer<ffi.Double> ptr,
  int ld,
  MatrixLayout layout,
  bool isDirectNative,
});

/// Native pointer + leading dimension obtained for a [MatrixF32] or [MatrixC64].
typedef F32MatrixView = ({
  ffi.Pointer<ffi.Float> ptr,
  int ld,
  MatrixLayout layout,
  bool isDirectNative,
});

/// Borrows or copies an `f64` [Matrix] into [arena] for BLAS calls.
F64MatrixView borrowMatrixF64(
  Arena arena,
  Matrix m, {
  MatrixLayout? targetLayout,
}) {
  m.ensureNotDisposed();
  final desiredLayout = targetLayout ?? m.layout;
  final nativeBuf = m.internalNativeBuffer;
  if (nativeBuf != null && m.layout == desiredLayout) {
    return (
      ptr: nativeBuf.pointer,
      ld: m.leadingDimension,
      layout: desiredLayout,
      isDirectNative: true,
    );
  }
  if (m.layout == desiredLayout) {
    final src = m.asTypedList();
    final ptr = arena<ffi.Double>(src.length);
    ptr.asTypedList(src.length).setRange(0, src.length, src);
    return (
      ptr: ptr,
      ld: m.leadingDimension,
      layout: desiredLayout,
      isDirectNative: false,
    );
  }
  final ld = minLd(m.rows, m.cols, desiredLayout);
  final total = _majorCount(m.rows, m.cols, desiredLayout) * ld;
  final ptr = arena<ffi.Double>(total);
  copyLogicalF64(
    src: m.asTypedList(),
    rows: m.rows,
    cols: m.cols,
    srcLayout: m.layout,
    srcLd: m.leadingDimension,
    dst: ptr.asTypedList(total),
    dstLayout: desiredLayout,
    dstLd: ld,
  );
  return (ptr: ptr, ld: ld, layout: desiredLayout, isDirectNative: false);
}

/// Writes back mutated [view] into [m] unless it already wrote directly.
void syncMatrixF64(Matrix m, F64MatrixView view) {
  if (view.isDirectNative) {
    keepAlive(m);
    return;
  }
  final total = _majorCount(m.rows, m.cols, view.layout) * view.ld;
  copyLogicalF64(
    src: view.ptr.asTypedList(total),
    rows: m.rows,
    cols: m.cols,
    srcLayout: view.layout,
    srcLd: view.ld,
    dst: m.asTypedList(),
    dstLayout: m.layout,
    dstLd: m.leadingDimension,
  );
}

/// Borrows or copies an `f32` [MatrixF32] into [arena] for BLAS calls.
F32MatrixView borrowMatrixF32(
  Arena arena,
  MatrixF32 m, {
  MatrixLayout? targetLayout,
}) {
  m.ensureNotDisposed();
  final desiredLayout = targetLayout ?? m.layout;
  final nativeBuf = m.internalNativeBuffer;
  if (nativeBuf != null && m.layout == desiredLayout) {
    return (
      ptr: nativeBuf.pointer,
      ld: m.leadingDimension,
      layout: desiredLayout,
      isDirectNative: true,
    );
  }
  if (m.layout == desiredLayout) {
    final src = m.asTypedList();
    final ptr = arena<ffi.Float>(src.length);
    ptr.asTypedList(src.length).setRange(0, src.length, src);
    return (
      ptr: ptr,
      ld: m.leadingDimension,
      layout: desiredLayout,
      isDirectNative: false,
    );
  }
  final ld = minLd(m.rows, m.cols, desiredLayout);
  final total = _majorCount(m.rows, m.cols, desiredLayout) * ld;
  final ptr = arena<ffi.Float>(total);
  copyLogicalF32(
    src: m.asTypedList(),
    rows: m.rows,
    cols: m.cols,
    srcLayout: m.layout,
    srcLd: m.leadingDimension,
    dst: ptr.asTypedList(total),
    dstLayout: desiredLayout,
    dstLd: ld,
  );
  return (ptr: ptr, ld: ld, layout: desiredLayout, isDirectNative: false);
}

/// Writes back mutated [view] into [m] unless it already wrote directly.
void syncMatrixF32(MatrixF32 m, F32MatrixView view) {
  if (view.isDirectNative) {
    keepAlive(m);
    return;
  }
  final total = _majorCount(m.rows, m.cols, view.layout) * view.ld;
  copyLogicalF32(
    src: view.ptr.asTypedList(total),
    rows: m.rows,
    cols: m.cols,
    srcLayout: view.layout,
    srcLd: view.ld,
    dst: m.asTypedList(),
    dstLayout: m.layout,
    dstLd: m.leadingDimension,
  );
}

/// Borrows or copies a `c64` [MatrixC64] into [arena] for BLAS calls.
F32MatrixView borrowMatrixC64(
  Arena arena,
  MatrixC64 m, {
  MatrixLayout? targetLayout,
}) {
  m.ensureNotDisposed();
  final desiredLayout = targetLayout ?? m.layout;
  final nativeBuf = m.internalNativeBuffer;
  if (nativeBuf != null && m.layout == desiredLayout) {
    return (
      ptr: nativeBuf.pointer,
      ld: m.leadingDimension,
      layout: desiredLayout,
      isDirectNative: true,
    );
  }
  if (m.layout == desiredLayout) {
    final src = m.asTypedList();
    final ptr = arena<ffi.Float>(src.length);
    ptr.asTypedList(src.length).setRange(0, src.length, src);
    return (
      ptr: ptr,
      ld: m.leadingDimension,
      layout: desiredLayout,
      isDirectNative: false,
    );
  }
  final ld = minLd(m.rows, m.cols, desiredLayout);
  final totalScalars = _majorCount(m.rows, m.cols, desiredLayout) * ld * 2;
  final ptr = arena<ffi.Float>(totalScalars);
  copyLogicalF32(
    src: m.asTypedList(),
    rows: m.rows,
    cols: m.cols,
    srcLayout: m.layout,
    srcLd: m.leadingDimension,
    dst: ptr.asTypedList(totalScalars),
    dstLayout: desiredLayout,
    dstLd: ld,
    scalarsPerElem: 2,
  );
  return (ptr: ptr, ld: ld, layout: desiredLayout, isDirectNative: false);
}

/// Writes back mutated [view] into [m] unless it already wrote directly.
void syncMatrixC64(MatrixC64 m, F32MatrixView view) {
  if (view.isDirectNative) {
    keepAlive(m);
    return;
  }
  final totalScalars = _majorCount(m.rows, m.cols, view.layout) * view.ld * 2;
  copyLogicalF32(
    src: view.ptr.asTypedList(totalScalars),
    rows: m.rows,
    cols: m.cols,
    srcLayout: view.layout,
    srcLd: view.ld,
    dst: m.asTypedList(),
    dstLayout: m.layout,
    dstLd: m.leadingDimension,
    scalarsPerElem: 2,
  );
}

/// Borrows or copies a `c128` [MatrixC128] into [arena] for BLAS calls.
F64MatrixView borrowMatrixC128(
  Arena arena,
  MatrixC128 m, {
  MatrixLayout? targetLayout,
}) {
  m.ensureNotDisposed();
  final desiredLayout = targetLayout ?? m.layout;
  final nativeBuf = m.internalNativeBuffer;
  if (nativeBuf != null && m.layout == desiredLayout) {
    return (
      ptr: nativeBuf.pointer,
      ld: m.leadingDimension,
      layout: desiredLayout,
      isDirectNative: true,
    );
  }
  if (m.layout == desiredLayout) {
    final src = m.asTypedList();
    final ptr = arena<ffi.Double>(src.length);
    ptr.asTypedList(src.length).setRange(0, src.length, src);
    return (
      ptr: ptr,
      ld: m.leadingDimension,
      layout: desiredLayout,
      isDirectNative: false,
    );
  }
  final ld = minLd(m.rows, m.cols, desiredLayout);
  final totalScalars = _majorCount(m.rows, m.cols, desiredLayout) * ld * 2;
  final ptr = arena<ffi.Double>(totalScalars);
  copyLogicalF64(
    src: m.asTypedList(),
    rows: m.rows,
    cols: m.cols,
    srcLayout: m.layout,
    srcLd: m.leadingDimension,
    dst: ptr.asTypedList(totalScalars),
    dstLayout: desiredLayout,
    dstLd: ld,
    scalarsPerElem: 2,
  );
  return (ptr: ptr, ld: ld, layout: desiredLayout, isDirectNative: false);
}

/// Writes back mutated [view] into [m] unless it already wrote directly.
void syncMatrixC128(MatrixC128 m, F64MatrixView view) {
  if (view.isDirectNative) {
    keepAlive(m);
    return;
  }
  final totalScalars = _majorCount(m.rows, m.cols, view.layout) * view.ld * 2;
  copyLogicalF64(
    src: view.ptr.asTypedList(totalScalars),
    rows: m.rows,
    cols: m.cols,
    srcLayout: view.layout,
    srcLd: view.ld,
    dst: m.asTypedList(),
    dstLayout: m.layout,
    dstLd: m.leadingDimension,
    scalarsPerElem: 2,
  );
}

/// Copies logical ([m.rows] x [m.cols]) scalars into a fresh compact native
/// buffer inside [arena] in [targetLayout], leaving [m] unmodified.
ffi.Pointer<ffi.Double> compactCopyF64(
  Arena arena,
  Matrix m, {
  MatrixLayout? targetLayout,
}) {
  m.ensureNotDisposed();
  final layout = targetLayout ?? m.layout;
  final ld = minLd(m.rows, m.cols, layout);
  final total = _majorCount(m.rows, m.cols, layout) * ld;
  final ptr = arena<ffi.Double>(total);
  copyLogicalF64(
    src: m.asTypedList(),
    rows: m.rows,
    cols: m.cols,
    srcLayout: m.layout,
    srcLd: m.leadingDimension,
    dst: ptr.asTypedList(total),
    dstLayout: layout,
    dstLd: ld,
  );
  return ptr;
}

/// Copies logical ([m.rows] x [m.cols]) float32 scalars into a compact native
/// buffer inside [arena] in [targetLayout].
ffi.Pointer<ffi.Float> compactCopyF32(
  Arena arena,
  MatrixF32 m, {
  MatrixLayout? targetLayout,
}) {
  m.ensureNotDisposed();
  final layout = targetLayout ?? m.layout;
  final ld = minLd(m.rows, m.cols, layout);
  final total = _majorCount(m.rows, m.cols, layout) * ld;
  final ptr = arena<ffi.Float>(total);
  copyLogicalF32(
    src: m.asTypedList(),
    rows: m.rows,
    cols: m.cols,
    srcLayout: m.layout,
    srcLd: m.leadingDimension,
    dst: ptr.asTypedList(total),
    dstLayout: layout,
    dstLd: ld,
  );
  return ptr;
}

/// Copies logical ([m.rows] x [m.cols]) complex float32 elements into a compact
/// native buffer inside [arena] in [targetLayout].
ffi.Pointer<lapacke.lapack_complex_float> compactCopyC64(
  Arena arena,
  MatrixC64 m, {
  MatrixLayout? targetLayout,
}) {
  m.ensureNotDisposed();
  final layout = targetLayout ?? m.layout;
  final ld = minLd(m.rows, m.cols, layout);
  final totalElems = _majorCount(m.rows, m.cols, layout) * ld;
  final ptr = arena<ffi.Float>(totalElems * 2);
  copyLogicalF32(
    src: m.asTypedList(),
    rows: m.rows,
    cols: m.cols,
    srcLayout: m.layout,
    srcLd: m.leadingDimension,
    dst: ptr.asTypedList(totalElems * 2),
    dstLayout: layout,
    dstLd: ld,
    scalarsPerElem: 2,
  );
  return ptr.cast<lapacke.lapack_complex_float>();
}

/// Copies logical ([m.rows] x [m.cols]) complex float64 elements into a compact
/// native buffer inside [arena] in [targetLayout].
ffi.Pointer<lapacke.lapack_complex_double> compactCopyC128(
  Arena arena,
  MatrixC128 m, {
  MatrixLayout? targetLayout,
}) {
  m.ensureNotDisposed();
  final layout = targetLayout ?? m.layout;
  final ld = minLd(m.rows, m.cols, layout);
  final totalElems = _majorCount(m.rows, m.cols, layout) * ld;
  final ptr = arena<ffi.Double>(totalElems * 2);
  copyLogicalF64(
    src: m.asTypedList(),
    rows: m.rows,
    cols: m.cols,
    srcLayout: m.layout,
    srcLd: m.leadingDimension,
    dst: ptr.asTypedList(totalElems * 2),
    dstLayout: layout,
    dstLd: ld,
    scalarsPerElem: 2,
  );
  return ptr.cast<lapacke.lapack_complex_double>();
}

@pragma('vm:never-inline')
void keepAlive(Object? object) {
  if (identical(object, const Object())) {
    throw StateError('Unreachable');
  }
}
