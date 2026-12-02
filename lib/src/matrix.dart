// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:meta/meta.dart';

import 'complex.dart';
import 'native_buffer.dart';

/// Convenience alias matching [Matrix] for double-precision real matrices.
typedef MatrixF64 = Matrix;

/// Minimum valid leading dimension for [rows] x [cols] in [layout].
int _minLeadingDimension(int rows, int cols, MatrixLayout layout) =>
    layout == MatrixLayout.rowMajor ? cols : rows;

int _majorDimension(int rows, int cols, MatrixLayout layout) =>
    layout == MatrixLayout.rowMajor ? rows : cols;

int _validateAndResolveLd(
  int rows,
  int cols,
  MatrixLayout layout,
  int? leadingDimension,
) {
  if (rows <= 0) {
    throw ArgumentError.value(rows, 'rows', 'Must be positive.');
  }
  if (cols <= 0) {
    throw ArgumentError.value(cols, 'cols', 'Must be positive.');
  }
  final minLd = _minLeadingDimension(rows, cols, layout);
  final ld = leadingDimension ?? minLd;
  if (ld < minLd) {
    throw ArgumentError.value(
      ld,
      'leadingDimension',
      'Must be >= $minLd for ${rows}x$cols in $layout.',
    );
  }
  return ld;
}

int _requiredScalarCount(
  int rows,
  int cols,
  MatrixLayout layout,
  int ld,
  int scalarsPerElement,
) => _majorDimension(rows, cols, layout) * ld * scalarsPerElement;

int _elementOffset(
  int row,
  int col,
  int rows,
  int cols,
  MatrixLayout layout,
  int ld,
  int scalarsPerElement,
) {
  RangeError.checkValueInInterval(row, 0, rows - 1, 'row');
  RangeError.checkValueInInterval(col, 0, cols - 1, 'col');
  final index = layout == MatrixLayout.rowMajor
      ? row * ld + col
      : col * ld + row;
  return index * scalarsPerElement;
}

/// Dense double-precision (`f64`) two-dimensional matrix backed either by Dart
/// [Float64List] memory or zero-copy native heap memory ([NativeBufferF64]).
final class Matrix implements ffi.Finalizable {
  Matrix._managed(
    this.rows,
    this.cols,
    this.layout,
    this.leadingDimension,
    Float64List data,
  ) : _managed = data,
      _native = null;

  Matrix._native(
    this.rows,
    this.cols,
    this.layout,
    this.leadingDimension,
    NativeBufferF64 buffer,
  ) : _managed = null,
      _native = buffer;

  /// Creates a matrix initialized from a defensive copy of [data].
  ///
  /// Throws [ArgumentError] on non-positive dimensions, [leadingDimension]
  /// smaller than the packed minimum, or undersized [data].
  factory Matrix.fromList(
    int rows,
    int cols,
    Float64List data, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 1);
    if (data.length < required) {
      throw ArgumentError.value(
        data.length,
        'data',
        'Expected at least $required elements, got ${data.length}.',
      );
    }
    final copy = Float64List(required)..setRange(0, required, data);
    return Matrix._managed(rows, cols, layout, ld, copy);
  }

  /// Creates a zero-copy native-backed matrix of shape [rows] x [cols].
  ///
  /// If [initialData] is omitted, elements are zero-initialized.
  factory Matrix.native(
    int rows,
    int cols, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    Float64List? initialData,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 1);
    if (initialData != null && initialData.length < required) {
      throw ArgumentError.value(
        initialData.length,
        'initialData',
        'Expected at least $required elements, got ${initialData.length}.',
      );
    }
    final buffer = NativeBufferF64(required);
    if (initialData != null) {
      buffer.asTypedList().setRange(0, required, initialData);
    }
    return Matrix._native(rows, cols, layout, ld, buffer);
  }

  /// Creates a [rows] x [cols] zero-filled matrix.
  factory Matrix.zeros(
    int rows,
    int cols, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    bool native = false,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 1);
    if (native) {
      return Matrix._native(rows, cols, layout, ld, NativeBufferF64(required));
    }
    return Matrix._managed(rows, cols, layout, ld, Float64List(required));
  }

  /// Creates an [n] x [n] identity matrix.
  factory Matrix.identity(
    int n, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    bool native = false,
  }) {
    if (n <= 0) {
      throw ArgumentError.value(n, 'n', 'Must be positive.');
    }
    final matrix = Matrix.zeros(n, n, layout: layout, native: native);
    final view = matrix.asTypedList();
    final step = matrix.leadingDimension + 1;
    for (var i = 0; i < n; i++) {
      view[i * step] = 1.0;
    }
    return matrix;
  }

  /// Number of logical rows.
  final int rows;

  /// Number of logical columns.
  final int cols;

  /// Memory storage layout.
  final MatrixLayout layout;

  /// Stride between consecutive rows ([MatrixLayout.rowMajor]) or columns
  /// ([MatrixLayout.colMajor]) in elements.
  final int leadingDimension;

  Float64List? _managed;
  NativeBufferF64? _native;
  bool _disposed = false;

  /// Whether this matrix is backed by zero-copy native heap memory.
  bool get isNative => _native != null;

  /// Whether [dispose] has been called on this matrix.
  bool get isDisposed => _disposed;

  /// Returns a mutable [Float64List] view over the underlying storage.
  ///
  /// Throws [StateError] if disposed.
  Float64List asTypedList() {
    ensureNotDisposed();
    if (_native != null) {
      return _native!.asTypedList();
    }
    return _managed!;
  }

  /// Returns an independent Dart [Float64List] copy of the storage buffer.
  ///
  /// Throws [StateError] if disposed.
  Float64List toList() {
    ensureNotDisposed();
    if (_native != null) {
      return _native!.toList();
    }
    return Float64List.fromList(_managed!);
  }

  /// Returns an independent copy preserving shape, [layout], and
  /// [leadingDimension].
  Matrix copy({bool? native}) {
    ensureNotDisposed();
    final targetNative = native ?? isNative;
    final snapshot = asTypedList();
    if (targetNative) {
      return Matrix.native(
        rows,
        cols,
        layout: layout,
        leadingDimension: leadingDimension,
        initialData: snapshot,
      );
    }
    return Matrix.fromList(
      rows,
      cols,
      snapshot,
      layout: layout,
      leadingDimension: leadingDimension,
    );
  }

  /// Reads element at ([row], [col]).
  double at(int row, int col) {
    ensureNotDisposed();
    final offset = _elementOffset(
      row,
      col,
      rows,
      cols,
      layout,
      leadingDimension,
      1,
    );
    return asTypedList()[offset];
  }

  /// Writes [value] at ([row], [col]).
  void setAt(int row, int col, double value) {
    ensureNotDisposed();
    final offset = _elementOffset(
      row,
      col,
      rows,
      cols,
      layout,
      leadingDimension,
      1,
    );
    asTypedList()[offset] = value;
  }

  /// Releases resources associated with this matrix (idempotent).
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _native?.dispose();
    _native = null;
    _managed = null;
  }

  /// Throws [StateError] if disposed.
  @internal
  void ensureNotDisposed() {
    if (_disposed) {
      throw StateError('Matrix has already been disposed.');
    }
  }

  /// Underlying native buffer if [isNative], otherwise `null`.
  @internal
  NativeBufferF64? get internalNativeBuffer {
    ensureNotDisposed();
    return _native;
  }
}

/// Dense single-precision (`f32`) two-dimensional matrix backed either by Dart
/// [Float32List] memory or zero-copy native heap memory ([NativeBufferF32]).
final class MatrixF32 implements ffi.Finalizable {
  MatrixF32._managed(
    this.rows,
    this.cols,
    this.layout,
    this.leadingDimension,
    Float32List data,
  ) : _managed = data,
      _native = null;

  MatrixF32._native(
    this.rows,
    this.cols,
    this.layout,
    this.leadingDimension,
    NativeBufferF32 buffer,
  ) : _managed = null,
      _native = buffer;

  /// Creates an `f32` matrix initialized from a defensive copy of [data].
  factory MatrixF32.fromList(
    int rows,
    int cols,
    Float32List data, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 1);
    if (data.length < required) {
      throw ArgumentError.value(
        data.length,
        'data',
        'Expected at least $required elements, got ${data.length}.',
      );
    }
    final copy = Float32List(required)..setRange(0, required, data);
    return MatrixF32._managed(rows, cols, layout, ld, copy);
  }

  /// Creates a zero-copy native-backed `f32` matrix of shape [rows] x [cols].
  factory MatrixF32.native(
    int rows,
    int cols, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    Float32List? initialData,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 1);
    if (initialData != null && initialData.length < required) {
      throw ArgumentError.value(
        initialData.length,
        'initialData',
        'Expected at least $required elements, got ${initialData.length}.',
      );
    }
    final buffer = NativeBufferF32(required);
    if (initialData != null) {
      buffer.asTypedList().setRange(0, required, initialData);
    }
    return MatrixF32._native(rows, cols, layout, ld, buffer);
  }

  /// Creates a [rows] x [cols] zero-filled `f32` matrix.
  factory MatrixF32.zeros(
    int rows,
    int cols, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    bool native = false,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 1);
    if (native) {
      return MatrixF32._native(
        rows,
        cols,
        layout,
        ld,
        NativeBufferF32(required),
      );
    }
    return MatrixF32._managed(rows, cols, layout, ld, Float32List(required));
  }

  /// Creates an [n] x [n] `f32` identity matrix.
  factory MatrixF32.identity(
    int n, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    bool native = false,
  }) {
    if (n <= 0) {
      throw ArgumentError.value(n, 'n', 'Must be positive.');
    }
    final matrix = MatrixF32.zeros(n, n, layout: layout, native: native);
    final view = matrix.asTypedList();
    final step = matrix.leadingDimension + 1;
    for (var i = 0; i < n; i++) {
      view[i * step] = 1.0;
    }
    return matrix;
  }

  /// Number of logical rows.
  final int rows;

  /// Number of logical columns.
  final int cols;

  /// Memory storage layout.
  final MatrixLayout layout;

  /// Stride between consecutive major vectors in elements.
  final int leadingDimension;

  Float32List? _managed;
  NativeBufferF32? _native;
  bool _disposed = false;

  /// Whether this matrix is backed by zero-copy native heap memory.
  bool get isNative => _native != null;

  /// Whether [dispose] has been called on this matrix.
  bool get isDisposed => _disposed;

  /// Returns a mutable [Float32List] view over the underlying storage.
  Float32List asTypedList() {
    ensureNotDisposed();
    if (_native != null) {
      return _native!.asTypedList();
    }
    return _managed!;
  }

  /// Returns an independent Dart [Float32List] copy of the storage buffer.
  Float32List toList() {
    ensureNotDisposed();
    if (_native != null) {
      return _native!.toList();
    }
    return Float32List.fromList(_managed!);
  }

  /// Returns an independent copy preserving shape, [layout], and
  /// [leadingDimension].
  MatrixF32 copy({bool? native}) {
    ensureNotDisposed();
    final targetNative = native ?? isNative;
    final snapshot = asTypedList();
    if (targetNative) {
      return MatrixF32.native(
        rows,
        cols,
        layout: layout,
        leadingDimension: leadingDimension,
        initialData: snapshot,
      );
    }
    return MatrixF32.fromList(
      rows,
      cols,
      snapshot,
      layout: layout,
      leadingDimension: leadingDimension,
    );
  }

  /// Reads element at ([row], [col]).
  double at(int row, int col) {
    ensureNotDisposed();
    final offset = _elementOffset(
      row,
      col,
      rows,
      cols,
      layout,
      leadingDimension,
      1,
    );
    return asTypedList()[offset];
  }

  /// Writes [value] at ([row], [col]).
  void setAt(int row, int col, double value) {
    ensureNotDisposed();
    final offset = _elementOffset(
      row,
      col,
      rows,
      cols,
      layout,
      leadingDimension,
      1,
    );
    asTypedList()[offset] = value;
  }

  /// Releases resources associated with this matrix (idempotent).
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _native?.dispose();
    _native = null;
    _managed = null;
  }

  /// Throws [StateError] if disposed.
  @internal
  void ensureNotDisposed() {
    if (_disposed) {
      throw StateError('MatrixF32 has already been disposed.');
    }
  }

  /// Underlying native buffer if [isNative], otherwise `null`.
  @internal
  NativeBufferF32? get internalNativeBuffer {
    ensureNotDisposed();
    return _native;
  }
}

/// Dense single-precision complex (`c64`) two-dimensional matrix storing
/// interleaved `(real, imag)` float32 pairs.
final class MatrixC64 implements ffi.Finalizable {
  MatrixC64._managed(
    this.rows,
    this.cols,
    this.layout,
    this.leadingDimension,
    Float32List data,
  ) : _managed = data,
      _native = null;

  MatrixC64._native(
    this.rows,
    this.cols,
    this.layout,
    this.leadingDimension,
    NativeBufferF32 buffer,
  ) : _managed = null,
      _native = buffer;

  /// Creates a `c64` matrix from interleaved `(real, imag)` scalars in [data].
  factory MatrixC64.fromList(
    int rows,
    int cols,
    Float32List data, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 2);
    if (data.length < required) {
      throw ArgumentError.value(
        data.length,
        'data',
        'Expected at least $required float32 scalars, got ${data.length}.',
      );
    }
    final copy = Float32List(required)..setRange(0, required, data);
    return MatrixC64._managed(rows, cols, layout, ld, copy);
  }

  /// Creates a zero-copy native-backed `c64` matrix of shape [rows] x [cols].
  factory MatrixC64.native(
    int rows,
    int cols, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    Float32List? initialData,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 2);
    if (initialData != null && initialData.length < required) {
      throw ArgumentError.value(
        initialData.length,
        'initialData',
        'Expected at least $required float32 scalars, '
            'got ${initialData.length}.',
      );
    }
    final buffer = NativeBufferF32(required);
    if (initialData != null) {
      buffer.asTypedList().setRange(0, required, initialData);
    }
    return MatrixC64._native(rows, cols, layout, ld, buffer);
  }

  /// Creates a [rows] x [cols] zero-filled `c64` matrix.
  factory MatrixC64.zeros(
    int rows,
    int cols, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    bool native = false,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 2);
    if (native) {
      return MatrixC64._native(
        rows,
        cols,
        layout,
        ld,
        NativeBufferF32(required),
      );
    }
    return MatrixC64._managed(rows, cols, layout, ld, Float32List(required));
  }

  /// Creates an [n] x [n] `c64` complex identity matrix (`1 + 0i` diagonal).
  factory MatrixC64.identity(
    int n, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    bool native = false,
  }) {
    if (n <= 0) {
      throw ArgumentError.value(n, 'n', 'Must be positive.');
    }
    final matrix = MatrixC64.zeros(n, n, layout: layout, native: native);
    final view = matrix.asTypedList();
    final step = (matrix.leadingDimension + 1) * 2;
    for (var i = 0; i < n; i++) {
      view[i * step] = 1.0;
    }
    return matrix;
  }

  /// Number of logical rows.
  final int rows;

  /// Number of logical columns.
  final int cols;

  /// Memory storage layout.
  final MatrixLayout layout;

  /// Stride between consecutive major vectors in complex elements.
  final int leadingDimension;

  Float32List? _managed;
  NativeBufferF32? _native;
  bool _disposed = false;

  /// Whether this matrix is backed by zero-copy native heap memory.
  bool get isNative => _native != null;

  /// Whether [dispose] has been called on this matrix.
  bool get isDisposed => _disposed;

  /// Returns a mutable interleaved `(real, imag)` [Float32List] view.
  Float32List asTypedList() {
    ensureNotDisposed();
    if (_native != null) {
      return _native!.asTypedList();
    }
    return _managed!;
  }

  /// Returns an independent interleaved [Float32List] copy.
  Float32List toList() {
    ensureNotDisposed();
    if (_native != null) {
      return _native!.toList();
    }
    return Float32List.fromList(_managed!);
  }

  /// Returns an independent copy preserving shape, [layout], and
  /// [leadingDimension].
  MatrixC64 copy({bool? native}) {
    ensureNotDisposed();
    final targetNative = native ?? isNative;
    final snapshot = asTypedList();
    if (targetNative) {
      return MatrixC64.native(
        rows,
        cols,
        layout: layout,
        leadingDimension: leadingDimension,
        initialData: snapshot,
      );
    }
    return MatrixC64.fromList(
      rows,
      cols,
      snapshot,
      layout: layout,
      leadingDimension: leadingDimension,
    );
  }

  /// Reads the complex element at ([row], [col]).
  Complex64 at(int row, int col) {
    ensureNotDisposed();
    final offset = _elementOffset(
      row,
      col,
      rows,
      cols,
      layout,
      leadingDimension,
      2,
    );
    final data = asTypedList();
    return Complex64(data[offset], data[offset + 1]);
  }

  /// Writes [value] at ([row], [col]).
  void setAt(int row, int col, Complex64 value) {
    ensureNotDisposed();
    final offset = _elementOffset(
      row,
      col,
      rows,
      cols,
      layout,
      leadingDimension,
      2,
    );
    final data = asTypedList();
    data[offset] = value.real;
    data[offset + 1] = value.imag;
  }

  /// Releases resources associated with this matrix (idempotent).
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _native?.dispose();
    _native = null;
    _managed = null;
  }

  /// Throws [StateError] if disposed.
  @internal
  void ensureNotDisposed() {
    if (_disposed) {
      throw StateError('MatrixC64 has already been disposed.');
    }
  }

  /// Underlying native buffer if [isNative], otherwise `null`.
  @internal
  NativeBufferF32? get internalNativeBuffer {
    ensureNotDisposed();
    return _native;
  }
}

/// Dense double-precision complex (`c128`) two-dimensional matrix storing
/// interleaved `(real, imag)` float64 pairs.
final class MatrixC128 implements ffi.Finalizable {
  MatrixC128._managed(
    this.rows,
    this.cols,
    this.layout,
    this.leadingDimension,
    Float64List data,
  ) : _managed = data,
      _native = null;

  MatrixC128._native(
    this.rows,
    this.cols,
    this.layout,
    this.leadingDimension,
    NativeBufferF64 buffer,
  ) : _managed = null,
      _native = buffer;

  /// Creates a `c128` matrix from interleaved `(real, imag)` scalars in [data].
  factory MatrixC128.fromList(
    int rows,
    int cols,
    Float64List data, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 2);
    if (data.length < required) {
      throw ArgumentError.value(
        data.length,
        'data',
        'Expected at least $required float64 scalars, got ${data.length}.',
      );
    }
    final copy = Float64List(required)..setRange(0, required, data);
    return MatrixC128._managed(rows, cols, layout, ld, copy);
  }

  /// Creates a zero-copy native-backed `c128` matrix of shape [rows] x [cols].
  factory MatrixC128.native(
    int rows,
    int cols, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    Float64List? initialData,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 2);
    if (initialData != null && initialData.length < required) {
      throw ArgumentError.value(
        initialData.length,
        'initialData',
        'Expected at least $required float64 scalars, '
            'got ${initialData.length}.',
      );
    }
    final buffer = NativeBufferF64(required);
    if (initialData != null) {
      buffer.asTypedList().setRange(0, required, initialData);
    }
    return MatrixC128._native(rows, cols, layout, ld, buffer);
  }

  /// Creates a [rows] x [cols] zero-filled `c128` matrix.
  factory MatrixC128.zeros(
    int rows,
    int cols, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    bool native = false,
    int? leadingDimension,
  }) {
    final ld = _validateAndResolveLd(rows, cols, layout, leadingDimension);
    final required = _requiredScalarCount(rows, cols, layout, ld, 2);
    if (native) {
      return MatrixC128._native(
        rows,
        cols,
        layout,
        ld,
        NativeBufferF64(required),
      );
    }
    return MatrixC128._managed(rows, cols, layout, ld, Float64List(required));
  }

  /// Creates an [n] x [n] `c128` complex identity matrix (`1 + 0i` diagonal).
  factory MatrixC128.identity(
    int n, {
    MatrixLayout layout = MatrixLayout.rowMajor,
    bool native = false,
  }) {
    if (n <= 0) {
      throw ArgumentError.value(n, 'n', 'Must be positive.');
    }
    final matrix = MatrixC128.zeros(n, n, layout: layout, native: native);
    final view = matrix.asTypedList();
    final step = (matrix.leadingDimension + 1) * 2;
    for (var i = 0; i < n; i++) {
      view[i * step] = 1.0;
    }
    return matrix;
  }

  /// Number of logical rows.
  final int rows;

  /// Number of logical columns.
  final int cols;

  /// Memory storage layout.
  final MatrixLayout layout;

  /// Stride between consecutive major vectors in complex elements.
  final int leadingDimension;

  Float64List? _managed;
  NativeBufferF64? _native;
  bool _disposed = false;

  /// Whether this matrix is backed by zero-copy native heap memory.
  bool get isNative => _native != null;

  /// Whether [dispose] has been called on this matrix.
  bool get isDisposed => _disposed;

  /// Returns a mutable interleaved `(real, imag)` [Float64List] view.
  Float64List asTypedList() {
    ensureNotDisposed();
    if (_native != null) {
      return _native!.asTypedList();
    }
    return _managed!;
  }

  /// Returns an independent interleaved [Float64List] copy.
  Float64List toList() {
    ensureNotDisposed();
    if (_native != null) {
      return _native!.toList();
    }
    return Float64List.fromList(_managed!);
  }

  /// Returns an independent copy preserving shape, [layout], and
  /// [leadingDimension].
  MatrixC128 copy({bool? native}) {
    ensureNotDisposed();
    final targetNative = native ?? isNative;
    final snapshot = asTypedList();
    if (targetNative) {
      return MatrixC128.native(
        rows,
        cols,
        layout: layout,
        leadingDimension: leadingDimension,
        initialData: snapshot,
      );
    }
    return MatrixC128.fromList(
      rows,
      cols,
      snapshot,
      layout: layout,
      leadingDimension: leadingDimension,
    );
  }

  /// Reads the complex element at ([row], [col]).
  Complex128 at(int row, int col) {
    ensureNotDisposed();
    final offset = _elementOffset(
      row,
      col,
      rows,
      cols,
      layout,
      leadingDimension,
      2,
    );
    final data = asTypedList();
    return Complex128(data[offset], data[offset + 1]);
  }

  /// Writes [value] at ([row], [col]).
  void setAt(int row, int col, Complex128 value) {
    ensureNotDisposed();
    final offset = _elementOffset(
      row,
      col,
      rows,
      cols,
      layout,
      leadingDimension,
      2,
    );
    final data = asTypedList();
    data[offset] = value.real;
    data[offset + 1] = value.imag;
  }

  /// Releases resources associated with this matrix (idempotent).
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _native?.dispose();
    _native = null;
    _managed = null;
  }

  /// Throws [StateError] if disposed.
  @internal
  void ensureNotDisposed() {
    if (_disposed) {
      throw StateError('MatrixC128 has already been disposed.');
    }
  }

  /// Underlying native buffer if [isNative], otherwise `null`.
  @internal
  NativeBufferF64? get internalNativeBuffer {
    ensureNotDisposed();
    return _native;
  }
}
