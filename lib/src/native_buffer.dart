// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:ffi' as ffi;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

/// Zero-copy heap-allocated IEEE-754 float64 native buffer with automatic
/// [ffi.NativeFinalizer] cleanup and explicit idempotent [dispose].
final class NativeBufferF64 implements ffi.Finalizable {
  /// Allocates a zero-initialized native buffer of [length] `double` elements.
  ///
  /// Throws [ArgumentError] if [length] is less than or equal to 0.
  factory NativeBufferF64(int length) {
    if (length <= 0) {
      throw ArgumentError.value(length, 'length', 'Must be positive.');
    }
    final ptr = calloc<ffi.Double>(length);
    return NativeBufferF64._(ptr, length);
  }

  /// Allocates a native buffer initialized with a copy of [data].
  ///
  /// Throws [ArgumentError] if [data] is empty.
  factory NativeBufferF64.fromList(Float64List data) {
    if (data.isEmpty) {
      throw ArgumentError.value(data.length, 'data', 'Must not be empty.');
    }
    final buf = NativeBufferF64(data.length);
    buf.asTypedList().setRange(0, data.length, data);
    return buf;
  }

  NativeBufferF64._(this._pointer, this.length) {
    _finalizer.attach(
      this,
      _pointer.cast<ffi.Void>(),
      detach: this,
      externalSize: length * ffi.sizeOf<ffi.Double>(),
    );
  }

  static final ffi.NativeFinalizer _finalizer = ffi.NativeFinalizer(
    calloc.nativeFree,
  );

  final ffi.Pointer<ffi.Double> _pointer;
  bool _disposed = false;

  /// Number of `double` elements in this buffer.
  final int length;

  /// Whether [dispose] has been called on this buffer.
  bool get isDisposed => _disposed;

  /// Underlying native pointer.
  ///
  /// Throws [StateError] after [dispose].
  ffi.Pointer<ffi.Double> get pointer {
    _ensureNotDisposed();
    return _pointer;
  }

  /// Returns a zero-copy live [Float64List] view over this native buffer.
  ///
  /// Throws [StateError] after [dispose].
  Float64List asTypedList() {
    _ensureNotDisposed();
    return _pointer.asTypedList(length);
  }

  /// Returns an independent Dart copy of the buffer contents.
  ///
  /// Throws [StateError] after [dispose].
  Float64List toList() {
    _ensureNotDisposed();
    return Float64List.fromList(_pointer.asTypedList(length));
  }

  /// Frees the underlying native allocation immediately.
  ///
  /// Safe to call multiple times (idempotent).
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _finalizer.detach(this);
    calloc.free(_pointer);
  }

  void _ensureNotDisposed() {
    if (_disposed) {
      throw StateError('NativeBufferF64 has already been disposed.');
    }
  }
}

/// Zero-copy heap-allocated IEEE-754 float32 native buffer with automatic
/// [ffi.NativeFinalizer] cleanup and explicit idempotent [dispose].
final class NativeBufferF32 implements ffi.Finalizable {
  /// Allocates a zero-initialized native buffer of [length] `float` elements.
  ///
  /// Throws [ArgumentError] if [length] is less than or equal to 0.
  factory NativeBufferF32(int length) {
    if (length <= 0) {
      throw ArgumentError.value(length, 'length', 'Must be positive.');
    }
    final ptr = calloc<ffi.Float>(length);
    return NativeBufferF32._(ptr, length);
  }

  /// Allocates a native buffer initialized with a copy of [data].
  ///
  /// Throws [ArgumentError] if [data] is empty.
  factory NativeBufferF32.fromList(Float32List data) {
    if (data.isEmpty) {
      throw ArgumentError.value(data.length, 'data', 'Must not be empty.');
    }
    final buf = NativeBufferF32(data.length);
    buf.asTypedList().setRange(0, data.length, data);
    return buf;
  }

  NativeBufferF32._(this._pointer, this.length) {
    _finalizer.attach(
      this,
      _pointer.cast<ffi.Void>(),
      detach: this,
      externalSize: length * ffi.sizeOf<ffi.Float>(),
    );
  }

  static final ffi.NativeFinalizer _finalizer = ffi.NativeFinalizer(
    calloc.nativeFree,
  );

  final ffi.Pointer<ffi.Float> _pointer;
  bool _disposed = false;

  /// Number of `float` elements in this buffer.
  final int length;

  /// Whether [dispose] has been called on this buffer.
  bool get isDisposed => _disposed;

  /// Underlying native pointer.
  ///
  /// Throws [StateError] after [dispose].
  ffi.Pointer<ffi.Float> get pointer {
    _ensureNotDisposed();
    return _pointer;
  }

  /// Returns a zero-copy live [Float32List] view over this native buffer.
  ///
  /// Throws [StateError] after [dispose].
  Float32List asTypedList() {
    _ensureNotDisposed();
    return _pointer.asTypedList(length);
  }

  /// Returns an independent Dart copy of the buffer contents.
  ///
  /// Throws [StateError] after [dispose].
  Float32List toList() {
    _ensureNotDisposed();
    return Float32List.fromList(_pointer.asTypedList(length));
  }

  /// Frees the underlying native allocation immediately.
  ///
  /// Safe to call multiple times (idempotent).
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _finalizer.detach(this);
    calloc.free(_pointer);
  }

  void _ensureNotDisposed() {
    if (_disposed) {
      throw StateError('NativeBufferF32 has already been disposed.');
    }
  }
}
