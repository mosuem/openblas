import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:openblas_lapacke/ffi.dart' as ffi_blas;
import 'package:openblas_lapacke/openblas_lapacke.dart';

/// Maps high-level [MatrixLayout] to LAPACKE integer layout constant.
int lapackLayout(MatrixLayout layout) => layout == MatrixLayout.rowMajor
    ? ffi_blas.LAPACK_ROW_MAJOR
    : ffi_blas.LAPACK_COL_MAJOR;

Pointer<Double> allocF64(Arena arena, List<double> values) {
  final ptr = arena<Double>(values.isEmpty ? 1 : values.length);
  ptr.asTypedList(values.length).setAll(0, values);
  return ptr;
}

Pointer<Float> allocF32(Arena arena, List<double> values) {
  final ptr = arena<Float>(values.isEmpty ? 1 : values.length);
  final view = ptr.asTypedList(values.length);
  for (var i = 0; i < values.length; i++) {
    view[i] = values[i];
  }
  return ptr;
}

/// Allocates interleaved complex double buffer for CBLAS (`Pointer<Void>`).
Pointer<Double> allocC128(Arena arena, List<double> interleaved) {
  final count = interleaved.isEmpty ? 2 : interleaved.length;
  final ptr = arena<Double>(count);
  ptr.asTypedList(interleaved.length).setAll(0, interleaved);
  return ptr;
}

/// Allocates interleaved complex float buffer for CBLAS (`Pointer<Void>`).
Pointer<Float> allocC64(Arena arena, List<double> interleaved) {
  final count = interleaved.isEmpty ? 2 : interleaved.length;
  final ptr = arena<Float>(count);
  final view = ptr.asTypedList(interleaved.length);
  for (var i = 0; i < interleaved.length; i++) {
    view[i] = interleaved[i];
  }
  return ptr;
}

/// Allocates a single complex double scalar (`openblas_complex_double`) for CBLAS.
Pointer<Void> allocScalarC128(Arena arena, double re, double im) {
  final ptr = arena<ffi_blas.openblas_complex_double>();
  ptr.ref
    ..real = re
    ..imag = im;
  return ptr.cast<Void>();
}

/// Allocates a single complex float scalar (`openblas_complex_float`) for CBLAS.
Pointer<Void> allocScalarC64(Arena arena, double re, double im) {
  final ptr = arena<ffi_blas.openblas_complex_float>();
  ptr.ref
    ..real = re
    ..imag = im;
  return ptr.cast<Void>();
}

/// Allocates a `Pointer<lapack_complex_double>` initialized from interleaved doubles.
Pointer<ffi_blas.lapack_complex_double> allocLapackC128(
  Arena arena,
  List<double> interleaved,
) {
  final complexCount = interleaved.isEmpty ? 1 : interleaved.length ~/ 2;
  final ptr = arena<ffi_blas.lapack_complex_double>(complexCount);
  if (interleaved.isNotEmpty) {
    ptr.cast<Double>().asTypedList(interleaved.length).setAll(0, interleaved);
  }
  return ptr;
}

/// Allocates a `Pointer<lapack_complex_float>` initialized from interleaved floats.
Pointer<ffi_blas.lapack_complex_float> allocLapackC64(
  Arena arena,
  List<double> interleaved,
) {
  final complexCount = interleaved.isEmpty ? 1 : interleaved.length ~/ 2;
  final ptr = arena<ffi_blas.lapack_complex_float>(complexCount);
  if (interleaved.isNotEmpty) {
    final view = ptr.cast<Float>().asTypedList(interleaved.length);
    for (var i = 0; i < interleaved.length; i++) {
      view[i] = interleaved[i];
    }
  }
  return ptr;
}

Float64List readF64(Pointer<Double> ptr, int length) =>
    Float64List.fromList(ptr.asTypedList(length));

Float32List readF32(Pointer<Float> ptr, int length) =>
    Float32List.fromList(ptr.asTypedList(length));

Float64List readLapackC128(
  Pointer<ffi_blas.lapack_complex_double> ptr,
  int complexCount,
) => Float64List.fromList(ptr.cast<Double>().asTypedList(2 * complexCount));

Float32List readLapackC64(
  Pointer<ffi_blas.lapack_complex_float> ptr,
  int complexCount,
) => Float32List.fromList(ptr.cast<Float>().asTypedList(2 * complexCount));

List<int> readInt32List(Pointer<Int32> ptr, int length) =>
    List<int>.from(ptr.asTypedList(length));

/// Converts `List<Complex128>` to flat interleaved `Float64List`.
Float64List complex128ListToInterleaved(List<Complex128> values) {
  final out = Float64List(2 * values.length);
  for (var i = 0; i < values.length; i++) {
    out[2 * i] = values[i].real;
    out[2 * i + 1] = values[i].imag;
  }
  return out;
}

/// Converts `List<Complex64>` to flat interleaved `Float32List`.
Float32List complex64ListToInterleaved(List<Complex64> values) {
  final out = Float32List(2 * values.length);
  for (var i = 0; i < values.length; i++) {
    out[2 * i] = values[i].real;
    out[2 * i + 1] = values[i].imag;
  }
  return out;
}
