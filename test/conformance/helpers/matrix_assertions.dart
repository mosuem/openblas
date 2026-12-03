import 'dart:math' as math;
import 'dart:typed_data';

import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

// ---------------------------------------------------------------------------
// Tolerances & Constants
// ---------------------------------------------------------------------------

const double tolF64 = 1e-10;
const double tolC128 = 1e-10;
const double tolF32 = 1e-4;
const double tolC64 = 1e-4;

/// Exact IEEE-754 dyadic fractions — identical bit-for-bit in f32 and f64.
const double sentinelReal = 999.25;
const double sentinelImag = -777.5;

double tolForDtype(String dtype) =>
    (dtype == 'f64' || dtype == 'c128') ? tolF64 : tolF32;

/// ASCII code units for LAPACKE `char` arguments in raw `package:openblas_lapacke/ffi.dart`.
const int lapackCharU = 0x55; // 'U'
const int lapackCharL = 0x4C; // 'L'
const int lapackCharV = 0x56; // 'V'
const int lapackCharN = 0x4E; // 'N'
const int lapackCharA = 0x41; // 'A'
const int lapackCharS = 0x53; // 'S'
const int lapackCharO = 0x4F; // 'O'

/// Style-agnostic extraction of CBLAS enum integer value, compatible with both
/// `ffigen` Dart `enum` mode and `enums: as-int:` constant mode.
int cblasEnumInt(Object value) =>
    value is int ? value : (value as dynamic).value as int;

// ---------------------------------------------------------------------------
// Indexing, Layout Conversion, Padding & Stride Helpers
// ---------------------------------------------------------------------------

int minLeadingDimension(int rows, int cols, MatrixLayout layout) =>
    layout == MatrixLayout.rowMajor ? cols : rows;

int matrixIndex(int r, int c, MatrixLayout layout, int ld) =>
    layout == MatrixLayout.rowMajor ? r * ld + c : c * ld + r;

int matrixBufferElements(int rows, int cols, MatrixLayout layout, {int? ld}) {
  final effectiveLd = ld ?? minLeadingDimension(rows, cols, layout);
  return (layout == MatrixLayout.rowMajor ? rows : cols) * effectiveLd;
}

Float64List packWithPaddingF64(
  List<double> compact,
  int rows,
  int cols,
  MatrixLayout layout,
  int ld, {
  bool isComplex = false,
  double padRe = sentinelReal,
  double padIm = sentinelImag,
}) {
  final minLd = minLeadingDimension(rows, cols, layout);
  if (ld < minLd) {
    throw ArgumentError('ld ($ld) must be >= minLd ($minLd)');
  }
  final totalElems = matrixBufferElements(rows, cols, layout, ld: ld);
  final stride = isComplex ? 2 : 1;
  final out = Float64List(totalElems * stride);
  for (var idx = 0; idx < totalElems; idx++) {
    out[idx * stride] = padRe;
    if (isComplex) {
      out[idx * stride + 1] = padIm;
    }
  }
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      final src = matrixIndex(r, c, layout, minLd) * stride;
      final dst = matrixIndex(r, c, layout, ld) * stride;
      out[dst] = compact[src];
      if (isComplex) {
        out[dst + 1] = compact[src + 1];
      }
    }
  }
  return out;
}

Float32List packWithPaddingF32(
  List<double> compact,
  int rows,
  int cols,
  MatrixLayout layout,
  int ld, {
  bool isComplex = false,
  double padRe = sentinelReal,
  double padIm = sentinelImag,
}) {
  final packed = packWithPaddingF64(
    compact,
    rows,
    cols,
    layout,
    ld,
    isComplex: isComplex,
    padRe: padRe,
    padIm: padIm,
  );
  return Float32List.fromList(packed);
}

Float64List extractActiveSubmatrix(
  List<double> buf,
  int rows,
  int cols,
  MatrixLayout layout,
  int ld, {
  bool isComplex = false,
}) {
  final minLd = minLeadingDimension(rows, cols, layout);
  final stride = isComplex ? 2 : 1;
  final out = Float64List(rows * cols * stride);
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      final src = matrixIndex(r, c, layout, ld) * stride;
      final dst = matrixIndex(r, c, layout, minLd) * stride;
      out[dst] = buf[src];
      if (isComplex) {
        out[dst + 1] = buf[src + 1];
      }
    }
  }
  return out;
}

Float32List extractActiveSubmatrixF32(
  List<double> buf,
  int rows,
  int cols,
  MatrixLayout layout,
  int ld, {
  bool isComplex = false,
}) => Float32List.fromList(
  extractActiveSubmatrix(buf, rows, cols, layout, ld, isComplex: isComplex),
);

Float64List convertLayout(
  List<double> data,
  int rows,
  int cols,
  MatrixLayout from,
  MatrixLayout to, {
  int? fromLd,
  int? toLd,
  bool isComplex = false,
}) {
  final srcLd = fromLd ?? minLeadingDimension(rows, cols, from);
  final dstLd = toLd ?? minLeadingDimension(rows, cols, to);
  final stride = isComplex ? 2 : 1;
  final out = Float64List(
    matrixBufferElements(rows, cols, to, ld: dstLd) * stride,
  );
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      final src = matrixIndex(r, c, from, srcLd) * stride;
      final dst = matrixIndex(r, c, to, dstLd) * stride;
      out[dst] = data[src];
      if (isComplex) {
        out[dst + 1] = data[src + 1];
      }
    }
  }
  return out;
}

Float32List convertLayoutF32(
  List<double> data,
  int rows,
  int cols,
  MatrixLayout from,
  MatrixLayout to, {
  int? fromLd,
  int? toLd,
  bool isComplex = false,
}) => Float32List.fromList(
  convertLayout(
    data,
    rows,
    cols,
    from,
    to,
    fromLd: fromLd,
    toLd: toLd,
    isComplex: isComplex,
  ),
);

void expectUntouchedPadding(
  List<double> buf,
  int rows,
  int cols,
  MatrixLayout layout,
  int ld, {
  bool isComplex = false,
  double padRe = sentinelReal,
  double padIm = sentinelImag,
  String? reason,
}) {
  final stride = isComplex ? 2 : 1;
  if (layout == MatrixLayout.rowMajor) {
    for (var r = 0; r < rows; r++) {
      for (var c = cols; c < ld; c++) {
        final idx = (r * ld + c) * stride;
        expect(
          buf[idx],
          equals(padRe),
          reason: '${reason ?? "Padding"} corrupted at row=$r col=$c (real)',
        );
        if (isComplex) {
          expect(
            buf[idx + 1],
            equals(padIm),
            reason: '${reason ?? "Padding"} corrupted at row=$r col=$c (imag)',
          );
        }
      }
    }
  } else {
    for (var c = 0; c < cols; c++) {
      for (var r = rows; r < ld; r++) {
        final idx = (c * ld + r) * stride;
        expect(
          buf[idx],
          equals(padRe),
          reason: '${reason ?? "Padding"} corrupted at row=$r col=$c (real)',
        );
        if (isComplex) {
          expect(
            buf[idx + 1],
            equals(padIm),
            reason: '${reason ?? "Padding"} corrupted at row=$r col=$c (imag)',
          );
        }
      }
    }
  }
}

/// Builds a CBLAS strided vector buffer with sentinel padding in skipped slots.
/// Supports positive and negative [inc] following the CBLAS convention:
/// when `inc < 0`, logical element 0 starts at `(-n + 1) * inc`.
({Float64List buffer, Set<int> activeSlots}) buildStridedVectorF64(
  List<double> logical,
  int inc, {
  bool isComplex = false,
  double padRe = sentinelReal,
  double padIm = sentinelImag,
}) {
  if (inc == 0) {
    throw ArgumentError.value(inc, 'inc', 'Stride must be non-zero');
  }
  final stride = isComplex ? 2 : 1;
  final n = isComplex ? logical.length ~/ 2 : logical.length;
  final bufElems = n == 0 ? 1 : 1 + (n - 1) * inc.abs();
  final buffer = Float64List(bufElems * stride);
  for (var i = 0; i < bufElems; i++) {
    buffer[i * stride] = padRe;
    if (isComplex) {
      buffer[i * stride + 1] = padIm;
    }
  }
  final activeSlots = <int>{};
  final start = inc >= 0 ? 0 : (-n + 1) * inc;
  for (var i = 0; i < n; i++) {
    final slot = start + i * inc;
    activeSlots.add(slot);
    buffer[slot * stride] = logical[i * stride];
    if (isComplex) {
      buffer[slot * stride + 1] = logical[i * stride + 1];
    }
  }
  return (buffer: buffer, activeSlots: activeSlots);
}

({Float32List buffer, Set<int> activeSlots}) buildStridedVectorF32(
  List<double> logical,
  int inc, {
  bool isComplex = false,
  double padRe = sentinelReal,
  double padIm = sentinelImag,
}) {
  final built = buildStridedVectorF64(
    logical,
    inc,
    isComplex: isComplex,
    padRe: padRe,
    padIm: padIm,
  );
  return (
    buffer: Float32List.fromList(built.buffer),
    activeSlots: built.activeSlots,
  );
}

void expectUntouchedVectorSlots(
  List<double> buffer,
  Set<int> activeSlots, {
  bool isComplex = false,
  double padRe = sentinelReal,
  double padIm = sentinelImag,
  String? reason,
}) {
  final stride = isComplex ? 2 : 1;
  final numSlots = buffer.length ~/ stride;
  for (var slot = 0; slot < numSlots; slot++) {
    if (activeSlots.contains(slot)) continue;
    expect(
      buffer[slot * stride],
      equals(padRe),
      reason: '${reason ?? "Skipped slot"} $slot corrupted (real)',
    );
    if (isComplex) {
      expect(
        buffer[slot * stride + 1],
        equals(padIm),
        reason: '${reason ?? "Skipped slot"} $slot corrupted (imag)',
      );
    }
  }
}

void expectUntouchedTriangle(
  List<double> actual,
  List<double> original,
  int n,
  MatrixLayout layout,
  Triangle updatedTriangle, {
  int? ld,
  bool isComplex = false,
  String? reason,
}) {
  final effectiveLd = ld ?? n;
  final stride = isComplex ? 2 : 1;
  for (var r = 0; r < n; r++) {
    for (var c = 0; c < n; c++) {
      final isOpposite = updatedTriangle == Triangle.upper ? r > c : r < c;
      if (!isOpposite) continue;
      final idx = matrixIndex(r, c, layout, effectiveLd) * stride;
      expect(
        actual[idx],
        equals(original[idx]),
        reason: '${reason ?? "Opposite triangle"} modified at ($r, $c) (real)',
      );
      if (isComplex) {
        expect(
          actual[idx + 1],
          equals(original[idx + 1]),
          reason:
              '${reason ?? "Opposite triangle"} modified at ($r, $c) (imag)',
        );
      }
    }
  }
}

void expectZeroedOppositeTriangle(
  List<double> matrix,
  int n,
  MatrixLayout layout,
  Triangle keptTriangle, {
  int? ld,
  bool isComplex = false,
  String? reason,
}) {
  final effectiveLd = ld ?? n;
  final stride = isComplex ? 2 : 1;
  for (var r = 0; r < n; r++) {
    for (var c = 0; c < n; c++) {
      final isOpposite = keptTriangle == Triangle.upper ? r > c : r < c;
      if (!isOpposite) continue;
      final idx = matrixIndex(r, c, layout, effectiveLd) * stride;
      expect(
        matrix[idx],
        equals(0.0),
        reason: '${reason ?? "Opposite triangle"} not zero at ($r, $c) (real)',
      );
      if (isComplex) {
        expect(
          matrix[idx + 1],
          equals(0.0),
          reason:
              '${reason ?? "Opposite triangle"} not zero at ($r, $c) (imag)',
        );
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Deterministic Seeded Generators
// ---------------------------------------------------------------------------

double _randSigned(math.Random rng, [double scale = 1.0]) =>
    (rng.nextDouble() * 2.0 - 1.0) * scale;

Float64List genVectorF64(int n, int seed, {double scale = 2.0}) {
  final rng = math.Random(seed);
  final out = Float64List(n);
  for (var i = 0; i < n; i++) {
    out[i] = _randSigned(rng, scale);
  }
  return out;
}

Float32List genVectorF32(int n, int seed, {double scale = 2.0}) =>
    Float32List.fromList(genVectorF64(n, seed, scale: scale));

Float64List genVectorC128(int n, int seed, {double scale = 2.0}) =>
    genVectorF64(2 * n, seed, scale: scale);

Float32List genVectorC64(int n, int seed, {double scale = 2.0}) =>
    Float32List.fromList(genVectorC128(n, seed, scale: scale));

Float64List genWellConditionedF64(
  int rows,
  int cols,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  double? diagBoost,
}) {
  final rng = math.Random(seed);
  final boost = diagBoost ?? (math.max(rows, cols) * 0.6 + 3.0);
  final compact = Float64List(rows * cols);
  final minLd = minLeadingDimension(rows, cols, layout);
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      var v = _randSigned(rng);
      if (r == c) v += boost;
      compact[matrixIndex(r, c, layout, minLd)] = v;
    }
  }
  if (ld == null || ld == minLd) return compact;
  return packWithPaddingF64(compact, rows, cols, layout, ld);
}

Float32List genWellConditionedF32(
  int rows,
  int cols,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  double? diagBoost,
}) => Float32List.fromList(
  genWellConditionedF64(
    rows,
    cols,
    seed,
    layout: layout,
    ld: ld,
    diagBoost: diagBoost,
  ),
);

Float64List genWellConditionedC128(
  int rows,
  int cols,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  double? diagBoost,
}) {
  final rng = math.Random(seed);
  final boost = diagBoost ?? (math.max(rows, cols) * 0.6 + 3.0);
  final compact = Float64List(2 * rows * cols);
  final minLd = minLeadingDimension(rows, cols, layout);
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      var re = _randSigned(rng);
      final im = _randSigned(rng);
      if (r == c) re += boost;
      final idx = matrixIndex(r, c, layout, minLd) * 2;
      compact[idx] = re;
      compact[idx + 1] = im;
    }
  }
  if (ld == null || ld == minLd) return compact;
  return packWithPaddingF64(compact, rows, cols, layout, ld, isComplex: true);
}

Float32List genWellConditionedC64(
  int rows,
  int cols,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  double? diagBoost,
}) => Float32List.fromList(
  genWellConditionedC128(
    rows,
    cols,
    seed,
    layout: layout,
    ld: ld,
    diagBoost: diagBoost,
  ),
);

Float64List genSpdF64(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  double alpha = 3.0,
}) {
  final rng = math.Random(seed);
  final b = Float64List(n * n);
  for (var i = 0; i < b.length; i++) {
    b[i] = _randSigned(rng, 0.5);
  }
  final compact = Float64List(n * n);
  for (var r = 0; r < n; r++) {
    for (var c = r; c < n; c++) {
      var sum = 0.0;
      for (var k = 0; k < n; k++) {
        sum += b[k * n + r] * b[k * n + c];
      }
      if (r == c) sum += alpha;
      compact[matrixIndex(r, c, layout, n)] = sum;
      compact[matrixIndex(c, r, layout, n)] = sum;
    }
  }
  if (ld == null || ld == n) return compact;
  return packWithPaddingF64(compact, n, n, layout, ld);
}

Float32List genSpdF32(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  double alpha = 3.0,
}) => Float32List.fromList(
  genSpdF64(n, seed, layout: layout, ld: ld, alpha: alpha),
);

Float64List genHpdC128(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  double alpha = 3.0,
}) {
  final rng = math.Random(seed);
  final b = Float64List(2 * n * n);
  for (var i = 0; i < b.length; i++) {
    b[i] = _randSigned(rng, 0.5);
  }
  final compact = Float64List(2 * n * n);
  for (var r = 0; r < n; r++) {
    for (var c = r; c < n; c++) {
      var re = 0.0;
      var im = 0.0;
      for (var k = 0; k < n; k++) {
        final bkrRe = b[(k * n + r) * 2];
        final bkrIm = b[(k * n + r) * 2 + 1];
        final bkcRe = b[(k * n + c) * 2];
        final bkcIm = b[(k * n + c) * 2 + 1];
        // conj(B[k, r]) * B[k, c]
        re += bkrRe * bkcRe + bkrIm * bkcIm;
        im += bkrRe * bkcIm - bkrIm * bkcRe;
      }
      if (r == c) {
        re += alpha;
        im = 0.0;
      }
      final idxRc = matrixIndex(r, c, layout, n) * 2;
      final idxCr = matrixIndex(c, r, layout, n) * 2;
      compact[idxRc] = re;
      compact[idxRc + 1] = im;
      compact[idxCr] = re;
      compact[idxCr + 1] = r == c ? 0.0 : -im;
    }
  }
  if (ld == null || ld == n) return compact;
  return packWithPaddingF64(compact, n, n, layout, ld, isComplex: true);
}

Float32List genHpdC64(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  double alpha = 3.0,
}) => Float32List.fromList(
  genHpdC128(n, seed, layout: layout, ld: ld, alpha: alpha),
);

Float64List genSymmetricIndefiniteF64(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) {
  final rng = math.Random(seed);
  final compact = Float64List(n * n);
  for (var r = 0; r < n; r++) {
    for (var c = r; c < n; c++) {
      final v = r == c
          ? (r == 0 ? -2.5 : (r.isEven ? -3.0 - r * 0.5 : 3.5 + r * 0.5))
          : _randSigned(rng, 0.4);
      compact[matrixIndex(r, c, layout, n)] = v;
      compact[matrixIndex(c, r, layout, n)] = v;
    }
  }
  if (ld == null || ld == n) return compact;
  return packWithPaddingF64(compact, n, n, layout, ld);
}

Float32List genSymmetricIndefiniteF32(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) => Float32List.fromList(
  genSymmetricIndefiniteF64(n, seed, layout: layout, ld: ld),
);

Float64List genHermitianIndefiniteC128(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) {
  final rng = math.Random(seed);
  final compact = Float64List(2 * n * n);
  for (var r = 0; r < n; r++) {
    for (var c = r; c < n; c++) {
      final re = r == c
          ? (r == 0 ? -2.5 : (r.isEven ? -3.0 - r * 0.5 : 3.5 + r * 0.5))
          : _randSigned(rng, 0.4);
      final im = r == c ? 0.0 : _randSigned(rng, 0.4);
      final idxRc = matrixIndex(r, c, layout, n) * 2;
      final idxCr = matrixIndex(c, r, layout, n) * 2;
      compact[idxRc] = re;
      compact[idxRc + 1] = im;
      compact[idxCr] = re;
      compact[idxCr + 1] = r == c ? 0.0 : -im;
    }
  }
  if (ld == null || ld == n) return compact;
  return packWithPaddingF64(compact, n, n, layout, ld, isComplex: true);
}

Float32List genHermitianIndefiniteC64(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) => Float32List.fromList(
  genHermitianIndefiniteC128(n, seed, layout: layout, ld: ld),
);

Float64List genTriangularF64(
  int n,
  int seed, {
  required Triangle triangle,
  Diagonal diag = Diagonal.nonUnit,
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  bool fillGarbageInIgnored = false,
}) {
  final rng = math.Random(seed);
  final compact = Float64List(n * n);
  for (var r = 0; r < n; r++) {
    for (var c = 0; c < n; c++) {
      final inTri = triangle == Triangle.upper ? r <= c : r >= c;
      double v;
      if (r == c) {
        if (diag == Diagonal.unit) {
          v = fillGarbageInIgnored ? sentinelReal : 1.0;
        } else {
          v = 2.0 + rng.nextDouble() * 2.0;
        }
      } else if (inTri) {
        v = _randSigned(rng, 0.8);
      } else {
        v = fillGarbageInIgnored ? sentinelReal : 0.0;
      }
      compact[matrixIndex(r, c, layout, n)] = v;
    }
  }
  if (ld == null || ld == n) return compact;
  return packWithPaddingF64(compact, n, n, layout, ld);
}

Float32List genTriangularF32(
  int n,
  int seed, {
  required Triangle triangle,
  Diagonal diag = Diagonal.nonUnit,
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  bool fillGarbageInIgnored = false,
}) => Float32List.fromList(
  genTriangularF64(
    n,
    seed,
    triangle: triangle,
    diag: diag,
    layout: layout,
    ld: ld,
    fillGarbageInIgnored: fillGarbageInIgnored,
  ),
);

Float64List genTriangularC128(
  int n,
  int seed, {
  required Triangle triangle,
  Diagonal diag = Diagonal.nonUnit,
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  bool fillGarbageInIgnored = false,
}) {
  final rng = math.Random(seed);
  final compact = Float64List(2 * n * n);
  for (var r = 0; r < n; r++) {
    for (var c = 0; c < n; c++) {
      final inTri = triangle == Triangle.upper ? r <= c : r >= c;
      double re;
      double im;
      if (r == c) {
        if (diag == Diagonal.unit) {
          re = fillGarbageInIgnored ? sentinelReal : 1.0;
          im = fillGarbageInIgnored ? sentinelImag : 0.0;
        } else {
          re = 2.0 + rng.nextDouble() * 2.0;
          im = _randSigned(rng, 0.5);
        }
      } else if (inTri) {
        re = _randSigned(rng, 0.8);
        im = _randSigned(rng, 0.8);
      } else {
        re = fillGarbageInIgnored ? sentinelReal : 0.0;
        im = fillGarbageInIgnored ? sentinelImag : 0.0;
      }
      final idx = matrixIndex(r, c, layout, n) * 2;
      compact[idx] = re;
      compact[idx + 1] = im;
    }
  }
  if (ld == null || ld == n) return compact;
  return packWithPaddingF64(compact, n, n, layout, ld, isComplex: true);
}

Float32List genTriangularC64(
  int n,
  int seed, {
  required Triangle triangle,
  Diagonal diag = Diagonal.nonUnit,
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  bool fillGarbageInIgnored = false,
}) => Float32List.fromList(
  genTriangularC128(
    n,
    seed,
    triangle: triangle,
    diag: diag,
    layout: layout,
    ld: ld,
    fillGarbageInIgnored: fillGarbageInIgnored,
  ),
);

Float64List genSingularF64(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) {
  if (n < 2) {
    final z = Float64List(n * n);
    if (ld == null || ld == n) return z;
    return packWithPaddingF64(z, n, n, layout, ld);
  }
  final compact = genWellConditionedF64(n, n, seed, layout: layout);
  for (var c = 0; c < n; c++) {
    compact[matrixIndex(n - 1, c, layout, n)] = 0.0;
  }
  if (ld == null || ld == n) return compact;
  return packWithPaddingF64(compact, n, n, layout, ld);
}

Float32List genSingularF32(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) => Float32List.fromList(genSingularF64(n, seed, layout: layout, ld: ld));

Float64List genSingularC128(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) {
  if (n < 2) {
    final z = Float64List(2 * n * n);
    if (ld == null || ld == n) return z;
    return packWithPaddingF64(z, n, n, layout, ld, isComplex: true);
  }
  final compact = genWellConditionedC128(n, n, seed, layout: layout);
  for (var c = 0; c < n; c++) {
    final dst = matrixIndex(n - 1, c, layout, n) * 2;
    compact[dst] = 0.0;
    compact[dst + 1] = 0.0;
  }
  if (ld == null || ld == n) return compact;
  return packWithPaddingF64(compact, n, n, layout, ld, isComplex: true);
}

Float32List genSingularC64(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) => Float32List.fromList(genSingularC128(n, seed, layout: layout, ld: ld));

Float64List genRankDeficientF64(
  int rows,
  int cols,
  int rank,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) {
  final u = genWellConditionedF64(rows, rank, seed, diagBoost: 2.5);
  final v = genWellConditionedF64(rank, cols, seed + 17, diagBoost: 2.5);
  final prodRow = matMul(u, rows, rank, v, cols);
  final compact = layout == MatrixLayout.rowMajor
      ? prodRow
      : convertLayout(
          prodRow,
          rows,
          cols,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
        );
  final minLd = minLeadingDimension(rows, cols, layout);
  if (ld == null || ld == minLd) return compact;
  return packWithPaddingF64(compact, rows, cols, layout, ld);
}

Float32List genRankDeficientF32(
  int rows,
  int cols,
  int rank,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) => Float32List.fromList(
  genRankDeficientF64(rows, cols, rank, seed, layout: layout, ld: ld),
);

Float64List genRankDeficientC128(
  int rows,
  int cols,
  int rank,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) {
  final u = genWellConditionedC128(rows, rank, seed, diagBoost: 2.5);
  final v = genWellConditionedC128(rank, cols, seed + 23, diagBoost: 2.5);
  final prodRow = matMul(u, rows, rank, v, cols, isComplex: true);
  final compact = layout == MatrixLayout.rowMajor
      ? prodRow
      : convertLayout(
          prodRow,
          rows,
          cols,
          MatrixLayout.rowMajor,
          MatrixLayout.colMajor,
          isComplex: true,
        );
  final minLd = minLeadingDimension(rows, cols, layout);
  if (ld == null || ld == minLd) return compact;
  return packWithPaddingF64(compact, rows, cols, layout, ld, isComplex: true);
}

Float32List genRankDeficientC64(
  int rows,
  int cols,
  int rank,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
}) => Float32List.fromList(
  genRankDeficientC128(rows, cols, rank, seed, layout: layout, ld: ld),
);

Float64List _householderOrthogonal(int n, int seed) {
  final rng = math.Random(seed);
  var q = Float64List(n * n);
  for (var i = 0; i < n; i++) {
    q[i * n + i] = 1.0;
  }
  final reflectors = math.min(n, 3);
  for (var r = 0; r < reflectors; r++) {
    final v = Float64List(n);
    var normSq = 0.0;
    for (var i = 0; i < n; i++) {
      v[i] = _randSigned(rng);
      normSq += v[i] * v[i];
    }
    if (normSq < 1e-12) continue;
    final h = Float64List(n * n);
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        h[i * n + j] = (i == j ? 1.0 : 0.0) - 2.0 * v[i] * v[j] / normSq;
      }
    }
    q = matMul(h, n, n, q, n);
  }
  return q;
}

Float64List _householderUnitary(int n, int seed) {
  final rng = math.Random(seed);
  var q = Float64List(2 * n * n);
  for (var i = 0; i < n; i++) {
    q[(i * n + i) * 2] = 1.0;
  }
  final reflectors = math.min(n, 3);
  for (var r = 0; r < reflectors; r++) {
    final v = Float64List(2 * n);
    var normSq = 0.0;
    for (var i = 0; i < n; i++) {
      final re = _randSigned(rng);
      final im = _randSigned(rng);
      v[2 * i] = re;
      v[2 * i + 1] = im;
      normSq += re * re + im * im;
    }
    if (normSq < 1e-12) continue;
    final h = Float64List(2 * n * n);
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        // I - 2 v v^H / ||v||^2
        final viRe = v[2 * i];
        final viIm = v[2 * i + 1];
        final vjRe = v[2 * j];
        final vjIm = -v[2 * j + 1]; // conj(v[j])
        final prodRe = viRe * vjRe - viIm * vjIm;
        final prodIm = viRe * vjIm + viIm * vjRe;
        final idx = (i * n + j) * 2;
        h[idx] = (i == j ? 1.0 : 0.0) - 2.0 * prodRe / normSq;
        h[idx + 1] = -2.0 * prodIm / normSq;
      }
    }
    q = matMul(h, n, n, q, n, isComplex: true);
  }
  return q;
}

/// Generates a real dense non-symmetric matrix with guaranteed complex conjugate
/// eigenvalue pairs via orthogonal similarity `Q * B * Q^T`.
Float64List genNonSymmetricComplexEigsF64(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
}) {
  final b = Float64List(n * n);
  var i = 0;
  var pairIdx = 0;
  while (i + 1 < n) {
    final aVal = (pairIdx.isEven ? 1.5 : -1.25) + 0.4 * pairIdx;
    final bVal = 2.0 + 0.75 * pairIdx;
    b[i * n + i] = aVal;
    b[i * n + (i + 1)] = -bVal;
    b[(i + 1) * n + i] = bVal;
    b[(i + 1) * n + (i + 1)] = aVal;
    i += 2;
    pairIdx++;
  }
  if (i < n) {
    b[i * n + i] = 3.25;
  }
  final q = _householderOrthogonal(n, seed);
  final qt = conjTranspose(q, n, n);
  final aRow = matMul(matMul(q, n, n, b, n), n, n, qt, n);
  if (layout == MatrixLayout.rowMajor) return aRow;
  return convertLayout(
    aRow,
    n,
    n,
    MatrixLayout.rowMajor,
    MatrixLayout.colMajor,
  );
}

Float32List genNonSymmetricComplexEigsF32(
  int n,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
}) => Float32List.fromList(
  genNonSymmetricComplexEigsF64(n, seed, layout: layout),
);

/// Generates a real symmetric (or non-symmetric diagonalizable) matrix with
/// exact specified (possibly repeated) [eigenvalues].
Float64List genRepeatedEigMatrixF64(
  List<double> eigenvalues,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  bool symmetric = true,
}) {
  final n = eigenvalues.length;
  final d = Float64List(n * n);
  for (var i = 0; i < n; i++) {
    d[i * n + i] = eigenvalues[i];
  }
  final q = _householderOrthogonal(n, seed);
  final qt = conjTranspose(q, n, n);
  Float64List aRow;
  if (symmetric) {
    aRow = matMul(matMul(q, n, n, d, n), n, n, qt, n);
    // Enforce exact symmetry.
    for (var r = 0; r < n; r++) {
      for (var c = r + 1; c < n; c++) {
        final avg = 0.5 * (aRow[r * n + c] + aRow[c * n + r]);
        aRow[r * n + c] = avg;
        aRow[c * n + r] = avg;
      }
    }
  } else {
    // Upper-triangular well-conditioned shear S = I + 0.25 * U, S^-1 exact via back-sub.
    final s = Float64List(n * n);
    final sInv = Float64List(n * n);
    for (var i = 0; i < n; i++) {
      s[i * n + i] = 1.0;
      sInv[i * n + i] = 1.0;
      if (i + 1 < n) {
        s[i * n + (i + 1)] = 0.35;
      }
    }
    // Exact inverse of bidiagonal unit upper triangular matrix: (-0.35)^(j-i).
    for (var i = 0; i < n; i++) {
      var p = 1.0;
      for (var j = i; j < n; j++) {
        sInv[i * n + j] = p;
        p *= -0.35;
      }
    }
    final t = matMul(q, n, n, s, n);
    final tInv = matMul(sInv, n, n, qt, n);
    aRow = matMul(matMul(t, n, n, d, n), n, n, tInv, n);
  }
  if (layout == MatrixLayout.rowMajor) return aRow;
  return convertLayout(
    aRow,
    n,
    n,
    MatrixLayout.rowMajor,
    MatrixLayout.colMajor,
  );
}

Float32List genRepeatedEigMatrixF32(
  List<double> eigenvalues,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  bool symmetric = true,
}) => Float32List.fromList(
  genRepeatedEigMatrixF64(
    eigenvalues,
    seed,
    layout: layout,
    symmetric: symmetric,
  ),
);

/// Generates a complex Hermitian matrix with exact specified real [eigenvalues].
Float64List genRepeatedEigMatrixC128(
  List<double> eigenvalues,
  int seed, {
  MatrixLayout layout = MatrixLayout.rowMajor,
}) {
  final n = eigenvalues.length;
  final d = Float64List(2 * n * n);
  for (var i = 0; i < n; i++) {
    d[(i * n + i) * 2] = eigenvalues[i];
  }
  final q = _householderUnitary(n, seed);
  final qh = conjTranspose(q, n, n, isComplex: true);
  final aRow = matMul(
    matMul(q, n, n, d, n, isComplex: true),
    n,
    n,
    qh,
    n,
    isComplex: true,
  );
  // Enforce exact Hermitian symmetry.
  for (var r = 0; r < n; r++) {
    aRow[(r * n + r) * 2 + 1] = 0.0;
    for (var c = r + 1; c < n; c++) {
      final idxRc = (r * n + c) * 2;
      final idxCr = (c * n + r) * 2;
      final re = 0.5 * (aRow[idxRc] + aRow[idxCr]);
      final im = 0.5 * (aRow[idxRc + 1] - aRow[idxCr + 1]);
      aRow[idxRc] = re;
      aRow[idxRc + 1] = im;
      aRow[idxCr] = re;
      aRow[idxCr + 1] = -im;
    }
  }
  if (layout == MatrixLayout.rowMajor) return aRow;
  return convertLayout(
    aRow,
    n,
    n,
    MatrixLayout.rowMajor,
    MatrixLayout.colMajor,
    isComplex: true,
  );
}

// ---------------------------------------------------------------------------
// Elementwise & Norm Comparisons
// ---------------------------------------------------------------------------

double _hypot(double a, double b) {
  final aa = a.abs();
  final bb = b.abs();
  final m = math.max(aa, bb);
  if (m == 0.0 || !m.isFinite) return m;
  final ra = aa / m;
  final rb = bb / m;
  return m * math.sqrt(ra * ra + rb * rb);
}

void expectClose(
  double actual,
  double expected, {
  double tol = tolF64,
  String? reason,
}) {
  expect(
    actual.isFinite,
    isTrue,
    reason: '${reason ?? "Value"} is non-finite: $actual',
  );
  final diff = (actual - expected).abs();
  final bound = tol * math.max(1.0, expected.abs());
  expect(
    diff,
    lessThanOrEqualTo(bound),
    reason:
        '${reason ?? "Mismatch"}: actual=$actual expected=$expected '
        'diff=$diff bound=$bound (tol=$tol)',
  );
}

void expectCloseComplex(
  double actualRe,
  double actualIm,
  double expectedRe,
  double expectedIm, {
  double tol = tolC128,
  String? reason,
}) {
  expect(actualRe.isFinite && actualIm.isFinite, isTrue, reason: reason);
  final diff = _hypot(actualRe - expectedRe, actualIm - expectedIm);
  final bound = tol * math.max(1.0, _hypot(expectedRe, expectedIm));
  expect(
    diff,
    lessThanOrEqualTo(bound),
    reason:
        '${reason ?? "Complex mismatch"}: actual=($actualRe, $actualIm) '
        'expected=($expectedRe, $expectedIm) diff=$diff bound=$bound',
  );
}

void expectCloseList(
  List<double> actual,
  List<double> expected, {
  double tol = tolF64,
  String? reason,
}) {
  expect(
    actual.length,
    equals(expected.length),
    reason: '${reason ?? "List"} length mismatch',
  );
  var diffSq = 0.0;
  var expSq = 0.0;
  var maxAbsExp = 0.0;
  for (var i = 0; i < expected.length; i++) {
    expect(
      actual[i].isFinite,
      isTrue,
      reason: '${reason ?? "List"}[$i] is non-finite: ${actual[i]}',
    );
    final e = expected[i];
    final d = actual[i] - e;
    diffSq += d * d;
    expSq += e * e;
    if (e.abs() > maxAbsExp) maxAbsExp = e.abs();
  }
  final relL2 = math.sqrt(diffSq) / math.max(1.0, math.sqrt(expSq));
  expect(
    relL2,
    lessThanOrEqualTo(tol),
    reason: '${reason ?? "List"} relative L2 error $relL2 > $tol',
  );
  for (var i = 0; i < expected.length; i++) {
    final bound = tol * math.max(1.0, math.max(expected[i].abs(), maxAbsExp));
    final diff = (actual[i] - expected[i]).abs();
    expect(
      diff,
      lessThanOrEqualTo(bound),
      reason:
          '${reason ?? "List"}[$i]: actual=${actual[i]} expected=${expected[i]} '
          'diff=$diff bound=$bound',
    );
  }
}

void expectCloseComplexList(
  List<double> actual,
  List<double> expected, {
  double tol = tolC128,
  String? reason,
}) {
  expect(
    actual.length,
    equals(expected.length),
    reason: '${reason ?? "Complex list"} length mismatch',
  );
  expect(
    actual.length.isEven,
    isTrue,
    reason: 'Complex list must have even length',
  );
  final n = actual.length ~/ 2;
  var diffSq = 0.0;
  var expSq = 0.0;
  var maxMagExp = 0.0;
  for (var i = 0; i < n; i++) {
    final aRe = actual[2 * i];
    final aIm = actual[2 * i + 1];
    final eRe = expected[2 * i];
    final eIm = expected[2 * i + 1];
    expect(
      aRe.isFinite && aIm.isFinite,
      isTrue,
      reason: '${reason ?? "Complex"}[$i] non-finite',
    );
    final dRe = aRe - eRe;
    final dIm = aIm - eIm;
    diffSq += dRe * dRe + dIm * dIm;
    final eMagSq = eRe * eRe + eIm * eIm;
    expSq += eMagSq;
    final eMag = math.sqrt(eMagSq);
    if (eMag > maxMagExp) maxMagExp = eMag;
  }
  final relFrob = math.sqrt(diffSq) / math.max(1.0, math.sqrt(expSq));
  expect(
    relFrob,
    lessThanOrEqualTo(tol),
    reason:
        '${reason ?? "Complex list"} relative Frobenius error $relFrob > $tol',
  );
  for (var i = 0; i < n; i++) {
    final d = _hypot(
      actual[2 * i] - expected[2 * i],
      actual[2 * i + 1] - expected[2 * i + 1],
    );
    final eMag = _hypot(expected[2 * i], expected[2 * i + 1]);
    final bound = tol * math.max(1.0, math.max(eMag, maxMagExp));
    expect(
      d,
      lessThanOrEqualTo(bound),
      reason: '${reason ?? "Complex list"}[$i] magnitude diff $d > $bound',
    );
  }
}

// ---------------------------------------------------------------------------
// Pure-Dart Double-Precision Matrix Primitives
// ---------------------------------------------------------------------------

double frobeniusNorm(
  List<double> a,
  int rows,
  int cols, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  bool isComplex = false,
}) {
  final effectiveLd = ld ?? minLeadingDimension(rows, cols, layout);
  final stride = isComplex ? 2 : 1;
  var sumSq = 0.0;
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      final idx = matrixIndex(r, c, layout, effectiveLd) * stride;
      final re = a[idx];
      sumSq += re * re;
      if (isComplex) {
        final im = a[idx + 1];
        sumSq += im * im;
      }
    }
  }
  return math.sqrt(sumSq);
}

Float64List matMul(
  List<double> a,
  int m,
  int k,
  List<double> b,
  int n, {
  MatrixLayout layoutA = MatrixLayout.rowMajor,
  MatrixLayout layoutB = MatrixLayout.rowMajor,
  MatrixLayout layoutOut = MatrixLayout.rowMajor,
  int? ldA,
  int? ldB,
  bool isComplex = false,
}) {
  final effLdA = ldA ?? minLeadingDimension(m, k, layoutA);
  final effLdB = ldB ?? minLeadingDimension(k, n, layoutB);
  final outLd = minLeadingDimension(m, n, layoutOut);
  final stride = isComplex ? 2 : 1;
  final out = Float64List(m * n * stride);
  if (!isComplex) {
    for (var r = 0; r < m; r++) {
      for (var c = 0; c < n; c++) {
        var sum = 0.0;
        for (var p = 0; p < k; p++) {
          sum +=
              a[matrixIndex(r, p, layoutA, effLdA)] *
              b[matrixIndex(p, c, layoutB, effLdB)];
        }
        out[matrixIndex(r, c, layoutOut, outLd)] = sum;
      }
    }
  } else {
    for (var r = 0; r < m; r++) {
      for (var c = 0; c < n; c++) {
        var re = 0.0;
        var im = 0.0;
        for (var p = 0; p < k; p++) {
          final ia = matrixIndex(r, p, layoutA, effLdA) * 2;
          final ib = matrixIndex(p, c, layoutB, effLdB) * 2;
          final aRe = a[ia];
          final aIm = a[ia + 1];
          final bRe = b[ib];
          final bIm = b[ib + 1];
          re += aRe * bRe - aIm * bIm;
          im += aRe * bIm + aIm * bRe;
        }
        final io = matrixIndex(r, c, layoutOut, outLd) * 2;
        out[io] = re;
        out[io + 1] = im;
      }
    }
  }
  return out;
}

Float64List conjTranspose(
  List<double> a,
  int rows,
  int cols, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  bool isComplex = false,
}) {
  final effLd = ld ?? minLeadingDimension(rows, cols, layout);
  final outLd = minLeadingDimension(cols, rows, layout);
  final stride = isComplex ? 2 : 1;
  final out = Float64List(rows * cols * stride);
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      final src = matrixIndex(r, c, layout, effLd) * stride;
      final dst = matrixIndex(c, r, layout, outLd) * stride;
      out[dst] = a[src];
      if (isComplex) {
        out[dst + 1] = -a[src + 1];
      }
    }
  }
  return out;
}

Float64List scaleColumnsByDiag(
  List<double> a,
  int rows,
  int cols,
  List<double> diag, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  bool isComplex = false,
  bool diagIsComplex = false,
}) {
  final ld = minLeadingDimension(rows, cols, layout);
  final stride = isComplex ? 2 : 1;
  final out = Float64List(rows * cols * stride);
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      final idx = matrixIndex(r, c, layout, ld) * stride;
      if (!isComplex) {
        out[idx] = a[idx] * diag[c];
      } else if (!diagIsComplex) {
        final d = diag[c];
        out[idx] = a[idx] * d;
        out[idx + 1] = a[idx + 1] * d;
      } else {
        final aRe = a[idx];
        final aIm = a[idx + 1];
        final dRe = diag[2 * c];
        final dIm = diag[2 * c + 1];
        out[idx] = aRe * dRe - aIm * dIm;
        out[idx + 1] = aRe * dIm + aIm * dRe;
      }
    }
  }
  return out;
}

/// Applies 1-based Fortran sequential row swaps from LAPACK `getrf` `ipiv`.
Float64List applyLapackRowPivots(
  List<double> a,
  int m,
  int n,
  List<int> ipiv, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  bool isComplex = false,
}) {
  final effLd = ld ?? minLeadingDimension(m, n, layout);
  final out = extractActiveSubmatrix(
    a,
    m,
    n,
    layout,
    effLd,
    isComplex: isComplex,
  );
  final minLd = minLeadingDimension(m, n, layout);
  final stride = isComplex ? 2 : 1;
  for (var i = 0; i < ipiv.length; i++) {
    final target = ipiv[i] - 1;
    if (target == i) continue;
    for (var c = 0; c < n; c++) {
      final idxA = matrixIndex(i, c, layout, minLd) * stride;
      final idxB = matrixIndex(target, c, layout, minLd) * stride;
      final tmpRe = out[idxA];
      out[idxA] = out[idxB];
      out[idxB] = tmpRe;
      if (isComplex) {
        final tmpIm = out[idxA + 1];
        out[idxA + 1] = out[idxB + 1];
        out[idxB + 1] = tmpIm;
      }
    }
  }
  return out;
}

/// Splits packed `getrf` output (`m x n`) into unit-lower `L` (`m x k`) and
/// upper-trapezoidal `U` (`k x n`), where `k = min(m, n)`.
({Float64List l, Float64List u}) splitLuFactors(
  List<double> lu,
  int m,
  int n, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  bool isComplex = false,
}) {
  final effLd = ld ?? minLeadingDimension(m, n, layout);
  final k = math.min(m, n);
  final stride = isComplex ? 2 : 1;
  final lLd = minLeadingDimension(m, k, layout);
  final uLd = minLeadingDimension(k, n, layout);
  final l = Float64List(m * k * stride);
  final u = Float64List(k * n * stride);
  for (var r = 0; r < m; r++) {
    for (var c = 0; c < k; c++) {
      final dst = matrixIndex(r, c, layout, lLd) * stride;
      if (r == c) {
        l[dst] = 1.0;
      } else if (r > c) {
        final src = matrixIndex(r, c, layout, effLd) * stride;
        l[dst] = lu[src];
        if (isComplex) l[dst + 1] = lu[src + 1];
      }
    }
  }
  for (var r = 0; r < k; r++) {
    for (var c = r; c < n; c++) {
      final src = matrixIndex(r, c, layout, effLd) * stride;
      final dst = matrixIndex(r, c, layout, uLd) * stride;
      u[dst] = lu[src];
      if (isComplex) u[dst + 1] = lu[src + 1];
    }
  }
  return (l: l, u: u);
}

/// Unpacks real `LAPACKE_*geev` right eigenvectors into an interleaved complex
/// `n x n` row-major matrix, respecting `layout` and `ldvr`.
Float64List unpackRealGeevEigenvectors(
  List<double> vrReal,
  List<double> wi,
  int n, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ldvr,
}) {
  final effLd = ldvr ?? n;
  final out = Float64List(2 * n * n);
  var j = 0;
  while (j < n) {
    if (wi[j] == 0.0 || j + 1 >= n) {
      for (var r = 0; r < n; r++) {
        final dst = (r * n + j) * 2;
        out[dst] = vrReal[matrixIndex(r, j, layout, effLd)];
        out[dst + 1] = 0.0;
      }
      j += 1;
    } else {
      for (var r = 0; r < n; r++) {
        final re = vrReal[matrixIndex(r, j, layout, effLd)];
        final im = vrReal[matrixIndex(r, j + 1, layout, effLd)];
        final dst1 = (r * n + j) * 2;
        final dst2 = (r * n + j + 1) * 2;
        out[dst1] = re;
        out[dst1 + 1] = im;
        out[dst2] = re;
        out[dst2 + 1] = -im;
      }
      j += 2;
    }
  }
  return out;
}

Float64List _subtractMatrices(
  List<double> a,
  List<double> b,
  int rows,
  int cols, {
  MatrixLayout layoutA = MatrixLayout.rowMajor,
  MatrixLayout layoutB = MatrixLayout.rowMajor,
  int? ldA,
  int? ldB,
  bool isComplex = false,
}) {
  final effLdA = ldA ?? minLeadingDimension(rows, cols, layoutA);
  final effLdB = ldB ?? minLeadingDimension(rows, cols, layoutB);
  final stride = isComplex ? 2 : 1;
  final out = Float64List(rows * cols * stride);
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      final ia = matrixIndex(r, c, layoutA, effLdA) * stride;
      final ib = matrixIndex(r, c, layoutB, effLdB) * stride;
      final io = (r * cols + c) * stride;
      out[io] = a[ia] - b[ib];
      if (isComplex) {
        out[io + 1] = a[ia + 1] - b[ib + 1];
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 11 Algebraic & Spectral Invariant Verifiers
// ---------------------------------------------------------------------------

/// 1. Asserts `||P*A - L*U||_F / max(1, ||A||_F) <= tol`.
double expectLuReconstruction(
  List<double> origA,
  List<double> lu,
  List<int> ipiv,
  int m,
  int n, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ldA,
  int? ldLu,
  bool isComplex = false,
  double tol = tolF64,
  String? reason,
}) {
  final k = math.min(m, n);
  final pa = applyLapackRowPivots(
    origA,
    m,
    n,
    ipiv,
    layout: layout,
    ld: ldA,
    isComplex: isComplex,
  );
  final factors = splitLuFactors(
    lu,
    m,
    n,
    layout: layout,
    ld: ldLu,
    isComplex: isComplex,
  );
  final prod = matMul(
    factors.l,
    m,
    k,
    factors.u,
    n,
    layoutA: layout,
    layoutB: layout,
    layoutOut: layout,
    isComplex: isComplex,
  );
  final diff = _subtractMatrices(
    pa,
    prod,
    m,
    n,
    layoutA: layout,
    layoutB: layout,
    isComplex: isComplex,
  );
  final normA = frobeniusNorm(
    origA,
    m,
    n,
    layout: layout,
    ld: ldA,
    isComplex: isComplex,
  );
  final residual =
      frobeniusNorm(diff, m, n, isComplex: isComplex) / math.max(1.0, normA);
  expect(
    residual,
    lessThanOrEqualTo(tol),
    reason:
        '${reason ?? "LU reconstruction"} ||PA - LU||_F / ||A||_F = $residual > $tol',
  );
  return residual;
}

/// 2. Asserts `||A*X - B||_F / max(1, ||A||_F * ||X||_F + ||B||_F) <= tol`.
double expectLinearResidual(
  List<double> a,
  List<double> x,
  List<double> b,
  int n,
  int nrhs, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ldA,
  int? ldX,
  int? ldB,
  bool isComplex = false,
  double tol = tolF64,
  String? reason,
}) {
  final ax = matMul(
    a,
    n,
    n,
    x,
    nrhs,
    layoutA: layout,
    layoutB: layout,
    layoutOut: MatrixLayout.rowMajor,
    ldA: ldA,
    ldB: ldX,
    isComplex: isComplex,
  );
  final diff = _subtractMatrices(
    ax,
    b,
    n,
    nrhs,
    layoutA: MatrixLayout.rowMajor,
    layoutB: layout,
    ldB: ldB,
    isComplex: isComplex,
  );
  final normA = frobeniusNorm(
    a,
    n,
    n,
    layout: layout,
    ld: ldA,
    isComplex: isComplex,
  );
  final normX = frobeniusNorm(
    x,
    n,
    nrhs,
    layout: layout,
    ld: ldX,
    isComplex: isComplex,
  );
  final normB = frobeniusNorm(
    b,
    n,
    nrhs,
    layout: layout,
    ld: ldB,
    isComplex: isComplex,
  );
  final denom = math.max(1.0, normA * normX + normB);
  final residual = frobeniusNorm(diff, n, nrhs, isComplex: isComplex) / denom;
  expect(
    residual,
    lessThanOrEqualTo(tol),
    reason: '${reason ?? "Linear residual"} = $residual > $tol',
  );
  return residual;
}

/// 3. Asserts both `||A * A^-1 - I||_F` and `||A^-1 * A - I||_F` normalized residuals `<= tol`.
void expectInverseResiduals(
  List<double> a,
  List<double> aInv,
  int n, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ldA,
  int? ldInv,
  bool isComplex = false,
  double tol = tolF64,
  String? reason,
}) {
  final normA = frobeniusNorm(
    a,
    n,
    n,
    layout: layout,
    ld: ldA,
    isComplex: isComplex,
  );
  final normInv = frobeniusNorm(
    aInv,
    n,
    n,
    layout: layout,
    ld: ldInv,
    isComplex: isComplex,
  );
  final denom = math.max(1.0, normA * normInv);
  final stride = isComplex ? 2 : 1;
  final eye = Float64List(n * n * stride);
  for (var i = 0; i < n; i++) {
    eye[(i * n + i) * stride] = 1.0;
  }

  final right = matMul(
    a,
    n,
    n,
    aInv,
    n,
    layoutA: layout,
    layoutB: layout,
    ldA: ldA,
    ldB: ldInv,
    isComplex: isComplex,
  );
  final left = matMul(
    aInv,
    n,
    n,
    a,
    n,
    layoutA: layout,
    layoutB: layout,
    ldA: ldInv,
    ldB: ldA,
    isComplex: isComplex,
  );
  final rightDiff = _subtractMatrices(right, eye, n, n, isComplex: isComplex);
  final leftDiff = _subtractMatrices(left, eye, n, n, isComplex: isComplex);
  final rightRes = frobeniusNorm(rightDiff, n, n, isComplex: isComplex) / denom;
  final leftRes = frobeniusNorm(leftDiff, n, n, isComplex: isComplex) / denom;
  expect(
    rightRes,
    lessThanOrEqualTo(tol),
    reason:
        '${reason ?? "Inverse"} ||A*A^-1 - I||_F / denom = $rightRes > $tol',
  );
  expect(
    leftRes,
    lessThanOrEqualTo(tol),
    reason: '${reason ?? "Inverse"} ||A^-1*A - I||_F / denom = $leftRes > $tol',
  );
}

/// 4. Asserts Cholesky diagonal positivity, optional opposite-triangle zeroing,
/// and `||A - L*L^H||_F / max(1, ||A||_F) <= tol` (Lower) or `U^H*U` (Upper).
double expectCholeskyReconstruction(
  List<double> origA,
  List<double> factor,
  int n, {
  required Triangle triangle,
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ldA,
  int? ldFactor,
  bool isComplex = false,
  bool checkZeroedOpposite = true,
  double tol = tolF64,
  String? reason,
}) {
  final effLdF = ldFactor ?? n;
  final stride = isComplex ? 2 : 1;
  if (checkZeroedOpposite) {
    expectZeroedOppositeTriangle(
      factor,
      n,
      layout,
      triangle,
      ld: effLdF,
      isComplex: isComplex,
      reason: reason,
    );
  }
  final masked = Float64List(n * n * stride);
  for (var r = 0; r < n; r++) {
    final diagIdx = matrixIndex(r, r, layout, effLdF) * stride;
    expect(
      factor[diagIdx],
      greaterThan(0.0),
      reason: '${reason ?? "Cholesky"} diagonal($r) must be > 0',
    );
    if (isComplex) {
      expect(
        factor[diagIdx + 1].abs(),
        lessThanOrEqualTo(tol),
        reason: '${reason ?? "Cholesky"} diagonal($r) imag must be ~0',
      );
    }
    for (var c = 0; c < n; c++) {
      final keep = triangle == Triangle.lower ? r >= c : r <= c;
      if (!keep) continue;
      final src = matrixIndex(r, c, layout, effLdF) * stride;
      final dst = (r * n + c) * stride;
      masked[dst] = factor[src];
      if (isComplex) masked[dst + 1] = factor[src + 1];
    }
  }
  final maskedH = conjTranspose(masked, n, n, isComplex: isComplex);
  final recon = triangle == Triangle.lower
      ? matMul(masked, n, n, maskedH, n, isComplex: isComplex)
      : matMul(maskedH, n, n, masked, n, isComplex: isComplex);
  final diff = _subtractMatrices(
    origA,
    recon,
    n,
    n,
    layoutA: layout,
    layoutB: MatrixLayout.rowMajor,
    ldA: ldA,
    isComplex: isComplex,
  );
  final normA = frobeniusNorm(
    origA,
    n,
    n,
    layout: layout,
    ld: ldA,
    isComplex: isComplex,
  );
  final residual =
      frobeniusNorm(diff, n, n, isComplex: isComplex) / math.max(1.0, normA);
  expect(
    residual,
    lessThanOrEqualTo(tol),
    reason:
        '${reason ?? "Cholesky"} reconstruction residual = $residual > $tol',
  );
  return residual;
}

/// 5. Asserts `||Q^H*Q - I_cols||_F <= tol` (or `||Q*Q^H - I_rows||_F <= tol` when [checkRows]).
double expectOrthogonalOrUnitary(
  List<double> q,
  int rows,
  int cols, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ld,
  bool isComplex = false,
  bool checkRows = false,
  double tol = tolF64,
  String? reason,
}) {
  final effLd = ld ?? minLeadingDimension(rows, cols, layout);
  final qRow = layout == MatrixLayout.rowMajor
      ? extractActiveSubmatrix(
          q,
          rows,
          cols,
          layout,
          effLd,
          isComplex: isComplex,
        )
      : convertLayout(
          q,
          rows,
          cols,
          layout,
          MatrixLayout.rowMajor,
          fromLd: effLd,
          isComplex: isComplex,
        );
  final qH = conjTranspose(qRow, rows, cols, isComplex: isComplex);
  final dim = checkRows ? rows : cols;
  final gram = checkRows
      ? matMul(qRow, rows, cols, qH, rows, isComplex: isComplex)
      : matMul(qH, cols, rows, qRow, cols, isComplex: isComplex);
  final stride = isComplex ? 2 : 1;
  final eye = Float64List(dim * dim * stride);
  for (var i = 0; i < dim; i++) {
    eye[(i * dim + i) * stride] = 1.0;
  }
  final diff = _subtractMatrices(gram, eye, dim, dim, isComplex: isComplex);
  final err = frobeniusNorm(diff, dim, dim, isComplex: isComplex);
  expect(
    err,
    lessThanOrEqualTo(tol),
    reason: '${reason ?? "Orthonormality"} error $err > $tol',
  );
  return err;
}

/// 6. Verifies QR orthonormality, upper-triangular R, and `A == Q*R`.
void expectQrInvariants(
  List<double> origA,
  List<double> q,
  List<double> r,
  int m,
  int n, {
  bool full = false,
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ldA,
  int? ldQ,
  int? ldR,
  bool isComplex = false,
  double tol = tolF64,
  String? reason,
}) {
  final qCols = full ? m : math.min(m, n);
  final rRows = qCols;
  expectOrthogonalOrUnitary(
    q,
    m,
    qCols,
    layout: layout,
    ld: ldQ,
    isComplex: isComplex,
    tol: tol,
    reason: '${reason ?? "QR"} Q orthonormality',
  );
  final effLdR = ldR ?? minLeadingDimension(rRows, n, layout);
  final stride = isComplex ? 2 : 1;
  for (var row = 0; row < rRows; row++) {
    for (var col = 0; col < math.min(row, n); col++) {
      final idx = matrixIndex(row, col, layout, effLdR) * stride;
      expect(
        r[idx].abs(),
        lessThanOrEqualTo(tol),
        reason: '${reason ?? "QR"} R[$row,$col] strict lower non-zero (real)',
      );
      if (isComplex) {
        expect(
          r[idx + 1].abs(),
          lessThanOrEqualTo(tol),
          reason: '${reason ?? "QR"} R[$row,$col] strict lower non-zero (imag)',
        );
      }
    }
  }
  final qrProd = matMul(
    q,
    m,
    qCols,
    r,
    n,
    layoutA: layout,
    layoutB: layout,
    ldA: ldQ,
    ldB: ldR,
    isComplex: isComplex,
  );
  final diff = _subtractMatrices(
    origA,
    qrProd,
    m,
    n,
    layoutA: layout,
    layoutB: MatrixLayout.rowMajor,
    ldA: ldA,
    isComplex: isComplex,
  );
  final normA = frobeniusNorm(
    origA,
    m,
    n,
    layout: layout,
    ld: ldA,
    isComplex: isComplex,
  );
  final res =
      frobeniusNorm(diff, m, n, isComplex: isComplex) / math.max(1.0, normA);
  expect(
    res,
    lessThanOrEqualTo(tol),
    reason: '${reason ?? "QR"} ||A - QR||_F / ||A||_F = $res > $tol',
  );
}

/// 7. Verifies SVD singular value monotonicity, U/VT orthonormality, and reconstruction.
void expectSvdInvariants(
  List<double> origA,
  List<double> u,
  List<double> s,
  List<double> vt,
  int m,
  int n, {
  bool fullMatrices = true,
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ldA,
  int? ldU,
  int? ldVt,
  bool isComplex = false,
  double tol = tolF64,
  String? reason,
}) {
  final k = math.min(m, n);
  expect(
    s.length,
    equals(k),
    reason: '${reason ?? "SVD"} singular value count',
  );
  for (var i = 0; i < k; i++) {
    expect(s[i].isFinite, isTrue);
    expect(
      s[i],
      greaterThanOrEqualTo(-tol),
      reason: '${reason ?? "SVD"} s[$i]=${s[i]} negative',
    );
    if (i > 0) {
      expect(
        s[i - 1],
        greaterThanOrEqualTo(s[i] - tol),
        reason: '${reason ?? "SVD"} singular values not descending at $i',
      );
    }
  }
  final uCols = fullMatrices ? m : k;
  final vtRows = fullMatrices ? n : k;
  expectOrthogonalOrUnitary(
    u,
    m,
    uCols,
    layout: layout,
    ld: ldU,
    isComplex: isComplex,
    checkRows: false,
    tol: tol,
    reason: '${reason ?? "SVD"} U orthonormality',
  );
  expectOrthogonalOrUnitary(
    vt,
    vtRows,
    n,
    layout: layout,
    ld: ldVt,
    isComplex: isComplex,
    checkRows: true,
    tol: tol,
    reason: '${reason ?? "SVD"} VT orthonormality',
  );
  // Extract leading m x k of U and k x n of VT into compact row-major.
  final effLdU = ldU ?? minLeadingDimension(m, uCols, layout);
  final effLdVt = ldVt ?? minLeadingDimension(vtRows, n, layout);
  final stride = isComplex ? 2 : 1;
  final uThin = Float64List(m * k * stride);
  for (var r = 0; r < m; r++) {
    for (var c = 0; c < k; c++) {
      final src = matrixIndex(r, c, layout, effLdU) * stride;
      final dst = (r * k + c) * stride;
      uThin[dst] = u[src];
      if (isComplex) uThin[dst + 1] = u[src + 1];
    }
  }
  final vtThin = Float64List(k * n * stride);
  for (var r = 0; r < k; r++) {
    for (var c = 0; c < n; c++) {
      final src = matrixIndex(r, c, layout, effLdVt) * stride;
      final dst = (r * n + c) * stride;
      vtThin[dst] = vt[src];
      if (isComplex) vtThin[dst + 1] = vt[src + 1];
    }
  }
  final uScaled = scaleColumnsByDiag(uThin, m, k, s, isComplex: isComplex);
  final recon = matMul(uScaled, m, k, vtThin, n, isComplex: isComplex);
  final diff = _subtractMatrices(
    origA,
    recon,
    m,
    n,
    layoutA: layout,
    layoutB: MatrixLayout.rowMajor,
    ldA: ldA,
    isComplex: isComplex,
  );
  final normA = frobeniusNorm(
    origA,
    m,
    n,
    layout: layout,
    ld: ldA,
    isComplex: isComplex,
  );
  final res =
      frobeniusNorm(diff, m, n, isComplex: isComplex) / math.max(1.0, normA);
  expect(
    res,
    lessThanOrEqualTo(tol),
    reason: '${reason ?? "SVD"} ||A - U*S*VT||_F / ||A||_F = $res > $tol',
  );
}

/// 8. Verifies symmetric/Hermitian eigendecomposition (`w` ascending, `V` unitary, `A*V == V*diag(w)`).
void expectSymEigInvariants(
  List<double> origA,
  List<double> w,
  List<double> v,
  int n, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ldA,
  int? ldV,
  bool isComplex = false,
  double tol = tolF64,
  String? reason,
}) {
  expect(w.length, equals(n));
  for (var i = 0; i < n; i++) {
    expect(w[i].isFinite, isTrue);
    if (i > 0) {
      expect(
        w[i],
        greaterThanOrEqualTo(w[i - 1] - tol),
        reason: '${reason ?? "SymEig"} eigenvalues not ascending at $i',
      );
    }
  }
  expectOrthogonalOrUnitary(
    v,
    n,
    n,
    layout: layout,
    ld: ldV,
    isComplex: isComplex,
    tol: tol,
    reason: '${reason ?? "SymEig"} eigenvector orthonormality',
  );
  final effLdV = ldV ?? n;
  final vRow = layout == MatrixLayout.rowMajor
      ? extractActiveSubmatrix(v, n, n, layout, effLdV, isComplex: isComplex)
      : convertLayout(
          v,
          n,
          n,
          layout,
          MatrixLayout.rowMajor,
          fromLd: effLdV,
          isComplex: isComplex,
        );
  final av = matMul(
    origA,
    n,
    n,
    vRow,
    n,
    layoutA: layout,
    layoutB: MatrixLayout.rowMajor,
    ldA: ldA,
    isComplex: isComplex,
  );
  final vw = scaleColumnsByDiag(vRow, n, n, w, isComplex: isComplex);
  final diff = _subtractMatrices(av, vw, n, n, isComplex: isComplex);
  final normA = frobeniusNorm(
    origA,
    n,
    n,
    layout: layout,
    ld: ldA,
    isComplex: isComplex,
  );
  final res =
      frobeniusNorm(diff, n, n, isComplex: isComplex) / math.max(1.0, normA);
  expect(
    res,
    lessThanOrEqualTo(tol),
    reason: '${reason ?? "SymEig"} ||A*V - V*W||_F / ||A||_F = $res > $tol',
  );
}

/// 9. Verifies general eigenpairs (`||v_j||_2 == 1` and `||A*V_R - V_R*Lambda||_F / ||A||_F <= tol`).
void expectGeneralEigInvariants(
  List<double> origA,
  List<double> eigValsComplex,
  List<double> vrComplex,
  int n, {
  MatrixLayout layoutA = MatrixLayout.rowMajor,
  MatrixLayout layoutVr = MatrixLayout.rowMajor,
  int? ldA,
  int? ldVr,
  bool isAComplex = false,
  double tol = tolC128,
  String? reason,
}) {
  expect(eigValsComplex.length, equals(2 * n));
  final effLdA = ldA ?? n;
  final effLdVr = ldVr ?? n;
  final aComplex = Float64List(2 * n * n);
  for (var r = 0; r < n; r++) {
    for (var c = 0; c < n; c++) {
      final dst = (r * n + c) * 2;
      if (isAComplex) {
        final src = matrixIndex(r, c, layoutA, effLdA) * 2;
        aComplex[dst] = origA[src];
        aComplex[dst + 1] = origA[src + 1];
      } else {
        aComplex[dst] = origA[matrixIndex(r, c, layoutA, effLdA)];
      }
    }
  }
  final vComplex = layoutVr == MatrixLayout.rowMajor
      ? extractActiveSubmatrix(
          vrComplex,
          n,
          n,
          layoutVr,
          effLdVr,
          isComplex: true,
        )
      : convertLayout(
          vrComplex,
          n,
          n,
          layoutVr,
          MatrixLayout.rowMajor,
          fromLd: effLdVr,
          isComplex: true,
        );
  // Check unit-norm eigenvector columns.
  for (var c = 0; c < n; c++) {
    var colNormSq = 0.0;
    for (var r = 0; r < n; r++) {
      final idx = (r * n + c) * 2;
      colNormSq +=
          vComplex[idx] * vComplex[idx] + vComplex[idx + 1] * vComplex[idx + 1];
    }
    expect(
      (math.sqrt(colNormSq) - 1.0).abs(),
      lessThanOrEqualTo(tol),
      reason:
          '${reason ?? "GeneralEig"} column $c norm ${math.sqrt(colNormSq)} != 1',
    );
  }
  final av = matMul(aComplex, n, n, vComplex, n, isComplex: true);
  final vl = scaleColumnsByDiag(
    vComplex,
    n,
    n,
    eigValsComplex,
    isComplex: true,
    diagIsComplex: true,
  );
  final diff = _subtractMatrices(av, vl, n, n, isComplex: true);
  final normA = frobeniusNorm(aComplex, n, n, isComplex: true);
  final res = frobeniusNorm(diff, n, n, isComplex: true) / math.max(1.0, normA);
  expect(
    res,
    lessThanOrEqualTo(tol),
    reason:
        '${reason ?? "GeneralEig"} ||A*V - V*Lambda||_F / ||A||_F = $res > $tol',
  );
}

/// 10. Tolerance-immune unique nearest-neighbor complex eigenvalue matching.
void expectComplexEigenvaluesClose(
  List<double> actualInterleaved,
  List<double> expectedInterleaved, {
  double tol = tolC128,
  String? reason,
}) {
  expect(actualInterleaved.length, equals(expectedInterleaved.length));
  expect(actualInterleaved.length.isEven, isTrue);
  final n = expectedInterleaved.length ~/ 2;
  final used = List<bool>.filled(n, false);
  for (var i = 0; i < n; i++) {
    final eRe = expectedInterleaved[2 * i];
    final eIm = expectedInterleaved[2 * i + 1];
    var bestIdx = -1;
    var bestDist = double.infinity;
    for (var j = 0; j < n; j++) {
      if (used[j]) continue;
      final d = _hypot(
        actualInterleaved[2 * j] - eRe,
        actualInterleaved[2 * j + 1] - eIm,
      );
      if (d < bestDist) {
        bestDist = d;
        bestIdx = j;
      }
    }
    expect(bestIdx, greaterThanOrEqualTo(0));
    final bound = tol * math.max(1.0, _hypot(eRe, eIm));
    expect(
      bestDist,
      lessThanOrEqualTo(bound),
      reason:
          '${reason ?? "Complex eigenvalues"} unmatched expected ($eRe, $eIm): '
          'nearest distance $bestDist > $bound',
    );
    used[bestIdx] = true;
  }
}

/// 11. Asserts least-squares normal-equation optimality `||A^H*(A*X - B)||_F / denom <= tol`.
double expectLstsqOptimality(
  List<double> origA,
  List<double> x,
  List<double> b,
  int m,
  int n,
  int nrhs, {
  MatrixLayout layout = MatrixLayout.rowMajor,
  int? ldA,
  int? ldX,
  int? ldB,
  bool isComplex = false,
  double tol = tolF64,
  String? reason,
}) {
  final ax = matMul(
    origA,
    m,
    n,
    x,
    nrhs,
    layoutA: layout,
    layoutB: layout,
    ldA: ldA,
    ldB: ldX,
    isComplex: isComplex,
  );
  final r = _subtractMatrices(
    ax,
    b,
    m,
    nrhs,
    layoutA: MatrixLayout.rowMajor,
    layoutB: layout,
    ldB: ldB,
    isComplex: isComplex,
  );
  final aRow = layout == MatrixLayout.rowMajor
      ? extractActiveSubmatrix(
          origA,
          m,
          n,
          layout,
          ldA ?? n,
          isComplex: isComplex,
        )
      : convertLayout(
          origA,
          m,
          n,
          layout,
          MatrixLayout.rowMajor,
          fromLd: ldA,
          isComplex: isComplex,
        );
  final aH = conjTranspose(aRow, m, n, isComplex: isComplex);
  final normalRes = matMul(aH, n, m, r, nrhs, isComplex: isComplex);
  final normA = frobeniusNorm(aRow, m, n, isComplex: isComplex);
  final normX = frobeniusNorm(
    x,
    n,
    nrhs,
    layout: layout,
    ld: ldX,
    isComplex: isComplex,
  );
  final normB = frobeniusNorm(
    b,
    m,
    nrhs,
    layout: layout,
    ld: ldB,
    isComplex: isComplex,
  );
  final denom = math.max(1.0, normA * (normA * normX + normB));
  final err = frobeniusNorm(normalRes, n, nrhs, isComplex: isComplex) / denom;
  expect(
    err,
    lessThanOrEqualTo(tol),
    reason:
        '${reason ?? "Lstsq optimality"} ||A^H*(AX-B)||_F / denom = $err > $tol',
  );
  return err;
}
