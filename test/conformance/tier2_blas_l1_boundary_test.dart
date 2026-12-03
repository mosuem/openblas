@Tags(['tier2'])
library;

import 'dart:ffi';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:openblas_lapacke/ffi.dart' as ffi_blas;
import 'package:test/test.dart';

import 'helpers/ffi_helpers.dart';
import 'helpers/matrix_assertions.dart';
import 'helpers/oracle_client.dart';

void main() {
  const n = 5;

  final x64Log = genVectorF64(n, 2601);
  final y64Log = genVectorF64(n, 2602);
  final x32Log = genVectorF32(n, 2603);
  final y32Log = genVectorF32(n, 2604);
  final xC128Log = genVectorC128(n, 2605);
  final yC128Log = genVectorC128(n, 2606);
  final xC64Log = genVectorC64(n, 2607);
  final yC64Log = genVectorC64(n, 2608);

  final xPos64 = buildStridedVectorF64(x64Log, 2);
  final yPos64 = buildStridedVectorF64(y64Log, 3);
  final xPosC128 = buildStridedVectorF64(xC128Log, 2, isComplex: true);
  final yPosC128 = buildStridedVectorF64(yC128Log, 3, isComplex: true);

  final xNeg64 = buildStridedVectorF64(x64Log, -1);
  final yNeg64 = buildStridedVectorF64(y64Log, -2);
  final xNegC128 = buildStridedVectorF64(xC128Log, -1, isComplex: true);
  final yNegC128 = buildStridedVectorF64(yC128Log, -2, isComplex: true);

  final xMix64 = buildStridedVectorF64(x64Log, 2);
  final yMix64 = buildStridedVectorF64(y64Log, -3);
  final xMix32 = buildStridedVectorF32(x32Log, 2);
  final yMix32 = buildStridedVectorF32(y32Log, -3);
  final xMixC128 = buildStridedVectorF64(xC128Log, 2, isComplex: true);
  final yMixC128 = buildStridedVectorF64(yC128Log, -3, isComplex: true);
  final xMixC64 = buildStridedVectorF32(xC64Log, 2, isComplex: true);
  final yMixC64 = buildStridedVectorF32(yC64Log, -3, isComplex: true);

  late final OracleBatchResult oracle;

  setUpAll(() async {
    final batch = OracleClient().batch();

    batch.add({
      'op': 'dot',
      'dtype': 'f64',
      'n': n,
      'x': toJsonDoubles(xPos64.buffer),
      'incx': 2,
      'y': toJsonDoubles(yPos64.buffer),
      'incy': 3,
    }, key: 'pos_ddot');
    batch.add({
      'op': 'axpy',
      'dtype': 'f64',
      'n': n,
      'alpha': 1.5,
      'x': toJsonDoubles(xPos64.buffer),
      'incx': 2,
      'y': toJsonDoubles(yPos64.buffer),
      'incy': 3,
    }, key: 'pos_daxpy');
    batch.add({
      'op': 'copy',
      'dtype': 'c128',
      'n': n,
      'x': toJsonDoubles(xPosC128.buffer),
      'incx': 2,
      'y': toJsonDoubles(yPosC128.buffer),
      'incy': 3,
    }, key: 'pos_zcopy');
    batch.add({
      'op': 'swap',
      'dtype': 'c128',
      'n': n,
      'x': toJsonDoubles(xPosC128.buffer),
      'incx': 2,
      'y': toJsonDoubles(yPosC128.buffer),
      'incy': 3,
    }, key: 'pos_zswap');

    batch.add({
      'op': 'dot',
      'dtype': 'f64',
      'n': n,
      'x': toJsonDoubles(xNeg64.buffer),
      'incx': -1,
      'y': toJsonDoubles(yNeg64.buffer),
      'incy': -2,
    }, key: 'neg_ddot');
    batch.add({
      'op': 'dotc',
      'dtype': 'c128',
      'n': n,
      'x': toJsonDoubles(xNegC128.buffer),
      'incx': -1,
      'y': toJsonDoubles(yNegC128.buffer),
      'incy': -2,
    }, key: 'neg_zdotc');
    batch.add({
      'op': 'axpy',
      'dtype': 'f64',
      'n': n,
      'alpha': -2.0,
      'x': toJsonDoubles(xNeg64.buffer),
      'incx': -1,
      'y': toJsonDoubles(yNeg64.buffer),
      'incy': -2,
    }, key: 'neg_daxpy');

    batch.add({
      'op': 'dot',
      'dtype': 'f64',
      'n': n,
      'x': toJsonDoubles(xMix64.buffer),
      'incx': 2,
      'y': toJsonDoubles(yMix64.buffer),
      'incy': -3,
    }, key: 'mix_ddot');
    batch.add({
      'op': 'axpy',
      'dtype': 'f32',
      'n': n,
      'alpha': 0.75,
      'x': toJsonDoubles(xMix32.buffer),
      'incx': 2,
      'y': toJsonDoubles(yMix32.buffer),
      'incy': -3,
    }, key: 'mix_saxpy');
    batch.add({
      'op': 'copy',
      'dtype': 'c128',
      'n': n,
      'x': toJsonDoubles(xMixC128.buffer),
      'incx': 2,
      'y': toJsonDoubles(yMixC128.buffer),
      'incy': -3,
    }, key: 'mix_zcopy');
    batch.add({
      'op': 'swap',
      'dtype': 'c64',
      'n': n,
      'x': toJsonDoubles(xMixC64.buffer),
      'incx': 2,
      'y': toJsonDoubles(yMixC64.buffer),
      'incy': -3,
    }, key: 'mix_cswap');

    oracle = await batch.run();
  });

  group('Tier 2 — BLAS Level 1 Boundary & Corner Cases [F6]', () {
    test(
      '[F6] non-unit positive strides incx=2, incy=3 across dot, axpy, copy, swap (f64 & c128) preserving skipped sentinels',
      () {
        using((arena) {
          final d = ffi_blas.cblas_ddot(
            n,
            allocF64(arena, xPos64.buffer),
            2,
            allocF64(arena, yPos64.buffer),
            3,
          );
          expectClose(
            d,
            oracleDouble(oracle.byKey('pos_ddot'), 'result'),
            tol: tolF64,
          );

          final yAxpy = allocF64(arena, yPos64.buffer);
          ffi_blas.cblas_daxpy(
            n,
            1.5,
            allocF64(arena, xPos64.buffer),
            2,
            yAxpy,
            3,
          );
          final outAxpy = readF64(yAxpy, yPos64.buffer.length);
          expectUntouchedVectorSlots(outAxpy, yPos64.activeSlots);
          expectCloseList(
            outAxpy,
            oracleFloat64List(oracle.byKey('pos_daxpy'), 'y'),
            tol: tolF64,
          );

          final yCopy = allocC128(arena, yPosC128.buffer);
          ffi_blas.cblas_zcopy(
            n,
            allocC128(arena, xPosC128.buffer).cast<Void>(),
            2,
            yCopy.cast<Void>(),
            3,
          );
          final outCopy = readF64(yCopy, yPosC128.buffer.length);
          expectUntouchedVectorSlots(
            outCopy,
            yPosC128.activeSlots,
            isComplex: true,
          );
          expectCloseComplexList(
            outCopy,
            oracleFloat64List(oracle.byKey('pos_zcopy'), 'y'),
            tol: tolC128,
          );

          final xSw = allocC128(arena, xPosC128.buffer);
          final ySw = allocC128(arena, yPosC128.buffer);
          ffi_blas.cblas_zswap(n, xSw.cast<Void>(), 2, ySw.cast<Void>(), 3);
          final outXSw = readF64(xSw, xPosC128.buffer.length);
          final outYSw = readF64(ySw, yPosC128.buffer.length);
          expectUntouchedVectorSlots(
            outXSw,
            xPosC128.activeSlots,
            isComplex: true,
          );
          expectUntouchedVectorSlots(
            outYSw,
            yPosC128.activeSlots,
            isComplex: true,
          );
          expectCloseComplexList(
            outXSw,
            oracleFloat64List(oracle.byKey('pos_zswap'), 'x'),
            tol: tolC128,
          );
          expectCloseComplexList(
            outYSw,
            oracleFloat64List(oracle.byKey('pos_zswap'), 'y'),
            tol: tolC128,
          );
        });
      },
    );

    test(
      '[F6] negative strides incx=-1, incy=-2 across dot, dotc_sub, axpy, copy, swap preserving skipped sentinels',
      () {
        using((arena) {
          final d = ffi_blas.cblas_ddot(
            n,
            allocF64(arena, xNeg64.buffer),
            -1,
            allocF64(arena, yNeg64.buffer),
            -2,
          );
          expectClose(
            d,
            oracleDouble(oracle.byKey('neg_ddot'), 'result'),
            tol: tolF64,
          );

          final ret = arena<ffi_blas.openblas_complex_double>();
          ffi_blas.cblas_zdotc_sub(
            n,
            allocC128(arena, xNegC128.buffer).cast<Void>(),
            -1,
            allocC128(arena, yNegC128.buffer).cast<Void>(),
            -2,
            ret.cast<Void>(),
          );
          final expDotc = oracleComplex(oracle.byKey('neg_zdotc'), 'result');
          expectCloseComplex(
            ret.ref.real,
            ret.ref.imag,
            expDotc.real,
            expDotc.imag,
            tol: tolC128,
          );

          final yAxpy = allocF64(arena, yNeg64.buffer);
          ffi_blas.cblas_daxpy(
            n,
            -2.0,
            allocF64(arena, xNeg64.buffer),
            -1,
            yAxpy,
            -2,
          );
          final outAxpy = readF64(yAxpy, yNeg64.buffer.length);
          expectUntouchedVectorSlots(outAxpy, yNeg64.activeSlots);
          expectCloseList(
            outAxpy,
            oracleFloat64List(oracle.byKey('neg_daxpy'), 'y'),
            tol: tolF64,
          );

          final yCopy = allocF64(arena, yNeg64.buffer);
          ffi_blas.cblas_dcopy(
            n,
            allocF64(arena, xNeg64.buffer),
            -1,
            yCopy,
            -2,
          );
          expectUntouchedVectorSlots(
            readF64(yCopy, yNeg64.buffer.length),
            yNeg64.activeSlots,
          );

          final xSw = allocF64(arena, xNeg64.buffer);
          final ySw = allocF64(arena, yNeg64.buffer);
          ffi_blas.cblas_dswap(n, xSw, -1, ySw, -2);
          expectUntouchedVectorSlots(
            readF64(ySw, yNeg64.buffer.length),
            yNeg64.activeSlots,
          );
        });
      },
    );

    test(
      '[F6] mixed opposite-sign strides incx=2, incy=-3 across ddot, saxpy, zcopy, cswap vs oracle',
      () {
        using((arena) {
          final d = ffi_blas.cblas_ddot(
            n,
            allocF64(arena, xMix64.buffer),
            2,
            allocF64(arena, yMix64.buffer),
            -3,
          );
          expectClose(
            d,
            oracleDouble(oracle.byKey('mix_ddot'), 'result'),
            tol: tolF64,
          );

          final y32 = allocF32(arena, yMix32.buffer);
          ffi_blas.cblas_saxpy(
            n,
            0.75,
            allocF32(arena, xMix32.buffer),
            2,
            y32,
            -3,
          );
          final out32 = readF32(y32, yMix32.buffer.length);
          expectUntouchedVectorSlots(out32, yMix32.activeSlots);
          expectCloseList(
            out32,
            oracleFloat64List(oracle.byKey('mix_saxpy'), 'y'),
            tol: tolF32,
          );

          final yZ = allocC128(arena, yMixC128.buffer);
          ffi_blas.cblas_zcopy(
            n,
            allocC128(arena, xMixC128.buffer).cast<Void>(),
            2,
            yZ.cast<Void>(),
            -3,
          );
          final outZ = readF64(yZ, yMixC128.buffer.length);
          expectUntouchedVectorSlots(
            outZ,
            yMixC128.activeSlots,
            isComplex: true,
          );
          expectCloseComplexList(
            outZ,
            oracleFloat64List(oracle.byKey('mix_zcopy'), 'y'),
            tol: tolC128,
          );

          final xC = allocC64(arena, xMixC64.buffer);
          final yC = allocC64(arena, yMixC64.buffer);
          ffi_blas.cblas_cswap(n, xC.cast<Void>(), 2, yC.cast<Void>(), -3);
          final outXC = readF32(xC, xMixC64.buffer.length);
          final outYC = readF32(yC, yMixC64.buffer.length);
          expectUntouchedVectorSlots(
            outXC,
            xMixC64.activeSlots,
            isComplex: true,
          );
          expectUntouchedVectorSlots(
            outYC,
            yMixC64.activeSlots,
            isComplex: true,
          );
          expectCloseComplexList(
            outXC,
            oracleFloat64List(oracle.byKey('mix_cswap'), 'x'),
            tol: tolC64,
          );
          expectCloseComplexList(
            outYC,
            oracleFloat64List(oracle.byKey('mix_cswap'), 'y'),
            tol: tolC64,
          );
        });
      },
    );

    test(
      '[F6] single-element vector n=1 across all BLAS L1 ops (dot, dotc_sub, nrm2, asum, iamax, axpy, scal, copy, swap)',
      () {
        using((arena) {
          final x = allocF64(arena, [-3.5]);
          final y = allocF64(arena, [2.0]);
          expectClose(ffi_blas.cblas_ddot(1, x, 1, y, 1), -7.0, tol: tolF64);
          expectClose(ffi_blas.cblas_dnrm2(1, x, 1), 3.5, tol: tolF64);
          expectClose(ffi_blas.cblas_dasum(1, x, 1), 3.5, tol: tolF64);
          expect(ffi_blas.cblas_idamax(1, x, 1), equals(0));

          ffi_blas.cblas_daxpy(1, 2.0, x, 1, y, 1);
          expectClose(y.value, -5.0, tol: tolF64);
          ffi_blas.cblas_dscal(1, -2.0, x, 1);
          expectClose(x.value, 7.0, tol: tolF64);
          ffi_blas.cblas_dswap(1, x, 1, y, 1);
          expectClose(x.value, -5.0, tol: tolF64);
          expectClose(y.value, 7.0, tol: tolF64);
          ffi_blas.cblas_dcopy(1, x, 1, y, 1);
          expectClose(y.value, -5.0, tol: tolF64);

          final zx = allocC128(arena, [3.0, -4.0]);
          final zy = allocC128(arena, [1.0, 2.0]);
          final ret = arena<ffi_blas.openblas_complex_double>();
          ffi_blas.cblas_zdotc_sub(
            1,
            zx.cast<Void>(),
            1,
            zy.cast<Void>(),
            1,
            ret.cast<Void>(),
          );
          // conj(3 - 4i) * (1 + 2i) = (3 + 4i)*(1 + 2i) = (3 - 8) + (6 + 4)i = -5 + 10i
          expectCloseComplex(
            ret.ref.real,
            ret.ref.imag,
            -5.0,
            10.0,
            tol: tolC128,
          );
          expectClose(
            ffi_blas.cblas_dznrm2(1, zx.cast<Void>(), 1),
            5.0,
            tol: tolC128,
          );
          expectClose(
            ffi_blas.cblas_dzasum(1, zx.cast<Void>(), 1),
            7.0,
            tol: tolC128,
          );
          expect(ffi_blas.cblas_izamax(1, zx.cast<Void>(), 1), equals(0));
        });
      },
    );

    test(
      '[F6] zero-length vector n=0 no-op / zero return across dot, nrm2, asum, axpy, scal, copy, swap',
      () {
        using((arena) {
          final x = allocF64(arena, [sentinelReal]);
          final y = allocF64(arena, [sentinelImag]);
          expect(ffi_blas.cblas_ddot(0, x, 1, y, 1), equals(0.0));
          expect(ffi_blas.cblas_dnrm2(0, x, 1), equals(0.0));
          expect(ffi_blas.cblas_dasum(0, x, 1), equals(0.0));

          ffi_blas.cblas_daxpy(0, 5.0, x, 1, y, 1);
          ffi_blas.cblas_dscal(0, 5.0, x, 1);
          ffi_blas.cblas_dcopy(0, x, 1, y, 1);
          ffi_blas.cblas_dswap(0, x, 1, y, 1);
          expect(x.value, equals(sentinelReal));
          expect(y.value, equals(sentinelImag));
        });
      },
    );

    test(
      '[F6] scal edge scalars alpha=0, alpha=1, complex alpha=(0,1), and negative real zdscal/csscal',
      () {
        using((arena) {
          final xZero = allocF64(arena, x64Log);
          ffi_blas.cblas_dscal(n, 0.0, xZero, 1);
          expect(readF64(xZero, n), everyElement(equals(0.0)));

          final xOne = allocF64(arena, x64Log);
          ffi_blas.cblas_dscal(n, 1.0, xOne, 1);
          expectCloseList(readF64(xOne, n), x64Log, tol: tolF64);

          // Multiply complex vector by i = (0, 1): (a + bi)*i = -b + ai.
          final zRot = allocC128(arena, xC128Log);
          ffi_blas.cblas_zscal(
            n,
            allocScalarC128(arena, 0.0, 1.0),
            zRot.cast<Void>(),
            1,
          );
          final gotRot = readF64(zRot, 2 * n);
          final expRot = Float64List(2 * n);
          for (var i = 0; i < n; i++) {
            expRot[2 * i] = -xC128Log[2 * i + 1];
            expRot[2 * i + 1] = xC128Log[2 * i];
          }
          expectCloseComplexList(gotRot, expRot, tol: tolC128);

          // Negative real scalar on zdscal / csscal.
          final zNeg = allocC128(arena, xC128Log);
          ffi_blas.cblas_zdscal(n, -2.5, zNeg.cast<Void>(), 1);
          expectCloseComplexList(
            readF64(zNeg, 2 * n),
            xC128Log.map((v) => v * -2.5).toList(),
            tol: tolC128,
          );

          final cNeg = allocC64(arena, xC64Log);
          ffi_blas.cblas_csscal(n, -2.5, cNeg.cast<Void>(), 1);
          expectCloseComplexList(
            readF32(cNeg, 2 * n),
            xC64Log.map((v) => v * -2.5).toList(),
            tol: tolC64,
          );
        });
      },
    );

    test(
      '[F6] axpy alpha=0 preserves y and skipped sentinel slots under non-unit strides',
      () {
        using((arena) {
          final yPtr = allocF64(arena, yPos64.buffer);
          ffi_blas.cblas_daxpy(
            n,
            0.0,
            allocF64(arena, xPos64.buffer),
            2,
            yPtr,
            3,
          );
          expect(readF64(yPtr, yPos64.buffer.length), equals(yPos64.buffer));

          final yZPtr = allocC128(arena, yPosC128.buffer);
          ffi_blas.cblas_zaxpy(
            n,
            allocScalarC128(arena, 0.0, 0.0),
            allocC128(arena, xPosC128.buffer).cast<Void>(),
            2,
            yZPtr.cast<Void>(),
            3,
          );
          expect(
            readF64(yZPtr, yPosC128.buffer.length),
            equals(yPosC128.buffer),
          );
        });
      },
    );

    test(
      '[F6] iamax complex L1 vs Euclidean tie-breaker: (3,3) (L1=6, L2=4.24) beats (5,0) (L1=5, L2=5.0) in icamax & izamax',
      () {
        // Element 0: (5, 0) -> |re|+|im| = 5.0, Euclidean = 5.0
        // Element 1: (3, 3) -> |re|+|im| = 6.0, Euclidean = 4.2426...
        // Element 2: (0, -5) -> |re|+|im| = 5.0, Euclidean = 5.0
        final zVec = Float64List.fromList([5.0, 0.0, 3.0, 3.0, 0.0, -5.0]);
        final cVec = Float32List.fromList(zVec);
        using((arena) {
          expect(
            ffi_blas.cblas_izamax(3, allocC128(arena, zVec).cast<Void>(), 1),
            equals(1),
          );
          expect(
            ffi_blas.cblas_icamax(3, allocC64(arena, cVec).cast<Void>(), 1),
            equals(1),
          );
        });
      },
    );

    test(
      '[F6] iamax equal-magnitude tie returns first (lowest) 0-based index (real & complex, strided)',
      () {
        final realTie = buildStridedVectorF64([1.0, -7.5, 7.5, 2.0, -7.5], 2);
        final compTie = buildStridedVectorF64(
          [1.0, 1.0, 4.0, -4.0, -2.0, 6.0, 8.0, 0.0],
          2,
          isComplex: true,
        );
        using((arena) {
          expect(
            ffi_blas.cblas_idamax(5, allocF64(arena, realTie.buffer), 2),
            equals(1),
          );
          expect(
            ffi_blas.cblas_izamax(
              4,
              allocC128(arena, compTie.buffer).cast<Void>(),
              2,
            ),
            equals(1),
          );
        });
      },
    );

    test(
      '[F6] nrm2 scaling immunity on extreme magnitudes 1e150 and 1e-150 without overflow or underflow',
      () {
        final big = Float64List.fromList([3e150, 4e150]);
        final tiny = Float64List.fromList([3e-150, 4e-150]);
        final bigZ = Float64List.fromList([3e150, 0.0, 0.0, 4e150]);
        using((arena) {
          final nBig = ffi_blas.cblas_dnrm2(2, allocF64(arena, big), 1);
          expect(nBig.isFinite, isTrue);
          expect((nBig - 5e150).abs() / 5e150, lessThanOrEqualTo(tolF64));

          final nTiny = ffi_blas.cblas_dnrm2(2, allocF64(arena, tiny), 1);
          expect(nTiny, greaterThan(0.0));
          expect((nTiny - 5e-150).abs() / 5e-150, lessThanOrEqualTo(tolF64));

          final nBigZ = ffi_blas.cblas_dznrm2(
            2,
            allocC128(arena, bigZ).cast<Void>(),
            1,
          );
          expect(nBigZ.isFinite, isTrue);
          expect((nBigZ - 5e150).abs() / 5e150, lessThanOrEqualTo(tolC128));

          // Also check f32 scaling near 1e20 (squares to 1e40 > float32 max 3.4e38).
          final big32 = Float32List.fromList([3e20, 4e20]);
          final nBig32 = ffi_blas.cblas_snrm2(2, allocF32(arena, big32), 1);
          expect(nBig32.isFinite, isTrue);
          expect((nBig32 - 5e20).abs() / 5e20, lessThanOrEqualTo(tolF32));
          expect(math.pow(3e20, 2), greaterThan(3.4e38));
        });
      },
    );
  });
}
