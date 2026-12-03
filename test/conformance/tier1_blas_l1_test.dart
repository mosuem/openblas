@Tags(['tier1'])
library;

import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:openblas_lapacke/ffi.dart' as ffi_blas;
import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:test/test.dart';

import 'helpers/ffi_helpers.dart';
import 'helpers/matrix_assertions.dart';
import 'helpers/oracle_client.dart';

void main() {
  const n = 7;

  final x64 = genVectorF64(n, 601);
  final y64 = genVectorF64(n, 602);
  final x32 = genVectorF32(n, 603);
  final y32 = genVectorF32(n, 604);
  final xC128 = genVectorC128(n, 605);
  final yC128 = genVectorC128(n, 606);
  final xC64 = genVectorC64(n, 607);
  final yC64 = genVectorC64(n, 608);

  const alphaReal = -2.25;
  const alphaC128 = [1.5, -0.75];
  const alphaC64 = [-0.5, 1.25];

  late final OracleBatchResult oracle;

  setUpAll(() async {
    final batch = OracleClient().batch();

    batch.add({
      'op': 'dot',
      'dtype': 'f64',
      'n': n,
      'x': toJsonDoubles(x64),
      'y': toJsonDoubles(y64),
    }, key: 'ddot');
    batch.add({
      'op': 'dot',
      'dtype': 'f32',
      'n': n,
      'x': toJsonDoubles(x32),
      'y': toJsonDoubles(y32),
    }, key: 'sdot');

    batch.add({
      'op': 'dotu',
      'dtype': 'c128',
      'n': n,
      'x': toJsonDoubles(xC128),
      'y': toJsonDoubles(yC128),
    }, key: 'zdotu');
    batch.add({
      'op': 'dotu',
      'dtype': 'c64',
      'n': n,
      'x': toJsonDoubles(xC64),
      'y': toJsonDoubles(yC64),
    }, key: 'cdotu');

    batch.add({
      'op': 'dotc',
      'dtype': 'c128',
      'n': n,
      'x': toJsonDoubles(xC128),
      'y': toJsonDoubles(yC128),
    }, key: 'zdotc');
    batch.add({
      'op': 'dotc',
      'dtype': 'c64',
      'n': n,
      'x': toJsonDoubles(xC64),
      'y': toJsonDoubles(yC64),
    }, key: 'cdotc');

    batch.add({
      'op': 'nrm2',
      'dtype': 'f64',
      'n': n,
      'x': toJsonDoubles(x64),
    }, key: 'dnrm2');
    batch.add({
      'op': 'nrm2',
      'dtype': 'f32',
      'n': n,
      'x': toJsonDoubles(x32),
    }, key: 'snrm2');
    batch.add({
      'op': 'nrm2',
      'dtype': 'c128',
      'n': n,
      'x': toJsonDoubles(xC128),
    }, key: 'dznrm2');
    batch.add({
      'op': 'nrm2',
      'dtype': 'c64',
      'n': n,
      'x': toJsonDoubles(xC64),
    }, key: 'scnrm2');

    batch.add({
      'op': 'asum',
      'dtype': 'f64',
      'n': n,
      'x': toJsonDoubles(x64),
    }, key: 'dasum');
    batch.add({
      'op': 'asum',
      'dtype': 'f32',
      'n': n,
      'x': toJsonDoubles(x32),
    }, key: 'sasum');
    batch.add({
      'op': 'asum',
      'dtype': 'c128',
      'n': n,
      'x': toJsonDoubles(xC128),
    }, key: 'dzasum');
    batch.add({
      'op': 'asum',
      'dtype': 'c64',
      'n': n,
      'x': toJsonDoubles(xC64),
    }, key: 'scasum');

    batch.add({
      'op': 'iamax',
      'dtype': 'f64',
      'n': n,
      'x': toJsonDoubles(x64),
    }, key: 'idamax');
    batch.add({
      'op': 'iamax',
      'dtype': 'f32',
      'n': n,
      'x': toJsonDoubles(x32),
    }, key: 'isamax');
    batch.add({
      'op': 'iamax',
      'dtype': 'c128',
      'n': n,
      'x': toJsonDoubles(xC128),
    }, key: 'izamax');
    batch.add({
      'op': 'iamax',
      'dtype': 'c64',
      'n': n,
      'x': toJsonDoubles(xC64),
    }, key: 'icamax');

    batch.add({
      'op': 'axpy',
      'dtype': 'f64',
      'n': n,
      'alpha': alphaReal,
      'x': toJsonDoubles(x64),
      'y': toJsonDoubles(y64),
    }, key: 'daxpy');
    batch.add({
      'op': 'axpy',
      'dtype': 'f32',
      'n': n,
      'alpha': alphaReal,
      'x': toJsonDoubles(x32),
      'y': toJsonDoubles(y32),
    }, key: 'saxpy');
    batch.add({
      'op': 'axpy',
      'dtype': 'c128',
      'n': n,
      'alpha': alphaC128,
      'x': toJsonDoubles(xC128),
      'y': toJsonDoubles(yC128),
    }, key: 'zaxpy');
    batch.add({
      'op': 'axpy',
      'dtype': 'c64',
      'n': n,
      'alpha': alphaC64,
      'x': toJsonDoubles(xC64),
      'y': toJsonDoubles(yC64),
    }, key: 'caxpy');

    batch.add({
      'op': 'scal',
      'dtype': 'f64',
      'n': n,
      'alpha': alphaReal,
      'x': toJsonDoubles(x64),
    }, key: 'dscal');
    batch.add({
      'op': 'scal',
      'dtype': 'f32',
      'n': n,
      'alpha': alphaReal,
      'x': toJsonDoubles(x32),
    }, key: 'sscal');
    batch.add({
      'op': 'scal',
      'dtype': 'c128',
      'n': n,
      'alpha': alphaC128,
      'x': toJsonDoubles(xC128),
    }, key: 'zscal');
    batch.add({
      'op': 'scal',
      'dtype': 'c64',
      'n': n,
      'alpha': alphaC64,
      'x': toJsonDoubles(xC64),
    }, key: 'cscal');

    batch.add({
      'op': 'scal',
      'dtype': 'c128',
      'n': n,
      'alpha': alphaReal,
      'x': toJsonDoubles(xC128),
    }, key: 'zdscal');
    batch.add({
      'op': 'scal',
      'dtype': 'c64',
      'n': n,
      'alpha': alphaReal,
      'x': toJsonDoubles(xC64),
    }, key: 'csscal');

    batch.add({
      'op': 'copy',
      'dtype': 'f64',
      'n': n,
      'x': toJsonDoubles(x64),
      'y': toJsonDoubles(y64),
    }, key: 'dcopy');
    batch.add({
      'op': 'swap',
      'dtype': 'c128',
      'n': n,
      'x': toJsonDoubles(xC128),
      'y': toJsonDoubles(yC128),
    }, key: 'zswap');

    oracle = await batch.run();
  });

  group('Tier 1 — BLAS Level 1 [F6]', () {
    test(
      '[F6] dot real f64 and f32 (raw cblas_ddot/sdot and high-level dot/dotF32) vs oracle',
      () {
        final exp64 = oracleDouble(oracle.byKey('ddot'), 'result');
        final exp32 = oracleDouble(oracle.byKey('sdot'), 'result');

        using((arena) {
          final raw64 = ffi_blas.cblas_ddot(
            n,
            allocF64(arena, x64),
            1,
            allocF64(arena, y64),
            1,
          );
          final raw32 = ffi_blas.cblas_sdot(
            n,
            allocF32(arena, x32),
            1,
            allocF32(arena, y32),
            1,
          );
          expectClose(raw64, exp64, tol: tolF64);
          expectClose(raw32, exp32, tol: tolF32);
        });

        expectClose(dot(x64, y64), exp64, tol: tolF64);
        expectClose(dotF32(x32, y32), exp32, tol: tolF32);
      },
    );

    test(
      '[F6] dotu_sub complex c128 and c64 (raw cblas_zdotu_sub/cdotu_sub and high-level) vs oracle',
      () {
        final exp128 = oracleComplex(oracle.byKey('zdotu'), 'result');
        final exp64 = oracleComplex(oracle.byKey('cdotu'), 'result');

        using((arena) {
          final ret128 = arena<ffi_blas.openblas_complex_double>();
          ffi_blas.cblas_zdotu_sub(
            n,
            allocC128(arena, xC128).cast<Void>(),
            1,
            allocC128(arena, yC128).cast<Void>(),
            1,
            ret128.cast<Void>(),
          );
          expectCloseComplex(
            ret128.ref.real,
            ret128.ref.imag,
            exp128.real,
            exp128.imag,
            tol: tolC128,
          );

          final ret64 = arena<ffi_blas.openblas_complex_float>();
          ffi_blas.cblas_cdotu_sub(
            n,
            allocC64(arena, xC64).cast<Void>(),
            1,
            allocC64(arena, yC64).cast<Void>(),
            1,
            ret64.cast<Void>(),
          );
          expectCloseComplex(
            ret64.ref.real,
            ret64.ref.imag,
            exp64.real,
            exp64.imag,
            tol: tolC64,
          );
        });

        final hl128 = dotuC128(xC128, yC128);
        expectCloseComplex(
          hl128.real,
          hl128.imag,
          exp128.real,
          exp128.imag,
          tol: tolC128,
        );

        final hl64 = dotuC64(xC64, yC64);
        expectCloseComplex(
          hl64.real,
          hl64.imag,
          exp64.real,
          exp64.imag,
          tol: tolC64,
        );
      },
    );

    test(
      '[F6] dotc_sub complex c128 and c64 (raw cblas_zdotc_sub/cdotc_sub and high-level) vs oracle',
      () {
        final exp128 = oracleComplex(oracle.byKey('zdotc'), 'result');
        final exp64 = oracleComplex(oracle.byKey('cdotc'), 'result');

        using((arena) {
          final ret128 = arena<ffi_blas.openblas_complex_double>();
          ffi_blas.cblas_zdotc_sub(
            n,
            allocC128(arena, xC128).cast<Void>(),
            1,
            allocC128(arena, yC128).cast<Void>(),
            1,
            ret128.cast<Void>(),
          );
          expectCloseComplex(
            ret128.ref.real,
            ret128.ref.imag,
            exp128.real,
            exp128.imag,
            tol: tolC128,
          );

          final ret64 = arena<ffi_blas.openblas_complex_float>();
          ffi_blas.cblas_cdotc_sub(
            n,
            allocC64(arena, xC64).cast<Void>(),
            1,
            allocC64(arena, yC64).cast<Void>(),
            1,
            ret64.cast<Void>(),
          );
          expectCloseComplex(
            ret64.ref.real,
            ret64.ref.imag,
            exp64.real,
            exp64.imag,
            tol: tolC64,
          );
        });

        final hl128 = dotcC128(xC128, yC128);
        expectCloseComplex(
          hl128.real,
          hl128.imag,
          exp128.real,
          exp128.imag,
          tol: tolC128,
        );

        final hl64 = dotcC64(xC64, yC64);
        expectCloseComplex(
          hl64.real,
          hl64.imag,
          exp64.real,
          exp64.imag,
          tol: tolC64,
        );
      },
    );

    test(
      '[F6] nrm2 across f32, f64, c64, c128 (raw cblas_snrm2/dnrm2/scnrm2/dznrm2 and high-level) vs oracle',
      () {
        using((arena) {
          expectClose(
            ffi_blas.cblas_dnrm2(n, allocF64(arena, x64), 1),
            oracleDouble(oracle.byKey('dnrm2'), 'result'),
            tol: tolF64,
          );
          expectClose(
            ffi_blas.cblas_snrm2(n, allocF32(arena, x32), 1),
            oracleDouble(oracle.byKey('snrm2'), 'result'),
            tol: tolF32,
          );
          expectClose(
            ffi_blas.cblas_dznrm2(n, allocC128(arena, xC128).cast<Void>(), 1),
            oracleDouble(oracle.byKey('dznrm2'), 'result'),
            tol: tolC128,
          );
          expectClose(
            ffi_blas.cblas_scnrm2(n, allocC64(arena, xC64).cast<Void>(), 1),
            oracleDouble(oracle.byKey('scnrm2'), 'result'),
            tol: tolC64,
          );
        });
        expectClose(
          nrm2(x64),
          oracleDouble(oracle.byKey('dnrm2'), 'result'),
          tol: tolF64,
        );
      },
    );

    test(
      '[F6] asum across f32, f64, c64, c128 (raw cblas_sasum/dasum/scasum/dzasum complex L1) vs oracle',
      () {
        using((arena) {
          expectClose(
            ffi_blas.cblas_dasum(n, allocF64(arena, x64), 1),
            oracleDouble(oracle.byKey('dasum'), 'result'),
            tol: tolF64,
          );
          expectClose(
            ffi_blas.cblas_sasum(n, allocF32(arena, x32), 1),
            oracleDouble(oracle.byKey('sasum'), 'result'),
            tol: tolF32,
          );
          expectClose(
            ffi_blas.cblas_dzasum(n, allocC128(arena, xC128).cast<Void>(), 1),
            oracleDouble(oracle.byKey('dzasum'), 'result'),
            tol: tolC128,
          );
          expectClose(
            ffi_blas.cblas_scasum(n, allocC64(arena, xC64).cast<Void>(), 1),
            oracleDouble(oracle.byKey('scasum'), 'result'),
            tol: tolC64,
          );
        });
        expectClose(
          asum(x64),
          oracleDouble(oracle.byKey('dasum'), 'result'),
          tol: tolF64,
        );
      },
    );

    test(
      '[F6] iamax across f32, f64, c64, c128 (raw cblas_isamax/idamax/icamax/izamax 0-based size_t) vs oracle',
      () {
        using((arena) {
          expect(
            ffi_blas.cblas_idamax(n, allocF64(arena, x64), 1),
            equals(oracleInt(oracle.byKey('idamax'), 'result')),
          );
          expect(
            ffi_blas.cblas_isamax(n, allocF32(arena, x32), 1),
            equals(oracleInt(oracle.byKey('isamax'), 'result')),
          );
          expect(
            ffi_blas.cblas_izamax(n, allocC128(arena, xC128).cast<Void>(), 1),
            equals(oracleInt(oracle.byKey('izamax'), 'result')),
          );
          expect(
            ffi_blas.cblas_icamax(n, allocC64(arena, xC64).cast<Void>(), 1),
            equals(oracleInt(oracle.byKey('icamax'), 'result')),
          );
        });
        expect(iamax(x64), equals(oracleInt(oracle.byKey('idamax'), 'result')));
      },
    );

    test(
      '[F6] axpy across f32, f64, c64, c128 (raw cblas_{s,d,c,z}axpy and high-level) vs oracle',
      () {
        final exp64 = oracleFloat64List(oracle.byKey('daxpy'), 'y');
        final exp32 = oracleFloat64List(oracle.byKey('saxpy'), 'y');
        final exp128 = oracleFloat64List(oracle.byKey('zaxpy'), 'y');
        final expC64 = oracleFloat64List(oracle.byKey('caxpy'), 'y');

        using((arena) {
          final y64Ptr = allocF64(arena, y64);
          ffi_blas.cblas_daxpy(
            n,
            alphaReal,
            allocF64(arena, x64),
            1,
            y64Ptr,
            1,
          );
          expectCloseList(readF64(y64Ptr, n), exp64, tol: tolF64);

          final y32Ptr = allocF32(arena, y32);
          ffi_blas.cblas_saxpy(
            n,
            alphaReal,
            allocF32(arena, x32),
            1,
            y32Ptr,
            1,
          );
          expectCloseList(readF32(y32Ptr, n), exp32, tol: tolF32);

          final y128Ptr = allocC128(arena, yC128);
          ffi_blas.cblas_zaxpy(
            n,
            allocScalarC128(arena, alphaC128[0], alphaC128[1]),
            allocC128(arena, xC128).cast<Void>(),
            1,
            y128Ptr.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF64(y128Ptr, 2 * n), exp128, tol: tolC128);

          final yC64Ptr = allocC64(arena, yC64);
          ffi_blas.cblas_caxpy(
            n,
            allocScalarC64(arena, alphaC64[0], alphaC64[1]),
            allocC64(arena, xC64).cast<Void>(),
            1,
            yC64Ptr.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF32(yC64Ptr, 2 * n), expC64, tol: tolC64);
        });

        final yCopy = Float64List.fromList(y64);
        axpy(alphaReal, x64, yCopy);
        expectCloseList(yCopy, exp64, tol: tolF64);
      },
    );

    test(
      '[F6] scal across f32, f64, c64, c128 (raw cblas_{s,d,c,z}scal and high-level) vs oracle',
      () {
        final exp64 = oracleFloat64List(oracle.byKey('dscal'), 'x');
        final exp32 = oracleFloat64List(oracle.byKey('sscal'), 'x');
        final exp128 = oracleFloat64List(oracle.byKey('zscal'), 'x');
        final expC64 = oracleFloat64List(oracle.byKey('cscal'), 'x');

        using((arena) {
          final x64Ptr = allocF64(arena, x64);
          ffi_blas.cblas_dscal(n, alphaReal, x64Ptr, 1);
          expectCloseList(readF64(x64Ptr, n), exp64, tol: tolF64);

          final x32Ptr = allocF32(arena, x32);
          ffi_blas.cblas_sscal(n, alphaReal, x32Ptr, 1);
          expectCloseList(readF32(x32Ptr, n), exp32, tol: tolF32);

          final x128Ptr = allocC128(arena, xC128);
          ffi_blas.cblas_zscal(
            n,
            allocScalarC128(arena, alphaC128[0], alphaC128[1]),
            x128Ptr.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF64(x128Ptr, 2 * n), exp128, tol: tolC128);

          final xC64Ptr = allocC64(arena, xC64);
          ffi_blas.cblas_cscal(
            n,
            allocScalarC64(arena, alphaC64[0], alphaC64[1]),
            xC64Ptr.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF32(xC64Ptr, 2 * n), expC64, tol: tolC64);
        });

        final xCopy = Float64List.fromList(x64);
        scal(alphaReal, xCopy);
        expectCloseList(xCopy, exp64, tol: tolF64);
      },
    );

    test(
      '[F6] real-scalar complex scale csscal and zdscal (raw cblas_csscal/zdscal and high-level) vs oracle',
      () {
        final exp128 = oracleFloat64List(oracle.byKey('zdscal'), 'x');
        final exp64 = oracleFloat64List(oracle.byKey('csscal'), 'x');

        using((arena) {
          final zPtr = allocC128(arena, xC128);
          ffi_blas.cblas_zdscal(n, alphaReal, zPtr.cast<Void>(), 1);
          expectCloseComplexList(readF64(zPtr, 2 * n), exp128, tol: tolC128);

          final cPtr = allocC64(arena, xC64);
          ffi_blas.cblas_csscal(n, alphaReal, cPtr.cast<Void>(), 1);
          expectCloseComplexList(readF32(cPtr, 2 * n), exp64, tol: tolC64);
        });

        // Cross-check exact scaling property on interleaved doubles via high-level scal.
        final hlCheck = Float64List.fromList(xC128);
        scal(alphaReal, hlCheck);
        expectCloseComplexList(hlCheck, exp128, tol: tolC128);
      },
    );

    test(
      '[F6] copy and swap across f32, f64, c64, c128 (raw cblas_{s,d,c,z}copy/swap and high-level) vs oracle',
      () {
        final expDcopy = oracleFloat64List(oracle.byKey('dcopy'), 'y');
        final expZswapX = oracleFloat64List(oracle.byKey('zswap'), 'x');
        final expZswapY = oracleFloat64List(oracle.byKey('zswap'), 'y');

        using((arena) {
          final y64Ptr = allocF64(arena, y64);
          ffi_blas.cblas_dcopy(n, allocF64(arena, x64), 1, y64Ptr, 1);
          expectCloseList(readF64(y64Ptr, n), expDcopy, tol: tolF64);

          final y32Ptr = allocF32(arena, y32);
          ffi_blas.cblas_scopy(n, allocF32(arena, x32), 1, y32Ptr, 1);
          expectCloseList(readF32(y32Ptr, n), x32, tol: tolF32);

          final yC64Ptr = allocC64(arena, yC64);
          ffi_blas.cblas_ccopy(
            n,
            allocC64(arena, xC64).cast<Void>(),
            1,
            yC64Ptr.cast<Void>(),
            1,
          );
          expectCloseComplexList(readF32(yC64Ptr, 2 * n), xC64, tol: tolC64);

          final x128Ptr = allocC128(arena, xC128);
          final y128Ptr = allocC128(arena, yC128);
          ffi_blas.cblas_zswap(
            n,
            x128Ptr.cast<Void>(),
            1,
            y128Ptr.cast<Void>(),
            1,
          );
          expectCloseComplexList(
            readF64(x128Ptr, 2 * n),
            expZswapX,
            tol: tolC128,
          );
          expectCloseComplexList(
            readF64(y128Ptr, 2 * n),
            expZswapY,
            tol: tolC128,
          );

          final sxPtr = allocF32(arena, x32);
          final syPtr = allocF32(arena, y32);
          ffi_blas.cblas_sswap(n, sxPtr, 1, syPtr, 1);
          expectCloseList(readF32(sxPtr, n), y32, tol: tolF32);
          expectCloseList(readF32(syPtr, n), x32, tol: tolF32);

          final cxPtr = allocC64(arena, xC64);
          final cyPtr = allocC64(arena, yC64);
          ffi_blas.cblas_cswap(n, cxPtr.cast<Void>(), 1, cyPtr.cast<Void>(), 1);
          expectCloseComplexList(readF32(cxPtr, 2 * n), yC64, tol: tolC64);
          expectCloseComplexList(readF32(cyPtr, 2 * n), xC64, tol: tolC64);
        });

        final dst = Float64List(n);
        copyVector(x64, dst);
        expectCloseList(dst, expDcopy, tol: tolF64);

        final sx = Float64List.fromList(x64);
        final sy = Float64List.fromList(y64);
        swapVector(sx, sy);
        expectCloseList(sx, y64, tol: tolF64);
        expectCloseList(sy, x64, tol: tolF64);
      },
    );
  });
}
