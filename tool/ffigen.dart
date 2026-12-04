// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

/// Generates the raw FFI bindings in lib/src/bindings/.
///
/// Run from the package root with `dart run tool/ffigen.dart`.
library;

import 'dart:io';

import 'package:ffigen/ffigen.dart';

const _preamble = '''
// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).
''';

/// The CBLAS functions and the OpenBLAS thread control and runtime info.
final _cblasFunctions = _fullMatch([
  // Level 1
  'cblas_[sd]dot',
  'cblas_[cz]dot[uc]_sub',
  'cblas_(s|d|sc|dz)nrm2',
  'cblas_(s|d|sc|dz)asum',
  'cblas_i[sdcz]amax',
  'cblas_[sdcz]axpy',
  'cblas_(s|d|c|z|cs|zd)scal',
  'cblas_[sdcz]copy',
  'cblas_[sdcz]swap',
  // Level 2
  'cblas_[sdcz]gemv',
  'cblas_[sdcz]trmv',
  'cblas_[sdcz]trsv',
  'cblas_[sd]ger',
  'cblas_[cz]ger[uc]',
  'cblas_[sd]symv',
  'cblas_[cz]hemv',
  // Level 3
  'cblas_[sdcz]gemm',
  'cblas_[sdcz]trmm',
  'cblas_[sdcz]trsm',
  'cblas_[sdcz]syrk',
  'cblas_[cz]herk',
  'cblas_[sdcz]symm',
  'cblas_[cz]hemm',
  // OpenBLAS threading and runtime info
  'openblas_set_num_threads',
  'openblas_set_num_threads_local',
  'openblas_get_num_threads',
  'openblas_get_num_procs',
  'openblas_get_config',
  'openblas_get_corename',
  'openblas_get_parallel',
]);

/// The LAPACKE drivers and computational routines the package binds.
final _lapackeFunctions = _fullMatch([
  'LAPACKE_[sdcz]gesv(_work)?',
  'LAPACKE_[sdcz]getrf(_work)?',
  'LAPACKE_[sdcz]getri(_work)?',
  'LAPACKE_[sdcz]potrf(_work)?',
  'LAPACKE_[sdcz]potrs(_work)?',
  'LAPACKE_[sdcz]geqrf(_work)?',
  'LAPACKE_[sd]orgqr(_work)?',
  'LAPACKE_[cz]ungqr(_work)?',
  'LAPACKE_[sdcz]gesdd(_work)?',
  'LAPACKE_[sdcz]gesvd(_work)?',
  'LAPACKE_[sd]syevd(_work)?',
  'LAPACKE_[cz]heevd(_work)?',
  'LAPACKE_[sdcz]geev(_work)?',
  'LAPACKE_[sdcz]gelsd(_work)?',
]);

Future<void> main() async {
  final packageRoot = Platform.script.resolve('../');
  final headers = packageRoot.resolve('third_party/headers/');
  final bindings = packageRoot.resolve('lib/src/bindings/');

  await _generate(
    headers: headers,
    entryPoint: 'cblas.h',
    includedHeaders: {'cblas.h', 'openblas_config.h'},
    compilerOptions: ['-DFORCE_OPENBLAS_COMPLEX_STRUCT'],
    bindings: bindings.resolve('cblas_bindings.g.dart'),
    recordUseMapping: bindings.resolve('cblas_record_use_mapping.g.dart'),
    assetId: 'package:openblas_lapacke/src/bindings/cblas_bindings.g.dart',
    visitor: Visitor(
      func: (node) {
        node.isIncluded =
            _cblasFunctions.hasMatch(node.originalName) &&
            // By-value complex returns are ABI-fragile, use
            // cblas_{c,z}dot{u,c}_sub instead.
            !RegExp(r'^cblas_[cz]dot[uc]$').hasMatch(node.originalName);
        // Lets the link hook keep only the functions an application uses.
        node.recordUse = node.isIncluded;
      },
      struct: (node) {
        node.isIncluded = const {
          'openblas_complex_float',
          'openblas_complex_double',
        }.contains(node.originalName);
      },
      enumClass: (node) {
        node.isIncluded = const {
          'CBLAS_ORDER',
          'CBLAS_TRANSPOSE',
          'CBLAS_UPLO',
          'CBLAS_DIAG',
          'CBLAS_SIDE',
        }.contains(node.originalName);
        node.style = EnumStyle.intConstants;
        node.silenceWarning = true;
      },
      macroConstant: (node) {
        node.isIncluded = const {
          'OPENBLAS_SEQUENTIAL',
          'OPENBLAS_THREAD',
          'OPENBLAS_OPENMP',
        }.contains(node.originalName);
      },
      typealias: (node) {
        if (node.originalName == 'blasint') {
          node.isIncluded = TypealiasInclude.always;
        }
      },
    ),
  );

  await _generate(
    headers: headers,
    entryPoint: 'lapacke.h',
    includedHeaders: {'lapacke.h', 'lapacke_config.h'},
    compilerOptions: ['-DHAVE_LAPACK_CONFIG_H', '-DLAPACK_COMPLEX_STRUCTURE'],
    bindings: bindings.resolve('lapacke_bindings.g.dart'),
    recordUseMapping: bindings.resolve('lapacke_record_use_mapping.g.dart'),
    assetId: 'package:openblas_lapacke/src/bindings/lapacke_bindings.g.dart',
    visitor: Visitor(
      func: (node) {
        node.isIncluded = _lapackeFunctions.hasMatch(node.originalName);
        // Lets the link hook keep only the functions an application uses.
        node.recordUse = node.isIncluded;
      },
      struct: (node) {
        const renames = {
          '_lapack_complex_float': 'lapack_complex_float',
          '_lapack_complex_double': 'lapack_complex_double',
        };
        final rename = renames[node.originalName];
        if (rename != null) {
          node.isIncluded = true;
          node.name = rename;
        }
      },
      macroConstant: (node) {
        node.isIncluded = const {
          'LAPACK_ROW_MAJOR',
          'LAPACK_COL_MAJOR',
          'LAPACK_WORK_MEMORY_ERROR',
          'LAPACK_TRANSPOSE_MEMORY_ERROR',
        }.contains(node.originalName);
      },
    ),
  );
}

Future<void> _generate({
  required Uri headers,
  required String entryPoint,
  required Set<String> includedHeaders,
  required List<String> compilerOptions,
  required Uri bindings,
  required Uri recordUseMapping,
  required String assetId,
  required Visitor visitor,
}) async {
  final included = {
    for (final header in includedHeaders) headers.resolve(header).path,
  };
  await FfiGenerator(
    input: Input(
      entryPoints: [headers.resolve(entryPoint)],
      include: (header) => included.contains(header.path),
      compilerOptions: ['-I${headers.toFilePath()}', ...compilerOptions],
    ),
    output: Output(
      dart: DartOutput(path: bindings),
      // Maps the Dart names of the functions to their symbols, for the link
      // hook.
      // ignore: experimental_member_use
      recordUseMapping: recordUseMapping,
      style: NativeExternalBindings(assetId: assetId),
      preamble: _preamble,
    ),
    visitors: [visitor],
  ).generate();
}

/// A pattern matching the names that fully match one of [patterns].
RegExp _fullMatch(List<String> patterns) =>
    RegExp('^(?:${patterns.map((p) => '(?:$p)').join('|')})\$');
