// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:hooks/hooks.dart';
import 'package:logging/logging.dart';
import 'package:meta/meta.dart';
import 'package:native_toolchain_c/native_toolchain_c.dart';
import 'package:openblas_lapacke/src/bindings/cblas_record_use_mapping.g.dart'
    as cblas_mapping;
import 'package:openblas_lapacke/src/bindings/lapacke_record_use_mapping.g.dart'
    as lapacke_mapping;
import 'package:openblas_lapacke/src/hook_helpers/build_options.dart';
import 'package:openblas_lapacke/src/hook_helpers/fetcher.dart';
import 'package:openblas_lapacke/src/hook_helpers/hashes.dart'
    show fileHashes, version;
import 'package:openblas_lapacke/src/hook_helpers/prebuilt.dart';
import 'package:openblas_lapacke/src/hook_helpers/target.dart';
import 'package:openblas_lapacke/src/hook_helpers/tree_shaking.dart';

/// Entry point for the `openblas` native link hook.
Future<void> main(List<String> args) => runOpenBlasLinkHook(args);

/// Links a dynamic library from a static library.
///
/// Links the library `name` from [staticLibrary], exporting only [symbols]
/// (or all symbols if `null`), with the extra linker [flags] (without `-Wl,`)
/// and against the [libraries] (by `-l` name, found next to the output).
/// Returns the linked library.
typedef LinkLibrary =
    Future<Uri> Function({
      required LinkInput input,
      required LinkOutputBuilder output,
      required String name,
      required Uri staticLibrary,
      required List<String>? symbols,
      required List<String> flags,
      required List<String> libraries,
    });

/// Executes the `openblas` native link hook.
///
/// When linking is enabled, hook/build.dart sends the static `libopenblas`
/// and `liblapacke` here instead of bundling the dynamic libraries. This
/// links them into dynamic libraries with only the functions that the
/// application uses, according to the recorded uses of the bindings.
///
/// `liblapacke` keeps linking against `libopenblas`, so that there is a single
/// OpenBLAS (with one thread pool, and `openblas_set_num_threads` applying to
/// LAPACK) as with the prebuilt dynamic libraries. `libopenblas` therefore
/// keeps the used CBLAS functions plus everything the kept LAPACKE functions
/// need from it.
///
/// If linking fails in the default `fetch` build mode, for example without a
/// C toolchain, this falls back to the prebuilt dynamic libraries.
///
/// The optional overrides are strictly for in-process testing.
@visibleForTesting
Future<void> runOpenBlasLinkHook(
  List<String> args, {
  @visibleForTesting Map<String, String>? fileHashesOverride,
  @visibleForTesting String? versionOverride,
  @visibleForTesting ArtifactFetcher? fetcherOverride,
  @visibleForTesting LinkLibrary? linkLibraryOverride,
}) async {
  await link(args, (input, output) async {
    if (!input.config.buildCodeAssets) {
      return;
    }
    final staticLibraries = {
      for (final asset in input.assets.code)
        if (asset.linkMode is StaticLinking) asset.id: asset.file!,
    };
    final cblasStatic =
        staticLibraries['package:${input.packageName}/$cblasAssetName'];
    final lapackeStatic =
        staticLibraries['package:${input.packageName}/$lapackeAssetName'];
    if (cblasStatic == null || lapackeStatic == null) {
      // hook/build.dart bundled dynamic libraries instead.
      return;
    }

    final logger = Logger('')
      ..level = Level.ALL
      ..onRecord.listen((record) => stdout.writeln(record.message));
    try {
      final assets = await _treeShake(
        input: input,
        output: output,
        cblasStatic: cblasStatic,
        lapackeStatic: lapackeStatic,
        linkLibrary: linkLibraryOverride ?? _linker(logger),
      );
      output.assets.code.addAll(assets);
    } catch (e, s) {
      // Tree-shaking only makes the libraries smaller, so a missing or broken
      // C toolchain should not fail the build if there are equivalent
      // prebuilt libraries. This also catches errors, as native_toolchain_c
      // throws a `ToolError`, which extends `Error` and is not exported, if it
      // finds no toolchain.
      stdout.writeln('openblas_lapacke: linking failed: $e\n$s');
      final fellBack = await _fallBackToPrebuiltLibraries(
        input: input,
        output: output,
        linkError: e,
        hashes: fileHashesOverride ?? fileHashes,
        releaseVersion: versionOverride ?? version,
        fetcher: fetcherOverride ?? ArtifactFetcher(),
      );
      if (!fellBack) rethrow;
    }
  });
}

/// Links the tree-shaken libraries and returns their code assets.
///
/// Doesn't add anything to [output], so that a failure halfway doesn't leave
/// assets behind for the fallback.
Future<List<CodeAsset>> _treeShake({
  required LinkInput input,
  required LinkOutputBuilder output,
  required Uri cblasStatic,
  required Uri lapackeStatic,
  required LinkLibrary linkLibrary,
}) async {
  final os = input.config.code.targetOS;
  final isApple = os == OS.macOS || os == OS.iOS;
  final recordedUses = input.recordedUses;

  final List<String>? cblasSymbols;
  final List<String>? lapackeSymbols;
  if (recordedUses == null) {
    // For example with `flutter config --no-enable-record-use`.
    stdout.writeln(
      'openblas_lapacke: no recorded uses, keeping all functions.',
    );
    cblasSymbols = null;
    lapackeSymbols = null;
  } else {
    cblasSymbols = usedSymbols(
      recordedUses,
      cblasBindingsLibrary,
      cblas_mapping.recordUseMapping,
    );
    lapackeSymbols = usedSymbols(
      recordedUses,
      lapackeBindingsLibrary,
      lapacke_mapping.recordUseMapping,
    );
    stdout.writeln(
      'openblas_lapacke: the application uses ${cblasSymbols.length} '
      'OpenBLAS and ${lapackeSymbols.length} LAPACKE functions:\n'
      '  ${[...cblasSymbols, ...lapackeSymbols].join('\n  ')}',
    );
  }
  final usesLapacke = lapackeSymbols == null || lapackeSymbols.isNotEmpty;

  final List<String>? openblasSymbols;
  if (cblasSymbols == null) {
    openblasSymbols = null;
  } else {
    // What the used LAPACKE functions need from libopenblas: the imports of a
    // liblapacke linked with only those functions.
    final lapackeImports = <String>{};
    if (usesLapacke) {
      final probe = await linkLibrary(
        input: input,
        output: output,
        name: 'lapacke_imports',
        staticLibrary: lapackeStatic,
        symbols: lapackeSymbols,
        flags: isApple ? ['-undefined,dynamic_lookup'] : ['-z,undefs'],
        libraries: const [],
      );
      final probeFile = File.fromUri(probe);
      lapackeImports.addAll(undefinedSymbols(await probeFile.readAsBytes()));
      await probeFile.delete();
    }
    var defined = archiveSymbols(await File.fromUri(cblasStatic).readAsBytes());
    var imports = lapackeImports;
    if (isApple) {
      defined = stripMachOUnderscores(defined);
      imports = stripMachOUnderscores(imports);
    }
    openblasSymbols = openblasSymbolsToKeep(
      usedCblasSymbols: cblasSymbols,
      lapackeUndefinedSymbols: imports,
      openblasDefinedSymbols: defined,
    );
    stdout.writeln(
      'openblas_lapacke: keeping ${openblasSymbols.length} OpenBLAS symbols '
      '(${openblasSymbols.length - cblasSymbols.length} for LAPACKE).',
    );
  }

  final assets = <CodeAsset>[];
  if (openblasSymbols != null && openblasSymbols.isEmpty) {
    // The application uses no functions at all.
    return assets;
  }
  final openblas = await linkLibrary(
    input: input,
    output: output,
    name: 'openblas',
    staticLibrary: cblasStatic,
    symbols: openblasSymbols,
    flags: isApple
        ? ['-install_name,@rpath/libopenblas.dylib', '-no_deduplicate']
        : ['-soname,libopenblas.so', '-z,defs'],
    libraries: switch (os) {
      OS.linux => const ['m', 'pthread'],
      OS.android => const ['m'],
      _ => const [],
    },
  );
  assets.add(_bundled(input, cblasAssetName, openblas));

  if (usesLapacke) {
    final lapacke = await linkLibrary(
      input: input,
      output: output,
      name: 'lapacke',
      staticLibrary: lapackeStatic,
      symbols: lapackeSymbols,
      flags: isApple
          ? ['-install_name,@rpath/liblapacke.dylib', '-rpath,@loader_path']
          : ['-soname,liblapacke.so', '-z,defs'],
      libraries: isApple ? const ['openblas'] : const ['openblas', 'm'],
    );
    assets.add(_bundled(input, lapackeAssetName, lapacke));
  }
  return assets;
}

CodeAsset _bundled(LinkInput input, String name, Uri file) => CodeAsset(
  package: input.packageName,
  name: name,
  linkMode: DynamicLoadingBundled(),
  file: file,
);

/// Links with native_toolchain_c's [CLinker], into the output directory of
/// the link hook.
LinkLibrary _linker(Logger logger) =>
    ({
      required input,
      required output,
      required name,
      required staticLibrary,
      required symbols,
      required flags,
      required libraries,
    }) async {
      await CLinker.library(
        name: name,
        packageName: input.packageName,
        sources: [staticLibrary.toFilePath()],
        frameworks: const [],
        libraries: libraries,
        linkerOptions: LinkerOptions.treeshake(
          flags: flags,
          symbolsToKeep: symbols,
        ),
        linkModePreference: LinkModePreference.dynamic,
      ).run(input: input, output: output, logger: logger);
      return input.outputDirectory.resolve(
        input.config.code.targetOS.dylibFileName(name),
      );
    };

/// Bundles the prebuilt, not tree-shaken, dynamic libraries after linking the
/// static libraries failed with [linkError].
///
/// Returns `false` if there are no equivalent prebuilt libraries to fall back
/// to.
Future<bool> _fallBackToPrebuiltLibraries({
  required LinkInput input,
  required LinkOutputBuilder output,
  required Object linkError,
  required Map<String, String> hashes,
  required String releaseVersion,
  required ArtifactFetcher fetcher,
}) async {
  final target = OpenBlasTarget.fromCodeConfig(input.config.code);
  final options = OpenBlasBuildOptions.fromDefines(input.userDefines);
  if (options.buildMode != OpenBlasBuildMode.fetch) {
    // hook/build.dart only sends static libraries in `fetch` mode, but don't
    // swap in other libraries should that change.
    return false;
  }
  final libraries = await fetchPrebuiltLibraries(
    outputDirectoryShared: input.outputDirectoryShared,
    target: target,
    options: options,
    hashes: hashes,
    releaseVersion: releaseVersion,
    fetcher: fetcher,
    static: false,
  );
  final reason = switch (linkError) {
    // native_toolchain_c puts the whole linker command, which has an argument
    // for each kept symbol, into the message.
    ProcessException(:final executable) =>
      'ProcessException: $executable failed',
    // The first line only, to keep the warning to one paragraph.
    _ => linkError.toString().split('\n').first,
  };
  stderr.writeln(
    'Warning: package:openblas_lapacke could not tree-shake its native '
    'libraries for ${target.targetKey}, so it bundles the prebuilt dynamic '
    'libraries of release $releaseVersion instead, which are not tree-shaken '
    'and therefore larger. To enable tree-shaking, install a C toolchain '
    '(compiler and linker) for ${target.targetKey}. Linking failed with: '
    '$reason',
  );
  output.assets.code.addAll([
    _bundled(input, cblasAssetName, libraries.cblas),
    _bundled(input, lapackeAssetName, libraries.lapacke),
  ]);
  return true;
}
