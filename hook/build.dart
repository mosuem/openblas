// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:hooks/hooks.dart';
import 'package:meta/meta.dart';
import 'package:openblas_lapacke/src/hook_helpers/build_options.dart';
import 'package:openblas_lapacke/src/hook_helpers/fetcher.dart';
import 'package:openblas_lapacke/src/hook_helpers/hashes.dart'
    show fileHashes, version;
import 'package:openblas_lapacke/src/hook_helpers/target.dart';

/// Entry point for the `openblas` native build hook.
Future<void> main(List<String> args) => runOpenBlasBuildHook(args);

/// Executes the `openblas` native build hook.
///
/// Optional overrides are strictly for in-process testing via
/// `testCodeBuildHook` and are never populated from user-defines.
@visibleForTesting
Future<void> runOpenBlasBuildHook(
  List<String> args, {
  @visibleForTesting Map<String, String>? fileHashesOverride,
  @visibleForTesting String? versionOverride,
  @visibleForTesting ArtifactFetcher? fetcherOverride,
}) async {
  await build(args, (input, output) async {
    if (!input.config.buildCodeAssets) {
      return;
    }

    final codeConfig = input.config.code;
    if (codeConfig.linkModePreference == LinkModePreference.static) {
      throw UnsupportedError(
        'package:openblas_lapacke currently supports dynamic linking only '
        '(LinkModePreference.static is unsupported).',
      );
    }

    final options = OpenBlasBuildOptions.fromDefines(input.userDefines);
    final target = OpenBlasTarget.fromCodeConfig(codeConfig);

    switch (options.buildMode) {
      case OpenBlasBuildMode.system:
        _addSystemAssets(
          input: input,
          output: output,
          target: target,
          options: options,
        );
      case OpenBlasBuildMode.local:
        await _addLocalAssets(
          input: input,
          output: output,
          target: target,
          options: options,
        );
      case OpenBlasBuildMode.fetch:
        await _addFetchedAssets(
          input: input,
          output: output,
          target: target,
          options: options,
          hashes: fileHashesOverride ?? fileHashes,
          releaseVersion: versionOverride ?? version,
          fetcher: fetcherOverride ?? ArtifactFetcher(),
        );
    }

    output.dependencies.add(input.packageRoot.resolve('pubspec.yaml'));
  });
}

void _addSystemAssets({
  required BuildInput input,
  required BuildOutputBuilder output,
  required OpenBlasTarget target,
  required OpenBlasBuildOptions options,
}) {
  final cblasLib = options.cblasLibrary ?? target.defaultSystemCblasLibrary;
  final lapackeLib =
      options.lapackeLibrary ?? target.defaultSystemLapackeLibrary;

  output.assets.code.add(
    CodeAsset(
      package: input.packageName,
      name: cblasAssetName,
      linkMode: DynamicLoadingSystem(Uri.file(cblasLib)),
    ),
  );
  output.assets.code.add(
    CodeAsset(
      package: input.packageName,
      name: lapackeAssetName,
      linkMode: DynamicLoadingSystem(Uri.file(lapackeLib)),
    ),
  );
}

Future<void> _addLocalAssets({
  required BuildInput input,
  required BuildOutputBuilder output,
  required OpenBlasTarget target,
  required OpenBlasBuildOptions options,
}) async {
  final cblasSource = _resolveLocalLibraryUri(
    explicitPath: options.localCblasPath,
    directoryPath: options.localPath,
    canonicalName: target.cblasCanonicalName,
    artifactName: target.cblasArtifactName,
    label: 'CBLAS/OpenBLAS',
  );
  final lapackeSource = _resolveLocalLibraryUri(
    explicitPath: options.localLapackePath,
    directoryPath: options.localPath,
    canonicalName: target.lapackeCanonicalName,
    artifactName: target.lapackeArtifactName,
    label: 'LAPACKE',
  );

  final outDir = Directory.fromUri(input.outputDirectory);
  await outDir.create(recursive: true);

  final cblasDest = File.fromUri(outDir.uri.resolve(target.cblasCanonicalName));
  final lapackeDest = File.fromUri(
    outDir.uri.resolve(target.lapackeCanonicalName),
  );

  await _copyIfDifferent(File.fromUri(cblasSource), cblasDest);
  await _copyIfDifferent(File.fromUri(lapackeSource), lapackeDest);

  output.dependencies.addAll(<Uri>{cblasSource, lapackeSource});

  output.assets.code.add(
    CodeAsset(
      package: input.packageName,
      name: cblasAssetName,
      linkMode: DynamicLoadingBundled(),
      file: cblasDest.uri,
    ),
  );
  output.assets.code.add(
    CodeAsset(
      package: input.packageName,
      name: lapackeAssetName,
      linkMode: DynamicLoadingBundled(),
      file: lapackeDest.uri,
    ),
  );
}

Future<void> _copyIfDifferent(File source, File destination) async {
  final resolvedSource = await source.resolveSymbolicLinks();
  if (await destination.exists()) {
    final resolvedDest = await destination.resolveSymbolicLinks();
    if (resolvedSource == resolvedDest) {
      return;
    }
  }
  final tempDest = File(
    '${destination.path}.tmp.$pid.${DateTime.now().microsecondsSinceEpoch}',
  );
  var renamed = false;
  try {
    await File(resolvedSource).copy(tempDest.path);
    await tempDest.rename(destination.path);
    renamed = true;
  } finally {
    if (!renamed && await tempDest.exists()) {
      try {
        await tempDest.delete();
      } catch (_) {}
    }
  }
}

Uri _resolveLocalLibraryUri({
  required Uri? explicitPath,
  required Uri? directoryPath,
  required String canonicalName,
  required String artifactName,
  required String label,
}) {
  if (explicitPath != null) {
    final file = File.fromUri(explicitPath);
    if (!file.existsSync()) {
      throw FileSystemException(
        'Local $label shared library not found.',
        file.path,
      );
    }
    return file.uri;
  }

  if (directoryPath == null) {
    throw ArgumentError(
      'Missing local path configuration for $label shared library.',
    );
  }

  final normalizedDir = Directory.fromUri(directoryPath).uri;
  final canonicalFile = File.fromUri(normalizedDir.resolve(canonicalName));
  if (canonicalFile.existsSync()) {
    return canonicalFile.uri;
  }

  final artifactFile = File.fromUri(normalizedDir.resolve(artifactName));
  if (artifactFile.existsSync()) {
    return artifactFile.uri;
  }

  throw FileSystemException(
    'Local $label shared library not found in ${Directory.fromUri(normalizedDir).path} '
    '(checked $canonicalName and $artifactName).',
    canonicalFile.path,
  );
}

Future<void> _addFetchedAssets({
  required BuildInput input,
  required BuildOutputBuilder output,
  required OpenBlasTarget target,
  required OpenBlasBuildOptions options,
  required Map<String, String> hashes,
  required String releaseVersion,
  required ArtifactFetcher fetcher,
}) async {
  final validatedVersion = OpenBlasBuildOptions.validateReleaseVersion(
    releaseVersion,
  );
  final expectedCblasHash = hashes[target.cblasArtifactName];
  if (expectedCblasHash == null) {
    throw StateError(
      'Missing pinned SHA-256 digest for ${target.cblasArtifactName} '
      'in hashes.dart.',
    );
  }

  final expectedLapackeHash = hashes[target.lapackeArtifactName];
  if (expectedLapackeHash == null) {
    throw StateError(
      'Missing pinned SHA-256 digest for ${target.lapackeArtifactName} '
      'in hashes.dart.',
    );
  }

  final cblasFile = await fetcher.fetchVerified(
    outputDirectoryShared: input.outputDirectoryShared,
    version: validatedVersion,
    targetKey: target.targetKey,
    artifactName: target.cblasArtifactName,
    canonicalFileName: target.cblasCanonicalName,
    downloadUri: options.artifactUri(
      validatedVersion,
      target.cblasArtifactName,
    ),
    expectedSha256: expectedCblasHash,
  );

  final lapackeFile = await fetcher.fetchVerified(
    outputDirectoryShared: input.outputDirectoryShared,
    version: validatedVersion,
    targetKey: target.targetKey,
    artifactName: target.lapackeArtifactName,
    canonicalFileName: target.lapackeCanonicalName,
    downloadUri: options.artifactUri(
      validatedVersion,
      target.lapackeArtifactName,
    ),
    expectedSha256: expectedLapackeHash,
  );

  output.assets.code.add(
    CodeAsset(
      package: input.packageName,
      name: cblasAssetName,
      linkMode: DynamicLoadingBundled(),
      file: cblasFile,
    ),
  );
  output.assets.code.add(
    CodeAsset(
      package: input.packageName,
      name: lapackeAssetName,
      linkMode: DynamicLoadingBundled(),
      file: lapackeFile,
    ),
  );
}
