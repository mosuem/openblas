// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'build_options.dart';
import 'fetcher.dart';
import 'target.dart';

/// The downloaded and verified prebuilt libraries of a target.
typedef PrebuiltLibraries = ({Uri cblas, Uri lapacke});

/// Whether [hashes] pins the static libraries of [target].
///
/// Releases before the link hook existed only have dynamic libraries, so
/// `fetch` mode only routes static libraries to the link hook if they are
/// pinned.
bool hasPinnedStaticLibraries(
  OpenBlasTarget target,
  Map<String, String> hashes,
) =>
    target.hasStaticArtifacts &&
    hashes.containsKey(target.cblasStaticArtifactName) &&
    hashes.containsKey(target.lapackeStaticArtifactName);

/// Downloads (or reuses from [outputDirectoryShared]) and verifies the
/// prebuilt libraries of [target] pinned in [hashes].
///
/// Fetches the static libraries if [static] is true, otherwise the dynamic
/// ones.
Future<PrebuiltLibraries> fetchPrebuiltLibraries({
  required Uri outputDirectoryShared,
  required OpenBlasTarget target,
  required OpenBlasBuildOptions options,
  required Map<String, String> hashes,
  required String releaseVersion,
  required ArtifactFetcher fetcher,
  required bool static,
}) async {
  final validatedVersion = OpenBlasBuildOptions.validateReleaseVersion(
    releaseVersion,
  );

  Future<Uri> fetch(String? artifactName, String canonicalFileName) async {
    if (artifactName == null) {
      throw StateError(
        'There are no static libraries for ${target.targetKey}.',
      );
    }
    final expectedHash = hashes[artifactName];
    if (expectedHash == null) {
      throw StateError(
        'Missing pinned SHA-256 digest for $artifactName in hashes.dart.',
      );
    }
    return fetcher.fetchVerified(
      outputDirectoryShared: outputDirectoryShared,
      version: validatedVersion,
      targetKey: target.targetKey,
      artifactName: artifactName,
      canonicalFileName: canonicalFileName,
      downloadUri: options.artifactUri(validatedVersion, artifactName),
      expectedSha256: expectedHash,
    );
  }

  if (static) {
    return (
      cblas: await fetch(
        target.cblasStaticArtifactName,
        target.cblasStaticCanonicalName,
      ),
      lapacke: await fetch(
        target.lapackeStaticArtifactName,
        target.lapackeStaticCanonicalName,
      ),
    );
  }
  return (
    cblas: await fetch(target.cblasArtifactName, target.cblasCanonicalName),
    lapacke: await fetch(
      target.lapackeArtifactName,
      target.lapackeCanonicalName,
    ),
  );
}
