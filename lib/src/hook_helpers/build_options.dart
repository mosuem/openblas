// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:io';

import 'package:hooks/hooks.dart';

/// Default GitHub Releases base URL for prebuilt `openblas` binaries.
const String defaultReleaseBaseUrl =
    'https://github.com/mosuem/openblas/releases/download';

/// Native library resolution mode for `package:openblas_lapacke`.
enum OpenBlasBuildMode {
  /// Download prebuilt binaries from pinned GitHub Releases with SHA-256
  /// verification.
  fetch,

  /// Resolve system-installed shared libraries dynamically at runtime.
  system,

  /// Bundle locally provided shared libraries.
  local,
}

/// Parsed user-defines controlling `package:openblas_lapacke` `hook/build.dart`.
final class OpenBlasBuildOptions {
  /// Selected native library resolution mode.
  final OpenBlasBuildMode buildMode;

  /// Optional override for the CBLAS/OpenBLAS system library name or path.
  final String? cblasLibrary;

  /// Optional override for the LAPACKE system library name or path.
  final String? lapackeLibrary;

  /// Optional normalized directory URI containing local shared libraries.
  final Uri? localPath;

  /// Optional file URI for the local CBLAS/OpenBLAS shared library.
  final Uri? localCblasPath;

  /// Optional file URI for the local LAPACKE shared library.
  final Uri? localLapackePath;

  /// Base URL from which prebuilt release artifacts are fetched.
  final Uri releaseBaseUrl;

  /// Creates validated build options.
  const OpenBlasBuildOptions({
    required this.buildMode,
    required this.releaseBaseUrl,
    this.cblasLibrary,
    this.lapackeLibrary,
    this.localPath,
    this.localCblasPath,
    this.localLapackePath,
  });

  /// Parses `hooks.user_defines.openblas_lapacke` with strict validation.
  ///
  /// Defaults to [OpenBlasBuildMode.fetch] only when `buildMode` is omitted
  /// (`null`). Throws [FormatException] with actionable configuration
  /// instructions on invalid types, empty values, or unrecognized modes.
  ///
  /// Never reads expected SHA-256 hash overrides from user-defines.
  factory OpenBlasBuildOptions.fromDefines(HookInputUserDefines defines) {
    final buildMode = _parseBuildMode(defines['buildMode']);
    final cblasLibrary = _readOptionalString(defines, 'cblasLibrary');
    final lapackeLibrary = _readOptionalString(defines, 'lapackeLibrary');
    final rawBaseUrl = _readOptionalString(defines, 'releaseBaseUrl');
    final releaseBaseUrl = parseReleaseBaseUrl(
      rawBaseUrl ?? defaultReleaseBaseUrl,
    );
    final localPath = _readOptionalPath(
      defines,
      'localPath',
      isDirectory: true,
    );
    final localCblasPath = _readOptionalPath(defines, 'localCblasPath');
    final localLapackePath = _readOptionalPath(defines, 'localLapackePath');

    if (buildMode == OpenBlasBuildMode.local &&
        localPath == null &&
        (localCblasPath == null || localLapackePath == null)) {
      throw FormatException(
        _formatUsageError(
          'buildMode "local" requires either "localPath" (directory) or both '
          '"localCblasPath" and "localLapackePath".',
        ),
      );
    }

    return OpenBlasBuildOptions(
      buildMode: buildMode,
      cblasLibrary: cblasLibrary,
      lapackeLibrary: lapackeLibrary,
      localPath: localPath,
      localCblasPath: localCblasPath,
      localLapackePath: localLapackePath,
      releaseBaseUrl: releaseBaseUrl,
    );
  }

  /// Resolves the download [Uri] for [artifactName] under [version].
  Uri artifactUri(String version, String artifactName) {
    final normalizedVersion = version.replaceAll(RegExp(r'^/+|/+$'), '');
    final normalizedArtifact = artifactName.replaceAll(RegExp(r'^/+'), '');
    final baseWithSlash = releaseBaseUrl.path.endsWith('/')
        ? releaseBaseUrl
        : releaseBaseUrl.replace(path: '${releaseBaseUrl.path}/');
    return baseWithSlash.resolve('$normalizedVersion/$normalizedArtifact');
  }

  /// Parses and validates an HTTP(S) release base URL.
  static Uri parseReleaseBaseUrl(String rawUrl) {
    final uri = Uri.tryParse(rawUrl.trim());
    if (uri == null ||
        !uri.hasScheme ||
        (uri.scheme != 'http' && uri.scheme != 'https') ||
        uri.host.isEmpty ||
        uri.hasQuery ||
        uri.hasFragment ||
        (uri.hasPort && (uri.port < 1 || uri.port > 65535))) {
      throw FormatException(
        _formatUsageError(
          'Invalid user-define "releaseBaseUrl": "$rawUrl". '
          'Expected an http:// or https:// URL with a non-empty host and no '
          'query or fragment.',
        ),
      );
    }
    final normalizedPath = uri.path.replaceFirst(RegExp(r'/+$'), '');
    return uri.replace(path: normalizedPath);
  }

  static final RegExp _releaseTagPattern = RegExp(
    r'^[A-Za-z0-9][A-Za-z0-9._+-]*$',
  );

  /// Validates and trims a release version tag.
  static String validateReleaseVersion(String rawVersion) {
    final trimmed = rawVersion.trim();
    if (trimmed.isEmpty ||
        trimmed.contains('..') ||
        !_releaseTagPattern.hasMatch(trimmed)) {
      throw FormatException(
        'Invalid release version tag "$rawVersion". Expected characters '
        '[A-Za-z0-9._+-] without "..", slashes, whitespace, or control chars.',
      );
    }
    return trimmed;
  }

  static OpenBlasBuildMode _parseBuildMode(Object? raw) {
    if (raw == null) {
      return OpenBlasBuildMode.fetch;
    }
    if (raw is! String) {
      throw FormatException(
        _formatUsageError(
          'Invalid user-define "buildMode": expected String, '
          'got ${raw.runtimeType}.',
        ),
      );
    }
    return switch (raw.trim()) {
      'fetch' => OpenBlasBuildMode.fetch,
      'system' => OpenBlasBuildMode.system,
      'local' => OpenBlasBuildMode.local,
      _ => throw FormatException(
        _formatUsageError(
          'Unsupported buildMode "$raw". Expected one of: '
          '${OpenBlasBuildMode.values.map((m) => m.name).join(', ')}.',
        ),
      ),
    };
  }

  static String? _readOptionalString(HookInputUserDefines defines, String key) {
    final raw = defines[key];
    if (raw == null) {
      return null;
    }
    if (raw is! String) {
      throw FormatException(
        _formatUsageError(
          'Invalid user-define "$key": expected String, '
          'got ${raw.runtimeType}.',
        ),
      );
    }
    final trimmed = raw.trim();
    if (trimmed.isEmpty) {
      throw FormatException(
        _formatUsageError('Invalid user-define "$key": must not be empty.'),
      );
    }
    return trimmed;
  }

  static Uri? _readOptionalPath(
    HookInputUserDefines defines,
    String key, {
    bool isDirectory = false,
  }) {
    // Inspect the raw value first so non-Strings and empty Strings fail
    // explicitly instead of silently resolving to null or basePath.
    final raw = defines[key];
    if (raw == null) {
      return null;
    }
    if (raw is! String) {
      throw FormatException(
        _formatUsageError(
          'Invalid user-define "$key": expected path String, '
          'got ${raw.runtimeType}.',
        ),
      );
    }
    if (raw.trim().isEmpty) {
      throw FormatException(
        _formatUsageError('Invalid user-define "$key": must not be empty.'),
      );
    }
    final resolved = defines.path(key);
    if (resolved == null) {
      throw FormatException(
        _formatUsageError('Failed to resolve path user-define "$key".'),
      );
    }
    return isDirectory ? Directory.fromUri(resolved).uri : resolved;
  }

  static String _formatUsageError(String detail) =>
      '''
$detail

Configure `openblas` build mode in your root pubspec.yaml:

* fetch (default): Download prebuilt binaries from GitHub Releases with SHA-256 verification.
```yaml
hooks:
  user_defines:
    openblas_lapacke:
      buildMode: fetch
```

* system: Use system-installed libopenblas and liblapacke dynamic libraries.
```yaml
hooks:
  user_defines:
    openblas_lapacke:
      buildMode: system
      # Optional library overrides:
      # cblasLibrary: libopenblas.so.0
      # lapackeLibrary: liblapacke.so.3
```

* local: Bundle locally built shared libraries.
```yaml
hooks:
  user_defines:
    openblas_lapacke:
      buildMode: local
      localPath: path/to/libs/
      # Or specify each file individually:
      # localCblasPath: path/to/libopenblas.so
      # localLapackePath: path/to/liblapacke.so
```
''';

  @override
  String toString() =>
      'OpenBlasBuildOptions('
      'buildMode: ${buildMode.name}, '
      'cblasLibrary: $cblasLibrary, '
      'lapackeLibrary: $lapackeLibrary, '
      'localPath: $localPath, '
      'localCblasPath: $localCblasPath, '
      'localLapackePath: $localLapackePath, '
      'releaseBaseUrl: $releaseBaseUrl)';
}
