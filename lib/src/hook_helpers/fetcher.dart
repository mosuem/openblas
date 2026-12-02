// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:async';
import 'dart:io';
import 'dart:math';

import 'package:crypto/crypto.dart' show Digest, sha256;

/// Thrown when downloading a prebuilt native artifact fails over HTTP or I/O.
final class ArtifactDownloadException implements Exception {
  /// Remote URI that failed to download.
  final Uri uri;

  /// HTTP status code if a response was received, otherwise `null`.
  final int? statusCode;

  /// Human-readable error message.
  final String message;

  /// Optional underlying cause.
  final Object? cause;

  /// Creates an [ArtifactDownloadException].
  const ArtifactDownloadException({
    required this.uri,
    required this.message,
    this.statusCode,
    this.cause,
  });

  @override
  String toString() =>
      'ArtifactDownloadException(uri: $uri, statusCode: $statusCode, '
      'message: $message${cause == null ? '' : ', cause: $cause'})';
}

/// Thrown when a downloaded or cached artifact fails SHA-256 verification.
final class ArtifactHashMismatchException implements Exception {
  /// Release artifact filename being verified.
  final String artifactName;

  /// Remote URI from which the mismatched artifact was downloaded, if any.
  final Uri? sourceUri;

  /// Expected lowercase hex SHA-256 digest.
  final String expectedSha256;

  /// Actual computed lowercase hex SHA-256 digest.
  final String actualSha256;

  /// Creates an [ArtifactHashMismatchException].
  const ArtifactHashMismatchException({
    required this.artifactName,
    required this.expectedSha256,
    required this.actualSha256,
    this.sourceUri,
  });

  @override
  String toString() =>
      'ArtifactHashMismatchException($artifactName'
      '${sourceUri == null ? '' : ' from $sourceUri'}: '
      'expected SHA-256 $expectedSha256, got $actualSha256)';
}

/// Computes the lowercase hex SHA-256 digest of [file] using streaming I/O.
Future<String> computeFileSha256(File file) async {
  final digest = await sha256.bind(file.openRead()).first;
  return digest.toString();
}

/// Downloads and verifies pinned native artifacts into `outputDirectoryShared`.
final class ArtifactFetcher {
  static final RegExp _sha256Pattern = RegExp(r'^[0-9a-f]{64}$');

  final HttpClient Function() _httpClientFactory;
  final Random _random;

  /// Timeout applied to individual HTTP requests, drains, and body reads.
  final Duration requestTimeout;

  /// Creates an [ArtifactFetcher].
  ArtifactFetcher({
    HttpClient Function()? httpClientFactory,
    Random? random,
    this.requestTimeout = const Duration(seconds: 60),
  }) : _httpClientFactory = httpClientFactory ?? HttpClient.new,
       _random = random ?? Random();

  /// Computes the canonical cached file [Uri] for an artifact inside
  /// [outputDirectoryShared].
  Uri cacheFileUri({
    required Uri outputDirectoryShared,
    required String version,
    required String targetKey,
    required String canonicalFileName,
  }) {
    final sharedRoot = Directory.fromUri(outputDirectoryShared).uri;
    return sharedRoot
        .resolve('openblas-$version/$targetKey/')
        .resolve(canonicalFileName);
  }

  /// Ensures [canonicalFileName] is present in the shared cache and matches
  /// [expectedSha256].
  ///
  /// - On cache hit with matching SHA-256: returns immediately with zero HTTP
  ///   requests.
  /// - On corrupt cache hit (SHA-256 mismatch): deletes the corrupt cached
  ///   file immediately, then re-fetches and verifies before installing.
  /// - On download: streams bytes to a unique temporary file while computing
  ///   streaming SHA-256, verifies before atomic `rename`, and removes the
  ///   temporary file on any failure (preventing cache poisoning).
  Future<Uri> fetchVerified({
    required Uri outputDirectoryShared,
    required String version,
    required String targetKey,
    required String artifactName,
    required String canonicalFileName,
    required Uri downloadUri,
    required String expectedSha256,
  }) async {
    final normalizedExpected = expectedSha256.toLowerCase();
    if (!_sha256Pattern.hasMatch(normalizedExpected)) {
      throw ArgumentError.value(
        expectedSha256,
        'expectedSha256',
        'Expected a 64-character hex SHA-256 digest.',
      );
    }

    final cachedUri = cacheFileUri(
      outputDirectoryShared: outputDirectoryShared,
      version: version,
      targetKey: targetKey,
      canonicalFileName: canonicalFileName,
    );
    final cachedFile = File.fromUri(cachedUri);

    try {
      if (await cachedFile.exists()) {
        final cachedHash = await computeFileSha256(cachedFile);
        if (cachedHash == normalizedExpected) {
          return cachedFile.uri;
        }
        // Delete corrupt cache entry immediately so poisoned bytes never persist
        // if the subsequent re-fetch fails.
        await cachedFile.delete();
      }
    } on PathNotFoundException {
      // Another concurrent process removed or replaced the file; treat as miss.
    }

    final cacheDir = cachedFile.parent;
    await cacheDir.create(recursive: true);

    final tempName =
        '.$canonicalFileName.tmp.$pid.'
        '${DateTime.now().microsecondsSinceEpoch}.'
        '${_random.nextInt(1 << 32)}';
    final tempFile = File.fromUri(cacheDir.uri.resolve(tempName));

    final httpClient = _httpClientFactory();
    httpClient.connectionTimeout = requestTimeout;
    var renamed = false;
    try {
      final request = await httpClient
          .getUrl(downloadUri)
          .timeout(requestTimeout);
      request.followRedirects = true;
      final response = await request.close().timeout(requestTimeout);

      if (response.statusCode != HttpStatus.ok) {
        try {
          await response.drain<void>().timeout(requestTimeout);
        } catch (_) {
          // Best-effort drain; do not hang on stalled error response bodies.
        }
        throw ArtifactDownloadException(
          uri: downloadUri,
          statusCode: response.statusCode,
          message:
              'Failed to download $artifactName (HTTP ${response.statusCode}).',
        );
      }

      final digestSink = _SingleDigestSink();
      final hashSink = sha256.startChunkedConversion(digestSink);
      final fileSink = tempFile.openWrite();
      try {
        await Future<void>(() async {
          await for (final chunk in response) {
            hashSink.add(chunk);
            fileSink.add(chunk);
          }
          await fileSink.flush();
        }).timeout(requestTimeout);
      } finally {
        await fileSink.close();
        hashSink.close();
      }

      final actualHash = digestSink.digest.toString();
      if (actualHash != normalizedExpected) {
        throw ArtifactHashMismatchException(
          artifactName: artifactName,
          sourceUri: downloadUri,
          expectedSha256: normalizedExpected,
          actualSha256: actualHash,
        );
      }

      await tempFile.rename(cachedFile.path);
      renamed = true;
      return cachedFile.uri;
    } on ArtifactDownloadException {
      rethrow;
    } on ArtifactHashMismatchException {
      rethrow;
    } catch (error) {
      throw ArtifactDownloadException(
        uri: downloadUri,
        message: 'Failed to download $artifactName: $error',
        cause: error,
      );
    } finally {
      httpClient.close(force: true);
      if (!renamed && await tempFile.exists()) {
        try {
          await tempFile.delete();
        } catch (_) {
          // Best-effort cleanup of temp file.
        }
      }
    }
  }
}

final class _SingleDigestSink implements Sink<Digest> {
  Digest? _digest;

  Digest get digest {
    final value = _digest;
    if (value == null) {
      throw StateError(
        'SHA-256 digest sink closed without receiving a digest.',
      );
    }
    return value;
  }

  @override
  void add(Digest data) {
    _digest = data;
  }

  @override
  void close() {}
}
