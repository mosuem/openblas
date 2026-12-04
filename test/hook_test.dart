// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:code_assets/code_assets.dart';
import 'package:crypto/crypto.dart' show sha256;
import 'package:hooks/hooks.dart';
import 'package:openblas_lapacke/src/hook_helpers/build_options.dart';
import 'package:openblas_lapacke/src/hook_helpers/fetcher.dart';
import 'package:openblas_lapacke/src/hook_helpers/hashes.dart' as manifest;
import 'package:openblas_lapacke/src/hook_helpers/target.dart';
import 'package:path/path.dart' as p;
import 'package:test/test.dart';

import '../hook/build.dart' as build_hook;

/// Produces minimal native library bytes with a valid target-matching binary
/// header (ELF64 LE, thin Mach-O 64 LE, or PE/COFF) so `code_assets`'s
/// `validateNativeLibrary` returns `matched()` with zero errors or warnings.
Uint8List syntheticBinaryPayload(OpenBlasTarget target, String label) {
  final tagBytes = utf8.encode('openblas-test:${target.targetKey}:$label');

  if (target.os == OS.linux || target.os == OS.android) {
    final bytes = Uint8List(64 + tagBytes.length);
    bytes[0] = 0x7f;
    bytes[1] = 0x45; // 'E'
    bytes[2] = 0x4c; // 'L'
    bytes[3] = 0x46; // 'F'
    bytes[4] = 2; // ELFCLASS64
    bytes[5] = 1; // ELFDATA2LSB
    bytes[6] = 1; // EV_CURRENT
    // e_type = ET_DYN (3)
    bytes[16] = 3;
    // e_machine (uint16 LE): 62 = EM_X86_64, 183 = EM_AARCH64
    final machine = target.architecture == Architecture.arm64 ? 183 : 62;
    bytes[18] = machine & 0xff;
    bytes[19] = (machine >> 8) & 0xff;
    bytes.setRange(64, 64 + tagBytes.length, tagBytes);
    return bytes;
  }

  if (target.os == OS.macOS || target.os == OS.iOS) {
    final bytes = Uint8List(32 + tagBytes.length);
    // MH_MAGIC_64 (0xfeedfacf) in little-endian.
    bytes[0] = 0xcf;
    bytes[1] = 0xfa;
    bytes[2] = 0xed;
    bytes[3] = 0xfe;
    // cputype (uint32 LE): 0x01000007 (x64), 0x0100000c (arm64).
    bytes[4] = target.architecture == Architecture.arm64 ? 0x0c : 0x07;
    bytes[5] = 0x00;
    bytes[6] = 0x00;
    bytes[7] = 0x01;
    // cpusubtype = 0 (must not be arm64e subtype 2).
    bytes.setRange(32, 32 + tagBytes.length, tagBytes);
    return bytes;
  }

  if (target.os == OS.windows) {
    final bytes = Uint8List(96 + tagBytes.length);
    // DOS header 'MZ'
    bytes[0] = 0x4d;
    bytes[1] = 0x5a;
    // e_lfanew = 0x40 (64) at offset 0x3c (uint32 LE)
    bytes[0x3c] = 0x40;
    // PE\0\0 signature at 0x40
    bytes[0x40] = 0x50;
    bytes[0x41] = 0x45;
    bytes[0x42] = 0x00;
    bytes[0x43] = 0x00;
    // COFF Machine at 0x44 (uint16 LE): 0x8664 (x64), 0xaa64 (arm64).
    if (target.architecture == Architecture.arm64) {
      bytes[0x44] = 0x64;
      bytes[0x45] = 0xaa;
    } else {
      bytes[0x44] = 0x64;
      bytes[0x45] = 0x86;
    }
    bytes.setRange(96, 96 + tagBytes.length, tagBytes);
    return bytes;
  }

  throw StateError('Unexpected target OS: ${target.os}');
}

/// Produces static library bytes (an archive without members) for the static
/// release artifacts of [target].
Uint8List syntheticStaticPayload(OpenBlasTarget target, String label) =>
    Uint8List.fromList(
      utf8.encode('!<arch>\nopenblas-test:${target.targetKey}:$label\n'),
    );

PackageUserDefines _userDefines(
  Map<String, Object?> defines, {
  Uri? basePath,
}) => PackageUserDefines(
  workspacePubspec: PackageUserDefinesSource(
    defines: defines,
    basePath: basePath ?? Directory.current.uri,
  ),
);

/// Runs `runOpenBlasBuildHook` against an explicit shared cache directory so
/// multi-invocation cache reuse and corrupt-cache recovery can be tested
/// end-to-end (unlike `testCodeBuildHook`, which creates a fresh temp dir per
/// invocation).
Future<BuildOutput> _invokeHookWithSharedDir({
  required Directory workspaceDir,
  required Uri outputDirectoryShared,
  required OpenBlasTarget target,
  required PackageUserDefines userDefines,
  required Map<String, String> fileHashesOverride,
  required String versionOverride,
  required String runId,
}) async {
  final runDir = await Directory(
    p.join(workspaceDir.path, runId),
  ).create(recursive: true);
  final outputFile = runDir.uri.resolve('output.json');
  final inputFile = runDir.uri.resolve('input.json');

  final inputBuilder = BuildInputBuilder()
    ..setupShared(
      packageRoot: Directory.current.uri,
      packageName: 'openblas_lapacke',
      outputFile: outputFile,
      outputDirectoryShared: outputDirectoryShared,
      userDefines: userDefines,
    )
    ..setupBuildInput()
    ..config.setupBuild(linkingEnabled: false);

  final extension = CodeAssetExtension(
    targetOS: target.os,
    targetArchitecture: target.architecture,
    linkModePreference: LinkModePreference.dynamic,
    iOS: target.os == OS.iOS
        ? IOSCodeConfig(
            targetSdk: target.iosSdk!,
            deploymentVersion: AppleVersion(17),
          )
        : null,
    macOS: target.os == OS.macOS
        ? MacOSCodeConfig(deploymentVersion: AppleVersion(13))
        : null,
    android: target.os == OS.android
        ? AndroidCodeConfig(targetNdkApi: 30)
        : null,
  );
  extension.setupBuildInput(inputBuilder);
  final input = inputBuilder.build();

  final inputErrors = await extension.validateBuildInput(input);
  expect(inputErrors, isEmpty);

  await File.fromUri(inputFile).writeAsString(jsonEncode(input.json));

  await build_hook.runOpenBlasBuildHook(
    <String>['--config=${inputFile.toFilePath()}'],
    fileHashesOverride: fileHashesOverride,
    versionOverride: versionOverride,
  );

  final outputJson =
      jsonDecode(await File.fromUri(outputFile).readAsString())
          as Map<String, Object?>;
  final output = BuildOutput(outputJson);

  final protocolErrors = await ProtocolBase.validateBuildOutput(input, output);
  final appErrors = await extension.validateApplicationAssets(
    output.assets.encodedAssets,
  );
  expect(protocolErrors, isEmpty);
  expect(appErrors, isEmpty);
  return output;
}

void main() {
  group('Manifest and default release URL integrity', () {
    test('hashes.dart covers the 22 dynamic artifacts, and the 18 static '
        'artifacts or none, with valid hex digests', () {
      expect(OpenBlasTarget.allTargets, hasLength(11));
      expect(OpenBlasTarget.allArtifactNames, hasLength(22));
      expect(OpenBlasTarget.allStaticArtifactNames, hasLength(18));
      expect(OpenBlasTarget.allReleaseArtifactNames, hasLength(40));
      // Releases before the link hook have no static libraries.
      final pinned = manifest.fileHashes.keys.toList();
      expect(
        pinned,
        anyOf(
          equals(OpenBlasTarget.allArtifactNames),
          equals(OpenBlasTarget.allReleaseArtifactNames),
        ),
      );
      expect(manifest.version, isNotEmpty);

      final sha256Regex = RegExp(r'^[0-9a-f]{64}$');
      for (final entry in manifest.fileHashes.entries) {
        expect(
          sha256Regex.hasMatch(entry.value),
          isTrue,
          reason: 'Invalid digest for ${entry.key}: ${entry.value}',
        );
      }
    });

    test('static artifacts exist for every target except Windows', () {
      for (final target in OpenBlasTarget.allTargets) {
        final hasStatic = target.os != OS.windows;
        expect(target.hasStaticArtifacts, hasStatic);
        if (!hasStatic) {
          expect(target.cblasStaticArtifactName, isNull);
          expect(target.lapackeStaticArtifactName, isNull);
          continue;
        }
        expect(
          target.cblasStaticArtifactName,
          'libopenblas-${target.targetKey}.a',
        );
        expect(
          target.lapackeStaticArtifactName,
          'liblapacke-${target.targetKey}.a',
        );
        expect(target.cblasStaticCanonicalName, 'libopenblas.a');
        expect(target.lapackeStaticCanonicalName, 'liblapacke.a');
      }
      expect(
        OpenBlasTarget.allReleaseArtifactNames.toSet(),
        equals({
          ...OpenBlasTarget.allArtifactNames,
          ...OpenBlasTarget.allStaticArtifactNames,
        }),
      );
    });

    test('default release URL points to mosuem/openblas GitHub Releases', () {
      final options = OpenBlasBuildOptions(
        buildMode: OpenBlasBuildMode.fetch,
        releaseBaseUrl: OpenBlasBuildOptions.parseReleaseBaseUrl(
          defaultReleaseBaseUrl,
        ),
      );
      final uri = options.artifactUri(
        manifest.version,
        'libopenblas-linux-x64.so',
      );
      expect(
        uri.toString(),
        equals(
          'https://github.com/mosuem/openblas/releases/download/'
          '${manifest.version}/libopenblas-linux-x64.so',
        ),
      );
    });
  });

  group('Real hook/build.dart main — system mode', () {
    test(
      'Linux system defaults emit two DynamicLoadingSystem assets',
      () async {
        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
          check: (input, output) {
            final assets = output.assets.code;
            expect(assets, hasLength(2));

            final byId = <String, CodeAsset>{
              for (final asset in assets) asset.id: asset,
            };
            final cblas = byId['package:openblas_lapacke/$cblasAssetName']!;
            final lapacke = byId['package:openblas_lapacke/$lapackeAssetName']!;

            expect(cblas.file, isNull);
            expect(lapacke.file, isNull);
            expect(
              cblas.linkMode,
              equals(DynamicLoadingSystem(Uri.file('libopenblas.so.0'))),
            );
            expect(
              lapacke.linkMode,
              equals(DynamicLoadingSystem(Uri.file('liblapacke.so.3'))),
            );
            expect(
              output.dependencies,
              contains(input.packageRoot.resolve('pubspec.yaml')),
            );
          },
        );
      },
    );

    test(
      'macOS system defaults emit libopenblas.dylib for both assets with file=null',
      () async {
        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.macOS,
          targetArchitecture: Architecture.arm64,
          userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
          check: (input, output) {
            final assets = output.assets.code;
            expect(assets, hasLength(2));
            for (final asset in assets) {
              expect(asset.file, isNull);
              expect(
                asset.linkMode,
                equals(DynamicLoadingSystem(Uri.file('libopenblas.dylib'))),
              );
            }
          },
        );
      },
    );

    test('Windows system defaults emit openblas.dll and lapacke.dll', () async {
      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.windows,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
        check: (input, output) {
          final byId = <String, CodeAsset>{
            for (final asset in output.assets.code) asset.id: asset,
          };
          expect(
            byId['package:openblas_lapacke/$cblasAssetName']!.file,
            isNull,
          );
          expect(
            byId['package:openblas_lapacke/$lapackeAssetName']!.file,
            isNull,
          );
          expect(
            byId['package:openblas_lapacke/$cblasAssetName']!.linkMode,
            equals(DynamicLoadingSystem(Uri.file('openblas.dll'))),
          );
          expect(
            byId['package:openblas_lapacke/$lapackeAssetName']!.linkMode,
            equals(DynamicLoadingSystem(Uri.file('lapacke.dll'))),
          );
        },
      );
    });

    test(
      'Android and iOS system defaults emit platform dylib names with file=null',
      () async {
        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.android,
          targetArchitecture: Architecture.arm64,
          userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
          check: (input, output) {
            final byId = <String, CodeAsset>{
              for (final asset in output.assets.code) asset.id: asset,
            };
            expect(
              byId['package:openblas_lapacke/$cblasAssetName']!.file,
              isNull,
            );
            expect(
              byId['package:openblas_lapacke/$lapackeAssetName']!.file,
              isNull,
            );
            expect(
              byId['package:openblas_lapacke/$cblasAssetName']!.linkMode,
              equals(DynamicLoadingSystem(Uri.file('libopenblas.so'))),
            );
            expect(
              byId['package:openblas_lapacke/$lapackeAssetName']!.linkMode,
              equals(DynamicLoadingSystem(Uri.file('liblapacke.so'))),
            );
          },
        );

        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.iOS,
          targetArchitecture: Architecture.arm64,
          targetIOSSdk: IOSSdk.iPhoneOS,
          userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
          check: (input, output) {
            final byId = <String, CodeAsset>{
              for (final asset in output.assets.code) asset.id: asset,
            };
            expect(
              byId['package:openblas_lapacke/$cblasAssetName']!.file,
              isNull,
            );
            expect(
              byId['package:openblas_lapacke/$lapackeAssetName']!.file,
              isNull,
            );
            expect(
              byId['package:openblas_lapacke/$cblasAssetName']!.linkMode,
              equals(DynamicLoadingSystem(Uri.file('libopenblas.dylib'))),
            );
            expect(
              byId['package:openblas_lapacke/$lapackeAssetName']!.linkMode,
              equals(DynamicLoadingSystem(Uri.file('liblapacke.dylib'))),
            );
          },
        );
      },
    );

    test('custom cblasLibrary and lapackeLibrary overrides apply', () async {
      await testCodeBuildHook(
        mainMethod: build_hook.main,
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{
          'buildMode': 'system',
          'cblasLibrary': '/opt/openblas/lib/libopenblas.so.0',
          'lapackeLibrary': 'liblapacke_custom.so.3',
        }),
        check: (input, output) {
          final byId = <String, CodeAsset>{
            for (final asset in output.assets.code) asset.id: asset,
          };
          expect(
            byId['package:openblas_lapacke/$cblasAssetName']!.linkMode,
            equals(
              DynamicLoadingSystem(
                Uri.file('/opt/openblas/lib/libopenblas.so.0'),
              ),
            ),
          );
          expect(
            byId['package:openblas_lapacke/$lapackeAssetName']!.linkMode,
            equals(DynamicLoadingSystem(Uri.file('liblapacke_custom.so.3'))),
          );
        },
      );
    });

    test(
      'invalid non-String or empty cblasLibrary throws FormatException',
      () async {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'system',
              'cblasLibrary': 42,
            }),
            check: (_, _) {},
          ),
          throwsA(isA<FormatException>()),
        );

        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'system',
              'lapackeLibrary': '   ',
            }),
            check: (_, _) {},
          ),
          throwsA(isA<FormatException>()),
        );
      },
    );
  });

  group('Real hook/build.dart main — local mode', () {
    late Directory tempDir;

    setUp(() async {
      tempDir = await Directory.systemTemp.createTemp('openblas_local_test_');
    });

    tearDown(() async {
      if (await tempDir.exists()) {
        await tempDir.delete(recursive: true);
      }
    });

    test(
      'localCblasPath and localLapackePath (relative & identical basename) bundle cleanly',
      () async {
        final cblasDir = await Directory(
          p.join(tempDir.path, 'dir_a'),
        ).create(recursive: true);
        final lapackeDir = await Directory(
          p.join(tempDir.path, 'dir_b'),
        ).create(recursive: true);

        // Deliberately give both files the exact same source basename to verify
        // copy-to-canonical passes code_assets' duplicate dylib name validation.
        final cblasSrc = File(p.join(cblasDir.path, 'libshared.so'));
        final lapackeSrc = File(p.join(lapackeDir.path, 'libshared.so'));
        final cblasBytes = syntheticBinaryPayload(
          OpenBlasTarget.linuxX64,
          'local-cblas',
        );
        final lapackeBytes = syntheticBinaryPayload(
          OpenBlasTarget.linuxX64,
          'local-lapacke',
        );
        await cblasSrc.writeAsBytes(cblasBytes);
        await lapackeSrc.writeAsBytes(lapackeBytes);

        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localCblasPath': 'dir_a/libshared.so',
            'localLapackePath': lapackeSrc.path,
          }, basePath: tempDir.uri),
          check: (input, output) {
            final byId = <String, CodeAsset>{
              for (final asset in output.assets.code) asset.id: asset,
            };
            final cblas = byId['package:openblas_lapacke/$cblasAssetName']!;
            final lapacke = byId['package:openblas_lapacke/$lapackeAssetName']!;

            expect(cblas.linkMode, equals(DynamicLoadingBundled()));
            expect(lapacke.linkMode, equals(DynamicLoadingBundled()));
            expect(
              p.basename(cblas.file!.toFilePath()),
              equals('libopenblas.so'),
            );
            expect(
              p.basename(lapacke.file!.toFilePath()),
              equals('liblapacke.so'),
            );
            expect(
              File.fromUri(cblas.file!).readAsBytesSync(),
              equals(cblasBytes),
            );
            expect(
              File.fromUri(lapacke.file!).readAsBytesSync(),
              equals(lapackeBytes),
            );
            expect(output.dependencies, contains(cblasSrc.uri));
            expect(output.dependencies, contains(lapackeSrc.uri));
            expect(
              output.dependencies,
              contains(input.packageRoot.resolve('pubspec.yaml')),
            );
          },
        );
      },
    );

    test(
      'localPath without trailing slash resolves both canonical and artifact filenames',
      () async {
        final canonicalDir = await Directory(
          p.join(tempDir.path, 'libs_canonical'),
        ).create(recursive: true);
        final artifactDir = await Directory(
          p.join(tempDir.path, 'libs_artifact'),
        ).create(recursive: true);

        final cblasBytes = syntheticBinaryPayload(
          OpenBlasTarget.linuxX64,
          'dir-cblas',
        );
        final lapackeBytes = syntheticBinaryPayload(
          OpenBlasTarget.linuxX64,
          'dir-lapacke',
        );

        await File(
          p.join(canonicalDir.path, 'libopenblas.so'),
        ).writeAsBytes(cblasBytes);
        await File(
          p.join(canonicalDir.path, 'liblapacke.so'),
        ).writeAsBytes(lapackeBytes);

        // Relative path WITHOUT trailing slash.
        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localPath': 'libs_canonical',
          }, basePath: tempDir.uri),
          check: (input, output) {
            expect(output.assets.code, hasLength(2));
          },
        );

        // Artifact-named files in directory WITHOUT trailing slash.
        await File(
          p.join(artifactDir.path, 'libopenblas-linux-x64.so'),
        ).writeAsBytes(cblasBytes);
        await File(
          p.join(artifactDir.path, 'liblapacke-linux-x64.so'),
        ).writeAsBytes(lapackeBytes);

        await testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localPath': 'libs_artifact',
          }, basePath: tempDir.uri),
          check: (input, output) {
            expect(output.assets.code, hasLength(2));
          },
        );
      },
    );

    test(
      'missing local files and missing path options fail explicitly',
      () async {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'local'}),
            check: (_, _) {},
          ),
          throwsA(isA<FormatException>()),
        );

        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'buildMode': 'local',
              'localPath': 'does_not_exist',
            }, basePath: tempDir.uri),
            check: (_, _) {},
          ),
          throwsA(isA<FileSystemException>()),
        );
      },
    );
  });

  group('Real hook/build.dart main — default fetch fail-closed & errors', () {
    test(
      'omitted buildMode defaults to fetch and rejects bytes not matching pinned hashes',
      () async {
        final requestedPaths = <String>[];
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));

        final untrustedBytes = syntheticBinaryPayload(
          OpenBlasTarget.linuxX64,
          'untrusted',
        );
        final untrustedHash = sha256.convert(untrustedBytes).toString();
        server.listen((request) async {
          requestedPaths.add(request.uri.path);
          request.response
            ..statusCode = HttpStatus.ok
            ..add(untrustedBytes);
          await request.response.close();
        });

        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: OS.linux,
            targetArchitecture: Architecture.x64,
            userDefines: _userDefines(<String, Object?>{
              'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
              // Attempting to inject hash overrides via user-defines must be
              // completely ignored by hook/build.dart.
              'fileHashes': <String, String>{
                'libopenblas-linux-x64.so': untrustedHash,
              },
              'sha256': untrustedHash,
            }),
            check: (_, _) {},
          ),
          throwsA(isA<ArtifactHashMismatchException>()),
        );

        expect(
          requestedPaths,
          equals(<String>['/${manifest.version}/libopenblas-linux-x64.so']),
        );
      },
    );

    test('invalid or non-string buildMode throws FormatException', () async {
      await expectLater(
        () => testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{'buildMode': 'bogus'}),
          check: (_, _) {},
        ),
        throwsA(
          isA<FormatException>().having(
            (e) => e.message,
            'message',
            allOf(contains('Unsupported buildMode'), contains('user_defines')),
          ),
        ),
      );

      await expectLater(
        () => testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{'buildMode': 123}),
          check: (_, _) {},
        ),
        throwsA(isA<FormatException>()),
      );

      await expectLater(
        () => testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'fetch',
            'releaseBaseUrl': 'ftp://example.com/releases',
          }),
          check: (_, _) {},
        ),
        throwsA(isA<FormatException>()),
      );

      await expectLater(
        () => testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'local',
            'localPath': 42,
          }),
          check: (_, _) {},
        ),
        throwsA(isA<FormatException>()),
      );
    });

    test('LinkModePreference.static throws UnsupportedError', () async {
      await expectLater(
        () => testCodeBuildHook(
          mainMethod: build_hook.main,
          targetOS: OS.linux,
          targetArchitecture: Architecture.x64,
          linkModePreference: LinkModePreference.static,
          userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
          check: (_, _) {},
        ),
        throwsA(isA<UnsupportedError>()),
      );
    });

    test('unsupported targets throw UnsupportedError', () async {
      final unsupportedCases = <(OS, Architecture, IOSSdk)>[
        (OS.fuchsia, Architecture.x64, IOSSdk.iPhoneOS),
        (OS.linux, Architecture.ia32, IOSSdk.iPhoneOS),
        (OS.iOS, Architecture.x64, IOSSdk.iPhoneOS),
      ];

      for (final (os, arch, iosSdk) in unsupportedCases) {
        await expectLater(
          () => testCodeBuildHook(
            mainMethod: build_hook.main,
            targetOS: os,
            targetArchitecture: arch,
            targetIOSSdk: iosSdk,
            userDefines: _userDefines(<String, Object?>{'buildMode': 'system'}),
            check: (_, _) {},
          ),
          throwsA(isA<UnsupportedError>()),
          reason: 'Expected UnsupportedError for ($os, $arch, $iosSdk)',
        );
      }
    });

    test('buildCodeAssets == false returns cleanly with 0 assets', () async {
      await testBuildHook(
        mainMethod: build_hook.main,
        extensions: const <ProtocolExtension>[],
        check: (input, output) {
          expect(input.config.buildCodeAssets, isFalse);
          expect(output.assets.encodedAssets, isEmpty);
        },
      );
    });
  });

  group('End-to-end fetch mode across all 11 targets & HTTP redirects', () {
    const testVersion = 'v0.1.0-test';
    late HttpServer server;
    late Map<String, Uint8List> payloads;
    late Map<String, String> testHashes;
    late List<String> requestedPaths;

    setUp(() async {
      payloads = <String, Uint8List>{};
      testHashes = <String, String>{};
      requestedPaths = <String>[];

      for (final target in OpenBlasTarget.allTargets) {
        final cblasBytes = syntheticBinaryPayload(target, 'cblas');
        final lapackeBytes = syntheticBinaryPayload(target, 'lapacke');
        payloads[target.cblasArtifactName] = cblasBytes;
        payloads[target.lapackeArtifactName] = lapackeBytes;
        testHashes[target.cblasArtifactName] = sha256
            .convert(cblasBytes)
            .toString();
        testHashes[target.lapackeArtifactName] = sha256
            .convert(lapackeBytes)
            .toString();
      }

      server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      server.listen((request) async {
        final reqPath = request.uri.path;
        requestedPaths.add(reqPath);

        if (reqPath.startsWith('/redirect/$testVersion/')) {
          final artifact = reqPath.substring('/redirect/$testVersion/'.length);
          request.response
            ..statusCode = HttpStatus.found
            ..headers.set(HttpHeaders.locationHeader, '/cdn/$artifact');
          await request.response.close();
          return;
        }

        String? artifact;
        if (reqPath.startsWith('/$testVersion/')) {
          artifact = reqPath.substring('/$testVersion/'.length);
        } else if (reqPath.startsWith('/cdn/')) {
          artifact = reqPath.substring('/cdn/'.length);
        }

        final bytes = artifact == null ? null : payloads[artifact];
        if (bytes == null) {
          request.response.statusCode = HttpStatus.notFound;
          await request.response.close();
          return;
        }

        request.response
          ..statusCode = HttpStatus.ok
          ..add(bytes);
        await request.response.close();
      });
    });

    tearDown(() async {
      await server.close(force: true);
    });

    for (final target in OpenBlasTarget.allTargets) {
      test('fetch + verify succeeds for ${target.targetKey}', () async {
        requestedPaths.clear();
        await testCodeBuildHook(
          mainMethod: (args) => build_hook.runOpenBlasBuildHook(
            args,
            fileHashesOverride: testHashes,
            versionOverride: testVersion,
          ),
          targetOS: target.os,
          targetArchitecture: target.architecture,
          targetIOSSdk: target.iosSdk ?? IOSSdk.iPhoneOS,
          userDefines: _userDefines(<String, Object?>{
            'buildMode': 'fetch',
            'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
          }),
          check: (input, output) {
            expect(
              requestedPaths,
              equals(<String>[
                '/$testVersion/${target.cblasArtifactName}',
                '/$testVersion/${target.lapackeArtifactName}',
              ]),
            );

            final byId = <String, CodeAsset>{
              for (final asset in output.assets.code) asset.id: asset,
            };
            expect(byId, hasLength(2));

            final cblas = byId['package:openblas_lapacke/$cblasAssetName']!;
            final lapacke = byId['package:openblas_lapacke/$lapackeAssetName']!;

            expect(cblas.linkMode, equals(DynamicLoadingBundled()));
            expect(lapacke.linkMode, equals(DynamicLoadingBundled()));
            expect(
              p.basename(cblas.file!.toFilePath()),
              equals(target.cblasCanonicalName),
            );
            expect(
              p.basename(lapacke.file!.toFilePath()),
              equals(target.lapackeCanonicalName),
            );
            expect(
              cblas.file!.toFilePath(),
              contains('openblas-$testVersion/${target.targetKey}'),
            );
            expect(
              File.fromUri(cblas.file!).readAsBytesSync(),
              equals(payloads[target.cblasArtifactName]),
            );
            expect(
              File.fromUri(lapacke.file!).readAsBytesSync(),
              equals(payloads[target.lapackeArtifactName]),
            );
          },
        );
      });
    }

    test('follows HTTP 302 redirects and verifies SHA-256', () async {
      requestedPaths.clear();
      await testCodeBuildHook(
        mainMethod: (args) => build_hook.runOpenBlasBuildHook(
          args,
          fileHashesOverride: testHashes,
          versionOverride: testVersion,
        ),
        targetOS: OS.linux,
        targetArchitecture: Architecture.x64,
        userDefines: _userDefines(<String, Object?>{
          'releaseBaseUrl': 'http://127.0.0.1:${server.port}/redirect',
        }),
        check: (input, output) {
          expect(
            requestedPaths,
            equals(<String>[
              '/redirect/$testVersion/libopenblas-linux-x64.so',
              '/cdn/libopenblas-linux-x64.so',
              '/redirect/$testVersion/liblapacke-linux-x64.so',
              '/cdn/liblapacke-linux-x64.so',
            ]),
          );
          expect(output.assets.code, hasLength(2));
        },
      );
    });
  });

  group('fetch mode with linking enabled', () {
    const testVersion = 'v0.1.0-link';
    late HttpServer server;
    late Map<String, Uint8List> payloads;
    late Map<String, String> dynamicHashes;
    late Map<String, String> allHashes;
    late List<String> requestedPaths;

    setUp(() async {
      payloads = <String, Uint8List>{};
      dynamicHashes = <String, String>{};
      allHashes = <String, String>{};
      requestedPaths = <String>[];
      for (final target in OpenBlasTarget.allTargets) {
        for (final (name, bytes) in [
          (target.cblasArtifactName, syntheticBinaryPayload(target, 'cblas')),
          (
            target.lapackeArtifactName,
            syntheticBinaryPayload(target, 'lapacke'),
          ),
        ]) {
          payloads[name] = bytes;
          dynamicHashes[name] = allHashes[name] = sha256
              .convert(bytes)
              .toString();
        }
        if (target.hasStaticArtifacts) {
          for (final (name, label) in [
            (target.cblasStaticArtifactName!, 'cblas-static'),
            (target.lapackeStaticArtifactName!, 'lapacke-static'),
          ]) {
            final bytes = syntheticStaticPayload(target, label);
            payloads[name] = bytes;
            allHashes[name] = sha256.convert(bytes).toString();
          }
        }
      }

      server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      server.listen((request) async {
        requestedPaths.add(request.uri.path);
        final bytes = payloads[request.uri.pathSegments.last];
        if (bytes == null) {
          request.response.statusCode = HttpStatus.notFound;
        } else {
          request.response
            ..statusCode = HttpStatus.ok
            ..add(bytes);
        }
        await request.response.close();
      });
    });

    tearDown(() async {
      await server.close(force: true);
    });

    Future<void> runHook(
      OpenBlasTarget target,
      Map<String, String> hashes,
      void Function(BuildOutput output) check, {
      Map<String, Object?> defines = const {},
    }) => testCodeBuildHook(
      mainMethod: (args) => build_hook.runOpenBlasBuildHook(
        args,
        fileHashesOverride: hashes,
        versionOverride: testVersion,
      ),
      linkingEnabled: true,
      targetOS: target.os,
      targetArchitecture: target.architecture,
      targetIOSSdk: target.iosSdk ?? IOSSdk.iPhoneOS,
      userDefines: _userDefines(<String, Object?>{
        'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
        ...defines,
      }),
      check: (_, output) => check(output),
    );

    for (final target in OpenBlasTarget.allTargets.where(
      (t) => t.hasStaticArtifacts,
    )) {
      test('sends the static libraries of ${target.targetKey} to the link '
          'hook', () async {
        await runHook(target, allHashes, (output) {
          expect(
            requestedPaths,
            equals(<String>[
              '/$testVersion/${target.cblasStaticArtifactName}',
              '/$testVersion/${target.lapackeStaticArtifactName}',
            ]),
          );
          expect(output.assets.code, isEmpty);
          final forLinking = output.assets.encodedAssetsForLinking;
          expect(forLinking.keys, equals(['openblas_lapacke']));
          final byId = <String, CodeAsset>{
            for (final asset in forLinking['openblas_lapacke']!)
              CodeAsset.fromEncoded(asset).id: CodeAsset.fromEncoded(asset),
          };
          expect(byId, hasLength(2));
          for (final (name, canonical, artifact) in [
            (
              cblasAssetName,
              target.cblasStaticCanonicalName,
              target.cblasStaticArtifactName!,
            ),
            (
              lapackeAssetName,
              target.lapackeStaticCanonicalName,
              target.lapackeStaticArtifactName!,
            ),
          ]) {
            final asset = byId['package:openblas_lapacke/$name']!;
            expect(asset.linkMode, equals(StaticLinking()));
            expect(p.basename(asset.file!.toFilePath()), equals(canonical));
            expect(
              File.fromUri(asset.file!).readAsBytesSync(),
              equals(payloads[artifact]),
            );
          }
        });
      });
    }

    test(
      'bundles the dynamic libraries if the static ones are not pinned',
      () async {
        await runHook(OpenBlasTarget.linuxX64, dynamicHashes, (output) {
          expect(
            requestedPaths,
            equals(<String>[
              '/$testVersion/libopenblas-linux-x64.so',
              '/$testVersion/liblapacke-linux-x64.so',
            ]),
          );
          expect(output.assets.encodedAssetsForLinking, isEmpty);
          expect(output.assets.code, hasLength(2));
          for (final asset in output.assets.code) {
            expect(asset.linkMode, equals(DynamicLoadingBundled()));
          }
        });
      },
    );

    for (final target in [
      OpenBlasTarget.windowsX64,
      OpenBlasTarget.windowsArm64,
    ]) {
      test(
        'always bundles the dynamic libraries for ${target.targetKey}',
        () async {
          await runHook(target, allHashes, (output) {
            expect(
              requestedPaths,
              equals(<String>[
                '/$testVersion/${target.cblasArtifactName}',
                '/$testVersion/${target.lapackeArtifactName}',
              ]),
            );
            expect(output.assets.encodedAssetsForLinking, isEmpty);
            expect(output.assets.code, hasLength(2));
          });
        },
      );
    }

    test('local and system modes do not use the link hook', () async {
      final artifactDir = await Directory.systemTemp.createTemp(
        'openblas_link_local_',
      );
      addTearDown(() => artifactDir.delete(recursive: true));
      await File(
        p.join(artifactDir.path, 'libopenblas.so'),
      ).writeAsBytes(payloads['libopenblas-linux-x64.so']!);
      await File(
        p.join(artifactDir.path, 'liblapacke.so'),
      ).writeAsBytes(payloads['liblapacke-linux-x64.so']!);

      for (final defines in <Map<String, Object?>>[
        {'buildMode': 'local', 'localPath': artifactDir.path},
        {'buildMode': 'system'},
      ]) {
        await runHook(OpenBlasTarget.linuxX64, allHashes, (output) {
          expect(output.assets.encodedAssetsForLinking, isEmpty);
          expect(output.assets.code, hasLength(2));
          for (final asset in output.assets.code) {
            expect(asset.linkMode, isNot(equals(StaticLinking())));
          }
        }, defines: defines);
      }
      expect(requestedPaths, isEmpty);
    });
  });

  group('SHA-256 mismatch, HTTP 404, cache reuse & corrupt-cache recovery', () {
    const testVersion = 'v0.1.0-cache';
    late Directory tempDir;

    setUp(() async {
      tempDir = await Directory.systemTemp.createTemp('openblas_cache_test_');
    });

    tearDown(() async {
      if (await tempDir.exists()) {
        await tempDir.delete(recursive: true);
      }
    });

    test('SHA-256 mismatch throws and leaves 0 files in cache dir', () async {
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));

      server.listen((request) async {
        request.response
          ..statusCode = HttpStatus.ok
          ..add(utf8.encode('tampered-artifact-bytes'));
        await request.response.close();
      });

      final sharedDir = await Directory(
        p.join(tempDir.path, 'shared_mismatch'),
      ).create(recursive: true);

      final fetcher = ArtifactFetcher();
      await expectLater(
        () => fetcher.fetchVerified(
          outputDirectoryShared: sharedDir.uri,
          version: testVersion,
          targetKey: 'linux-x64',
          artifactName: 'libopenblas-linux-x64.so',
          canonicalFileName: 'libopenblas.so',
          downloadUri: Uri.parse(
            'http://127.0.0.1:${server.port}/$testVersion/libopenblas-linux-x64.so',
          ),
          expectedSha256: 'a' * 64,
        ),
        throwsA(isA<ArtifactHashMismatchException>()),
      );

      final remainingFiles = sharedDir
          .listSync(recursive: true)
          .whereType<File>()
          .toList();
      expect(remainingFiles, isEmpty);
    });

    test(
      'HTTP 404 throws ArtifactDownloadException and leaves 0 files',
      () async {
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));

        server.listen((request) async {
          request.response.statusCode = HttpStatus.notFound;
          await request.response.close();
        });

        final sharedDir = await Directory(
          p.join(tempDir.path, 'shared_404'),
        ).create(recursive: true);

        final fetcher = ArtifactFetcher();
        await expectLater(
          () => fetcher.fetchVerified(
            outputDirectoryShared: sharedDir.uri,
            version: testVersion,
            targetKey: 'linux-x64',
            artifactName: 'libopenblas-linux-x64.so',
            canonicalFileName: 'libopenblas.so',
            downloadUri: Uri.parse(
              'http://127.0.0.1:${server.port}/$testVersion/libopenblas-linux-x64.so',
            ),
            expectedSha256: 'b' * 64,
          ),
          throwsA(
            isA<ArtifactDownloadException>().having(
              (e) => e.statusCode,
              'statusCode',
              equals(HttpStatus.notFound),
            ),
          ),
        );

        final remainingFiles = sharedDir
            .listSync(recursive: true)
            .whereType<File>()
            .toList();
        expect(remainingFiles, isEmpty);
      },
    );

    test(
      'ArtifactFetcher reuses verified cache (0 HTTP) and heals or deletes corrupt cache',
      () async {
        final goodBytes = syntheticBinaryPayload(
          OpenBlasTarget.linuxX64,
          'good',
        );
        final goodHash = sha256.convert(goodBytes).toString();
        var serveMode = 'good';
        var requestCount = 0;

        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));

        server.listen((request) async {
          requestCount++;
          if (serveMode == '404') {
            request.response.statusCode = HttpStatus.notFound;
          } else if (serveMode == 'bad-hash') {
            request.response
              ..statusCode = HttpStatus.ok
              ..add(utf8.encode('remote-tampered-bytes'));
          } else {
            request.response
              ..statusCode = HttpStatus.ok
              ..add(goodBytes);
          }
          await request.response.close();
        });

        final sharedDir = await Directory(
          p.join(tempDir.path, 'shared_unit'),
        ).create(recursive: true);
        final fetcher = ArtifactFetcher();
        final downloadUri = Uri.parse(
          'http://127.0.0.1:${server.port}/$testVersion/libopenblas-linux-x64.so',
        );

        // 1. Cold fetch downloads once.
        final cachedUri = await fetcher.fetchVerified(
          outputDirectoryShared: sharedDir.uri,
          version: testVersion,
          targetKey: 'linux-x64',
          artifactName: 'libopenblas-linux-x64.so',
          canonicalFileName: 'libopenblas.so',
          downloadUri: downloadUri,
          expectedSha256: goodHash,
        );
        expect(requestCount, equals(1));
        expect(File.fromUri(cachedUri).readAsBytesSync(), equals(goodBytes));

        // 2. Warm cache hit makes 0 HTTP requests.
        final secondUri = await fetcher.fetchVerified(
          outputDirectoryShared: sharedDir.uri,
          version: testVersion,
          targetKey: 'linux-x64',
          artifactName: 'libopenblas-linux-x64.so',
          canonicalFileName: 'libopenblas.so',
          downloadUri: downloadUri,
          expectedSha256: goodHash,
        );
        expect(secondUri, equals(cachedUri));
        expect(requestCount, equals(1));

        // 3. Corrupt cache with healthy server: re-fetches and heals.
        await File.fromUri(cachedUri).writeAsBytes(utf8.encode('corrupted!'));
        final healedUri = await fetcher.fetchVerified(
          outputDirectoryShared: sharedDir.uri,
          version: testVersion,
          targetKey: 'linux-x64',
          artifactName: 'libopenblas-linux-x64.so',
          canonicalFileName: 'libopenblas.so',
          downloadUri: downloadUri,
          expectedSha256: goodHash,
        );
        expect(healedUri, equals(cachedUri));
        expect(requestCount, equals(2));
        expect(File.fromUri(healedUri).readAsBytesSync(), equals(goodBytes));

        // 4. Corrupt cache with 404 server: deletes corrupt file AND throws.
        await File.fromUri(cachedUri).writeAsBytes(utf8.encode('poisoned!'));
        serveMode = '404';
        await expectLater(
          () => fetcher.fetchVerified(
            outputDirectoryShared: sharedDir.uri,
            version: testVersion,
            targetKey: 'linux-x64',
            artifactName: 'libopenblas-linux-x64.so',
            canonicalFileName: 'libopenblas.so',
            downloadUri: downloadUri,
            expectedSha256: goodHash,
          ),
          throwsA(isA<ArtifactDownloadException>()),
        );
        expect(File.fromUri(cachedUri).existsSync(), isFalse);

        // 5. Corrupt cache with bad-hash server: deletes corrupt file AND
        // throws ArtifactHashMismatchException, leaving 0 files on disk.
        await File.fromUri(cachedUri).writeAsBytes(utf8.encode('poisoned-2!'));
        serveMode = 'bad-hash';
        await expectLater(
          () => fetcher.fetchVerified(
            outputDirectoryShared: sharedDir.uri,
            version: testVersion,
            targetKey: 'linux-x64',
            artifactName: 'libopenblas-linux-x64.so',
            canonicalFileName: 'libopenblas.so',
            downloadUri: downloadUri,
            expectedSha256: goodHash,
          ),
          throwsA(isA<ArtifactHashMismatchException>()),
        );
        expect(sharedDir.listSync(recursive: true).whereType<File>(), isEmpty);
      },
    );

    test(
      'end-to-end 2-invocation hook run shares cache (0 GETs on run 2) and recovers corrupt cache',
      () async {
        const target = OpenBlasTarget.linuxX64;
        final cblasBytes = syntheticBinaryPayload(target, 'e2e-cblas');
        final lapackeBytes = syntheticBinaryPayload(target, 'e2e-lapacke');
        final payloads = <String, Uint8List>{
          target.cblasArtifactName: cblasBytes,
          target.lapackeArtifactName: lapackeBytes,
        };
        final hashes = <String, String>{
          target.cblasArtifactName: sha256.convert(cblasBytes).toString(),
          target.lapackeArtifactName: sha256.convert(lapackeBytes).toString(),
        };

        final requestedPaths = <String>[];
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));

        server.listen((request) async {
          requestedPaths.add(request.uri.path);
          final name = request.uri.pathSegments.last;
          final bytes = payloads[name];
          if (bytes == null) {
            request.response.statusCode = HttpStatus.notFound;
          } else {
            request.response
              ..statusCode = HttpStatus.ok
              ..add(bytes);
          }
          await request.response.close();
        });

        final sharedDir = await Directory(
          p.join(tempDir.path, 'shared_e2e'),
        ).create(recursive: true);
        final defines = _userDefines(<String, Object?>{
          'buildMode': 'fetch',
          'releaseBaseUrl': 'http://127.0.0.1:${server.port}',
        });

        // Invocation 1: downloads both artifacts (2 HTTP GETs).
        final out1 = await _invokeHookWithSharedDir(
          workspaceDir: tempDir,
          outputDirectoryShared: sharedDir.uri,
          target: target,
          userDefines: defines,
          fileHashesOverride: hashes,
          versionOverride: testVersion,
          runId: 'run1',
        );
        expect(requestedPaths, hasLength(2));
        expect(out1.assets.code, hasLength(2));

        // Invocation 2: warm cache hit (0 additional HTTP GETs).
        final out2 = await _invokeHookWithSharedDir(
          workspaceDir: tempDir,
          outputDirectoryShared: sharedDir.uri,
          target: target,
          userDefines: defines,
          fileHashesOverride: hashes,
          versionOverride: testVersion,
          runId: 'run2',
        );
        expect(requestedPaths, hasLength(2));
        expect(out2.assets.code, hasLength(2));

        // Corrupt cached CBLAS file; invocation 3 must re-fetch only CBLAS (+1 GET).
        final cblasAsset = out2.assets.code.firstWhere(
          (a) => a.id == 'package:openblas_lapacke/$cblasAssetName',
        );
        await File.fromUri(
          cblasAsset.file!,
        ).writeAsBytes(utf8.encode('tampered-in-cache'));

        final out3 = await _invokeHookWithSharedDir(
          workspaceDir: tempDir,
          outputDirectoryShared: sharedDir.uri,
          target: target,
          userDefines: defines,
          fileHashesOverride: hashes,
          versionOverride: testVersion,
          runId: 'run3',
        );
        expect(requestedPaths, hasLength(3));
        expect(requestedPaths.last, endsWith('/${target.cblasArtifactName}'));
        final healedCblas = out3.assets.code.firstWhere(
          (a) => a.id == 'package:openblas_lapacke/$cblasAssetName',
        );
        expect(
          File.fromUri(healedCblas.file!).readAsBytesSync(),
          equals(cblasBytes),
        );
      },
    );
  });

  group('tool/regenerate_hashes.dart CLI', () {
    late Directory tempDir;

    setUp(() async {
      tempDir = await Directory.systemTemp.createTemp('openblas_regen_test_');
    });

    tearDown(() async {
      if (await tempDir.exists()) {
        await tempDir.delete(recursive: true);
      }
    });

    test(
      '--dir and --base-url emit identical valid hashes.dart; incomplete dir fails without overwriting',
      () async {
        final artifactDir = await Directory(
          p.join(tempDir.path, 'artifacts'),
        ).create(recursive: true);
        final expectedHashes = <String, String>{};
        final payloadByName = <String, Uint8List>{};

        for (final target in OpenBlasTarget.allTargets) {
          final cblasBytes = syntheticBinaryPayload(target, 'regen-cblas');
          final lapackeBytes = syntheticBinaryPayload(target, 'regen-lapacke');
          payloadByName[target.cblasArtifactName] = cblasBytes;
          payloadByName[target.lapackeArtifactName] = lapackeBytes;
          expectedHashes[target.cblasArtifactName] = sha256
              .convert(cblasBytes)
              .toString();
          expectedHashes[target.lapackeArtifactName] = sha256
              .convert(lapackeBytes)
              .toString();

          await File(
            p.join(artifactDir.path, target.cblasArtifactName),
          ).writeAsBytes(cblasBytes);
          await File(
            p.join(artifactDir.path, target.lapackeArtifactName),
          ).writeAsBytes(lapackeBytes);

          if (target.hasStaticArtifacts) {
            for (final (name, label) in [
              (target.cblasStaticArtifactName!, 'regen-cblas-static'),
              (target.lapackeStaticArtifactName!, 'regen-lapacke-static'),
            ]) {
              final bytes = syntheticStaticPayload(target, label);
              payloadByName[name] = bytes;
              expectedHashes[name] = sha256.convert(bytes).toString();
              await File(p.join(artifactDir.path, name)).writeAsBytes(bytes);
            }
          }
        }

        // 1. Test --dir mode.
        final dirOutputPath = p.join(tempDir.path, 'hashes_dir.dart');
        final dirResult =
            await Process.run(Platform.resolvedExecutable, <String>[
              'run',
              'tool/regenerate_hashes.dart',
              '--version',
              'v0.2.0',
              '--dir',
              artifactDir.path,
              '--output',
              dirOutputPath,
            ]);
        expect(
          dirResult.exitCode,
          equals(0),
          reason: 'stderr: ${dirResult.stderr}',
        );
        final dirGenerated = await File(dirOutputPath).readAsString();
        expect(dirGenerated, contains("const String version = 'v0.2.0';"));
        for (final entry in expectedHashes.entries) {
          expect(dirGenerated, contains("'${entry.key}':"));
          expect(dirGenerated, contains("'${entry.value}',"));
        }

        // Verify generated file passes `dart analyze --fatal-infos`.
        final analyzeResult = await Process.run(
          Platform.resolvedExecutable,
          <String>['analyze', '--fatal-infos', dirOutputPath],
        );
        expect(
          analyzeResult.exitCode,
          equals(0),
          reason:
              'stdout: ${analyzeResult.stdout}\nstderr: ${analyzeResult.stderr}',
        );

        // 2. Test --base-url mode against local HttpServer.
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          final name = request.uri.pathSegments.last;
          final bytes = payloadByName[name];
          if (bytes == null) {
            request.response.statusCode = HttpStatus.notFound;
          } else {
            request.response
              ..statusCode = HttpStatus.ok
              ..add(bytes);
          }
          await request.response.close();
        });

        final httpOutputPath = p.join(tempDir.path, 'hashes_http.dart');
        final httpResult =
            await Process.run(Platform.resolvedExecutable, <String>[
              'run',
              'tool/regenerate_hashes.dart',
              '--version',
              'v0.2.0',
              '--base-url',
              'http://127.0.0.1:${server.port}',
              '--output',
              httpOutputPath,
            ]);
        expect(
          httpResult.exitCode,
          equals(0),
          reason: 'stderr: ${httpResult.stderr}',
        );
        expect(await File(httpOutputPath).readAsString(), equals(dirGenerated));

        // 3. Test incomplete directory (39/40 files) refuses to overwrite.
        await File(
          p.join(artifactDir.path, OpenBlasTarget.allReleaseArtifactNames.last),
        ).delete();
        final sentinelFile = File(p.join(tempDir.path, 'sentinel_hashes.dart'));
        const sentinelContent = '// DO NOT OVERWRITE\n';
        await sentinelFile.writeAsString(sentinelContent);

        final incompleteResult =
            await Process.run(Platform.resolvedExecutable, <String>[
              'run',
              'tool/regenerate_hashes.dart',
              '--version',
              'v0.2.0',
              '--dir',
              artifactDir.path,
              '--output',
              sentinelFile.path,
            ]);
        expect(incompleteResult.exitCode, isNot(equals(0)));
        expect(await sentinelFile.readAsString(), equals(sentinelContent));
      },
    );

    test(
      'regression guards: base URL query/frag, traversal tags, stalled HTTP, and concurrent corrupt cache',
      () async {
        // 1. releaseBaseUrl rejects query, fragment, and out-of-range port.
        for (final bad in <String>[
          'https://example.com/releases?token=abc',
          'https://example.com/releases#frag',
          'https://example.com:0/releases',
        ]) {
          expect(
            () => OpenBlasBuildOptions.parseReleaseBaseUrl(bad),
            throwsFormatException,
            reason: 'Should reject $bad',
          );
        }

        // 2. Tag validation rejects traversal and slashes.
        for (final badTag in <String>['../../evil', 'v1/sub', 'v 1', '']) {
          expect(
            () => OpenBlasBuildOptions.validateReleaseVersion(badTag),
            throwsFormatException,
            reason: 'Should reject tag $badTag',
          );
        }

        // 3. Stalled HTTP 404 body does not hang past requestTimeout.
        final socketServer = await ServerSocket.bind(
          InternetAddress.loopbackIPv4,
          0,
        );
        addTearDown(socketServer.close);
        socketServer.listen((client) {
          client.write(
            'HTTP/1.1 404 Not Found\r\nContent-Length: 1024\r\n\r\nhello',
          );
        });

        final sharedDir = await Directory(
          p.join(tempDir.path, 'stalled_404'),
        ).create(recursive: true);
        final fastFetcher = ArtifactFetcher(
          requestTimeout: const Duration(milliseconds: 150),
        );
        await expectLater(
          fastFetcher
              .fetchVerified(
                outputDirectoryShared: sharedDir.uri,
                version: 'v0.1.0',
                targetKey: 'linux-x64',
                artifactName: 'libopenblas-linux-x64.so',
                canonicalFileName: 'libopenblas.so',
                downloadUri: Uri.parse(
                  'http://127.0.0.1:${socketServer.port}/v0.1.0/libopenblas-linux-x64.so',
                ),
                expectedSha256: 'a' * 64,
              )
              .timeout(const Duration(seconds: 2)),
          throwsA(isA<ArtifactDownloadException>()),
        );

        // 4. Concurrent corrupt-cache self-heal recovers without PathNotFoundException.
        final goodBytes = syntheticBinaryPayload(
          OpenBlasTarget.linuxX64,
          'conc',
        );
        final goodHash = sha256.convert(goodBytes).toString();
        final httpServer = await HttpServer.bind(
          InternetAddress.loopbackIPv4,
          0,
        );
        addTearDown(() => httpServer.close(force: true));
        httpServer.listen((req) async {
          req.response
            ..statusCode = HttpStatus.ok
            ..add(goodBytes);
          await req.response.close();
        });

        final concShared = await Directory(
          p.join(tempDir.path, 'conc_shared'),
        ).create(recursive: true);
        final fetcher = ArtifactFetcher();
        final cacheUri = fetcher.cacheFileUri(
          outputDirectoryShared: concShared.uri,
          version: 'v0.1.0',
          targetKey: 'linux-x64',
          canonicalFileName: 'libopenblas.so',
        );
        await File.fromUri(cacheUri).parent.create(recursive: true);
        await File.fromUri(cacheUri).writeAsBytes(utf8.encode('corrupt'));

        final uris = await Future.wait(<Future<Uri>>[
          for (var i = 0; i < 6; i++)
            fetcher.fetchVerified(
              outputDirectoryShared: concShared.uri,
              version: 'v0.1.0',
              targetKey: 'linux-x64',
              artifactName: 'libopenblas-linux-x64.so',
              canonicalFileName: 'libopenblas.so',
              downloadUri: Uri.parse(
                'http://127.0.0.1:${httpServer.port}/v0.1.0/libopenblas-linux-x64.so',
              ),
              expectedSha256: goodHash,
            ),
        ]);
        expect(uris, hasLength(6));
        expect(File.fromUri(cacheUri).readAsBytesSync(), equals(goodBytes));

        // 5. CLI rejects --dir + --repo, bad --version, and directory --output cleanly.
        final badCli1 = await Process.run(Platform.resolvedExecutable, <String>[
          'run',
          'tool/regenerate_hashes.dart',
          '--dir',
          tempDir.path,
          '--repo',
          'mosuem/other',
          '--version',
          'v0.1.0',
        ]);
        expect(badCli1.exitCode, equals(2));

        final badCli2 = await Process.run(Platform.resolvedExecutable, <String>[
          'run',
          'tool/regenerate_hashes.dart',
          '--dir',
          tempDir.path,
          '--version',
          '../../evil',
        ]);
        expect(badCli2.exitCode, equals(2));

        final badCli3 = await Process.run(Platform.resolvedExecutable, <String>[
          'run',
          'tool/regenerate_hashes.dart',
          '--dir',
          tempDir.path,
          '--version',
          'v0.1.0',
          '--output',
          tempDir.path,
        ]);
        expect(badCli3.exitCode, equals(2));
      },
    );
  });
}
