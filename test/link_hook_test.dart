// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:code_assets/code_assets.dart';
import 'package:crypto/crypto.dart' show sha256;
import 'package:hooks/hooks.dart';
import 'package:logging/logging.dart';
import 'package:openblas_lapacke/src/bindings/cblas_record_use_mapping.g.dart'
    as cblas_mapping;
import 'package:openblas_lapacke/src/bindings/lapacke_record_use_mapping.g.dart'
    as lapacke_mapping;
import 'package:openblas_lapacke/src/hook_helpers/target.dart';
import 'package:openblas_lapacke/src/hook_helpers/tree_shaking.dart';
import 'package:path/path.dart' as p;
import 'package:record_use/record_use.dart' as record_use;
import 'package:test/test.dart';

import '../hook/link.dart' as link_hook;
import 'hook_test.dart' show syntheticBinaryPayload;

const _loadingUnit = record_use.LoadingUnit('root');

/// Recordings of calls to the bound functions [cblas] and [lapacke].
record_use.Recordings _recordings({
  List<String> cblas = const [],
  List<String> lapacke = const [],
  List<String> other = const [],
}) => record_use.Recordings(
  calls: {
    for (final name in cblas)
      record_use.Method(name, cblasBindingsLibrary): const [
        record_use.CallTearoff(loadingUnit: _loadingUnit),
      ],
    for (final name in lapacke)
      record_use.Method(name, lapackeBindingsLibrary): const [
        record_use.CallTearoff(loadingUnit: _loadingUnit),
      ],
    for (final name in other)
      record_use.Method(
        name,
        const record_use.Library('package:other/other.dart'),
      ): const [
        record_use.CallTearoff(loadingUnit: _loadingUnit),
      ],
  },
  instances: const {},
);

/// A System V/GNU static library whose symbol table lists [symbols].
Uint8List _gnuArchive(List<String> symbols) {
  final table = BytesBuilder()
    ..add(_bigEndian32(symbols.length))
    ..add(Uint8List(4 * symbols.length));
  for (final symbol in symbols) {
    table
      ..add(ascii.encode(symbol))
      ..addByte(0);
  }
  return _archive('/', table.takeBytes());
}

/// A BSD (Apple) static library whose symbol table lists [symbols].
Uint8List _bsdArchive(List<String> symbols) {
  final strings = BytesBuilder();
  final entries = BytesBuilder();
  for (final symbol in symbols) {
    entries
      ..add(_littleEndian32(strings.length))
      ..add(_littleEndian32(0));
    strings
      ..add(ascii.encode(symbol))
      ..addByte(0);
  }
  const name = '__.SYMDEF SORTED';
  final data = BytesBuilder()
    ..add(ascii.encode(name.padRight(20, '\x00')))
    ..add(_littleEndian32(entries.length))
    ..add(entries.takeBytes())
    ..add(_littleEndian32(strings.length))
    ..add(strings.takeBytes());
  return _archive('#1/20', data.takeBytes());
}

Uint8List _archive(String name, Uint8List symbolTable) {
  String field(Object value, int width) => '$value'.padRight(width);
  final bytes = BytesBuilder()
    ..add(ascii.encode('!<arch>\n'))
    // Another member before the symbol table is skipped.
    ..add(
      ascii.encode(
        '${field('other.o/', 16)}${field(0, 12)}${field(0, 6)}'
        '${field(0, 6)}${field(644, 8)}${field(3, 10)}`\n',
      ),
    )
    ..add([1, 2, 3, 0x0a])
    ..add(
      ascii.encode(
        '${field(name, 16)}${field(0, 12)}${field(0, 6)}${field(0, 6)}'
        '${field(644, 8)}${field(symbolTable.length, 10)}`\n',
      ),
    )
    ..add(symbolTable);
  if (symbolTable.length.isOdd) bytes.addByte(0x0a);
  return bytes.takeBytes();
}

/// A 64-bit little-endian ELF shared library whose dynamic symbol table
/// imports [undefined] and exports [defined].
Uint8List _elfLibrary({
  required List<String> undefined,
  List<String> defined = const [],
}) {
  final strings = BytesBuilder()..addByte(0);
  final symbols = BytesBuilder()..add(Uint8List(24));
  for (final (name, section) in [
    for (final name in undefined) (name, 0),
    for (final name in defined) (name, 7),
  ]) {
    final symbol = ByteData(24)
      ..setUint32(0, strings.length, Endian.little)
      ..setUint8(4, 0x12) // STB_GLOBAL, STT_FUNC
      ..setUint16(6, section, Endian.little);
    symbols.add(symbol.buffer.asUint8List());
    strings
      ..add(ascii.encode(name))
      ..addByte(0);
  }
  final stringTable = strings.takeBytes();
  final symbolTable = symbols.takeBytes();
  const headerSize = 64, sectionHeaderSize = 64;
  final stringsAt = headerSize;
  final symbolsAt = (stringsAt + stringTable.length + 7) & ~7;
  final sectionsAt = symbolsAt + symbolTable.length;
  final bytes = ByteData(sectionsAt + 3 * sectionHeaderSize);
  final list = bytes.buffer.asUint8List()
    ..setAll(0, [0x7f, 0x45, 0x4c, 0x46, 2, 1, 1])
    ..setAll(stringsAt, stringTable)
    ..setAll(symbolsAt, symbolTable);
  bytes
    ..setUint16(0x10, 3, Endian.little) // ET_DYN
    ..setUint16(0x12, 62, Endian.little) // EM_X86_64
    ..setUint64(0x28, sectionsAt, Endian.little)
    ..setUint16(0x3a, sectionHeaderSize, Endian.little)
    ..setUint16(0x3c, 3, Endian.little);
  // Section 1: .dynsym, linked to section 2: .dynstr.
  final dynsym = sectionsAt + sectionHeaderSize;
  bytes
    ..setUint32(dynsym + 0x04, 11, Endian.little)
    ..setUint64(dynsym + 0x18, symbolsAt, Endian.little)
    ..setUint64(dynsym + 0x20, symbolTable.length, Endian.little)
    ..setUint32(dynsym + 0x28, 2, Endian.little)
    ..setUint64(dynsym + 0x38, 24, Endian.little);
  final dynstr = sectionsAt + 2 * sectionHeaderSize;
  bytes
    ..setUint32(dynstr + 0x04, 3, Endian.little)
    ..setUint64(dynstr + 0x18, stringsAt, Endian.little)
    ..setUint64(dynstr + 0x20, stringTable.length, Endian.little);
  return list;
}

/// A 64-bit Mach-O library whose symbol table imports [undefined] and exports
/// [defined].
Uint8List _machOLibrary({
  required List<String> undefined,
  List<String> defined = const [],
}) {
  final strings = BytesBuilder()..add([0x20, 0]);
  final symbols = BytesBuilder();
  for (final (name, type) in [
    for (final name in undefined) (name, 0x01), // N_UNDF | N_EXT
    for (final name in defined) (name, 0x0f), // N_SECT | N_EXT
  ]) {
    final symbol = ByteData(16)
      ..setUint32(0, strings.length, Endian.little)
      ..setUint8(4, type)
      ..setUint8(5, type == 0x01 ? 0 : 1);
    symbols.add(symbol.buffer.asUint8List());
    strings
      ..add(ascii.encode(name))
      ..addByte(0);
  }
  // A debugging symbol is ignored.
  symbols.add(
    (ByteData(16)
          ..setUint32(0, 0, Endian.little)
          ..setUint8(4, 0x24))
        .buffer
        .asUint8List(),
  );
  final symbolTable = symbols.takeBytes();
  final stringTable = strings.takeBytes();
  const headerSize = 32, commandSize = 24;
  final symbolsAt = headerSize + commandSize;
  final stringsAt = symbolsAt + symbolTable.length;
  final bytes = ByteData(stringsAt + stringTable.length);
  bytes.buffer.asUint8List()
    ..setAll(symbolsAt, symbolTable)
    ..setAll(stringsAt, stringTable);
  bytes
    ..setUint32(0x00, 0xfeedfacf, Endian.little)
    ..setUint32(0x04, 0x0100000c, Endian.little)
    ..setUint32(0x0c, 6, Endian.little) // MH_DYLIB
    ..setUint32(0x10, 1, Endian.little)
    ..setUint32(0x14, commandSize, Endian.little)
    ..setUint32(headerSize + 0x00, 2, Endian.little) // LC_SYMTAB
    ..setUint32(headerSize + 0x04, commandSize, Endian.little)
    ..setUint32(headerSize + 0x08, symbolsAt, Endian.little)
    ..setUint32(headerSize + 0x0c, symbolTable.length ~/ 16, Endian.little)
    ..setUint32(headerSize + 0x10, stringsAt, Endian.little)
    ..setUint32(headerSize + 0x14, stringTable.length, Endian.little);
  return bytes.buffer.asUint8List();
}

Uint8List _bigEndian32(int value) =>
    (ByteData(4)..setUint32(0, value)).buffer.asUint8List();

Uint8List _littleEndian32(int value) =>
    (ByteData(4)..setUint32(0, value, Endian.little)).buffer.asUint8List();

/// One call of the fake [link_hook.LinkLibrary].
final class _Link {
  final String name;
  final String staticLibrary;
  final List<String>? symbols;
  final List<String> flags;
  final List<String> libraries;

  _Link(
    this.name,
    this.staticLibrary,
    this.symbols,
    this.flags,
    this.libraries,
  );
}

/// Runs the real link hook for [target] with the static libraries
/// [cblasStatic] and [lapackeStatic] (or none), using a fake linker that
/// records its calls in [links].
///
/// The fake linker writes an ELF library importing [lapackeImports] for the
/// probe link of liblapacke, and throws [linkError] if set.
Future<LinkOutput> _runLinkHook({
  required Directory tempDir,
  required List<_Link> links,
  OpenBlasTarget target = OpenBlasTarget.linuxX64,
  Uint8List? cblasStatic,
  Uint8List? lapackeStatic,
  record_use.Recordings? recordings,
  List<String> lapackeImports = const [],
  Object? linkError,
  Map<String, Object?> userDefines = const {},
  Map<String, String> fileHashes = const {},
  String version = 'v0.1.0-test',
}) async {
  final sharedDir = await Directory(
    p.join(tempDir.path, 'shared'),
  ).create(recursive: true);
  final assets = <EncodedAsset>[];
  for (final (name, fileName, bytes) in [
    (cblasAssetName, 'libopenblas.a', cblasStatic),
    (lapackeAssetName, 'liblapacke.a', lapackeStatic),
  ]) {
    if (bytes == null) continue;
    final file = File(p.join(tempDir.path, fileName));
    await file.writeAsBytes(bytes);
    assets.add(
      CodeAsset(
        package: 'openblas_lapacke',
        name: name,
        linkMode: StaticLinking(),
        file: file.uri,
      ).encode(),
    );
  }
  Uri? recordedUsesFile;
  if (recordings != null) {
    final file = File(p.join(tempDir.path, 'recorded_uses.json'));
    await file.writeAsString(jsonEncode(recordings.toJson()));
    recordedUsesFile = file.uri;
  }

  final outputFile = tempDir.uri.resolve('output.json');
  final inputBuilder = LinkInputBuilder()
    ..setupShared(
      packageRoot: Directory.current.uri,
      packageName: 'openblas_lapacke',
      outputFile: outputFile,
      outputDirectoryShared: sharedDir.uri,
      userDefines: PackageUserDefines(
        workspacePubspec: PackageUserDefinesSource(
          defines: userDefines,
          basePath: Directory.current.uri,
        ),
      ),
    )
    ..setupLink(
      assets: assets,
      assetsFromLinking: const [],
      recordedUsesFile: recordedUsesFile,
    );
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
  )..setupLogger(Logger.detached('test'));
  extension.setupLinkInput(inputBuilder);
  final input = inputBuilder.build();
  final inputFile = File(p.join(tempDir.path, 'input.json'));
  await inputFile.writeAsString(jsonEncode(input.json));

  await link_hook.runOpenBlasLinkHook(
    ['--config=${inputFile.path}'],
    fileHashesOverride: fileHashes,
    versionOverride: version,
    linkLibraryOverride:
        ({
          required input,
          required output,
          required name,
          required staticLibrary,
          required symbols,
          required flags,
          required libraries,
        }) async {
          links.add(
            _Link(
              name,
              p.basename(staticLibrary.toFilePath()),
              symbols,
              flags,
              libraries,
            ),
          );
          if (linkError != null) throw linkError;
          final file = File.fromUri(
            input.outputDirectory.resolve(
              input.config.code.targetOS.dylibFileName(name),
            ),
          );
          await file.parent.create(recursive: true);
          await file.writeAsBytes(
            name == 'lapacke_imports'
                ? _elfLibrary(undefined: lapackeImports)
                : syntheticBinaryPayload(target, name),
          );
          return file.uri;
        },
  );

  final output = LinkOutput(
    jsonDecode(await File.fromUri(outputFile).readAsString())
        as Map<String, Object?>,
  );
  expect(await ProtocolBase.validateLinkOutput(input, output), isEmpty);
  expect(await extension.validateLinkOutput(input, output), isEmpty);
  return output;
}

void main() {
  group('symbol selection', () {
    test('usedSymbols maps the recorded calls of one bindings library', () {
      final recordings = _recordings(
        cblas: ['cblas_dgemm', 'openblas_set_num_threads'],
        lapacke: ['LAPACKE_dgesv'],
        other: ['cblas_sgemm'],
      );
      expect(
        usedSymbols(
          recordings,
          cblasBindingsLibrary,
          cblas_mapping.recordUseMapping,
        ),
        equals(['cblas_dgemm', 'openblas_set_num_threads']),
      );
      expect(
        usedSymbols(
          recordings,
          lapackeBindingsLibrary,
          lapacke_mapping.recordUseMapping,
        ),
        equals(['LAPACKE_dgesv']),
      );
    });

    test('usedSymbols ignores names without a binding', () {
      expect(
        usedSymbols(
          _recordings(cblas: ['notABinding', 'cblas_ddot']),
          cblasBindingsLibrary,
          cblas_mapping.recordUseMapping,
        ),
        equals(['cblas_ddot']),
      );
    });

    test('the record-use mappings cover every bound function', () {
      expect(cblas_mapping.recordUseMapping, hasLength(89));
      expect(lapacke_mapping.recordUseMapping, hasLength(96));
      for (final entry in {
        ...cblas_mapping.recordUseMapping,
        ...lapacke_mapping.recordUseMapping,
      }.entries) {
        expect(entry.value, equals(entry.key));
      }
    });

    test('openblasSymbolsToKeep adds what LAPACKE imports from OpenBLAS', () {
      expect(
        openblasSymbolsToKeep(
          usedCblasSymbols: ['cblas_dgemm'],
          lapackeUndefinedSymbols: {'dgesv_', 'malloc', 'cblas_dgemm'},
          openblasDefinedSymbols: {
            'cblas_dgemm',
            'cblas_sgemm',
            'dgesv_',
            'dgetrf_',
          },
        ),
        equals(['cblas_dgemm', 'dgesv_']),
      );
    });

    test('stripMachOUnderscores removes one leading underscore', () {
      expect(
        stripMachOUnderscores(['_cblas_dgemm', '__chkstk', 'dgesv_']),
        equals({'cblas_dgemm', '_chkstk', 'dgesv_'}),
      );
    });
  });

  group('binary parsing', () {
    test('archiveSymbols reads System V/GNU symbol tables', () {
      expect(
        archiveSymbols(_gnuArchive(['cblas_dgemm', 'dgesv_', 'odd'])),
        equals({'cblas_dgemm', 'dgesv_', 'odd'}),
      );
    });

    test('archiveSymbols reads BSD symbol tables with long names', () {
      expect(
        archiveSymbols(_bsdArchive(['_cblas_dgemm', '_dgesv_'])),
        equals({'_cblas_dgemm', '_dgesv_'}),
      );
    });

    test('archiveSymbols rejects other files', () {
      expect(
        () => archiveSymbols(Uint8List.fromList(utf8.encode('not an ar'))),
        throwsFormatException,
      );
      expect(
        () => archiveSymbols(Uint8List.fromList(utf8.encode('!<arch>\n'))),
        throwsFormatException,
      );
    });

    test('undefinedSymbols reads the imports of ELF libraries', () {
      expect(
        undefinedSymbols(
          _elfLibrary(
            undefined: ['dgesv_', 'malloc'],
            defined: ['LAPACKE_dgesv'],
          ),
        ),
        equals({'dgesv_', 'malloc'}),
      );
    });

    test('undefinedSymbols reads the imports of Mach-O libraries', () {
      expect(
        undefinedSymbols(
          _machOLibrary(
            undefined: ['_dgesv_', '_malloc'],
            defined: ['_LAPACKE_dgesv'],
          ),
        ),
        equals({'_dgesv_', '_malloc'}),
      );
    });

    test('undefinedSymbols rejects other files', () {
      expect(
        () => undefinedSymbols(Uint8List.fromList(utf8.encode('MZ...'))),
        throwsFormatException,
      );
    });
  });

  group('Real hook/link.dart main', () {
    late Directory tempDir;
    late List<_Link> links;
    final cblasStatic = _gnuArchive([
      'cblas_dgemm',
      'cblas_ddot',
      'openblas_set_num_threads',
      'dgesv_',
      'dgetrf_',
    ]);
    final lapackeStatic = _gnuArchive(['LAPACKE_dgesv', 'LAPACKE_dgetrf']);

    setUp(() async {
      tempDir = await Directory.systemTemp.createTemp('openblas_link_test_');
      links = [];
    });

    tearDown(() async {
      await tempDir.delete(recursive: true);
    });

    Map<String, CodeAsset> byId(LinkOutput output) => {
      for (final asset in output.assets.code) asset.id: asset,
    };

    test('does nothing if the build hook bundled dynamic libraries', () async {
      final output = await _runLinkHook(tempDir: tempDir, links: links);
      expect(links, isEmpty);
      expect(output.assets.code, isEmpty);
    });

    test('links libopenblas with the used CBLAS functions and what the used '
        'LAPACKE functions need, then liblapacke against it', () async {
      final output = await _runLinkHook(
        tempDir: tempDir,
        links: links,
        cblasStatic: cblasStatic,
        lapackeStatic: lapackeStatic,
        recordings: _recordings(
          cblas: ['cblas_dgemm', 'openblas_set_num_threads'],
          lapacke: ['LAPACKE_dgesv'],
        ),
        lapackeImports: ['dgesv_', 'malloc', 'free'],
      );

      expect(links.map((l) => l.name), [
        'lapacke_imports',
        'openblas',
        'lapacke',
      ]);
      final [probe, openblas, lapacke] = links;
      expect(probe.staticLibrary, 'liblapacke.a');
      expect(probe.symbols, ['LAPACKE_dgesv']);
      expect(probe.flags, ['-z,undefs']);

      expect(openblas.staticLibrary, 'libopenblas.a');
      expect(openblas.symbols, [
        'cblas_dgemm',
        'dgesv_',
        'openblas_set_num_threads',
      ]);
      expect(openblas.flags, contains('-soname,libopenblas.so'));

      expect(lapacke.staticLibrary, 'liblapacke.a');
      expect(lapacke.symbols, ['LAPACKE_dgesv']);
      expect(lapacke.flags, contains('-soname,liblapacke.so'));
      expect(lapacke.libraries, contains('openblas'));

      final assets = byId(output);
      expect(assets, hasLength(2));
      for (final (name, file) in [
        (cblasAssetName, 'libopenblas.so'),
        (lapackeAssetName, 'liblapacke.so'),
      ]) {
        final asset = assets['package:openblas_lapacke/$name']!;
        expect(asset.linkMode, DynamicLoadingBundled());
        expect(p.basename(asset.file!.toFilePath()), file);
      }
      // The probe library is not left behind.
      final outputDir = p.dirname(
        assets['package:openblas_lapacke/$cblasAssetName']!.file!.toFilePath(),
      );
      expect(
        File(p.join(outputDir, 'liblapacke_imports.so')).existsSync(),
        isFalse,
      );
    });

    test('only links libopenblas if LAPACKE is unused', () async {
      final output = await _runLinkHook(
        tempDir: tempDir,
        links: links,
        cblasStatic: cblasStatic,
        lapackeStatic: lapackeStatic,
        recordings: _recordings(cblas: ['cblas_ddot']),
      );
      expect(links.map((l) => l.name), ['openblas']);
      expect(links.single.symbols, ['cblas_ddot']);
      expect(byId(output).keys, ['package:openblas_lapacke/$cblasAssetName']);
    });

    test('links libopenblas for LAPACKE even if CBLAS is unused', () async {
      final output = await _runLinkHook(
        tempDir: tempDir,
        links: links,
        cblasStatic: cblasStatic,
        lapackeStatic: lapackeStatic,
        recordings: _recordings(lapacke: ['LAPACKE_dgetrf']),
        lapackeImports: ['dgetrf_'],
      );
      expect(links.map((l) => l.name), [
        'lapacke_imports',
        'openblas',
        'lapacke',
      ]);
      expect(links[1].symbols, ['dgetrf_']);
      expect(byId(output), hasLength(2));
    });

    test('bundles nothing if no function is used', () async {
      final output = await _runLinkHook(
        tempDir: tempDir,
        links: links,
        cblasStatic: cblasStatic,
        lapackeStatic: lapackeStatic,
        recordings: _recordings(other: ['cblas_dgemm']),
      );
      expect(links, isEmpty);
      expect(output.assets.code, isEmpty);
    });

    test('keeps all functions without recorded uses', () async {
      final output = await _runLinkHook(
        tempDir: tempDir,
        links: links,
        cblasStatic: cblasStatic,
        lapackeStatic: lapackeStatic,
      );
      expect(links.map((l) => l.name), ['openblas', 'lapacke']);
      expect(links.map((l) => l.symbols), [null, null]);
      expect(byId(output), hasLength(2));
    });

    test(
      'uses install names and an @loader_path rpath on Apple platforms',
      () async {
        await _runLinkHook(
          tempDir: tempDir,
          links: links,
          target: OpenBlasTarget.macosArm64,
          cblasStatic: _bsdArchive(['_cblas_dgemm', '_dgesv_']),
          lapackeStatic: _bsdArchive(['_LAPACKE_dgesv']),
          recordings: _recordings(
            cblas: ['cblas_dgemm'],
            lapacke: ['LAPACKE_dgesv'],
          ),
          // The fake linker writes an ELF probe library, whose symbols have no
          // underscore. Mach-O ones would, but are stripped the same way.
          lapackeImports: ['dgesv_'],
        );
        final [probe, openblas, lapacke] = links;
        expect(probe.flags, ['-undefined,dynamic_lookup']);
        expect(openblas.symbols, ['cblas_dgemm', 'dgesv_']);
        expect(
          openblas.flags,
          contains('-install_name,@rpath/libopenblas.dylib'),
        );
        expect(lapacke.flags, [
          '-install_name,@rpath/liblapacke.dylib',
          '-rpath,@loader_path',
        ]);
        expect(lapacke.libraries, ['openblas']);
      },
    );

    group('when linking fails', () {
      late HttpServer server;
      late Map<String, Uint8List> payloads;
      late Map<String, String> hashes;
      const version = 'v0.1.0-fallback';
      final target = OpenBlasTarget.linuxX64;

      setUp(() async {
        payloads = {
          target.cblasArtifactName: syntheticBinaryPayload(target, 'cblas'),
          target.lapackeArtifactName: syntheticBinaryPayload(target, 'lapacke'),
        };
        hashes = {
          for (final MapEntry(:key, :value) in payloads.entries)
            key: sha256.convert(value).toString(),
        };
        server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        server.listen((request) async {
          final bytes = payloads[request.uri.pathSegments.last];
          request.response.statusCode = bytes == null
              ? HttpStatus.notFound
              : HttpStatus.ok;
          if (bytes != null) request.response.add(bytes);
          await request.response.close();
        });
      });

      tearDown(() => server.close(force: true));

      test(
        'falls back to the prebuilt dynamic libraries in fetch mode',
        () async {
          final output = await _runLinkHook(
            tempDir: tempDir,
            links: links,
            target: target,
            cblasStatic: cblasStatic,
            lapackeStatic: lapackeStatic,
            recordings: _recordings(cblas: ['cblas_dgemm']),
            linkError: const ProcessException('ld', ['-u', 'cblas_dgemm']),
            userDefines: {'releaseBaseUrl': 'http://127.0.0.1:${server.port}'},
            fileHashes: hashes,
            version: version,
          );
          expect(links.map((l) => l.name), ['openblas']);
          final assets = byId(output);
          expect(assets, hasLength(2));
          for (final (name, artifact) in [
            (cblasAssetName, target.cblasArtifactName),
            (lapackeAssetName, target.lapackeArtifactName),
          ]) {
            final asset = assets['package:openblas_lapacke/$name']!;
            expect(asset.linkMode, DynamicLoadingBundled());
            expect(
              File.fromUri(asset.file!).readAsBytesSync(),
              payloads[artifact],
            );
          }
        },
      );

      test('fails in other build modes', () async {
        await expectLater(
          _runLinkHook(
            tempDir: tempDir,
            links: links,
            target: target,
            cblasStatic: cblasStatic,
            lapackeStatic: lapackeStatic,
            recordings: _recordings(cblas: ['cblas_dgemm']),
            linkError: StateError('no toolchain'),
            userDefines: {'buildMode': 'system'},
            fileHashes: hashes,
            version: version,
          ),
          throwsA(isA<StateError>()),
        );
      });
    });
  });
}
