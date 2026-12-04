// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:typed_data';

import 'package:record_use/record_use.dart' as record_use;

/// The library with the CBLAS and OpenBLAS thread-control bindings.
const cblasBindingsLibrary = record_use.Library(
  'package:openblas_lapacke/src/bindings/cblas_bindings.g.dart',
);

/// The library with the LAPACKE bindings.
const lapackeBindingsLibrary = record_use.Library(
  'package:openblas_lapacke/src/bindings/lapacke_bindings.g.dart',
);

/// The symbols of the functions bound in [library] that the application
/// calls or tears off, according to [recordedUses], sorted.
///
/// [recordUseMapping] maps the Dart names of the bound functions to their
/// symbols.
List<String> usedSymbols(
  record_use.Recordings recordedUses,
  record_use.Library library,
  Map<String, String> recordUseMapping,
) => {
  for (final definition in recordedUses.calls.keys)
    if (definition.library == library) ?recordUseMapping[definition.name],
}.toList()..sort();

/// The symbols that the `libopenblas` linked by the link hook has to export.
///
/// These are the [usedCblasSymbols] of the application and the
/// [lapackeUndefinedSymbols], the symbols that the tree-shaken `liblapacke`
/// imports, which `libopenblas` provides. Only symbols in
/// [openblasDefinedSymbols] are kept, the others (such as `malloc`) come from
/// the C library.
List<String> openblasSymbolsToKeep({
  required Iterable<String> usedCblasSymbols,
  required Iterable<String> lapackeUndefinedSymbols,
  required Set<String> openblasDefinedSymbols,
}) => {
  ...usedCblasSymbols,
  ...lapackeUndefinedSymbols,
}.where(openblasDefinedSymbols.contains).toList()..sort();

/// Removes the leading underscore that Mach-O adds to C symbols.
Set<String> stripMachOUnderscores(Iterable<String> symbols) => {
  for (final symbol in symbols)
    symbol.startsWith('_') ? symbol.substring(1) : symbol,
};

/// The symbols that the members of the static library [archive] define,
/// read from its symbol table.
///
/// Supports the System V/GNU format (`/` and `/SYM64/` members, used on Linux
/// and Android) and the BSD format (`__.SYMDEF` members, used on Apple
/// platforms). Mach-O symbols keep their leading underscore.
Set<String> archiveSymbols(Uint8List archive) {
  const signature = '!<arch>\n';
  const headerSize = 60;
  if (archive.length < signature.length ||
      String.fromCharCodes(archive, 0, signature.length) != signature) {
    throw const FormatException('Not a static library.');
  }
  final data = ByteData.sublistView(archive);
  var offset = signature.length;
  while (offset + headerSize <= archive.length) {
    var name = String.fromCharCodes(archive, offset, offset + 16).trimRight();
    final size = int.parse(
      String.fromCharCodes(archive, offset + 48, offset + 58).trim(),
    );
    var start = offset + headerSize;
    final end = start + size;
    if (end > archive.length) {
      throw const FormatException('Static library is truncated.');
    }
    if (name.startsWith('#1/')) {
      // BSD long names precede the member data.
      final nameLength = int.parse(name.substring(3));
      name = _cString(archive, start, start + nameLength);
      start += nameLength;
    }
    switch (name) {
      case '/':
        return _systemVSymbols(archive, data, start, end, wordSize: 4);
      case '/SYM64/':
        return _systemVSymbols(archive, data, start, end, wordSize: 8);
      case '__.SYMDEF' || '__.SYMDEF SORTED':
        return _bsdSymbols(archive, data, start, end, wordSize: 4);
      case '__.SYMDEF_64' || '__.SYMDEF_64 SORTED':
        return _bsdSymbols(archive, data, start, end, wordSize: 8);
    }
    // Members are aligned to two bytes.
    offset = end + (end.isOdd ? 1 : 0);
  }
  throw const FormatException('Static library has no symbol table.');
}

Set<String> _systemVSymbols(
  Uint8List archive,
  ByteData data,
  int start,
  int end, {
  required int wordSize,
}) {
  int word(int offset) => wordSize == 4
      ? data.getUint32(offset, Endian.big)
      : data.getUint64(offset, Endian.big);
  final count = word(start);
  // The member offsets are followed by the NUL-terminated symbol names.
  var offset = start + wordSize + count * wordSize;
  final symbols = <String>{};
  for (var i = 0; i < count; i++) {
    final name = _cString(archive, offset, end);
    symbols.add(name);
    offset += name.length + 1;
  }
  return symbols;
}

Set<String> _bsdSymbols(
  Uint8List archive,
  ByteData data,
  int start,
  int end, {
  required int wordSize,
}) {
  // Apple platforms are little-endian.
  int word(int offset) => wordSize == 4
      ? data.getUint32(offset, Endian.little)
      : data.getUint64(offset, Endian.little);
  // The size in bytes of the (string offset, member offset) entries, the
  // entries, the size of the string table, and the string table.
  final entriesSize = word(start);
  final entries = start + wordSize;
  final strings = entries + entriesSize + wordSize;
  final symbols = <String>{};
  for (var entry = 0; entry < entriesSize; entry += 2 * wordSize) {
    symbols.add(_cString(archive, strings + word(entries + entry), end));
  }
  return symbols;
}

/// The symbols that the dynamic library [library] imports from other
/// libraries.
///
/// Supports ELF (Linux and Android) and 64-bit Mach-O (Apple platforms).
/// Mach-O symbols keep their leading underscore.
Set<String> undefinedSymbols(Uint8List library) {
  if (library.length >= 4 &&
      library[0] == 0x7f &&
      library[1] == 0x45 &&
      library[2] == 0x4c &&
      library[3] == 0x46) {
    return _elfUndefinedSymbols(library);
  }
  if (library.length >= 4 &&
      ByteData.sublistView(library).getUint32(0, Endian.little) == 0xfeedfacf) {
    return _machOUndefinedSymbols(library);
  }
  throw const FormatException('Not an ELF or 64-bit Mach-O library.');
}

Set<String> _elfUndefinedSymbols(Uint8List library) {
  final data = ByteData.sublistView(library);
  final is64 = library[4] == 2;
  final endian = library[5] == 2 ? Endian.big : Endian.little;
  int u16(int offset) => data.getUint16(offset, endian);
  int u32(int offset) => data.getUint32(offset, endian);
  int word(int offset) => is64 ? data.getUint64(offset, endian) : u32(offset);

  final sectionHeaders = word(is64 ? 0x28 : 0x20);
  final sectionHeaderSize = u16(is64 ? 0x3a : 0x2e);
  final sectionCount = u16(is64 ? 0x3c : 0x30);
  // The offsets of sh_type, sh_offset, sh_size, sh_link, and sh_entsize.
  final (typeAt, offsetAt, sizeAt, linkAt, entrySizeAt) = is64
      ? (0x04, 0x18, 0x20, 0x28, 0x38)
      : (0x04, 0x10, 0x14, 0x18, 0x24);
  int section(int index) => sectionHeaders + index * sectionHeaderSize;

  const dynamicSymbolTable = 11;
  final symbols = <String>{};
  for (var i = 0; i < sectionCount; i++) {
    final header = section(i);
    if (u32(header + typeAt) != dynamicSymbolTable) continue;
    final table = word(header + offsetAt);
    final tableSize = word(header + sizeAt);
    final entrySize = word(header + entrySizeAt);
    final strings = word(section(u32(header + linkAt)) + offsetAt);
    // The offsets of st_name and st_shndx.
    final (nameAt, sectionIndexAt) = is64 ? (0x00, 0x06) : (0x00, 0x0e);
    // The first entry is the null symbol.
    for (var entry = entrySize; entry < tableSize; entry += entrySize) {
      final symbol = table + entry;
      const undefinedSection = 0;
      if (u16(symbol + sectionIndexAt) != undefinedSection) continue;
      final name = _cString(library, strings + u32(symbol + nameAt));
      if (name.isNotEmpty) symbols.add(name);
    }
  }
  return symbols;
}

Set<String> _machOUndefinedSymbols(Uint8List library) {
  final data = ByteData.sublistView(library);
  int u32(int offset) => data.getUint32(offset, Endian.little);
  const symbolTableCommand = 0x2;
  final commandCount = u32(0x10);
  var command = 0x20;
  final symbols = <String>{};
  for (var i = 0; i < commandCount; i++) {
    if (u32(command) == symbolTableCommand) {
      final table = u32(command + 0x08);
      final count = u32(command + 0x0c);
      final strings = u32(command + 0x10);
      const entrySize = 16;
      for (var index = 0; index < count; index++) {
        final entry = table + index * entrySize;
        final type = library[entry + 4];
        const debug = 0xe0, typeMask = 0x0e, external = 0x01, undefined = 0x0;
        if (type & debug != 0) continue;
        if (type & typeMask != undefined || type & external == 0) continue;
        symbols.add(_cString(library, strings + u32(entry)));
      }
    }
    command += u32(command + 4);
  }
  return symbols;
}

String _cString(Uint8List bytes, int start, [int? end]) {
  end ??= bytes.length;
  var terminator = bytes.indexOf(0, start);
  if (terminator == -1 || terminator > end) terminator = end;
  return String.fromCharCodes(bytes, start, terminator);
}
