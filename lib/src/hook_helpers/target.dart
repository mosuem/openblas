// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'package:code_assets/code_assets.dart';

/// Relative asset name for CBLAS and OpenBLAS thread-control bindings.
const String cblasAssetName = 'src/bindings/cblas_bindings.g.dart';

/// Relative asset name for LAPACKE bindings.
const String lapackeAssetName = 'src/bindings/lapacke_bindings.g.dart';

/// Supported native build/distribution target for `package:openblas_lapacke`.
final class OpenBlasTarget {
  /// Stable release target identifier (e.g. `linux-x64`, `ios-arm64-sim`).
  final String targetKey;

  /// Target operating system.
  final OS os;

  /// Target CPU architecture.
  final Architecture architecture;

  /// Target iOS SDK when [os] is [OS.iOS], otherwise `null`.
  final IOSSdk? iosSdk;

  /// Pinned GitHub Release artifact filename for CBLAS/OpenBLAS.
  final String cblasArtifactName;

  /// Pinned GitHub Release artifact filename for LAPACKE.
  final String lapackeArtifactName;

  /// Default dynamic library name/SONAME used in `system` build mode for CBLAS.
  final String defaultSystemCblasLibrary;

  /// Default dynamic library name/SONAME used in `system` build mode for
  /// LAPACKE.
  final String defaultSystemLapackeLibrary;

  const OpenBlasTarget._({
    required this.targetKey,
    required this.os,
    required this.architecture,
    required this.cblasArtifactName,
    required this.lapackeArtifactName,
    required this.defaultSystemCblasLibrary,
    required this.defaultSystemLapackeLibrary,
    this.iosSdk,
  });

  /// Canonical OS-native dynamic library filename for CBLAS/OpenBLAS.
  String get cblasCanonicalName => os.dylibFileName('openblas');

  /// Canonical OS-native dynamic library filename for LAPACKE.
  String get lapackeCanonicalName => os.dylibFileName('lapacke');

  /// Linux x86_64 target.
  static const OpenBlasTarget linuxX64 = OpenBlasTarget._(
    targetKey: 'linux-x64',
    os: OS.linux,
    architecture: Architecture.x64,
    cblasArtifactName: 'libopenblas-linux-x64.so',
    lapackeArtifactName: 'liblapacke-linux-x64.so',
    defaultSystemCblasLibrary: 'libopenblas.so.0',
    defaultSystemLapackeLibrary: 'liblapacke.so.3',
  );

  /// Linux AArch64 target.
  static const OpenBlasTarget linuxArm64 = OpenBlasTarget._(
    targetKey: 'linux-arm64',
    os: OS.linux,
    architecture: Architecture.arm64,
    cblasArtifactName: 'libopenblas-linux-arm64.so',
    lapackeArtifactName: 'liblapacke-linux-arm64.so',
    defaultSystemCblasLibrary: 'libopenblas.so.0',
    defaultSystemLapackeLibrary: 'liblapacke.so.3',
  );

  /// macOS Apple Silicon (ARM64) target.
  static const OpenBlasTarget macosArm64 = OpenBlasTarget._(
    targetKey: 'macos-arm64',
    os: OS.macOS,
    architecture: Architecture.arm64,
    cblasArtifactName: 'libopenblas-macos-arm64.dylib',
    lapackeArtifactName: 'liblapacke-macos-arm64.dylib',
    defaultSystemCblasLibrary: 'libopenblas.dylib',
    defaultSystemLapackeLibrary: 'libopenblas.dylib',
  );

  /// macOS Intel (x64) target.
  static const OpenBlasTarget macosX64 = OpenBlasTarget._(
    targetKey: 'macos-x64',
    os: OS.macOS,
    architecture: Architecture.x64,
    cblasArtifactName: 'libopenblas-macos-x64.dylib',
    lapackeArtifactName: 'liblapacke-macos-x64.dylib',
    defaultSystemCblasLibrary: 'libopenblas.dylib',
    defaultSystemLapackeLibrary: 'libopenblas.dylib',
  );

  /// Windows x64 target.
  static const OpenBlasTarget windowsX64 = OpenBlasTarget._(
    targetKey: 'windows-x64',
    os: OS.windows,
    architecture: Architecture.x64,
    cblasArtifactName: 'openblas-windows-x64.dll',
    lapackeArtifactName: 'lapacke-windows-x64.dll',
    defaultSystemCblasLibrary: 'openblas.dll',
    defaultSystemLapackeLibrary: 'lapacke.dll',
  );

  /// Windows ARM64 target.
  static const OpenBlasTarget windowsArm64 = OpenBlasTarget._(
    targetKey: 'windows-arm64',
    os: OS.windows,
    architecture: Architecture.arm64,
    cblasArtifactName: 'openblas-windows-arm64.dll',
    lapackeArtifactName: 'lapacke-windows-arm64.dll',
    defaultSystemCblasLibrary: 'openblas.dll',
    defaultSystemLapackeLibrary: 'lapacke.dll',
  );

  /// Android ARM64 target.
  static const OpenBlasTarget androidArm64 = OpenBlasTarget._(
    targetKey: 'android-arm64',
    os: OS.android,
    architecture: Architecture.arm64,
    cblasArtifactName: 'libopenblas-android-arm64.so',
    lapackeArtifactName: 'liblapacke-android-arm64.so',
    defaultSystemCblasLibrary: 'libopenblas.so',
    defaultSystemLapackeLibrary: 'liblapacke.so',
  );

  /// Android x64 target.
  static const OpenBlasTarget androidX64 = OpenBlasTarget._(
    targetKey: 'android-x64',
    os: OS.android,
    architecture: Architecture.x64,
    cblasArtifactName: 'libopenblas-android-x64.so',
    lapackeArtifactName: 'liblapacke-android-x64.so',
    defaultSystemCblasLibrary: 'libopenblas.so',
    defaultSystemLapackeLibrary: 'liblapacke.so',
  );

  /// iOS device ARM64 target.
  static const OpenBlasTarget iosArm64 = OpenBlasTarget._(
    targetKey: 'ios-arm64',
    os: OS.iOS,
    architecture: Architecture.arm64,
    iosSdk: IOSSdk.iPhoneOS,
    cblasArtifactName: 'libopenblas-ios-arm64.dylib',
    lapackeArtifactName: 'liblapacke-ios-arm64.dylib',
    defaultSystemCblasLibrary: 'libopenblas.dylib',
    defaultSystemLapackeLibrary: 'liblapacke.dylib',
  );

  /// iOS Simulator ARM64 target.
  static const OpenBlasTarget iosArm64Sim = OpenBlasTarget._(
    targetKey: 'ios-arm64-sim',
    os: OS.iOS,
    architecture: Architecture.arm64,
    iosSdk: IOSSdk.iPhoneSimulator,
    cblasArtifactName: 'libopenblas-ios-arm64-sim.dylib',
    lapackeArtifactName: 'liblapacke-ios-arm64-sim.dylib',
    defaultSystemCblasLibrary: 'libopenblas.dylib',
    defaultSystemLapackeLibrary: 'liblapacke.dylib',
  );

  /// iOS Simulator x64 target.
  static const OpenBlasTarget iosX64Sim = OpenBlasTarget._(
    targetKey: 'ios-x64-sim',
    os: OS.iOS,
    architecture: Architecture.x64,
    iosSdk: IOSSdk.iPhoneSimulator,
    cblasArtifactName: 'libopenblas-ios-x64-sim.dylib',
    lapackeArtifactName: 'liblapacke-ios-x64-sim.dylib',
    defaultSystemCblasLibrary: 'libopenblas.dylib',
    defaultSystemLapackeLibrary: 'liblapacke.dylib',
  );

  /// All 11 supported targets in canonical manifest order.
  static const List<OpenBlasTarget> allTargets = <OpenBlasTarget>[
    linuxX64,
    linuxArm64,
    macosArm64,
    macosX64,
    windowsX64,
    windowsArm64,
    androidArm64,
    androidX64,
    iosArm64,
    iosArm64Sim,
    iosX64Sim,
  ];

  /// All 22 dynamic library release artifact filenames in canonical manifest
  /// order.
  static List<String> get allArtifactNames =>
      List<String>.unmodifiable(<String>[
        for (final target in allTargets) ...<String>[
          target.cblasArtifactName,
          target.lapackeArtifactName,
        ],
      ]);

  /// All 18 static library release artifact filenames in canonical manifest
  /// order.
  static List<String> get allStaticArtifactNames =>
      List<String>.unmodifiable(<String>[
        for (final target in allTargets)
          if (target.hasStaticArtifacts) ...<String>[
            target.cblasStaticArtifactName!,
            target.lapackeStaticArtifactName!,
          ],
      ]);

  /// All 40 release artifact filenames (dynamic and static libraries) in
  /// canonical manifest order.
  static List<String> get allReleaseArtifactNames =>
      List<String>.unmodifiable(<String>[
        for (final target in allTargets) ...<String>[
          target.cblasArtifactName,
          target.lapackeArtifactName,
          if (target.hasStaticArtifacts) ...<String>[
            target.cblasStaticArtifactName!,
            target.lapackeStaticArtifactName!,
          ],
        ],
      ]);

  /// Whether releases contain static libraries for this target, which the
  /// link hook links into tree-shaken dynamic libraries.
  ///
  /// Windows is built with MinGW, whose static libraries the MSVC linker used
  /// by the link hook can't consume, so it always uses the dynamic libraries.
  bool get hasStaticArtifacts => os != OS.windows;

  /// Release artifact filename of the static CBLAS/OpenBLAS library, or `null`
  /// if there is none for this target (see [hasStaticArtifacts]).
  String? get cblasStaticArtifactName =>
      hasStaticArtifacts ? 'libopenblas-$targetKey.a' : null;

  /// Release artifact filename of the static LAPACKE library, or `null` if
  /// there is none for this target (see [hasStaticArtifacts]).
  String? get lapackeStaticArtifactName =>
      hasStaticArtifacts ? 'liblapacke-$targetKey.a' : null;

  /// Canonical OS-native static library filename for CBLAS/OpenBLAS.
  String get cblasStaticCanonicalName => os.staticlibFileName('openblas');

  /// Canonical OS-native static library filename for LAPACKE.
  String get lapackeStaticCanonicalName => os.staticlibFileName('lapacke');

  /// Resolves the target descriptor for the requested [CodeConfig].
  ///
  /// Throws [UnsupportedError] for unsupported OS/architecture/SDK tuples.
  factory OpenBlasTarget.fromCodeConfig(CodeConfig code) {
    final os = code.targetOS;
    final arch = code.targetArchitecture;

    if (os == OS.iOS) {
      final sdk = code.iOS.targetSdk;
      return switch ((arch, sdk)) {
        (Architecture.arm64, IOSSdk.iPhoneOS) => iosArm64,
        (Architecture.arm64, IOSSdk.iPhoneSimulator) => iosArm64Sim,
        (Architecture.x64, IOSSdk.iPhoneSimulator) => iosX64Sim,
        _ => throw UnsupportedError(
          'Unsupported iOS target: architecture=${arch.name}, '
          'sdk=${sdk.type}. Supported iOS targets are: '
          'ios-arm64 (iphoneos), ios-arm64-sim (iphonesimulator), '
          'and ios-x64-sim (iphonesimulator).',
        ),
      };
    }

    return switch ((os, arch)) {
      (OS.linux, Architecture.x64) => linuxX64,
      (OS.linux, Architecture.arm64) => linuxArm64,
      (OS.macOS, Architecture.arm64) => macosArm64,
      (OS.macOS, Architecture.x64) => macosX64,
      (OS.windows, Architecture.x64) => windowsX64,
      (OS.windows, Architecture.arm64) => windowsArm64,
      (OS.android, Architecture.arm64) => androidArm64,
      (OS.android, Architecture.x64) => androidX64,
      _ => throw UnsupportedError(
        'Unsupported OpenBLAS target: os=${os.name}, '
        'architecture=${arch.name}. Supported targets: '
        '${allTargets.map((t) => t.targetKey).join(', ')}.',
      ),
    };
  }

  @override
  String toString() => 'OpenBlasTarget($targetKey)';
}
