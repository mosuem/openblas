// Copyright (c) 2026, Moritz and openblas Dart package contributors.
// Licensed under the BSD 3-Clause License (see LICENSE).

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:isolate';

import 'package:path/path.dart' as p;

/// Sanitizer/preload environment variables stripped before spawning Python.
const Set<String> sanitizerEnvironmentVariables = <String>{
  'LD_PRELOAD',
  'ASAN_OPTIONS',
  'LSAN_OPTIONS',
  'DYLD_INSERT_LIBRARIES',
};

/// Returns a copy of [base] (or [Platform.environment]) with sanitizer and
/// dynamic-linker preload variables removed so Python/NumPy/SciPy can execute
/// cleanly even when `dart test` runs under ASan/LSan.
Map<String, String> sanitizedOracleEnvironment([Map<String, String>? base]) {
  final env = Map<String, String>.of(base ?? Platform.environment);
  for (final key in sanitizerEnvironmentVariables) {
    env.remove(key);
  }
  return env;
}

/// Resolves the Python executable containing NumPy and SciPy.
///
/// Resolution order:
/// 1. `ORACLE_PYTHON` environment variable (must exist if set).
/// 2. `.venv/bin/python3` found by walking up from the resolved
///    `package:openblas_lapacke/ffi.dart` package URI (safe under `dart test`, where
///    `Platform.script` is a `data:` URI).
/// 3. `.venv/bin/python3` found by walking up from [Directory.current].
String resolveOraclePython() {
  final fromEnv = Platform.environment['ORACLE_PYTHON']?.trim();
  if (fromEnv != null && fromEnv.isNotEmpty) {
    if (!File(fromEnv).existsSync()) {
      throw StateError(
        'ORACLE_PYTHON is set to "$fromEnv", but that file does not exist.',
      );
    }
    return fromEnv;
  }

  final packageUri = Isolate.resolvePackageUriSync(
    Uri.parse('package:openblas_lapacke/ffi.dart'),
  );
  if (packageUri != null && packageUri.scheme == 'file') {
    final found = _searchUpwardsForVenvPython(
      File.fromUri(packageUri).parent,
      maxLevels: 6,
    );
    if (found != null) {
      return found;
    }
  }

  final foundFromCwd = _searchUpwardsForVenvPython(
    Directory.current,
    maxLevels: 6,
  );
  if (foundFromCwd != null) {
    return foundFromCwd;
  }

  throw StateError(
    'Unable to locate Python oracle (.venv/bin/python3). '
    'Run `source ../../tools/env.sh` or set ORACLE_PYTHON.',
  );
}

String? _searchUpwardsForVenvPython(Directory start, {required int maxLevels}) {
  var current = start.absolute;
  for (var depth = 0; depth <= maxLevels; depth++) {
    final candidate = File(p.join(current.path, '.venv', 'bin', 'python3'));
    if (candidate.existsSync()) {
      return candidate.path;
    }
    final parent = current.parent;
    if (parent.path == current.path) {
      break;
    }
    current = parent;
  }
  return null;
}

/// Thrown when executing a Python NumPy/SciPy differential oracle fails.
final class OracleException implements Exception {
  /// Process exit code, or `-1` for protocol/runtime errors inside a session.
  final int exitCode;

  /// Captured standard output (if any).
  final String stdout;

  /// Captured standard error or traceback (if any).
  final String stderr;

  /// Concise error description.
  final String message;

  /// Creates an [OracleException].
  const OracleException({
    required this.exitCode,
    required this.message,
    this.stdout = '',
    this.stderr = '',
  });

  @override
  String toString() {
    final buffer = StringBuffer(
      'OracleException(exitCode: $exitCode, message: $message',
    );
    if (stderr.isNotEmpty) {
      buffer.write(', stderr: $stderr');
    }
    if (stdout.isNotEmpty) {
      buffer.write(', stdout: $stdout');
    }
    buffer.write(')');
    return buffer.toString();
  }
}

const String _oneShotRunnerScript = r'''
import contextlib
import json
import sys
import numpy as np
import scipy.linalg as sla

_protocol_out = sys.stdout
request = json.load(sys.stdin)
namespace = {'payload': request['payload'], 'np': np, 'sla': sla}
with contextlib.redirect_stdout(sys.stderr):
    exec(request['body'], namespace)
if 'result' not in namespace:
    raise RuntimeError('Oracle snippet must assign a `result` dictionary.')
_protocol_out.write(json.dumps(namespace['result'], allow_nan=False))
_protocol_out.flush()
''';

/// Runs a one-shot Python differential oracle snippet using NumPy/SciPy.
///
/// The [pythonBody] executes with `payload` (decoded from [payload]), `np`
/// (`numpy`), and `sla` (`scipy.linalg`) in scope, and must assign a
/// JSON-serializable `dict` to `result`.
Future<Map<String, Object?>> runOracleJson(
  String pythonBody,
  Map<String, Object?> payload, {
  String? pythonExecutable,
}) async {
  final executable = pythonExecutable ?? resolveOraclePython();
  final process = await Process.start(
    executable,
    <String>['-c', _oneShotRunnerScript],
    environment: sanitizedOracleEnvironment(),
    includeParentEnvironment: false,
  );

  final requestJson = jsonEncode(<String, Object?>{
    'body': pythonBody,
    'payload': payload,
  });

  final stdoutFuture = utf8.decoder.bind(process.stdout).join();
  final stderrFuture = utf8.decoder.bind(process.stderr).join();

  try {
    process.stdin.write(requestJson);
    await process.stdin.close();
  } on IOException {
    // Process may exit early (e.g. broken pipe); surface exit code & stderr below.
  }

  final outputs = await Future.wait<String>(<Future<String>>[
    stdoutFuture,
    stderrFuture,
  ]);
  final code = await process.exitCode;
  final outText = outputs[0];
  final errText = outputs[1];

  if (code != 0) {
    throw OracleException(
      exitCode: code,
      message: 'Python oracle process exited with status $code.',
      stdout: outText,
      stderr: errText,
    );
  }

  final Object? decoded;
  try {
    decoded = jsonDecode(outText);
  } on FormatException catch (e) {
    throw OracleException(
      exitCode: 0,
      message: 'Invalid JSON output from Python oracle: ${e.message}',
      stdout: outText,
      stderr: errText,
    );
  }
  if (decoded is! Map<String, Object?>) {
    throw OracleException(
      exitCode: 0,
      message:
          'Expected JSON object from Python oracle, got ${decoded.runtimeType}.',
      stdout: outText,
      stderr: errText,
    );
  }
  return decoded;
}

const String _sessionRunnerScript = r'''
import contextlib
import json
import sys
import traceback
import numpy as np
import scipy.linalg as sla

_protocol_out = sys.stdout

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    try:
        request = json.loads(line)
        namespace = {'payload': request['payload'], 'np': np, 'sla': sla}
        with contextlib.redirect_stdout(sys.stderr):
            exec(request['body'], namespace)
        if 'result' not in namespace:
            raise RuntimeError('Oracle snippet must assign a `result` dictionary.')
        response = {'ok': True, 'result': namespace['result']}
        encoded = json.dumps(response, allow_nan=False)
    except Exception as exc:
        err_response = {
            'ok': False,
            'error': f'{type(exc).__name__}: {exc}',
            'traceback': traceback.format_exc(),
        }
        encoded = json.dumps(err_response, allow_nan=False)
    _protocol_out.write(encoded + '\n')
    _protocol_out.flush()
''';

/// Persistent JSON-lines NumPy/SciPy oracle worker process.
///
/// Eliminates repeated Python/NumPy/SciPy startup overhead across large
/// differential test suites while keeping sanitizer preload variables stripped.
final class OracleSession {
  final Process _process;
  final StreamIterator<String> _lines;
  final StringBuffer _stderrBuffer;
  final Future<void> _stderrDone;
  Future<void> _queue = Future<void>.value();
  bool _closed = false;
  bool _poisoned = false;

  OracleSession._(
    this._process,
    this._lines,
    this._stderrBuffer,
    this._stderrDone,
  );

  /// Starts a persistent Python oracle process with `numpy` and `scipy.linalg`
  /// pre-imported.
  static Future<OracleSession> start({String? pythonExecutable}) async {
    final executable = pythonExecutable ?? resolveOraclePython();
    final process = await Process.start(
      executable,
      <String>['-u', '-c', _sessionRunnerScript],
      environment: sanitizedOracleEnvironment(),
      includeParentEnvironment: false,
    );
    final lines = StreamIterator<String>(
      process.stdout.transform(utf8.decoder).transform(const LineSplitter()),
    );
    final stderrBuffer = StringBuffer();
    final stderrDone = process.stderr
        .transform(utf8.decoder)
        .forEach(stderrBuffer.write);
    return OracleSession._(process, lines, stderrBuffer, stderrDone);
  }

  /// Evaluates [pythonBody] with `payload`, `np`, and `sla` in scope and
  /// returns the assigned `result` dictionary.
  Future<Map<String, Object?>> run(
    String pythonBody,
    Map<String, Object?> payload,
  ) {
    final completer = Completer<Map<String, Object?>>();
    _queue = _queue.then((_) async {
      try {
        final result = await _runSerialized(pythonBody, payload);
        completer.complete(result);
      } catch (error, stackTrace) {
        completer.completeError(error, stackTrace);
      }
    });
    return completer.future;
  }

  Future<Map<String, Object?>> _runSerialized(
    String pythonBody,
    Map<String, Object?> payload,
  ) async {
    if (_closed) {
      throw StateError('OracleSession has already been closed.');
    }
    if (_poisoned) {
      throw StateError('OracleSession is poisoned after a protocol error.');
    }

    final encoded = jsonEncode(<String, Object?>{
      'body': pythonBody,
      'payload': payload,
    });
    try {
      _process.stdin.writeln(encoded);
      await _process.stdin.flush();
    } on IOException catch (e) {
      _poisoned = true;
      final code = await _process.exitCode;
      await _stderrDone;
      throw OracleException(
        exitCode: code,
        message: 'Failed writing to OracleSession stdin: $e',
        stderr: _stderrBuffer.toString(),
      );
    }

    if (!await _lines.moveNext()) {
      _poisoned = true;
      final code = await _process.exitCode;
      await _stderrDone;
      throw OracleException(
        exitCode: code,
        message: 'OracleSession terminated unexpectedly.',
        stderr: _stderrBuffer.toString(),
      );
    }

    final rawLine = _lines.current;
    final Object? decoded;
    try {
      decoded = jsonDecode(rawLine);
    } on FormatException catch (e) {
      _poisoned = true;
      throw OracleException(
        exitCode: -1,
        message: 'Invalid JSON response from OracleSession: ${e.message}',
        stdout: rawLine,
        stderr: _stderrBuffer.toString(),
      );
    }
    if (decoded is! Map<String, Object?>) {
      _poisoned = true;
      throw OracleException(
        exitCode: -1,
        message: 'Invalid JSON response object from OracleSession.',
        stdout: rawLine,
        stderr: _stderrBuffer.toString(),
      );
    }

    if (decoded['ok'] != true) {
      throw OracleException(
        exitCode: -1,
        message:
            decoded['error']?.toString() ?? 'OracleSession snippet failed.',
        stderr: decoded['traceback']?.toString() ?? '',
      );
    }

    final result = decoded['result'];
    if (result is! Map<String, Object?>) {
      _poisoned = true;
      throw OracleException(
        exitCode: -1,
        message:
            'Expected JSON object `result` from OracleSession, '
            'got ${result.runtimeType}.',
        stdout: rawLine,
        stderr: _stderrBuffer.toString(),
      );
    }
    return result;
  }

  /// Gracefully shuts down the persistent Python oracle process.
  Future<void> close() async {
    if (_closed) {
      return;
    }
    _closed = true;
    await _queue.catchError((_) {});
    try {
      await _process.stdin.close();
    } catch (_) {
      // Process may already have exited.
    }
    await _lines.cancel();
    await _process.exitCode.timeout(
      const Duration(seconds: 5),
      onTimeout: () {
        _process.kill();
        return _process.exitCode;
      },
    );
    await _stderrDone;
  }
}
