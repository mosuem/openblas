import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:openblas_lapacke/openblas_lapacke.dart';
import 'package:path/path.dart' as p;

/// Exception thrown when the Python NumPy/SciPy differential oracle fails
/// or returns an error payload.
class OracleException implements Exception {
  final int exitCode;
  final String stderr;
  final String stdout;
  final String message;

  const OracleException(
    this.message, {
    required this.exitCode,
    this.stderr = '',
    this.stdout = '',
  });

  @override
  String toString() {
    final preview = stdout.length <= 500
        ? stdout
        : '${stdout.substring(0, 500)}... [truncated ${stdout.length - 500} chars]';
    return 'OracleException(exitCode=$exitCode): $message\n'
        'stderr: $stderr\n'
        'stdout: $preview';
  }
}

/// Subprocess JSON IPC client for `tool/oracle/oracle.py`.
class OracleClient {
  final String pythonExecutable;
  final String oracleScriptPath;

  OracleClient({String? pythonExecutable, String? oracleScriptPath})
    : pythonExecutable = pythonExecutable ?? resolvePythonExecutable(),
      oracleScriptPath = oracleScriptPath ?? resolveOracleScript();

  /// Resolves the Python interpreter: `ORACLE_PYTHON` if set, otherwise
  /// `python3` from `PATH`. It must provide `numpy` and `scipy`.
  static String resolvePythonExecutable() {
    final envPython = Platform.environment['ORACLE_PYTHON'];
    if (envPython != null && envPython.trim().isNotEmpty) {
      return envPython.trim();
    }
    return 'python3';
  }

  /// Resolves the reference oracle script: `ORACLE_SCRIPT` if set, otherwise
  /// `tool/oracle/oracle.py` under the package root (`Directory.current`).
  ///
  /// Throws [StateError] listing all probed paths if none exist.
  static String resolveOracleScript() {
    final probed = <String>[];
    final envScript = Platform.environment['ORACLE_SCRIPT'];
    if (envScript != null && envScript.trim().isNotEmpty) {
      final path = envScript.trim();
      probed.add('ORACLE_SCRIPT=$path');
      if (File(path).existsSync()) {
        return path;
      }
    }
    final packageCandidate = p.join(
      Directory.current.path,
      'tool',
      'oracle',
      'oracle.py',
    );
    probed.add(packageCandidate);
    if (File(packageCandidate).existsSync()) {
      return packageCandidate;
    }
    throw StateError(
      'Unable to locate oracle.py (run `dart test` from the package root). '
      'Probed paths: ${probed.join(', ')}',
    );
  }

  Future<Object?> _invoke(Object payload) async {
    final proc = await Process.start(pythonExecutable, [oracleScriptPath]);
    final stdoutFuture = proc.stdout.transform(utf8.decoder).join();
    final stderrFuture = proc.stderr.transform(utf8.decoder).join();
    proc.stdin.write(jsonEncode(payload));
    await proc.stdin.flush();
    await proc.stdin.close();
    final outputs = await Future.wait<String>([stdoutFuture, stderrFuture]);
    final exitCode = await proc.exitCode;
    final stdoutStr = outputs[0];
    final stderrStr = outputs[1];
    if (exitCode != 0) {
      throw OracleException(
        'Oracle process failed with non-zero exit code',
        exitCode: exitCode,
        stderr: stderrStr,
        stdout: stdoutStr,
      );
    }
    try {
      return jsonDecode(stdoutStr);
    } on FormatException catch (e) {
      throw OracleException(
        'Oracle returned invalid JSON: ${e.message}',
        exitCode: exitCode,
        stderr: stderrStr,
        stdout: stdoutStr,
      );
    }
  }

  /// Single-request mode: sends [request] JSON on stdin, expects single JSON object.
  Future<Map<String, Object?>> call(Map<String, Object?> request) async {
    final decoded = await _invoke(request);
    if (decoded is! Map) {
      throw OracleException(
        'Expected JSON object response from oracle, got ${decoded.runtimeType}',
        exitCode: 0,
        stdout: decoded.toString(),
      );
    }
    final map = decoded.cast<String, Object?>();
    if (map.containsKey('error') && map['error'] != null) {
      throw OracleException(
        'Oracle returned error: ${map['error']}',
        exitCode: 0,
        stdout: jsonEncode(map),
      );
    }
    return map;
  }

  /// Batch mode: sends `{'batch': requests}` in one Python invocation.
  Future<List<Map<String, Object?>>> callBatch(
    List<Map<String, Object?>> requests,
  ) async {
    if (requests.isEmpty) {
      return const [];
    }
    final decoded = await _invoke({'batch': requests});
    if (decoded is! Map) {
      throw OracleException(
        'Expected JSON object with "results" from oracle batch',
        exitCode: 0,
        stdout: decoded.toString(),
      );
    }
    final map = decoded.cast<String, Object?>();
    if (map.containsKey('error') && map['error'] != null) {
      throw OracleException(
        'Oracle batch returned error: ${map['error']}',
        exitCode: 0,
        stdout: jsonEncode(map),
      );
    }
    final rawResults = map['results'];
    if (rawResults is! List) {
      throw OracleException(
        'Oracle batch response missing "results" list',
        exitCode: 0,
        stdout: jsonEncode(map),
      );
    }
    if (rawResults.length != requests.length) {
      throw OracleException(
        'Oracle batch length mismatch: expected ${requests.length}, '
        'got ${rawResults.length}',
        exitCode: 0,
        stdout: jsonEncode(map),
      );
    }
    final results = <Map<String, Object?>>[];
    for (var i = 0; i < rawResults.length; i++) {
      final item = rawResults[i];
      if (item is! Map) {
        throw OracleException(
          'Oracle batch item $i is not a JSON object: ${item.runtimeType}',
          exitCode: 0,
          stdout: item.toString(),
        );
      }
      final typed = item.cast<String, Object?>();
      if (typed.containsKey('error') && typed['error'] != null) {
        throw OracleException(
          'Oracle batch item $i failed: ${typed['error']}',
          exitCode: 0,
          stdout: jsonEncode(typed),
        );
      }
      results.add(typed);
    }
    return results;
  }

  /// Creates an [OracleBatch] builder to amortize Python startup across tests.
  OracleBatch batch() => OracleBatch(this);
}

/// Collects multiple oracle requests and executes them in a single Python spawn.
class OracleBatch {
  final OracleClient _client;
  final List<Map<String, Object?>> _requests = [];
  final Map<String, int> _keyToIndex = {};

  OracleBatch(this._client);

  /// Appends [request] under optional unique [key] and returns its 0-based index.
  int add(Map<String, Object?> request, {String? key}) {
    final index = _requests.length;
    if (key != null) {
      if (_keyToIndex.containsKey(key)) {
        throw ArgumentError.value(key, 'key', 'Duplicate oracle batch key');
      }
      _keyToIndex[key] = index;
    }
    _requests.add(request);
    return index;
  }

  /// Runs all queued requests in a single subprocess invocation.
  Future<OracleBatchResult> run() async {
    final results = await _client.callBatch(_requests);
    return OracleBatchResult._(
      results,
      Map<String, int>.unmodifiable(_keyToIndex),
    );
  }
}

/// Indexed and keyed accessor for batched oracle outputs.
class OracleBatchResult {
  final List<Map<String, Object?>> _results;
  final Map<String, int> _keyToIndex;

  OracleBatchResult._(this._results, this._keyToIndex);

  Map<String, Object?> operator [](int index) => _results[index];

  Map<String, Object?> byKey(String key) {
    final index = _keyToIndex[key];
    if (index == null) {
      throw ArgumentError.value(key, 'key', 'Unknown oracle batch key');
    }
    return _results[index];
  }
}

/// Extracts a double field from an oracle response.
double oracleDouble(Map<String, Object?> resp, String key) {
  final value = resp[key];
  if (value is! num) {
    throw StateError(
      'Expected numeric oracle field "$key", got ${value.runtimeType}: $value',
    );
  }
  return value.toDouble();
}

/// Extracts an integer field from an oracle response.
int oracleInt(Map<String, Object?> resp, String key) {
  final value = resp[key];
  if (value is! num) {
    throw StateError(
      'Expected integer oracle field "$key", got ${value.runtimeType}: $value',
    );
  }
  return value.toInt();
}

/// Extracts a flat numeric list from an oracle response as [Float64List].
Float64List oracleFloat64List(Map<String, Object?> resp, String key) {
  final value = resp[key];
  if (value is! List) {
    throw StateError(
      'Expected list oracle field "$key", got ${value.runtimeType}: $value',
    );
  }
  final out = Float64List(value.length);
  for (var i = 0; i < value.length; i++) {
    out[i] = (value[i] as num).toDouble();
  }
  return out;
}

/// Extracts a flat numeric list from an oracle response as [Float32List].
Float32List oracleFloat32List(Map<String, Object?> resp, String key) {
  final value = resp[key];
  if (value is! List) {
    throw StateError(
      'Expected list oracle field "$key", got ${value.runtimeType}: $value',
    );
  }
  final out = Float32List(value.length);
  for (var i = 0; i < value.length; i++) {
    out[i] = (value[i] as num).toDouble();
  }
  return out;
}

/// Extracts a 2-element `[re, im]` complex scalar from an oracle response.
({double real, double imag}) oracleComplex(
  Map<String, Object?> resp,
  String key,
) {
  final value = resp[key];
  if (value is! List || value.length != 2) {
    throw StateError(
      'Expected 2-element complex oracle field "$key", got: $value',
    );
  }
  return (
    real: (value[0] as num).toDouble(),
    imag: (value[1] as num).toDouble(),
  );
}

/// Converts a [Float32List]/[Float64List] into a JSON-encodable `List<double>`,
/// asserting every element is finite.
List<double> toJsonDoubles(List<double> data) {
  final out = List<double>.filled(data.length, 0.0);
  for (var i = 0; i < data.length; i++) {
    final v = data[i];
    if (!v.isFinite) {
      throw ArgumentError(
        'Non-finite value $v at index $i cannot be sent to oracle',
      );
    }
    out[i] = v;
  }
  return out;
}

String oracleLayout(MatrixLayout layout) =>
    layout == MatrixLayout.rowMajor ? 'row' : 'col';

String oracleTrans(Transpose trans) => switch (trans) {
  Transpose.noTrans => 'N',
  Transpose.trans => 'T',
  Transpose.conjTrans => 'C',
};

String oracleUplo(Triangle triangle) => triangle == Triangle.upper ? 'U' : 'L';

String oracleSide(Side side) => side == Side.left ? 'L' : 'R';

String oracleDiag(Diagonal diag) => diag == Diagonal.nonUnit ? 'N' : 'U';
