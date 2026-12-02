#!/usr/bin/env python3
"""Differential numerical reference oracle for the conformance tests.

Computes reference outputs with NumPy (`numpy.linalg`) and SciPy
(`scipy.linalg`) for the 35 operations exercised by `test/conformance/`:
  - 10 BLAS Level 1 ops: dot, dotu, dotc, nrm2, asum, iamax, axpy, scal, copy, swap
  -  8 BLAS Level 2 ops: gemv, trmv, trsv, ger, geru, gerc, symv, hemv
  -  7 BLAS Level 3 ops: gemm, trmm, trsm, syrk, herk, symm, hemm
  - 10 LAPACK ops:       gesv, getrf, getri, potrf, potrs, qr, svd, eigh, eig, gelsd

CLI modes:
  - Stdin JSON (single request `{...}` or batch `{"batch": [...]}`) -> stdout JSON
  - `--input <path>` / `-i <path>`: read JSON request from file -> stdout JSON
  - `-h` / `--help`: print CLI help (does not require numpy/scipy)

Exit codes:
  0: Success
  1: JSON/payload/validation/math/LinAlgError/non-finite failure
  2: CLI argument error or missing/unreadable `--input` file
  3: Missing required scientific dependency (`numpy` or `scipy`)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any
import warnings

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_MISSING_DEP = 3

REAL_DTYPES = frozenset({"f32", "f64"})
COMPLEX_DTYPES = frozenset({"c64", "c128"})
ALL_DTYPES = REAL_DTYPES | COMPLEX_DTYPES
VALID_LAYOUTS = frozenset({"row", "col"})
VALID_TRANS = frozenset({"N", "T", "C"})
VALID_UPLO = frozenset({"U", "L"})
VALID_DIAG = frozenset({"N", "U"})
VALID_SIDE = frozenset({"L", "R"})
VALID_FFT_DIRECTIONS = frozenset({"forward", "backward"})
VALID_R2R_KINDS = frozenset({
    "dct1",
    "dct2",
    "dct3",
    "dct4",
    "dst1",
    "dst2",
    "dst3",
    "dst4",
    "r2hc",
    "hc2r",
    "dht",
})

_MISSING = object()
_DEPS: tuple[Any, Any, Any] | None = None


# ---------------------------------------------------------------------------
# Exceptions & Error Contract
# ---------------------------------------------------------------------------


class OracleError(Exception):
    """Structured error emitted as single-line JSON on stderr with empty stdout."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ORACLE_ERROR",
        exit_code: int = EXIT_ERROR,
        op: str | None = None,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.exit_code = exit_code
        self.op = op
        self.batch_index = batch_index

    def to_json_line(self) -> str:
        payload = {
            "error": self.message,
            "code": self.code,
            "op": self.op,
            "batch_index": self.batch_index,
        }
        return json.dumps(payload, allow_nan=False)


class OracleValidationError(OracleError):
    """Raised when request schema, dtype, dimension, or argument validation fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "VALIDATION_ERROR",
        op: str | None = None,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            exit_code=EXIT_ERROR,
            op=op,
            batch_index=batch_index,
        )


class OracleComputationError(OracleError):
    """Raised on mathematical, linear-algebra, or non-finite-output failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "COMPUTATION_ERROR",
        op: str | None = None,
        batch_index: int | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            exit_code=EXIT_ERROR,
            op=op,
            batch_index=batch_index,
        )


class OracleDependencyError(OracleError):
    """Raised when numpy or scipy is unavailable in the active Python runtime."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            code="MISSING_DEPENDENCY",
            exit_code=EXIT_MISSING_DEP,
        )


def _load_deps() -> tuple[Any, Any, Any]:
    """Lazily import numpy, scipy.linalg, and scipy.fft (cached singleton)."""
    global _DEPS
    if _DEPS is not None:
        return _DEPS
    try:
        import numpy as np  # type: ignore[import-not-found]
        import scipy.fft as scipy_fft  # type: ignore[import-not-found]
        import scipy.linalg as scipy_linalg  # type: ignore[import-not-found]
    except ImportError as exc:
        project_root = Path(__file__).resolve().parent.parent.parent
        venv_py = project_root / ".venv" / "bin" / "python3"
        raise OracleDependencyError(
            f"Required scientific package unavailable in interpreter "
            f"'{sys.executable}': {exc}. Source tools/env.sh or invoke with "
            f"ORACLE_PYTHON={venv_py}."
        ) from exc
    _DEPS = (np, scipy_linalg, scipy_fft)
    return _DEPS


# ---------------------------------------------------------------------------
# Strict Input Validators & Quantization / Serialization Helpers
# ---------------------------------------------------------------------------


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_real(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _require_key(req: dict[str, Any], key: str) -> Any:
    if key not in req:
        raise OracleValidationError(f"Missing required field '{key}'")
    return req[key]


def _require_int(
    req: dict[str, Any],
    key: str,
    *,
    min_value: int | None = None,
    nonzero: bool = False,
    default: Any = _MISSING,
) -> int:
    if key not in req or req[key] is None:
        if default is _MISSING:
            raise OracleValidationError(f"Missing required integer field '{key}'")
        val = default
    else:
        val = req[key]
    if not _is_strict_int(val):
        raise OracleValidationError(
            f"Field '{key}' must be an integer, got {type(val).__name__}: {val!r}"
        )
    if min_value is not None and val < min_value:
        raise OracleValidationError(
            f"Field '{key}' must be >= {min_value}, got {val}"
        )
    if nonzero and val == 0:
        raise OracleValidationError(f"Field '{key}' must be non-zero, got 0")
    return int(val)


def _optional_int(
    req: dict[str, Any],
    key: str,
    *,
    min_value: int | None = None,
    nonzero: bool = False,
) -> int | None:
    if key not in req or req[key] is None:
        return None
    return _require_int(req, key, min_value=min_value, nonzero=nonzero)


def _require_bool(req: dict[str, Any], key: str, *, default: Any = _MISSING) -> bool:
    if key not in req or req[key] is None:
        if default is _MISSING:
            raise OracleValidationError(f"Missing required boolean field '{key}'")
        return bool(default)
    val = req[key]
    if not isinstance(val, bool):
        raise OracleValidationError(
            f"Field '{key}' must be a boolean, got {type(val).__name__}: {val!r}"
        )
    return val


def _require_real(req: dict[str, Any], key: str, *, default: Any = _MISSING) -> float:
    if key not in req or req[key] is None:
        if default is _MISSING:
            raise OracleValidationError(f"Missing required numeric field '{key}'")
        val = default
    else:
        val = req[key]
    if not _is_finite_real(val):
        raise OracleValidationError(
            f"Field '{key}' must be a finite real number, got {val!r}"
        )
    return float(val)


def _require_enum(
    req: dict[str, Any],
    key: str,
    allowed: frozenset[str],
    *,
    default: Any = _MISSING,
) -> str:
    if key not in req or req[key] is None:
        if default is _MISSING:
            raise OracleValidationError(f"Missing required field '{key}'")
        val = default
    else:
        val = req[key]
    if not isinstance(val, str) or val not in allowed:
        raise OracleValidationError(
            f"Field '{key}' must be one of {sorted(allowed)}, got {val!r}"
        )
    return val


def _require_dtype(req: dict[str, Any], allowed: frozenset[str] = ALL_DTYPES) -> str:
    if "dtype" not in req or req["dtype"] is None:
        raise OracleValidationError(
            "Missing required field 'dtype'",
            code="INVALID_DTYPE",
        )
    val = req["dtype"]
    if not isinstance(val, str) or val not in allowed:
        raise OracleValidationError(
            f"Invalid dtype {val!r}; expected one of {sorted(allowed)}",
            code="INVALID_DTYPE",
        )
    return val


def _require_list(req: dict[str, Any], key: str) -> list[Any]:
    val = _require_key(req, key)
    if not isinstance(val, list):
        raise OracleValidationError(
            f"Field '{key}' must be a list, got {type(val).__name__}"
        )
    return val


def _require_shape(req: dict[str, Any], key: str = "shape") -> list[int]:
    raw = _require_list(req, key)
    if not raw:
        raise OracleValidationError(f"Field '{key}' must be a non-empty list of positive integers")
    out: list[int] = []
    for i, dim in enumerate(raw):
        if not _is_strict_int(dim) or dim < 1:
            raise OracleValidationError(
                f"Field '{key}[{i}]' must be an integer >= 1, got {dim!r}"
            )
        out.append(int(dim))
    return out


def _optional_embed(req: dict[str, Any], key: str, rank: int) -> list[int] | None:
    if key not in req or req[key] is None:
        return None
    raw = req[key]
    if not isinstance(raw, list) or len(raw) != rank:
        raise OracleValidationError(
            f"Field '{key}' must be a list of {rank} positive integers"
        )
    out: list[int] = []
    for i, dim in enumerate(raw):
        if not _is_strict_int(dim) or dim < 1:
            raise OracleValidationError(
                f"Field '{key}[{i}]' must be an integer >= 1, got {dim!r}"
            )
        out.append(int(dim))
    return out


def _is_complex_dtype(dtype: str) -> bool:
    return dtype in COMPLEX_DTYPES


def _quant_np_dtype(dtype: str, np: Any) -> Any:
    return {
        "f32": np.float32,
        "f64": np.float64,
        "c64": np.complex64,
        "c128": np.complex128,
    }[dtype]


def _work_np_dtype(dtype: str, np: Any) -> Any:
    return np.complex128 if _is_complex_dtype(dtype) else np.float64


def _clean_float(val: Any) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise OracleComputationError(
            f"Non-finite output value encountered: {f!r}",
            code="NON_FINITE_OUTPUT",
        )
    return 0.0 if f == 0.0 else f


def _to_flat_json(arr: Any, complex_out: bool, np: Any) -> list[float]:
    flat = np.asarray(arr).ravel()
    if complex_out:
        c = flat.astype(np.complex128)
        out: list[float] = []
        for z in c:
            out.append(_clean_float(z.real))
            out.append(_clean_float(z.imag))
        return out
    return [_clean_float(v) for v in flat.astype(np.float64)]


def _decode_1d(raw: Any, dtype: str, field_name: str, np: Any) -> Any:
    """Validate and quantize a flat JSON numeric list to target dtype, then upcast."""
    if not isinstance(raw, list):
        raise OracleValidationError(
            f"Field '{field_name}' must be a list of numbers, got {type(raw).__name__}"
        )
    for i, item in enumerate(raw):
        if not _is_finite_real(item):
            raise OracleValidationError(
                f"Field '{field_name}[{i}]' must be a finite real number, got "
                f"{type(item).__name__}: {item!r}"
            )
    qdt = _quant_np_dtype(dtype, np)
    wdt = _work_np_dtype(dtype, np)
    if _is_complex_dtype(dtype):
        if len(raw) % 2 != 0:
            raise OracleValidationError(
                f"Complex array '{field_name}' must have even length, got {len(raw)}"
            )
        if not raw:
            return np.empty(0, dtype=wdt)
        f_dt = np.float32 if dtype == "c64" else np.float64
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            re_im = np.asarray(raw, dtype=f_dt)
            if not bool(np.all(np.isfinite(re_im))):
                raise OracleValidationError(
                    f"Field '{field_name}' contains value(s) that overflow dtype={dtype!r}"
                )
            z = (re_im[0::2] + 1j * re_im[1::2]).astype(qdt)
        if not bool(np.all(np.isfinite(z))):
            raise OracleValidationError(
                f"Field '{field_name}' contains value(s) that overflow dtype={dtype!r}"
            )
        return z.astype(wdt)
    if not raw:
        return np.empty(0, dtype=wdt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        quantized = np.asarray(raw, dtype=qdt)
    if not bool(np.all(np.isfinite(quantized))):
        raise OracleValidationError(
            f"Field '{field_name}' contains value(s) that overflow dtype={dtype!r}"
        )
    return quantized.astype(wdt)


def _parse_scalar(
    req: dict[str, Any],
    key: str,
    dtype: str,
    np: Any,
    *,
    force_real: bool = False,
) -> float | complex:
    """Parse real float or complex [re, im] scalar, quantized to target dtype."""
    val = _require_key(req, key)
    if force_real or not _is_complex_dtype(dtype):
        if isinstance(val, (list, tuple)) or not _is_finite_real(val):
            raise OracleValidationError(
                f"Field '{key}' must be a finite real scalar for dtype={dtype!r}, "
                f"got {val!r}"
            )
        q_real = np.float32 if dtype in ("f32", "c64") else np.float64
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q_val = float(q_real(val))
        if not math.isfinite(q_val):
            raise OracleValidationError(
                f"Field '{key}' overflows dtype={dtype!r}: {val!r}"
            )
        return q_val
    f_dt = np.float32 if dtype == "c64" else np.float64
    if isinstance(val, list):
        if len(val) != 2 or not (_is_finite_real(val[0]) and _is_finite_real(val[1])):
            raise OracleValidationError(
                f"Complex scalar '{key}' must be [re, im] of finite numbers, got {val!r}"
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            re = float(f_dt(val[0]))
            im = float(f_dt(val[1]))
        if not (math.isfinite(re) and math.isfinite(im)):
            raise OracleValidationError(
                f"Complex scalar '{key}' overflows dtype={dtype!r}: {val!r}"
            )
    elif _is_finite_real(val):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            re = float(f_dt(val))
        if not math.isfinite(re):
            raise OracleValidationError(
                f"Complex scalar '{key}' overflows dtype={dtype!r}: {val!r}"
            )
        im = 0.0
    else:
        raise OracleValidationError(
            f"Complex scalar '{key}' must be a finite number or [re, im], got {val!r}"
        )
    return complex(re, im)


# ---------------------------------------------------------------------------
# Strided Vector & Matrix Layout Primitives
# ---------------------------------------------------------------------------


def _vector_indices(
    n: int,
    inc: int,
    buf_len: int,
    field_name: str,
    np: Any,
    *,
    allow_zero_inc: bool = False,
) -> Any:
    if n < 0:
        raise OracleValidationError(f"Vector length n must be >= 0, got {n}")
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if inc == 0:
        if not allow_zero_inc:
            raise OracleValidationError(
                f"Vector stride for '{field_name}' must be non-zero"
            )
        if buf_len < 1:
            raise OracleValidationError(
                f"Vector '{field_name}' must have at least 1 element when inc == 0"
            )
        return np.zeros(n, dtype=np.int64)
    need = 1 + (n - 1) * abs(inc)
    if buf_len < need:
        raise OracleValidationError(
            f"Vector '{field_name}' too short: need >= {need} elements "
            f"(n={n}, inc={inc}), got {buf_len}"
        )
    start = (-n + 1) * inc if inc < 0 else 0
    return start + np.arange(n, dtype=np.int64) * inc


def _extract_vector(
    req: dict[str, Any],
    key: str,
    dtype: str,
    n: int,
    inc: int,
    np: Any,
    *,
    allow_zero_inc: bool = False,
) -> tuple[Any, Any, Any]:
    raw = _require_list(req, key)
    buf = _decode_1d(raw, dtype, key, np)
    idx = _vector_indices(n, inc, len(buf), key, np, allow_zero_inc=allow_zero_inc)
    return buf, idx, buf[idx].copy()


def _writeback_vector(
    buf: Any,
    idx: Any,
    values: Any,
    dtype: str,
    np: Any,
) -> list[float]:
    out = buf.copy()
    if len(idx) > 0:
        out[idx] = values
    return _to_flat_json(out, _is_complex_dtype(dtype), np)


def _unpack_matrix(
    req: dict[str, Any],
    key: str,
    dtype: str,
    layout: str,
    rows: int,
    cols: int,
    ld: int | None,
    np: Any,
) -> tuple[Any, int, Any]:
    raw = _require_list(req, key)
    buf = _decode_1d(raw, dtype, key, np)
    wdt = _work_np_dtype(dtype, np)
    min_ld = cols if layout == "row" else rows
    eff_ld = min_ld if ld is None else ld
    if rows > 0 and cols > 0 and eff_ld < max(1, min_ld):
        raise OracleValidationError(
            f"Leading dimension for '{key}' ({eff_ld}) must be >= {max(1, min_ld)} "
            f"for layout={layout!r} and shape=({rows}, {cols})"
        )
    if ld is not None and ld < 0:
        raise OracleValidationError(
            f"Leading dimension for '{key}' must be >= 0, got {ld}"
        )
    if rows == 0 or cols == 0:
        return buf, eff_ld, np.empty((rows, cols), dtype=wdt)
    if layout == "row":
        need = (rows - 1) * eff_ld + cols
        if len(buf) < need:
            raise OracleValidationError(
                f"Row-major matrix '{key}' too short: need >= {need} elements "
                f"(shape=({rows},{cols}), ld={eff_ld}), got {len(buf)}"
            )
        mat = np.empty((rows, cols), dtype=wdt)
        for i in range(rows):
            mat[i, :] = buf[i * eff_ld : i * eff_ld + cols]
    else:
        need = (cols - 1) * eff_ld + rows
        if len(buf) < need:
            raise OracleValidationError(
                f"Col-major matrix '{key}' too short: need >= {need} elements "
                f"(shape=({rows},{cols}), ld={eff_ld}), got {len(buf)}"
            )
        mat = np.empty((rows, cols), dtype=wdt)
        for j in range(cols):
            mat[:, j] = buf[j * eff_ld : j * eff_ld + rows]
    return buf, eff_ld, mat


def _writeback_matrix(
    buf: Any,
    layout: str,
    eff_ld: int,
    mat: Any,
    dtype: str,
    np: Any,
) -> list[float]:
    out = buf.copy()
    rows, cols = mat.shape
    if rows > 0 and cols > 0:
        if layout == "row":
            for i in range(rows):
                out[i * eff_ld : i * eff_ld + cols] = mat[i, :]
        else:
            for j in range(cols):
                out[j * eff_ld : j * eff_ld + rows] = mat[:, j]
    return _to_flat_json(out, _is_complex_dtype(dtype), np)


def _pack_compact_matrix(mat: Any, layout: str, complex_out: bool, np: Any) -> list[float]:
    order = "C" if layout == "row" else "F"
    return _to_flat_json(np.ravel(mat, order=order), complex_out, np)


# ---------------------------------------------------------------------------
# Shared Linear Algebra Helpers
# ---------------------------------------------------------------------------


def _apply_op(mat: Any, trans: str) -> Any:
    if trans == "N":
        return mat
    if trans == "T":
        return mat.T
    if trans == "C":
        return mat.conj().T
    raise OracleValidationError(f"Invalid trans value: {trans!r}")


def _clean_triangular(mat: Any, uplo: str, diag: str, np: Any) -> Any:
    tri = np.triu(mat) if uplo == "U" else np.tril(mat)
    if diag == "U":
        tri = tri.copy()
        np.fill_diagonal(tri, 1.0)
    return tri


def _symmetrize(mat: Any, uplo: str, hermitian: bool, np: Any) -> Any:
    strict = np.triu(mat, 1) if uplo == "U" else np.tril(mat, -1)
    diag = np.real(np.diag(mat)) if hermitian else np.diag(mat)
    other = strict.conj().T if hermitian else strict.T
    return strict + other + np.diag(diag)


def _sort_eigvals(w: Any, tol: float, np: Any) -> Any:
    """Perturbation-stable deterministic sort of complex eigenvalues by (re, im)."""
    w = np.asarray(w, dtype=np.complex128)
    if len(w) <= 1:
        return w.copy()
    ws = w[np.argsort(w.real, kind="mergesort")]
    scale = max(1.0, float(np.max(np.abs(ws))))
    eff_tol = tol * scale
    clusters: list[Any] = []
    i = 0
    n = len(ws)
    while i < n:
        j = i + 1
        while j < n and abs(ws[j].real - ws[i].real) <= eff_tol:
            j += 1
        c = ws[i:j]
        clusters.append(c[np.lexsort((c.real, c.imag))])
        i = j
    return np.concatenate(clusters)


# ---------------------------------------------------------------------------
# BLAS Level 1 Operations (10)
# ---------------------------------------------------------------------------


def _op_dot(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, REAL_DTYPES)
    n = _require_int(req, "n", min_value=0)
    incx = _require_int(req, "incx", default=1)
    incy = _require_int(req, "incy", default=1)
    _, _, xv = _extract_vector(req, "x", dtype, n, incx, np)
    _, _, yv = _extract_vector(req, "y", dtype, n, incy, np)
    res = 0.0 if n == 0 else float(np.dot(xv, yv))
    return {"result": _clean_float(res)}


def _op_dotu(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, COMPLEX_DTYPES)
    n = _require_int(req, "n", min_value=0)
    incx = _require_int(req, "incx", default=1)
    incy = _require_int(req, "incy", default=1)
    _, _, xv = _extract_vector(req, "x", dtype, n, incx, np)
    _, _, yv = _extract_vector(req, "y", dtype, n, incy, np)
    z = 0.0j if n == 0 else complex(np.dot(xv, yv))
    return {"result": [_clean_float(z.real), _clean_float(z.imag)]}


def _op_dotc(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, COMPLEX_DTYPES)
    n = _require_int(req, "n", min_value=0)
    incx = _require_int(req, "incx", default=1)
    incy = _require_int(req, "incy", default=1)
    _, _, xv = _extract_vector(req, "x", dtype, n, incx, np)
    _, _, yv = _extract_vector(req, "y", dtype, n, incy, np)
    # np.vdot(xv, yv) == sum(conj(xv) * yv), matching CBLAS cblas_{c,z}dotc_sub.
    z = 0.0j if n == 0 else complex(np.vdot(xv, yv))
    return {"result": [_clean_float(z.real), _clean_float(z.imag)]}


def _op_nrm2(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    n = _require_int(req, "n", min_value=0)
    incx = _require_int(req, "incx", default=1)
    _, _, xv = _extract_vector(req, "x", dtype, n, incx, np, allow_zero_inc=True)
    res = 0.0 if n == 0 else float(np.linalg.norm(xv))
    return {"result": _clean_float(res)}


def _op_asum(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    n = _require_int(req, "n", min_value=0)
    incx = _require_int(req, "incx", default=1)
    raw_x = _require_list(req, "x")
    buf = _decode_1d(raw_x, dtype, "x", np)
    if n == 0 or incx <= 0:
        return {"result": 0.0}
    idx = _vector_indices(n, incx, len(buf), "x", np)
    xv = buf[idx]
    if _is_complex_dtype(dtype):
        res = float(np.sum(np.abs(xv.real) + np.abs(xv.imag)))
    else:
        res = float(np.sum(np.abs(xv)))
    return {"result": _clean_float(res)}


def _op_iamax(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    n = _require_int(req, "n", min_value=0)
    incx = _require_int(req, "incx", default=1)
    raw_x = _require_list(req, "x")
    buf = _decode_1d(raw_x, dtype, "x", np)
    if n == 0 or incx <= 0:
        return {"result": 0}
    idx = _vector_indices(n, incx, len(buf), "x", np)
    xv = buf[idx]
    if _is_complex_dtype(dtype):
        mag = np.abs(xv.real) + np.abs(xv.imag)
    else:
        mag = np.abs(xv)
    if not bool(np.all(np.isfinite(mag))):
        raise OracleComputationError(
            "Non-finite input encountered in iamax",
            code="NON_FINITE_OUTPUT",
        )
    return {"result": int(np.argmax(mag))}


def _op_axpy(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    n = _require_int(req, "n", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np)
    incx = _require_int(req, "incx", default=1)
    incy = _require_int(req, "incy", default=1)
    _, _, xv = _extract_vector(req, "x", dtype, n, incx, np)
    y_buf, idx_y, yv = _extract_vector(req, "y", dtype, n, incy, np)
    if n > 0 and alpha != 0:
        yv = yv + alpha * xv
    return {"y": _writeback_vector(y_buf, idx_y, yv, dtype, np)}


def _op_scal(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    n = _require_int(req, "n", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np)
    incx = _require_int(req, "incx", default=1)
    raw_x = _require_list(req, "x")
    x_buf = _decode_1d(raw_x, dtype, "x", np)
    if n == 0 or incx <= 0:
        return {"x": _to_flat_json(x_buf, _is_complex_dtype(dtype), np)}
    idx_x = _vector_indices(n, incx, len(x_buf), "x", np)
    xv = alpha * x_buf[idx_x]
    return {"x": _writeback_vector(x_buf, idx_x, xv, dtype, np)}


def _op_copy(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    n = _require_int(req, "n", min_value=0)
    incx = _require_int(req, "incx", default=1)
    incy = _require_int(req, "incy", default=1)
    _, _, xv = _extract_vector(req, "x", dtype, n, incx, np, allow_zero_inc=True)
    y_buf, idx_y, _ = _extract_vector(req, "y", dtype, n, incy, np)
    return {"y": _writeback_vector(y_buf, idx_y, xv, dtype, np)}


def _op_swap(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    n = _require_int(req, "n", min_value=0)
    incx = _require_int(req, "incx", default=1)
    incy = _require_int(req, "incy", default=1)
    x_buf, idx_x, xv = _extract_vector(req, "x", dtype, n, incx, np)
    y_buf, idx_y, yv = _extract_vector(req, "y", dtype, n, incy, np)
    return {
        "x": _writeback_vector(x_buf, idx_x, yv, dtype, np),
        "y": _writeback_vector(y_buf, idx_y, xv, dtype, np),
    }


# ---------------------------------------------------------------------------
# BLAS Level 2 Operations (8)
# ---------------------------------------------------------------------------


def _op_gemv(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    trans = _require_enum(req, "trans", VALID_TRANS)
    m = _require_int(req, "m", min_value=0)
    n = _require_int(req, "n", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np)
    beta = _parse_scalar(req, "beta", dtype, np)
    lda = _optional_int(req, "lda", min_value=0)
    incx = _require_int(req, "incx", default=1, nonzero=True)
    incy = _require_int(req, "incy", default=1, nonzero=True)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, m, n, lda, np)
    op_a = _apply_op(mat_a, trans)
    len_y, len_x = op_a.shape
    _, _, xv = _extract_vector(req, "x", dtype, len_x, incx, np)
    y_buf, idx_y, yv = _extract_vector(req, "y", dtype, len_y, incy, np)

    wdt = _work_np_dtype(dtype, np)
    if len_y > 0:
        base = np.zeros(len_y, dtype=wdt) if beta == 0 else beta * yv
        if alpha != 0 and len_x > 0:
            y_new = base + alpha * (op_a @ xv)
        else:
            y_new = base
    else:
        y_new = yv
    return {"y": _writeback_vector(y_buf, idx_y, y_new, dtype, np)}


def _op_trmv(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    trans = _require_enum(req, "trans", VALID_TRANS)
    diag = _require_enum(req, "diag", VALID_DIAG)
    n = _require_int(req, "n", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)
    incx = _require_int(req, "incx", default=1, nonzero=True)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, n, n, lda, np)
    x_buf, idx_x, xv = _extract_vector(req, "x", dtype, n, incx, np)
    if n > 0:
        tri = _clean_triangular(mat_a, uplo, diag, np)
        x_new = _apply_op(tri, trans) @ xv
    else:
        x_new = xv
    return {"x": _writeback_vector(x_buf, idx_x, x_new, dtype, np)}


def _op_trsv(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    trans = _require_enum(req, "trans", VALID_TRANS)
    diag = _require_enum(req, "diag", VALID_DIAG)
    n = _require_int(req, "n", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)
    incx = _require_int(req, "incx", default=1, nonzero=True)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, n, n, lda, np)
    x_buf, idx_x, xv = _extract_vector(req, "x", dtype, n, incx, np)
    if n > 0:
        tri = _clean_triangular(mat_a, uplo, diag, np)
        op_t = _apply_op(tri, trans)
        lower = (uplo == "L" and trans == "N") or (uplo == "U" and trans in ("T", "C"))
        x_new = scipy_linalg.solve_triangular(op_t, xv, lower=lower)
    else:
        x_new = xv
    return {"x": _writeback_vector(x_buf, idx_x, x_new, dtype, np)}


def _op_ger_common(req: dict[str, Any], *, allowed_dtypes: frozenset[str], conj_y: bool) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, allowed_dtypes)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    m = _require_int(req, "m", min_value=0)
    n = _require_int(req, "n", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np)
    incx = _require_int(req, "incx", default=1, nonzero=True)
    incy = _require_int(req, "incy", default=1, nonzero=True)
    lda = _optional_int(req, "lda", min_value=0)

    _, _, xv = _extract_vector(req, "x", dtype, m, incx, np)
    _, _, yv = _extract_vector(req, "y", dtype, n, incy, np)
    a_buf, eff_lda, mat_a = _unpack_matrix(req, "a", dtype, layout, m, n, lda, np)
    if m > 0 and n > 0 and alpha != 0:
        y_eff = np.conj(yv) if conj_y else yv
        mat_a = mat_a + alpha * np.outer(xv, y_eff)
    return {"a": _writeback_matrix(a_buf, layout, eff_lda, mat_a, dtype, np)}


def _op_ger(req: dict[str, Any]) -> dict[str, Any]:
    return _op_ger_common(req, allowed_dtypes=REAL_DTYPES, conj_y=False)


def _op_geru(req: dict[str, Any]) -> dict[str, Any]:
    return _op_ger_common(req, allowed_dtypes=COMPLEX_DTYPES, conj_y=False)


def _op_gerc(req: dict[str, Any]) -> dict[str, Any]:
    return _op_ger_common(req, allowed_dtypes=COMPLEX_DTYPES, conj_y=True)


def _op_symv_hemv(req: dict[str, Any], *, hermitian: bool) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    n = _require_int(req, "n", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np)
    beta = _parse_scalar(req, "beta", dtype, np)
    lda = _optional_int(req, "lda", min_value=0)
    incx = _require_int(req, "incx", default=1, nonzero=True)
    incy = _require_int(req, "incy", default=1, nonzero=True)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, n, n, lda, np)
    _, _, xv = _extract_vector(req, "x", dtype, n, incx, np)
    y_buf, idx_y, yv = _extract_vector(req, "y", dtype, n, incy, np)

    wdt = _work_np_dtype(dtype, np)
    if n > 0:
        mat_m = _symmetrize(mat_a, uplo, hermitian=hermitian, np=np)
        base = np.zeros(n, dtype=wdt) if beta == 0 else beta * yv
        if alpha != 0:
            y_new = base + alpha * (mat_m @ xv)
        else:
            y_new = base
    else:
        y_new = yv
    return {"y": _writeback_vector(y_buf, idx_y, y_new, dtype, np)}


def _op_symv(req: dict[str, Any]) -> dict[str, Any]:
    return _op_symv_hemv(req, hermitian=False)


def _op_hemv(req: dict[str, Any]) -> dict[str, Any]:
    return _op_symv_hemv(req, hermitian=True)


# ---------------------------------------------------------------------------
# BLAS Level 3 Operations (7)
# ---------------------------------------------------------------------------


def _op_gemm(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    transa = _require_enum(req, "transa", VALID_TRANS)
    transb = _require_enum(req, "transb", VALID_TRANS)
    m = _require_int(req, "m", min_value=0)
    n = _require_int(req, "n", min_value=0)
    k = _require_int(req, "k", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np)
    beta = _parse_scalar(req, "beta", dtype, np)
    lda = _optional_int(req, "lda", min_value=0)
    ldb = _optional_int(req, "ldb", min_value=0)
    ldc = _optional_int(req, "ldc", min_value=0)

    a_rows, a_cols = (m, k) if transa == "N" else (k, m)
    b_rows, b_cols = (k, n) if transb == "N" else (n, k)
    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, a_rows, a_cols, lda, np)
    _, _, mat_b = _unpack_matrix(req, "b", dtype, layout, b_rows, b_cols, ldb, np)
    c_buf, eff_ldc, mat_c = _unpack_matrix(req, "c", dtype, layout, m, n, ldc, np)

    wdt = _work_np_dtype(dtype, np)
    if m > 0 and n > 0:
        base = np.zeros((m, n), dtype=wdt) if beta == 0 else beta * mat_c
        if alpha != 0 and k > 0:
            c_new = base + alpha * (_apply_op(mat_a, transa) @ _apply_op(mat_b, transb))
        else:
            c_new = base
    else:
        c_new = mat_c
    return {"c": _writeback_matrix(c_buf, layout, eff_ldc, c_new, dtype, np)}


def _op_trmm(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    side = _require_enum(req, "side", VALID_SIDE)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    transa = _require_enum(req, "transa", VALID_TRANS)
    diag = _require_enum(req, "diag", VALID_DIAG)
    m = _require_int(req, "m", min_value=0)
    n = _require_int(req, "n", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np)
    lda = _optional_int(req, "lda", min_value=0)
    ldb = _optional_int(req, "ldb", min_value=0)

    ka = m if side == "L" else n
    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, ka, ka, lda, np)
    b_buf, eff_ldb, mat_b = _unpack_matrix(req, "b", dtype, layout, m, n, ldb, np)

    wdt = _work_np_dtype(dtype, np)
    if m > 0 and n > 0:
        if alpha == 0:
            b_new = np.zeros((m, n), dtype=wdt)
        else:
            tri = _clean_triangular(mat_a, uplo, diag, np)
            op_t = _apply_op(tri, transa)
            b_new = alpha * (op_t @ mat_b) if side == "L" else alpha * (mat_b @ op_t)
    else:
        b_new = mat_b
    return {"b": _writeback_matrix(b_buf, layout, eff_ldb, b_new, dtype, np)}


def _op_trsm(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    side = _require_enum(req, "side", VALID_SIDE)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    transa = _require_enum(req, "transa", VALID_TRANS)
    diag = _require_enum(req, "diag", VALID_DIAG)
    m = _require_int(req, "m", min_value=0)
    n = _require_int(req, "n", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np)
    lda = _optional_int(req, "lda", min_value=0)
    ldb = _optional_int(req, "ldb", min_value=0)

    ka = m if side == "L" else n
    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, ka, ka, lda, np)
    b_buf, eff_ldb, mat_b = _unpack_matrix(req, "b", dtype, layout, m, n, ldb, np)

    wdt = _work_np_dtype(dtype, np)
    if m > 0 and n > 0:
        if alpha == 0:
            b_new = np.zeros((m, n), dtype=wdt)
        else:
            tri = _clean_triangular(mat_a, uplo, diag, np)
            op_t = _apply_op(tri, transa)
            op_t_lower = (uplo == "L" and transa == "N") or (
                uplo == "U" and transa in ("T", "C")
            )
            if side == "L":
                b_new = scipy_linalg.solve_triangular(
                    op_t, alpha * mat_b, lower=op_t_lower
                )
            else:
                # X @ op(T) = alpha * B  <=>  op(T)^T @ X^T = alpha * B^T (non-conjugate .T!)
                b_new = scipy_linalg.solve_triangular(
                    op_t.T, (alpha * mat_b).T, lower=not op_t_lower
                ).T
    else:
        b_new = mat_b
    return {"b": _writeback_matrix(b_buf, layout, eff_ldb, b_new, dtype, np)}


def _op_syrk(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    allowed_trans = frozenset({"N", "T"}) if _is_complex_dtype(dtype) else VALID_TRANS
    trans = _require_enum(req, "trans", allowed_trans)
    n = _require_int(req, "n", min_value=0)
    k = _require_int(req, "k", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np)
    beta = _parse_scalar(req, "beta", dtype, np)
    lda = _optional_int(req, "lda", min_value=0)
    ldc = _optional_int(req, "ldc", min_value=0)

    a_rows, a_cols = (n, k) if trans == "N" else (k, n)
    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, a_rows, a_cols, lda, np)
    c_buf, eff_ldc, mat_c = _unpack_matrix(req, "c", dtype, layout, n, n, ldc, np)

    wdt = _work_np_dtype(dtype, np)
    # Reference BLAS quick return leaves C completely untouched.
    if n == 0 or ((alpha == 0 or k == 0) and beta == 1):
        return {"c": _writeback_matrix(c_buf, layout, eff_ldc, mat_c, dtype, np)}

    base = np.zeros((n, n), dtype=wdt) if beta == 0 else beta * mat_c
    if alpha != 0 and k > 0:
        prod = (mat_a @ mat_a.T) if trans == "N" else (mat_a.T @ mat_a)
        upd = base + alpha * prod
    else:
        upd = base

    c_new = mat_c.copy()
    tri_idx = np.triu_indices(n) if uplo == "U" else np.tril_indices(n)
    c_new[tri_idx] = upd[tri_idx]
    return {"c": _writeback_matrix(c_buf, layout, eff_ldc, c_new, dtype, np)}


def _op_herk(req: dict[str, Any]) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    allowed_trans = frozenset({"N", "C"}) if _is_complex_dtype(dtype) else VALID_TRANS
    trans = _require_enum(req, "trans", allowed_trans)
    n = _require_int(req, "n", min_value=0)
    k = _require_int(req, "k", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np, force_real=True)
    beta = _parse_scalar(req, "beta", dtype, np, force_real=True)
    lda = _optional_int(req, "lda", min_value=0)
    ldc = _optional_int(req, "ldc", min_value=0)

    a_rows, a_cols = (n, k) if trans == "N" else (k, n)
    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, a_rows, a_cols, lda, np)
    c_buf, eff_ldc, mat_c = _unpack_matrix(req, "c", dtype, layout, n, n, ldc, np)

    wdt = _work_np_dtype(dtype, np)
    # Reference BLAS zherk quick return leaves C completely untouched (incl. Im(diag)).
    if n == 0 or ((alpha == 0.0 or k == 0) and beta == 1.0):
        return {"c": _writeback_matrix(c_buf, layout, eff_ldc, mat_c, dtype, np)}

    if beta == 0.0:
        c_scaled = np.zeros((n, n), dtype=wdt)
    else:
        c_scaled = beta * mat_c
        np.fill_diagonal(c_scaled, beta * np.real(np.diag(mat_c)))

    if alpha != 0.0 and k > 0:
        prod = (mat_a @ mat_a.conj().T) if trans == "N" else (mat_a.conj().T @ mat_a)
        upd = c_scaled + alpha * prod
    else:
        upd = c_scaled

    np.fill_diagonal(upd, np.real(np.diag(upd)))
    c_new = mat_c.copy()
    tri_idx = np.triu_indices(n) if uplo == "U" else np.tril_indices(n)
    c_new[tri_idx] = upd[tri_idx]
    return {"c": _writeback_matrix(c_buf, layout, eff_ldc, c_new, dtype, np)}


def _op_symm_hemm(req: dict[str, Any], *, hermitian: bool) -> dict[str, Any]:
    np, _, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    side = _require_enum(req, "side", VALID_SIDE)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    m = _require_int(req, "m", min_value=0)
    n = _require_int(req, "n", min_value=0)
    alpha = _parse_scalar(req, "alpha", dtype, np)
    beta = _parse_scalar(req, "beta", dtype, np)
    lda = _optional_int(req, "lda", min_value=0)
    ldb = _optional_int(req, "ldb", min_value=0)
    ldc = _optional_int(req, "ldc", min_value=0)

    ka = m if side == "L" else n
    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, ka, ka, lda, np)
    _, _, mat_b = _unpack_matrix(req, "b", dtype, layout, m, n, ldb, np)
    c_buf, eff_ldc, mat_c = _unpack_matrix(req, "c", dtype, layout, m, n, ldc, np)

    wdt = _work_np_dtype(dtype, np)
    if m > 0 and n > 0:
        mat_m = _symmetrize(mat_a, uplo, hermitian=hermitian, np=np)
        base = np.zeros((m, n), dtype=wdt) if beta == 0 else beta * mat_c
        if alpha != 0:
            prod = (mat_m @ mat_b) if side == "L" else (mat_b @ mat_m)
            c_new = base + alpha * prod
        else:
            c_new = base
    else:
        c_new = mat_c
    return {"c": _writeback_matrix(c_buf, layout, eff_ldc, c_new, dtype, np)}


def _op_symm(req: dict[str, Any]) -> dict[str, Any]:
    return _op_symm_hemm(req, hermitian=False)


def _op_hemm(req: dict[str, Any]) -> dict[str, Any]:
    return _op_symm_hemm(req, hermitian=True)


# ---------------------------------------------------------------------------
# LAPACK Operations (10)
# ---------------------------------------------------------------------------


def _op_gesv(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    n = _require_int(req, "n", min_value=0)
    nrhs = _require_int(req, "nrhs", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)
    ldb = _optional_int(req, "ldb", min_value=0)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, n, n, lda, np)
    _, _, mat_b = _unpack_matrix(req, "b", dtype, layout, n, nrhs, ldb, np)

    is_c = _is_complex_dtype(dtype)
    wdt = _work_np_dtype(dtype, np)
    if n == 0 or nrhs == 0:
        x = np.zeros((n, nrhs), dtype=wdt)
    else:
        x = scipy_linalg.solve(mat_a, mat_b)
    return {"x": _pack_compact_matrix(x, layout, is_c, np)}


def _op_getrf(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    m = _require_int(req, "m", min_value=0)
    n = _require_int(req, "n", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, m, n, lda, np)
    is_c = _is_complex_dtype(dtype)
    wdt = _work_np_dtype(dtype, np)
    k = min(m, n)
    if m == 0 or n == 0:
        p = np.eye(m, dtype=np.float64)
        l = np.zeros((m, k), dtype=wdt)
        u = np.zeros((k, n), dtype=wdt)
    else:
        # Satisfies A = P @ L @ U (P is always real (m, m)).
        p, l, u = scipy_linalg.lu(mat_a)
    return {
        "p": _pack_compact_matrix(p, layout, False, np),
        "l": _pack_compact_matrix(l, layout, is_c, np),
        "u": _pack_compact_matrix(u, layout, is_c, np),
    }


def _op_getri(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    n = _require_int(req, "n", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, n, n, lda, np)
    is_c = _is_complex_dtype(dtype)
    wdt = _work_np_dtype(dtype, np)
    inv = np.zeros((0, 0), dtype=wdt) if n == 0 else scipy_linalg.inv(mat_a)
    return {"inv": _pack_compact_matrix(inv, layout, is_c, np)}


def _op_potrf(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    n = _require_int(req, "n", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, n, n, lda, np)
    is_c = _is_complex_dtype(dtype)
    wdt = _work_np_dtype(dtype, np)
    if n == 0:
        factor = np.zeros((0, 0), dtype=wdt)
    else:
        h = _symmetrize(mat_a, uplo, hermitian=is_c, np=np)
        factor = scipy_linalg.cholesky(h, lower=(uplo == "L"))
        factor = np.tril(factor) if uplo == "L" else np.triu(factor)
    return {"factor": _pack_compact_matrix(factor, layout, is_c, np)}


def _op_potrs(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    n = _require_int(req, "n", min_value=0)
    nrhs = _require_int(req, "nrhs", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)
    ldb = _optional_int(req, "ldb", min_value=0)
    is_factor = _require_bool(req, "is_factor", default=False)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, n, n, lda, np)
    _, _, mat_b = _unpack_matrix(req, "b", dtype, layout, n, nrhs, ldb, np)

    is_c = _is_complex_dtype(dtype)
    wdt = _work_np_dtype(dtype, np)
    if n == 0 or nrhs == 0:
        x = np.zeros((n, nrhs), dtype=wdt)
    elif not is_factor:
        h = _symmetrize(mat_a, uplo, hermitian=is_c, np=np)
        c_fac, low = scipy_linalg.cho_factor(h, lower=(uplo == "L"))
        x = scipy_linalg.cho_solve((c_fac, low), mat_b)
    else:
        factor = np.tril(mat_a) if uplo == "L" else np.triu(mat_a)
        if bool(np.any(np.diag(factor) == 0)):
            raise OracleComputationError(
                "Cholesky factor has a zero diagonal entry",
                code="LINALG_ERROR",
            )
        x = scipy_linalg.cho_solve((factor, uplo == "L"), mat_b)
    return {"x": _pack_compact_matrix(x, layout, is_c, np)}


def _op_qr(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    m = _require_int(req, "m", min_value=0)
    n = _require_int(req, "n", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)
    full = _require_bool(req, "full", default=False)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, m, n, lda, np)
    is_c = _is_complex_dtype(dtype)
    wdt = _work_np_dtype(dtype, np)
    k = min(m, n)
    if m == 0 or n == 0:
        q = np.eye(m, dtype=wdt) if full else np.zeros((m, k), dtype=wdt)
        r = np.zeros((m, n) if full else (k, n), dtype=wdt)
        diag_r_abs: list[float] = []
    else:
        q, r = scipy_linalg.qr(mat_a, mode="full" if full else "economic")
        diag_r_abs = [_clean_float(abs(r[i, i])) for i in range(k)]
    return {
        "q": _pack_compact_matrix(q, layout, is_c, np),
        "r": _pack_compact_matrix(r, layout, is_c, np),
        "diag_r_abs": diag_r_abs,
    }


def _op_svd(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    m = _require_int(req, "m", min_value=0)
    n = _require_int(req, "n", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)
    full_matrices = _require_bool(req, "full_matrices", default=True)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, m, n, lda, np)
    is_c = _is_complex_dtype(dtype)
    wdt = _work_np_dtype(dtype, np)
    k = min(m, n)
    if m == 0 or n == 0:
        u = np.eye(m, dtype=wdt) if full_matrices else np.zeros((m, k), dtype=wdt)
        s = np.zeros(k, dtype=np.float64)
        vh = np.eye(n, dtype=wdt) if full_matrices else np.zeros((k, n), dtype=wdt)
    else:
        u, s, vh = scipy_linalg.svd(mat_a, full_matrices=full_matrices)
    return {
        "u": _pack_compact_matrix(u, layout, is_c, np),
        "s": _to_flat_json(s, False, np),
        "vt": _pack_compact_matrix(vh, layout, is_c, np),
    }


def _op_eigh(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    uplo = _require_enum(req, "uplo", VALID_UPLO)
    n = _require_int(req, "n", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, n, n, lda, np)
    is_c = _is_complex_dtype(dtype)
    wdt = _work_np_dtype(dtype, np)
    if n == 0:
        w = np.zeros(0, dtype=np.float64)
        v = np.zeros((0, 0), dtype=wdt)
    else:
        h = _symmetrize(mat_a, uplo, hermitian=is_c, np=np)
        w, v = scipy_linalg.eigh(h, lower=(uplo == "L"))
    return {
        "w": _to_flat_json(w, False, np),
        "v": _pack_compact_matrix(v, layout, is_c, np),
    }


def _op_eig(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    n = _require_int(req, "n", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, n, n, lda, np)
    if n == 0:
        w = np.zeros(0, dtype=np.complex128)
        w_sorted = w
        vr = np.zeros((0, 0), dtype=np.complex128)
    else:
        w_raw, vr_raw = scipy_linalg.eig(mat_a)
        # Always cast both w and vr to complex128 so vr is always interleaved (2*n*n).
        w = np.asarray(w_raw, dtype=np.complex128)
        vr = np.asarray(vr_raw, dtype=np.complex128)
        tol = 1e-5 if dtype in ("f32", "c64") else 1e-9
        w_sorted = _sort_eigvals(w, tol, np)
    return {
        "w": _to_flat_json(w, True, np),
        "w_sorted": _to_flat_json(w_sorted, True, np),
        "vr": _pack_compact_matrix(vr, layout, True, np),
    }


def _op_gelsd(req: dict[str, Any]) -> dict[str, Any]:
    np, scipy_linalg, _ = _load_deps()
    dtype = _require_dtype(req, ALL_DTYPES)
    layout = _require_enum(req, "layout", VALID_LAYOUTS)
    m = _require_int(req, "m", min_value=0)
    n = _require_int(req, "n", min_value=0)
    nrhs = _require_int(req, "nrhs", min_value=0)
    lda = _optional_int(req, "lda", min_value=0)
    ldb = _optional_int(req, "ldb", min_value=0)
    rcond_raw = _require_real(req, "rcond", default=-1.0)
    orig_real = np.float32 if dtype in ("f32", "c64") else np.float64
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q_rcond = float(orig_real(rcond_raw))
    if not math.isfinite(q_rcond):
        raise OracleValidationError(
            f"Field 'rcond' overflows dtype={dtype!r}: {rcond_raw!r}"
        )

    _, _, mat_a = _unpack_matrix(req, "a", dtype, layout, m, n, lda, np)

    # Accept b sized either m x nrhs OR max(m, n) x nrhs in both row and col layouts.
    if layout == "row":
        eff_ldb = nrhs if ldb is None else ldb
    else:
        if ldb is None:
            raw_b = _require_list(req, "b")
            b_elem_count = len(raw_b) // 2 if _is_complex_dtype(dtype) else len(raw_b)
            eff_ldb = n if (m < n and nrhs > 0 and b_elem_count == n * nrhs) else m
        else:
            eff_ldb = ldb
    _, _, mat_b = _unpack_matrix(req, "b", dtype, layout, m, nrhs, eff_ldb, np)

    is_c = _is_complex_dtype(dtype)
    wdt = _work_np_dtype(dtype, np)
    k = min(m, n)
    if m == 0 or n == 0:
        s = np.zeros(k, dtype=np.float64)
        rank = 0
        x = np.zeros((n, nrhs), dtype=wdt)
    else:
        # Match LAPACK DLAMCH('E') = 0.5 * eps for original working real precision.
        orig_eps = float(np.finfo(orig_real).eps)
        eff_rcond = 0.5 * orig_eps if (q_rcond <= 0.0 or q_rcond >= 1.0) else q_rcond
        u, s, vh = scipy_linalg.svd(mat_a, full_matrices=False)
        if s.size == 0 or s[0] == 0.0:
            rank = 0
            x = np.zeros((n, nrhs), dtype=wdt)
        else:
            rank = int(np.sum(s > eff_rcond * s[0]))
            if rank == 0 or nrhs == 0:
                x = np.zeros((n, nrhs), dtype=wdt)
            else:
                x = vh[:rank, :].conj().T @ (
                    (u[:, :rank].conj().T @ mat_b) / s[:rank, None]
                )
    return {
        "x": _pack_compact_matrix(x, layout, is_c, np),
        "s": _to_flat_json(s, False, np),
        "rank": rank,
    }


# ---------------------------------------------------------------------------
# Operation Registry
# ---------------------------------------------------------------------------

OP_REGISTRY: dict[str, Any] = {
    "dot": _op_dot,
    "dotu": _op_dotu,
    "dotc": _op_dotc,
    "nrm2": _op_nrm2,
    "asum": _op_asum,
    "iamax": _op_iamax,
    "axpy": _op_axpy,
    "scal": _op_scal,
    "copy": _op_copy,
    "swap": _op_swap,
    "gemv": _op_gemv,
    "trmv": _op_trmv,
    "trsv": _op_trsv,
    "ger": _op_ger,
    "geru": _op_geru,
    "gerc": _op_gerc,
    "symv": _op_symv,
    "hemv": _op_hemv,
    "gemm": _op_gemm,
    "trmm": _op_trmm,
    "trsm": _op_trsm,
    "syrk": _op_syrk,
    "herk": _op_herk,
    "symm": _op_symm,
    "hemm": _op_hemm,
    "gesv": _op_gesv,
    "getrf": _op_getrf,
    "getri": _op_getri,
    "potrf": _op_potrf,
    "potrs": _op_potrs,
    "qr": _op_qr,
    "svd": _op_svd,
    "eigh": _op_eigh,
    "eig": _op_eig,
    "gelsd": _op_gelsd,
}


# ---------------------------------------------------------------------------
# Request & Batch Dispatch
# ---------------------------------------------------------------------------


def dispatch_request(req: Any) -> dict[str, Any]:
    """Validate and execute a single oracle request dictionary."""
    np, scipy_linalg, _ = _load_deps()
    if not isinstance(req, dict):
        raise OracleValidationError(
            f"Request must be a JSON object, got {type(req).__name__}",
            code="INVALID_PAYLOAD",
        )
    op = req.get("op")
    if not isinstance(op, str) or not op:
        raise OracleValidationError(
            "Missing or invalid 'op' field",
            code="UNKNOWN_OP",
        )
    handler = OP_REGISTRY.get(op)
    if handler is None:
        raise OracleValidationError(
            f"Unknown op: {op!r}",
            code="UNKNOWN_OP",
            op=op,
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return handler(req)
    except OracleError as err:
        if err.op is None:
            err.op = op
        raise
    except (np.linalg.LinAlgError, scipy_linalg.LinAlgError) as exc:
        raise OracleComputationError(
            f"Linear algebra failure in '{op}': {exc}",
            code="LINALG_ERROR",
            op=op,
        ) from exc
    except ValueError as exc:
        raise OracleValidationError(
            f"Invalid input for '{op}': {exc}",
            code="VALIDATION_ERROR",
            op=op,
        ) from exc


def process_payload(payload: Any) -> dict[str, Any]:
    """Process either a single request `{...}` or batch `{"batch": [...]}`."""
    if not isinstance(payload, dict):
        raise OracleValidationError(
            f"Top-level JSON payload must be an object, got {type(payload).__name__}",
            code="INVALID_PAYLOAD",
        )
    if "batch" in payload:
        items = payload["batch"]
        if not isinstance(items, list):
            raise OracleValidationError(
                f"Field 'batch' must be a list, got {type(items).__name__}",
                code="INVALID_PAYLOAD",
            )
        results: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            try:
                results.append(dispatch_request(item))
            except OracleError as err:
                err.batch_index = idx
                if err.op is None and isinstance(item, dict) and isinstance(item.get("op"), str):
                    err.op = item["op"]
                raise
        return {"results": results}
    return dispatch_request(payload)


def _reject_nonstandard_json_const(token: str) -> Any:
    raise OracleValidationError(
        f"Non-standard JSON constant not allowed: {token}",
        code="INVALID_JSON",
    )


def parse_json_text(raw_text: str) -> Any:
    """Strictly parse RFC 8259 JSON (rejecting empty input and bare NaN/Infinity)."""
    if not raw_text.strip():
        raise OracleValidationError("Empty JSON input", code="INVALID_JSON")
    try:
        return json.loads(raw_text, parse_constant=_reject_nonstandard_json_const)
    except OracleError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise OracleValidationError(
            f"Invalid JSON input: {exc}",
            code="INVALID_JSON",
        ) from exc


def serialize_response(response: dict[str, Any]) -> str:
    """Serialize response strictly as RFC 8259 JSON (forbidding NaN/Inf)."""
    try:
        return json.dumps(response, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise OracleComputationError(
            f"Failed to serialize response as strict JSON: {exc}",
            code="NON_FINITE_OUTPUT",
        ) from exc


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


class _OracleArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise OracleError(message, code="CLI_ERROR", exit_code=EXIT_USAGE)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = _OracleArgumentParser(
        prog="oracle.py",
        description=(
            "Differential NumPy/SciPy numerical reference oracle for the "
            "conformance tests. Reads a single JSON request or batch envelope "
            '({"batch": [...]}) from stdin or --input, and writes the JSON '
            "response to stdout."
        ),
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "-i",
        "--input",
        metavar="PATH",
        help="Read JSON request payload from PATH instead of stdin.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        parser = build_arg_parser()
        args = parser.parse_args(argv)

        if args.input is not None:
            input_path = Path(args.input)
            try:
                raw_text = input_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                raise OracleError(
                    f"Cannot read input file '{args.input}': {exc}",
                    code="INPUT_FILE_ERROR",
                    exit_code=EXIT_USAGE,
                ) from exc
        else:
            try:
                raw_text = sys.stdin.read()
            except UnicodeDecodeError as exc:
                raise OracleValidationError(
                    f"Invalid UTF-8 input on stdin: {exc}",
                    code="INVALID_JSON",
                ) from exc

        payload = parse_json_text(raw_text)
        _load_deps()
        response = process_payload(payload)
        encoded = serialize_response(response)
        sys.stdout.write(encoded + "\n")
        return EXIT_OK

    except OracleError as err:
        sys.stderr.write(err.to_json_line() + "\n")
        return err.exit_code
    except Exception as exc:  # pragma: no cover - defensive catch-all
        err = OracleError(
            f"Unexpected internal oracle error: {type(exc).__name__}: {exc}",
            code="INTERNAL_ERROR",
            exit_code=EXIT_ERROR,
        )
        sys.stderr.write(err.to_json_line() + "\n")
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
