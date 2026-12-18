"""Immutable public data types and lossless logical matrix identity."""
from __future__ import annotations

import hashlib
import json
import math
import platform
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version
from numbers import Integral, Rational
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import issparse

from .numerics import SOLVER

PACKAGE = __package__.split('.')[0]
__version__ = "0.1.0"


@cache
def _library_versions():
    return tuple((name, version(name)) for name in ("numpy", "scipy"))


def provenance() -> dict:
    return dict(package=PACKAGE, version=__version__, python=platform.python_version(),
                build=platform.platform(), libraries=dict(_library_versions()),
                solver=SOLVER, arithmetic="binary64")


def freeze(value):
    if isinstance(value, Record):
        return value
    if isinstance(value, Mapping):
        return Record(value)
    if isinstance(value, (list, tuple)):
        return tuple(map(freeze, value))
    if isinstance(value, np.ndarray):
        if value.flags.writeable:
            value = value.copy()
            value.flags.writeable = False
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True, init=False, repr=False, eq=False)
class Record(Mapping):
    """Read-only nested fields, accessible as attributes or by key."""
    _fields: Mapping

    def __init__(self, *args, **kwargs):
        data = {k: freeze(v) for k, v in dict(*args, **kwargs).items()}
        object.__setattr__(self, "_fields", MappingProxyType(data))

    def __iter__(self):
        return iter(self._fields)

    def __len__(self):
        return len(self._fields)

    def __getitem__(self, key):
        return self._fields[key]

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None

    def __repr__(self):
        return f"Record({dict(self)!r})"


def validate_seed(s: int) -> int:
    if isinstance(s, bool) or not isinstance(s, Integral) or not 0 <= int(s) < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    return int(s)


def labels(axis, length, name):
    if axis is None:
        return tuple(range(length))
    if (isinstance(axis, (str, bytes, Set, Mapping))
            or isinstance(axis, np.ndarray) and (axis.ndim != 1 or np.ma.is_masked(axis))):
        raise ValueError(f"{name} labels must form an ordered, unmasked sequence")
    try:
        axis = iter(axis)
    except TypeError:
        raise ValueError(f"{name} labels must form a sequence") from None
    out = []
    for x in axis:
        if isinstance(x, str) and x:
            out.append(str(x))
        elif isinstance(x, Integral) and not isinstance(x, bool):
            out.append(int(x))
        else:
            raise ValueError(f"invalid {name} label {x!r}")
    if len(out) != length or len(set(out)) != length:
        raise ValueError(f"{name} labels must be unique and match the axis length")
    return tuple(out)


def _has_mask(values):
    if isinstance(values, np.ndarray):
        if np.ma.is_masked(values):
            return True
        return values.dtype.hasobject and any(_has_mask(v) for v in values.flat)
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
        return any(_has_mask(v) for v in values)
    return False


def _numeric(values, vector, *, signed=False):
    """Own observation data. Assignment costs may be signed and need no copy."""
    if _has_mask(values):
        raise ValueError("masked entries are not observations")
    if issparse(values):
        if not hasattr(values, "has_canonical_format"):
            raise ValueError("unsupported sparse format, supply canonical CSR or CSC")
        if not values.has_canonical_format:
            raise ValueError("sparse input requires canonical indices without duplicates")
        if _has_mask(values.data):
            raise ValueError("masked sparse entries are not observations")
        values = values.toarray()
    # Inspect heterogeneous Python sequences before NumPy can round large integers.
    raw = np.asarray(values) if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
    if vector and raw.ndim == 1:
        raw = raw[:, None]
    if raw.ndim != 2 or min(raw.shape) == 0:
        raise ValueError("a nonempty two-dimensional matrix is required")
    if raw.dtype.kind == "O":
        for x in raw.flat:
            if isinstance(x, bool) or not isinstance(x, (Rational, float, np.floating)):
                raise ValueError(f"invalid matrix entry {x!r}")
            if isinstance(x, (float, np.floating)) and not isinstance(x, np.longdouble):
                continue
            try:
                value = float(x)
            except OverflowError:
                raise ValueError("entry overflows binary64") from None
            # Compare to the exact integer, since numpy int == float can
            # silently compare two already rounded floating-point numbers.
            if value.is_integer() and int(value) != (int(x) if isinstance(x, Integral) else x):
                raise ValueError("entry rounds to a different integer in binary64")
    elif raw.dtype.kind not in "iuf":
        raise ValueError("expected real numerical entries")
    elif raw.dtype.kind in "iu":
        large = raw > 2**53
        if raw.dtype.kind == "i":
            large |= raw < -(2**53)
        for x in raw[large]:
            if int(float(x)) != int(x):
                raise ValueError("integer cannot convert exactly to binary64")
    a = raw.astype(np.float64, order="C", copy=not signed)
    if raw.dtype.kind == "f" and raw.dtype.itemsize > 8:
        if np.any((a == np.trunc(a)) & (raw != a)):
            raise ValueError("entry rounds to a different integer in binary64")
    if not np.isfinite(a).all():
        raise ValueError("matrix entries must be finite")
    if signed:
        return a
    if np.any(a < 0):
        raise ValueError("matrix entries must be finite and nonnegative")
    a.flags.writeable = False
    return a


@dataclass(frozen=True, init=False, eq=False)
class Matrix:
    """A two-axis array. Unnamed axes receive positions, even after screening."""
    values: np.ndarray
    rows: tuple
    cols: tuple
    row_named: bool
    col_named: bool
    positions: tuple | None
    channel_system: str | None

    def __init__(self, values: ArrayLike, rows: Sequence[str | int] | None = None,
                 cols: Sequence[str | int] | None = None, *,
                 positions: Sequence[int] | None = None, channel_system: str | None = None):
        a = _numeric(values, False)
        nr, nc = a.shape
        if positions is not None:
            positions = labels(positions, nc, "position")
            if any(not isinstance(x, int) or x < 0 for x in positions):
                raise ValueError("positions must be nonnegative integers")
        if channel_system is not None and (not isinstance(channel_system, str) or not channel_system):
            raise ValueError("invalid channel system")
        fields = dict(values=a, rows=labels(rows, nr, "row"), row_named=rows is not None,
                      cols=positions if cols is None and positions is not None else labels(cols, nc, "column"),
                      col_named=cols is not None, positions=positions, channel_system=channel_system)
        for key, value in fields.items():
            object.__setattr__(self, key, value)

    @property
    def shape(self):
        return self.values.shape


def matrix(x: Matrix | ArrayLike, *, vector: bool = False) -> Matrix:
    if isinstance(x, Matrix):
        return x
    # Accept the other package's public matrix protocol without importing it.
    if all(hasattr(x, k) for k in ("values", "rows", "cols", "row_named", "col_named", "positions", "channel_system")):
        return Matrix(x.values, x.rows if x.row_named else None, x.cols if x.col_named else None,
                      positions=x.positions, channel_system=x.channel_system)
    if vector and not _has_mask(x) and np.ndim(x) == 1:
        return Matrix(_numeric(x, True))
    return Matrix(x)


def burdens(m: Matrix, *, integer: bool = False) -> tuple[int | float, ...]:
    # Nonnegative integer entries with this bound sum exactly in any order.
    if m.values.max() <= 2**53 // m.shape[0] and np.equal(m.values, np.floor(m.values)).all():
        return tuple(map(int, m.values.sum(axis=0)))
    result = []
    for i, col in enumerate(m.values.T):
        if np.equal(col, np.floor(col)).all():
            total = sum(map(int, col))
            if integer and total > np.iinfo(np.int64).max:
                raise ValueError(f"unsupported trial count for {m.cols[i]!r}")
        else:
            if integer:
                raise ValueError(f"non-integer mutation count for {m.cols[i]!r}")
            try:
                total = math.fsum(map(float, col))
            except OverflowError as exc:
                raise ValueError(f"nonfinite matrix total for {m.cols[i]!r}") from exc
        try:
            if not math.isfinite(total):
                raise ValueError(f"nonfinite matrix total for {m.cols[i]!r}")
        except OverflowError as exc:
            raise ValueError(f"integer total for {m.cols[i]!r} overflows binary64") from exc
        result.append(total)
    return tuple(result)


def fingerprint(m: Matrix) -> str:
    header = [m.shape, m.row_named, m.rows, m.col_named, m.cols]
    digest = hashlib.sha256(json.dumps(header, separators=(",", ":")).encode())
    # All integer entries were checked for exact conversion. Normalize signed zero.
    a = np.array(m.values, dtype="<f8", copy=True, order="C")
    a[a == 0] = 0
    digest.update(a)
    return digest.hexdigest()
