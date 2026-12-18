"""Lossless result bundles and tabular interchange. No executable serialization."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path
import tempfile
from typing import Literal

import numpy as np

from .data import Matrix, PACKAGE, Record

_FORMAT = 2


def _reject(text):
    raise ValueError(f"nonfinite JSON constant {text}")


def _unique(pairs):
    result = {}
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or type(pair[0]) not in (str, int):
            raise ValueError("invalid mapping entry")
        key, value = pair
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf8"), parse_constant=_reject,
                          object_pairs_hook=_unique)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _dump(path, value):
    with Path(path).open("w", encoding="utf8") as f:
        json.dump(value, f, allow_nan=False, ensure_ascii=False, indent=2)
        f.write("\n")


def _number(text, numeric):
    try:
        integer = int(text)
    except ValueError:
        value = float(text)
        if not math.isfinite(value) or value < 0:
            raise ValueError("expected a finite nonnegative entry")
        if value == 0 or numeric != "real":
            # Inspect the spelling before rounding can hide a fraction or a lost unit.
            try:
                exact = Decimal(text)
            except InvalidOperation:
                raise ValueError("invalid decimal entry") from None
            if value == 0 and exact:
                raise ValueError("nonzero value underflows binary64")
            if numeric != "real" and exact == exact.to_integral_value():
                if exact != value:
                    raise ValueError("integer cannot convert exactly to binary64")
            elif numeric == "integer":
                raise ValueError("expected an integer count")
        return value
    if integer < 0 or integer.bit_length() > 1024 or int(float(integer)) != integer:
        raise ValueError("expected a nonnegative integer exactly representable in binary64")
    return integer


def read_matrix(path: str | Path, metadata: str | Path | None = None, *,
                numeric: Literal["real", "counts", "integer"] = "real") -> Matrix:
    """Read a labeled TSV. 'counts' allows fractions, 'integer' requires whole counts.

    Both count modes check integral decimal and exponent forms before conversion.
    The default real mode reads round-tripping binary64 tables.
    """
    if not isinstance(numeric, str) or numeric not in ("real", "counts", "integer"):
        raise ValueError("numeric must be real, counts or integer")
    path = Path(path)
    sidecar = Path(str(path) + ".json")
    if metadata is None and sidecar.exists():
        metadata = sidecar
    meta = read_json(metadata) if metadata is not None else {}
    if not isinstance(meta, dict) or set(meta) - {"rows", "cols", "channel_system", "positions"}:
        raise ValueError(f"{path}: invalid axis metadata")
    for axis in ("rows", "cols", "positions"):
        if meta.get(axis) is not None and not isinstance(meta[axis], list):
            raise ValueError(f"{metadata}: {axis} must be an array or null")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t", strict=True)
        header = next(reader, [])
        if len(header) < 2:
            raise ValueError(f"{path}: expected a label column and at least one target")
        rows, cols, values = [], header[1:], []
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"{path} line {line}: inconsistent columns")
            rows.append(row[0])
            entries = []
            for column, entry in enumerate(row[1:], 2):
                try:
                    entries.append(_number(entry, numeric))
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f"{path} line {line} column {column}: {exc}") from exc
            values.append(entries)
    result = Matrix(values, meta.get("rows", rows), meta.get("cols", cols),
                    positions=meta.get("positions"), channel_system=meta.get("channel_system"))
    if rows != list(map(str, result.rows)) or cols != list(map(str, result.cols)):
        raise ValueError(f"{path}: labels disagree with metadata")
    return result


def write_table(path, data, rows, cols, *, row_named=True, col_named=True,
                positions=None, channel_system=None):
    """Keep original labels and round-trip each float through decimal text."""
    with Path(path).open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["id", *cols])
        for name, row in zip(rows, data, strict=True):
            writer.writerow([name, *row])
    _dump(str(path) + ".json", dict(rows=rows if row_named else None, cols=cols if col_named else None,
                                   positions=positions, channel_system=channel_system))


def _encode(value, arrays=None):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise ValueError("only real numerical arrays can be saved")
        if arrays is None:
            # Small evidence arrays must also decode without arrays.npz.
            return {"$values": value.tolist()}
        key = id(value)
        if key not in arrays:
            arrays[key] = (f"a{len(arrays)}", value)
        return {"$array": arrays[key][0]}
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) or k.startswith("$") for k in value):
            return {"$mapping": [[k, _encode(v, arrays)] for k, v in value.items()]}
        return {k: _encode(v, arrays) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode(v, arrays) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _decode(value, arrays):
    if isinstance(value, dict):
        if set(value) == {"$values"}:
            a = np.asarray(value["$values"])
            if arrays is not None or a.dtype.kind not in "biuf" or not np.isfinite(a).all():
                raise ValueError("invalid numerical evidence")
            a.flags.writeable = False
            return a
        if set(value) == {"$array"}:
            if arrays is None or not isinstance(value["$array"], str) or value["$array"] not in arrays:
                raise ValueError("missing numerical array")
            return arrays[value["$array"]]
        if set(value) == {"$mapping"}:
            if not isinstance(value["$mapping"], list):
                raise ValueError("invalid encoded mapping")
            return Record({k: _decode(v, arrays) for k, v in _unique(value["$mapping"]).items()})
        return Record({k: _decode(v, arrays) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_decode(v, arrays) for v in value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite value in saved record")
    return value


def _check_array(array, shape, dtype=np.float64):
    if (not isinstance(array, np.ndarray) or array.shape != shape or array.dtype != dtype
            or np.ma.is_masked(array)):
        raise ValueError(f"expected saved array of shape {shape} and dtype {np.dtype(dtype)}")


def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sources(hashes):
    """Bind the result references to their two source files even if rebundled."""
    pair = hashes["diagnostics.json"] + hashes["arrays.npz"]
    return hashlib.sha256(pair.encode("ascii")).hexdigest()


def _pack_history(d, parent=None):
    history = d.get("history")
    if history is not None and history == parent:
        d["history"] = "parent"
    elif (parent is not None and d.get("verification") == "selected"
          and history == {k: v for k, v in parent.items() if k != "initial_id"}):
        d["history"] = "selected"
    for key in ("initial", "cleaned", "observed"):
        if isinstance(d.get(key), dict):
            _pack_history(d[key], history)


def _read_history(d, parent=None):
    if d.get("history") in ("parent", "selected"):
        if parent is None or (d.history == "selected" and d.get("verification") != "selected"):
            raise ValueError("missing population history")
        # Sharing a history must not upgrade the evidence available to a subset.
        history = parent if d.history == "parent" else {k: v for k, v in parent.items() if k != "initial_id"}
        d = Record(d, history=history)
    children = {key: _read_history(d[key], d.get("history"))
                for key in ("initial", "cleaned", "observed") if isinstance(d.get(key), Record)}
    return Record(d, **children) if children else d


def _check_destination(path: str | Path) -> Path:
    """Require a new output name, including when a link has a missing target."""
    path = Path(path)
    try:
        path.lstat()
    except FileNotFoundError:
        return path
    raise FileExistsError(f"output exists: {path}")


def save(result: Record, path: str | Path) -> Path:
    """Publish one complete result in a new directory by a same-volume rename."""
    from ._bundle import payload, pack_evidence
    from .tables import summaries

    path = _check_destination(path)
    if (not isinstance(result, Record) or not isinstance(result.get("diagnostics"), Record)
            or result.diagnostics.get("completed") is not True
            or result.get("operation") != result.diagnostics.get("operation")):
        raise ValueError("expected a completed result")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as scratch:
        stage = Path(scratch)
        arrays = {}
        try:
            extra = _encode(payload(result), arrays)
        except (KeyError, AttributeError, IndexError, TypeError) as exc:
            raise ValueError(f"invalid result layout: {exc}") from exc
        evidence = _encode(result.diagnostics)
        pack_evidence(evidence)
        _pack_history(evidence)
        _dump(stage / "diagnostics.json", dict(format=_FORMAT, package=PACKAGE, **evidence))
        np.savez(stage / "arrays.npz", **dict(arrays.values()))
        hashes = {p.name: _hash(p) for p in stage.iterdir()}
        _dump(stage / "result.json", dict(sources=_sources(hashes), **extra))
        summaries(result, stage)
        hashes.update({p.name: _hash(p) for p in stage.iterdir() if p.name not in hashes})
        _dump(stage / "manifest.json", dict(format=_FORMAT, package=PACKAGE, completed=True,
                                            operation=result.operation, sha256=hashes))
        os.rename(stage, path)
    return path


def load_diagnostics(path: str | Path) -> Record:
    """Read standalone JSON diagnostics. Verification still requires the matrices."""
    from ._bundle import read_evidence

    data = read_json(path)
    if (not isinstance(data, dict) or type(data.get("format")) is not int or data.pop("format") != _FORMAT
            or data.pop("package", None) != PACKAGE or data.get("completed") is not True):
        raise ValueError("incomplete or unsupported diagnostics")
    try:
        return read_evidence(_read_history(_decode(data, None)))
    except (KeyError, AttributeError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid diagnostic layout in {path}: {exc}") from exc


def load(path: str | Path) -> Record:
    from ._bundle import restore

    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if (not isinstance(manifest, dict) or type(manifest.get("format")) is not int or manifest["format"] != _FORMAT
            or manifest.get("completed") is not True or manifest.get("package") != PACKAGE
            or not isinstance(manifest.get("sha256"), dict)):
        raise ValueError("incomplete or unsupported result")
    hashes = manifest["sha256"]
    if not {"result.json", "diagnostics.json", "arrays.npz"} <= hashes.keys():
        raise ValueError("required result file missing")
    for name, digest in hashes.items():
        member = path / name
        if (Path(name).name != name or member.is_symlink() or not member.is_file()
                or _hash(member) != digest):
            raise ValueError(f"incomplete or altered result: {name}")
    state = read_json(path / "result.json")
    if not isinstance(state, dict) or state.pop("sources", None) != _sources(hashes):
        raise ValueError("result sources do not match")
    diagnostics = load_diagnostics(path / "diagnostics.json")
    if diagnostics.operation != manifest.get("operation"):
        raise ValueError("inconsistent operation")
    with np.load(path / "arrays.npz", allow_pickle=False) as bundle:
        arrays = dict(bundle)
    for a in arrays.values():
        if a.dtype.kind not in "biuf":
            raise ValueError("invalid result array")
        a.flags.writeable = False
    try:
        return restore(_decode(state, arrays), diagnostics)
    except (KeyError, AttributeError, IndexError, TypeError) as exc:
        raise ValueError(f"invalid result layout: {exc}") from exc
