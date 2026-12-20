"""Lossless result bundles and tabular interchange. No executable serialization."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
from collections.abc import Mapping
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
import tempfile
from typing import Literal
import zlib

import numpy as np

from .data import Matrix, Record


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


def write_json(path, value):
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


_GZIP_SUFFIXES = (".gz", ".bgz")


@contextmanager
def table_input(path: Path, contents: bytes | None = None):
    """Open a plain or compressed UTF-8 table, including files with a BOM."""
    compressed = path.suffix.lower() in _GZIP_SUFFIXES
    try:
        if contents is None:
            source = gzip.open(path, "rb") if compressed else path.open("rb")
        else:
            source = io.BytesIO(contents)
            if compressed:
                source = gzip.GzipFile(fileobj=source, mode="rb")
        with io.TextIOWrapper(source, encoding="utf-8-sig", newline="") as stream:
            yield stream
    except (gzip.BadGzipFile, EOFError, zlib.error, csv.Error) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def read_matrix(path: str | Path, metadata: str | Path | None = None, *,
                numeric: Literal["real", "counts", "integer"] = "real") -> Matrix:
    """Read a labeled TSV or CSV, optionally compressed with gzip.

    'counts' allows fractions, 'integer' requires whole counts.
    Both count modes check integral decimal and exponent forms before conversion.
    The default real mode reads round-tripping binary64 tables.
    """
    return _read_matrix(Path(path), metadata, numeric)


def read_catalog(path: Path) -> tuple[Matrix, str]:
    """Parse and identify the same catalog bytes, including compressed inputs."""
    contents = path.read_bytes()
    return _read_matrix(path, None, "real", contents), hashlib.sha256(contents).hexdigest()


def _delimiter(path, stream):
    stem = path.with_suffix("") if path.suffix.lower() in _GZIP_SUFFIXES else path
    if delimiter := {".tsv": "\t", ".csv": ","}.get(stem.suffix.lower()):
        return delimiter
    # A quoted header can span lines or contain the other delimiter. For
    # unnamed formats require one consistent header and first data record.
    candidates = []
    for delimiter in ("\t", ","):
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        try:
            width = len(next(reader, ()))
            if width >= 2 and len(next(reader, ())) == width:
                candidates.append(delimiter)
        except csv.Error:
            pass
        stream.seek(0)
    if len(candidates) != 1:
        raise ValueError(f"{path}: cannot determine delimiter, use a .tsv or .csv extension")
    return candidates[0]


def _read_matrix(path, metadata, numeric, contents=None):
    if not isinstance(numeric, str) or numeric not in ("real", "counts", "integer"):
        raise ValueError("numeric must be real, counts or integer")
    sidecar = Path(str(path) + ".json")
    if metadata is None and sidecar.exists():
        metadata = sidecar
    meta = read_json(metadata) if metadata is not None else {}
    if not isinstance(meta, dict) or set(meta) - {"rows", "cols", "channel_system", "positions"}:
        raise ValueError(f"{path}: invalid axis metadata")
    for axis in ("rows", "cols", "positions"):
        if meta.get(axis) is not None and not isinstance(meta[axis], list):
            raise ValueError(f"{metadata}: {axis} must be an array or null")
    with table_input(path, contents) as f:
        reader = csv.reader(f, delimiter=_delimiter(path, f), strict=True)
        header = next(reader, [])
        if len(header) < 2:
            raise ValueError(f"{path}: expected a label column and at least one target")
        rows, cols, values = [], header[1:], []
        for row in reader:
            line = reader.line_num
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


def write_table(path, data, rows, cols, *, axis="ID", row_named=True, col_named=True,
                positions=None, channel_system=None):
    """Keep original labels and round-trip each float through decimal text."""
    with Path(path).open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([axis, *cols])
        for name, row in zip(rows, data, strict=True):
            writer.writerow([name, *row])
    write_json(str(path) + ".json", dict(rows=rows if row_named else None, cols=cols if col_named else None,
                                         positions=positions, channel_system=channel_system))


def encode(value, arrays=None):
    """Encode a record as JSON values, optionally collecting arrays for a separate archive."""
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
            return {"$mapping": [[k, encode(v, arrays)] for k, v in value.items()]}
        return {k: encode(v, arrays) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(v, arrays) for v in value]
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


def check_array(array, shape, dtype=np.float64):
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


def check_destination(path: str | Path) -> Path:
    """Require an unused output path, rejecting even dangling symbolic links."""
    path = Path(path)
    try:
        path.lstat()
    except FileNotFoundError:
        return path
    raise FileExistsError(f"output exists: {path}")


def _check_producer(diagnostics):
    producer = diagnostics.get("producer")
    if not isinstance(producer, Record) or producer.get("package") != __package__:
        raise ValueError(f"expected a {__package__} result")


def save(result: Record, path: str | Path) -> Path:
    """Publish one complete result in a new directory by a same-volume rename."""
    return _publish(result, path)


def _publish(result, path, *, prefix="", write_extra=None):
    """Stage CLI products and native tables together before recording the inventory."""
    from . import _bundle, tables

    path = check_destination(path)
    if (not isinstance(result, Record) or not isinstance(result.get("diagnostics"), Record)
            or result.diagnostics.get("completed") is not True
            or result.get("operation") != result.diagnostics.get("operation")):
        raise ValueError("expected a completed result")
    _check_producer(result.diagnostics)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as scratch:
        stage = Path(scratch)
        arrays = {}
        try:
            extra = encode(_bundle.payload(result), arrays)
        except (KeyError, AttributeError, IndexError, TypeError) as exc:
            raise ValueError(f"invalid result layout: {exc}") from exc
        evidence = encode(result.diagnostics)
        _bundle.pack_evidence(evidence)
        write_json(stage / "diagnostics.json", dict(package=__package__, **evidence))
        np.savez(stage / "arrays.npz", **dict(arrays.values()))
        hashes = {p.name: _hash(p) for p in stage.iterdir()}
        write_json(stage / "result.json", dict(sources=_sources(hashes), **extra))
        tables.summaries(result, stage, prefix)
        if write_extra is not None:
            write_extra(stage)
        hashes.update({p.name: _hash(p) for p in stage.iterdir() if p.name not in hashes})
        write_json(stage / "manifest.json", dict(package=__package__, completed=True,
                                                 operation=result.operation, sha256=hashes))
        os.rename(stage, path)
    return path


def load_diagnostics(path: str | Path) -> Record:
    """Read standalone JSON diagnostics. Verification still requires the matrices."""
    from . import _bundle

    data = read_json(path)
    if (not isinstance(data, dict) or data.pop("package", None) != __package__
            or data.get("completed") is not True):
        raise ValueError("incomplete or unsupported diagnostics")
    try:
        diagnostics = _decode(data, None)
        _check_producer(diagnostics)
        return _bundle.read_evidence(diagnostics)
    except (KeyError, AttributeError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid diagnostic layout in {path}: {exc}") from exc


def load(path: str | Path) -> Record:
    """Verify a complete bundle before reconstructing the producer's result."""
    from . import _bundle

    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if (not isinstance(manifest, dict) or manifest.keys() != {"package", "completed", "operation", "sha256"}
            or manifest.get("completed") is not True or manifest.get("package") != __package__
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
        return _bundle.restore(_decode(state, arrays), diagnostics)
    except (KeyError, AttributeError, IndexError, TypeError) as exc:
        raise ValueError(f"invalid result layout: {exc}") from exc
