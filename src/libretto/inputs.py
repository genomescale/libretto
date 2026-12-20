"""Prepare standalone tables and single-specimen GRITIC input for the CLI."""
from __future__ import annotations

import csv
from pathlib import Path
import re
import warnings

from .data import Matrix
from .storage import read_matrix, table_input


SBS96_CHANNELS = tuple(
    f"{left}[{change}]{right}"
    for change in ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G")
    for left in "ACGT" for right in "ACGT"
)
_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_CONTEXT = re.compile(r"[ACGTNRYSWKMBDHV][CT][ACGTNRYSWKMBDHV]>[ACGT]")


def _mutation_counts(path, sample_id):
    """Count validated SNVs, checking genomic alleles against normalized contexts."""
    counts = dict.fromkeys(SBS96_CHANNELS, 0)
    skipped = 0
    with table_input(path) as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)):
            raise ValueError(f"{path}: duplicate column names")
        required = ("Ref", "Alt", "Context")
        if missing := set(required).difference(header):
            raise ValueError(f"{path}: missing required columns: {', '.join(sorted(missing))}")
        indices = [header.index(name) for name in required]
        sample = header.index("Sample_ID") if "Sample_ID" in header else None
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path}:{reader.line_num}: wrong number of tab-separated fields")
            if sample is not None and row[sample] != sample_id:
                raise ValueError(f"{path}:{reader.line_num}: Sample_ID differs from --sample-id")
            ref, alt, context = (row[i].strip().upper() for i in indices)
            if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT" or ref == alt:
                raise ValueError(f"{path}:{reader.line_num}: invalid Ref/Alt substitution {ref}>{alt}")
            if not _CONTEXT.fullmatch(context):
                raise ValueError(f"{path}:{reader.line_num}: expected pyrimidine-normalized "
                                 f"trinucleotide Context NNN>N, got {context!r}")
            alleles = ref + alt
            if ref in "AG":
                alleles = alleles.translate(_COMPLEMENT)
            if alleles != context[1] + context[4]:
                raise ValueError(f"{path}:{reader.line_num}: Ref/Alt {ref}>{alt} conflicts with Context {context!r}")
            channel = f"{context[0]}[{context[1]}>{context[4]}]{context[2]}"
            if channel in counts:
                counts[channel] += 1
            else:
                skipped += 1
    if not any(counts.values()):
        raise ValueError(f"{path}: no unambiguous mutations map to SBS96")
    if skipped:
        noun = "mutation" if skipped == 1 else "mutations"
        warnings.warn(f"{path}: skipped {skipped} {noun} with ambiguous Context flanks", stacklevel=2)
    return Matrix([[count] for count in counts.values()], SBS96_CHANNELS, [sample_id], channel_system="SBS96")


def _channel_system(matrix):
    if matrix.channel_system is None and len(matrix.rows) == 96 and set(matrix.rows) == set(SBS96_CHANNELS):
        return "SBS96"
    return matrix.channel_system


def load_counts(counts, mutation_table, sample_id) -> Matrix:
    """Read a count matrix or convert one specimen's mutation table to SBS96."""
    if (counts is None) == (mutation_table is None):
        raise ValueError("provide exactly one of --counts and --mutation-table")
    if mutation_table is not None:
        if not sample_id:
            raise ValueError("--mutation-table requires --sample-id")
        return _mutation_counts(Path(mutation_table), sample_id)
    x = read_matrix(counts, numeric="counts")
    # Pipeline count exports may include two bootstrap bounds for the specimen.
    names = set(x.cols)
    bounds = names.intersection(f"{sid}_CI_{end}" for sid in names for end in ("Low", "High"))
    if bounds and sample_id is None:
        specimens = names - bounds
        if len(specimens) != 1 or bounds != {f"{sid}_CI_{end}" for sid in specimens for end in ("Low", "High")}:
            raise ValueError(f"{counts}: select a specimen with --sample-id to exclude confidence bounds")
        sample_id, = specimens
    if sample_id in bounds:
        raise ValueError(f"{counts}: cannot select confidence bound {sample_id!r} as a specimen")
    system = _channel_system(x)
    if sample_id is not None:
        if sample_id not in names:
            raise ValueError(f"{counts}: no specimen column named {sample_id!r}")
        i = x.cols.index(sample_id)
        return Matrix(x.values[:, i:i + 1], x.rows if x.row_named else None, [sample_id],
                      positions=x.positions[i:i + 1] if x.positions else None, channel_system=system)
    if system == x.channel_system:
        return x
    return Matrix(x.values, x.rows, x.cols if x.col_named else None, positions=x.positions, channel_system=system)


def align_catalog(catalog: Matrix, target: Matrix) -> Matrix:
    """Align a labeled catalog to target rows without changing reference order."""
    if catalog.row_named != target.row_named or set(catalog.rows) != set(target.rows):
        raise ValueError("catalog and target must contain the same unique channel labels")
    system = _channel_system(catalog)
    if system and target.channel_system and system != target.channel_system:
        raise ValueError("conflicting catalog and target channel systems")
    if catalog.rows == target.rows and system == catalog.channel_system:
        return catalog
    indices = {name: i for i, name in enumerate(catalog.rows)}
    return Matrix(catalog.values[[indices[name] for name in target.rows]], target.rows,
                  catalog.cols if catalog.col_named else None, positions=catalog.positions, channel_system=system)
