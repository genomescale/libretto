"""Check standalone matrices, pipeline count exports, and GRITIC mutation tables."""
import csv
import gzip
import io
import json

import numpy as np
import pytest

from libretto import Matrix, fingerprint, read_matrix
from libretto.inputs import SBS96_CHANNELS, align_catalog, load_counts


def test_standalone_tables_need_no_sidecars(tmp_path):
    counts = tmp_path / "counts.tsv"
    counts.write_text("MutationType\tT,1\t002\tNA\na\t20\t0\t1\nb\t30\t10\t5\n")
    x = load_counts(counts, None, None)
    assert x.cols == ("T,1", "002", "NA")
    assert x.rows == ("a", "b") and x.channel_system is None
    catalog = tmp_path / "catalog.csv.gz"
    with gzip.open(catalog, "wt", encoding="utf-8-sig") as f:
        f.write('Type,SBS1,"custom,2"\nb,0.5714285714285714,0.1\na,0.42857142857142855,0.9\n')
    reference = read_matrix(catalog)
    aligned = align_catalog(reference, x)
    assert reference.rows == ("b", "a")
    assert aligned.rows == x.rows and aligned.cols == ("SBS1", "custom,2")
    np.testing.assert_array_equal(aligned.values, [[3 / 7, .9], [4 / 7, .1]])
    assert align_catalog(aligned, x) is aligned
    with pytest.raises(ValueError, match="no specimen column"):
        load_counts(counts, None, "2")
    selected = load_counts(counts, None, "002")
    assert selected.cols == ("002",)
    np.testing.assert_array_equal(selected.values, [[0], [10]])


@pytest.mark.parametrize("suffix, sep", [
    (".csv", ","), (".CSV.gz", ","), (".csv.bgz", ","),
    (".tsv", "\t"), (".TSV.gz", "\t"), (".tsv.bgz", "\t"),
    (".txt", "\t"), (".txt.gz", "\t"), (".dat", ","), ("", "\t"),
])
def test_quoted_matrix_records(tmp_path, suffix, sep):
    path = tmp_path / ("matrix" + suffix)
    rows = ("row\r1", "row\n2", 'row\t",3')
    cols = ("A\tB", 'C,"D"', "001")
    values = [[2**53, 1, 2], [3, 4, 5], [.125, np.nextafter(.15, 1.), 8]]
    text = io.StringIO(newline="")
    writer = csv.writer(text, delimiter=sep)
    writer.writerow(["I\nD" if sep == "\t" else "ID", *cols])
    for name, row in zip(rows, values, strict=True):
        writer.writerow([name, *row])
    raw = text.getvalue().encode("utf-8-sig")
    path.write_bytes(gzip.compress(raw) if path.suffix in (".gz", ".bgz") else raw)
    x = read_matrix(path, numeric="counts")
    assert x.rows == rows and x.cols == cols
    np.testing.assert_array_equal(x.values, values)


def test_unknown_matrix_delimiter_must_be_unambiguous(tmp_path):
    path = tmp_path / "matrix.txt"
    path.write_text("Type\tA,1\na\t2\n")
    assert read_matrix(path).cols == ("A,1",)
    path.write_text("Type\tA,1\na\t2,3\n")
    with pytest.raises(ValueError, match="delimiter"):
        read_matrix(path)


@pytest.mark.parametrize("name, text", [("x.csv", "id\tS\na\t2\n"), ("x.tsv", "id,S\na,2\n")])
def test_matrix_suffix_selects_delimiter(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(ValueError, match="label column"):
        read_matrix(path)


def test_typed_catalog_axes_and_specimen_positions(tmp_path):
    counts = tmp_path / "counts.tsv"
    counts.write_text("Type\t1\t1\na\t1\t2\nb\t3\t4\n")
    (tmp_path / "counts.tsv.json").write_text(json.dumps(dict(cols=[1, "1"], positions=[8, 12])))
    x = load_counts(counts, None, "1")
    assert x.cols == ("1",) and x.positions == (12,)
    reference = Matrix([[2], [1]], ["b", "a"], positions=[9])
    aligned = align_catalog(reference, x)
    assert aligned.positions == (9,) and not aligned.col_named
    assert fingerprint(aligned) == fingerprint(Matrix([[1], [2]], x.rows, positions=[9]))
    for invalid in (Matrix([[0], [1]], ["a", "missing"]), Matrix([[1], [2]])):
        with pytest.raises(ValueError, match="channel labels"):
            align_catalog(invalid, x)
    with pytest.raises(ValueError, match="channel systems"):
        align_catalog(Matrix([[0], [1]], x.rows, channel_system="a"),
                      Matrix([[0], [1]], x.rows, channel_system="b"))


def test_every_count_column_is_a_specimen(tmp_path):
    counts = tmp_path / "A_SBS96_counts.tsv"
    counts.write_text("Mutation_Type\tA\tA_CI_Low\tA_CI_High\n" +
                      "".join(f"{row}\t{i}\t0\t100\n" for i, row in enumerate(SBS96_CHANNELS)))
    x = load_counts(counts, None, None)
    assert x.channel_system == "SBS96" and x.cols == ("A", "A_CI_Low", "A_CI_High")
    np.testing.assert_array_equal(x.values[:, 0], np.arange(96))
    for i, sid in enumerate(x.cols):
        single = load_counts(counts, None, sid)
        assert single.channel_system == "SBS96" and single.cols == (sid,)
        np.testing.assert_array_equal(single.values[:, 0], x.values[:, i])


def test_mutation_table_and_standalone_catalog_agree_on_sbs96(tmp_path):
    mutations = tmp_path / "mutation_table.tsv.bgz"
    with gzip.open(mutations, "wt", encoding="utf-8-sig") as stream:
        stream.write("Sample_ID\tPosition\tContext\tRef\tAlt\n"
                     "S01\t100\tACA>T\tC\tT\n"
                     "S01\t200\taca>t\tg\ta\n"
                     "S01\t300\tTTC>G\tA\tC\n"
                     "S01\t400\tNCY>A\tC\tA\n")
    with pytest.warns(UserWarning, match="skipped 1"):
        x = load_counts(None, mutations, "S01")
    assert x.channel_system == "SBS96" and x.cols == ("S01",)
    assert len(set(x.rows)) == 96 and x.rows[0] == "A[C>A]A" and x.rows[-1] == "T[T>G]T"
    assert x.values.sum() == 3
    assert x.values[x.rows.index("A[C>T]A"), 0] == 2
    assert x.values[x.rows.index("T[T>G]C"), 0] == 1
    catalog = tmp_path / "SBS96.txt"
    catalog.write_text("Type\tSBS6\n" + "".join(f"{row}\t{i}\n" for i, row in reversed(list(enumerate(x.rows)))))
    aligned = align_catalog(read_matrix(catalog), x)
    assert aligned.channel_system == "SBS96" and aligned.rows == x.rows
    np.testing.assert_array_equal(aligned.values[:, 0], np.arange(96))
    with pytest.raises(ValueError, match="--sample-id"):
        load_counts(None, mutations, None)
    with pytest.raises(ValueError, match="Sample_ID"):
        load_counts(None, mutations, "S02")
    with pytest.raises(ValueError, match="exactly one"):
        load_counts(catalog, mutations, "S01")


@pytest.mark.parametrize("data, message", [
    ("Ref\tAlt\n", "missing required columns"),
    ("Ref\tAlt\tContext\tRef\n", "duplicate column"),
    ("Ref\tAlt\tContext\nC\tT\n", "number of tab-separated"),
    ("Ref\tAlt\tContext\nC\tT\t\n", "pyrimidine-normalized"),
    ("Ref\tAlt\tContext\nA\tG\tCAC>G\n", "pyrimidine-normalized"),
    ("Ref\tAlt\tContext\nG\tG\tTCT>C\n", "invalid Ref/Alt"),
    ("Ref\tAlt\tContext\nG\tA\tTCT>G\n", "conflicts with Context"),
    ("Ref\tAlt\tContext\nG\tA\tNCT>T\n", "no unambiguous mutations"),
])
def test_invalid_mutation_tables_fail_with_source(tmp_path, data, message):
    source = tmp_path / "mutations.tsv"
    source.write_text(data)
    with pytest.raises(ValueError, match=message) as exc:
        load_counts(None, source, "S01")
    assert str(source) in str(exc.value)


def test_compressed_counts_preserve_numeric_validation(tmp_path):
    source = tmp_path / "counts.csv.gz"
    source.write_bytes(gzip.compress(b",S1\na,9007199254740993e0\n"))
    with pytest.raises(ValueError, match="cannot convert exactly"):
        load_counts(source, None, None)
    source.write_bytes(gzip.compress(b",S1\na,10\n")[:-3])
    with pytest.raises(ValueError, match="counts.csv.gz"):
        load_counts(source, None, None)
