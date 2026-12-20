"""Input and interchange contracts checked against independent expectations."""
from collections import UserList
import json

import numpy as np
import pytest
from scipy import sparse

import libretto
from libretto import Matrix, Record, fingerprint, read_matrix
from libretto.data import burdens, matrix
from libretto.storage import write_table


def test_matrix_and_record_ownership():
    values = np.eye(2)
    x = Matrix(values, positions=[1, 3])
    result = Record(nested={"array": values})
    values[:] = 7
    assert matrix(x) is x
    assert x.cols == (1, 3) and not x.col_named
    assert not x.values.flags.writeable and not result.nested.array.flags.writeable
    np.testing.assert_array_equal(x.values, np.eye(2))
    np.testing.assert_array_equal(result.nested.array, np.eye(2))


@pytest.mark.parametrize("index", [("a", "b"), ("b", "a"), ("a", "a")])
def test_labelled_tables_require_explicit_axes(index):
    # A table implementing NumPy coercion, without a dataframe dependency.
    class Table:
        columns = ("S1", "S2")

        def __array__(self, dtype=None, copy=None):
            return np.array([[int(k == "a"), int(k == "b")] for k in self.index], dtype=dtype)

    table = Table()
    table.index = index
    x = [[80], [20]]
    with pytest.raises(ValueError, match="Matrix"):
        Matrix(table)
    with pytest.raises(ValueError, match="Matrix"):
        libretto.refit(x, table)
    with pytest.raises(ValueError, match="Matrix"):
        libretto.analyze(x, catalog=table, max_rank=1, replicates=1, seed=42)

    counts = Matrix(x, rows=("a", "b"))
    if index == counts.rows:
        c = Matrix(np.asarray(table), rows=table.index, cols=table.columns)
        np.testing.assert_allclose(libretto.refit(counts, c).E, x)
    else:
        with pytest.raises(ValueError, match="unique|channel identities"):
            libretto.refit(counts, Matrix(np.asarray(table), rows=table.index, cols=table.columns))


@pytest.mark.parametrize("attrs", [{"columns": ["sample"]}, {"dims": ("a", "b"), "coords": {}}])
def test_axis_labels_are_detected_before_array_coercion(attrs):
    table = type("Table", (), attrs)()
    with pytest.raises(ValueError, match="Matrix"):
        Matrix(table)


def test_library_versions_are_reused_but_mappings_are_private(monkeypatch):
    first = libretto.provenance()
    assert first["package"] == "libretto"
    assert set(first["libraries"]) == {"numpy", "scipy", "numba", "llvmlite", "threadpoolctl"}
    first["libraries"]["numpy"] = "changed"
    monkeypatch.setattr(libretto, "version", lambda name: pytest.fail(f"repeated lookup for {name}"))
    current = libretto.provenance()
    assert current["libraries"]["numpy"] == np.__version__


def test_standalone_evidence_shares_cohort_history_and_checks_producer(tmp_path):
    result = libretto.analyze([[6, 2], [2, 6]], screen=True, catalog=[[.8, .2], [.2, .8]],
                                      max_rank=1, replicates=1, max_iter=1, seed=0)
    path = libretto.save(result, tmp_path / "cohort") / "diagnostics.json"
    evidence = json.loads(path.read_text())
    assert evidence["initial"]["history"] == "parent"
    restored = libretto.load_diagnostics(path)
    assert restored.initial.history is restored.history
    evidence["initial"]["history"] = {}
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="cohort history"):
        libretto.load_diagnostics(path)
    evidence["initial"]["history"] = "parent"
    evidence["producer"]["package"] = "elsewhere"
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="expected a libretto result"):
        libretto.load_diagnostics(path)


@pytest.mark.parametrize("fmt", ["csr", "csc", "bsr", "coo"])
@pytest.mark.parametrize("hidden", [0, 1])
def test_masks_before_sparse_conversion(fmt, hidden):
    values = sparse.csr_matrix([[1, 0], [0, 2]]).asformat(fmt)
    if fmt == "coo":
        values.sum_duplicates()
    values.data.flat[0] = hidden
    values.data = np.ma.array(values.data, mask=False)
    assert fingerprint(Matrix(values)) == fingerprint(
        Matrix([[hidden, 0], [0, 2]]))
    values.data.mask.flat[0] = True
    with pytest.raises(ValueError, match="masked"):
        Matrix(values)


def test_sequence_and_object_masks():
    row = np.ma.array([1, 2], mask=[False, True])
    with pytest.raises(ValueError, match="masked"):
        Matrix(UserList([row]))
    obj = np.empty((1, 1), dtype=object)
    obj[0, 0] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        Matrix(obj)
    assert Matrix(UserList([np.ma.array([1, 2])])).values.tolist() == [[1, 2]]


@pytest.mark.parametrize("column,expected", [
    ([2.7, 1.2, 0., 1.7, 2.5, 1.3, 1.1], 10.5),
    ([.6, .47, .43], 1.5), ([.14, .17, .14, .05], .5),
    ([.1]*25, 2.5), ([2., 2**-53, 2**-53, .5-2**-53], 2.5),
    ([2., 2**-53, 2**-53, 2**-53, .5], np.nextafter(2.5, 3)),
    ([2**53, 1], 2**53+1),
])
def test_burdens(column, expected):
    assert burdens(Matrix(np.array([column, column[::-1]]).T)) == (expected, expected)


@pytest.mark.parametrize("token", ["9007199254740993", "9007199254740993.0",
                                   "9007199254740993e0", "1e-400", "-1e-400",
                                   "1.0000000000000001", "1e99999999", "inf", "nan"])
def test_whole_counts_reject_rounding(tmp_path, token):
    path = tmp_path / "test.tsv"
    path.write_text(f"id\tx\ty\na\t2\t{token}\n")
    with pytest.raises(ValueError, match=r"test.tsv.*line 2.*column 3"):
        read_matrix(path, numeric="integer")


def test_burdens_preserve_integer_and_fractional_boundaries():
    exact = Matrix([[2**52, 3], [2**52, 5]])
    values = burdens(exact)
    assert values == (2**53, 8) and all(isinstance(n, int) for n in values)
    large = Matrix(np.array([[2**53, 9], [1, 20]], dtype=np.int64))
    assert burdens(large) == (2**53 + 1, 29)
    fractional = Matrix([[.5], [2.**-55], [2.**-55], [2.**-55]])
    assert burdens(fractional) == (np.nextafter(.5, 1.),)


def test_unrepresentable_total_identifies_column():
    for last in (0, .5):
        with pytest.raises(ValueError, match="profile-B"):
            burdens(Matrix([[1, 1e308], [0, 1e308], [1, last]], cols=["A", "profile-B"]))


def test_tsv_policies(tmp_path):
    path = tmp_path / "test.tsv"
    path.write_text("id\tx\na\t9007199254740994.0\nb\t1e0\n")
    for numeric in ("integer", "counts"):
        matrix = read_matrix(path, numeric=numeric)
        assert burdens(matrix) == (9007199254740995,)
    path.write_text("id\tx\na\t.125\n")
    assert read_matrix(path, numeric="counts").values[0, 0] == .125
    with pytest.raises(ValueError):
        read_matrix(path, numeric="integer")
    with pytest.raises(ValueError):
        read_matrix(path, numeric="bad")
    extreme = np.array([[np.nextafter(1e20, np.inf), np.nextafter(.15, 0)],
                        [np.nextafter(.15, 1), np.nextafter(0., 1)]])
    write_table(path, extreme, [1, "1"], ["a", "b"])
    r = read_matrix(path)
    assert r.rows == (1, "1")
    assert fingerprint(r) == fingerprint(
        Matrix(extreme, [1, "1"], ["a", "b"]))
    with pytest.raises(ValueError):
        read_matrix(path, numeric="counts")


@pytest.mark.parametrize("axis", [
    {"a", "b"}, frozenset(("a", "b")), {"a": 1, "b": 2}, [1, True],
    np.ma.array([1, 2], mask=[False, True]), ["a", "a"], np.array([["a", "b"]])
])
def test_axes_keep_order_and_identity(axis):
    with pytest.raises(ValueError):
        Matrix(np.eye(2), cols=axis)
    with pytest.raises(ValueError):
        Matrix(np.eye(2), rows=axis)
    with pytest.raises(ValueError):
        Matrix(np.eye(2), positions=axis)
    m = Matrix(np.eye(2), rows=range(2), cols=iter([1, "1"]), positions=np.array([2, 5]))
    assert m.cols == (1, "1") and m.rows == (0, 1) and m.positions == (2, 5)


def test_exact_real_conversions():
    from fractions import Fraction
    for x in (Fraction(2**53+1), Fraction(2**54+1, 2**54), Fraction(-1, 2**2000),
              Fraction(1, 2**2000), True, 1j):
        with pytest.raises(ValueError):
            Matrix([[x]])
    assert burdens(Matrix([[Fraction(1, 2)], [Fraction(1, 4)]])) == (.75,)
    assert burdens(Matrix([[Fraction(2**53+2)]])) == (2**53+2,)


def test_typed_axes_and_embedded_line_endings(tmp_path):
    path = tmp_path / "escaped.tsv"
    rows, cols = ["a\rb", "c\nd", "e\r\nf", 'g"\th'], [1, "1", "x\ry"]
    data = np.arange(12).reshape(4, 3)
    write_table(path, data, rows, cols, positions=[10, 30, 40])
    result = read_matrix(path)
    assert result.rows == tuple(rows) and result.cols == tuple(cols)
    assert result.positions == (10, 30, 40)
    np.testing.assert_array_equal(result.values, data)


def test_ambiguous_json_before_conversion(tmp_path):
    from libretto import storage
    path = tmp_path / "matrix.tsv"
    path.write_text("id\t1\t1\na\t100\t1\n")
    metadata = tmp_path / "meta.json"
    for text in ['{"cols":[1,"1"],"cols":["1",1]}', '{"nested":{"cols":null,"cols":[]}}']:
        metadata.write_text(text)
        with pytest.raises(ValueError, match="meta.json.*duplicate.*cols"):
            read_matrix(path, metadata)
    for text in ['{"cols":{"1":1}}', '{"cols":"11"}', '{"rows":{},"cols":[1,"1"]}']:
        metadata.write_text(text)
        with pytest.raises(ValueError, match="array"):
            read_matrix(path, metadata)
    metadata.write_text('{"cols":[1,"1"]}')
    m = read_matrix(path, metadata)
    assert m.cols == (1, "1") and m.values[0, 0] == 100
    assert dict(storage._decode({"$mapping": [[1, 0], ["1", 1]]}, None)) == {1: 0, "1": 1}
    with pytest.raises(ValueError, match="duplicate.*1"):
        storage._decode({"$mapping": [[1, 0], [1, 1]]}, None)


def test_fingerprint_canonical_views():
    data = np.array([[1., 2., -0.], [3., 4., 0.]])
    def digest(a, cols=(1, "1", "x")):
        return fingerprint(Matrix(a, cols=cols))
    assert digest(data) == digest(data.astype(">f8")) == digest(data.T.copy().T) == digest(abs(data))
    assert digest(data) != digest(data, ("1", 1, "x"))
