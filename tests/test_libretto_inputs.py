"""Input and interchange contracts checked against independent expectations."""
from collections import UserList

import numpy as np
import pytest
from scipy import sparse

import libretto as package
from libretto.data import burdens
from libretto.storage import write_table


@pytest.mark.parametrize("fmt", ["csr", "csc", "bsr", "coo"])
@pytest.mark.parametrize("hidden", [0, 1])
def test_masks_before_sparse_conversion(fmt, hidden):
    values = sparse.csr_matrix([[1, 0], [0, 2]]).asformat(fmt)
    if fmt == "coo":
        values.sum_duplicates()
    values.data.flat[0] = hidden
    values.data = np.ma.array(values.data, mask=False)
    assert package.fingerprint(package.Matrix(values)) == package.fingerprint(
        package.Matrix([[hidden, 0], [0, 2]]))
    values.data.mask.flat[0] = True
    with pytest.raises(ValueError, match="masked"):
        package.Matrix(values)


def test_sequence_and_object_masks():
    row = np.ma.array([1, 2], mask=[False, True])
    with pytest.raises(ValueError, match="masked"):
        package.Matrix(UserList([row]))
    obj = np.empty((1, 1), dtype=object)
    obj[0, 0] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        package.Matrix(obj)
    assert package.Matrix(UserList([np.ma.array([1, 2])])).values.tolist() == [[1, 2]]


@pytest.mark.parametrize("column,expected", [
    ([2.7, 1.2, 0., 1.7, 2.5, 1.3, 1.1], 10.5),
    ([.6, .47, .43], 1.5), ([.14, .17, .14, .05], .5),
    ([.1]*25, 2.5), ([2., 2**-53, 2**-53, .5-2**-53], 2.5),
    ([2., 2**-53, 2**-53, 2**-53, .5], np.nextafter(2.5, 3)),
    ([2**53, 1], 2**53+1),
])
def test_burdens(column, expected):
    assert burdens(package.Matrix(np.array([column, column[::-1]]).T)) == (expected, expected)


@pytest.mark.parametrize("token", ["9007199254740993", "9007199254740993.0",
                                   "9007199254740993e0", "1e-400", "-1e-400",
                                   "1.0000000000000001", "1e99999999", "inf", "nan"])
def test_whole_counts_reject_rounding(tmp_path, token):
    path = tmp_path / "test.tsv"
    path.write_text(f"id\tx\ty\na\t2\t{token}\n")
    with pytest.raises(ValueError, match=r"test.tsv.*line 2.*column 3"):
        package.read_matrix(path, numeric="integer")


def test_unrepresentable_total_identifies_column():
    for last in (0, .5):
        with pytest.raises(ValueError, match="profile-B"):
            burdens(package.Matrix([[1, 1e308], [0, 1e308], [1, last]], cols=["A", "profile-B"]))


def test_tsv_policies(tmp_path):
    path = tmp_path / "test.tsv"
    path.write_text("id\tx\na\t9007199254740994.0\nb\t1e0\n")
    for numeric in ("integer", "counts"):
        matrix = package.read_matrix(path, numeric=numeric)
        assert burdens(matrix) == (9007199254740995,)
    path.write_text("id\tx\na\t.125\n")
    assert package.read_matrix(path, numeric="counts").values[0, 0] == .125
    with pytest.raises(ValueError):
        package.read_matrix(path, numeric="integer")
    with pytest.raises(ValueError):
        package.read_matrix(path, numeric="bad")
    extreme = np.array([[np.nextafter(1e20, np.inf), np.nextafter(.15, 0)],
                        [np.nextafter(.15, 1), np.nextafter(0., 1)]])
    write_table(path, extreme, [1, "1"], ["a", "b"])
    r = package.read_matrix(path)
    assert r.rows == (1, "1")
    assert package.fingerprint(r) == package.fingerprint(
        package.Matrix(extreme, [1, "1"], ["a", "b"]))
    with pytest.raises(ValueError):
        package.read_matrix(path, numeric="counts")


@pytest.mark.parametrize("axis", [
    {"a", "b"}, frozenset(("a", "b")), {"a": 1, "b": 2}, [1, True],
    np.ma.array([1, 2], mask=[False, True]), ["a", "a"], np.array([["a", "b"]])
])
def test_axes_keep_order_and_identity(axis):
    with pytest.raises(ValueError):
        package.Matrix(np.eye(2), cols=axis)
    with pytest.raises(ValueError):
        package.Matrix(np.eye(2), rows=axis)
    with pytest.raises(ValueError):
        package.Matrix(np.eye(2), positions=axis)
    m = package.Matrix(np.eye(2), rows=range(2), cols=iter([1, "1"]), positions=np.array([2, 5]))
    assert m.cols == (1, "1") and m.rows == (0, 1) and m.positions == (2, 5)


def test_exact_real_conversions():
    from fractions import Fraction
    for x in (Fraction(2**53+1), Fraction(2**54+1, 2**54), Fraction(-1, 2**2000),
              Fraction(1, 2**2000), True, 1j):
        with pytest.raises(ValueError):
            package.Matrix([[x]])
    assert burdens(package.Matrix([[Fraction(1, 2)], [Fraction(1, 4)]])) == (.75,)
    assert burdens(package.Matrix([[Fraction(2**53+2)]])) == (2**53+2,)


def test_typed_axes_and_embedded_line_endings(tmp_path):
    path = tmp_path / "escaped.tsv"
    rows, cols = ["a\rb", "c\nd", "e\r\nf", 'g"\th'], [1, "1", "x\ry"]
    data = np.arange(12).reshape(4, 3)
    write_table(path, data, rows, cols, positions=[10, 30, 40])
    result = package.read_matrix(path)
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
            package.read_matrix(path, metadata)
    for text in ['{"cols":{"1":1}}', '{"cols":"11"}', '{"rows":{},"cols":[1,"1"]}']:
        metadata.write_text(text)
        with pytest.raises(ValueError, match="array"):
            package.read_matrix(path, metadata)
    metadata.write_text('{"cols":[1,"1"]}')
    m = package.read_matrix(path, metadata)
    assert m.cols == (1, "1") and m.values[0, 0] == 100
    assert dict(storage._decode({"$mapping": [[1, 0], ["1", 1]]}, None)) == {1: 0, "1": 1}
    with pytest.raises(ValueError, match="duplicate.*1"):
        storage._decode({"$mapping": [[1, 0], [1, 1]]}, None)


def test_fingerprint_canonical_views():
    data = np.array([[1., 2., -0.], [3., 4., 0.]])
    def digest(a, cols=(1, "1", "x")):
        return package.fingerprint(package.Matrix(a, cols=cols))
    assert digest(data) == digest(data.astype(">f8")) == digest(data.T.copy().T) == digest(abs(data))
    assert digest(data) != digest(data, ("1", 1, "x"))
