"""Full-consensus rank prediction, independently of discovery and matching."""
import numpy as np
import pytest
from scipy.special import xlogy

from libretto import Matrix
from libretto._prediction import scorer
from libretto.settings import SBS96_CHANNELS


def deviance(y, predicted):
    return 2 * (xlogy(y, y / predicted) - y + predicted).sum(axis=0)


@pytest.mark.parametrize("channels", [5, 96])
def test_one_signature_uses_the_training_mle_in_both_directions(channels):
    x = np.arange(1, 2 * channels + 1).reshape(channels, 2)
    profile = np.arange(channels, 0, -1)[:, None]
    score = scorer(Matrix(x), Matrix(profile), 17)
    rng = np.random.default_rng(17)
    expected = np.zeros(2)
    for _ in range(100):
        a, b = np.array_split(rng.permutation(channels), 2)
        for train, test in [(a, b), (b, a)]:
            exposure = x[train].sum(axis=0) / profile[train].sum()
            expected += deviance(x[test], profile[test] * exposure)
    np.testing.assert_allclose(score((0,)), expected / 100, rtol=1e-12)


def test_catalog_mass_and_mixed_labels():
    # With one training channel the two exposure updates are equal.
    # Prediction therefore uses the ratio of the two normalized row sums.
    x = np.array([[51, 34], [10, 5]])
    catalog = Matrix([[9, 80], [1, 20]], cols=("A", 3))
    score = scorer(Matrix(x), catalog, 13)
    expected = deviance(x[1:], x[:1] * (3 / 17)) + deviance(x[:1], x[1:] * (17 / 3))
    np.testing.assert_allclose(score(("A", 3)), expected, rtol=1e-12)


def test_rounded_catalog_columns_are_normalized_before_splitting():
    # Both column sums differ from one by less than a part per million.
    # Training on a single row preserves any difference in their initial scale.
    x = Matrix([[10, 18], [70, 5]])
    c = np.array([[.9, .2], [.1, .8]]) * [1.0000005, .9999995]
    loss = scorer(x, Matrix(c), 13)((0, 1))
    scaled = scorer(x, Matrix(c * [2., .5]), 13)((0, 1))
    np.testing.assert_array_equal(loss, scaled)


@pytest.mark.parametrize("rows", [SBS96_CHANNELS, (-3, 2, 10, "10", "2")])
def test_named_splits_follow_canonical_order_and_unnamed_stay_positional(rows):
    rng = np.random.default_rng(43)
    x = rng.integers(1, 100, (len(rows), 2))
    c = rng.random((len(rows), 2))
    expected = scorer(Matrix(x), Matrix(c), 28)((0, 1))
    order = rng.permutation(len(rows))
    names = tuple(rows[i] for i in order)
    counts, catalog = Matrix(x[order], names), Matrix(c[order], names)
    np.testing.assert_array_equal(scorer(counts, catalog, 28)((0, 1)), expected)
    assert counts.rows == catalog.rows == names
    positional = scorer(Matrix(x[order]), Matrix(c[order]), 28)((0, 1))
    assert not np.allclose(positional, expected)
    with pytest.raises(ValueError, match="aligned"):
        scorer(counts, Matrix(c, rows), 28)


def test_sbs96_benchmark_scores_and_cache_scope():
    # Reference scores from fitting each of the 200 directions separately.
    i = np.arange(96)
    x = Matrix(np.stack((i % 13, i % 7), axis=1))
    c = np.stack((35 + i % 4, 35 + i % 3, 20 + i % 9), axis=1)
    panel = ("B", "C", "A")
    catalog = Matrix(c / c.sum(axis=0), cols=panel)
    score = scorer(x, catalog, 63)
    loss = score(panel)
    assert not loss.flags.writeable and score(panel) is loss
    np.testing.assert_allclose(loss, [296.6812273563865, 168.320038372338], rtol=1e-12)
    np.testing.assert_allclose(scorer(x, catalog, 73)(panel),
                               [294.88508996780735, 168.3229165960403], rtol=1e-12)
    np.testing.assert_allclose(scorer(Matrix(2 * x.values), catalog, 63)(panel), 2 * loss,
                               rtol=1e-12)


def test_zero_training_mass_and_panel_validation():
    x = Matrix([[8], [0]])
    score = scorer(x, Matrix([[1], [0]]), 27)
    # Neither direction can predict any positive held-out mass.
    np.testing.assert_allclose(score((0,)), deviance(x.values, np.full(x.shape, 1e-9)))
    for panel in ((), (0, 0), (1,)):
        with pytest.raises(ValueError, match="panel"):
            score(panel)
    with pytest.raises(ValueError, match="two channels"):
        scorer(Matrix([[1]]), Matrix([[1]]), 0)
    with pytest.raises(ValueError, match="aligned"):
        scorer(x, Matrix([[0], [1]], rows=("B", "A")), 0)
    with pytest.raises(ValueError, match="mass"):
        scorer(x, Matrix([[0], [0]]), 0)
