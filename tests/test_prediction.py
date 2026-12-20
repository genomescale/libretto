"""Full-consensus rank prediction, independently of discovery and matching."""
import numpy as np
import pytest
from scipy.special import xlogy

from libretto import Matrix
from libretto._prediction import _predict, scorer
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
    # Conditioning on a single channel makes both reference shapes identical.
    # The uniform training fractions split the counts equally. Each half is
    # then rescaled by that reference's own held-out/training mass ratio.
    x = np.array([[51, 34], [10, 5]])
    catalog = Matrix([[9, 80], [1, 20]], cols=("A", 3))
    score = scorer(Matrix(x), catalog, 13)
    expected = (deviance(x[1:], x[:1] * (1/9 + 1/4) / 2)
                + deviance(x[:1], x[1:] * (9 + 4) / 2))
    np.testing.assert_allclose(score(("A", 3)), expected, rtol=1e-12)


def test_rounded_catalog_columns_are_normalized_before_splitting():
    # Both column sums differ from one by less than a part per million.
    # Scaling a column cannot change either direction of prediction.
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
    # Independent optima from all three simplex edges (derivative roots)
    # and the interior (two equal-gradient equations) for each direction.
    # Small training objective gaps permit some error in held-out losses.
    i = np.arange(96)
    x = Matrix(np.stack((i % 13, i % 7), axis=1))
    c = np.stack((35 + i % 4, 35 + i % 3, 20 + i % 9), axis=1)
    panel = ("B", "C", "A")
    catalog = Matrix(c / c.sum(axis=0), cols=panel)
    score = scorer(x, catalog, 63)
    loss = score(panel)
    assert not loss.flags.writeable and score(panel) is loss
    np.testing.assert_allclose(loss, [297.86815390915507, 168.89925264386102], rtol=1e-9)
    np.testing.assert_allclose(scorer(x, catalog, 73)(panel),
                               [296.1544865279373, 169.0211954247726], rtol=1e-9)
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


def test_prediction_recovers_known_mixture_with_similar_training_profiles():
    # The first two conditional profiles are (.51, .49) and (.49, .51).
    # Their unique mixture giving (.505, .495) has fractions (.75, .25).
    # The third reference has no training mass and cannot enter.
    c = np.array([[.255, .098, 0.], [.245, .102, 0.],
                  [.50, 0., .2], [0., .80, .8]])
    x = np.array([[505, 0, 900], [495, 0, 100]])
    # Check the interior, zero-burden and boundary solutions independently.
    expected = [[750., 0., 1000.], [1000., 0., 0.]]
    np.testing.assert_allclose(_predict(c[:2], c[2:], x), expected, rtol=2e-7, atol=1e-9)


def test_infeasible_training_support_fails_before_scoring():
    with pytest.raises(ValueError, match="infeasible KL"):
        scorer(Matrix([[8], [1]]), Matrix([[1], [0]]), 27)((0,))
