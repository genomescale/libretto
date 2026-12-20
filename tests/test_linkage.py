"""Average-linkage decisions, using original pairs as a small independent oracle."""
from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest

import libretto as li
from libretto import selection


def _direct(distance):
    # Every finite binary64 input is an integer multiple of a common power
    # of two. Scaling once lets the oracle revisit all pairs at every cut.
    values = [[Fraction(float(d)) for d in row] for row in distance]
    scale = max(d.denominator for row in values for d in row)
    units = [[int(d * scale) for d in row] for row in values]

    def total(pairs):
        return sum(units[i][j] for i, j in pairs)

    groups = {i: [i] for i in range(len(distance))}
    merges = []
    curve = [0.]
    while len(groups) > 1:
        _, left, right = min(
            (Fraction(total(product(a, b)), len(a) * len(b)), i, j)
            for (i, a), (j, b) in combinations(groups.items(), 2)
        )
        merges.append((left, right))
        groups[left].extend(groups.pop(right))
        within = sum(Fraction(total(combinations(g, 2)), len(g)) for g in groups.values())
        curve.append(float(within / scale))
    return merges, curve[::-1]


def _check(distance, tree):
    merges, curve = tree
    reference, expected = _direct(distance)
    np.testing.assert_array_equal(merges, reference)
    # Each group contribution can round at the smallest subnormal step.
    np.testing.assert_allclose(curve, expected, rtol=4 * len(distance) * np.finfo(float).eps,
                               atol=len(distance) * np.spacing(0.))


@pytest.mark.parametrize("direction", [0, 1, -1])
def test_mean_tie_and_one_step_perturbations(direction):
    W = np.array([[2, 2, 5, 2, 5, 1],
                  [5, 5, 5, 5, 3, 2],
                  [3, 1, 2, 1, 5, 5],
                  [1, 5, 3, 3, 1, 5],
                  [5, 3, 1, 5, 2, 3]]) / 16
    D = selection.distances(W)
    assert D[0, 5] == 17/64
    if direction:
        D[0, 5] = D[5, 0] = np.nextafter(D[0, 5], direction * np.inf)
    tree = selection._hierarchy(D)
    _check(D, tree)
    expected = [[0, 1, 3, 5], [2, 4]] if direction < 0 else [[0, 1, 2, 3, 4], [5]]
    assert selection._cut(tree[0], 2) == expected
    # The same rule governs custom dissimilarities for observed and reference trees.
    result = selection.consistency(W, lambda _: D, 2, np.random.default_rng(2))
    np.testing.assert_array_equal(result["dispersion"], tree[1])
    np.testing.assert_array_equal(result["gap"], np.zeros(6))


def test_linkage_changes_rank_with_default_cosine(monkeypatch):
    original = selection._hierarchy
    checked = []

    def verify(distance):
        tree = original(distance)
        _check(distance, tree)
        checked.append(distance.shape)
        return tree

    monkeypatch.setattr(selection, "_hierarchy", verify)
    P = np.array([[.75, .25]] * 5 + [[.5, .5]] + [[.25, .75]] * 14).T
    P[0, -1] += 3 * np.spacing(.25)
    fits = {}
    for i in range(10):
        A = P[:, 2*i:2*i+2]
        Y = np.rint(4 * A.sum(axis=1))[:, None].repeat(2, axis=1).astype(int)
        fits[2, i] = dict(P=A, bootstrap=Y, U=np.zeros((2, 2)), V=np.zeros((2, 2)))
    result = li.discover(np.full((2, 2), 4), seed=0, max_rank=2, replicates=10, max_iter=1,
                         filter=None, burden_multiplier=None, detail=True, draws=dict(fits=fits))
    assert checked == [(20, 20)] * 52  # consensus, observed dispersion, 50 references
    two = result.ranks[1]
    assert two.groups == (tuple(range(5)), tuple(range(5, 20)))
    assert tuple(two.supports) == (5, 15) and two.stable
    assert two.dispersion[1] == pytest.approx(.09853462, abs=1e-8)
    assert two.gap[1] < two.gap[2] - two.spread[2]
    assert two.optimal_groups == 3 and result.rank == 1


def test_cached_minima_with_tied_and_neighboring_costs():
    rng = np.random.default_rng(17)
    for n in range(4, 17):
        for values in ([0., 1., 2., 3.], [.1, .2, .3, np.nextafter(.3, 0)],
                       [np.spacing(0.), 1.e-300, 1., 1.e250]):
            upper = np.triu(rng.choice(values, size=(n, n)), 1)
            D = upper + upper.T
            _check(D, selection._hierarchy(D))


@pytest.mark.parametrize("large", [2.**1000, 1.e308])
def test_extreme_distances_keep_the_sign_of_a_subnormal_difference(large):
    # Three zero-distance pairs form first. The means of their two shortest
    # candidate links differ by less than the smallest representable value.
    D = np.full((6, 6), large)
    for i in range(0, 6, 2):
        D[i:i+2, i:i+2] = 0
    D[0, 2] = D[2, 0] = 2 * np.spacing(0.)
    D[0, 4] = D[4, 0] = np.spacing(0.)
    tree = selection._hierarchy(D)
    _check(D, tree)
    assert tree[0][-2].tolist() == [0, 4]


def test_range_of_custom_dispersions():
    D = (1 - np.eye(3)) * 1.e308
    stats = selection.consistency(np.eye(3), lambda _: D, 2, np.random.default_rng(5))
    np.testing.assert_allclose(stats["dispersion"], [1.e308, 5.e307, 0.])
    np.testing.assert_array_equal(stats["gap"], np.zeros(3))
    with pytest.raises(ArithmeticError, match="nonfinite dispersion"):
        selection._hierarchy((1 - np.eye(5)) * 1.e308)
