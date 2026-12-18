"""Strictly positive assignments on almost parallel columns."""
import numpy as np
import pytest

import libretto as li
from libretto import numerics


def test_refinement_moves_to_first_boundary_when_multiple_coefficients_go_negative():
    # Dropping all nonpositive trial coefficients cycles through supports
    # (0,), (0,3), (0,1,3), (1,), (1,2), (0,1,2), (0,).
    columns = np.array([[22, 21, 26, 13], [19, 25, 1, 26],
                        [16, 10, 29, 3], [199, 200, 200, 214]])
    target = np.array([21, 26, 12, 197])
    h = numerics._refine(columns / 256, target, np.array([1., 0., 0., 0.]), [])
    # Check the independent two-column solution and its exact KKT conditions.
    numerator, denominator = np.array([56626944, 694803200, 0, 0]), 2973923
    gradient = columns.T @ (columns @ numerator - 256 * denominator * target)
    np.testing.assert_array_equal(gradient[:2], [0, 0])
    assert (gradient[2:] > 0).all()
    np.testing.assert_array_equal(h, numerator / denominator)


def test_refinement_drops_tied_boundary_hits_only():
    previous = {0: 2, 1: 4, 2: 4}
    boundary = numerics._first_boundary((0, 1, 2, 3), previous, [-1, -2, -1, 1])
    assert set(boundary) == {2, 3}
    assert boundary[2] == boundary[3] > 0


@pytest.mark.parametrize("d", [2**-15, 2**-29, 2**-40])
def test_near_parallel_profile_exact_zero(d):
    a = np.array([[.5, .5+d], [.5, .5-d]])
    x = np.ones(2)
    h, z = numerics.nnls(a, x)
    np.testing.assert_array_equal(h, [2, 0])
    np.testing.assert_array_equal(z, x)
    np.testing.assert_array_equal(li.fit(x, a, cutoff=0).H[:, 0], [2, 0])


def test_nonzero_residual_orthogonal_to_both_columns():
    d = 2**-26
    a = np.array([[.25, .25+d], [.25, .25-d], [.5, .5]])
    x = np.array([3., 3., 3.])
    np.testing.assert_array_equal(a.T @ (x - a @ [8, 0]), [0, 0])
    for scale in (2.**-100, 1., 2.**100):
        h = li.fit(x * scale, a, cutoff=0).H[:, 0]
        np.testing.assert_array_equal(h, [8 * scale, 0])


def test_excluded_variable_with_roundoff_sized_gradient_must_enter(monkeypatch):
    d = 2**-50
    a = np.array([[.5, .5+d], [.5, .5-d]])
    x = a[:, 0] + a[:, 1]
    # Start with the optimum on column zero alone. The remaining gradient
    # is of order d², yet the unique full solution uses both columns equally.
    monkeypatch.setattr(numerics, "_project", lambda M, x: (np.array([2., 0.]), 0.))
    h, z = numerics.nnls(a, x)
    np.testing.assert_array_equal(h, [1, 1])
    np.testing.assert_array_equal(z, x)


def test_duplicate_profiles_report_alternative_support():
    a = np.array([[.25, .25], [.75, .75]])
    alternatives = []
    h, z = numerics.nnls(a, a[:, 0], alternatives=alternatives)
    active = np.flatnonzero(h)
    assert active.size == 1
    assert alternatives == [(1 - active[0],)]
    np.testing.assert_array_equal(z, a[:, 0])
    np.testing.assert_array_equal(numerics.nnls(a, a[:, 0]), (h, z))


def _connected(first, second):
    return li.Matrix(np.pad(np.column_stack((first, second)), ((0, 94), (0, 0))),
                     cols=["SBS2", "SBS13"], channel_system="SBS96")


def test_near_parallel_bootstrap_follows_analytic_support():
    d = 2**-15
    catalog = _connected([.5, .5], [.5+d, .5-d])
    result = li.refit(np.r_[1, 1, np.zeros(94)], catalog, connections=True,
                      seed=1, draws=100, retain_draws=True)
    assert result.H[1, 0] == 0
    sampled = result.bootstrap.draws
    expected = sampled.counts[0, :, 0] > 1
    np.testing.assert_array_equal(sampled.positive[0, :, 1], expected)
    assert result.bootstrap.frequencies[1, 0] == expected.mean()


def test_same_count_draws_cross_the_boundary_only_at_the_tie():
    indicators = []
    for d in (0., 2**-41):
        catalog = _connected([7/8+d, 1/8-d], [1/8, 7/8])
        result = li.refit(np.r_[448, 64, np.zeros(94)], catalog, connections=True,
                          draws=100, seed=1, retain_draws=True)
        sampled = result.bootstrap.draws
        y = sampled.counts[0, :, 1]
        if d == 0:
            baseline = y
        else:
            np.testing.assert_array_equal(y, baseline)
        positive = sampled.positive[0, :, 1]
        np.testing.assert_array_equal(positive, y / 512 > 1/8 - d)
        indicators.append(positive)
    np.testing.assert_array_equal(indicators[0] ^ indicators[1], baseline == 64)
    if np.__version__ == "2.5.5":
        assert [int(v.sum()) for v in indicators] == [43, 48]
