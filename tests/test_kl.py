"""Independent checks of the sparse forward KL optimizer."""
from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import rel_entr

from libretto import _kl
from libretto._kl import solve


def exhaustive(catalog, p, penalty):
    """Compare against direct simplex fits on all faces, including their boundaries."""
    best = np.inf
    for size in range(1, catalog.shape[1] + 1):
        for ids in combinations(range(catalog.shape[1]), size):
            C = catalog[:, ids]

            def objective(w):
                q = C @ w
                return rel_entr(p, q).sum(), -(p / q) @ C

            w = np.full(size, 1 / size)
            if size > 1:
                fit = minimize(objective, w, jac=True, method="SLSQP", bounds=[(0, 1)] * size,
                               constraints={"type": "eq", "fun": lambda x: x.sum() - 1},
                               options={"ftol": 1e-13, "maxiter": 250})
                assert fit.success
                w = fit.x / fit.x.sum()
            best = min(best, objective(w)[0] + penalty * size)
    return best


@pytest.mark.parametrize("penalty", [0., .001, .01])
def test_global_fit_agrees_with_all_subsets(penalty):
    rng = np.random.default_rng(35222)
    for size in (4, 5, 6):
        C = rng.dirichlet(np.ones(8), size).T
        p = rng.multinomial(200, C.mean(axis=1)) / 200
        w, kl, gap, visits = solve(C, p, penalty)
        assert 1 <= visits <= 2**size - 1
        assert 0 <= gap <= 1e-8
        assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-12
        assert abs(kl - rel_entr(p, C @ w).sum()) < 1e-12
        assert abs(kl + penalty * np.count_nonzero(w) - exhaustive(C, p, penalty)) <= gap + 1e-10


def test_pruning_keeps_the_optimal_two_reference_support():
    # Every pair costs at least 2λ, attained by the first two columns.
    # The only feasible singleton costs more. A discount of 1.5λ would
    # prune the optimal pair despite reporting a gap near 1e-11.
    C = np.array([[1., 0., .577], [0., 1., .421], [0., 0., .002]])
    p = np.array([.5, .5, 0.])
    assert rel_entr(p, C[:, 2]).sum() + .01 > .02
    w, loss, _, _ = solve(C, p, .01)
    np.testing.assert_allclose(w, [.5, .5, 0.], atol=1e-10, rtol=0)
    assert loss + .01 * np.count_nonzero(w) == pytest.approx(.02, abs=1e-12)


@pytest.mark.parametrize("gap", [-1e-12, 1e-7, np.inf, np.nan])
def test_uncertified_fit_is_rejected_even_at_perfect_reconstruction(monkeypatch, gap):
    p = np.array([.5, .5])
    monkeypatch.setattr("libretto._kl._search", lambda *args: (p, gap, 1))
    with pytest.raises(ArithmeticError, match="certify"):
        solve(np.eye(2), p, .001)


def test_visit_count_matches_distinct_projected_supports(monkeypatch):
    supports = set()
    project = _kl._project

    def track(profiles, p, allowed, *args):
        supports.add(allowed.tobytes())
        return project(profiles, p, allowed, *args)

    monkeypatch.setattr(_kl, "_project", track)
    rng = np.random.default_rng(91)
    catalogs = [np.eye(3), np.repeat(np.eye(3), 2, axis=1),
                rng.dirichlet(np.ones(3), size=6).T]
    for c in catalogs:
        for penalty in (0., .001, .3):
            supports.clear()
            *_, visits = solve(c, [.2, .3, .5], penalty)
            assert visits == len(supports)


def test_equal_scores_prefer_smaller_support_then_catalog_order():
    C = np.array([[.6, .2, .6], [.3, .3, .3], [.1, .5, .1]])
    p = np.array([.56, .30, .14])
    tie = rel_entr(p, C[:, 0]).sum()
    for penalty in (.01, tie):
        np.testing.assert_array_equal(solve(C, p, penalty)[0], [1., 0., 0.])
    np.testing.assert_allclose(solve(C, p, .001)[0], [.9, .1, 0.], rtol=0, atol=1e-8)


def test_unpenalized_zero_can_win_the_sparse_search():
    C = np.array([[.8, .1, .42], [.1, .8, .42], [.1, .1, .16]])
    p = np.array([.45, .45, .1])
    np.testing.assert_allclose(solve(C, p, 0.)[0], [.5, .5, 0.], rtol=0, atol=1e-8)
    np.testing.assert_array_equal(solve(C, p, .02)[0], [0., 0., 1.])


def test_zero_channels_keep_original_column_masses_and_require_coverage():
    # Renormalizing after dropping the zero channel would make these a tie.
    C = np.array([[.1, .4], [.1, .4], [.8, .2]])
    p = np.array([.5, .5, 0.])
    w, kl, *_ = solve(C, p, .01)
    np.testing.assert_array_equal(w, [0., 1.])
    assert abs(kl + np.log(.8)) < 1e-12
    for penalty in (0., .01):
        with pytest.raises(ValueError, match="infeasible"):
            solve(np.eye(3)[:, :1], p, penalty)


def test_rare_occupied_channel_retains_sole_covering_reference():
    for rare in (1e-5, 1e-7, 1e-9, 1e-11):
        p = np.array([.6, .4 - rare, rare])
        w, kl, gap, _ = solve(np.eye(3), p, .01)
        assert np.all(w > 0.) and kl <= gap <= 1e-8


@pytest.mark.parametrize("tiny", [1e-308, 1e-310, np.nextafter(0., 1.)])
def test_extreme_positive_catalog_probabilities(tiny):
    # One occupied channel has mass tiny for every feasible optimum in
    # cases 1 and 3. In case 2 a different reference fits perfectly.
    loss = np.log(.5) - .5 * np.log(tiny)
    for c, p, expected, expected_loss in [
        ([[tiny, 0.], [1., 1.]], [.5, .5], [1., 0.], loss),
        ([[1., .5], [tiny, .5]], [.5, .5], [0., 1.], 0.),
        ([[tiny, tiny], [1., 0.], [0., 1.]], [.5, .3, .2], [.6, .4], loss),
        ([[tiny, .5, 0.], [1., .5, 1.]], [.5, .5], [0., 1., 0.], 0.),
    ]:
        original = np.asfortranarray(c)
        w, kl, gap, _ = solve(original, p, .001)
        np.testing.assert_array_equal(original, c)
        np.testing.assert_allclose(w, expected, atol=1e-10, rtol=0)
        assert kl == pytest.approx(expected_loss, abs=1e-11)
        assert 0 <= gap <= 1e-8


def test_subnormal_mixture_can_be_smaller_than_the_minimum_float():
    tiny = np.nextafter(0., 1.)
    # Both references are needed. The mixture has mass 0.25*tiny at
    # channel zero, below the representable range, but KL remains finite.
    w, loss, gap, _ = solve([[tiny, 0.], [1., 0.], [0., 1.]], [.125, .125, .75], .001)
    np.testing.assert_allclose(w, [.25, .75], atol=1e-10, rtol=0)
    assert loss == pytest.approx(.25 * np.log(.5) - .125 * np.log(tiny), abs=1e-11)
    assert 0 <= gap <= 1e-8


def test_catalog_and_channel_dimensions_are_not_capped_at_benchmark_sizes():
    w, loss, _, _ = solve(np.eye(103), np.full(103, 1 / 103), .01)
    assert np.all(w > 0.) and loss < 1e-12
