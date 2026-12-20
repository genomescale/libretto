"""Independent checks of the sparse forward KL optimizer."""
from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import rel_entr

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


def test_catalog_and_channel_dimensions_are_not_capped_at_benchmark_sizes():
    w, loss, _, _ = solve(np.eye(103), np.full(103, 1 / 103), .01)
    assert np.all(w > 0.) and loss < 1e-12
