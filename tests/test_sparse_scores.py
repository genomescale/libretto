"""Independent projection and sparse-search controls for Libretto §§3–4."""
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import libretto as li
from intermezzo import numerics
from libretto import fitting


def score(x, z):
    q = np.maximum(z / z.sum(), 1e-16)
    return (x / x.sum()) @ np.log(q / q.sum())


def check_moves(result, *expected):
    moves = result.diagnostics.fits[0].moves
    assert tuple(move[:2] for move in moves) == expected
    for action, _, change in moves:
        assert change < result.cutoff if action == "delete" else change > result.cutoff


def basis(n):
    a = .375 - n * 2.**-54
    return np.array([[a, .5, 0], [1-a, 0, 1], [0, .5, 0]])


def reduced_fit(C, x):
    # Closed form of the two normal equations, using the stored floats.
    a, b = map(Fraction, C[:2, 0])
    i, j, k = map(int, x[:3])
    u = (2*(a*i + b*j) - a*(i+k)) / (a*a + 2*b*b)
    v = i + k - a*u
    assert u > 0 and v >= 0
    return np.array([float(u), float(v)])


@pytest.mark.parametrize("i,j,n,cutoff", [
    (47278, 78808, 0, .001), (553, 933, 0, .1),  # Exactly zero after deletion.
    (39628, 66058, 304, .001), (38257, 63773, 656, .001),
    (14095, 23503, 704643816, .001),  # Loss only 3.8e-13 above cutoff.
])
def test_deletion_with_a_rare_occupied_channel(i, j, n, cutoff):
    x, C = np.array([i, j, 5]), basis(n)
    u = (i-5) / C[0, 0]
    expected = np.array([u, 10, j - C[1, 0]*u])
    assert_allclose(C @ expected, x)
    # Each of the three possible deletions has a known projection.
    z = C[:, :2] @ reduced_fit(C, x)
    for reduced in [np.array([(i+5)/2, j, (i+5)/2]), np.array([i, j, 0]), z]:
        assert score(x, x) - score(x, reduced) > cutoff
    for order, factor in [(slice(None), 1), (slice(None, None, -1), 1), (slice(None), 3)]:
        result = li.refit(x[order]*factor, C[order], cutoff=cutoff, draws=0)
        check_moves(result)
        assert result.selected == ((0, 1, 2),)
        assert_allclose(result.H[:, 0], expected*factor, rtol=1e-10)


@pytest.mark.parametrize("i,j,n", [(10324, 17218, 656), (10513, 17533, 724),
                                   (13756, 22938, 4096), (17995, 30003, 39259)])
def test_starting_magnitude_matters_even_with_both_signs_correct(i, j, n):
    x, C = np.array([i, j, 5]), basis(n)[:, :2]
    h = reduced_fit(C, x)
    assert h[1] > 0
    loss = score(x, C @ h) - score(x, C[:, 0])
    result = li.fit(x, C)
    if loss < result.cutoff:
        check_moves(result, ("delete", 1))
        assert_allclose(result.diagnostics.fits[0].moves[0][2], loss, atol=2e-15, rtol=0)
        assert result.selected == ((0,),)
    else:
        check_moves(result)
        assert_allclose(result.H[:, 0], h, rtol=1e-12, atol=0)


@pytest.mark.parametrize("i,j,n,order", [(50257, 83773, 536, (3, 2, 1)),
                                         (38527, 64223, 564, (3,))])
def test_competing_deletions(i, j, n, order):
    x = np.array([i, j, 5, 4])
    C = np.eye(4)
    C[:3, :3] = basis(n)
    # Column 3 fits the fourth channel independently of the first three.
    lose_two = np.r_[C[:3, :2] @ reduced_fit(C, x), 4]
    lose_three = np.r_[x[:3], 0]
    assert score(x, lose_three) > score(x, lose_two)
    check_moves(li.fit(x, C), *(("delete", j) for j in order))


@pytest.mark.parametrize("counts,d,order", [
    ([3, 2, 1], [2e-16]*3, (1, 2)),
    ([1, 3, 6], [6.2745e-12, 5e-13, 2.1e-13], (0,)),
    ([1, 2, 3], [1.2998e-14, 2e-13, 4e-13], (0,)),
])
def test_orthogonal_weak_overlap(counts, d, order):
    C = np.vstack([np.diag(d), np.diag(1 - np.array(d))])
    x = np.array(counts + [0]*3)
    h = (C.T @ x) / (C*C).sum(axis=0)
    for perm, scale in [(np.arange(6), 1), ([3, 4, 5, 0, 1, 2], 1), (np.arange(6), 3)]:
        result = li.refit(scale*x[perm], C[perm], draws=0)
        check_moves(result, *(("delete", j) for j in order))
        expected = h.copy()
        for _, j, loss in result.diagnostics.fits[0].moves:
            prior = score(x, C @ expected)
            expected[j] = 0
            assert_allclose(loss, prior - score(x, C @ expected), rtol=0, atol=2e-14)
        assert_allclose(result.H[:, 0], scale*expected, atol=0, rtol=1e-13)

def test_known_optimum_with_dense_coverage_and_an_orthogonal_residual():
    tail = np.repeat([2, 1], [35, 58])
    C = np.array([[96, 32, 0, *tail], [112, 0, 16, *tail]]).T / 256
    x = np.array([83, 71, 91, *tail])
    assert_array_equal(C.T @ (x - 256*C[:, 0]), [0, 0])
    for target, catalog, h in [(x, C, 256), (3*x, C, 768), (x[::-1], C[::-1], 256)]:
        result = li.refit(target, catalog, draws=0)
        check_moves(result)
        assert_array_equal(result.H[:, 0], [h, 0])


def test_adding_an_inactive_reference_and_returning_to_the_full_basis():
    x = np.array([2, 5, 6])
    C = np.array([[.7, .8], [.3, 0], [0, .2]])
    for target, catalog, h in [(x, C, 5), (3*x, C, 15), (x[::-1], C[::-1], 5)]:
        result = li.refit(target, catalog, draws=0)
        check_moves(result)
        assert_allclose(result.H[:, 0], [h, 0])

    result = li.fit([1, 5, 3], [[.6, .6], [.4, 0], [0, .4]])
    check_moves(result, ("delete", 1))
    assert_allclose(result.H[:, 0], [5, 0])

    # After deleting the independent count, adding 1 no longer restores
    # the initial support. Its exact gain is still zero by the same KKT test.
    D = np.pad(C, ((0, 1), (0, 1)))
    D[3, 2] = 1
    result = li.fit(np.r_[2048*x, 1], D)
    check_moves(result, ("delete", 2))
    assert_allclose(result.H[:, 0], [10240, 0, 0])


@pytest.mark.parametrize("cutoff", [0, 1e-16, .001])
def test_disjoint_additions(cutoff):
    d = 2**-33
    c = np.array([.6+d, .3-d, .1, 0])
    e = np.eye(4)
    C = np.column_stack([[.6, .3, .1, 0], c / c.sum(), e[3]])
    x = np.array([2, 5, 9, 0])
    for counts, catalog in [([50, 49, 7, 0], C), (x, np.column_stack([x/16, e[3], e[0]]))]:
        result = li.fit(counts, catalog, cutoff=cutoff)
        check_moves(result)
        assert result.selected == ((0,),)


def test_disjoint_addition_after_leaving_the_full_optimum():
    # After the deletion, adding 2 does not restore the initial support.
    C = np.array([[11, 14, 0], [0, 7, 0], [7, 16, 0], [0, 0, 1]]) / [18, 37, 1]
    result = li.fit([11, 5, 6, 0], C, cutoff=0)
    check_moves(result, ("delete", 0))
    assert result.selected == ((1,),)


def test_connections_follow_selection_even_when_reported_exposures_agree():
    e = np.eye(96)
    C = li.Matrix(np.column_stack([(e[0]+e[1]+2*e[2])/4, e[3], e[4], e[0]]),
                  cols=["A", "B", "SBS2", "SBS13"], channel_system="SBS96")
    r = li.fit(np.r_[1, 1, 2, 5, np.zeros(92)], C, connections=True, cutoff=0)
    check_moves(r)
    assert r.selected == (("A", "B"),)
    assert r.diagnostics.fits[0].restored == ()
    assert_allclose(r.H[:, 0], [4, 5, 0, 0])


def test_projection_failures_remain_visible(monkeypatch):
    C = np.array([[.7, .8], [.3, 0], [0, .2]])
    solve = fitting.nnls

    def fail_trial(M, x, **kwargs):
        if not kwargs["check_support"]:
            raise ArithmeticError("failed changed basis")
        return solve(M, x, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(fitting, "nnls", fail_trial)
        with pytest.raises(ArithmeticError, match=r"fit target 0.*subset \(0, 1\).*failed changed"):
            li.fit([2, 5, 6], C)

    def fail_refinement(*args):
        raise ArithmeticError("unresolved refinement")

    monkeypatch.setattr(numerics, "_refine", fail_refinement)
    with pytest.raises(ArithmeticError, match=r"fit target 0.*subset \(0, 1\).*unresolved"):
        li.fit([38257, 63773, 5], basis(656))


def test_realized_draws_follow_two_column_projection(tmp_path):
    C = np.array([[.7, .8], [.3, 0], [0, .2]])
    a, b = np.vectorize(Fraction)(C).T
    aa, ab, bb = a@a, a@b, b@b
    det = aa*bb - ab*ab

    def expected(x):
        # Enumerate the two singletons and the unconstrained solution.
        r, s = a @ x.tolist(), b @ x.tolist()
        u, v = (bb*r-ab*s)/det, (aa*s-ab*r)/det
        left, right = np.array([float(r/aa), 0]), np.array([0, float(s/bb)])
        if v <= 0:
            return left
        if u <= 0:
            return right
        both = np.array([float(u), float(v)])
        best = max([right, left], key=lambda h: score(x, C @ h))
        return best if score(x, C @ both) - score(x, C @ best) < .001 else both

    result = li.refit([2, 5, 6], C, seed=1, draws=100, retain_draws=True)
    r = li.load(li.save(result, tmp_path / "draws")).bootstrap
    h = np.stack([expected(x) for x in r.draws.counts[0]])
    assert_allclose(r.draws.exposures[0], h, rtol=1e-12, atol=0)
    assert_array_equal(r.frequencies[:, 0], (h > 0).mean(axis=0))
    assert_allclose(r.intervals.exposures[:, :, 0], np.quantile(h, [.025, .975], axis=0))


def test_cleanup_follows_selection():
    x = np.r_[47278, 78808, 5, np.zeros(93)]
    C = np.pad(basis(0), ((0, 93), (0, 0)))
    result = li.match(x / x.sum(), C, channel_system="SBS96")
    assert result.selected == ((0, 1, 2),)
    assert result.direct == ((0,),)
    assert [r.reference for r in result.diagnostics.fits[0].removals] == [1, 2]


def test_active_training_panel_survives_calibration_reload(tmp_path):
    pytest.importorskip("cornetto")
    C = basis(0)
    x = np.array([[47278], [78808], [5]])
    # One grid point fixes the cutoffs. A single mean profile offers all three.
    r = li.calibrate(x, C, W=C.mean(axis=1, keepdims=True), grid=[.001], cleanup=False)
    loaded = li.load(li.save(r, tmp_path / "training"))
    assert loaded.positive_trainers == (1, 1, 1)
    assert loaded.active_panel == loaded.panel == (0, 1, 2)
