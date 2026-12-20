"""Scientific decisions at rounding, missing data and reporting boundaries."""
from collections import UserList

import numpy as np
import pytest

import libretto as li
from libretto.optimizer import prepare

CATALOG = np.array([[.8, .2], [.2, .8]])


def test_fractional_totals_before_resampling():
    class Draw:
        def multinomial(self, n, p):
            assert n == 10
            np.testing.assert_array_equal(p, np.array([1.1, 1.2, 1.7, 2.5, 1.3, 2.7]) / 10.5)
            return [1, 2, 1, 2, 2, 2]
    X = np.array([[2.7, 1.2, 0., 1.7, 2.5, 1.3, 1.1]]).T
    Y = prepare(X, dict(li.defaults(), normalize=True, burden_multiplier=None), Draw())
    np.testing.assert_array_equal(Y[:, 0], np.array([2, 2, 0, 1, 2, 2, 1]) / 10)
    with pytest.raises(ValueError, match="round to zero"):
        li.discover(np.array([[.14, .17, .14, .05]]).T, catalog=np.eye(4), replicates=1, max_iter=1)


def test_resampling_neighbors_and_screen_denominators(tmp_path):
    settings = dict(li.defaults(), burden_multiplier=None)
    for tie in (.5, 1.5, 2.5):
        values = np.array([[np.nextafter(tie, 0), tie, np.nextafter(tie, 3), 1.]])
        drawn = prepare(values, settings, None)
        assert drawn.tolist() == [[int(tie), round(tie), int(tie) + 1, 1]]
    counts = np.array([[2.7, 1.2, 0., 1.7, 2.5, 1.3, 1.1]] * 4).T
    H = [[0, 0, 11, 154]]
    screen = li.screen(counts, H)
    d = li.load(li.save(screen, tmp_path / "screen")).diagnostics
    assert d.evidence == li.screen(counts[::-1], H).diagnostics.evidence
    assert d.evidence == li.screen([[10.5] * 4], H).diagnostics.evidence


def test_unequal_gini_at_rounded_gate():
    screen = li.screen([[100]*5], [[1, 2, 3, 11, 55]])
    assert tuple(r.position for r in screen.proposed) == (4,)


def test_inclusive_stability_and_small_total_warning(tmp_path):
    for value, warning in ((.5, True), (np.nextafter(.5, 1), False)):
        x = np.full((2, 2), value)
        result = li.discover(x, catalog=CATALOG, seed=0, max_rank=2, replicates=1, max_iter=1,
                             bootstrap=False, normalize=False, burden_multiplier=None,
                             mean_threshold=1, min_threshold=1, retention_threshold=1)
        if value == .5:
            result = li.load(li.save(result, tmp_path / "equal"))
            assert li.verify(x, discovery=result).scope == "full"
        assert result.rank == 1 and result.selection.stable_ranks == (1, 2)
        for row in result.ranks:
            assert row.mean_silhouette == row.min_silhouette == row.retained_fraction == 1
        assert any("small totals" in w for w in result.warnings) is warning


def test_gini_decrease_equal_to_boundary_stops_after_first_proposal(tmp_path):
    r = li.screen([[512]*9], [[4, 7, 7, 7, 7, 8, 8, 12, 256]])
    assert r.diagnostics.evidence[0].tests[1].decrease == .05
    assert tuple(p.position for p in r.proposed) == (8,)

    first = np.array([1]*6 + [50, 3359])
    x = np.stack([first, 3360-first])
    draw = {"bootstrap": [[3255]*8, [105]*8]}
    run = li.discover_cohort(x, catalog=CATALOG, seed=1, max_rank=1, replicates=1, max_iter=1,
                             burden_multiplier=None,
                             draws={"initial": {"fits": {(1, 0): draw}}})
    saved = li.load(li.save(run, tmp_path / "threshold"))
    trace = saved.diagnostics.screen.evidence[0]
    assert trace.tests[1].decrease == .05 and not trace.tests[1].accepted
    assert trace.proposals == (7,) and saved.final.positions == tuple(range(7))
    assert li.verify_cohort(x, discovery=saved).cleaned.scope == "full"


def test_three_identical_profiles_do_not_change_screen(tmp_path):
    x = np.array([[28, 29, 30, 1], [16, 15, 14, 43]])
    p = np.array([[14, 8], [8, 14]]) / 22
    draw = dict(P=p, U=np.zeros((2, 2)), V=np.zeros((4, 2)))
    result = li.discover_cohort(x, catalog=CATALOG, seed=0, min_rank=2, max_rank=2, replicates=3,
                                bootstrap=False, min_iter=2, max_iter=3, check_interval=1,
                                detail=True, draws={"initial": {"fits": {(2, i): draw for i in range(3)}}})
    saved = li.load(li.save(result, tmp_path / "identical"))
    assert saved.initial.converged == 3
    for fit in saved.initial.fits:
        np.testing.assert_array_equal(fit.W, p)
    np.testing.assert_array_equal(saved.initial.W, p)
    assert saved.initial.H[1, 0] == 0 and saved.cleaned is None
    assert not saved.proposed and not saved.removed
    assert li.verify_cohort(x, discovery=saved).initial.scope == "full"


@pytest.mark.parametrize("multiplier", [0., 5.])
def test_finite_extreme_filter_evidence(multiplier, tmp_path):
    x = np.diag([1e296]*2)
    run = li.discover(x, catalog=CATALOG, max_rank=1, replicates=2, seed=0, max_iter=1,
                      bootstrap=False, filter_multiplier=multiplier)
    result = li.load(li.save(run, tmp_path / "large"))
    assert result.retained == (0, 1)
    assert result.filter_evidence.mad == 0
    assert np.isfinite(result.filter_evidence.boundary)
    assert li.verify(x, discovery=result).scope == "full"


def test_unrepresentable_held_out_loss_cannot_select_a_rank():
    with pytest.raises(ArithmeticError, match="initial rank 1: nonfinite held-out channel deviance"):
        li.discover(np.diag([1e308]*2), catalog=CATALOG, max_rank=1, replicates=2,
                    seed=0, max_iter=1, bootstrap=False)


def test_extreme_projection_stops_before_positive_observation_is_lost():
    d = 2.**-15
    w = np.array([[.25, .25-d], [.5, .5], [.25, .25+d]])
    y = np.tile(w.sum(axis=1)[:, None], 4)
    x = np.array([[0.]*4, [1e100]*4, [1e-226]*3 + [3.2e-225]])
    # On the original scale the second coefficient is positive and concentrated.
    control = li.screen(x, [x[2] / (2*d)])
    assert tuple(p.position for p in control.proposed) == (3,)
    with pytest.raises(ArithmeticError, match="sample 0, components .*positive channel 2"):
        li.fit(y, 2, X=x, seed=0, max_iter=1,
               draws=dict(P=w, U=np.zeros((2, 2)), V=np.zeros((4, 2))))


def test_nested_masks_in_draws():
    masked = UserList([np.ma.array([0., 1.], mask=[False, True]), [1., 0.]])
    with pytest.raises(ValueError, match="supplied P"):
        li.fit(np.eye(2), 2, draws={"P": masked}, max_iter=1)


@pytest.mark.parametrize("interval", [1, 2, 3, 10])
def test_last_check_and_detailed_save(tmp_path, interval):
    X = [[6, 2], [2, 6]]
    opts = dict(seed=1, max_iter=3, min_iter=4, check_interval=interval)
    fit = li.fit(X, 2, **opts)
    # Compare the actual terminal states even when the iteration cap falls
    # between scheduled convergence tests.
    expected = li.fit(X, 2, **(opts | dict(check_interval=1)))
    reread = li.load(li.save(fit, tmp_path / "fit"))
    assert "objective" not in reread
    assert reread.last_checked_objective == expected.last_checked_objective
    assert reread.iterations == 3 and not reread.converged
    result = li.discover(X, catalog=CATALOG, min_rank=2, max_rank=2, replicates=1, detail=True, **opts)
    restored = li.load(li.save(result, tmp_path / "result"))
    assert restored.fits[0].last_checked_objective == result.fits[0].last_checked_objective
    assert restored.settings.check_interval == interval
    assert "objective" not in restored.fits[0]
