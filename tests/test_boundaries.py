"""Scientific decisions at rounding, missing data and reporting boundaries."""
from collections import UserList

import numpy as np
import pytest

import libretto as li
from libretto.optimizer import prepare
from libretto.selection import consistency, distances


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
        li.discover(np.array([[.14, .17, .14, .05]]).T, replicates=1, max_iter=1)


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


def test_inclusive_improvement_and_stability_and_small_total_warning(tmp_path):
    for value, alpha, rank, warning in [
        (.5, .5, 2, True), (.5, np.nextafter(.5, 0), 1, True), (np.nextafter(.5, 1), .5, 2, False)
    ]:
        x = np.full((2, 2), value)
        result = li.discover(x, seed=0, max_rank=2, replicates=1, max_iter=1,
                             initialization="flat", bootstrap=False, normalize=False,
                             burden_multiplier=None, selection="improvement", selection_alpha=alpha,
                             mean_threshold=1, min_threshold=1, retention_threshold=1)
        if value == alpha == .5:
            result = li.load(li.save(result, tmp_path / "equal"))
            assert li.verify(x, discovery=result).scope == "full"
        comparison, = result.selection.adjacent
        assert (comparison.p, comparison.tail) == (1., .5)
        assert result.rank == rank and result.selection.stable_ranks == (1, 2)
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
    run = li.discover_cohort(x, seed=1, max_rank=1, replicates=1, max_iter=1,
                             initialization="flat", burden_multiplier=None,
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
    result = li.discover_cohort(x, seed=0, min_rank=2, max_rank=2, replicates=3,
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
    x = np.diag([1e308]*2)
    run = li.discover(x, max_rank=1, replicates=2, seed=0, max_iter=1,
                      bootstrap=False, filter_multiplier=multiplier)
    result = li.load(li.save(run, tmp_path / "large"))
    assert result.retained == (0, 1)
    assert result.filter_evidence.mad == 0
    assert np.isfinite(result.filter_evidence.boundary)
    assert li.verify(x, discovery=result).scope == "full"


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


def test_nested_masks_in_draws_and_distance():
    masked = UserList([np.ma.array([0., 1.], mask=[False, True]), [1., 0.]])
    with pytest.raises(ValueError, match="supplied P"):
        li.fit(np.eye(2), 2, draws={"P": masked}, max_iter=1)
    with pytest.raises(ValueError, match="dissimilarities"):
        distances(np.eye(2), lambda x: masked)
    with pytest.raises(ValueError, match="reference 1"):
        consistency(np.eye(2), "cosine", 2, None, [np.ones((2, 2)), masked])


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
    result = li.discover(X, min_rank=2, max_rank=2, replicates=1, detail=True, **opts)
    restored = li.load(li.save(result, tmp_path / "result"))
    assert restored.fits[0].last_checked_objective == result.fits[0].last_checked_objective
    assert restored.settings.check_interval == interval
    assert "objective" not in restored.fits[0]


def test_metric_preflight_and_snapshot():
    from libretto.settings import recorded_settings

    def snapshot(param):
        metric = li.GapMetric("custom", "1", {"param": param}, lambda x: None)
        settings = li.validate_settings(dict(li.defaults(), gap_distance=metric), 2, 2)
        return recorded_settings(settings, "initial").gap_distance.parameters.param

    assert snapshot(np.ones(2)) == snapshot(np.ones(2))
    assert snapshot(np.ones((1, 2)).view(np.matrix)) == snapshot(np.ones((1, 2)))
    assert snapshot(np.ones(2)) != snapshot(np.ones((2, 1)))
    assert snapshot(np.ones((0, 2))) != snapshot(np.ones((0, 3)))
    assert snapshot(np.ones(2)) != snapshot(np.ones(2, dtype=np.float32))
    assert snapshot(np.ones(2)) != snapshot(np.array([1., 2.]))
    assert snapshot(True) != snapshot(1) != snapshot(1.)
    class SpecialTuple(tuple):
        pass

    for value in ({("x", "y"): 1}, {True: 1}, np.ones(1, dtype=object), np.inf, SpecialTuple()):
        with pytest.raises(ValueError, match="param"):
            snapshot(value)


def test_custom_metric_owned_across_both_passes(tmp_path):
    x = np.array([[3, 1, 3, 3], [1, 3, 1, 1]])
    p = np.array([[49, 15], [15, 49]]) / 64
    fits = {(k, r): dict(bootstrap=np.full_like(x, 2)) for k in (1, 2) for r in range(2)}
    for r in range(2):
        fits[2, r].update(P=p, U=np.zeros((2, 2)), V=np.zeros((4, 2)))
    original = np.ones((1, 2), dtype=np.float32)
    inputs = {1: [original]}
    seen = []

    def weighted(population, mapping):
        weights = mapping[1][0]
        seen.append(weights)
        assert weights.dtype == np.float32 and not weights.flags.writeable
        if mutate and len(seen) > 51:
            weights /= weights.sum()
        return distances(population * weights.T)

    metric = li.GapMetric("weighted", "1", {"mapping": inputs}, weighted)
    options = dict(seed=1, max_iter=3, min_iter=2, check_interval=1, replicates=2, max_rank=2,
                   draws={"initial": {"fits": fits}}, gap_distance=metric)
    mutate = True
    with pytest.raises(ArithmeticError, match="cleaned rank 2.*weighted.*read-only"):
        li.discover_cohort(x, **options)
    assert original.flags.writeable and original.tolist() == [[1, 1]]
    original[:] = 2
    seen.clear()
    mutate = False
    run = li.discover_cohort(x, **options)
    assert len(seen) == 102 and all(a is seen[0] for a in seen)
    assert not np.shares_memory(original, seen[0])
    loaded = li.load(li.save(run, tmp_path / "two"))
    assert loaded.initial.settings == loaded.cleaned.settings
    assert seen[0].tolist() == [[2, 2]]
    assert li.verify_cohort(x, discovery=loaded).cleaned.scope == "full"


def test_mutable_metric_list_change_cannot_complete():
    from scipy.spatial.distance import pdist, squareform

    x = [[26, 10, 50, 4], [52, 70, 58, 46], [27, 89, 32, 83], [44, 39, 69, 97]]
    original = [100., 1., 1., 1.]

    def weighted(population, weights):
        weights[:] = np.sqrt(weights).tolist()
        return squareform(pdist(population.T * weights))

    metric = li.GapMetric("mutable", "1", {"weights": original}, weighted)
    with pytest.raises(ValueError, match="initial.*mutable.*parameters changed"):
        li.discover(x, seed=3, max_rank=2, replicates=2, max_iter=1, gap_distance=metric)
    assert original == [100., 1., 1., 1.]


def test_gap_scales_and_spread_failure():
    from scipy.spatial.distance import pdist, squareform

    x = [[26, 10, 50, 4], [52, 70, 58, 46], [27, 89, 32, 83], [44, 39, 69, 97]]

    def scaled(scale):
        metric = li.GapMetric("scaled", "1", {"scale": scale},
                              lambda p, scale: scale * squareform(pdist(p.T)))
        return li.discover(x, seed=1, max_iter=4, replicates=3, max_rank=2,
                           filter=None, gap_distance=metric)

    reference = scaled(1.)
    assert np.any(reference.ranks[1].spread > 0)
    for scale in (2.**500, 2.**-500):
        result = scaled(scale)
        assert result.rank == reference.rank
        assert result.ranks[1].optimal_groups == reference.ranks[1].optimal_groups
        for key in ("spread", "gap"):
            np.testing.assert_allclose(result.ranks[1][key]/scale, reference.ranks[1][key],
                                       rtol=1e-12, atol=0)
    for scale in (2.**600, 2.**-600):
        with pytest.raises(ArithmeticError, match="initial rank 2: .*spread"):
            scaled(scale)
