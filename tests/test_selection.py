"""Rank-level evidence and decisions from Libretto §§5–7 and 10–11."""

from itertools import permutations

import numpy as np
import pytest

from libretto.optimizer import run_fit
from libretto.selection import (
    _cut, _hierarchy, assignment, compare, consistency, distances, group_profiles, retain,
    select_rank, summarize_rank,
)
from libretto.settings import defaults


def options(**kw):
    return dict(defaults(), **kw)


def test_full_and_masked_mann_whitney_and_strict_threshold():
    lower, higher = np.arange(1, 6), np.arange(11, 16)
    assert compare(higher, lower)[0] == pytest.approx(1/252)
    assert compare(lower, higher)[0] == 1
    assert compare(higher, lower, 100)[1] == 0.5
    assert compare(np.ones(3), np.ones(4)) == (1, 0.5)
    fits = [dict(total_error=x.sum(), sample_errors=x) for x in (lower, higher, lower)]
    kept, evidence = retain(fits, options(filter="distribution", tail_percentile=100))
    assert kept == [0, 2]
    assert evidence["reference"] == 0
    with pytest.raises(ArithmeticError, match="no retained"):
        retain(fits, options(filter="distribution", filter_alpha=1))
    assert retain(fits[1:2], options(filter="distribution", filter_alpha=1))[0] == [0]


def test_mad_relative_and_disabled_filters():
    fits = [dict(total_error=t) for t in [1, 1, 1, 4, 6]]
    assert retain(fits, options())[0] == [0, 1, 2]
    assert retain(fits, options(filter="relative", filter_multiplier=3))[0] == [0, 1, 2, 3]
    assert retain(fits, options(filter=None))[0] == list(range(5))
    fits[0]["total_error"] = 0
    assert retain(fits, options(filter="relative"))[0] == [0]


def test_filter_midpoint_and_unrepresentable_boundary():
    tiny = np.nextafter(0., 1.)
    _, evidence = retain([dict(total_error=tiny)]*2, options())
    assert evidence["median"] == evidence["boundary"] == tiny
    with pytest.raises(ArithmeticError, match="nonfinite relative"):
        retain([dict(total_error=1e308)]*2, options(filter="relative"))
    with pytest.raises(ArithmeticError, match="nonfinite mad"):
        retain([dict(total_error=x) for x in (1., 1e308)], options())


def test_tied_hierarchy_and_alignment_reference():
    W = np.array([[1, 2, 3, 5, 5], [1, 3, 3, 3, 6],
                  [4, 2, 2, 2, 6], [6, 3, 3, 1, 3]]).T / 16
    D = distances(W)
    np.testing.assert_array_equal(D[np.triu_indices(4, 1)] * 64, [3, 10, 23, 6, 19, 8])
    merges, dispersion = _hierarchy(D)
    assert _cut(merges, 2) == [[0, 1, 2], [3]]
    assert dispersion[1] == pytest.approx(19/192)
    groups, scores = group_profiles(W, 2, "hierarchical")
    assert groups == [[0, 1, 2], [3]]
    assert scores[1] == 0
    assert scores.mean() != np.average(scores, weights=[3, 1])
    for method in ("first", "mst"):
        assert group_profiles(W, 2, method)[0] == [[0, 2], [1, 3]]
    points = np.array([0., 1., 4., 5.])
    merges, dispersion = _hierarchy(np.abs(points[:, None] - points[None, :]))
    assert _cut(merges, 3) == [[0, 1], [2], [3]]
    np.testing.assert_array_equal(dispersion, [4.5, 1., 0.5, 0.])


def test_cached_minima_against_direct_merges():
    rng = np.random.default_rng(13)
    for n in range(3, 18):
        D = rng.integers(1, 10, size=(n, n)).astype(float)
        D = D + D.T
        np.fill_diagonal(D, 0)
        merges, dispersion = _hierarchy(D)
        groups = {i:[i] for i in range(n)}
        for step, (left, right) in enumerate(merges):
            p = min((D[np.ix_(a, b)].mean(), i, j)
                    for i, a in groups.items() for j, b in groups.items() if i < j)
            assert D[np.ix_(groups[left], groups[right])].mean() == pytest.approx(p[0])
            groups[left].extend(groups.pop(right))
            observed = sum(D[np.ix_(g, g)].sum() / (2 * len(g)) for g in groups.values())
            assert dispersion[n-step-2] == pytest.approx(observed)


def test_signed_costs_are_checked_before_conversion():
    for costs in ([[2**53 + 1, 2**53], [0, 0]], [[-2**53, -(2**53 + 1)], [0, 0]]):
        for arg in (costs, np.asarray(costs, dtype=np.int64)):
            with pytest.raises(ValueError, match="integer"):
                assignment(arg)
    for values in ([[1j]], [["1"]], [[True]], np.ma.array([[1]], mask=True)):
        with pytest.raises(ValueError):
            assignment(values)
    valid = np.ma.array([[2**53 + 2, -2**53, -(2**63)], [-1, 0, 1]], mask=False)
    np.testing.assert_array_equal(assignment(valid), [2, 0])


def test_exact_assignment_and_nontrivial_mst_path():
    rng = np.random.default_rng(6)
    for n in range(1, 6):
        cost = rng.integers(0, 4, (n, n))
        _, cols = min((sum(cost[i, j] for i, j in enumerate(p)), p)
                      for p in permutations(range(n)))
        np.testing.assert_array_equal(assignment(cost), cols)
    # An exact cost difference below the ulp of a total must outrank the tie rule.
    assert assignment([[1., 1.], [0., 2.0**-55]]).tolist() == [1, 0]
    W = np.array([[0.9, 0.1, 0.4, 0.6, 0.7, 0.3],
                  [0.1, 0.9, 0.6, 0.4, 0.3, 0.7]])
    assert group_profiles(W, 2, "mst")[0] == [[0, 3, 4], [1, 2, 5]]


def test_assignment_first_minima_and_conflicts():
    # Tied rows can still choose their first minima if the columns differ.
    assert assignment([[1., 0., 0.], [0., 0., 1.]]).tolist() == [1, 0]
    # Conflicting minima need a global solution, including rectangular costs.
    assert assignment([[1., 2., 3.], [0., 5., 7.]]).tolist() == [1, 0]
    profiles = np.eye(3)
    pooled = np.column_stack([profiles, profiles[:, [2, 0, 1]], profiles[:, [1, 2, 0]]])
    for method in ("first", "mst"):
        groups, scores = group_profiles(pooled, 3, method)
        assert groups == [[0, 4, 8], [1, 5, 6], [2, 3, 7]]
        np.testing.assert_array_equal(scores, np.ones(3))


def test_gap_keeps_small_pools_custom_metrics_and_supplied_draws_serial():
    def reject(*args):
        pytest.fail("unexpected parallel reference dispatch")

    rng = np.random.default_rng(122)
    profiles = rng.random((5, 120))
    consistency(profiles[:, :20], "cosine", 5, rng, reference_map=reject)
    consistency(profiles, lambda p: distances(p), 5, rng, reference_map=reject)
    references = (rng.random(profiles.shape) for _ in range(50))
    consistency(profiles, "euclidean", 5, None, references, reference_map=reject)


def test_silhouette_exceptions():
    pooled = np.full((2, 4), 0.5)
    for rank in (1, 4):
        groups, scores = group_profiles(pooled, rank, "hierarchical")
        np.testing.assert_array_equal(scores, np.ones(rank))
        assert len(groups) == rank
    np.testing.assert_array_equal(group_profiles(pooled, 2, "first")[1], [0., 0.])


def test_gap_reference_and_zero_difference_before_reduction():
    pooled = np.array([[49, 15], [15, 49]] * 2).T / 64
    u = np.arange(1, 8, 2) / 8
    refs = np.tile(np.array([u, 1-u]), (50, 1, 1))
    stats = consistency(pooled, "cosine", 2, None, refs)
    assert stats["optimal_groups"] == 2
    np.testing.assert_allclose(stats["dispersion"], [0.44021325, 0, 0, 0], atol=1e-7)
    np.testing.assert_allclose(stats["gap"] + stats["dispersion"],
                               [0.15627814, 0.03037881, 0.01518940, 0.], atol=1e-7)
    stats = consistency(np.full_like(pooled, 0.5), "cosine", 2, None, refs)
    np.testing.assert_array_equal(stats["gap"], np.zeros(4))
    assert stats["optimal_groups"] == 1


@pytest.mark.parametrize("bad", [
    np.array([[0., 1.], [1.1, 0.]]), np.ones((2, 2)), np.zeros((2, 1)),
    np.array([[0., -1.], [-1., 0.]]), np.array([[0., np.inf], [np.inf, 0.]]),
    np.zeros((2, 2), complex),
])
def test_bad_custom_distance_rejected(bad):
    with pytest.raises(ArithmeticError, match="observed population"):
        consistency(np.eye(2), lambda _: bad, 2, np.random.default_rng(0))


def test_custom_distance_order_and_failed_population():
    observed = np.eye(3)
    seen = []

    def metric(population):
        seen.append(population)
        if len(seen) == 4:
            raise RuntimeError("bad third reference")
        return distances(population, "euclidean")

    with pytest.raises(ArithmeticError, match="reference 2 population: bad third reference"):
        consistency(observed, metric, 2, np.random.default_rng(42))
    assert len(seen) == 4
    np.testing.assert_array_equal(seen[0], observed)
    np.testing.assert_array_equal(seen[1], np.random.default_rng(42).random((3, 3)))


def test_fixed_rank_experiment():
    X = np.array([[6., 2.], [2., 6.]])
    bootstraps = [X, [[6, 4], [2, 4]], [[7, 7], [1, 1]]]
    s = options(initialization="flat", min_iter=2, max_iter=3, check_interval=1)
    fits = [run_fit(X, 1, i, s, None, draws=dict(bootstrap=boot, U=[[0.]], V=[[0.], [0.]]))
            for i, boot in enumerate(bootstraps)]
    assert all(f["iterations"] == 2 and f["converged"] for f in fits)
    np.testing.assert_allclose([f["total_error"] for f in fits],
                               [2.092992575058, 2.764105078379, 11.299413987606],
                               rtol=0, atol=1e-10)
    summary = summarize_rank(X, 1, fits, s, None, 1, search=False)
    assert summary["retained"] == [0, 1]
    # Six times the median minus five times the smallest error.
    boundary = 6 * 2.764105078379 - 5 * 2.092992575058
    assert summary["filter_evidence"]["boundary"] == pytest.approx(boundary, rel=0, abs=1.2e-9)
    assert summary["supports"].tolist() == [2]
    assert summary["stable"] and summary["mean_silhouette"] == 1
    np.testing.assert_allclose(summary["W"][:, 0], np.array([9, 7])/16)
    np.testing.assert_allclose(summary["H"][0], np.array([544, 480])/65)
    assert summary["total_error"] == pytest.approx(2.252203763794, abs=1e-10)
    decision = select_rank([summary], s, 2)
    assert decision["selected_rank"] == 1
    assert not decision["adjacent"]
    assert all(decision[key] is None for key in ("fallback", "boundary", "consistent_ranks"))


def test_consensus_preserves_singletons_and_identical_columns_only():
    a = np.array([1, 4, 1]) / 6
    assert a.sum() != 1
    b = a.copy()
    b[0] = np.nextafter(a[0], 1.)
    average = (a + b) / 2
    for columns, expected in [([a], a), ([a]*3, a), ([a, b], average / average.sum())]:
        fits = [dict(W=v[:, None], total_error=0.) for v in columns]
        result = summarize_rank(a[:, None], 1, fits, options(), None, 1, search=False)
        np.testing.assert_array_equal(result["W"][:, 0], expected)


def rank_result(k, stable=False, consistent=False, large_errors=False):
    errors = np.arange(1., 6.) + (10 if large_errors else 0)
    return dict(rank=k, stable=stable, optimal_groups=k if consistent else 1, sample_errors=errors)


@pytest.mark.parametrize("rule,expected", [
    ("consistency", 3), ("improvement", 3), ("improvement_stable", 2),
    ("plateau", 3), ("plateau_stable", 2),
])
def test_selection_fallback_priority_and_adjacent_evidence(rule, expected):
    ranks = [rank_result(2, stable=True, large_errors=True), rank_result(3, consistent=True),
             rank_result(4)]
    result = select_rank(ranks, options(selection=rule, tail_percentile=0.), 4)
    assert result["selected_rank"] == expected
    assert result["fallback"] == 1
    assert result["adjacent"][0]["p"] == pytest.approx(1/252)
    assert result["adjacent"][0]["tail"] == compare(
        ranks[0]["sample_errors"], ranks[1]["sample_errors"], 90)[1]
    assert result["boundary"] == ("lower" if expected == 2 else None)


def test_selection_last_resort_and_boundaries():
    ranks = [rank_result(2), rank_result(3)]
    result = select_rank(ranks, options(), 4)
    assert (result["fallback"], result["selected_rank"]) == (3, 2)
    result = select_rank(ranks, options(selection="plateau", selection_alpha=1), 3)
    assert (result["fallback"], result["selected_rank"]) == (3, 3)
    assert result["boundary"] == "upper" and result["specimen_limit"]
    ranks[1].update(stable=True, optimal_groups=3)
    assert select_rank(ranks, options(), 4)["fallback"] == 0
    ranks[1]["optimal_groups"] = 1
    assert select_rank(ranks, options(), 4)["fallback"] == 2
