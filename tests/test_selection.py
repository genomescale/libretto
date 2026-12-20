"""Rank-level evidence and decisions from Libretto §§5–7 and 10–11."""

from itertools import permutations

import numpy as np
import pytest

from libretto.selection import assignment, distances, group_profiles, retain, select_rank, summarize_rank
from libretto.settings import defaults


def test_mad_uses_upper_tail_and_includes_the_boundary():
    # Median 4 and MAD 1 give an inclusive cutoff at 5.
    fits = [dict(total_error=t) for t in [0., 3., 4., 5., np.nextafter(5., 6.)]]
    kept, evidence = retain(fits, dict(defaults(), filter_multiplier=1.))
    assert kept == [0, 1, 2, 3]
    assert evidence == dict(method="mad", applied=True, median=4., mad=1., boundary=5.)
    tied = [dict(total_error=t) for t in [1., 1., 1., 4., 6.]]
    assert retain(tied, defaults())[0] == [0, 1, 2]
    assert retain(tied[:1], defaults()) == ([0], dict(method="mad", applied=False))


def test_filter_midpoint_and_unrepresentable_boundary():
    for value in (np.nextafter(0., 1.), 1e308):
        _, evidence = retain([dict(total_error=value)]*2, defaults())
        assert evidence["median"] == evidence["boundary"] == value
    with pytest.raises(ArithmeticError, match="nonfinite mad"):
        retain([dict(total_error=x) for x in (1., 1e308)], defaults())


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


def test_exact_assignment():
    rng = np.random.default_rng(6)
    for n in range(1, 6):
        cost = rng.integers(0, 4, (n, n))
        _, cols = min((sum(cost[i, j] for i, j in enumerate(p)), p)
                      for p in permutations(range(n)))
        np.testing.assert_array_equal(assignment(cost), cols)
    # An exact cost difference below the ulp of a total must outrank the tie rule.
    assert assignment([[1., 1.], [0., 2.0**-55]]).tolist() == [1, 0]


def test_assignment_first_minima_and_conflicts():
    # Tied rows can still choose their first minima if the columns differ.
    assert assignment([[1., 0., 0.], [0., 0., 1.]]).tolist() == [1, 0]
    # Conflicting minima need a global solution, including rectangular costs.
    assert assignment([[1., 2., 3.], [0., 5., 7.]]).tolist() == [1, 0]
    profiles = np.eye(3)
    pooled = np.column_stack([profiles, profiles[:, [2, 0, 1]], profiles[:, [1, 2, 0]]])
    groups, scores = group_profiles(pooled, 3)
    assert groups == [[0, 4, 8], [1, 5, 6], [2, 3, 7]]
    np.testing.assert_array_equal(scores, np.ones(3))


def test_silhouette_exceptions():
    pooled = np.full((2, 4), 0.5)
    for rank in (1, 4):
        groups, scores = group_profiles(pooled, rank)
        np.testing.assert_array_equal(scores, np.ones(rank))
        assert len(groups) == rank
    np.testing.assert_array_equal(group_profiles(pooled, 2)[1], [0., 0.])


def test_consensus_preserves_singletons_and_identical_columns_only():
    a = np.array([1, 4, 1]) / 6
    assert a.sum() != 1
    b = a.copy()
    b[0] = np.nextafter(a[0], 1.)
    average = (a + b) / 2
    for columns, expected in [([a], a), ([a]*3, a), ([a, b], average / average.sum())]:
        fits = [dict(W=v[:, None], total_error=0.) for v in columns]
        result = summarize_rank(a[:, None], 1, fits, retain(fits, defaults()))
        np.testing.assert_array_equal(result["W"][:, 0], expected)


def test_fully_penalized_uses_loss_and_prefers_lower_ties():
    ranks = [dict(rank=k, panel=(str(k),), refit_objectives=loss)
             for k, loss in [(2, [1., 2., 3., 2.]), (3, [1., 1., 1., 1.]), (4, [0., 0., 3., 1.])]]
    decision = select_rank(ranks, [1]*4, .003)
    assert decision["rule"] == "fully_penalized"
    assert decision["selected_rank"] == 3
    assert "stable_ranks" not in decision
    assert decision["scores"] == (2.003, 1.003, 1.003)
    assert decision["boundary"] is None


def test_fully_penalized_upper_boundary_reports_specimen_limit():
    ranks = [dict(rank=k, panel=(str(k),), refit_objectives=loss)
             for k, loss in [(1, [1., 1.]), (2, [0., 1.])]]
    decision = select_rank(ranks, [1]*2, .003)
    assert decision["selected_rank"] == 2
    assert decision["boundary"] == "upper" and decision["specimen_limit"]


@pytest.mark.parametrize("n", [127, 128, 129, 321])
def test_profile_distances_across_block_boundaries(n):
    profiles = np.random.default_rng(123).dirichlet(np.ones(16), size=n).T
    gram = profiles.T @ profiles
    norms = np.diag(gram)
    expected = np.maximum(1. - gram / np.sqrt(np.outer(norms, norms)), 0.)
    np.fill_diagonal(expected, 0.)
    np.testing.assert_array_equal(distances(profiles), expected)
    profiles[:, -1] = 0.
    with pytest.raises(ArithmeticError, match="zero-length"):
        distances(profiles)
