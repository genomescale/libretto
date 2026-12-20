"""Ward restart candidates and full-consensus alignment."""
from itertools import permutations
import math

import numpy as np
from scipy.spatial.distance import squareform

from libretto import selection
from libretto.selection import _silhouettes, distances, group_profiles, restart_medoids


def test_medoid_relabels_groups_in_first_fit_order():
    # The middle fit is closest to both neighbours. Its first profile
    # matches column 1 of the first fit and column 4 of the third fit.
    pooled = np.array([[5, 6, 1, 2, 1, 2],
                       [2, 1, 6, 2, 6, 5],
                       [2, 5, 5, 1, 1, 3]], dtype=float)
    pooled /= pooled.sum(axis=0)
    assert group_profiles(pooled, 2)[0] == [[0, 3, 5], [1, 2, 4]]


def test_medoid_tie_uses_first_fit_and_first_optimal_assignment():
    # Each pair shares one signature and has the same cost. The three
    # pairwise matches disagree, so the chosen anchor changes the groups.
    pooled = np.eye(3)[:, [0, 1, 1, 2, 2, 0]]
    assert group_profiles(pooled, 2)[0] == [[0, 3, 5], [1, 2, 4]]
    groups, silhouettes = group_profiles(np.ones((3, 6)), 2)
    assert groups == [[0, 2, 4], [1, 3, 5]]
    np.testing.assert_array_equal(silhouettes, [0., 0.])


def test_medoid_matches_exhaustive_permutations():
    rng = np.random.default_rng(78)
    for n, k in [(1, 4), (5, 1), (6, 3), (9, 4)]:
        pooled = rng.dirichlet(np.ones(8), size=n*k).T
        normalized = pooled / np.linalg.norm(pooled, axis=0)
        costs = np.maximum(0., 1. - normalized.T @ normalized)
        np.fill_diagonal(costs, 0.)
        np.testing.assert_allclose(distances(pooled), costs, atol=1e-15)
        costs = costs.reshape(n, k, n, k)
        matches = {}
        for i in range(n):
            for j in range(n):
                matches[i, j] = min((math.fsum(costs[i, r, j, p[r]] for r in range(k)) / k, p)
                                    for p in permutations(range(k)))
        anchor = min(range(n), key=lambda i: math.fsum(matches[i, j][0] for j in range(n)))
        expected = sorted([j*k + matches[anchor, j][1][r] for j in range(n)] for r in range(k))
        assert group_profiles(pooled, k)[0] == expected


def _bank(*sizes):
    """Two signatures per fit, one shared and one varying by group."""
    basis = np.eye(len(sizes)+1)
    profiles = np.stack([np.stack([basis[0], basis[i]], axis=1)
                         for i, n in enumerate(sizes, 1) for _ in range(n)])
    profiles[::2] = profiles[::2, :, ::-1]
    return profiles


def test_three_small_outliers_do_not_veto_or_consume_a_ward_split():
    profiles = _bank(20, 20, 1, 1, 1)
    # The two large groups are much closer to each other than to any
    # outlier. Ward merges them before processing the distant singletons.
    profiles[20:40, 1] = .9 * profiles[20:40, 2]
    profiles[20:40, 2] *= .1
    assert restart_medoids(profiles, limit=2) == (0, 20)
    # The skipped fits remain regular contributors to the final consensus.
    groups, _ = group_profiles(np.concatenate(profiles, axis=1), 2)
    assert list(map(len, groups)) == [43, 43]


def test_ward_membership_threshold_and_restart_order():
    # Four of forty qualifies. Equal group sizes break ties by first member.
    assert restart_medoids(_bank(4, 13, 19, 4)) == (17, 4, 0, 36)
    assert restart_medoids(_bank(3, 37)) == (3,)
    assert restart_medoids(_bank(4, 36)) == (4, 0)
    assert restart_medoids(_bank(4, 36), limit=1) == (4,)
    assert restart_medoids(_bank(4, 36), limit=0) == ()
    assert restart_medoids(_bank(1)) == (0,)
    assert restart_medoids(_bank(30)) == (0,)
    # All five modes are distinct, large and internally identical.
    assert len(restart_medoids(_bank(4, 4, 4, 4, 4))) == 4


def test_ward_silhouette_weights_fits_equally():
    profiles = _bank(9, 1)
    profiles[7, :, 1] = [0., .8, .2]
    # The singleton has score zero and the nine-member group just below
    # one. Equal weighting by group would miss the 0.5 cutoff.
    assert restart_medoids(profiles) == (0, 9)


def test_ward_receives_euclidean_distances_but_silhouettes_use_original_costs(monkeypatch):
    a, b = np.array([1., -1., 0., 0.]), np.array([0., 0., 1., -1.])
    profiles = np.stack([np.column_stack((2+d, 2-d)) / 8 for d in (a, a+b, b, b-a)])
    costs = selection._fit_distances(distances(np.concatenate(profiles, axis=1)), 2)
    center = np.eye(4) - .25

    def min_eigenvalue(squared):
        return np.linalg.eigvalsh(-.5 * center @ squared @ center)[0]

    assert min_eigenvalue(costs) < -.02
    ward = selection.ward
    observed = []

    def checked_ward(d):
        assert min_eigenvalue(squareform(d)**2) >= -32 * np.finfo(float).eps
        observed.append("ward")
        return ward(d)

    def checked_silhouettes(d, groups):
        np.testing.assert_array_equal(d, costs)
        observed.append("silhouettes")
        return _silhouettes(d, groups)

    monkeypatch.setattr(selection, "ward", checked_ward)
    monkeypatch.setattr(selection, "_silhouettes", checked_silhouettes)
    restart_medoids(profiles)
    assert set(observed) == {"ward", "silhouettes"}


def test_silhouette_uses_only_members_of_eligible_groups():
    # Omitted fit 0 would be very close to every fit, changing the nearest
    # group and the overall mean if included in the silhouette calculation.
    d = np.array([[0, 1, 1, 1, 1], [1, 0, 2, 4, 4], [1, 2, 0, 4, 4],
                  [1, 4, 4, 0, 1], [1, 4, 4, 1, 0]], dtype=float)
    np.testing.assert_array_equal(_silhouettes(d, [[1, 2], [3, 4]]), [.5, .75])


def test_ward_inclusive_silhouette_and_fewer_groups_at_tie(monkeypatch):
    profiles = _bank(10, 10, 10)
    assert len(restart_medoids(profiles)) == 3
    monkeypatch.setattr("libretto.selection._silhouettes",
                        lambda _, groups: np.full(len(groups), .5))
    assert len(restart_medoids(profiles)) == 2
    monkeypatch.setattr("libretto.selection._silhouettes",
                        lambda _, groups: np.full(len(groups), .49))
    assert restart_medoids(profiles) == (0,)
