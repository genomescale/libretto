"""Nonnegative least-squares support and reconstruction on difficult bases."""
import numpy as np
import pytest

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


def test_dependent_support_and_excluded_column_are_checked():
    a = np.array([[1., 1., 0.], [0., 0., 1.]])
    x = np.array([2., 1.])
    alternatives = []
    h = numerics._refine(a, x, np.ones(3), alternatives)
    np.testing.assert_array_equal(h, [2, 0, 1])
    assert alternatives == [(1, 2)]
    np.testing.assert_array_equal(a @ h, x)


def test_only_uncertain_projections_require_refinement(monkeypatch):
    calls = []
    refine = numerics._refine

    def observed(*args):
        calls.append(args[0].shape)
        return refine(*args)

    monkeypatch.setattr(numerics, "_refine", observed)
    d = 2**-26
    a = np.array([[.25, .25+d], [.25, .25-d], [.5, .5]])
    x = np.array([3., 3., 3.])
    numerics.nnls(np.eye(3), x)
    assert calls == []
    h, z = numerics.nnls(a, x)
    np.testing.assert_array_equal(h, [8, 0])
    np.testing.assert_array_equal(z, a @ h)
    assert calls == [(3, 2)]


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


@pytest.mark.parametrize("d", [2**-15, 2**-29, 2**-40])
def test_near_parallel_profile_exact_zero(d):
    a = np.array([[.5, .5+d], [.5, .5-d]])
    x = np.ones(2)
    h, z = numerics.nnls(a, x)
    np.testing.assert_array_equal(h, [2, 0])
    np.testing.assert_array_equal(z, x)
    H, Z, warnings = numerics.project_many(a, np.column_stack([x, 2*x]))
    np.testing.assert_array_equal(H, np.column_stack([h, 2*h]))
    np.testing.assert_array_equal(Z, np.column_stack([z, 2*z]))
    assert not warnings


def test_kkt_conditions():
    rng = np.random.default_rng(1)
    for size in (1, 4, 7, 15):
        M = rng.random((12, size))
        x = rng.random(12)
        h, z = numerics.nnls(M, x)
        np.testing.assert_array_equal(z, M @ h)
        g = M.T @ (z - x)
        assert (h >= 0).all() and (g >= -1e-12).all()
        np.testing.assert_allclose(h * g, 0, atol=1e-12)
