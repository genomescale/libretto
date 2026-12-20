"""Check batched NNLS support against exact small systems and scalar solves."""

from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from libretto import numerics
from libretto.optimizer import errors, project


def _exact_supports(W, x):
    """Enumerate independent optima by exact one- and two-column formulas."""
    assert min(W.shape) == 2
    columns = [list(map(Fraction, col.tolist())) for col in W.T]
    target = list(map(Fraction, x.tolist()))

    def dot(a, b):
        return sum(u * v for u, v in zip(a, b, strict=True))

    supports = set()
    for size in range(3):
        for indices in combinations(range(len(columns)), size):
            active = [columns[i] for i in indices]
            if size == 0:
                coeff = []
            elif size == 1:
                a, = active
                coeff = [dot(a, target) / dot(a, a)]
            else:
                a, b = active
                aa, ab, bb = dot(a, a), dot(a, b), dot(b, b)
                det = aa * bb - ab * ab
                if not det:
                    continue
                ax, bx = dot(a, target), dot(b, target)
                coeff = [(bb * ax - ab * bx) / det, (aa * bx - ab * ax) / det]
            if any(h <= 0 for h in coeff):
                continue
            residual = [v - sum(h * c[i] for h, c in zip(coeff, active, strict=True))
                        for i, v in enumerate(target)]
            if all(dot(c, residual) <= 0 for c in columns):
                supports.add(indices)
    return supports


def _compare(monkeypatch, W, X, fallback):
    H = np.empty((W.shape[1], X.shape[1]))
    warnings = []
    for n, x in enumerate(X.T):
        alternatives = []
        H[:, n], _ = numerics.nnls(W, x, alternatives=alternatives)
        support = tuple(np.flatnonzero(H[:, n]).tolist())
        assert {support, *alternatives} == _exact_supports(W, x)
        if alternatives:
            warnings.append(f"sample {n} has alternative optimal supports {alternatives}")

    checked = []
    scalar_check = numerics._uncertain

    def observe(M, x, h, z):
        checked.append(x.tolist())
        return scalar_check(M, x, h, z)

    monkeypatch.setattr(numerics, "_uncertain", observe)
    result = project(X, W)
    assert checked == [X[:, i].tolist() for i in fallback]
    np.testing.assert_array_equal(result["H"], H)
    assert result["warnings"] == warnings
    scores, total = errors(X, W @ H)
    np.testing.assert_array_equal(result["sample_errors"], scores)
    assert result["total_error"] == total
    return result


def test_batch_certifies_interior_and_strictly_inactive_only(monkeypatch):
    W = np.array([[7., 1.], [1., 7.]]) / 8
    # Moving the second channel by one ulp crosses the support boundary.
    X = np.array([[4., 8., 0., 7., 7., 7., 0.],
                  [4., 0., 8., np.nextafter(1., 0.), 1., np.nextafter(1., 2.), 0.]])
    result = _compare(monkeypatch, W, X, fallback=[3, 4, 5, 6])
    np.testing.assert_array_equal(result["H"][1, 3:6] > 0, [False, False, True])


@pytest.mark.parametrize("d", [2**-15, 2**-29, 2**-40])
def test_nearly_dependent_profiles_with_nonzero_residual(monkeypatch, d):
    W = np.array([[.25, .25 + d], [.25, .25 - d], [.5, .5]])
    X = np.full((3, 3), 3.)
    X[0] = [np.nextafter(3., 0.), 3., np.nextafter(3., 4.)]
    result = _compare(monkeypatch, W, X, fallback=[0, 1, 2])
    np.testing.assert_array_equal(result["H"][1] > 0, [False, False, True])


def test_dependent_basis_preserves_all_alternative_warnings(monkeypatch):
    W = np.array([[7., 1., 4.], [1., 7., 4.]]) / 8
    X = np.array([[152., 872.], [872., 152.]])
    result = _compare(monkeypatch, W, X, fallback=[0, 1])
    assert len(result["warnings"]) == 2


def test_unavailable_gram_bound_uses_scalar_check(monkeypatch):
    def unavailable(gram):
        raise np.linalg.LinAlgError("did not converge")

    monkeypatch.setattr(np.linalg, "eigvalsh", unavailable)
    W = np.array([[7., 1.], [1., 7.]]) / 8
    X = np.array([[4., 7.], [4., 1.]])
    _compare(monkeypatch, W, X, fallback=[0, 1])


@pytest.mark.parametrize("invalid", [np.array([3.]), np.array([-1., 4.]),
                                     np.array([np.nan, 0.]), np.array([0., np.inf])])
def test_invalid_coefficients_identify_the_problem_sample(monkeypatch, invalid):
    def solve(M, x):
        return (x if x[0] else invalid), 0.

    monkeypatch.setattr(numerics, "_project", solve)
    with pytest.raises(ArithmeticError, match=r"sample 1, components 0\.\.1: invalid NNLS coefficients"):
        project(np.eye(2), np.eye(2))


def test_solver_failure_preserves_context(monkeypatch):
    def solve(M, x):
        raise RuntimeError("iteration limit")

    monkeypatch.setattr(numerics, "_project", solve)
    with pytest.raises(ArithmeticError, match=r"sample 0, components 0\.\.1: NNLS failed: iteration limit"):
        project(np.eye(2), np.eye(2))
