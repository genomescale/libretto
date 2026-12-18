"""Nonnegative projection with sign checks on decision-making fits."""

from fractions import Fraction
from math import isfinite, sqrt

import numpy as np
from scipy.optimize import nnls as _project


SOLVER = ("SciPy NNLS active set in offered column order; exact rational "
          "support refinement near a bound; retain the first independent optimum")


def _solve(gram, rhs):
    """Fraction-free elimination on a positive definite integer Gram system.

    Bareiss pivots are leading minors. Back substitution gives the solution
    numerators over the last minor, so each integer division is exact.
    """
    rows = [row + [b] for row, b in zip(gram, rhs)]
    previous = 1
    for i, pivot in enumerate(rows):
        if not pivot[i]:
            return None, 0
        for row in rows[i + 1:]:
            for j in range(i + 1, len(row)):
                row[j] = (row[j]*pivot[i] - row[i]*pivot[j]) // previous
        previous = pivot[i]
    solution = [0] * len(rows)
    for i in reversed(range(len(rows))):
        row = rows[i]
        solution[i] = (row[-1]*previous - sum(v * a for v, a in zip(row, solution))) // row[i]
    return solution, previous


def _first_boundary(support, previous, coeff):
    """Advance a feasible fit toward a restricted least-squares solution.

    If p is the previous fit and c the trial, the first zero on the
    segment occurs at the smallest c[i]/p[i] among positive p[i]. The
    boundary fit is proportional to c - min(c[i]/p[i]) * p. Only the
    relative coordinates matter, so both vectors can use their integer
    numerators. The new entering column starts at zero and must increase.
    """
    trial = dict(zip(support, coeff))
    ratio = min(Fraction(trial[j], p) for j, p in previous.items())
    boundary = {j: a * ratio.denominator - previous.get(j, 0) * ratio.numerator
                for j, a in trial.items()}
    if ratio > 0 or any(a < 0 for a in boundary.values()):
        raise ArithmeticError("infeasible NNLS boundary step")
    return {j: a for j, a in boundary.items() if a}


def _refine(M, x, h, alternatives):
    """Resolve uncertain signs using the *supplied* binary64 values as rationals.

    Dyadic dot products use integers. Start with the solver's support and
    check complementary slackness on every excluded column, including zeros
    which might instead be minute positive fits. Each expansion must
    decrease the objective before testing the next feasible optimum.
    """
    cols = {}
    products = {}

    def vector(j):
        if j not in cols:
            ratios = [float(v).as_integer_ratio() for v in (x if j == -1 else M[:, j])]
            scale = max(q for _, q in ratios)
            cols[j] = ([p * (scale // q) for p, q in ratios], scale)
        return cols[j]

    def dot(i, j):
        key = min(i, j), max(i, j)
        if key not in products:
            a, _ = vector(i)
            b, _ = vector(j)
            products[key] = sum(u * v for u, v in zip(a, b))
        return products[key]

    seen = set()
    previous = None
    support = tuple(np.flatnonzero(h).tolist())
    while True:
        gram = [[dot(i, j) for j in support] for i in support]
        # Each integer column is multiplied by its own positive power of two.
        # This preserves feasibility and signs. Undo scaling only on output.
        coeff, den = _solve(gram, [dot(i, -1) for i in support])
        if coeff is None:
            if previous is not None:
                raise ArithmeticError("dependent NNLS entering column")
            support = support[:-1]
            continue
        if any(a <= 0 for a in coeff):
            if previous is None:
                # Trim the initial solver support until there is a feasible fit.
                support = tuple(j for j, a in zip(support, coeff) if a > 0)
            else:
                # Dropping all nonpositive trial coefficients can cycle.
                previous = _first_boundary(support, previous, coeff)
                support = tuple(previous)
            continue
        if support in seen:
            raise ArithmeticError("unresolved NNLS support")
        seen.add(support)
        gradient = {
            j: sum(a * dot(i, j) for i, a in zip(support, coeff)) - den*dot(j, -1)
            for j in range(M.shape[1]) if j not in support and dot(j, -1)
        }
        if gradient and min(gradient.values()) < 0:
            entering = min(gradient, key=lambda j: Fraction(gradient[j], vector(j)[1]))
            previous = dict(zip(support, coeff))
            support = tuple(sorted((*support, entering)))
            continue
        result = np.zeros_like(h)
        for i, a in zip(support, coeff):
            result[i] = (a*vector(i)[1]) / (den*vector(-1)[1])
            if not isfinite(result[i]) or result[i] <= 0:
                raise ArithmeticError("positive NNLS coefficient is unrepresentable")
        if alternatives is not None:
            for j, g in gradient.items():
                if g:
                    continue
                # A single excluded column in the positive span's linear
                # subspace can replace at least one active column.
                rhs = [dot(i, j) for i in support]
                v, _ = _solve(gram, rhs)
                if sum(a*b for a, b in zip(rhs, v)) == den*dot(j, j):
                    step = min(Fraction(a, b) for a, b in zip(coeff, v) if b > 0)
                    kept = [i for i, a, b in zip(support, coeff, v) if a > step*b]
                    alternatives.append(tuple(sorted([*kept, j])))
        return result


def _roundoff(M):
    return 16 * np.finfo(float).eps * max(M.shape)


def _uncertain(M, x, h, z):
    """Check whether the exact optimum on this support can cross a KKT bound.

    Let A be the active basis and g = A.T @ (x - A @ h). If ||g|| <= e
    and lambda is the smallest eigenvalue of A.T @ A, the corrections to
    h and z have norms at most e/lambda and e/sqrt(lambda), respectively.
    This includes sensitivity to a nonzero least-squares residual.
    """
    active = h > 0
    k = np.count_nonzero(active)
    if k == 0:
        # Overlap gives a descent direction, even if the dot product underflows.
        return np.any(M[x > 0] > 0)
    if M.shape[1] == 1:
        return False  # A positive dot product establishes this sign directly.

    # Both M and x are nonnegative. Allow for the matrix products and
    # subtraction even where the computed gradient cancels to zero.
    gamma = _roundoff(M)
    g = M.T @ (x - z)
    error = gamma * (M.T @ x) + gamma * (M.T @ z)
    residual = np.abs(g[active])
    if np.any(residual > error[active]):
        return True
    e = sqrt(k) * float(np.max(residual + error[active]))
    if not isfinite(e) or e < np.finfo(float).tiny:
        return True
    required = e / float(h[active].min())
    if k < len(h):
        # A column disjoint from the target can never enter. For the others,
        # the gradient change is bounded by ||column|| * ||delta z||.
        excluded = ~active & (M.T @ (x > 0) > 0)
        if excluded.any():
            slack = float(np.min(-g[excluded] - error[excluded]))
            if not slack > 0:
                return True
            bound = (e / slack) * float(M.sum(axis=0).max())
            required = max(required, bound * bound)

    A = M if k == len(h) else M[:, active]
    gram = A.T @ A
    # Allow for forming and testing the Gram matrix. Diagonal dominance
    # often suffices. Otherwise test positive definiteness after shifting.
    shift = required + gamma * gram.trace()
    if not isfinite(shift) or gram.diagonal().min() <= shift:
        return True
    if k == 1 or np.min(2 * gram.diagonal() - gram.sum(axis=0)) > shift:
        return False
    gram.flat[::k+1] -= shift
    try:
        np.linalg.cholesky(gram)
    except np.linalg.LinAlgError:
        return True
    return False


def _reconstruct(M, h):
    z = M @ h
    if not np.isfinite(z).all() or (z < 0).any():
        raise ArithmeticError("invalid NNLS reconstruction")
    return z


def nnls(M, x, *, check_support=True, alternatives=None, target_mass=None):
    """Return checked coefficients and their reconstruction.

    The roundoff estimate only decides whether to refine. A confirmed
    positive coefficient of *any* magnitude remains positive. Supply target_mass
    to protect relative accuracy on occupied rows even when the signs
    are already known.
    """
    M, x = np.asarray(M, dtype=float), np.asarray(x, dtype=float)
    if M.ndim != 2 or not min(M.shape) or x.shape != (M.shape[0],):
        raise ValueError("invalid NNLS basis or target shape")
    try:
        if M.shape[1] == 1:
            c = M[:, 0]
            h = np.array([max(float(c @ x) / float(c @ c), 0.0)])
        else:
            h, _ = _project(M, x)
    except (RuntimeError, ValueError, np.linalg.LinAlgError, ZeroDivisionError) as exc:
        raise ArithmeticError(f"NNLS failed: {exc}") from exc
    if h.shape != (M.shape[1],) or not np.isfinite(h).all() or (h < 0).any():
        raise ArithmeticError("invalid NNLS coefficients")
    z = _reconstruct(M, h)
    refine = False
    if target_mass is not None and len(h) > 1:
        # A coefficient error of order gamma * mass can cost half the
        # working precision in z[i] when z[i] < sqrt(gamma) * mass * M[i,j].
        # Nonnegativity rules this out if all coefficients exceed that scale.
        scale = sqrt(_roundoff(M)) * target_mass
        if h.min() < scale and np.any((x > 0) & (z < scale * M.max(axis=1))):
            # A small positive coefficient needs a magnitude check. With
            # only inactive columns in doubt, checking optimality suffices.
            refine = np.any((h > 0) & (h < scale))
            check_support = True
    if refine or (check_support and _uncertain(M, x, h, z)):
        h = _refine(M, x, h, alternatives)
        z = _reconstruct(M, h)
    return h, z
