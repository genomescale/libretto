"""Preparation, one fit, and original-scale projection (specification §§1–5)."""

import math
from numbers import Integral

import numpy as np
from numba import njit

from .data import burdens, has_mask, matrix
from .numerics import nnls, project_many
from .settings import bootstrap_trials

EPS = 2.0**-23
ROW_TOLERANCE_FACTOR = 1e-5
LOG_RATE_CAP = 700


def _draw(draws, key, shape):
    raw = draws[key]
    if has_mask(raw) or np.asarray(raw).dtype.kind not in "iuf":
        raise ValueError(f"invalid supplied {key} draw")
    value = np.array(raw, dtype=np.float64, order="C", copy=True)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"supplied {key} draw must have shape {shape} and be finite")
    return value


def sampling_columns(X, masses):
    """Share read-only sampling distributions across fits of one population."""
    columns = []
    for j, total in enumerate(masses):
        idx = np.flatnonzero(X[:, j])
        # Advanced indexing gives a private array. Move the first maximum
        # last, where the multinomial sampler assigns residual probability.
        probabilities = X[idx, j].astype(np.float64, copy=False)
        largest = probabilities.argmax()
        idx[largest], idx[-1] = idx[-1], idx[largest]
        probabilities[largest], probabilities[-1] = probabilities[-1], probabilities[largest]
        probabilities /= float(total)
        idx.flags.writeable = probabilities.flags.writeable = False
        columns.append((idx, probabilities))
    return tuple(columns)


def prepare(X, settings, rng, *, observed_burdens=None, trials=None, draws=None, columns=None):
    """Bootstrap at observed depth, then normalize and rescale, before flooring."""
    draws = {} if draws is None else draws
    if observed_burdens is None:
        observed_burdens = burdens(matrix(X))
    if settings["bootstrap"] and trials is None:
        trials = bootstrap_trials(observed_burdens)
    X = np.asarray(X, dtype=np.float64)
    masses = np.asarray(observed_burdens, dtype=np.float64)
    if settings["bootstrap"]:
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("bootstrap requires positive finite totals")
        if len(trials) != X.shape[1] or any(
            isinstance(t, bool) or not isinstance(t, Integral) or not 0 <= t < 2**63
            for t in trials
        ):
            raise ValueError("unsupported multinomial trial count")
        if "bootstrap" in draws:
            values = _draw(draws, "bootstrap", X.shape)
            raw = np.asarray(draws["bootstrap"], dtype=object)
            if np.any(values < 0) or np.any(values != np.floor(values)) or np.any(values[X == 0] != 0):
                raise ValueError("invalid bootstrap counts or support")
            if any(sum(map(int, col)) != t for col, t in zip(raw.T, trials, strict=True)):
                raise ValueError("bootstrap trial count mismatch")
            Y = raw.astype(np.int64)
        else:
            # A valid multinomial can itself produce a count that binary64
            # cannot encode. Keep whole draws integer until arithmetic starts.
            Y = np.zeros(X.shape, dtype=np.int64)
            if columns is None:
                columns = sampling_columns(X, masses)
            for j, n in enumerate(trials):
                if not n:
                    continue
                occupied, probabilities = columns[j]
                if len(occupied) == 1:
                    Y[occupied[0], j] = n
                    continue
                Y[occupied, j] = rng.multinomial(n, probabilities)
        masses = np.asarray(trials, dtype=np.float64)
        if settings["normalize"] or settings["burden_multiplier"] is not None:
            Y = Y.astype(np.float64)
    elif "bootstrap" in draws:
        raise ValueError("supplied a bootstrap while bootstrapping is disabled")
    else:
        Y = X.copy(order="C")
    if not np.isfinite(masses).all() or not np.any(masses > 0):
        raise ValueError("preparation requires finite totals and positive mass")
    if settings["normalize"]:
        np.divide(Y, masses, where=masses > 0, out=Y)
        masses = Y.sum(axis=0)
    multiplier = settings["burden_multiplier"]
    if multiplier is not None:
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            mean = masses.mean()
            if not np.isfinite(mean):
                mean = (masses / masses.max()).mean() * masses.max()
            target = float(multiplier) * X.shape[0]
            scale = target / mean
            if np.isfinite(scale) and scale > 0:
                Y *= scale
            else:
                Y = (Y / mean) * target
    if not np.isfinite(Y).all() or np.any(Y < 0) or not np.any(Y > 0):
        raise ArithmeticError("invalid transformed counts")
    return Y


def initialize_profiles(Z, rank, method, rng, draws):
    f, n = Z.shape
    if "P" in draws:
        P = _draw(draws, "P", (f, rank))
    elif method == "random":
        P = rng.dirichlet(np.ones(f), size=rank).T.copy()
    elif method == "flat":
        P = np.full((f, rank), 1.0 / f)
    elif method == "spa":
        normalized = Z / Z.sum(axis=0)
        residual = normalized.copy()
        indices = []
        for _ in range(rank):
            norms = np.sum(residual * residual, axis=0)
            idx = int(np.argmax(norms))
            indices.append(idx)
            v = residual[:, idx]
            if norms[idx] > 2.0**-52:
                residual -= np.outer(v, (v @ residual) / norms[idx])
            else:
                residual[:, idx] = 0.0
        P = normalized[:, indices].copy()
    elif method in ("nndsvd", "nndsvda", "nndsvdar"):
        if rank > min(f, n):
            raise ValueError("rank exceeds NNDSVD dimensions")
        left, singular, right = np.linalg.svd(Z.T, full_matrices=False)
        P = np.zeros((f, rank))
        P[:, 0] = np.sqrt(singular[0]) * np.abs(right[0])
        for k in range(1, rank):
            x, y = left[:, k], right[k]
            if x[np.argmax(np.abs(x))] < 0:
                x, y = -x, -y
            best = 0.0
            for sign in (1, -1):
                p, q = np.maximum(sign * x, 0), np.maximum(sign * y, 0)
                q_norm = np.linalg.norm(q)
                product = np.linalg.norm(p) * q_norm
                if product >= best and singular[k] * product > 0:
                    P[:, k] = np.sqrt(singular[k] * product) * q / q_norm
                    best = product
        P[P < 1e-6] = 0.0
        missing = P == 0
        if method == "nndsvda":
            P[missing] = Z.mean()
        elif method == "nndsvdar":
            P[missing] = Z.mean() * np.abs(rng.standard_normal(missing.sum())) / 100
    else:
        raise ValueError(f"unknown initialization {method}")
    totals = P.sum(axis=0)
    if np.any(P < 0) or np.any(totals <= 0) or not np.isfinite(totals).all():
        raise ArithmeticError("invalid or empty starting profile")
    return np.maximum(P / totals, EPS)


@njit(cache=True)
def _dot(x, y):
    total = 0.0
    for j in range(len(x)):
        total += x[j] * y[j]
    return total


@njit(cache=True)
def _sumabs(x):
    # Preserve the sequential binary64 reduction without a temporary per row step.
    total = 0.
    for v in x:
        total += abs(v)
    return total


@njit(cache=True)
def _maxabs(x):
    peak = 0.
    for v in x:
        if math.isnan(v):
            return v
        peak = max(peak, abs(v))
    return peak


@njit(cache=True, inline="always")
def _direction(B, g, tau, L, factor, p):
    """Return the ascent slope and step 1-norm, or zeros on convergence."""
    d = len(g)
    grad_norm = _sumabs(g)
    if not math.isfinite(grad_norm):
        raise ArithmeticError("nonfinite embedding gradient")
    if grad_norm == 0:
        return 0.0, 0.0
    shift = 0.0
    for attempt in range(9):
        if attempt == 1:
            shift = max(1.0 / tau, 1e-12 * max(np.diag(B)))
        elif attempt > 1:
            shift *= 10
        valid = True
        # Build each Cholesky row and solve its forward equation immediately.
        for j in range(d):
            value = g[j]
            diagonal = B[j, j] + shift
            for k in range(j):
                entry = B[j, k]
                for l in range(k):
                    entry -= factor[j, l] * factor[k, l]
                element = entry / factor[k, k]
                factor[j, k] = element
                diagonal -= element * element
                value -= element * p[k]
            if not math.isfinite(diagonal) or diagonal <= 1e-18:
                valid = False
                break
            factor[j, j] = math.sqrt(diagonal)
            p[j] = value / factor[j, j]
        if not valid:
            continue
        for j in range(d - 1, -1, -1):
            value = p[j]
            for k in range(j + 1, d):
                value -= factor[k, j] * p[k]
            p[j] = value / factor[j, j]
        norm = slope = 0.0
        for j in range(d):
            norm += abs(p[j])
            slope += g[j] * p[j]
        if math.isfinite(norm) and math.isfinite(slope) and slope > 0:
            return slope, norm
        if attempt == 0 and slope == 0 and norm <= ROW_TOLERANCE_FACTOR * d:
            if norm == 0:
                return 0.0, 0.0
            scaled = _dot(g / _maxabs(g), p / _maxabs(p))
            if scaled > 0:
                quiet = True
                for i in range(len(L)):
                    if not abs(_dot(L[i], p)) <= ROW_TOLERANCE_FACTOR * d:
                        quiet = False
                        break
                if quiet:
                    return 0.0, 0.0
    max_grad = _maxabs(g)
    for j in range(d):
        p[j] = g[j] / max_grad
    slope = _dot(g, p)
    if slope <= 0 or not math.isfinite(slope):
        raise ArithmeticError("no usable embedding direction")
    return slope, _sumabs(p)


@njit(cache=True)
def _loss(h, rho, u):
    if u > 1.0:
        return math.exp(h + u) - rho * (1.0 + u)
    if abs(u) < 1e-4:
        return rho * u * u * (0.5 + u * (1 / 6 + u * (1 / 24 + u / 120)))
    return rho * (math.expm1(u) - u)


@njit(cache=True)
def _adjust(x, L, offset, offsets, q, tau, change):
    """Apply the small-coordinate proposal as one transaction."""
    for value in x:
        if 0 < abs(value) < EPS:
            break
    else:
        return
    gain = 0.0
    for j in range(len(x)):
        y = x[j]
        if 0 < abs(y) < EPS:
            y = math.copysign(EPS, y)
        change[j] = y - x[j]
        gain += change[j] * (q[j] - (y + x[j]) / (2 * tau))
    for i in range(len(L)):
        h = offset + offsets[i] + _dot(L[i], x)
        u = _dot(L[i], change)
        if h + u > LOG_RATE_CAP:
            return
        if abs(u) < 1e-4:
            gain -= math.exp(h) * math.expm1(u)
        else:
            gain -= math.exp(h + u) - math.exp(h)
    if math.isfinite(gain) and gain >= 0:
        for j in range(len(x)):
            if change[j] != 0:
                x[j] = math.copysign(EPS, x[j])


@njit(cache=True)
def _row_work(m, d):
    return (np.empty(m), np.empty(m), np.empty((d, d)), np.empty((d, d)),
            np.empty(d), np.empty(d), np.empty(d))


@njit(cache=True)
def _rows(rows, L, offsets, opposite_offsets, terms, tau, limit, steps, converged, work):
    """The two row passes share work arrays. Only the first m rates are live."""
    m, d = L.shape
    h, rates, B, factor, g, p, candidate = work
    delta = ROW_TOLERANCE_FACTOR * d
    for r in range(len(rows)):
        x, q = rows[r], terms[r]
        converged[r] = False
        steps[r] = 0
        for _ in range(limit):
            B.fill(0.0)
            for j in range(d):
                B[j, j] = 1.0 / tau
                g[j] = q[j] - x[j] / tau
            for i in range(m):
                h[i] = offsets[r] + opposite_offsets[i] + _dot(L[i], x)
                if h[i] > LOG_RATE_CAP:
                    raise ArithmeticError("embedding log rate exceeds 700")
                rho = math.exp(h[i])
                if not math.isfinite(rho):
                    raise ArithmeticError("nonfinite embedding rate")
                rates[i] = rho
            # Apply two consecutive outer products per traversal of B. Keep
            # each sum in observation order, including the odd trailing row.
            for i in range(0, m - 1, 2):
                for j in range(d):
                    w0 = rates[i] * L[i, j]
                    w1 = rates[i + 1] * L[i + 1, j]
                    g[j] = g[j] - w0 - w1
                    for k in range(j + 1):
                        B[j, k] = B[j, k] + w0 * L[i, k] + w1 * L[i + 1, k]
            if m % 2:
                i = m - 1
                for j in range(d):
                    weighted = rates[i] * L[i, j]
                    g[j] -= weighted
                    for k in range(j + 1):
                        B[j, k] += weighted * L[i, k]
            slope, norm = _direction(B, g, tau, L, factor, p)
            if slope == 0:
                converged[r] = True
                break
            gamma = 1.0
            for _trial in range(80):
                changed = False
                penalty = 0.0
                for j in range(d):
                    step = gamma * p[j]
                    candidate[j] = x[j] + step
                    changed |= candidate[j] != x[j]
                    penalty += step * step
                if not changed:
                    converged[r] = True
                    break
                gain = gamma * slope - penalty / (2.0 * tau)
                peak = 0.0
                for i in range(m):
                    # Backtracking is rare. Recompute on retries so ordinary
                    # steps need just one traversal and no prediction buffer.
                    change = _dot(L[i], p)
                    peak = max(peak, abs(change))
                    u = gamma * change
                    if h[i] + u > LOG_RATE_CAP:
                        gain = -math.inf
                        break
                    gain -= _loss(h[i], rates[i], u)
                if math.isfinite(gain) and gain >= 1e-4 * gamma * slope:
                    for j in range(d):
                        x[j] = candidate[j]
                    steps[r] += 1
                    converged[r] = gamma * norm <= delta and gamma * peak <= delta
                    break
                gamma *= 0.5
            else:
                raise ArithmeticError("embedding line search exhausted")
            if converged[r]:
                break
        _adjust(x, L, offsets[r], opposite_offsets, q, tau, p)


@njit(cache=True)
def _squares(values):
    total = 0.
    for value in values.flat:
        total += value * value
    return total


@njit(cache=True)
def _objective(Z, P, A, U, V, tau, constant, predicted):
    np.dot(P, A, predicted)
    value = -constant
    for f in range(len(Z)):
        for n in range(Z.shape[1]):
            mean = predicted[f, n]
            if not math.isfinite(mean) or mean <= 0:
                raise ArithmeticError("invalid objective prediction")
            value += Z[f, n] * math.log(mean) - mean
    value -= (U.size + V.size) / 2 * math.log(2 * math.pi * tau)
    value -= (_squares(U) + _squares(V)) / (2 * tau)
    if not math.isfinite(value):
        raise ArithmeticError("nonfinite objective")
    return value


@njit(cache=True, error_model="numpy")
def _allocate(Z, P, A, ratios, C):
    np.dot(P, A, ratios)
    # Validate the whole matrix before using any quotient. Independent
    # divisions can then be vectorized without relaxing IEEE arithmetic.
    valid = True
    for i in range(Z.size):
        mean = ratios.flat[i]
        valid &= (mean > 0.) & (mean <= np.finfo(np.float64).max)
        ratios.flat[i] = Z.flat[i] / mean
    if not valid:
        raise ArithmeticError("invalid allocation denominator")
    np.dot(P.T, ratios, C)
    C *= A


@njit(cache=True)
def _update_profiles(P, ratios, A, recoveries, first, iteration, Q):
    np.dot(ratios, A.T, Q)
    for k in range(Q.shape[1]):
        total = 0.0
        for f in range(len(P)):
            Q[f, k] *= P[f, k]
            total += Q[f, k]
        if total <= 0 or not math.isfinite(total):
            if not recoveries[k]:
                first[k] = iteration
            recoveries[k] += 1
            P[:, k] = max(1.0 / len(P), EPS)
        else:
            for f in range(len(P)):
                P[f, k] = max(Q[f, k] / total, EPS)


@njit(cache=True, nogil=True)
def _optimize(Z, totals, P, U, V, cap, minimum, interval, tolerance):
    K, N = len(U), len(V)
    a, b = np.zeros(K), np.zeros(N)
    tau = 1.0
    G = U @ V.T
    A = np.exp(G)
    ratios, C = np.empty_like(Z), np.empty_like(A)
    Q = np.empty(P.shape)
    u_terms, v_terms = np.empty_like(U), np.empty_like(V)
    work = _row_work(max(K, N), U.shape[1])
    log_totals = np.log(totals)
    constant = 0.0
    for value in Z.flat:
        constant += math.lgamma(1.0 + value)
    initial = _objective(Z, P, A, U, V, tau, constant, ratios)
    checked = initial
    recoveries = np.zeros(K, dtype=np.int64)
    first = np.zeros(K, dtype=np.int64)
    steps = np.zeros(K + N, dtype=np.int64)
    row_ok = np.zeros(K + N, dtype=np.bool_)
    converged = False
    iteration = 0
    while iteration < cap:
        iteration += 1
        if iteration > 1:
            np.dot(U, V.T, G)
        for n in range(N):
            peak = -math.inf
            for k in range(K):
                peak = max(peak, a[k] + G[k, n])
            scale = 0.0
            for k in range(K):
                A[k, n] = math.exp(a[k] + G[k, n] - peak)
                scale += A[k, n]
            if scale <= 0 or not math.isfinite(scale):
                raise ArithmeticError("invalid sample offset normalization")
            b[n] = log_totals[n] - peak - math.log(scale)
            for k in range(K):
                A[k, n] = totals[n] * A[k, n] / scale
        _allocate(Z, P, A, ratios, C)
        for k in range(K):
            peak = -math.inf
            for n in range(N):
                peak = max(peak, b[n] + G[k, n])
            scale = 0.0
            for n in range(N):
                scale += math.exp(b[n] + G[k, n] - peak)
            total = C[k].sum()
            if scale <= 0 or not math.isfinite(scale) or total <= 0 or not math.isfinite(total):
                raise ArithmeticError("invalid signature allocation or normalization")
            a[k] = math.log(total) - peak - math.log(scale)
        np.dot(C, V, u_terms)
        _rows(U, V, a, b, u_terms, tau, 100, steps[:K], row_ok[:K], work)
        np.dot(C.T, U, v_terms)
        _rows(V, U, b, a, v_terms, tau, 3, steps[K:], row_ok[K:], work)
        tau = max((_squares(U) + _squares(V)) / (U.size + V.size), EPS)
        if not math.isfinite(tau):
            raise ArithmeticError("nonfinite embedding variance")
        # A and ratios belong to the incoming allocation, even after both passes.
        _update_profiles(P, ratios, A, recoveries, first, iteration, Q)
        if iteration % interval == 0:
            previous = checked
            checked = _objective(Z, P, A, U, V, tau, constant, ratios)
            change = abs(checked - previous) / max(abs(previous), EPS)
            if iteration >= minimum and change < tolerance and row_ok.all():
                converged = True
                break
    # A cap between convergence checks still needs a current score when
    # comparing starts. Do not turn this into a convergence check.
    if iteration % interval:
        checked = _objective(Z, P, A, U, V, tau, constant, ratios)
    return (A, a, b, tau, initial, checked, steps, row_ok, iteration, converged,
            recoveries, first)


@njit(cache=True)
def errors(observed, predicted):
    """Generalized KL by specimen, retaining even very small positive errors."""
    scores = np.zeros(observed.shape[1])
    for f in range(len(observed)):
        for n in range(observed.shape[1]):
            x, y = observed[f, n], predicted[f, n]
            if y < 0 or not math.isfinite(y) or (x > 0 and y == 0):
                raise ArithmeticError("invalid reconstruction for generalized KL")
            if x == 0:
                term = y
            else:
                u = (x - y) / y
                if abs(u) < 1e-4:
                    term = (x - y) * u * (0.5 - u * (1/6 - u * (1/12 - u/20)))
                elif abs(u) < 0.5:
                    term = x * math.log1p(u) - (x - y)
                else:
                    ratio = x / y
                    log_ratio = (math.log(ratio) if math.isfinite(ratio) and ratio >= 2**-1022
                                 else math.log(x) - math.log(y))
                    # Near the binary64 limit x*log_ratio alone can overflow
                    # even when subtracting x makes the result representable.
                    term = x * (log_ratio - 1) + y
            if term < 0 or not math.isfinite(term):
                raise ArithmeticError("invalid generalized KL term")
            scores[n] += term
    total = scores.sum()
    if not math.isfinite(total):
        raise ArithmeticError("nonfinite generalized KL sum")
    return scores, total


def project(X, W):
    """Refit on the original scale, preserving solver-specific support evidence."""
    shifts = np.frexp(X.max(axis=0))[1]
    shifts[np.abs(shifts) <= 256] = 0
    if W.shape[1] > 1 and not shifts.any():
        H, Z, warnings = project_many(np.asarray(W, dtype=float), np.asarray(X, dtype=float))
    else:
        H, warnings = _project_columns(X, W, shifts)
        Z = W @ H
    scores, total = errors(X, Z)
    return dict(W=W, H=H, sample_errors=scores, total_error=total, warnings=warnings)


def _project_columns(X, W, shifts):
    """Handle one-component fits and targets that need power-of-two scaling."""
    H = np.empty((W.shape[1], X.shape[1]))
    warnings = []
    for n, x in enumerate(X.T):
        alternatives = []
        try:
            # An exact power-of-two normalization keeps the least-squares
            # products in range, including for the smallest subnormals.
            shift = shifts[n]
            target = x
            if shift:
                with np.errstate(under="ignore"):
                    target = np.ldexp(x, -shift)
                lost = np.flatnonzero((x > 0) & (target == 0))
                if len(lost):
                    raise ArithmeticError(f"rescaling erased positive channel {lost[0]}")
            h, _ = nnls(W, target, alternatives=alternatives)
            if shift:
                with np.errstate(over="ignore", under="ignore"):
                    scaled = np.ldexp(h, shift)
                if not np.isfinite(scaled).all() or np.any((h > 0) & (scaled == 0)):
                    raise ArithmeticError("unrepresentable NNLS coefficient")
                h = scaled
            H[:, n] = h
        except ArithmeticError as exc:
            raise ArithmeticError(f"sample {n}, components 0..{W.shape[1]-1}: {exc}") from exc
        if alternatives:
            warnings.append(f"sample {n} has alternative optimal supports {alternatives}")
    return H, warnings


def run_fit(X, rank, replicate, settings, rng, *, prepared=None, observed_burdens=None,
            trials=None, draws=None, columns=None):
    """Return all numerical fields. The public wrapper attaches matrix identities."""
    draws = {} if draws is None else draws
    if set(draws) - {"bootstrap", "P", "U", "V"}:
        raise ValueError("unknown supplied fit draw")
    if prepared is None:
        Y = prepare(X, settings, rng, observed_burdens=observed_burdens, trials=trials, draws=draws,
                    columns=columns)
        Y = np.asarray(Y, dtype=np.float64)
    else:
        if "bootstrap" in draws:
            raise ValueError("isolated fitting receives prepared data")
        Y = np.asarray(prepared, dtype=np.float64)
    Z = np.maximum(np.ascontiguousarray(Y), EPS)
    optimizer_totals = Z.sum(axis=0)
    if not np.isfinite(optimizer_totals).all():
        raise ArithmeticError("nonfinite floored totals")
    dim = settings["embedding_dimension"] or rank
    P = initialize_profiles(Z, rank, settings["initialization"], rng, draws)
    U = _draw(draws, "U", (rank, dim)) if "U" in draws else rng.standard_normal((rank, dim))
    shape = (Z.shape[1], dim)
    V = _draw(draws, "V", shape) if "V" in draws else rng.standard_normal(shape)
    (A, a, b, tau, initial, checked, steps, row_ok, iterations, converged,
     recoveries, first) = _optimize(
        Z, optimizer_totals, P, U, V, settings["max_iter"], settings["min_iter"],
        settings["check_interval"], float(settings["tolerance"]),
    )
    internal_samples, internal = errors(Y, P @ A)
    report = project(X, P / P.sum(axis=0))
    for k in np.flatnonzero(recoveries):
        report["warnings"].append(
            f"rank {rank} replicate {replicate} component {k}: profile recovered "
            f"{recoveries[k]} time(s), first at iteration {first[k]}"
        )
    report.update(
        rank=rank, replicate=replicate, P=P, A=A, U=U, V=V, a=a, b=b, tau=tau,
        embedding_dimension=dim, iterations=iterations, converged=converged,
        row_steps=steps, row_converged=row_ok, initial_objective=initial,
        last_checked_objective=checked, internal_error=internal, internal_sample_errors=internal_samples,
    )
    return report
