"""Forward KL projection and globally bounded search over catalog subsets.

Internally each row of the basis is a reference. Channels with zero target
mass are omitted *after* normalization, so missing mass is still penalized.
"""
import math

import numpy as np
from numba import njit


# In nats per unit target mass. Pruning uses a conservative upper bound.
_GUARD = 1e-11
_GAP = 1e-8


@njit(cache=True, fastmath={"reassoc", "contract"})
def _dot(a, b):
    total = 0.
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


@njit(cache=True)
def _clip(basis, p, q, discount):
    """Attenuate optional columns to tighten the subtree bound.

    For each reference j, spend at most discount on sum p log(Cj / C'j)
    by clipping the largest log ratios to q at a common level. At every
    channel the ratio of two mixtures is at most the largest column ratio,
    hence its log is at most the sum of the nonnegative column log ratios.
    So each included optional column loses at most discount in log score.
    """
    clipped = basis.copy()
    if discount <= 2 * _GUARD:
        return clipped
    ratios = np.empty(len(p))
    for j in range(len(basis)):
        for i in range(len(p)):
            ratios[i] = math.log(basis[j, i]) - math.log(q[i]) if basis[j, i] else -math.inf
        mass, excess, cap = 0., 2 * _GUARD - discount, -math.inf
        for i in np.argsort(ratios)[::-1]:
            if ratios[i] <= cap:
                break
            mass += p[i]
            excess += p[i] * ratios[i]
            cap = excess / mass
        factor = math.exp(cap)
        if not (0. < factor < math.inf):
            continue
        spent = 0.
        for i in range(len(p)):
            v = min(basis[j, i], factor * q[i])
            if v < basis[j, i]:
                if v == 0.:
                    spent = math.inf
                    break
                spent += p[i] * math.log(basis[j, i] / v)
                clipped[j, i] = v
        # Check the actual rounded column. Keeping the original is always safe.
        if not spent + _GUARD <= discount:
            clipped[j] = basis[j]
    return clipped


@njit(cache=True)
def _enter(p, q, column):
    """Ascend towards an inactive reference by bisecting the derivative."""
    diff = column / q - 1.
    lo, hi = 0., 1.
    # A rare channel can give a large gradient but a tiny optimal weight.
    # Always find a positive ascending step before handing back to Newton.
    while hi - lo > 2.**-14 or lo == 0.:
        step = (lo + hi) * .5
        if step == 0.:
            break
        slope = 0.
        for i in range(len(p)):
            slope += p[i] * diff[i] / (1. + step * diff[i])
        if slope > 0.:
            lo = step
        else:
            hi = step
    return lo


@njit(cache=True)
def _newton(p, q, profiles, g, weights, active):
    """Take a damped Newton step within the simplex face, possibly dropping a column."""
    k = len(active) - 1
    pivot = np.argmax(weights[active])
    active[k], active[pivot] = active[pivot], active[k]
    base = active[k]
    # Eliminate the heaviest component. The negative Hessian is a Gram
    # matrix. Solve by Cholesky, regularizing only the search direction
    # in the presence of redundant references. The bound uses the true score.
    inv = np.sqrt(p) / q
    scaled = np.empty((k, len(p)))
    lower = np.empty((k, k))
    direction = np.empty(k + 1)
    for j in range(k):
        a = active[j]
        for i in range(len(p)):
            scaled[j, i] = (profiles[a, i] - profiles[base, i]) * inv[i]
        rhs = g[a] - g[base]
        for l in range(j + 1):
            v = _dot(scaled[j], scaled[l])
            if l == j:
                v += max(1., v) * 1e-12
            for t in range(l):
                v -= lower[j, t] * lower[l, t]
            if l == j:
                if not v > 0.:
                    return False
                lower[j, j] = 1. / math.sqrt(v)
                direction[j] = rhs * lower[j, j]
            else:
                lower[j, l] = v * lower[l, l]
                rhs -= lower[j, l] * direction[l]
    direction[k] = 0.
    for j in range(k - 1, -1, -1):
        for l in range(j + 1, k):
            direction[j] -= lower[l, j] * direction[l]
        direction[j] *= lower[j, j]
        direction[k] -= direction[j]

    step, drop, slope = 1., -1, 0.
    delta = np.zeros(len(p))
    for j, a in enumerate(active):
        v = direction[j]
        if v < 0. and weights[a] <= -step * v:
            step, drop = -weights[a] / v, a
        slope += g[a] * v
        for i in range(len(p)):
            delta[i] += v * profiles[a, i]
    for _ in range(50):
        gain = 0.
        for i in range(len(p)):
            z = step * delta[i] / q[i]
            if z <= -1 + _GUARD:
                gain = -math.inf
                break
            gain += p[i] * math.log1p(z)
        if gain >= step * slope * .001 - 1e-15:
            for j, a in enumerate(active):
                weights[a] = 0. if a == drop else max(0., weights[a] + step * direction[j])
            return True
        step *= .5
        drop = -1
    return False


@njit(cache=True, nogil=True)
def _project(profiles, p, allowed, start, threshold, tolerance):
    """Maximize sum p log q on a simplex, returning feasible and upper scores."""
    w = start.copy()
    w[~allowed] = 0.
    ids = np.flatnonzero(allowed)
    if w.sum() == 0.:
        w[ids] = 1.
    best, upper = -math.inf, math.inf
    solution = np.zeros_like(w)
    g = np.zeros_like(w)
    q = np.empty_like(p)
    for iteration in range(200):
        w /= w.sum()
        active = np.flatnonzero(w)
        q.fill(0.)
        for a in active:
            for i in range(len(p)):
                q[i] += w[a] * profiles[a, i]
        if q.min() <= 0.:
            if len(active) == len(ids):
                return solution, -math.inf, -math.inf
            if iteration == 0:
                w[ids] = 1.
                continue
            break
        score = 0.
        for i in range(len(p)):
            score += p[i] * math.log(q[i])
        # The only feasible weights on a singleton are already optimal.
        if len(ids) == 1:
            return w, score, score + _GUARD
        if score > best:
            best = score
            solution[:] = w
        ratio = p / q
        enter = ids[0]
        for a in ids:
            g[a] = _dot(profiles[a], ratio)
            if g[a] > g[enter]:
                enter = a
        # Jensen: L(v)-L(w) <= log(v'g) <= log(max g) for every mixture v.
        high = g[enter]
        upper = min(upper, score + math.log(high) + _GUARD)
        if upper < threshold or upper - best <= tolerance:
            break
        if w[enter] == 0. and high - 1. > 1.2 * (g[active].max() - 1.):
            step = _enter(p, q, profiles[enter])
            if not step:
                break
            w *= 1. - step
            w[enter] = step
        elif len(active) == 1 or not _newton(p, q, profiles, g, w, active):
            break
    return solution, best, upper


def _search(basis, p, penalty):
    """Depth-first search. Every support is priced when its last member enters."""
    m = len(basis)
    if m == 1:
        return np.ones(1), 0., 1
    all_ids = np.ones(m, dtype=bool)
    start = np.full(m, 1. / m)
    # A short EM run supplies a sparse warm start only. Every allowed
    # reference can re-enter, including those with zero initial weight.
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for _ in range(30):
            start *= basis @ (p / (start @ basis))
    start[start < .01] = 0.
    w, best, bound = _project(basis, p, all_ids, start, -math.inf,
                              3e-11 if penalty == 0. else 1e-6)
    if penalty == 0.:
        return w, bound - best, 1

    # Tighten the relaxation twice using its own latest predicted spectrum.
    # Each optional column can lose at most one penalty in log score.
    # A larger discount could prune an optimal multi-column support.
    discount = .975 * penalty
    first = _clip(basis, p, w @ basis, discount)
    w, _, _ = _project(first, p, all_ids, w, -math.inf, 1e-6)
    clipped = _clip(basis, p, w @ first, discount)
    relaxed = clipped.copy()
    best = bound = -math.inf
    winner = None
    # Branches include or exclude one free index and are disjoint. Count
    # the root once. Only exclusion changes the allowed set. The candidate
    # equals that set precisely when just one index remains free.
    visits = 1
    zero = np.zeros(m)
    stack = [(all_ids, np.zeros(m, dtype=bool), w)]
    while stack:
        allowed, required, warm = stack.pop()
        # Strict extensions pay for every required reference and at
        # least one extra attenuated column, even if the relaxed solution
        # puts zero weight on some required references.
        charge = penalty * (required.sum() + 1)
        cost = charge - discount
        relaxed[required] = basis[required]
        w, _, upper = _project(relaxed, p, allowed, warm, best + cost, 1e-6)
        relaxed[required] = clipped[required]
        if upper == -math.inf or upper - cost < best:
            continue
        open_ids = np.flatnonzero(allowed & ~required)
        split = open_ids[w[open_ids].argmax()]
        plus = required.copy()
        plus[split] = True
        visits += len(open_ids) > 1
        candidate, score, upper_exact = _project(basis, p, plus, zero, best + charge, 3e-11)
        bound = max(bound, upper_exact - charge)
        value = score - charge
        if math.isfinite(value) and value >= best - _GUARD:
            if value > best + _GUARD or _prefer(candidate, winner):
                best, winner = value, candidate
        if len(open_ids) > 1 and upper - cost >= best:
            visits += 1
            less = allowed.copy()
            less[split] = False
            stack.append((less, required, w))
            stack.append((allowed, plus, w))
    if winner is None:
        raise ArithmeticError("no feasible sparse KL solution")
    return winner, bound - best, visits


def _prefer(a, b):
    i, j = np.flatnonzero(a), np.flatnonzero(b)
    return (len(i), tuple(i)) < (len(j), tuple(j))


def solve(C, p, penalty):
    """Return weights, forward KL, objective gap bound and distinct sets visited.

    C and p must already be normalized. Zero penalty fixes the panel. Within
    numerical ties, prefer fewer active references and then catalog order.
    """
    p = np.asarray(p, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    if p.ndim != 1 or C.ndim != 2 or C.shape[0] != len(p) or not np.isfinite(penalty) or penalty < 0.:
        raise ValueError("expected compatible KL inputs and a nonnegative finite penalty")
    use = p > 0
    basis = np.ascontiguousarray(C[use].T, dtype=np.float64)
    p = np.ascontiguousarray(p[use], dtype=np.float64)
    if not p.size or not basis.any(axis=0).all():
        raise ValueError("infeasible KL fit: positive mass required on every occupied channel")
    # Give a very small channel headroom for the divisions by q in EM,
    # gradient and Newton updates. Multiplying every reference in that
    # channel by the same power of two preserves zeros and adds a constant
    # to all log scores. Even a unit entry remains safely representable.
    scale = 2.**512
    small = ((basis > 0.) & (basis < 1. / scale)).any(axis=0)
    if small.any():
        basis[:, small] *= scale
    w, gap, visits = _search(basis, p, penalty)
    if not (0. <= gap <= _GAP and np.all(w >= 0.) and abs(w.sum() - 1.) < 1e-12):
        raise ArithmeticError(f"could not certify sparse KL fit, gap {gap}")
    # Undo the scale in log space so a subnormal mixture need not round to zero.
    q = w @ basis
    if q.min() <= 0.:
        raise ArithmeticError("underflow in fitted KL probabilities")
    log_q = np.log(q)
    if small.any():
        log_q[small] -= math.log(scale)
    kl = p @ (np.log(p) - log_q)
    if not math.isfinite(kl):
        raise ArithmeticError("nonfinite KL loss")
    return w, max(0., float(kl)), float(gap), visits
