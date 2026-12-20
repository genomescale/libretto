"""Replicate filtering, consensus and rank selection (specification §§5–7)."""

import math

import numpy as np
from scipy.cluster.hierarchy import ward
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

from .data import numeric_array
from .optimizer import project


def assignment(cost):
    """Minimum-cost injective row-to-column map, lexicographically first at ties.

    Binary64 costs share a power-of-two denominator. Append a base-(m+1)
    encoding of the assignment as low-order integer digits. A one-unit
    difference in the exact cost then always dominates the tie breaker.
    """
    cost = numeric_array(cost, signed=True)
    n, m = cost.shape
    if n > m:
        raise ValueError("assignment requires finite costs and at least as many columns as rows")
    return _assignment(cost)


def _assignment(cost):
    """Assign validated binary64 costs, including internal distance blocks."""
    n, m = cost.shape
    # If the first minimum in each row uses a distinct column, this attains
    # the row-wise lower bound and is already lexicographically first.
    first = cost.argmin(axis=1)
    if np.bincount(first).max() == 1:
        return first
    ratios = [[x.as_integer_ratio() for x in row] for row in cost.tolist()]
    scale = max((d for row in ratios for _, d in row), default=1)
    radix = m + 1
    unit = radix ** n
    weights = [
        [p * (scale // d) * unit + j * radix ** (n - i - 1)
         for j, (p, d) in enumerate(row)]
        for i, row in enumerate(ratios)
    ]

    # Hungarian shortest augmenting paths. Column zero roots each search.
    u, v = [0] * (n + 1), [0] * (m + 1)
    matched, prev = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        matched[0] = i
        used, slack = [False] * (m + 1), [math.inf] * (m + 1)
        col = 0
        while matched[col]:
            used[col] = True
            row = matched[col]
            delta, target = math.inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    reduced = weights[row - 1][j - 1] - u[row] - v[j]
                    if reduced < slack[j]:
                        slack[j], prev[j] = reduced, col
                    if slack[j] < delta:
                        delta, target = slack[j], j
            for j in range(m + 1):
                if used[j]:
                    u[matched[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            col = target
        while col:
            matched[col] = matched[prev[col]]
            col = prev[col]
    result = np.empty(n, dtype=np.int64)
    for j, i in enumerate(matched[1:]):
        if i:
            result[i - 1] = j
    return result


def _median(values):
    """Midpoint of finite nonnegative errors, preserving the smallest subnormals."""
    middle = len(values) // 2
    if len(values) % 2:
        return float(np.partition(values, middle)[middle])
    central = np.partition(values, (middle - 1, middle))
    a, b = map(float, central[middle - 1:middle + 1])
    total = a + b
    return total / 2 if math.isfinite(total) else a / 2 + b / 2


def retain(fits, settings):
    """Apply the one-sided MAD cutoff to pre-restart reconstruction errors."""
    totals = np.array([fit["total_error"] for fit in fits])
    if not np.isfinite(totals).all() or (totals < 0).any():
        raise ArithmeticError("invalid replicate errors")
    if len(fits) == 1:
        return [0], dict(method="mad", applied=False)
    median = _median(totals)
    mad = _median(np.abs(totals - median))
    allowance = settings["filter_multiplier"] * mad
    boundary = median + allowance
    if not math.isfinite(boundary):
        raise ArithmeticError("nonfinite mad filter boundary")
    kept = np.flatnonzero(totals - median <= allowance).tolist()
    return kept, dict(method="mad", applied=True, median=median, mad=mad, boundary=boundary)


def distances(population):
    """Pairwise cosine dissimilarities between profile columns."""
    population = np.asarray(population, dtype=np.float64)
    gram = population.T @ population
    norms = np.diag(gram).copy()
    if np.any(norms <= 0):
        raise ArithmeticError("zero-length profile")
    # Reuse the Gram matrix. Only the denominator needs a temporary block.
    for start in range(0, len(norms), 128):
        rows = slice(start, start + 128)
        scale = np.outer(norms[rows], norms)
        gram[rows] /= np.sqrt(scale, out=scale)
    np.subtract(1., gram, out=gram)
    np.maximum(gram, 0., out=gram)
    np.fill_diagonal(gram, 0.)
    if not np.isfinite(gram).all() or not np.array_equal(gram, gram.T):
        raise ArithmeticError("invalid cosine dissimilarities")
    return gram


def _fit_distances(distance, k):
    """Mean cosine costs of optimal one-to-one matches between whole fits."""
    count = len(distance) // k
    costs = np.zeros((count, count))
    for i in range(count):
        for j in range(i + 1, count):
            pair = distance[i*k:(i+1)*k, j*k:(j+1)*k]
            # Only the scalar optimum matters here. Resolve column ties
            # lexicographically when aligning to the winning fit below.
            costs[i, j] = costs[j, i] = math.fsum(pair[linear_sum_assignment(pair)]) / k
    return costs


def _medoid(costs, group):
    """Members are in replicate order, so the earliest wins a tie."""
    return min(group, key=lambda i: math.fsum(costs[i, group]))


def _ward_cuts(costs, limit):
    """Yield one candidate per qualifying group count, skipping small branches."""
    n = len(costs)
    if n < 2 or limit < 2:
        return
    # Interpret the matched costs as squared dissimilarities. A constant
    # off-diagonal shift makes them Euclidean without changing Ward's order.
    means = costs.mean(axis=0)
    gram = -.5 * (costs - means[None, :] - means[:, None] + means.mean())
    shift = max(0., -2 * np.linalg.eigvalsh(gram)[0])
    children = ward(np.sqrt(squareform(costs, checks=False) + shift))[:, :2].astype(int)
    members = [[i] for i in range(n)]
    for left, right in children:
        members.append(sorted(members[left] + members[right]))

    active = {len(members) - 1: members[-1]}
    for parent in range(len(members) - 1, n - 1, -1):
        if parent not in active:
            continue
        large = [i for i in children[parent - n] if 10 * len(members[i]) >= n]
        # Keep a terminal group if both children are too small. A single
        # qualifying child replaces its parent without consuming a split.
        if large:
            del active[parent]
            for child in large:
                active[child] = members[child]
        if len(large) == 2:
            yield list(active.values())
            if len(active) == limit:
                break


def restart_medoids(profiles, limit=4):
    """Choose restart indices within the retained, pre-restart fit population.

    Score only groups of at least 10% of the original survivors. Any skipped
    fits still receive all restart attempts and contribute to consensus.
    """
    if limit == 0:
        return ()
    n, _, k = profiles.shape
    costs = _fit_distances(distances(np.concatenate(profiles, axis=1)), k)
    groups = [list(range(n))]
    best = -1.
    for candidate in _ward_cuts(costs, limit):
        scores = _silhouettes(costs, candidate)
        score = np.average(scores, weights=list(map(len, candidate)))
        if score >= .50 and score > best:
            groups, best = candidate, score
    groups.sort(key=lambda g: (-len(g), g[0]))
    return tuple(_medoid(costs, group) for group in groups)


def group_profiles(pooled, rank):
    """Align each retained winner to the overall medoid, in first-fit order."""
    n = pooled.shape[1]
    if rank == n:
        return [[i] for i in range(n)], np.ones(rank)
    if rank == 1:
        return [list(range(n))], np.ones(1)
    distance = distances(pooled)
    count = n // rank
    anchor = _medoid(_fit_distances(distance, rank), range(count))
    rows = distance[anchor*rank:(anchor+1)*rank]
    groups = [[] for _ in range(rank)]
    for i in range(count):
        columns = range(rank) if i == anchor else _assignment(rows[:, i*rank:(i+1)*rank])
        for group, column in zip(groups, columns, strict=True):
            group.append(i*rank + int(column))
    groups.sort()
    return groups, _silhouettes(distance, groups)


def _silhouettes(D, groups):
    """Group means, excluding any unassigned members from both distances."""
    means = np.stack([D[:, group].mean(axis=1) for group in groups], axis=1)
    scores = np.zeros(len(groups))
    for j, members in enumerate(groups):
        size = len(members)
        if size == 1:
            continue
        a = means[members, j] * size / (size - 1)
        means[members, j] = math.inf
        b = means[members].min(axis=1)
        denominator = np.maximum(a, b)
        scores[j] = np.divide(b-a, denominator, where=denominator > 0,
                              out=np.zeros(size)).mean()
    return scores


def stability(scores, supports, fraction):
    return dict(pooled_silhouette=float(np.average(scores, weights=supports)),
                mean_silhouette=float(scores.mean()), min_silhouette=float(scores.min()),
                retained_fraction=fraction)


def summarize_rank(X, rank, fits, screened):
    retained, filter_evidence = screened
    pooled = np.concatenate([fits[i]["W"] for i in retained], axis=1)
    groups, scores = group_profiles(pooled, rank)
    supports = np.array([len(group) for group in groups])
    W = np.empty((pooled.shape[0], rank))
    mixed = np.zeros(rank, dtype=bool)
    for j, group in enumerate(groups):
        columns = pooled[:, group]
        if len(group) == 1 or np.all(columns == columns[:, :1]):
            # Already normalized by the producer. Even one rounding step can
            # change the support of the subsequent original-scale projection.
            W[:, j] = columns[:, 0]
        else:
            W[:, j] = columns.mean(axis=1)
            mixed[j] = True
    if mixed.any():
        np.divide(W, W.sum(axis=0), out=W, where=mixed)
    result = project(X, W)
    result.update(
        rank=rank, retained=retained, groups=groups, supports=supports, silhouettes=scores,
        **stability(scores, supports, len(retained) / len(fits)),
        filter_evidence=filter_evidence,
    )
    return result


def select_rank(ranks, burdens, panel_penalty):
    """Charge for each eligible reference once, including names unused by every specimen."""
    n_samples = len(burdens)
    grid = [r["rank"] for r in ranks]
    # Scale before averaging so even finite burdens near the binary64 limit are safe.
    scale = max(burdens)
    weights = [float(n / scale) for n in burdens]
    total = math.fsum(weights)
    means, charges, scores = [], [], []
    for row in ranks:
        loss = math.sumprod(weights, row["refit_objectives"]) / total
        charge = panel_penalty * len(row["panel"])
        if not math.isfinite(loss + charge):
            raise ArithmeticError("nonfinite penalized panel score")
        means.append(loss)
        charges.append(charge)
        scores.append(loss + charge)
    selected = grid[scores.index(min(scores))]
    decision = dict(tested_ranks=grid, rule="fully_penalized", refit_loss=tuple(means),
                    panel_cost=tuple(charges), scores=tuple(scores), selected_rank=selected,
                    boundary=None, specimen_limit=None, warnings=[])
    lower, upper = grid[0], grid[-1]
    if lower == upper:
        return decision
    if selected == upper:
        decision.update(boundary="upper", specimen_limit=(upper == n_samples))
    elif selected == lower and lower > 1:
        decision["boundary"] = "lower"
    if decision["boundary"]:
        decision["warnings"].append(f"selected rank at {decision['boundary']} search boundary")
    return decision
