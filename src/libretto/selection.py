"""Replicate filtering, consensus and rank selection (specification §§5–7)."""

from fractions import Fraction
import math

import numpy as np
from numba import njit
from scipy.cluster.hierarchy import ward
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from scipy.stats import mannwhitneyu

from .data import has_mask, numeric_array
from .optimizer import project

REFERENCE_COUNT = 50
# Below this size, dispatch can take longer than building the reference tree.
_PARALLEL_PROFILES = 100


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


def compare(x, y, percentile=90.0):
    """One-sided Mann–Whitney probabilities, first vector greater than second."""
    x, y = np.asarray(x), np.asarray(y)
    pooled = np.concatenate((x, y))
    if pooled.min() == pooled.max():
        return 1.0, 0.5
    cutoff = np.percentile(pooled, percentile, method="linear")
    p = mannwhitneyu(x, y, alternative="greater", method="auto").pvalue
    if cutoff == pooled.max():
        return float(p), 0.5
    mx, my = np.where(x > cutoff, x, 0.0), np.where(y > cutoff, y, 0.0)
    tail = mannwhitneyu(mx, my, alternative="greater", method="auto").pvalue
    return float(p), float(tail)


def _median(values):
    """Midpoint of finite nonnegative errors, preserving the smallest subnormals."""
    middle = len(values) // 2
    if len(values) % 2:
        return float(np.partition(values, middle)[middle])
    central = np.partition(values, (middle - 1, middle))
    a, b = map(float, central[middle - 1:middle + 1])
    total = a + b
    return total / 2 if math.isfinite(total) else a / 2 + b / 2


def retain(fits, settings, *, probabilities=None):
    """Apply the filter, reusing recorded distribution probabilities during verification."""
    method = settings["filter"]
    totals = np.array([fit["total_error"] for fit in fits])
    if not np.isfinite(totals).all() or (totals < 0).any():
        raise ArithmeticError("invalid replicate errors")
    if len(fits) == 1 or method is None:
        return list(range(len(fits))), dict(method=method, applied=False)
    evidence = dict(method=method, applied=True)
    if method == "distribution":
        best = int(totals.argmin())
        if probabilities is None:
            reference = fits[best]["sample_errors"]
            probabilities = [compare(f["sample_errors"], reference, settings["tail_percentile"])
                             for f in fits]
        kept = [i for i, pair in enumerate(probabilities) if min(pair) > settings["filter_alpha"]]
        evidence.update(reference=best, probabilities=probabilities)
    else:
        multiplier = settings["filter_multiplier"]
        if method == "mad":
            median = _median(totals)
            mad = _median(np.abs(totals - median))
            kept = np.flatnonzero(totals - median <= multiplier * mad).tolist()
            evidence.update(median=median, mad=mad, boundary=median + multiplier * mad)
        elif method == "relative":
            threshold = (1 + multiplier) * float(totals.min())
            kept = np.flatnonzero(totals <= threshold).tolist()
            evidence.update(boundary=threshold)
        else:
            raise ValueError("unknown replicate filter")
        if not math.isfinite(evidence["boundary"]):
            raise ArithmeticError(f"nonfinite {method} filter boundary")
    if not kept:
        raise ArithmeticError("no retained replicate")
    return kept, evidence


def distances(population, metric="cosine"):
    """Profiles occupy columns. Validate every custom result without repair."""
    size = population.shape[1]
    if callable(metric):
        raw = metric(population.copy())
        if has_mask(raw) or np.asarray(raw).dtype.kind not in "fiu":
            raise ValueError("dissimilarities must be real numeric values")
        dist = np.asarray(raw)
    elif metric == "euclidean":
        from scipy.spatial.distance import pdist, squareform
        dist = squareform(pdist(population.T, metric="euclidean"))
    elif metric == "cosine":
        gram = population.T @ population
        norms = np.diag(gram)
        if np.any(norms <= 0):
            raise ArithmeticError("zero-length profile")
        dist = np.maximum(1.0 - gram / np.sqrt(np.outer(norms, norms)), 0.0)
        np.fill_diagonal(dist, 0.0)
    else:
        raise ValueError("unknown gap dissimilarity")
    if (dist.shape != (size, size) or not np.isfinite(dist).all() or np.any(dist < 0)
            or not np.array_equal(dist, dist.T) or np.any(dist.diagonal() != 0)):
        raise ValueError("invalid dissimilarities, expected a finite symmetric distance matrix")
    return np.asarray(dist, dtype=np.float64)


@njit(cache=True)
def _weighted_sum(distance, links, sizes, i, j, weight, bits):
    """Add original binary64 terms and multiply by an integer, exactly."""
    # frexp(d) = (mantissa, e), with -1073 <= e <= 1024. In units
    # of 2**-1126, each value has 53 bits starting at offset e+1073.
    # Reserve 2*63 further bits for the pair count and weight.
    digits = np.zeros((2150 + 126 + bits - 1) // bits, dtype=np.int64)
    for _ in range(sizes[i]):
        col = j
        for _ in range(sizes[j]):
            mantissa, e = math.frexp(distance[i, col])
            value = int(mantissa * 2.0**53)
            index, shift = divmod(e + 1073, bits)
            while value:
                width = bits - shift
                digits[index] += (value & ((1 << width) - 1)) << shift
                value >>= width
                index += 1
                shift = 0
            col = links[col]
        i = links[i]
    # Normalize the sum before multiplying so both operations fit int64.
    carry = product_carry = 0
    for index, value in enumerate(digits):
        carry, digit = divmod(value + carry, 1 << bits)
        product_carry, digits[index] = divmod(digit * weight + product_carry, 1 << bits)
    return digits


@njit(cache=True)
def _exact_precedes(distance, links, sizes, i, j, k, l):
    """Compare two exact means by cross multiplication."""
    p, q = sizes[i] * sizes[j], sizes[k] * sizes[l]
    # Leave room in each signed digit for up to max(p, q) contributions.
    bits = 62 - math.frexp(float(max(p, q)))[1]
    x = _weighted_sum(distance, links, sizes, i, j, q, bits)
    y = _weighted_sum(distance, links, sizes, k, l, p, bits)
    for index in range(len(x) - 1, -1, -1):
        if x[index] != y[index]:
            return x[index] < y[index]
    return (i, j) < (k, l)


@njit(cache=True, inline="always")
def _bounds(mean, tolerance):
    # A term passes through fewer than n nonnegative additions and one
    # division. Allow for uncertainty in both means and underflow. This
    # interval triggers an inspection of the original values, never a tie.
    error = max(tolerance * mean, np.finfo(np.float64).tiny)
    return mean - error, mean + error


@njit(cache=True, inline="always")
def _precedes(i, j, k, l, uniform, sizes, distance, links):
    if uniform[i, j] and uniform[k, l]:
        return (distance[i, j], i, j) < (distance[k, l], k, l)
    return _exact_precedes(distance, links, sizes, i, j, k, l)


@njit(cache=True, nogil=True)
def _hierarchy(distance):
    """Average linkage with active clusters indexed by least original member.

    Cache each upper-triangle row's minimum. Merging into the lower index
    invalidates only the changed row and rows whose best neighbor has moved.
    """
    n = len(distance)
    # The lower triangle holds cross sums. The upper triangle holds the
    # means used for row scans. A constant cross-distance is its own mean.
    D = distance.astype(np.float64)
    # A finite dispersion can have an overflowing sum of unnormalized
    # pair costs. Give the sums room for n² terms only at extreme scales.
    scale = 1.0
    if np.any(D > np.finfo(np.float64).max / (n * n)):
        scale = math.ldexp(1.0, math.frexp(float(n * n))[1])
        D /= scale
    uniform = np.ones((n, n), dtype=np.bool_)
    links = np.arange(n)
    merges = np.empty((n - 1, 2), dtype=np.int64)
    nearest = np.full(n, -1, dtype=np.int64)
    sizes = np.ones(n, dtype=np.int64)
    within = np.zeros(n)
    dispersion = np.zeros(n)
    tolerance = 4 * n * np.finfo(np.float64).eps
    for step in range(n - 1):
        lo = hi = math.inf
        left, right = -1, -1
        for i in range(n - 1):
            if not sizes[i]:
                continue
            neighbor = nearest[i]
            if neighbor < 0:
                row_lo = row_hi = math.inf
                for j in range(i + 1, n):
                    d = D[i, j]
                    if d > row_hi or not sizes[j]:
                        continue
                    if d < row_lo or neighbor < 0 or _precedes(
                            i, j, i, neighbor, uniform, sizes, distance, links):
                        neighbor = j
                        # We scan in tie order. A proven zero cannot be improved.
                        if d == 0 and uniform[i, j] and distance[i, j] == 0:
                            break
                        row_lo, row_hi = _bounds(d, tolerance)
                nearest[i] = neighbor
            if neighbor >= 0:
                d = D[i, neighbor]
                if d < lo or right < 0 or (d <= hi and _precedes(
                        i, neighbor, left, right, uniform, sizes, distance, links)):
                    left, right = i, neighbor
                    if d == 0 and uniform[i, neighbor] and distance[i, neighbor] == 0:
                        break
                    lo, hi = _bounds(d, tolerance)
        if left < 0:
            raise ArithmeticError("no valid hierarchical merge")
        merges[step, 0] = left
        merges[step, 1] = right
        within[left] += within[right] + D[right, left]
        sizes[left] += sizes[right]
        sizes[right] = 0
        # Splice the two circular member lists in constant time.
        links[left], links[right] = links[right], links[left]
        nearest[left] = -1
        total = 0.0
        for i in range(n):
            if not sizes[i]:
                continue
            total += within[i] / sizes[i]
            if i == left:
                continue
            p, q = min(i, left), max(i, left)
            D[q, p] += D[max(i, right), min(i, right)]
            same = (uniform[p, q] and uniform[min(i, right), max(i, right)]
                    and distance[i, left] == distance[i, right])
            uniform[p, q] = same
            if not same:
                D[p, q] = D[q, p] / (sizes[i] * sizes[left])
            neighbor = nearest[i]
            if neighbor == left or neighbor == right:
                nearest[i] = -1
            elif i < left and neighbor >= 0:
                lower, upper = _bounds(D[i, neighbor], tolerance)
                d = D[i, left]
                if d < lower or (d <= upper and _precedes(
                        i, left, i, neighbor, uniform, sizes, distance, links)):
                    nearest[i] = left
        total *= scale
        if not math.isfinite(total):
            raise ArithmeticError("nonfinite dispersion")
        dispersion[n - step - 2] = total
    return merges, dispersion


def _cut(merges, k):
    n = len(merges) + 1
    groups = {i: [i] for i in range(n)}
    for left, right in merges[:n - k]:
        groups[left].extend(groups.pop(right))
    return [sorted(members) for members in groups.values()]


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


def _aligned(distance, k, method):
    """Propagate optimal assignments along a star or MST, in first-fit order."""
    count = len(distance) // k
    if method in ("first", "medoid"):
        anchor = 0 if method == "first" else _medoid(_fit_distances(distance, k), range(count))
        rows = distance[anchor*k:(anchor+1)*k]
        groups = [[] for _ in range(k)]
        for i in range(count):
            columns = range(k) if i == anchor else _assignment(rows[:, i*k:(i+1)*k])
            for group, column in zip(groups, columns, strict=True):
                group.append(i*k + int(column))
        return sorted(groups)

    matches = []
    for i in range(count):
        for j in range(i + 1, count):
            cost = distance[i*k:(i+1)*k, j*k:(j+1)*k]
            columns = _assignment(cost)
            weight = sum(Fraction(float(cost[r, c])) for r, c in enumerate(columns))
            matches.append((weight, i, j, columns))
    labels = np.arange(count)
    neighbors = [[] for _ in range(count)]
    remaining = count - 1
    for _, i, j, columns in sorted(matches):
        if labels[i] != labels[j]:
            labels[labels == labels[j]] = labels[i]
            neighbors[i].append((j, columns))
            neighbors[j].append((i, np.argsort(columns)))
            remaining -= 1
            if not remaining:
                break
    order = {0: np.arange(k)}
    pending = [0]
    while pending:
        i = pending.pop()
        for j, columns in neighbors[i]:
            if j not in order:
                order[j] = columns[order[i]]
                pending.append(j)
    if len(order) != count:
        raise ArithmeticError("disconnected alignment")
    return [[int(i * k + order[i][j]) for i in range(count)] for j in range(k)]


def group_profiles(pooled, rank, method):
    n = pooled.shape[1]
    if rank == n:
        return [[i] for i in range(n)], np.ones(rank)
    if rank == 1:
        return [list(range(n))], np.ones(1)
    D = distances(pooled)
    if method == "hierarchical":
        groups = _cut(_hierarchy(D)[0], rank)
    else:
        groups = _aligned(D, rank, method)
    return groups, _silhouettes(D, groups)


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


def gap_size(profiles, kmax):
    return min(profiles, kmax + 5)


def gap_choice(gap, spread):
    passing = np.flatnonzero(gap[:-1] >= gap[1:] - spread[1:])
    return int(passing[0]) + 1 if passing.size else len(gap)


def consistency(pooled, metric, kmax, rng, references=None, *, reference_map=map):
    """Compute unlogged gaps using one hierarchy per population, in draw order."""
    limit = gap_size(pooled.shape[1], kmax)
    lower = pooled.min(axis=1, keepdims=True)
    span = pooled.max(axis=1, keepdims=True) - lower
    supplied = None if references is None else iter(references)

    def curve(population, name):
        try:
            return _hierarchy(distances(population, metric))[1][:limit]
        except Exception as exc:
            label = f"gap metric {metric.name!r}, " if hasattr(metric, "name") else ""
            raise ArithmeticError(f"{label}{name} population: {exc}") from exc

    def population(i):
        if supplied is None:
            return lower + span * rng.random(pooled.shape)
        raw = next(supplied, None)
        if has_mask(raw) or np.asarray(raw).dtype.kind not in "fiu":
            raise ValueError(f"missing or invalid reference {i} draws")
        draws = np.asarray(raw, dtype=np.float64)
        if (draws.shape != pooled.shape or not np.isfinite(draws).all()
                or np.any(draws < 0) or np.any(draws > 1)):
            raise ValueError(f"invalid reference {i} draws")
        return lower + span * draws

    observed = curve(pooled, "observed")
    # Keep user callbacks and supplied iterators strictly sequential. Generate
    # random populations on the coordinator in the same order for all workers.
    if supplied is not None or callable(metric) or pooled.shape[1] < _PARALLEL_PROFILES:
        reference_map = map
    populations = (population(i) for i in range(REFERENCE_COUNT))
    names = (f"reference {i}" for i in range(REFERENCE_COUNT))
    differences = np.empty((REFERENCE_COUNT, limit))
    for i, values in enumerate(reference_map(curve, populations, names)):
        differences[i] = values - observed
    if supplied is not None and any(True for _ in supplied):
        raise ValueError(f"expected exactly {REFERENCE_COUNT} references")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        gap = differences.mean(axis=0)
        spread = np.sqrt(1 + 1 / REFERENCE_COUNT) * differences.std(axis=0)
    if not np.isfinite(gap).all() or not np.isfinite(spread).all():
        raise ArithmeticError("nonfinite gap or spread")
    if np.any((spread == 0) & np.any(differences != differences[0], axis=0)):
        raise ArithmeticError("gap spread underflow for varying reference differences")
    return dict(optimal_groups=gap_choice(gap, spread), gap=gap, spread=spread, dispersion=observed)


def stability(scores, supports, fraction, settings):
    mean, weakest = float(scores.mean()), float(scores.min())
    stable = (mean >= settings["mean_threshold"]
              and weakest >= settings["min_threshold"]
              and fraction >= settings["retention_threshold"])
    return dict(pooled_silhouette=float(np.average(scores, weights=supports)),
                mean_silhouette=mean, min_silhouette=weakest,
                retained_fraction=fraction, stable=bool(stable))


def summarize_rank(X, rank, fits, settings, rng, kmax, *, search=True, references=None,
                   reference_map=map, screened=None):
    retained, filter_evidence = retain(fits, settings) if screened is None else screened
    pooled = np.concatenate([fits[i]["W"] for i in retained], axis=1)
    groups, scores = group_profiles(pooled, rank, settings["consensus"])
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
        **stability(scores, supports, len(retained) / len(fits), settings),
        filter_evidence=filter_evidence,
        optimal_groups=None, gap=None, spread=None, dispersion=None,
    )
    if search and settings["selection"] == "consistency":
        if rank == 1:
            result["optimal_groups"] = 1
        else:
            result.update(consistency(pooled, settings["gap_distance"], kmax, rng, references,
                                      reference_map=reference_map))
    return result


def select_rank(ranks, settings, n_samples, *, adjacent=None):
    """Apply the ordered fallbacks to existing consensuses, with no refitting."""
    grid = [r["rank"] for r in ranks]
    lower, upper = grid[0], grid[-1]
    stable = {r["rank"] for r in ranks if r["stable"]}
    rule = settings["selection"]
    decision = dict(tested_ranks=grid, stable_ranks=sorted(stable), consistent_ranks=None,
                    adjacent=[], rule=rule, fallback=None, boundary=None, specimen_limit=None,
                    selected_rank=lower, warnings=[])
    if rule == "channel_minimum":
        # One loss per specimen, already averaged over paired channel splits.
        # Choose by totals before rounding or division. The grid is ascending.
        losses = np.stack([r["channel_loss"] for r in ranks])
        totals = losses.sum(axis=1)
        if losses.shape != (len(grid), n_samples) or not np.isfinite(totals).all():
            raise ValueError("invalid held-out channel losses")
        decision["channel_deviance"] = tuple(totals / n_samples)
        decision["selected_rank"] = grid[int(totals.argmin())]
        return _boundary(decision, lower, upper, n_samples)
    if len(grid) == 1:
        return decision
    improvement, plateau = set(), set()
    for i, (lo, hi) in enumerate(zip(ranks, ranks[1:])):
        if adjacent is None:
            p, tail = compare(lo["sample_errors"], hi["sample_errors"])
        else:
            p, tail = adjacent[i]["p"], adjacent[i]["tail"]
        decision["adjacent"].append(dict(lower=lo["rank"], upper=hi["rank"], p=p, tail=tail))
        if min(p, tail) <= settings["selection_alpha"]:
            improvement.add(hi["rank"])
        else:
            plateau.add(lo["rank"])

    if rule == "consistency":
        consistent = {r["rank"] for r in ranks if r["optimal_groups"] == r["rank"]}
        decision["consistent_ranks"] = sorted(consistent)
        choices = [(max, stable & consistent), (max, consistent), (max, stable), (min, grid)]
    elif rule.startswith("improvement"):
        choices = [(max, stable & improvement), (max, improvement), (min, stable), (min, grid)]
    else:
        choices = [(min, stable & plateau), (min, plateau), (max, stable), (max, grid)]
    if rule.endswith("_stable"):
        choices[1], choices[2] = choices[2], choices[1]
    for level, (extreme, candidates) in enumerate(choices):
        if candidates:
            selected = extreme(candidates)
            decision.update(selected_rank=selected, fallback=level)
            break
    if level:
        decision["warnings"].append(f"{rule} used fallback {level}")
    return _boundary(decision, lower, upper, n_samples)


def _boundary(decision, lower, upper, n_samples):
    if lower == upper:
        return decision
    selected = decision["selected_rank"]
    if selected == upper:
        decision.update(boundary="upper", specimen_limit=(upper == n_samples))
    elif selected == lower and lower > 1:
        decision["boundary"] = "lower"
    if decision["boundary"]:
        decision["warnings"].append(f"selected rank at {decision['boundary']} search boundary")
    return decision
