"""Component-wise concentration screening on observed burdens."""
import math

import numpy as np
from numpy.typing import ArrayLike

from .data import Matrix, Record, burdens, fingerprint, matrix
from . import provenance
from .settings import methods


GATE = .65
DECREASE = .05
FRACTION = .2
REDUCTION = "stable ascending prefix, binary64 reciprocal product"


def screen_parameters(n):
    return dict(gate=GATE, decrease=DECREASE, fraction=FRACTION,
                limit=round(FRACTION * n), reduction=REDUCTION)


def _gini(prefix):
    # Accumulate in ascending order. Pairwise sums can cross the strict gate
    # or decrease threshold. Recompute the weights for each shorter prefix.
    n = len(prefix)
    weights = np.arange(1 - n, n, 2, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        total = float(prefix.cumsum()[-1])
        numerator = float((weights * prefix).cumsum()[-1])
    denom = n * total
    if not math.isfinite(denom) or not math.isfinite(numerator):
        raise ArithmeticError("nonfinite Gini reduction")
    if denom == 0:
        return None
    return numerator / denom if denom < 2.**-1022 else (1. / denom) * numerator


def _trace(component, initial, candidates, limit):
    """Apply the gate once, then consume candidate Ginis to the first stop."""
    current = initial
    tests, proposals = [], []
    stop = "limit"
    if initial is None:
        stop = "undefined"
    elif initial <= GATE:
        stop = "gate"
    else:
        for _ in range(limit):
            item = next(candidates, None)
            if item is None:
                raise ValueError("incomplete screen trace")
            position, candidate = item
            decrease = None if candidate is None else current - candidate
            accepted = decrease is not None and decrease > DECREASE
            tests.append(dict(position=position, gini=candidate, decrease=decrease, accepted=accepted))
            if not accepted:
                stop = "undefined" if candidate is None else "decrease"
                break
            proposals.append(position)
            current = candidate
    return Record(component=component, initial_gini=initial, tests=tests, proposals=proposals, stop=stop)


def _component(exposures, totals, positions, limit, component):
    with np.errstate(over="ignore", under="ignore"):
        ratios = exposures / np.asarray(totals, dtype=np.float64)
    if not np.isfinite(ratios).all():
        raise ArithmeticError(f"nonfinite exposure ratio for component {component!r}")
    # Among equal ratios the last original specimen is tested first.
    order = np.argsort(ratios, kind="stable")
    ordered = ratios[order]

    def candidates():
        for i in range(len(order) - 1, 0, -1):
            yield positions[order[i]], _gini(ordered[:i])

    return _trace(component, _gini(ordered), candidates(), limit)


def _proposals(evidence, positions, specimens):
    flags = {}
    for item in evidence:
        for position in item.proposals:
            flags.setdefault(position, []).append(item.component)
    return tuple(Record(position=p, specimen=s, components=flags[p])
                 for p, s in zip(positions, specimens, strict=True) if p in flags)


def _removals(proposed, n):
    if not proposed:
        return (), "no proposals"
    if n - len(proposed) < 2:
        return (), "fewer than two survivors"
    return proposed, "accepted"


def survivor_offsets(history):
    excluded = {r.position for r in history.removed}
    return tuple(i for i, p in enumerate(history.original_positions) if p not in excluded)


def _screen(H, components, totals, specimens, positions, X_id, H_id, producer):
    """Screen already aligned matrices using the exact burdens from discovery."""
    if min(totals) <= 0:
        raise ValueError("screen requires positive observed burdens")
    params = screen_parameters(len(totals))
    totals = np.asarray(totals, dtype=np.float64)
    evidence = [_component(row, totals, positions, params["limit"], c)
                for c, row in zip(components, H, strict=True)]
    proposed = _proposals(evidence, positions, specimens)
    return Record(operation="screen", methods=methods("screen"), completed=True, producer=producer,
                  X_id=X_id, H_id=H_id,
                  specimens=specimens, positions=positions, **params,
                  evidence=evidence, proposed=proposed, removed=())


def screen(X: Matrix | ArrayLike, H: Matrix | ArrayLike) -> Record:
    """Propose removals, retaining all specimens. H is on the original scale."""
    x, h = matrix(X), matrix(H)
    if x.shape[1] != h.shape[1] or (x.col_named and h.col_named and x.cols != h.cols):
        raise ValueError("screen specimen axes must agree")
    if x.positions is not None and h.positions is not None and x.positions != h.positions:
        raise ValueError("screen specimen positions disagree")
    cols = x.cols if x.col_named else (h.cols if h.col_named else None)
    pos = x.positions or h.positions
    if x.positions != pos or x.col_named != (cols is not None):
        x = Matrix(x.values, x.rows if x.row_named else None, cols, positions=pos)
    if h.positions != pos or h.col_named != (cols is not None):
        h = Matrix(h.values, h.rows if h.row_named else None, cols, positions=pos)
    diagnostics = _screen(h.values, h.rows, burdens(x), x.cols, pos or tuple(range(len(x.cols))),
                          fingerprint(x), fingerprint(h), provenance())
    return Record(operation="screen", proposed=diagnostics.proposed, removed=(), diagnostics=diagnostics,
                  specimens=x.cols, components=h.rows, warnings=())
