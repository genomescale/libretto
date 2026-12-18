"""Fixed-cutoff projection, matching, specimen refits and resampling."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence, Set
from fractions import Fraction
from math import fsum, hypot, inf, isfinite
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from intermezzo.data import Matrix, Record, burdens as totals, fingerprint, labels, matrix, validate_seed
from intermezzo.numerics import SOLVER, nnls

from . import provenance

_GROUPS = (("SBS2", "SBS13"), ("SBS17a", "SBS17b"),
           ("SBS10a", "SBS10b", "SBS10c", "SBS10d", "SBS28"))
_SBS = re.compile(r"[ACGT]\[([ACGT])>([ACGT])\][ACGT]")
_FLOOR = 1e-16
DEFAULT_CUTOFF = 0.001
_LIMIT = 1000
_SPECTRUM_LIMIT = 16  # Prior draw indices per specimen, no extra assignment arrays.


class UnavailableError(ArithmeticError):
    """No usable projection or an occupied specimen channel is unsupported."""


class NoPanelError(UnavailableError):
    """No component retained a positive match."""


class BootstrapError(ArithmeticError):
    """Uncertainty is incomplete. The observed fit is still available."""

    def __init__(self, observed: Record, specimen: str | int, draw: int, cause: Exception) -> None:
        self.observed = observed
        self.specimen = specimen
        self.draw = draw
        super().__init__(f"bootstrap specimen {specimen!r}, draw {draw}: {cause}")


def profiles(m: Matrix) -> None:
    """Check the mass of each probability column, retaining its supplied scale."""
    eta = 1e-6 + 1e-10
    for j, total in enumerate(totals(m)):
        if abs(total - 1) > eta or m.values[:, j].max() > 1 + eta:
            raise ValueError(f"profile {m.cols[j]!r} does not have unit probability mass")


def _switch(name, value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be boolean")


def validate_channels(*matrices: Matrix, cleanup: bool = False, connections: bool = False,
                      channel_system: str | None = None, warnings=None) -> str | None:
    """Check the common channel order and return its system. Catalog comes last."""
    _switch("cleanup", cleanup)
    _switch("connections", connections)
    feature = " and ".join(k for k, v in (("cleanup", cleanup), ("connections", connections)) if v)
    context = feature or "channel validation"
    catalog = matrices[-1]
    for i, m in enumerate(matrices[:-1]):
        if m.rows != catalog.rows or m.row_named != catalog.row_named:
            raise ValueError(f"{context}: input {i} and catalog channel identities and order must match")
    if channel_system is not None and (not isinstance(channel_system, str) or not channel_system):
        raise ValueError("invalid channel system declaration")
    systems = {s for s in (channel_system, *(m.channel_system for m in matrices)) if s}
    if len(systems) > 1:
        raise ValueError(f"{context}: conflicting channel system declarations")
    system = next(iter(systems), None)
    known = [_SBS.fullmatch(r) for r in catalog.rows if isinstance(r, str)]
    encoded = [m for m in known if m]
    valid = all(m[1] in "CT" and m[1] != m[2] for m in encoded)
    if len(encoded) == 96 and len(catalog.rows) == 96 and valid:
        if system not in (None, "SBS96"):
            raise ValueError(f"{context}: SBS96 labels conflict with channel system declaration")
        system = "SBS96"
    if system == "SBS96" and (len(catalog.rows) != 96 or not valid):
        raise ValueError(f"{context}: catalog channel labels or count conflict with SBS96 declaration")
    if (cleanup or connections) and system != "SBS96":
        raise ValueError(f"{feature} requires aligned SBS96 labels or an explicit SBS96 declaration")
    if connections and not catalog.col_named:
        raise ValueError("connections require named reference signatures")
    if system == "SBS96" and 0 < len(encoded) < 96 and warnings is not None:
        example = next(r for r in catalog.rows if not isinstance(r, str) or not _SBS.fullmatch(r))
        warnings.append(Record(kind="partial_labels", recognized=len(encoded), example=example,
                               message=f"using declared SBS96 order, recognized {len(encoded)}/96 "
                                       f"labels, unrecognized row {example!r}"))
    return system


def _ids(values, available, name, *, empty=False):
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError(f"{name} must be an ordered sequence of identifiers")
    try:
        values = tuple(values)
    except TypeError:
        raise ValueError(f"{name} must be a sequence") from None
    result = labels(values, len(values), name)
    if not empty and not result:
        raise ValueError(f"empty {name}")
    if available is not None:
        for key in result:
            if key not in available:
                raise ValueError(f"unknown {name} entry {key!r}")
    return result


def _connected(keys, available):
    return {k for group in _GROUPS if any(j in keys for j in group)
            for k in group if k in available}


def _panel(references, direct, base, connections):
    union = direct.union(base)
    panel = tuple(j for j in references if j in union)
    if connections:
        panel += tuple(sorted(_connected(direct, references) - union))
    if not panel:
        raise NoPanelError("empty panel: no usable matches remain")
    return panel


def expand_panel(catalog: Matrix | Sequence[str | int], direct: Sequence[str | int], *,
                 base: Sequence[str | int] = (), connections: bool = False) -> tuple[str | int, ...]:
    """Combine explicit reference IDs in catalog order and append partners of direct IDs.

    Passing names alone with connections enabled declares the catalog to be SBS96.
    A supplied Matrix lets Libretto verify its channel system and reference axis.
    """
    if isinstance(catalog, Matrix):
        validate_channels(catalog, connections=connections)
        references = catalog.cols
    else:
        _switch("connections", connections)
        references = _ids(catalog, None, "catalog")
    direct = _ids(direct, references, "direct", empty=True)
    base = _ids(base, references, "base", empty=True)
    return _panel(references, set(direct), base, connections)


_FIT_FIELDS = ("operation cutoff connections channel_system channels targets references "
               "channel_named target_named reference_named units offered selected cosines "
               "warnings panel").split()
_MATCH_FIELDS = _FIT_FIELDS + "cleanup direct unmatched added_partners".split()


def _validate_match_summary(r):
    """Public fields must describe the same match as the saved evidence."""
    d = r.diagnostics
    if (any(type(r[key]) is not type(d[key]) or r[key] != d[key] for key in _MATCH_FIELDS)
            or not isinstance(r.B, np.ndarray) or r.B.dtype != np.float64
            or np.ma.is_masked(r.B) or r.B is not d.B and not np.array_equal(r.B, d.B)):
        raise ValueError("match result disagrees with diagnostics")


def _validate_fits(d, weights):
    """Check ordered axes and target reports against the full coefficient rows."""
    if d.solver != SOLVER or d.producer.solver != SOLVER or d.tie_rule != "first offered":
        raise ValueError("unsupported fitting convention")
    _validate_cutoff(d.cutoff)
    for key in ("connections", "channel_named", "target_named", "reference_named"):
        _switch(key, d[key])
    for key in ("references", "targets", "channels"):
        labels(d[key], len(d[key]), key)
    if (not d.channel_named and d.channels != tuple(range(len(d.channels)))
            or not d.target_named and d.targets != (d.positions or tuple(range(len(d.targets))))
            or d.connections and (not d.reference_named or d.channel_system != "SBS96")):
        raise ValueError("invalid fitted axes or connection policy")
    if d.positions is not None:
        positions = labels(d.positions, len(d.targets), "position")
        if (any(type(p) is not int or p < 0 for p in positions)
                or not d.target_named and positions != d.targets):
            raise ValueError("invalid target positions")
    offered = _ids(d.offered, d.references, "offered")
    _ids(d.panel, d.references, "panel")
    for target, selected, fit, h, cosine in zip(
            d.targets, d.selected, d.fits, weights.T, d.cosines, strict=True):
        indices = fit.selected_indices
        if (not indices or any(type(i) is not int or not 0 <= i < len(offered) for i in indices)
                or tuple(sorted(set(indices))) != indices
                or selected != tuple(offered[i] for i in indices) or selected != fit.selected
                or fit.target != target or fit.cosine != cosine):
            raise ValueError(f"inconsistent fitted selection for {target!r}")
        positive = {d.references[i] for i in np.flatnonzero(h)}
        if (not positive.issubset(offered) or not positive.issubset((*selected, *fit.restored))
                or fit.positive != tuple(j for j in offered if j in positive)
                or not positive and d.operation != "match"):
            raise ValueError(f"inconsistent positive references for {target!r}")


def _validate_match(d):
    """Derive direct hits from final weights before using a supplied match."""
    if d.operation != "match" or d.completed is not True:
        raise ValueError("a completed match is required")
    refs, targets = d.references, d.targets
    _switch("cleanup", d.cleanup)
    if d.cleanup and d.channel_system != "SBS96":
        raise ValueError("invalid match cleanup policy")
    if (not isinstance(d.B, np.ndarray) or d.B.dtype != np.float64
            or d.B.shape != (len(refs), len(targets)) or np.ma.is_masked(d.B)
            or not np.isfinite(d.B).all() or (d.B < 0).any() or d.offered != refs
            or d.units != "probabilities"):
        raise ValueError("invalid matching weights or reference order")
    _validate_fits(d, d.B)
    union = set()
    for direct, unmatched, fit in zip(d.direct, d.unmatched, d.fits, strict=True):
        labels(direct, len(direct), "direct match")
        if direct != fit.positive or unmatched is not (not direct):
            raise ValueError(f"direct matches disagree with weights for component {fit.target!r}")
        union.update(direct)
    if not union:
        raise ValueError("matching evidence has no direct hits")
    panel = _panel(refs, union, (), d.connections)
    if d.panel != panel or d.added_partners != tuple(j for j in panel if j not in union):
        raise ValueError("stored panel or connected partners disagree with direct matches")


def build_panel(match_result: Record, components: Sequence[str | int] | None = None, *,
                base: Sequence[str | int] = (), connections: bool | None = None) -> tuple[str | int, ...]:
    """Build an ordered panel. Only specified components' direct hits trigger partners."""
    if getattr(match_result, "operation", None) != "match":
        raise ValueError("a matching result is required")
    try:
        _validate_match_summary(match_result)
        _validate_match(match_result.diagnostics)
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError(f"invalid matching result: {exc}") from exc
    return _build_panel(match_result, components, base=base, connections=connections)


def _build_panel(match_result, components=None, *, base=(), connections=None):
    """Build a recipient panel from an already validated match."""
    if connections is None:
        connections = match_result.connections
    _switch("connections", connections)
    if connections and (not match_result.reference_named or match_result.channel_system != "SBS96"):
        raise ValueError("connections require SBS96 channels and named references")
    targets = match_result.targets
    requested = targets if components is None else _ids(components, targets, "components", empty=True)
    base = _ids(base, match_result.references, "base", empty=True)
    direct = {j for k, matches in zip(targets, match_result.direct, strict=True)
              if k in requested for j in matches}
    return _panel(match_result.references, direct, base, connections)


def _group_warnings(panel):
    for group in _GROUPS:
        present = tuple(j for j in group if j in panel)
        missing = tuple(j for j in group if j not in panel)
        if present and missing:
            yield Record(kind="partial_group", panel=panel, present=present, missing=missing,
                         message=f"incomplete connected group: present {present}, missing {missing}")


def _coverage(X, C, warnings):
    peaks = C.max(axis=1)
    for specimen, x in zip(X.cols, X.values.T):
        absent = np.flatnonzero((x > 0) & (peaks == 0))
        if len(absent):
            channels = tuple(X.rows[j] for j in absent)
            raise UnavailableError(f"refit specimen {specimen!r}: unsupported occupied channels {channels}")
        for j in np.flatnonzero((x > 0) & (peaks > 0) & (peaks < _FLOOR)):
            warnings.append(Record(kind="weak_support", specimen=specimen, channel=X.rows[j],
                                   message="panel coverage below the likelihood floor"))


def _projection(C, x, subset, alternatives=None, *, target_mass=None):
    M = C[:, subset]
    other = [] if alternatives is not None else None
    try:
        h, z = nnls(M, x, check_support=other is not None, alternatives=other,
                    target_mass=target_mass)
    except ArithmeticError as exc:
        raise ArithmeticError(f"projection on subset {subset}: {exc}") from exc
    if other:
        alternatives.append(dict(subset=subset, positive=tuple(i for i, a in zip(subset, h) if a > 0),
                                 alternatives=[tuple(subset[i] for i in alt) for alt in other]))
    mass = z.sum()
    if mass == 0:
        # An occupied row with positive coverage gives a strict descent
        # direction at zero, even if a rounded dot product vanished.
        if not np.any(M[x > 0] > 0):
            raise UnavailableError(f"NNLS projection has zero total for subset {subset}")
        if alternatives is None:
            return _projection(C, x, subset, [], target_mass=target_mass)
        raise ArithmeticError(f"unresolved zero NNLS projection for supported subset {subset}")
    if not isfinite(mass):
        raise ArithmeticError(f"invalid fitted intensities on subset {subset}")
    return h, z, mass


def _score(z, mass, target_probabilities):
    q = np.maximum(z / mass, _FLOOR)
    score = float(target_probabilities @ np.log(q / q.sum()))
    if not isfinite(score):
        raise ArithmeticError("nonfinite projected log score")
    return score


def _search(C, x, total, cutoff, alternatives):
    """Eligible columns stay in offered order even when reintroduced."""
    indices = tuple(range(C.shape[1]))
    h, start, mass = _projection(C, x, indices, alternatives, target_mass=total)
    subset = tuple(j for j in indices if h[j] > 0)
    initial = set(subset)
    overlap = (C[x > 0] > 0).any(axis=0)
    probabilities = x / total
    full = _score(start, mass, probabilities)

    def trials(subset, current, *, deleting, deleted=None, prior=None):
        for j in indices:
            if (j in subset) != deleting:
                continue
            trial = tuple(i for i in subset if i != j) if deleting else tuple(sorted((*subset, j)))
            if j == deleted:
                value = prior  # Same ordered basis as before the deletion.
            elif initial.issubset(trial):
                # The full optimum is feasible. Still validate the changed basis.
                _projection(C, x, trial)
                value = full
            elif not deleting and not overlap[j]:
                # A disjoint addition c has c.T @ (x - z) = -c.T @ z <= 0.
                _projection(C, x, trial)
                value = current
            else:
                _, z, fitted = _projection(C, x, trial, target_mass=total)
                value = _score(z, fitted, probabilities)
            yield (current - value if deleting else value - current), j, trial, value

    current = full
    # As the cutoff increases, only rejected deletions and accepted additions
    # can change the path. Recheck either decision at its boundary.
    limit = inf
    moves = []
    for iteration in range(1, _LIMIT + 1):
        deleted, prior = None, current
        if len(subset) > 1:
            loss, j, trial, value = min(trials(subset, current, deleting=True), key=lambda r: r[0])
            if loss < cutoff:
                deleted = j
                subset, current = trial, value
                moves.append(("delete", j, loss))
            else:
                limit = min(limit, loss)
        if len(subset) < len(indices):
            additions = trials(subset, current, deleting=False, deleted=deleted, prior=prior)
            gain, j, trial, value = max(additions, key=lambda r: r[0])
            if gain > cutoff:
                if j == deleted:
                    raise ArithmeticError("immediate reversal of a deletion")
                subset, current = trial, value
                moves.append(("add", j, gain))
                limit = min(limit, gain)
                continue
        if deleted is None:
            return subset, iteration, moves, limit
    raise ArithmeticError(f"sparse search exceeded {_LIMIT} iterations")


def _cleanup(C, x, total, h, alternatives):
    removed = []
    for j in np.flatnonzero((h > 0) & (h < 1)):
        contribution = C[:, j] * h[j]
        mass = fsum(map(float, contribution[contribution > 0.01]))
        ratio = float(contribution.max() / x.max())
        if mass < 0.15 and ratio < 0.25:
            removed.append((int(j), mass, ratio))
    if removed:
        h = h.copy()
        h[[j for j, _, _ in removed]] = 0
        keep = tuple(np.flatnonzero(h).tolist())
        if keep:
            h[list(keep)], _, _ = _projection(C, x, keep, alternatives, target_mass=total)
    return h, removed


def _cosine(x, z):
    if not z.any():
        return None
    a, b = x / x.max(), z / z.max()
    value = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    if not isfinite(value) or value > 1 + 1e-12:
        raise ArithmeticError("invalid fit cosine")
    return min(value, 1.0)


def _target(C, x, total, panel, cutoff, connections, cleanup, *, audit=True):
    alternatives = []
    selected, iterations, moves, limit = _search(C, x, total, cutoff, alternatives)
    eligible = selected
    if connections:
        partners = _connected({panel[j] for j in selected}, panel)
        eligible = tuple(j for j, key in enumerate(panel) if j in selected or key in partners)
    h = np.zeros(len(panel))
    h[list(eligible)], _, _ = _projection(C, x, eligible, alternatives, target_mass=total)
    removed = ()
    if cleanup:
        before = tuple((key, a) for key, a in zip(panel, h) if a > 0)
        h, removed = _cleanup(C, x, total, h, alternatives)
    z = C @ h
    cosine = _cosine(x, z)
    info = None
    if audit:
        norm = hypot(*(x - z))
        if not isfinite(norm):
            raise ArithmeticError("unrepresentable residual norm")
        info = dict(selected=tuple(panel[j] for j in selected), selected_indices=selected,
                    restored=tuple(panel[j] for j in eligible if j not in selected),
                    positive=tuple(key for key, a in zip(panel, h) if a > 0),
                    observed_total=total, fitted_total=fsum(map(float, z)), residual_norm=norm,
                    cosine=cosine, termination="no_change", iterations=iterations, moves=moves)
        if cleanup:
            info.update(before_cleanup=before, removals=[
                dict(reference=panel[j], mass=mass, peak_ratio=ratio) for j, mass, ratio in removed])
    return h, z, cosine, info, alternatives, limit


def _fractions(h):
    total = float(h.sum())
    if not isfinite(total) or total <= 0:
        raise ArithmeticError("invalid total exposure")
    return h / total


def _assignments(C, h, z, fractions):
    return np.divide(C * h, z[:, None], out=np.broadcast_to(fractions, C.shape).copy(),
                     where=z[:, None] > 0)


def _validate_cutoff(cutoff):
    if isinstance(cutoff, Real) and not isinstance(cutoff, bool):
        try:
            value = float(cutoff)
            if value >= 0 and isfinite(value):
                return value
        except OverflowError:
            pass
    raise ValueError("cutoff must be a finite nonnegative real number")


def _validate_burdens(X, supplied):
    if isinstance(supplied, Mapping):
        if _ids(tuple(supplied), X.cols, "burdens") != X.cols:
            raise ValueError("burden labels must match specimen order")
        supplied = tuple(supplied.values())
    elif isinstance(supplied, Integral):
        supplied = (supplied,)
    elif isinstance(supplied, (Set, str, bytes)):
        raise ValueError("expected an ordered sequence of integer burdens")
    try:
        values = tuple(supplied)
    except TypeError:
        raise ValueError("invalid specimen burdens") from None
    if len(values) != X.shape[1]:
        raise ValueError("supply one burden per specimen")
    for value in values:
        if (isinstance(value, bool) or not isinstance(value, Integral)
                or not 0 < int(value) <= np.iinfo(np.int64).max or int(float(value)) != int(value)):
            raise ValueError(f"invalid specimen burden {value!r}")
    return tuple(map(int, values))


def _observed(operation, X, C, panel, cutoff, connections, channel_system,
              *, cleanup=False, units="input", burdens=None, draws=0, evidence_ids=None,
              reuse=None):
    X, C = matrix(X, vector=True), matrix(C)
    warnings = []
    if evidence_ids is None:
        system = validate_channels(X, C, cleanup=cleanup, connections=connections,
                                   channel_system=channel_system, warnings=warnings)
        profiles(C)
    else:
        # Calibration preflight has checked these immutable matrices together.
        system = channel_system
    cutoff = _validate_cutoff(cutoff)
    offered = C.cols if panel is None else _ids(panel, C.cols, "panel")
    indices = [C.cols.index(j) for j in offered]
    basis = C.values[:, indices]
    matching = operation == "match"
    refitting = operation == "refit"
    if (matching and evidence_ids is None) or units == "proportions":
        profiles(X)
    observed = totals(X, integer=units == "counts")
    for key, value in zip(X.cols, observed):
        if value <= 0 or (isinstance(value, int) and int(float(value)) != value):
            raise ValueError(f"invalid or unrepresentable target total for {key!r}")
    values, fitted_units = X.values, units
    if refitting:
        if units == "counts":
            if burdens is not None:
                raise ValueError("counts already specify specimen burdens")
            burdens = observed
        elif burdens is not None:
            burdens = _validate_burdens(X, burdens)
            values = values / np.array(observed) * np.array(burdens, dtype=float)
            fitted_units = "counts"
        elif draws:
            raise ValueError("proportions require burdens for bootstrapping, or draws=0")

    expand = connections and not matching
    if expand:
        warnings.extend(_group_warnings(offered))
    if refitting:
        _coverage(X, basis, warnings)
    H = np.zeros((C.shape[1], X.shape[1]))
    reconstruction = np.empty_like(values)
    reports = []
    if refitting:
        fractions = np.empty_like(H)
        assignments = np.empty((X.shape[1], *C.shape))
    for k, (target, x) in enumerate(zip(X.cols, values.T)):
        try:
            total = observed[k] if burdens is None else burdens[k]
            # Each calibration grid owns one entry per target for its fixed
            # ordered basis. Rebuild reports and warnings at every cutoff.
            saved = reuse.get(k) if reuse is not None else None
            if saved is not None and saved[0] <= cutoff < saved[1]:
                h, z, cosine, info, alternatives = saved[2]
            else:
                h, z, cosine, info, alternatives, limit = _target(
                    basis, x, total, offered, cutoff, expand, cleanup)
                if reuse is not None:
                    reuse[k] = cutoff, limit, (h, z, cosine, info, alternatives)
            H[indices, k] = h
            reconstruction[:, k] = z
            if refitting:
                fractions[:, k] = _fractions(H[:, k])
                assignments[k] = _assignments(C.values, H[:, k], z, fractions[:, k])
        except ArithmeticError as exc:
            kind = UnavailableError if isinstance(exc, UnavailableError) else ArithmeticError
            raise kind(f"{operation} target {target!r}: {exc}") from exc
        reports.append(Record(target=target, **info))
        if alternatives:
            warnings.append(Record(kind="nonunique", target=target, panel=offered,
                                   message="alternative optimal NNLS supports in panel indices",
                                   solutions=alternatives))

    result = dict(operation=operation, cutoff=cutoff, connections=connections,
                  channel_system=system, channels=X.rows, targets=X.cols, references=C.cols,
                  channel_named=X.row_named, target_named=X.col_named, reference_named=C.col_named,
                  units=fitted_units, offered=offered, selected=[d.selected for d in reports],
                  cosines=[d.cosine for d in reports], warnings=warnings)
    if matching:
        direct = [d.positive for d in reports]
        union = {key for group in direct for key in group}
        if not union:
            raise NoPanelError(f"empty panel: no usable matches remain for targets {X.cols!r}")
        panel = _panel(C.cols, union, (), connections)
        result.update(B=H, cleanup=cleanup, direct=direct, panel=panel,
                      unmatched=[not group for group in direct],
                      added_partners=[key for key in panel if key not in union])
    else:
        result.update(H=H, panel=offered)
    if refitting:
        result.update(fractions=fractions, positive=H > 0, burdens=burdens)
    if evidence_ids is None:
        evidence_ids = dict(producer=provenance(), input=fingerprint(X), catalog=fingerprint(C))
    evidence = Record(result, completed=not draws, solver=SOLVER,
                      tie_rule="first offered", **evidence_ids,
                      fits=reports, positions=X.positions)
    output = dict(reconstruction=reconstruction, residuals=values-reconstruction,
                  diagnostics=evidence)
    if refitting:
        output.update(assignments=assignments, bootstrap=None)
    # Share immutable coefficient arrays between the result and its evidence.
    return Record({key: evidence[key] for key in result}, **output)


def fit(X: Matrix | ArrayLike, C: Matrix | ArrayLike, *,
        panel: Sequence[str | int] | None = None, cutoff: float = DEFAULT_CUTOFF,
        connections: bool = False, channel_system: str | None = None) -> Record:
    """Basic sparse fits. Targets may have arbitrary scale and partial support."""
    return _observed("fit", X, C, panel, cutoff, connections, channel_system)


def match(W: Matrix | ArrayLike, C: Matrix | ArrayLike, *, cutoff: float = DEFAULT_CUTOFF,
          cleanup: bool = True, connections: bool = False, channel_system: str | None = None) -> Record:
    """Match each learned profile and return its weights and a joint ordered panel."""
    return _observed("match", W, C, None, cutoff, connections, channel_system,
                     cleanup=cleanup, units="probabilities")


def _ranks(count, level):
    rank = (count - 1) * (1 - Fraction(str(level))) / 2
    i = int(rank)
    w = rank - i
    j = count - i - 1
    if not w:
        return (i, j), None, 0.0
    outer, inner = (i, j), (i+1, j-1)
    return (outer, inner, float(w)) if w <= Fraction(1, 2) else (inner, outer, float(1-w))


def _bounds_in_place(values, ranks):
    """Partition a finished specimen's disposable draw buffer along its first axis."""
    outer, inner, weight = ranks
    values.partition(sorted(set(outer + (inner or ()))), axis=0)
    if inner is None:
        return values[list(outer)]
    a, b = values[list(outer)], values[list(inner)]
    bounds = a + weight * (b - a)
    # Very narrow intervals can interpolate the same central pair from
    # opposite ends. At the rounded midpoint use one evaluation for both.
    if weight == .5 and outer == inner[::-1]:
        bounds[1] = bounds[0]
    return bounds


def _bootstrap(X, C, observed):
    """Keep one specimen's raw draws at a time unless explicitly retained."""
    d = observed.diagnostics
    count, level, seed = d.requested_draws, d.level, d.seed
    retain, units = d.retain_draws, d.input_units
    ranks = _ranks(count, level)
    indices = [C.cols.index(key) for key in observed.panel]
    basis = C.values[:, indices]
    assignment_columns = slice(None) if observed.panel == C.cols else indices
    frequencies = np.empty_like(observed.H)
    intervals, retained = {}, {}
    warnings = list(observed.warnings)
    for k, (key, x) in enumerate(zip(X.cols, X.values.T)):
        n = observed.burdens[k]
        rng = np.random.Generator(np.random.PCG64(seed))
        occupied = x > 0
        p = x[occupied] / (n if units == "counts" else fsum(map(float, x)))
        draws = dict(counts=np.zeros((count, len(x)), dtype=np.int64),
                     exposures=np.zeros((count, C.shape[1])),
                     fractions=np.empty((count, C.shape[1])),
                     reconstruction=np.empty((count, len(x))),
                     assignments=np.empty((count, *basis.shape)), cosines=np.empty(count))
        previous = {}
        for i in range(count):
            try:
                sample = draws["counts"][i]
                sample[occupied] = rng.multinomial(n, p)
                if n > 2**53:
                    for j in np.flatnonzero(sample > 2**53):
                        if int(float(sample[j])) != int(sample[j]):
                            raise ArithmeticError(f"channel {X.rows[j]!r}: bootstrap count "
                                                  f"{sample[j]} is unrepresentable")
                spectrum = sample.tobytes()
                if spectrum in previous:
                    source, alternatives = previous[spectrum]
                    for field in ("exposures", "reconstruction", "cosines", "fractions", "assignments"):
                        draws[field][i] = draws[field][source]
                else:
                    h, z, cosine, _, alternatives, _ = _target(
                        basis, sample.astype(float), n, observed.panel, observed.cutoff,
                        observed.connections, False, audit=False)
                    H = draws["exposures"][i]
                    H[indices] = h
                    draws["reconstruction"][i] = z
                    draws["cosines"][i] = cosine
                    # Preserve the denominator in catalog order, including
                    # excluded zeros. Partition only the offered assignments.
                    fractions = _fractions(H)
                    draws["fractions"][i] = fractions
                    draws["assignments"][i] = _assignments(basis, h, z, fractions[indices])
                    if len(previous) < _SPECTRUM_LIMIT:
                        previous[spectrum] = i, alternatives
                if alternatives:
                    warnings.append(Record(kind="nonunique", target=key, panel=observed.panel,
                                           draw=i, solutions=alternatives,
                                           message="alternative optimal NNLS supports in panel indices"))
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                raise BootstrapError(observed, key, i, exc) from exc
        draws["positive"] = draws["exposures"] > 0
        draws["residuals"] = draws["counts"] - draws["reconstruction"]
        frequencies[:, k] = draws["positive"].mean(axis=0)
        for name, array in draws.items():
            # Preserve draw order before partitioning the per-specimen buffer.
            # Only the offered assignment columns occupy that buffer.
            if name == "assignments":
                if retain:
                    if name not in retained:
                        retained[name] = np.zeros((X.shape[1], count, *C.shape))
                    retained[name][k][..., assignment_columns] = array
                if name not in intervals:
                    intervals[name] = np.zeros((2, X.shape[1], *C.shape))
                intervals[name][:, k][..., assignment_columns] = _bounds_in_place(array, ranks)
                continue
            if retain:
                if name not in retained:
                    retained[name] = np.empty((X.shape[1], *array.shape), dtype=array.dtype)
                retained[name][k] = array
            if name not in ("positive", "cosines"):
                limits = _bounds_in_place(array, ranks)
                if name not in intervals:
                    intervals[name] = np.empty((*limits.shape, X.shape[1]), dtype=limits.dtype)
                intervals[name][..., k] = limits
    for array in (*intervals.values(), *retained.values()):
        array.flags.writeable = False
    return Record(count=count, level=level, seed=seed, frequencies=frequencies,
                  intervals=intervals, draws=retained if retain else None), warnings


class _DefaultSeed(int):
    """Distinguish an omitted seed from an explicitly requested seed of one."""


_DEFAULT_SEED = _DefaultSeed(1)


def refit(X: Matrix | ArrayLike, C: Matrix | ArrayLike, *,
          panel: Sequence[str | int] | None = None, cutoff: float = DEFAULT_CUTOFF,
          connections: bool = False, channel_system: str | None = None,
          units: Literal["counts", "proportions"] = "counts",
          burdens: int | Sequence[int] | Mapping[str | int, int] | None = None,
          draws: int = 100, level: float | str = 0.95, seed: int = _DEFAULT_SEED,
          retain_draws: bool = False) -> Record:
    """Refit specimens and optionally resample each observation at fixed burden."""
    if not isinstance(units, str) or units not in ("counts", "proportions"):
        raise ValueError("units must be 'counts' or 'proportions'")
    if not isinstance(draws, Integral) or isinstance(draws, bool) or draws < 0:
        raise ValueError("draws must be a nonnegative integer")
    draws = int(draws)
    _switch("retain_draws", retain_draws)
    if not isinstance(level, (str, Real)) or isinstance(level, bool):
        raise ValueError("invalid interval level")
    try:
        level = float(level)
    except (ValueError, OverflowError):
        raise ValueError("invalid interval level") from None
    if not 0 < level < 1:
        raise ValueError("interval level must lie strictly between zero and one")
    origin = "default" if seed is _DEFAULT_SEED else "explicit"
    seed = validate_seed(seed)
    X, C = matrix(X, vector=True), matrix(C)
    observed = _observed("refit", X, C, panel, cutoff, connections, channel_system,
                         units=units, burdens=burdens, draws=draws)
    # Preserve the requested experiment on the observed result if a draw fails.
    diagnostics = Record(observed.diagnostics, input_units=units, requested_draws=draws,
                         level=level, retain_draws=retain_draws,
                         seed=seed, seed_origin=origin, generator="NumPy PCG64",
                         stream="fresh seed per specimen, multinomial on occupied channels in order")
    if not draws:
        return Record(observed, diagnostics=Record(diagnostics, completed_draws=0))
    observed = Record(observed, diagnostics=diagnostics)
    summary, warnings = _bootstrap(X, C, observed)
    diagnostics = Record(diagnostics, completed=True, completed_draws=draws, warnings=warnings,
                         frequencies=summary.frequencies, exposure_intervals=summary.intervals.exposures,
                         fraction_intervals=summary.intervals.fractions)
    return Record(observed, bootstrap=summary, warnings=warnings, diagnostics=diagnostics)
