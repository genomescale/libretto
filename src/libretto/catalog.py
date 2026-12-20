"""Sparse forward-KL matching and specimen refitting on an aligned catalog."""
from __future__ import annotations

from collections.abc import Sequence
from math import fsum

import numpy as np
from numpy.typing import ArrayLike

from .data import Matrix, Record, burdens, fingerprint, labels, matrix
from . import provenance
from ._kl import solve
from .settings import MATCH_PENALTY, REFIT_PENALTY, penalty_value


def normalized_profiles(values):
    """Give every reference unit mass across its full set of channels."""
    with np.errstate(over="ignore"):
        mass = values.sum(axis=0)
    if not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("catalog columns must have positive finite mass")
    return values / mass


def validate_catalog(x, catalog, cleanup):
    if x.row_named != catalog.row_named or x.rows != catalog.rows:
        raise ValueError("catalog and target channel identities and order must match")
    if x.channel_system and catalog.channel_system and x.channel_system != catalog.channel_system:
        raise ValueError("conflicting catalog and target channel systems")
    if min(burdens(catalog)) <= 0:
        raise ValueError("catalog columns must have positive mass")
    system = x.channel_system or catalog.channel_system
    sbs = len(catalog.rows) == 96 and system in (None, "SBS96")
    if system == "SBS96" and not sbs:
        raise ValueError("SBS96 requires 96 channels")
    if cleanup is None:
        return sbs
    if not isinstance(cleanup, (bool, np.bool_)) or (cleanup and not sbs):
        raise ValueError("cleanup must be boolean and can only be enabled for SBS96")
    return bool(cleanup)


def _cleanup(c, p, weights):
    """Test all raw contributions simultaneously, then re-estimate just once."""
    keep = weights > 0
    for j in np.flatnonzero(keep & (weights < 1)):
        contribution = c[:, j] * weights[j]
        if (fsum(contribution[contribution > .01]) < .15
                and contribution.max() / p.max() < .25):
            keep[j] = False
    removed = np.flatnonzero((weights > 0) & ~keep)
    if not len(removed):
        return weights, removed
    after = np.zeros_like(weights)
    if keep.any() and c[p > 0][:, keep].any(axis=1).all():
        after[keep] = solve(c[:, keep], p, 0.)[0]
    return after, removed


def _fit(x, catalog, penalty, *, matching, cleanup, panel=None):
    cleanup = validate_catalog(x, catalog, cleanup)
    penalty = penalty_value(penalty, "penalty")
    totals = burdens(x)
    if matching and min(totals) <= 0:
        raise ValueError("each de novo profile must have positive mass")
    allowed = catalog.cols
    if panel is not None:
        panel = labels(panel, len(panel), "panel")
        if not panel or not set(panel) <= set(allowed):
            raise ValueError("panel must contain known catalog references and cannot be empty")
        allowed = tuple(name for name in catalog.cols if name in panel)
    indices = [catalog.cols.index(name) for name in allowed]
    c = normalized_profiles(catalog.values[:, indices])
    weights = np.zeros((len(catalog.cols), x.shape[1]))
    raw = np.zeros_like(weights) if matching else None
    warnings, fits = [], []
    for i, total in enumerate(totals):
        if not total:
            warnings.append(f"specimen {x.cols[i]!r} has no mutations, returned zero exposures")
            fits.append(None)
            continue
        p = x.values[:, i] / float(total)
        try:
            w, kl, gap, visits = solve(c, p, penalty)
            after, removed = _cleanup(c, p, w) if cleanup else (w, ())
        except (ArithmeticError, ValueError) as exc:
            raise type(exc)(f"target {x.cols[i]!r}: {exc}") from exc
        if matching:
            raw[indices, i] = w
        weights[indices, i] = after
        post = kl
        if not after.any():
            warnings.append(f"profile {x.cols[i]!r} unresolved after cleanup")
            post = None
        elif len(removed):
            use = p > 0
            post = max(0., float(p[use] @ (np.log(p[use]) - np.log((c @ after)[use]))))
        fits.append(Record(kl=kl, gap=gap, visits=int(visits),
                           objective=kl + penalty * np.count_nonzero(w),
                           removed=tuple(allowed[j] for j in removed), final_kl=post))
    if matching:
        allowed = tuple(catalog.cols[j] for j in np.flatnonzero(weights.any(axis=1)))
        if not allowed:
            raise ValueError("no catalog signature survived matching cleanup")
        arrays = dict(B=weights, raw_B=raw)
    else:
        arrays = dict(E=weights * np.asarray(totals, dtype=float), fractions=weights)
    d = Record(operation="match" if matching else "refit", completed=True, producer=provenance(),
               references=catalog.cols, reference_named=catalog.col_named, targets=x.cols,
               target_named=x.col_named, positions=x.positions, channels=x.rows, row_named=x.row_named,
               channel_system=x.channel_system or catalog.channel_system, catalog_id=fingerprint(catalog),
               target_id=fingerprint(x), penalty=penalty, cleanup=cleanup, panel=allowed,
               totals=totals, fits=fits, warnings=warnings)
    return Record(d, diagnostics=d, **arrays)


def match(W: Matrix | ArrayLike, catalog: Matrix | ArrayLike, *,
          penalty: float = MATCH_PENALTY, cleanup: bool | None = None) -> Record:
    """Match each de novo profile and union its positive references into a panel.

    B and raw_B have catalog rows and de novo columns. SBS96 cleanup is on
    by default for 96 channels unless a different channel system is declared.
    """
    return _fit(matrix(W), matrix(catalog), penalty, matching=True, cleanup=cleanup)


def refit(X: Matrix | ArrayLike, catalog: Matrix | ArrayLike, *,
          panel: Sequence[str | int] | None = None, penalty: float = REFIT_PENALTY) -> Record:
    """Refit each original specimen on the given panel, or the entire catalog.

    E contains expected mutation counts in full catalog order, including
    zero rows outside the panel. A zero-burden specimen has a zero column.
    """
    return _fit(matrix(X), matrix(catalog), penalty, matching=False, cleanup=False, panel=panel)



def reconstruct(X: Matrix | ArrayLike, catalog: Matrix | ArrayLike, result: Record) -> Record:
    """Recover expected counts, signature probabilities and cosine from a refit.

    The leading axis is the specimen, followed by channel and (for
    probabilities) reference. At zero fitted mass use the specimen fractions.
    A specimen with no mutations has zero probabilities and undefined cosine.
    """
    x, catalog = matrix(X), matrix(catalog)
    if (result.operation != "refit" or result.target_id != fingerprint(x)
            or result.catalog_id != fingerprint(catalog)):
        raise ValueError("refit does not match the supplied counts and catalog")
    profiles = normalized_profiles(catalog.values)
    joint = result.E.T[:, None, :] * profiles
    fitted = joint.sum(axis=2)
    np.divide(joint, fitted[:, :, None], out=joint, where=fitted[:, :, None] > 0)
    rows, channels = np.nonzero(fitted == 0)
    joint[rows, channels] = result.fractions.T[rows]
    counts = x.values.T
    norms = np.linalg.norm(counts, axis=1) * np.linalg.norm(fitted, axis=1)
    cosine = np.divide(np.sum(counts * fitted, axis=1), norms,
                       out=np.full(len(norms), np.nan), where=norms > 0)
    return Record(fitted=fitted, probabilities=joint, cosine=cosine)
