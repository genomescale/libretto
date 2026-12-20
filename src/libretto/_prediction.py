"""Bidirectional channel prediction conditional on a full-consensus panel."""
from functools import cache

import numpy as np
from scipy.special import kl_div

from ._kl import solve
from .catalog import normalized_profiles
from .data import Matrix
from .settings import CHANNEL_PARTITIONS, SBS96_CHANNELS


def _label_order(label):
    return isinstance(label, str), label


def _prediction_rows(counts, catalog):
    """Keep random splits tied to channel names without changing discovery order."""
    if counts.rows != catalog.rows or counts.row_named != catalog.row_named:
        raise ValueError("channel prediction requires aligned catalog and count rows")
    if counts.row_named:
        indices = {key: i for i, key in enumerate(counts.rows)}
        rows = (SBS96_CHANNELS if indices.keys() == set(SBS96_CHANNELS)
                else tuple(sorted(counts.rows, key=_label_order)))
        if rows != counts.rows:
            order = [indices[key] for key in rows]
            return counts.values[order], catalog.values[order]
    return counts.values, catalog.values


def _predict(training, held_out, observed):
    """Fit training fractions and undo the conditioning on the training half."""
    mass = training.sum(axis=0)
    keep = mass > 0
    mass = mass[keep]
    conditional = training[:, keep] / mass
    exposures = np.zeros((len(mass), observed.shape[1]))
    for i, total in enumerate(observed.sum(axis=0)):
        if total > 0:
            weights, _, _, _ = solve(conditional, observed[:, i] / total, 0.)
            # Each weight describes mutations seen on the training channels.
            # A reference with half its mass there needs twice that exposure.
            with np.errstate(over="ignore"):
                exposures[:, i] = total * weights / mass
    if not np.isfinite(exposures).all():
        raise ArithmeticError("nonfinite training exposure in channel prediction")
    return held_out[:, keep] @ exposures


def scorer(counts: Matrix, catalog: Matrix, seed: int):
    """Return a panel scorer sharing the same partitions across all ranks.

    The temporary exposure fit sees only training channels. Each returned
    entry sums both directions of a split and averages across splits for one
    specimen. The cache belongs to this population, catalog and seed only.
    """
    channels, specimens = counts.shape
    if channels < 2:
        raise ValueError("channel prediction requires at least two channels")
    x, c = _prediction_rows(counts, catalog)
    profiles = normalized_profiles(c)
    indices = {key: i for i, key in enumerate(catalog.cols)}
    rng = np.random.Generator(np.random.PCG64(seed))
    partitions = np.stack([rng.permutation(channels) for _ in range(CHANNEL_PARTITIONS)])
    left, right = np.array_split(partitions, 2, axis=1)

    @cache
    def score(panel: tuple[str | int, ...]) -> np.ndarray:
        if not panel or len(set(panel)) != len(panel) or any(key not in indices for key in panel):
            raise ValueError("expected a nonempty panel of distinct catalog references")
        basis = profiles[:, sorted(indices[key] for key in panel)]
        loss = np.zeros(specimens)
        for a, b in zip(left, right, strict=True):
            for train, test in ((a, b), (b, a)):
                pred = _predict(basis[train], basis[test], x[train])
                loss += 2 * kl_div(x[test], np.maximum(pred, 1e-9)).sum(axis=0)
        loss /= len(partitions)
        if not np.isfinite(loss).all():
            raise ArithmeticError("nonfinite held-out channel deviance")
        # Cancellation at a perfect prediction can give tiny negative values.
        np.maximum(loss, 0., out=loss)
        loss.flags.writeable = False
        return loss

    return score
