"""Bidirectional channel prediction conditional on a full-consensus panel."""
from functools import cache

import numpy as np
from scipy.special import kl_div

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
    if channels % 2:
        left, right = np.array_split(partitions, 2, axis=1)
        directions = ((left, right), (right, left))
    else:
        # Interleave the two directions of each partition.
        train = partitions.reshape(2 * len(partitions), channels // 2)
        directions = ((train, train[np.arange(len(train)) ^ 1]),)
    # Keep only indices between panels so the specimen-sized arrays
    # stay bounded as the number of partitions increases.
    batch_size = 40
    batches = [(train[i:i+batch_size], test[i:i+batch_size]) for train, test in directions
               for i in range(0, len(train), batch_size)]

    @cache
    def score(panel: tuple[str | int, ...]) -> np.ndarray:
        if not panel or len(set(panel)) != len(panel) or any(key not in indices for key in panel):
            raise ValueError("expected a nonempty panel of distinct catalog references")
        # Keep the temporary fit order deterministic even for mixed label types.
        ordered = sorted(panel, key=_label_order)
        basis = profiles[:, [indices[key] for key in ordered]]
        loss = np.zeros(specimens)
        for train, test in batches:
            observed = x[train]
            totals = observed.sum(axis=(1, 2))[:, None, None]
            fit = np.ascontiguousarray(basis[train])
            denom = np.maximum(fit.sum(axis=1)[:, :, None], 1e-9)
            shape = len(train), len(panel), specimens
            h = np.broadcast_to(totals / len(panel) / specimens, shape).copy()
            for _ in range(300):
                ratio = observed / np.maximum(fit @ h, 1e-9)
                h *= (fit.transpose(0, 2, 1) @ ratio) / denom
            pred = np.maximum(basis[test] @ h, 1e-9)
            loss += 2 * kl_div(x[test], pred).sum(axis=(0, 1))
        loss /= len(partitions)
        if not np.isfinite(loss).all():
            raise ArithmeticError("nonfinite held-out channel deviance")
        # Cancellation at a perfect prediction can give tiny negative values.
        np.maximum(loss, 0., out=loss)
        loss.flags.writeable = False
        return loss

    return score
