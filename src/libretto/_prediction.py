"""Bidirectional channel prediction conditional on a full-consensus panel."""
from functools import cache

import numpy as np
from scipy.special import kl_div

from .data import Matrix


def scorer(counts: Matrix, catalog: Matrix, seed: int):
    """Return a panel scorer sharing the same 20 partitions across all ranks.

    The temporary exposure fit sees only training channels. Each returned
    entry sums both directions of a split and averages across splits for one
    specimen. The cache belongs to this population, catalog and seed only.
    """
    channels, specimens = counts.shape
    if channels < 2:
        raise ValueError("channel prediction requires at least two channels")
    if counts.rows != catalog.rows or counts.row_named != catalog.row_named:
        raise ValueError("channel prediction requires aligned catalog and count rows")

    # Preserve the benchmark's initialization for rounded probability
    # catalogs. Convert count-scale columns before splitting channels.
    mass = catalog.values.sum(axis=0)
    if not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("catalog columns must have positive finite mass")
    profiles = catalog.values / np.where(abs(mass - 1.) <= 1e-6, 1., mass)
    indices = {key: i for i, key in enumerate(catalog.cols)}
    rng = np.random.Generator(np.random.PCG64(seed))
    partitions = np.stack([rng.permutation(channels) for _ in range(20)])
    if channels % 2:
        left, right = np.array_split(partitions, 2, axis=1)
        directions = ((left, right), (right, left))
    else:
        # Interleave each pair of directions in a single batch.
        train = partitions.reshape(2 * len(partitions), channels // 2)
        directions = ((train, train[np.arange(len(train)) ^ 1]),)
    batches = []
    for train, test in directions:
        observed = counts.values[train]
        totals = observed.sum(axis=(1, 2))[:, None, None]
        batches.append((train, test, observed, counts.values[test], totals))

    @cache
    def score(panel: tuple[str | int, ...]) -> np.ndarray:
        if not panel or len(set(panel)) != len(panel) or any(key not in indices for key in panel):
            raise ValueError("expected a nonempty panel of distinct catalog references")
        # Keep the temporary fit order deterministic even for mixed label types.
        ordered = sorted(panel, key=lambda key: (isinstance(key, str), key))
        basis = profiles[:, [indices[key] for key in ordered]]
        loss = np.zeros(specimens)
        for train, test, observed, held_out, totals in batches:
            fit = np.ascontiguousarray(basis[train])
            denom = np.maximum(fit.sum(axis=1)[:, :, None], 1e-9)
            shape = len(train), len(panel), specimens
            h = np.broadcast_to(totals / len(panel) / specimens, shape).copy()
            for _ in range(300):
                ratio = observed / np.maximum(fit @ h, 1e-9)
                h *= (fit.transpose(0, 2, 1) @ ratio) / denom
            pred = np.maximum(basis[test] @ h, 1e-9)
            loss += 2 * kl_div(held_out, pred).sum(axis=(0, 1)) / len(partitions)
        if not np.isfinite(loss).all():
            raise ArithmeticError("nonfinite held-out channel deviance")
        # Cancellation at a perfect prediction can give tiny negative values.
        np.maximum(loss, 0., out=loss)
        loss.flags.writeable = False
        return loss

    return score
