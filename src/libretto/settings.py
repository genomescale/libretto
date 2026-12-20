"""Scientific settings are resolved once, separately from run controls."""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

from .data import Record, validate_seed
from .numerics import SOLVER

MATCH_PENALTY = .01
REFIT_PENALTY = .001
CHANNEL_PARTITIONS = 100
SBS96_CHANNELS = tuple(
    f"{left}[{change}]{right}"
    for change in ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G")
    for left in "ACGT" for right in "ACGT"
)


CONVENTIONS = Record(
    generator="NumPy PCG64 SeedSequence",
    streams=("(0,rank,replicate), (2,rank,replicate,start), "
             "independent channel_seed for channel partitions, reset per pass"),
    sampling="multinomial over positive channels, first maximum moved last",
    ordering=("replicate then component, earliest medoid at ties, "
              "lexicographically first optimal alignment"),
)

FIT_DEFAULTS = Record(embedding_dimension=None, max_iter=20000, min_iter=2000,
                      check_interval=10, tolerance=1e-8)


def methods(operation, ranks=()):
    """Identify numerical methods separately from the software that ran them."""
    if operation == "fit":
        return Record(fit="cornet", projection=SOLVER)
    if operation in ("match", "refit"):
        return Record({operation: "sparse_kl"})
    if operation == "screen":
        return Record(screen="gini")
    if operation not in ("discover", "cohort") or not ranks:
        raise ValueError("expected a discovery operation and tested ranks")
    used = dict(projection=SOLVER, match="sparse_kl", prediction="multiplicative_updates",
                selection="channel_minimum", refit="sparse_kl")
    if 1 in ranks:
        used["rank_one"] = "pooled"
    if ranks[-1] > 1:
        used["fit"] = "cornet"
    if operation == "cohort":
        used["screen"] = "gini"
    return Record(used)


def defaults() -> Record:
    """Scientific discovery defaults. Cleanup resolves from the channel system."""
    return Record(min_rank=1, max_rank=20, replicates=160, starts=4, max_medoids=4, bootstrap=True,
                  normalize=False, burden_multiplier=10., **FIT_DEFAULTS, filter_multiplier=5.,
                  channel_seed=0, match_penalty=MATCH_PENALTY, refit_penalty=REFIT_PENALTY,
                  match_cleanup=None)


def penalty_value(value, name):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def positive_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def bootstrap_trials(totals):
    trials = tuple(round(t) for t in totals)
    if max(trials) >= 2**63:
        raise ValueError("unsupported multinomial trial count")
    if max(trials) == 0:
        raise ValueError("all bootstrap totals round to zero, no positive mass")
    return trials


def draw_declarations(fits, settings, upper):
    """Apply the same eligibility rules to requested and recorded draws."""
    ranks = range(settings.min_rank, upper + 1)
    seen = set()
    for item in fits:
        if not isinstance(item, tuple) or len(item) != 3:
            raise ValueError("invalid supplied fit declaration")
        k, r, keys = item
        k = positive_int(k, "draw rank")
        r = positive_int(r, "draw replicate", 0)
        if k not in ranks or r >= settings.replicates or (k, r) in seen:
            raise ValueError(f"duplicate or out-of-range supplied fit ({k}, {r})")
        seen.add((k, r))
        if (not isinstance(keys, tuple) or not all(isinstance(key, str) for key in keys)
                or len(set(keys)) != len(keys) or set(keys) - {"P", "U", "V", "bootstrap"}):
            raise ValueError(f"invalid supplied draw keys for fit ({k}, {r})")
        if "bootstrap" in keys and not settings.bootstrap:
            raise ValueError(f"supplied bootstrap for fit ({k}, {r}) while disabled")
        if k == 1 and set(keys) - {"bootstrap"}:
            raise ValueError("pooled rank one accepts only a bootstrap draw")


def validate_fit_settings(s):
    """Check the optimizer controls shared by isolated fits and discovery."""
    for key in ("max_iter", "min_iter", "check_interval", "embedding_dimension"):
        if key == "embedding_dimension" and s[key] is None:
            continue
        s[key] = positive_int(s[key], key, 0 if key == "min_iter" else 1)
    value = s["tolerance"]
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid tolerance")
    s["tolerance"] = float(value)


def validate_settings(settings: Mapping, n_samples: int, n_channels: int) -> Record:
    """Require a complete, applicable set of scientific choices."""
    if set(settings) != set(defaults()):
        raise ValueError(f"missing or unknown settings: {sorted(set(settings) ^ set(defaults()))}")
    s = dict(settings)
    s["channel_seed"] = validate_seed(s["channel_seed"])
    for key in ("match_penalty", "refit_penalty"):
        s[key] = penalty_value(s[key], key)
    if s["match_cleanup"] is not None and not isinstance(s["match_cleanup"], (bool, np.bool_)):
        raise ValueError("match_cleanup must be boolean or None")
    s["max_medoids"] = positive_int(s["max_medoids"], "max_medoids", 0)
    if n_channels < 2:
        raise ValueError("channel_minimum requires at least two channels")
    validate_fit_settings(s)
    for key in ("min_rank", "max_rank", "replicates", "starts"):
        s[key] = positive_int(s[key], key)
    for key in ("bootstrap", "normalize"):
        if not isinstance(s[key], (bool, np.bool_)):
            raise ValueError(f"{key} must be boolean")
    for key in ("burden_multiplier", "filter_multiplier"):
        value = s[key]
        if key == "burden_multiplier" and value is None:
            continue
        if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                or value < 0 or (key == "burden_multiplier" and value == 0)):
            raise ValueError(f"invalid {key}")
        s[key] = float(value)
    rank_grid(s, n_samples)
    return Record(s)


def rank_grid(s, n_samples):
    upper = min(n_samples, s["max_rank"])
    if s["min_rank"] > upper:
        raise ValueError(f"empty rank grid for {n_samples} specimens")
    return range(s["min_rank"], upper + 1)
