"""Scientific settings are resolved once, separately from run controls."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from numbers import Integral, Real

import numpy as np

from .data import Record, has_mask, validate_seed

MATCH_PENALTY = .01
REFIT_PENALTY = .001


CONVENTIONS = Record(
    generator="NumPy PCG64 SeedSequence",
    streams=("(0,rank,replicate), (2,rank,replicate,start), (1,) for references, "
             "independent channel_seed for channel partitions, reset per pass"),
    sampling="multinomial over positive channels, first maximum moved last",
    ordering=("replicate then component, binary64 cross sums with exact comparison of "
              "ambiguous means, lexicographic smallest-member ties and alignment"),
)


@dataclass(frozen=True)
class GapMetric:
    """Custom distance for rank consistency only, with reproducible provenance."""
    name: str
    version: str
    parameters: Mapping
    function: Callable

    def __call__(self, population):
        return self.function(population, **self.parameters)

    @cached_property
    def snapshot(self):
        return self.current_snapshot()

    def current_snapshot(self):
        return Record(name=self.name, version=self.version,
                      parameters={key: _parameter(value, f"parameters.{key}")
                                  for key, value in self.parameters.items()})


def _owned(value):
    """Protect the caller's metric inputs without copying per population."""
    if isinstance(value, np.ndarray):
        array = value.copy()
        array.flags.writeable = False
        return array
    if isinstance(value, Mapping):
        return {k: _owned(v) for k, v in value.items()}
    if type(value) in (tuple, list):
        return type(value)(_owned(v) for v in value)
    return value


def _parameter(value, path):
    """Keep the callback's objects separate from comparable historical evidence."""
    if isinstance(value, np.ndarray):
        if (value.dtype.kind not in "biuf" or value.itemsize > 8 or has_mask(value)
                or not np.isfinite(value).all()):
            raise ValueError(f"{path}: expected a finite real numeric array")
        return ("array", value.dtype.str, value.shape, tuple(np.asarray(value).ravel().tolist()))
    if isinstance(value, Mapping):
        if any(type(k) not in (str, int) for k in value):
            raise ValueError(f"{path}: nested keys must be strings or integers")
        return ("mapping", Record({k: _parameter(v, f"{path}[{k!r}]") for k, v in value.items()}))
    if type(value) in (tuple, list):
        return (type(value).__name__, tuple(_parameter(v, f"{path}[{i}]") for i, v in enumerate(value)))
    if isinstance(value, np.generic):
        return _parameter(np.asarray(value), path)
    if type(value) in (bool, int, str, type(None)) or type(value) is float and math.isfinite(value):
        return type(value).__name__, value
    raise ValueError(f"{path}: unsupported or nonfinite parameter")


def _check_parameter(item, path):
    """Reject malformed historical values without invoking a rank-only metric."""
    if not isinstance(item, tuple) or len(item) not in (2, 4):
        raise ValueError(f"invalid metric parameter at {path}")
    kind, value = item[:2]
    if kind == "array" and len(item) == 4:
        shape, values = item[2:]
        if (isinstance(value, str) and value in _ARRAY_TYPES
                and isinstance(shape, tuple) and all(type(n) is int and n >= 0 for n in shape)
                and isinstance(values, tuple) and len(values) == math.prod(shape)):
            dtype = np.dtype(value)
            scalar = type(dtype.type(0).item())
            if all(type(v) is scalar and (scalar is not float or math.isfinite(v))
                   and dtype.type(v).item() == v for v in values):
                return
    elif len(item) == 2:
        if kind == "mapping" and isinstance(value, Mapping):
            if all(type(k) in (str, int) for k in value):
                for k, v in value.items():
                    _check_parameter(v, f"{path}[{k!r}]")
                return
        elif kind in ("tuple", "list") and isinstance(value, tuple):
            for i, v in enumerate(value):
                _check_parameter(v, f"{path}[{i}]")
            return
        elif type(value) in (str, bool, int, float, type(None)) and _parameter(value, path) == item:
            return
    raise ValueError(f"invalid metric parameter at {path}")


_ARRAY_TYPES = {np.dtype(endian + kind).str for endian in "<>"
                for kind in ("?", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8")}


def defaults(*, catalog: bool = False) -> Record:
    """Scientific defaults for discovery with or without a reference catalog.

    Automatic cleanup resolves from the channel system when the data are read.
    """
    return Record(min_rank=1, max_rank=20, replicates=160, starts=4, max_medoids=4, bootstrap=True,
                  normalize=False, burden_multiplier=10., initialization="random",
                  embedding_dimension=None, max_iter=20000, min_iter=2000,
                  check_interval=10, tolerance=1e-8, filter="mad", filter_multiplier=5.,
                  filter_alpha=.05, tail_percentile=90., consensus="medoid" if catalog else "hierarchical",
                  mean_threshold=.7, min_threshold=.2, retention_threshold=.2,
                  selection="channel_minimum" if catalog else "consistency",
                  selection_alpha=.05, gap_distance="cosine",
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


def draw_declarations(fits, references, settings, upper):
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
    seen.clear()
    for k in references:
        k = positive_int(k, "reference rank")
        if (k in seen or k not in ranks or k == 1 or len(ranks) == 1
                or settings.selection != "consistency"):
            raise ValueError(f"duplicate or ineligible supplied reference rank {k}")
        seen.add(k)


def validate_settings(settings: Mapping, n_samples: int, n_channels: int, *,
                      historical: bool = False) -> Record:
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
    for key in ("min_rank", "max_rank", "replicates", "starts", "max_iter", "min_iter", "check_interval",
                "embedding_dimension"):
        if key == "embedding_dimension" and s[key] is None:
            continue
        s[key] = positive_int(s[key], key, 0 if key == "min_iter" else 1)
    for key in ("bootstrap", "normalize"):
        if not isinstance(s[key], (bool, np.bool_)):
            raise ValueError(f"{key} must be boolean")
    for key, lo, hi in (
            ("burden_multiplier", 0, math.inf), ("tolerance", 0, math.inf),
            ("filter_multiplier", 0, math.inf), ("filter_alpha", 0, 1),
            ("tail_percentile", 0, 100), ("mean_threshold", -1, 1),
            ("min_threshold", -1, 1), ("retention_threshold", 0, 1),
            ("selection_alpha", 0, 1)):
        value = s[key]
        if key == "burden_multiplier" and value is None:
            continue
        if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                or not lo <= value <= hi or (key == "burden_multiplier" and value == 0)):
            raise ValueError(f"invalid {key}")
        s[key] = float(value)
    choices = dict(initialization=("random", "flat", "spa", "nndsvd", "nndsvda", "nndsvdar"),
                   filter=("mad", "relative", "distribution", None),
                   consensus=("hierarchical", "first", "mst", "medoid"),
                   selection=("channel_minimum", "consistency", "improvement", "improvement_stable",
                              "plateau", "plateau_stable"))
    for key, options in choices.items():
        if (s[key] is not None and not isinstance(s[key], str)) or s[key] not in options:
            raise ValueError(f"invalid {key}, expected one of {options}")
    if s["selection"] == "channel_minimum" and n_channels < 2:
        raise ValueError("channel_minimum requires at least two channels")
    metric = s["gap_distance"]
    if isinstance(metric, GapMetric) and not historical:
        if not callable(metric.function):
            raise ValueError("gap distance function is not callable")
        if not isinstance(metric.parameters, Mapping) or not all(
                isinstance(k, str) for k in metric.parameters):
            raise ValueError("custom metric parameters require string keyword names")
        s["gap_distance"] = replace(metric, parameters=_owned(metric.parameters))
        metric = s["gap_distance"].snapshot
    if isinstance(metric, Mapping) and (historical or isinstance(s["gap_distance"], GapMetric)):
        if not (all(isinstance(metric.get(k), str) and metric[k] for k in ("name", "version"))
                and isinstance(metric.get("parameters"), Mapping)):
            raise ValueError("custom metric requires name, version and parameters")
        if historical:
            for key, item in metric["parameters"].items():
                if not isinstance(key, str):
                    raise ValueError("invalid metric parameter name")
                _check_parameter(item, f"parameters.{key}")
    elif not isinstance(metric, str) or metric not in ("cosine", "euclidean"):
        raise ValueError("gap_distance must be cosine, euclidean or a GapMetric")
    rank_grid(s, n_samples, n_channels)
    return Record(s)


def rank_grid(s, n_samples, n_channels):
    upper = min(n_samples, s["max_rank"])
    if s["min_rank"] > upper:
        raise ValueError(f"empty rank grid for {n_samples} specimens")
    if s["initialization"].startswith("nndsvd") and upper > n_channels:
        raise ValueError(f"NNDSVD cannot fit rank {max(n_channels + 1, s['min_rank'])}")
    return range(s["min_rank"], upper + 1)


def recorded_settings(s, pass_name):
    if isinstance(s.gap_distance, GapMetric):
        metric = s.gap_distance
        try:
            if metric.current_snapshot() != metric.snapshot:
                raise ValueError("metric parameters changed")
        except ValueError as exc:
            raise ValueError(f"{pass_name} gap metric {metric.name!r}: {exc}") from exc
        return Record(s, gap_distance=metric.snapshot)
    return s
