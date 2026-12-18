"""Fitting and calibration layouts, independent of the Cornetto installation."""

from math import fsum, isclose

import numpy as np

from intermezzo.data import Record, validate_seed
from intermezzo.storage import check_array

from ._calibration import (_CALIBRATION_FIELDS, _validate_calibration,
                           _validate_calibration_summary, _validate_cohort)
from .fitting import (_FIT_FIELDS, _MATCH_FIELDS, _ranks, _validate_fits,
                      _validate_match, _validate_match_summary)


def pack_evidence(d):
    if d["operation"] != "calibrate_cohort":
        return
    passes = [p for p in (d["initial"], d["cleaned"]) if p is not None]
    # Both searches often have the same complete observed cohort. Other
    # valid inputs supply just one pass or explicitly omit the initial digest.
    cohort = next((p["observed"] for p in passes if p["observed"]["operation"] == "cohort"), None)
    if cohort is not None:
        d["observed"] = cohort
        for p in passes:
            source = p["observed"]
            name = p["pass_name"]
            if source == cohort:
                p["observed"] = "cohort"
            elif source == dict(cohort[name], history=p["history"]):
                p["observed"] = name
            # Other validated descriptions can carry their own warnings
            # or narrower evidence. Keep those descriptions in full.


def _array(name, a, shape, dtype=np.float64, *, signed=False, probability=False, bounds=False):
    """Check a field in bounded blocks, including large retained assignments."""
    try:
        check_array(a, shape, dtype)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    parts = (a[0], a[1]) if bounds else (a,)
    for chunk in np.nditer(parts, flags=["external_loop", "buffered"], buffersize=65536):
        if bounds:
            lower, upper = chunk
            if np.any(lower > upper):
                raise ValueError(f"reversed {name}")
        else:
            lower = upper = chunk
        if not np.isfinite(lower).all() or (bounds and not np.isfinite(upper).all()):
            raise ValueError(f"nonfinite {name}")
        if not signed and np.any(lower < 0):
            raise ValueError(f"negative {name}")
        if probability and np.any(upper > 1 + 1e-12):
            raise ValueError(f"invalid {name} probability")


def _same(name, a, b):
    if a is not b and (not isinstance(a, np.ndarray) or a.dtype != b.dtype or np.ma.is_masked(a)
                       or not np.array_equal(a, b)):
        raise ValueError(f"{name} disagrees with diagnostics")


def _refit_evidence(d):
    shape = (len(d.references), len(d.targets))
    count = d.requested_draws
    if (type(count) is not int or count < 0 or type(d.completed_draws) is not int
            or d.completed_draws != count or type(d.retain_draws) is not bool):
        raise ValueError("invalid requested or completed draws")
    validate_seed(d.seed)
    if d.seed_origin not in ("default", "explicit") or d.seed_origin == "default" and d.seed != 1:
        raise ValueError("invalid bootstrap seed origin")
    if type(d.level) is not float or not 0 < d.level < 1:
        raise ValueError("invalid bootstrap level")
    if d.input_units not in ("proportions", "counts"):
        raise ValueError("invalid refit input units")
    if d.burdens is None:
        if count or d.input_units != "proportions" or d.units != "proportions":
            raise ValueError("missing refit burdens")
    elif (d.units != "counts" or len(d.burdens) != shape[1]
          or any(type(b) is not int or not 0 < b < 2**63 or int(float(b)) != b
                 or b != fit.observed_total for b, fit in zip(d.burdens, d.fits, strict=True))):
        raise ValueError("invalid refit burdens")
    _array("positive", d.positive, shape, bool)
    _array("fractions", d.fractions, shape, probability=True)
    if not np.array_equal(d.positive, d.H > 0):
        raise ValueError("positive indicators disagree with exposures")
    if not np.allclose(d.fractions, d.H / d.H.sum(axis=0), rtol=1e-12, atol=0):
        raise ValueError("fractions disagree with exposures")
    if not count:
        if any(k in d for k in ("frequencies", "exposure_intervals", "fraction_intervals")):
            raise ValueError("unexpected bootstrap evidence without draws")
        return
    _array("frequencies", d.frequencies, shape, probability=True)
    # Each positive indicator contributes exactly one draw. This also
    # checks summary-only results, where the indicators are unavailable.
    hits = np.rint(d.frequencies * count)
    if not np.array_equal(d.frequencies, hits / count):
        raise ValueError("frequencies disagree with completed draw count")
    _array("exposure intervals", d.exposure_intervals, (2, *shape), bounds=True)
    _array("fraction intervals", d.fraction_intervals, (2, *shape), probability=True, bounds=True)
    excluded = [i for i, key in enumerate(d.references) if key not in d.offered]
    if (d.frequencies[excluded].any() or d.exposure_intervals[:, excluded].any()
            or d.fraction_intervals[:, excluded].any()):
        raise ValueError("bootstrap evidence includes excluded references")


def _validate_evidence(d):
    if d.completed is not True:
        raise ValueError("incomplete Libretto evidence")
    if d.operation == "calibrate":
        _validate_calibration(d)
    elif d.operation == "calibrate_cohort":
        _validate_cohort(d)
    elif d.operation == "match":
        _validate_match(d)
    elif d.operation in ("fit", "refit"):
        if d.operation == "fit" and d.units != "input":
            raise ValueError("invalid basic fit units")
        if d.panel != d.offered:
            raise ValueError("offered panel differs from fitted panel")
        _array("H", d.H, (len(d.references), len(d.targets)))
        _validate_fits(d, d.H)
        if d.operation == "refit":
            _refit_evidence(d)
    else:
        raise ValueError("unsupported Libretto operation")


def read_evidence(d):
    if d.operation == "calibrate_cohort":
        parts = dict(d)
        cohort = parts.pop("observed", None)
        for name in ("initial", "cleaned"):
            part = d[name]
            if part is None and name == "cleaned":
                continue
            if isinstance(part.observed, str):
                if cohort is None or part.observed not in (name, "cohort"):
                    raise ValueError("invalid observed pass reference")
                observation = cohort if part.observed == "cohort" else Record(cohort[name], history=part.history)
                parts[name] = Record(part, observed=observation)
        d = Record(parts)
    _validate_evidence(d)
    return d


def _assignments(a, z, fractions, positive):
    if not np.allclose(a.sum(axis=-1), 1, rtol=1e-12, atol=0):
        raise ValueError("assignment probabilities do not sum to one")
    if np.any(a.any(axis=1) & ~positive):
        raise ValueError("assignments include references with zero exposure")
    zero = z == 0
    if zero.any() and not np.array_equal(a[zero], np.broadcast_to(fractions[:, None, :], a.shape)[zero]):
        raise ValueError("zero-intensity assignments disagree with fractions")


def _draws(raw, d, excluded):
    n, count, f, j = len(d.targets), d.completed_draws, len(d.channels), len(d.references)
    prefix = (n, count)
    _array("counts", raw.counts, (*prefix, f), np.int64)
    _array("exposures", raw.exposures, (*prefix, j))
    _array("fractions", raw.fractions, (*prefix, j), probability=True)
    _array("reconstruction", raw.reconstruction, (*prefix, f))
    _array("residuals", raw.residuals, (*prefix, f), signed=True)
    _array("assignments", raw.assignments, (*prefix, f, j), probability=True)
    _array("positive", raw.positive, (*prefix, j), bool)
    _array("cosines", raw.cosines, prefix, probability=True)
    for k, burden in enumerate(d.burdens):
        if not np.array_equal(d.frequencies[:, k], raw.positive[k].mean(axis=0)):
            raise ValueError("frequencies disagree with retained indicators")
        step = max(1, 65536 // (f * j))
        for start in range(0, count, step):
            block = k, slice(start, start + step)
            x, z, h = raw.counts[block], raw.reconstruction[block], raw.exposures[block]
            # Use exact sums if a malformed draw could wrap an int64 reduction.
            if x.max() > np.iinfo(np.int64).max // f:
                valid = all(sum(map(int, row)) == burden for row in x)
            else:
                valid = np.all(x.sum(axis=1) == burden)
            if not valid:
                raise ValueError("retained counts disagree with specimen burden")
            if not np.array_equal(x - z, raw.residuals[block]):
                raise ValueError("retained residuals disagree with counts and reconstruction")
            if not np.array_equal(h > 0, raw.positive[block]):
                raise ValueError("retained positive indicators disagree with exposures")
            if excluded and h[:, excluded].any():
                raise ValueError("retained exposures include excluded references")
            total = h.sum(axis=1, keepdims=True)
            if np.any(total <= 0) or not np.allclose(raw.fractions[block], h / total, rtol=1e-12, atol=0):
                raise ValueError("retained fractions disagree with exposures")
            _assignments(raw.assignments[block], z, raw.fractions[block], raw.positive[block])


def _fit_arrays(r):
    """Validate the complete numerical payload at publication and restore."""
    d = r.diagnostics
    f, n, j = len(d.channels), len(d.targets), len(d.references)
    _array("reconstruction", r.reconstruction, (f, n))
    _array("residuals", r.residuals, (f, n), signed=True)
    for fit, z in zip(d.fits, r.reconstruction.T, strict=True):
        if not isclose(fsum(map(float, z)), fit.fitted_total, rel_tol=1e-12):
            raise ValueError(f"reconstruction total differs for {fit.target!r}")
    if d.operation != "refit":
        return
    excluded = [i for i, key in enumerate(d.references) if key not in d.offered]
    _array("assignments", r.assignments, (n, f, j), probability=True)
    _assignments(r.assignments, r.reconstruction.T, d.fractions.T, d.positive.T)
    b = r.bootstrap
    if not d.completed_draws:
        if b is not None:
            raise ValueError("unexpected bootstrap without draws")
        return
    if (b is None or type(b.count) is not int or b.count != d.completed_draws
            or b.level != d.level or type(b.seed) is not int or b.seed != d.seed):
        raise ValueError("bootstrap count, level or seed disagrees with diagnostics")
    _same("frequencies", b.frequencies, d.frequencies)
    intervals = b.intervals
    _same("exposure intervals", intervals.exposures, d.exposure_intervals)
    _same("fraction intervals", intervals.fractions, d.fraction_intervals)
    _, inner, _ = _ranks(b.count, b.level)
    _array("count intervals", intervals.counts, (2, f, n),
           np.int64 if inner is None else np.float64, bounds=True)
    _array("reconstruction intervals", intervals.reconstruction, (2, f, n), bounds=True)
    _array("residual intervals", intervals.residuals, (2, f, n), signed=True, bounds=True)
    _array("assignment intervals", intervals.assignments, (2, n, f, j), probability=True, bounds=True)
    if excluded and intervals.assignments.any(axis=(0, 1, 2))[excluded].any():
        raise ValueError("assignment intervals include excluded references")
    if (b.draws is not None) != d.retain_draws:
        raise ValueError("retained draws disagree with requested retention")
    if d.retain_draws:
        _draws(b.draws, d, excluded)


def _fit_payload(r):
    d = r.diagnostics
    if d.operation == "match":
        _validate_match_summary(r)
    else:
        for key in _FIT_FIELDS:
            if type(r[key]) is not type(d[key]) or r[key] != d[key]:
                raise ValueError(f"{key} disagrees with diagnostics")
        _same("H", r.H, d.H)
        if d.operation == "refit":
            _same("positive", r.positive, d.positive)
            _same("fractions", r.fractions, d.fractions)
            if r.burdens != d.burdens:
                raise ValueError("burdens disagree with diagnostics")
    _fit_arrays(r)
    state = dict(reconstruction=r.reconstruction, residuals=r.residuals)
    if r.operation == "refit":
        state["assignments"] = r.assignments
        if r.bootstrap:
            state["draws"] = r.bootstrap.draws
            state["intervals"] = {k: v for k, v in r.bootstrap.intervals.items()
                                  if k not in ("exposures", "fractions")}
    return state


def _calibration_payload(r, expected):
    _validate_calibration_summary(r, expected)
    return dict(match=_fit_payload(r.match))


def payload(r):
    d = r.diagnostics
    _validate_evidence(d)
    if d.operation == "calibrate_cohort":
        if (r.removed_panels != d.removed_panels or r.warnings != d.warnings
                or (r.cleaned is None) != (d.cleaned is None)):
            raise ValueError("calibration passes or recipient panels disagree with cohort evidence")
        final = r.cleaned or r.initial
        if r.final is not final:
            _validate_calibration_summary(r.final, d.cleaned or d.initial)
            _validate_match_summary(r.final.match)
            for key in ("reconstruction", "residuals"):
                _same(key, r.final.match[key], final.match[key])
        return dict(initial=_calibration_payload(r.initial, d.initial),
                    cleaned=_calibration_payload(r.cleaned, d.cleaned) if r.cleaned else None)
    if d.operation == "calibrate":
        return _calibration_payload(r, d)
    return _fit_payload(r)


def restore(state, d):
    if d.operation == "calibrate_cohort":
        if (state.cleaned is None) != (d.cleaned is None):
            raise ValueError("calibration results disagree with recorded passes")
        initial = restore(state.initial, d.initial)
        cleaned = restore(state.cleaned, d.cleaned) if d.cleaned else None
        return Record(operation=d.operation, initial=initial, cleaned=cleaned, final=cleaned or initial,
                      removed_panels=d.removed_panels, warnings=d.warnings, diagnostics=d)
    if d.operation == "calibrate":
        return Record({k: d[k] for k in _CALIBRATION_FIELDS},
                      match=restore(state.match, d.match), diagnostics=d)

    fields = _MATCH_FIELDS if d.operation == "match" else _FIT_FIELDS
    result = {k: d[k] for k in fields}
    result.update(diagnostics=d, reconstruction=state.reconstruction, residuals=state.residuals)
    if d.operation == "match":
        result.update(B=d.B)
    else:
        result.update(H=d.H)
    if d.operation == "refit":
        bootstrap = None
        if d.completed_draws:
            intervals = Record(state.intervals, exposures=d.exposure_intervals,
                               fractions=d.fraction_intervals)
            bootstrap = Record(count=d.completed_draws, level=d.level, seed=d.seed,
                               frequencies=d.frequencies, intervals=intervals, draws=state.draws)
        elif "draws" in state or "intervals" in state:
            raise ValueError("unexpected bootstrap without draws")
        result.update(fractions=d.fractions, positive=d.positive, burdens=d.burdens,
                      assignments=state.assignments, bootstrap=bootstrap)
    r = Record(result)
    _fit_arrays(r)
    return r
