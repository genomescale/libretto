"""Discovery evidence and the numerical fields needed to reproduce result views."""

import math

import numpy as np

from .data import Record, has_mask, labels
from .settings import FIT_DEFAULTS, validate_fit_settings
from .storage import check_array
from .verification import (_at, _check_catalog, _check_components, _check_controls, _check_errors,
                           _check_fit_errors, _check_screen, _check_screen_trace, _check_weights,
                           _complete, _passes, _require)

_FIT_FIELDS = ("operation", "rank", "channels", "specimens", "components", "seed", "warnings",
               "iterations", "converged", "internal_error", "total_error", "sample_errors",
               "embedding_dimension")
_NUMERICAL = ("W", "H", "P", "A", "U", "V", "a", "b", "tau", "row_steps", "row_converged",
              "initial_objective", "last_checked_objective", "internal_sample_errors")
_ISOLATED = (*_NUMERICAL, "replicate")
_DETAILED = (*_NUMERICAL, "rank", "embedding_dimension", "sample_errors")
_POOLED = ("W", "H", "P", "A", "rank", "internal_sample_errors", "sample_errors")


def _catalog_payload(r):
    if r.operation == "match":
        return dict(B=r.B, raw_B=r.raw_B)
    return dict(fractions=r.fractions)


def pack_evidence(d):
    if d["operation"] == "analyze":
        for part in (d["initial"], d["cleaned"]):
            if part is not None:
                if part["history"] != d["history"] or part.pop("settings") != d["settings"]:
                    raise ValueError("inconsistent cohort history or settings")
                part["history"] = "parent"


def _evidence(d):
    """Check only facts available in standalone diagnostics."""
    if d.operation in ("analyze", "pass"):
        _passes(d)
    elif d.operation in ("match", "refit"):
        _check_catalog(d)
    elif d.operation == "fit":
        _check_controls(d)
        _require(d.settings.keys() == FIT_DEFAULTS.keys(), "isolated fit settings")
        validate_fit_settings(dict(d.settings))
        _check_components(d.components, d.rank)
        labels(d.channels, len(d.channels), "channel")
        labels(d.specimens, len(d.specimens), "specimen")
        _require(len(set(d.supplied)) == len(d.supplied) and set(d.supplied) <= {"P", "U", "V"},
                 "isolated fit draws")
        _require(type(d.row_named) is type(d.col_named) is bool, "axis declarations")
        if d.positions is not None:
            labels(d.positions, len(d.specimens), "specimen positions")
            _require(all(type(i) is int and i >= 0 for i in d.positions), "specimen positions")
        _require(d.row_named or d.channels == tuple(range(len(d.channels))), "channel positions")
        _require(d.col_named or d.specimens == (d.positions or tuple(range(len(d.specimens)))),
                 "specimen positions")
        _require(type(d.embedding_dimension) is int
                 and d.embedding_dimension == (d.settings.embedding_dimension or d.rank),
                 "fit embedding dimension")
        _check_fit_errors(d, d.settings)
        _check_errors(d.sample_errors, d.total_error, len(d.specimens))
    elif d.operation == "screen":
        n = len(d.specimens)
        _require(n and d.evidence and d.removed == (), "standalone screen inputs or removals")
        labels(d.specimens, n, "screen specimen")
        labels(d.positions, n, "screen position")
        _require(all(type(i) is int and i >= 0 for i in d.positions), "screen positions")
        labels(tuple(item.component for item in d.evidence), len(d.evidence), "screen component")
        _check_screen_trace(d)
    else:
        raise ValueError("unsupported Libretto operation")


def read_evidence(d):
    if d.operation == "analyze":
        if (d.cleaned is not None) != d.history.has_cleaned:
            raise ValueError("missing cohort pass")
        passes = {}
        for name in ("initial", "cleaned"):
            part = d[name]
            if part is not None:
                if "settings" in part:
                    raise ValueError(f"{name} pass repeats cohort settings")
                if part.history != "parent":
                    raise ValueError(f"{name} pass must reference cohort history")
                passes[name] = Record(part, settings=d.settings, history=d.history)
        d = Record(d, **passes)
    _evidence(d)
    if d.operation == "analyze":
        _check_screen(d, None)
    return d


def _array(row, name, shape, dtype=np.float64, *, nonnegative=False):
    a = row[name]
    with _at(name):
        check_array(a, shape, dtype)
        if has_mask(a) or not np.isfinite(a).all() or (nonnegative and (a < 0).any()):
            raise ValueError("invalid numerical values")
    return a


def _projection(row, channels, rank, specimens):
    w = _array(row, "W", (channels, rank), nonnegative=True)
    _array(row, "H", (rank, specimens), nonnegative=True)
    # Account for rounding the producer's column sums, division and resummation.
    if not np.allclose(w.sum(axis=0), 1., atol=0., rtol=2*channels*math.ulp(1.)):
        raise ValueError("W profiles are not normalized")


def _fit(row, evidence, channels, rank, specimens, dim):
    _projection(row, channels, rank, specimens)
    p = _array(row, "P", (channels, rank), nonnegative=True)
    totals = p.sum(axis=0)
    if not (totals > 0).all() or not np.array_equal(row.W, p / totals):
        raise ValueError("W differs from normalized P")
    _array(row, "A", (rank, specimens), nonnegative=True)
    _array(row, "internal_sample_errors", (specimens,), nonnegative=True)
    _check_errors(row.internal_sample_errors, evidence.internal_error, specimens, "internal")
    if evidence.iterations == 0:
        return
    _array(row, "U", (rank, dim))
    _array(row, "V", (specimens, dim))
    _array(row, "a", (rank,))
    _array(row, "b", (specimens,))
    _array(row, "row_steps", (rank+specimens,), np.int64, nonnegative=True)
    _array(row, "row_converged", (rank+specimens,), np.bool_)
    _require(0 < row.tau < math.inf and math.isfinite(row.initial_objective)
             and math.isfinite(row.last_checked_objective), "fit variance or objective")


def _rank(row, evidence, d, detail):
    channels, n, rank = len(d.channels), len(d.specimens), evidence.rank
    _projection(row, channels, rank, n)
    _array(evidence, "supports", (rank,), int)
    _array(evidence, "sample_errors", (n,))
    _require(("fits" in row) == detail, "inconsistent detail across ranks")
    if not detail:
        return
    _require(len(row.fits) == len(evidence.replicates), "detailed fit count")
    for fit, recorded in zip(row.fits, evidence.replicates, strict=True):
        with _at(f"replicate {recorded.replicate}"):
            _require(type(fit.rank) is int and fit.rank == rank, "detailed fit rank")
            _array(fit, "sample_errors", (n,))
            _check_errors(fit.sample_errors, recorded.total_error, n)
            if recorded.iterations:
                _require(type(fit.embedding_dimension) is int
                         and fit.embedding_dimension == evidence.embedding_dimension,
                         "detailed fit embedding dimension")
                _require(fit.last_checked_objective == max((*recorded.start_objectives,
                                                            *recorded.restart_objectives)),
                         "winning objective")
            _fit(fit, recorded, channels, rank, n, evidence.embedding_dimension)


def _same(record, evidence, fields):
    """Check fields that will be represented only once in a bundle."""
    for name in fields:
        a, b = record[name], evidence[name]
        if a is b:
            continue
        if isinstance(b, np.ndarray):
            equal = (isinstance(a, np.ndarray) and a.dtype == b.dtype and not has_mask(a)
                     and np.array_equal(a, b))
        else:
            equal = type(a) is type(b) and a == b
        _require(equal, f"conflicting {name}")


def _fields(record, fields):
    difference = record.keys() ^ fields
    if difference:
        raise ValueError(f"unexpected or missing numerical fields: {sorted(difference)}")


def _pass_payload(r, d, detail):
    _complete(r, d)
    _require(len(r.ranks) == len(d.ranks), "rank count")
    selected = r.ranks[d.rank - d.settings.min_rank]
    _same(r, selected, selected.keys() - {"warnings", "fits", "replicates"})
    _require(("fits" in r) == detail, "selected rank detail")
    for key in ("replicates", "fits") if detail else ("replicates",):
        for public, chosen in zip(r[key], selected[key], strict=True):
            if public is not chosen:
                _same(public, chosen, chosen)
    rows = []
    for rank, recorded in zip(r.ranks, d.ranks, strict=True):
        with _at(f"rank {recorded.rank}"):
            _rank(rank, recorded, d, detail)
            _same(rank, recorded, recorded.keys() - {"replicates"})
            for public, item in zip(rank.replicates, recorded.replicates, strict=True):
                _same(public, item, item)
            row = dict(W=rank.W, H=rank.H)
            if detail:
                row["fits"] = []
                for fit, item in zip(rank.fits, recorded.replicates, strict=True):
                    with _at(f"replicate {item.replicate}"):
                        _same(fit, item, item)
                        fields = _DETAILED if item.iterations else _POOLED
                        row["fits"].append({k: fit[k] for k in fields})
            rows.append(row)
    return dict(ranks=rows, match=_catalog_payload(r.match), refit=_catalog_payload(r.refit))


def payload(r):
    d = r.diagnostics
    _evidence(d)
    if d.operation in ("match", "refit"):
        _check_weights(r, d)
        return _catalog_payload(r)
    if r.operation == "analyze":
        _require((r.cleaned is None) == (d.cleaned is None), "inconsistent cleaned pass")
        _require(r.removed == d.history.removed and r.proposed == (d.screen.proposed if d.screen else ()),
                 "cohort removals or proposals")
        _same(r, d, ("seed", "warnings"))
        final = r.cleaned or r.initial
        if r.final is not final:
            _complete(r.final, d.cleaned or d.initial)
        detail = "fits" in r.initial
        with _at("initial pass"):
            initial = _pass_payload(r.initial, d.initial, detail)
            _check_screen(d, r.initial.H)
        with _at("cleaned pass"):
            cleaned = _pass_payload(r.cleaned, d.cleaned, detail) if r.cleaned else None
        return dict(initial=initial, cleaned=cleaned)
    if r.operation == "pass":
        with _at(f"{d.pass_name} pass"):
            return _pass_payload(r, d, "fits" in r)
    if r.operation == "fit":
        _same(r, d, _FIT_FIELDS)
        _check_components(r.components, r.rank)
        labels(r.channels, len(d.channels), "channel")
        labels(r.specimens, len(d.specimens), "specimen")
        _require(type(r.replicate) is int and r.replicate == 0, "isolated replicate index")
        _fit(r, d, len(d.channels), d.rank, len(d.specimens), d.embedding_dimension)
        return {k: r[k] for k in _ISOLATED}
    _same(r, d, ("specimens", "proposed", "removed"))
    _require(r.components == tuple(item.component for item in d.evidence), "screen components")
    return dict(warnings=r.warnings)


def _restore_pass(state, d, detail):
    _fields(state, {"ranks", "match", "refit"})
    _require(len(state.ranks) == len(d.ranks), "rank count")
    ranks = []
    for row, evidence in zip(state.ranks, d.ranks, strict=True):
        with _at(f"rank {evidence.rank}"):
            _fields(row, {"W", "H", "fits"} if detail else {"W", "H"})
            _rank(row, evidence, d, detail)
            extra = dict(W=row.W, H=row.H)
            if detail:
                extra["fits"] = []
                for fit, replicate in zip(row.fits, evidence.replicates, strict=True):
                    _fields(fit, _DETAILED if replicate.iterations else _POOLED)
                    extra["fits"].append(Record(fit, **replicate))
            ranks.append(Record(evidence, **extra))
    result = Record(ranks[d.rank - d.settings.min_rank], operation=d.operation, ranks=ranks,
                    channels=d.channels, specimens=d.specimens, seed=d.seed, positions=d.positions,
                    pass_name=d.pass_name, selection=d.selection, warnings=d.warnings,
                    diagnostics=d, settings=d.settings, match=_restore_catalog(state.match, d.match),
                    refit=_restore_catalog(state.refit, d.refit))
    _complete(result, d)
    return result


def _restore_catalog(state, d):
    if d.operation == "match":
        _fields(state, {"B", "raw_B"})
        return Record(d, diagnostics=d, **state)
    _fields(state, {"fractions"})
    w = _array(state, "fractions", (len(d.references), len(d.targets)), nonnegative=True)
    return Record(d, diagnostics=d, fractions=w, E=w * np.asarray(d.totals, dtype=float))


def restore(state, d):
    if d.operation in ("match", "refit"):
        result = _restore_catalog(state, d)
        _check_weights(result, d)
        return result
    if d.operation == "analyze":
        _fields(state, {"initial", "cleaned"})
        if (state.cleaned is None) != (d.cleaned is None):
            raise ValueError("cohort results disagree with recorded passes")
        with _at("initial pass"):
            detail = "fits" in state.initial.ranks[0]
            initial = _restore_pass(state.initial, d.initial, detail)
        with _at("cleaned pass"):
            cleaned = _restore_pass(state.cleaned, d.cleaned, detail) if d.cleaned else None
        _check_screen(d, initial.H)
        return Record(operation="analyze", initial=initial, cleaned=cleaned, final=cleaned or initial,
                      proposed=(d.screen.proposed if d.screen else ()), removed=d.history.removed, seed=d.seed,
                      warnings=d.warnings, diagnostics=d)
    if d.operation == "pass":
        with _at(f"{d.pass_name} pass"):
            return _restore_pass(state, d, "fits" in state.ranks[0])
    if d.operation == "screen":
        _fields(state, {"warnings"})
        return Record(operation="screen", proposed=d.proposed, removed=d.removed, diagnostics=d,
                      specimens=d.specimens, components=tuple(item.component for item in d.evidence),
                      warnings=state.warnings)
    _require(type(state.replicate) is int and state.replicate == 0, "isolated replicate index")
    _fields(state, _ISOLATED)
    _fit(state, d, len(d.channels), d.rank, len(d.specimens), d.embedding_dimension)
    return Record(state, diagnostics=d, **{key: d[key] for key in _FIT_FIELDS})
