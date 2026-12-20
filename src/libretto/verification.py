"""Validate recorded decisions, matrix identities and discovery results."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import math

import numpy as np
from numpy.typing import ArrayLike

from .data import Matrix, Record, burdens, fingerprint, has_mask, labels, matrix, validate_seed
from . import provenance
from .discovery import REPLICATE_FIELDS
from ._kl import _GAP
from .screening import (_component, _proposals, _removals, _trace, screen_parameters,
                        survivor_offsets)
from .selection import retain, select_rank, stability
from .settings import (CONVENTIONS, bootstrap_trials, draw_declarations, methods, penalty_value, positive_int,
                       rank_grid, validate_settings)


@contextmanager
def _at(location):
    """Attach the enclosing pass, rank or replicate to a failed evidence check."""
    try:
        yield
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"{location}: {exc}") from exc


def _require(condition, reason):
    if not condition:
        raise ValueError(f"invalid discovery evidence: {reason}")


def _identity(m, digest, name):
    _require(fingerprint(m) == digest, f"{name} values or ordered axes differ")


def _check_components(components, rank):
    labels(components, positive_int(rank, "rank"), "component")
    _require(components == tuple(range(rank)), "component identities")


def _vector(values, n, name, low=0., high=math.inf):
    _require(not has_mask(values), f"masked {name}")
    v = np.asarray(values)
    _require(v.shape == (n,) and v.dtype.kind in "iuf" and np.isfinite(v).all()
             and (v >= low).all() and (v <= high).all(), f"invalid {name}")
    return v


def _check_errors(samples, total, n, name="reconstruction"):
    errors = _vector(samples, n, f"{name} errors")
    # The compiled reduction may use a different addition order. For n
    # nonnegative terms each sum incurs at most n binary64 rounding steps.
    # This bound is only for consistency. Retention uses the recorded total.
    _require(type(total) in (int, float) and 0 <= total < math.inf
             and math.isclose(total, math.fsum(map(float, errors)), rel_tol=n*math.ulp(1.)),
             f"inconsistent total {name} error")


def _check_fit_errors(fit, settings, *, pooled=False):
    _require(type(fit.converged) is bool and type(fit.iterations) is int
             and 0 <= fit.iterations <= settings.max_iter, "invalid replicate iterations or convergence")
    _require(type(fit.internal_error) in (int, float) and 0 <= fit.internal_error < math.inf,
             "invalid internal error")
    _require(type(fit.total_error) in (int, float) and 0 <= fit.total_error < math.inf,
             "invalid total error")
    if pooled:
        _require(fit.converged and fit.iterations == 0, "invalid pooled rank one fit")
    elif fit.converged:
        _require(settings.tolerance > 0 and fit.iterations >= max(settings.min_iter, 1)
                 and fit.iterations % settings.check_interval == 0, "invalid stopping iteration")
    else:
        _require(fit.iterations == settings.max_iter, "incomplete replicate")


def _check_screen(source, H):
    screen, d = source.screen, source.initial
    if screen is None:
        _require(not source.history.has_cleaned and "initial_rank" not in source.history,
                 "unexpected screen history")
        return
    _require("initial_rank" in source.history, "missing screen history")
    _require(screen.producer == source.producer
             and screen.specimens == d.specimens and screen.positions == d.positions
             and screen.X_id == d.X_id and screen.H_id == d.H_id, "screen inputs")
    _require(all(type(item.component) is int for item in screen.evidence)
             and tuple(item.component for item in screen.evidence) == d.components, "screen components")
    _check_screen_trace(screen, H, d.burdens)
    removed, outcome = _removals(screen.proposed, len(d.specimens))
    _require(screen.removed == source.history.removed == removed and screen.outcome == outcome,
             "screen removals")


def _check_screen_trace(screen, H=None, totals=None):
    """Replay the decisions from the recorded Ginis, or recompute them from H."""
    _require(screen.completed is True and screen.operation == "screen", "incomplete screen")
    _check_methods(screen)
    n = len(screen.specimens)
    params = screen_parameters(n)
    _require(type(screen.limit) is int and all(screen[k] == v for k, v in params.items()),
             "screen thresholds or reduction")
    positions = set(screen.positions)
    for item in screen.evidence:
        tested = {t.position for t in item.tests}
        _require(len(tested) == len(item.tests) and tested <= positions
                 and all(type(p) is int for p in tested), "screen positions")
        _require(all(type(t.accepted) is bool for t in item.tests), "screen decisions")
        if H is not None:
            expected = _component(H[item.component], totals, screen.positions, screen.limit,
                                  item.component)
        else:
            # Equal ratios can cancel to slightly below zero in the sequential sum.
            # Allow its rounding error in the domain check only. The gate stays strict.
            lower = -n * math.ulp(1.)
            for gini in (item.initial_gini, *(t.gini for t in item.tests)):
                _require(gini is None or (type(gini) in (int, float) and lower <= gini <= 1),
                         "screen Gini")
            candidates = ((t.position, t.gini) for t in item.tests)
            expected = _trace(item.component, item.initial_gini, candidates, screen.limit)
        _require(item == expected, f"screen decisions for component {item.component}")
    proposed = _proposals(screen.evidence, screen.positions, screen.specimens)
    _require(screen.proposed == proposed, "screen proposals")


def _check_history(history):
    names, positions = history.original_specimens, history.original_positions
    labels(names, len(names), "original specimen")
    _require(len(positions) == len(names) > 0 and all(type(p) is int and p >= 0 for p in positions)
             and all(a < b for a, b in zip(positions, positions[1:])), "original specimen positions")
    _require(isinstance(history.experiment_id, str) and history.experiment_id, "experiment identifier")
    excluded = tuple(r.position for r in history.removed)
    _require(history.has_cleaned is bool(excluded), "screening history")
    if not excluded:
        return
    _require(len(names) - len(excluded) >= 2, "too few cleaned specimens")
    _require(tuple(sorted(set(excluded))) == excluded, "duplicate or out-of-order removals")
    _check_components(history.initial_components, history.initial_rank)
    by_position = dict(zip(positions, names))
    for r in history.removed:
        labels((r.specimen,), 1, "removed specimen")
        labels(r.components, len(r.components), "flagging component")
        _require(type(r.position) is int and by_position.get(r.position) == r.specimen,
                 "removed specimen")
        _require(r.components and r.components == tuple(i for i in history.initial_components
                                                        if i in r.components), "flagging components")


def _check_panel(panel, references):
    labels(panel, len(panel), "panel")
    _require(panel and panel == tuple(name for name in references if name in panel),
             "empty, unknown or out-of-order panel")


def _check_catalog(d):
    _require(d.completed is True and d.operation in ("match", "refit"), "catalog operation")
    _check_methods(d)
    for axis, named in (("channels", "row_named"), ("references", "reference_named"),
                        ("targets", "target_named")):
        names = d[axis]
        labels(names, len(names), axis)
        _require(names and type(d[named]) is bool, f"invalid {axis}")
    _require(all(isinstance(key, str) and len(key) == 64 for key in (d.catalog_id, d.target_id)),
             "missing catalog or target identity")
    n = len(d.targets)
    if d.positions is not None:
        labels(d.positions, n, "target positions")
        _require(all(type(i) is int and i >= 0 for i in d.positions), "target positions")
    _check_panel(d.panel, d.references)
    penalty_value(d.penalty, "penalty")
    _require(type(d.cleanup) is bool and (not d.cleanup or
             (d.operation == "match" and len(d.channels) == 96 and d.channel_system in (None, "SBS96"))),
             "cleanup convention")
    _require(len(d.totals) == len(d.fits) == n, "catalog target count")
    for total, fit in zip(d.totals, d.fits):
        _require(type(total) in (int, float) and 0 <= total < math.inf, "catalog target mass")
        if total == 0:
            _require(d.operation == "refit" and fit is None, "empty target")
            continue
        _require(0 <= fit.kl <= fit.objective < math.inf and 0 <= fit.gap <= _GAP
                 and (fit.final_kl is None or 0 <= fit.final_kl < math.inf), "KL fit")
        positive_int(fit.visits, "KL visits")
        if fit.removed:
            _require(d.cleanup, "unexpected cleanup")
            _check_panel(fit.removed, d.references)
        else:
            _require(fit.kl == fit.final_kl, "unexpected change in KL")


def _check_weights(result, d):
    _require(result.diagnostics == d and all(result[key] == d[key] for key in d),
             "inconsistent catalog diagnostics")
    matching = d.operation == "match"
    w = result.B if matching else result.fractions
    raw = result.raw_B if matching else w
    nc = len(d.references)
    for a in (w, result.raw_B if matching else result.E):
        _require(isinstance(a, np.ndarray) and a.dtype == np.float64 and not has_mask(a)
                 and a.shape == (nc, len(d.targets)) and np.isfinite(a).all() and (a >= 0).all(),
                 "catalog weights")
    active = tuple(name for name, used in zip(d.references, w.any(axis=1)) if used)
    if matching:
        _require(active == d.panel, "catalog match panel")
    else:
        _require(set(active) <= set(d.panel)
                 and np.array_equal(result.E, w * np.asarray(d.totals, dtype=float)),
                 "catalog exposures")
    for j, fit in enumerate(d.fits):
        if fit is None:
            _require(not w[:, j].any(), "nonzero exposure for empty target")
            continue
        _require(math.isclose(raw[:, j].sum(), 1., rel_tol=1e-12)
                 and fit.objective == fit.kl + d.penalty * np.count_nonzero(raw[:, j]),
                 "inconsistent sparse KL objective or mass")
        if fit.removed:
            removed = [d.references.index(label) for label in fit.removed]
            _require((raw[removed, j] > 0).all() and not w[removed, j].any()
                     and not ((w[:, j] > 0) & (raw[:, j] == 0)).any()
                     and math.isclose(w[:, j].sum(), float(fit.final_kl is not None), rel_tol=1e-12),
                     "inconsistent cleanup")
        elif matching:
            _require(np.array_equal(raw[:, j], w[:, j]), "unexpected cleanup")


def _check_starts(row, settings):
    medoids = row.restart_medoids
    maximum = settings.max_medoids if row.rank > 1 else 0
    _require(bool(medoids) == bool(maximum) and len(set(medoids)) == len(medoids) <= maximum
             and all(type(m) is int and m in row.retained for m in medoids), "restart medoids")
    starts = settings.starts if row.rank > 1 else 0
    for fit in row.replicates:
        with _at(f"replicate {fit.replicate}"):
            count = len(medoids) if fit.replicate in row.retained else 0
            initial, restarts = fit.start_objectives, fit.restart_objectives
            _require(len(initial) == starts and len(restarts) == count and
                     all(type(v) in (int, float) and math.isfinite(v) for v in (*initial, *restarts)),
                     "start or restart objectives")
            source = None
            if restarts and max(restarts) > max(initial):
                source = medoids[restarts.index(max(restarts))]
            _require(type(fit.restart_from) is type(source) and fit.restart_from == source,
                     "restart winner")


def _check_rank(row, settings, n):
    _check_components(row.components, row.rank)
    dimension = positive_int(row.embedding_dimension, "embedding dimension")
    _require(dimension == (settings.embedding_dimension or row.rank), "embedding dimension")
    _require(len(row.replicates) == settings.replicates and len(row.retained) > 0, "replicate evidence")
    _check_errors(row.sample_errors, row.total_error, n)
    expected_fields = set(REPLICATE_FIELDS)
    for index, fit in enumerate(row.replicates):
        with _at(f"replicate {index}"):
            _require(fit.keys() == expected_fields, "unexpected replicate fields")
            _require(type(fit.replicate) is int and fit.replicate == index, "replicate index")
            _check_fit_errors(fit, settings, pooled=row.rank == 1)
            _require(type(fit.screen_error) in (int, float) and 0 <= fit.screen_error < math.inf,
                     "invalid screening error")
            _require(fit.restart_from is not None or fit.screen_error == fit.total_error,
                     "inconsistent screening and total errors")
    evidence = row.filter_evidence
    before = [dict(total_error=fit.screen_error) for fit in row.replicates]
    retained, expected = retain(before, settings)
    _require(type(evidence.applied) is bool and evidence == Record(expected), "filter evidence")
    _require(all(type(i) is int for i in row.retained) and row.retained == tuple(retained),
             "retained replicates")
    _check_starts(row, settings)
    _require(type(row.converged) is type(row.retained_converged) is int
             and row.converged == sum(f.converged for f in row.replicates)
             and row.retained_converged == sum(row.replicates[i].converged for i in retained),
             "invalid convergence counts")

    count = row.rank * len(retained)
    supports = np.asarray(row.supports)
    _require(not has_mask(row.supports) and supports.shape == (row.rank,) and supports.dtype.kind in "iu"
             and (supports == len(retained)).all(), "consensus support")
    indices = [i for group in row.groups for i in group]
    _require(tuple(map(len, row.groups)) == tuple(supports)
             and all(type(i) is int for i in indices) and set(indices) == set(range(count)),
             "consensus group membership")
    _require(all(group[0] == j and all(i // row.rank == r for r, i in enumerate(group))
                 for j, group in enumerate(row.groups)), "consensus alignment")
    scores = _vector(row.silhouettes, row.rank, "silhouettes", -1, 1)
    if row.rank == 1 or len(retained) == 1:
        _require((scores == 1).all(), "conventional silhouettes")
    summary = stability(scores, supports, len(retained)/settings.replicates)
    _require(all(row[k] == v for k, v in summary.items()), "consensus silhouettes or retention")


def _check_methods(d):
    _require(d.producer.package == __package__ and isinstance(d.producer.version, str)
             and d.producer.version.strip(), "unsupported producer")
    _require("solver" not in d.producer and "solver" not in d, "unexpected shared solver")
    _require(d.producer.arithmetic == "binary64", "unsupported arithmetic convention")
    _require(isinstance(d.producer.python, str) and isinstance(d.producer.build, str)
             and isinstance(d.producer.libraries, Mapping), "producer build")
    ranks = ()
    if d.operation in ("analyze", "pass"):
        ranks = (d.initial if d.operation == "analyze" else d).selection.tested_ranks
    screened = d.operation == "analyze" and d.screen is not None
    _require(d.methods == methods(d.operation, ranks, screened=screened), "unsupported method convention")


def _check_controls(d):
    _check_methods(d)
    for key, value in CONVENTIONS.items():
        _require(d[key] == value, f"unsupported {key} convention")
    _require(d.seed_origin in ("explicit", "generated"), "unknown seed origin")
    validate_seed(d.seed)
    positive_int(d.workers, "workers")


def _check_pass(d, history):
    _require(d.operation == "pass" and d.completed is True, "incomplete discovery")
    _require(d.history == history, "conflicting population history")
    _check_controls(d)
    labels(d.channels, len(d.channels), "channel")
    labels(d.specimens, len(d.specimens), "specimen")
    _require(type(d.row_named) is bool and type(d.col_named) is bool, "invalid axis declarations")
    _require(d.pass_name in ("initial", "cleaned"), "unknown pass")
    original = history.original_specimens
    if not d.col_named:
        _require(original == history.original_positions, "original positional identities")
    if d.pass_name == "initial":
        _require(d.X_id == history.initial_id, "original counts identity")
        _require("initial_rank" not in history or
                 (d.rank == history.initial_rank and d.components == history.initial_components),
                 "initial rank history")
        offsets = range(len(original))
    else:
        _require(history.has_cleaned, "cleaned pass without accepted removals")
        offsets = survivor_offsets(history)
    _require(all(type(p) is int for p in d.positions)
             and d.positions == tuple(history.original_positions[i] for i in offsets)
             and d.specimens == tuple(original[i] for i in offsets), "survivor order or positions")
    n = len(d.positions)
    s = validate_settings(d.settings, n, len(d.channels))
    _require(len(d.burdens) == n and all(type(t) in (int, float) and math.isfinite(t) and t >= 0
                                         for t in d.burdens), "invalid burdens")
    _require(max(d.burdens) > 0, "empty population")
    if "initial_rank" in history or s.bootstrap:
        _require(min(d.burdens) > 0, "invalid observed burdens")
    if s.bootstrap:
        bootstrap_trials(d.burdens)
    if history.has_cleaned:
        _require(s.min_rank <= history.initial_rank <= min(s.max_rank, len(original)),
                 "initial rank outside requested grid")
    tested = tuple(rank_grid(s, n))
    _require(set(d.supplied) == {"fits"} and isinstance(d.supplied.fits, tuple),
             "supplied draw declarations")
    draw_declarations(d.supplied.fits, s, tested[-1])
    _require(tuple(item.rank for item in d.ranks) == tested == d.selection.tested_ranks, "tested grid")
    _require(type(d.selection.selected_rank) is type(d.rank) is int and d.rank in tested
             and d.selection.selected_rank == d.rank, "selected rank")
    _require(all(type(k) is int for k in d.selection.tested_ranks), "selection rank indices")
    _check_components(d.components, d.rank)
    _require("match" in d and "refit" in d, "catalog evidence")
    for key in ("match", "refit"):
        item = d[key]
        _check_catalog(item)
        _require(item.operation == key and item.producer == d.producer
                 and item.channels == d.channels and item.row_named == d.row_named
                 and (not d.channel_system or item.channel_system == d.channel_system),
                 "catalog provenance")
    m, f = d.match, d.refit
    _require(m.catalog_id == f.catalog_id and m.references == f.references
             and m.reference_named == f.reference_named and m.channel_system == f.channel_system
             and m.panel == f.panel == d.ranks[d.rank - s.min_rank].panel,
             f"rank {d.rank}: inconsistent catalog or selected panel")
    _require(m.target_id == d.W_id and m.targets == d.components and not m.target_named
             and m.penalty == s.match_penalty and m.cleanup is s.match_cleanup,
             "matching inputs")
    _require(f.target_id == d.X_id and f.targets == d.specimens and f.target_named == d.col_named
             and (f.positions or tuple(range(n))) == d.positions
             and f.totals == d.burdens and f.penalty == s.refit_penalty,
             "refitting inputs")
    panel_losses = {}
    for row in d.ranks:
        with _at(f"rank {row.rank}"):
            _check_rank(row, s, n)
            _check_panel(row.panel, d.match.references)
            loss = _vector(row.refit_objectives, n, "refit objectives")
            for objective, burden in zip(row.refit_objectives, d.burdens, strict=True):
                _require(type(objective) is float and (objective >= s.refit_penalty if burden else objective == 0),
                         "invalid specimen objective")
            previous = panel_losses.setdefault(row.panel, loss)
            _require(previous is loss or np.array_equal(previous, loss),
                     "different refit objectives for identical panel")
    expected = tuple(fit.objective if fit is not None else 0. for fit in f.fits)
    _require(d.ranks[d.rank - s.min_rank].refit_objectives == expected,
             "selected objectives differ from the winning refit")
    decision = select_rank(d.ranks, d.burdens, s.panel_penalty)
    for key, value in Record(decision).items():
        if key != "warnings":
            _require(key in d.selection, f"missing selection decision field {key}")
            _require(type(d.selection[key]) is type(value) and d.selection[key] == value,
                     f"selection decision differs for {key}")
    _require(d.selection.keys() == decision.keys(), "unexpected selection fields")
    _require(all(isinstance(k, str) and len(k) == 64 for k in (d.X_id, d.W_id, d.H_id)),
             "missing matrix identity")


def _passes(source):
    _require(source.completed is True, "run did not complete")
    _check_history(source.history)
    if source.operation == "analyze":
        _check_controls(source)
        _require((source.cleaned is not None) == source.history.has_cleaned, "missing cleaned pass")
        passes = {"initial": source.initial}
        if source.cleaned is not None:
            passes["cleaned"] = source.cleaned
    else:
        passes = {source.pass_name: source}
    for name, d in passes.items():
        with _at(f"{name} pass"):
            if source.operation == "analyze":
                _require(d.pass_name == name, "incorrect pass name")
                for field in ("seed", "settings", "workers", "producer", "seed_origin"):
                    _require(d[field] == source[field], f"inconsistent cohort {field}")
                for field in ("channels", "row_named", "col_named", "channel_system"):
                    _require(d[field] == source.initial[field], f"inconsistent cohort {field}")
            _check_pass(d, source.history)
    if len(passes) == 2:
        _require(source.initial.match.catalog_id == source.cleaned.match.catalog_id,
                 "inconsistent cohort catalog")
        offsets = survivor_offsets(source.history)
        _require(source.cleaned.burdens == tuple(source.initial.burdens[i] for i in offsets),
                 "cleaned pass: inconsistent survivor burdens")
    return passes


def _complete(result, d):
    _require(result.operation == "pass" and result.pass_name == d.pass_name
             and result.diagnostics.completed is True, "pass incomplete")
    # Produced and restored cohorts share the pass record. A separately supplied
    # copy must support its own decisions as well as agree with the cohort.
    if result.diagnostics is not d:
        _check_pass(result.diagnostics, d.history)
    _check_components(result.components, result.rank)
    labels(result.specimens, len(d.specimens), "specimen")
    labels(result.channels, len(d.channels), "channel")
    _require(all(type(p) is int for p in result.positions), "invalid positions")
    validate_seed(result.seed)
    for key in ("rank", "components", "specimens", "channels", "positions", "settings",
                "seed", "selection", "warnings"):
        _require(result[key] == d[key], f"result {key} does not match its pass")
    for key in ("X_id", "W_id", "H_id", "positions", "components", "settings", "seed", "history",
                "selection", "burdens", "pass_name", "channels", "specimens", "producer", "workers",
                "supplied", "seed_origin", "row_named", "col_named", "channel_system"):
        _require(result.diagnostics[key] == d[key], f"inconsistent embedded {key}")
    w = Matrix(result.W, d.channels if d.row_named else None)
    h = Matrix(result.H, cols=d.specimens if d.col_named else None, positions=d.positions)
    _identity(w, d.W_id, "profiles")
    _identity(h, d.H_id, "exposures")
    _require(result.panel == d.match.panel, "selected panel")
    _check_weights(result.match, d.match)
    _check_weights(result.refit, d.refit)
    return w, h


def _populations(x, passes, name):
    """Verify the original counts before any slicing, or only an identified subset."""
    d = passes[name]
    history = d.history
    _require(x.row_named == d.row_named and x.rows == d.channels and x.col_named == d.col_named,
             "counts axis types or channel identities")
    _require(not (d.channel_system and x.channel_system and d.channel_system != x.channel_system),
             "channel system")
    system = d.channel_system or x.channel_system
    populations = {}
    if x.shape[1] == len(history.original_specimens):
        _require(x.cols == history.original_specimens, "original specimen identities")
        _require(x.positions is None or x.positions == history.original_positions, "original positions")
        _identity(x, history.initial_id, "original counts")
        totals = burdens(x)
        if "initial" in passes:
            _require(totals == passes["initial"].burdens, "initial training burdens")
            if (x.channel_system != system or
                    (x.positions is None and history.original_positions != tuple(range(len(x.cols))))):
                x = Matrix(x.values, x.rows if x.row_named else None, x.cols if x.col_named else None,
                           positions=history.original_positions, channel_system=system)
            populations["initial"] = x
        if "cleaned" in passes:
            offsets = survivor_offsets(history)
            cleaned = passes["cleaned"]
            sub = Matrix(x.values[:, offsets], x.rows if x.row_named else None,
                         cleaned.specimens if x.col_named else None, positions=cleaned.positions,
                         channel_system=system)
            _identity(sub, cleaned.X_id, "cleaned training counts")
            _require(tuple(totals[i] for i in offsets) == cleaned.burdens, "cleaned training burdens")
            populations["cleaned"] = sub
        return populations, "full"
    _require(name == "cleaned" and (x.col_named or x.positions is not None),
             "cleaned subset requires original specimen identities or positions")
    _require(x.positions is None or x.positions == d.positions, "cleaned subset positions")
    _require(x.cols == d.specimens, "training specimen identities")
    _identity(x, d.X_id, "training counts")
    _require(burdens(x) == d.burdens, "training burdens")
    if x.channel_system != system or x.positions is None:
        x = Matrix(x.values, x.rows if x.row_named else None, x.cols if x.col_named else None,
                   positions=d.positions, channel_system=system)
    return {"cleaned": x}, "selected"


def _verify(X, analysis, W, diagnostics, H, pass_name, *, cohort):
    if analysis is not None:
        _require(W is None and H is None and diagnostics is None, "conflicting evidence sources")
        source = analysis.diagnostics
    else:
        _require(W is not None and diagnostics is not None, "provide W and diagnostics together")
        source = diagnostics
    _require(isinstance(source, Mapping), "unreadable diagnostics")
    if not isinstance(source, Record):
        source = Record(source)
    if cohort:
        _require(source.operation == "analyze", "expected a complete cohort")
    elif source.history.has_cleaned and pass_name is None:
        raise ValueError("choose pass_name='initial' or 'cleaned' for a two-pass analysis")
    name = "initial" if pass_name is None else pass_name
    passes = _passes(source)
    _require(name in passes, "requested pass is absent")
    populations, scope = _populations(matrix(X), passes, name)
    initial_H = None
    profiles = {}
    if analysis is not None:
        _require(analysis.operation == source.operation and validate_seed(analysis.seed) == source.seed,
                 "analysis operation or seed")
        if source.operation == "analyze":
            _require(analysis.removed == source.history.removed
                     and analysis.proposed == (source.screen.proposed if source.screen else ())
                     and (analysis.cleaned is not None) == source.history.has_cleaned, "cohort removals")
            if analysis.final is not (analysis.cleaned or analysis.initial):
                last = source.cleaned or source.initial
                with _at(f"final {last.pass_name} pass"):
                    _complete(analysis.final, last)
        for key, d in passes.items():
            with _at(f"{key} pass"):
                result = analysis[key] if source.operation == "analyze" else analysis
                w, h = _complete(result, d)
            profiles[key] = w
            if key == "initial":
                initial_H = h.values
    else:
        d = passes[name]
        with _at(f"{name} pass"):
            w = profiles[name] = matrix(W)
            _identity(w, d.W_id, "profiles")
            if H is not None:
                h = matrix(H)
                _require(h.rows == d.components and h.cols == d.specimens
                         and not h.row_named and h.col_named == d.col_named, "exposure axes")
                _require(h.positions is None or h.positions == d.positions, "exposure positions")
                if not d.col_named and name == "cleaned":
                    _require(h.positions is not None, "cleaned exposure positions required")
                _identity(h, d.H_id, "exposures")
                if name == "initial":
                    initial_H = h.values
    if source.operation == "analyze":
        _check_screen(source, initial_H)
    current = provenance()
    observations = {}
    for key in passes if cohort else (name,):
        d, w = passes[key], profiles[key]
        _require(w.shape == (len(d.channels), d.rank) and w.cols == d.components and
                 w.rows == d.channels and w.row_named == d.row_named and not w.col_named,
                 f"{key} pass: profile shape or labels")
        _require(not (d.channel_system and w.channel_system and d.channel_system != w.channel_system),
                 f"{key} pass: profile channel system")
        warnings = []
        if any(d.producer[k] != current[k] for k in ("version", "build", "libraries", "python")):
            warnings.append(Record(kind="version", observed=d.producer, executing=current,
                                   message="Libretto builds differ, numerical results may differ"))
        observations[key] = Record(
            X=populations[key], W=w, pass_name=key, positions=d.positions, rank=d.rank,
            settings=d.settings, seed=d.seed, workers=d.workers, scope=scope,
            warnings=warnings, producer=d.producer, methods=d.methods, history=d.history,
            checked=("X", "W", "H") if analysis is not None or H is not None else ("X", "W"))
    if cohort:
        return Record(initial=observations["initial"], cleaned=observations.get("cleaned"))
    return observations[name]


def verify(X: Matrix | ArrayLike, *, analysis: Record | None = None,
           W: Matrix | ArrayLike | None = None, diagnostics: Record | None = None,
           H: Matrix | ArrayLike | None = None, pass_name: str | None = None) -> Record:
    """Check the recorded decisions and the identities of X, W and any supplied H.

    The returned scope describes specimen coverage. Verification does not
    recompute named attribution, which requires the original catalog.
    """
    try:
        return _verify(X, analysis, W, diagnostics, H, pass_name, cohort=False)
    except (TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"incomplete or unsupported analysis evidence: {exc}") from exc


def verify_analysis(X: Matrix | ArrayLike, *, analysis: Record) -> Record:
    """Validate an analysis and return observations for every completed pass."""
    try:
        return _verify(X, analysis, None, None, None, None, cohort=True)
    except (TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"incomplete or unsupported analysis evidence: {exc}") from exc
