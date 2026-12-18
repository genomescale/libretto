"""Decisions shared by calibration, pass combination and stored results.

Only recorded evidence is needed here. Reuse the cutoff selection rules
without a rediscovery or another statistical test.
"""

from collections.abc import Mapping, Set
from math import isfinite
from numbers import Real

import numpy as np

from intermezzo.data import Record, labels, validate_seed

from . import fitting


_SIGNIFICANCE = 0.05
_CALIBRATION_FIELDS = ("operation mode grid seed workers rank pass_name positions specimens "
                       "channels components references cleanup connections channel_system "
                       "matching refitting matching_cutoff refit_cutoff panel positive_trainers "
                       "active_panel warnings").split()


def _grid(values):
    if isinstance(values, (str, bytes, Set, Mapping)):
        raise ValueError("grid must be an ordered sequence of cutoffs")
    try:
        raw = tuple(values)
        if any(not isinstance(x, Real) or isinstance(x, bool) for x in raw):
            raise ValueError("grid cutoffs must be real numbers")
        grid = tuple(float(x) for x in raw)
    except (TypeError, OverflowError) as exc:
        raise ValueError("grid must be a sequence of finite real numbers") from exc
    if not grid or any(x < 0 or not np.isfinite(x) for x in grid):
        raise ValueError("grid must contain finite nonnegative cutoffs")
    if any(a >= b for a, b in zip(grid, grid[1:])):
        raise ValueError("grid cutoffs must be strictly increasing")
    return grid


def _fixed_settings(settings, rank):
    fixed = dict(settings, min_rank=rank, max_rank=rank)
    if isinstance(fixed["gap_distance"], Mapping):
        fixed["gap_distance"] = "cosine"
    return fixed


def _reference(trials):
    """Position in the evaluated sequence, which omits matching duplicates."""
    return min(range(len(trials)), key=lambda i: trials[i]["distance"])


def _winner_index(trials):
    eligible = (i for i, t in enumerate(trials) if t["decision"] in ("reference", "accepted"))
    # Grid order is strictly increasing, including when some trials were skipped.
    return min(eligible, key=lambda i: (trials[i]["complexity"], -i))


def _unit_interval(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _decision(trial, reference):
    if trial.index == reference:
        if any(key in trial for key in ("p", "tail_p", "tail_cutoff")):
            raise ValueError("unexpected comparison for the reference")
        return "reference"
    if not _unit_interval(trial.p):
        raise ValueError("invalid full comparison probability")
    if trial.p <= _SIGNIFICANCE:
        if "tail_p" in trial or "tail_cutoff" in trial:
            raise ValueError("unexpected tail evidence after full rejection")
        return "rejected_full"
    if (not _unit_interval(trial.tail_p) or type(trial.tail_cutoff) not in (int, float)
            or not isfinite(trial.tail_cutoff) or trial.tail_cutoff < 0):
        raise ValueError("invalid tail comparison")
    return "accepted" if trial.tail_p > _SIGNIFICANCE else "rejected_tail"


def _check_simulation(t, rank, replicates):
    validate_seed(t.child_seed)
    lo, hi = t.fitted_burden_range
    if (not 0.5 < lo <= hi < 2**63 or not _unit_interval(t.distance)
            or type(t.complexity) is not int or not 1 <= t.complexity <= len(t.panel)
            or any(type(k) is not int for k in t.alignment)
            or sorted(t.alignment) != list(range(rank))):
        raise ValueError(f"invalid fitted burdens, complexity or alignment at trial {t.index}")
    if (type(t.converged) is not int or type(t.retained_converged) is not int
            or not 0 <= t.retained_converged <= t.converged <= replicates
            or not t.retained or len(set(t.retained)) != len(t.retained)
            or t.retained_converged > len(t.retained)
            or any(type(k) is not int or not 0 <= k < replicates for k in t.retained)):
        raise ValueError(f"invalid rediscovery evidence at trial {t.index}")


def _validate_search(d, history, *, matching):
    """Check the recorded experiment in order, using its observed probabilities."""
    if (len(history.trials) != len(d.grid) or type(history.reference) is not int
            or type(history.winner) is not int):
        raise ValueError("invalid search length, reference or winner")
    evaluated = []
    representatives = {}
    catalog = set(d.references)
    for i, t in enumerate(history.trials):
        if (type(t.index) is not int or t.index != i
                or t.matching_cutoff != (d.grid[i] if matching else d.matching_cutoff)
                or t.refit_cutoff != (d.grid[0] if matching else d.grid[i])
                or type(t.matching_cutoff) is bool or type(t.refit_cutoff) is bool):
            raise ValueError(f"invalid trial index or cutoff pair at {i}")
        members = None
        if "panel" in t:
            members = frozenset(labels(t.panel, len(t.panel), "trial panel"))
        if t.decision == "duplicate":
            # A link alone establishes a prior evaluated representative.
            # It cannot independently establish the absent panel's set.
            if (not matching or type(t.representative) is not int
                    or t.representative not in representatives.values()
                    or (members is not None and representatives.get(members) != t.representative)
                    or any(key in t for key in ("child_seed", "fitted_burden_range", "complexity",
                                                "distance", "alignment", "p", "tail_p", "tail_cutoff",
                                                "converged", "retained_converged", "retained"))):
                raise ValueError(f"invalid duplicate trial {i}")
            continue
        if (not members or "representative" in t or not members.issubset(catalog)
                or (not matching and t.panel != d.panel) or (matching and members in representatives)):
            raise ValueError(f"invalid evaluated panel at trial {i}")
        if matching:
            representatives[members] = i
        _check_simulation(t, d.rank, d.fixed_settings.replicates)
        evaluated.append(t)

    if not evaluated or history.reference != evaluated[_reference(evaluated)].index:
        raise ValueError("invalid distance reference")
    for t in evaluated:
        if t.decision != _decision(t, history.reference):
            raise ValueError(f"invalid decision at trial {t.index}")
    winner = evaluated[_winner_index(evaluated)]
    if (history.winner != winner.index or winner.panel != d.panel
            or winner.matching_cutoff != d.matching_cutoff
            or (not matching and winner.refit_cutoff != d.refit_cutoff)):
        raise ValueError("inconsistent winning trial, cutoff or panel")
    return winner


def _check_match_copy(match, expected):
    if match is not expected and (match.keys() != expected.keys()
            or any(match[k] != expected[k] for k in match if k != "B")
            or np.ma.is_masked(match.B) or not np.array_equal(match.B, expected.B)):
        raise ValueError("inconsistent embedded matching evidence")


def _validate_calibration_summary(r, expected=None):
    """Compare public fields to their evidence before combining or publishing."""
    d = r.diagnostics
    for k in _CALIBRATION_FIELDS:
        if type(r[k]) is not type(d[k]) or r[k] != d[k]:
            raise ValueError(f"inconsistent calibration summary field {k}")
    # Separately supplied copies can compare equal even with boolean indices.
    for key in ("matching", "refitting"):
        if r[key] is not d[key]:
            _validate_search(d, r[key], matching=key == "matching")
    if r.positive_trainers is not None and any(type(n) is not int for n in r.positive_trainers):
        raise ValueError("invalid positive trainer counts")
    if r.active_panel is not None:
        labels(r.active_panel, len(r.active_panel), "active panel")
    _check_match_copy(r.match.diagnostics, d.match)
    if expected is not None and d is not expected:
        # A detached public view may come from a separate load. Compare
        # the pass identities, not the nested discovery arrays by identity.
        actual, recorded = _validate_calibration(d), _sources(expected)
        if (actual.keys() != recorded.keys() or d.keys() != expected.keys()
                or any(d[k] != expected[k] for k in d if k not in ("match", "observed"))):
            raise ValueError("calibration pass disagrees with cohort evidence")
        _check_match_copy(d.match, expected.match)
        _check_overlap(actual, recorded)


# These properties describe the historical experiment, independent of which
# observed pass was calibrated or which build ran the subsequent calibration.
_EXPERIMENT = ("settings", "seed", "seed_origin", "workers", "producer")
_PASS = ("X_id", "W_id", "H_id", "rank", "components", "positions", "specimens", "burdens")
_AXES = ("channels", "channel_system", "row_named", "col_named")


def _check_population(d):
    """A calibrated population must be the original or its exact survivor complement."""
    h = d.history
    original = h.original_positions
    names = dict(zip(original, h.original_specimens, strict=True))
    labels(h.original_specimens, len(original), "original specimen")
    if (any(type(i) is not int or i < 0 for i in original)
            or any(type(i) is not int for i in d.positions)
            or tuple(sorted(names)) != original):
        raise ValueError("invalid source positions")
    if d.pass_name == "initial":
        if (d.positions != original or d.specimens != h.original_specimens
                or (h.has_cleaned and (h.initial_rank != d.rank or h.initial_components != d.components))):
            raise ValueError("initial population disagrees with history")
    if h.has_cleaned:
        removed = {r.position for r in h.removed}
        if tuple(sorted(removed)) != tuple(r.position for r in h.removed):
            raise ValueError("duplicate or unordered removals")
        for r in h.removed:
            labels(r.components, len(r.components), "flagging component")
            if (type(r.position) is not int or r.position not in names or r.specimen != names[r.position]
                    or not r.components or r.components != tuple(k for k in h.initial_components
                                                               if k in r.components)):
                raise ValueError("invalid removal or flagging components")
        survivors = tuple(p for p in original if p not in removed)
        if len(survivors) < 2 or (d.pass_name == "cleaned" and (
                d.positions != survivors or d.specimens != tuple(names[p] for p in survivors))):
            raise ValueError("cleaned population does not agree with initial removals")


def _sources(d):
    """Resolve the one or two named observations available to this calibration."""
    source = d.observed
    if source is None:
        if (d.verification != "unverified" or d.checked != ()
                or any(d[k] is not None for k in ("pass_name", "positions", "history", "observed_seed",
                                                   "observed_workers", "observed_settings",
                                                   "observed_producer"))):
            raise ValueError("inconsistent profiles-only calibration")
        return {}
    name = d.pass_name
    h = d.history
    if (name not in ("initial", "cleaned") or source.completed is not True
            or d.verification not in ("full", "selected") or source.history != h
            or d.checked not in (("X", "W"), ("X", "W", "H"))
            or h.has_cleaned is not bool(h.removed)
            or not h.experiment_id or (name == "cleaned" and not h.has_cleaned)
            or (d.verification == "selected" and name != "cleaned")
            or (d.verification == "full" and not h.get("initial_id"))):
        raise ValueError(f"inconsistent {name} calibration history")
    _check_population(d)
    validate_seed(d.observed_seed)
    if source.operation == "cohort":
        if (source.cleaned is not None) != h.has_cleaned:
            raise ValueError("inconsistent observed cohort passes")
        passes = {"initial": source.initial}
        if h.has_cleaned:
            passes["cleaned"] = source.cleaned
    else:
        passes = {name: source}
    for key, p in passes.items():
        if (p.operation != "discover" or p.completed is not True or p.pass_name != key
                or p.history != h or any(p[k] != source[k] for k in _EXPERIMENT)
                or any(p[k] != passes[name][k] for k in _AXES)
                or (key == "initial" and p.X_id != h.initial_id)):
            raise ValueError(f"inconsistent observed {key} pass")
    p = passes[name]
    if (d.counts != p.X_id or d.profiles != p.W_id or d.match.channel_named != p.row_named
            or d.match.target_named or type(d.observed_workers) is not int or d.observed_workers < 1
            or any(d[k] != p[k] for k in ("rank", "components", "channels",
                                          "positions", "specimens", "burdens"))
            or (p.channel_system is not None and d.channel_system != p.channel_system)
            or any(d["observed_" + k] != p[k] for k in ("settings", "seed", "workers", "producer"))
            or d.fixed_settings != _fixed_settings(p.settings, d.rank)):
        raise ValueError(f"calibration differs from observed {name} pass")
    return passes


def _validate_calibration(d):
    """Validate either mode, including profiles-only calibrations, without Cornetto."""
    if (d.operation != "calibrate" or d.completed is not True
            or not isinstance(d.mode, str) or d.mode not in ("matching", "full")
            or type(d.connections) is not bool or type(d.cleanup) is not bool
            or type(d.workers) is not int or d.workers < 1 or type(d.rank) is not int
            or not 1 <= d.rank == len(d.components) <= len(d.specimens)
            or len(d.burdens) != len(d.specimens) or any(type(n) is not int or n <= 0 for n in d.burdens)
            or d.units != "counts" or d.fixed_settings.min_rank != d.rank
            or d.fixed_settings.max_rank != d.rank
            or d.dimension != (d.fixed_settings.embedding_dimension or d.rank)):
        raise ValueError("invalid calibration mode, rank or population")
    labels(d.specimens, len(d.specimens), "training specimen")
    validate_seed(d.seed)
    if d.seed_origin != "explicit":
        origin, seed = ("default", 1) if d.observed is None else ("inherited", d.observed_seed)
        if d.seed_origin != origin or d.seed != seed:
            raise ValueError("inconsistent calibration seed origin")
    _grid(d.grid)
    fitting._validate_match(d.match)
    if (d.match.input != d.profiles or d.match.targets != d.components
            or d.match.cutoff != d.matching_cutoff or type(d.matching_cutoff) is bool
            or any(d.match[k] != d[k] for k in ("catalog", "producer", "channels", "references",
                                                "panel", "cleanup", "connections", "channel_system"))):
        raise ValueError("matching winner and calibration differ")
    _validate_search(d, d.matching, matching=True)
    if d.mode == "matching":
        if any(d[k] is not None for k in ("refitting", "refit_cutoff", "positive_trainers", "active_panel")):
            raise ValueError("unexpected refit evidence in matching-only calibration")
    else:
        winner = _validate_search(d, d.refitting, matching=False)
        counts = d.positive_trainers
        if (type(d.refit_cutoff) is bool or not isinstance(counts, tuple) or len(counts) != len(d.panel)
                or any(type(n) is not int or not 0 <= n <= len(d.specimens) for n in counts)):
            raise ValueError("invalid winning refit cutoff or positive trainer counts")
        active = tuple(key for key, n in zip(d.panel, counts) if n)
        if not active or winner.complexity != len(active) or d.active_panel != active:
            raise ValueError("active panel disagrees with positive trainer counts")
        labels(d.active_panel, len(active), "active panel")
    return _sources(d)


def _recipient_panels(match, active, removals):
    return tuple(Record(position=r.position, specimen=r.specimen, components=r.components,
                        panel=fitting._build_panel(match, r.components, base=active))
                 for r in removals)


def _check_overlap(before, after):
    for name in before.keys() & after.keys():
        if any(before[name][k] != after[name][k] for k in _PASS):
            raise ValueError(f"conflicting observed {name} passes")


def _paired_panels(initial, cleaned):
    before = _validate_calibration(initial)
    after = _validate_calibration(cleaned)
    if (initial.mode != "matching" or initial.pass_name != "initial" or initial.verification != "full"
            or cleaned.mode != "full" or cleaned.pass_name != "cleaned" or not after):
        raise ValueError("expected verified initial matching and full cleaned calibrations")
    h, other = initial.history, cleaned.history
    # A selected subset need not carry the digest of the complete counts.
    if (other.get("initial_id", h.initial_id) != h.initial_id
            or any(h[k] != other[k] for k in ("experiment_id", "removed", "original_specimens",
                                               "original_positions", "initial_components", "initial_rank"))
            or any(before["initial"][k] != after["cleaned"][k] for k in _EXPERIMENT + _AXES)):
        raise ValueError("passes come from different screened experiments")
    _check_overlap(before, after)
    if any(initial[k] != cleaned[k] for k in
           ("catalog", "references", "cleanup", "connections", "channel_system")):
        raise ValueError("catalog or matching policies differ between passes")
    burdens = dict(zip(initial.positions, initial.burdens, strict=True))
    if cleaned.burdens != tuple(burdens[p] for p in cleaned.positions):
        raise ValueError("cleaned burdens differ from the original population")
    return _recipient_panels(initial.match, cleaned.active_panel, h.removed)


def _validate_cohort(d):
    if d.cleaned is None:
        _validate_calibration(d.initial)
        if (d.initial.pass_name != "initial" or d.initial.mode != "full"
                or d.initial.verification != "full" or d.initial.history.has_cleaned):
            raise ValueError("expected a verified full initial calibration without removals")
        expected = ()
    else:
        expected = _paired_panels(d.initial, d.cleaned)
    final = d.cleaned or d.initial
    if (d.operation != "calibrate_cohort" or d.completed is not True
            or d.final_pass != final.pass_name or d.producer != d.initial.producer
            or d.history != d.initial.history or d.catalog != final.catalog):
        raise ValueError("invalid cohort calibration summary")
    if d.removed_panels != expected:
        raise ValueError("recipient panels disagree with verified passes")
