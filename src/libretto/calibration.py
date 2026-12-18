"""Sequential, simulation-based calibration of matching and refitting cutoffs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import fsum
from numbers import Integral
from types import ModuleType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import mannwhitneyu

from intermezzo.data import Matrix, Record, burdens, fingerprint, matrix, validate_seed

from . import provenance
from .fitting import UnavailableError, _observed, _validate_match_summary, profiles, validate_channels
from ._calibration import (_SIGNIFICANCE, _fixed_settings, _grid, _paired_panels, _reference,
                           _validate_calibration_summary, _winner_index)


_TAIL_QUANTILE = 0.95
DEFAULT_GRID = (
    0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02,
    0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0,
)


def _cornetto():
    # Keep the fixed-cutoff operations independent of discovery.
    try:
        import cornetto
    except ImportError as exc:
        raise ImportError("calibration requires Cornetto with fixed-rank discovery") from exc
    if getattr(cornetto, "Matrix", None) is not Matrix or getattr(cornetto, "Record", None) is not Record:
        raise ImportError("calibration requires a Cornetto build that uses Intermezzo's Matrix and Record")
    for name in ("discover", "defaults", "verify", "verify_cohort", "validate_settings",
                 "assignment", "provenance"):
        if not callable(getattr(cornetto, name, None)):
            raise ImportError(f"calibration requires Cornetto with {name}()")
    return cornetto


def _simulate(rng, fitted, specimens):
    """Sample all channels in training order, followed by one 64-bit word."""
    totals = np.empty(fitted.shape[1])
    counts = np.empty(fitted.shape, dtype=np.int64)
    for j, specimen in enumerate(specimens):
        try:
            total = totals[j] = fsum(map(float, fitted[:, j]))
        except (ValueError, OverflowError) as exc:
            raise ArithmeticError(f"specimen {specimen!r} has invalid fitted burden") from exc
        if not np.isfinite(total) or total <= 0.5 or (fitted[:, j] < 0).any():
            raise ArithmeticError(f"specimen {specimen!r} has invalid fitted intensities or burden {total}")
        n = round(total)
        if n > np.iinfo(np.int64).max:
            raise ArithmeticError(f"specimen {specimen!r} has unrepresentable trial count {n}")
        try:
            counts[:, j] = rng.multinomial(n, fitted[:, j] / total)
        except (ValueError, OverflowError) as exc:
            raise ArithmeticError(f"cannot simulate specimen {specimen!r}: {exc}") from exc
        if counts[fitted[:, j] == 0, j].any():
            raise ArithmeticError(f"simulation assigned a structural zero in specimen {specimen!r}")
    return counts, int(rng.bit_generator.random_raw()), (float(totals.min()), float(totals.max()))


def _align(observed, recovered, assignment):
    """Use the same minimum-cost assignment for distances and all FK errors."""
    if recovered.shape != observed.shape or recovered.rows != observed.rows:
        raise ValueError("rediscovered profiles have incorrect shape or channel order")
    profiles(recovered)
    a, b = observed.values, recovered.values
    similarity = (a.T @ b) / np.outer(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))
    if not np.isfinite(similarity).all() or (similarity < 0).any() or (similarity > 1 + 1e-12).any():
        raise ArithmeticError("invalid rediscovery cosine")
    costs = np.maximum(1 - similarity, 0)
    order = tuple(map(int, assignment(costs)))
    if sorted(order) != list(range(a.shape[1])):
        raise ArithmeticError("invalid alignment of rediscovered profiles")
    distance = fsum(map(float, costs[np.arange(len(order)), order])) / len(order)
    return order, distance, np.abs(a - b[:, order]).ravel()


def _probability(reference, challenger):
    # Here the reference is tested for *smaller* errors. Even a constant
    # masked tail has probability one in this comparison.
    if np.all(reference == reference[0]) and np.all(challenger == reference[0]):
        return 1.0
    p = float(mannwhitneyu(reference, challenger, alternative="less",
                           method="auto", use_continuity=True).pvalue)
    if not np.isfinite(p):
        raise ArithmeticError("nonfinite Mann–Whitney probability")
    return p


def _compare(reference, challenger):
    p = _probability(reference, challenger)
    if p <= _SIGNIFICANCE:
        return dict(decision="rejected_full", p=p)
    q = float(np.quantile(np.concatenate((reference, challenger)), _TAIL_QUANTILE, method="linear"))
    tail_p = _probability(np.where(reference > q, reference, 0),
                          np.where(challenger > q, challenger, 0))
    return dict(decision="accepted" if tail_p > _SIGNIFICANCE else "rejected_tail",
                p=p, tail_cutoff=q, tail_p=tail_p)


@dataclass
class _Candidate:
    trial: dict
    match: Record
    positive_trainers: tuple[int, ...]
    errors: np.ndarray


def _context(search, trial):
    return (f"{search} search (matching cutoff {trial['matching_cutoff']}, "
            f"refit cutoff {trial['refit_cutoff']})")


def _winner(search, candidates):
    trials = [c.trial for c in candidates]
    reference = candidates[_reference(trials)]
    reference.trial["decision"] = "reference"
    for candidate in candidates:
        if candidate is reference:
            continue
        try:
            candidate.trial.update(_compare(reference.errors, candidate.errors))
        except ArithmeticError as exc:
            raise ArithmeticError(f"{_context(search, candidate.trial)}: {exc}") from exc
    return reference.trial["index"], candidates[_winner_index(trials)]


@dataclass
class _Experiment:
    co: ModuleType
    X: Matrix
    W: Matrix
    C: Matrix
    settings: Record
    grid: tuple[float, ...]
    seed: int
    workers: int
    cleanup: bool
    connections: bool
    channel_system: str | None
    warnings: list
    observation: Record
    source: Mapping | None
    origin: str
    totals: tuple
    identity: Record
    warned_groups: set = field(default_factory=set)

    def _warnings(self, trial, search, messages):
        for warning in messages:
            if getattr(warning, "kind", None) == "partial_group":
                key = (warning.panel, warning.present, warning.missing)
                if key in self.warned_groups:
                    continue
                self.warned_groups.add(key)
            entry = Record(search=search, matching_cutoff=trial["matching_cutoff"],
                           refit_cutoff=trial["refit_cutoff"], cause=warning)
            trial["warnings"].append(entry)
            self.warnings.append(entry)

    def _evaluate(self, search, trial, matched, rng, reuse):
        panel = matched.panel
        trained = _observed("fit", self.X, self.C, panel, trial["refit_cutoff"],
                            self.connections, self.channel_system, reuse=reuse,
                            evidence_ids=dict(input=self.identity.counts, catalog=self.identity.catalog,
                                              producer=self.identity.producer))
        self._warnings(trial, search, trained.warnings)
        indices = np.array([self.C.cols.index(label) for label in panel])
        exposures = trained.H[indices]
        positives = np.count_nonzero(exposures > 0, axis=1)
        active = positives > 0
        fitted = self.C.values[:, indices[active]] @ exposures[active]
        counts, child, burden_range = _simulate(rng, fitted, self.X.cols)
        # Invalid generated counts and recovered profiles are calculation
        # failures. The user's inputs were already checked during preflight.
        try:
            simulated = Matrix(counts, self.X.rows if self.X.row_named else None,
                               self.X.cols if self.X.col_named else None,
                               positions=self.X.positions, channel_system=self.X.channel_system)
        except ValueError as exc:
            raise ArithmeticError(f"invalid simulated counts: {exc}") from exc
        try:
            result = self.co.discover(simulated, seed=child, workers=self.workers, **self.settings)
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            raise ArithmeticError(f"simulated discovery failed: {exc}") from exc
        if result.rank != self.W.shape[1] or result.specimens != self.X.cols:
            raise ArithmeticError("rediscovery changed the requested rank or training order")
        try:
            recovered = Matrix(result.W, result.channels, result.components)
            order, distance, errors = _align(self.W, recovered, self.co.assignment)
        except ValueError as exc:
            raise ArithmeticError(f"invalid rediscovery alignment: {exc}") from exc
        self._warnings(trial, search, result.warnings)
        trial.update(child_seed=child, fitted_burden_range=burden_range,
                     complexity=int(active.sum()), distance=distance, alignment=order,
                     converged=result.converged, retained_converged=result.retained_converged,
                     retained=result.retained)
        return _Candidate(trial, matched, tuple(map(int, positives)), errors)

    def search(self, winning_match=None):
        first = winning_match is None
        search = "matching" if first else "refitting"
        rng = np.random.Generator(np.random.PCG64(
            np.random.SeedSequence((self.seed, 1, 1 if first else 2))))
        seen = {}
        # During matching the profiles use the same catalog at every cutoff,
        # but the training panel can change. Only the second grid fits the
        # trainers to a fixed panel. Each search gets a fresh set of fits.
        reuse = {}
        trials, candidates = [], []
        for index, cutoff in enumerate(self.grid):
            trial = dict(index=index, matching_cutoff=cutoff if first else winning_match.cutoff,
                         refit_cutoff=self.grid[0] if first else cutoff, warnings=[])
            trials.append(trial)
            try:
                if first:
                    matched = _observed("match", self.W, self.C, None, cutoff,
                                        self.connections, self.channel_system, cleanup=self.cleanup,
                                        units="probabilities", reuse=reuse, evidence_ids=dict(
                                            input=self.identity.profiles, catalog=self.identity.catalog,
                                            producer=self.identity.producer))
                    self._warnings(trial, search, matched.warnings)
                    key = frozenset(matched.panel)
                    if key in seen:
                        trial.update(decision="duplicate", representative=seen[key])
                        continue
                    seen[key] = index
                else:
                    matched = winning_match
                trial["panel"] = matched.panel
                candidates.append(self._evaluate(search, trial, matched, rng, None if first else reuse))
            except ArithmeticError as exc:
                error = type(exc) if isinstance(exc, UnavailableError) else ArithmeticError
                raise error(f"{_context(search, trial)}: {exc}") from exc
        reference, best = _winner(search, candidates)
        history = Record(trials=trials, reference=reference, winner=best.trial["index"])
        return history, best


def _observation(co, X, *, discovery, W, diagnostics, H, pass_name):
    if discovery is not None or diagnostics is not None:
        observation = co.verify(X, discovery=discovery, W=W, diagnostics=diagnostics,
                                H=H, pass_name=pass_name)
        source = discovery.diagnostics if discovery is not None else diagnostics
        return observation, source
    if W is None or pass_name is not None or H is not None:
        raise ValueError("without discovery evidence provide W alone, without a pass or exposures")
    W = matrix(W)
    warning = Record(kind="unverified", message=(
        "Training membership and settings are unverified. Assuming all supplied specimens "
        "and current Cornetto discovery defaults."))
    return Record(X=matrix(X), W=W, rank=W.shape[1], pass_name=None, positions=None,
                  seed=None, settings=None, producer=None, workers=None, history=None,
                  scope="unverified", checked=(), warnings=(warning,)), None


def calibrate(X: Matrix | ArrayLike, C: Matrix | ArrayLike, *,
              discovery: Mapping[str, object] | None = None, W: Matrix | ArrayLike | None = None,
              diagnostics: Mapping[str, object] | None = None, H: Matrix | ArrayLike | None = None,
              pass_name: Literal["initial", "cleaned"] | None = None,
              mode: Literal["full", "matching"] = "full", grid: Sequence[float] = DEFAULT_GRID,
              seed: int | None = None, workers: int = 1, cleanup: bool = True,
              connections: bool = False, channel_system: str | None = None) -> Record:
    """Choose cutoffs for one observed pass. See docs/calibration.md for the evidence forms.

    Pass a complete Cornetto discovery or supply W with its diagnostics. W alone
    explicitly opts into assuming the entire input cohort and discovery defaults.
    A two-pass experiment needs pass_name='initial' or 'cleaned'. Use mode='matching'
    to stop after choosing the decomposition and ordered candidate panel.
    """
    co = _cornetto()
    if not isinstance(mode, str) or mode not in ("full", "matching"):
        raise ValueError("calibration mode must be 'matching' or 'full'")
    if pass_name is not None and not isinstance(pass_name, str):
        raise ValueError("pass_name must be 'initial' or 'cleaned'")
    observation, source = _observation(co, X, discovery=discovery, W=W,
                                       diagnostics=diagnostics, H=H, pass_name=pass_name)
    experiment = _prepare(co, observation, source, C, _grid(grid), seed, workers, cleanup,
                          connections, channel_system)
    return _calibrate(experiment, mode)


def _prepare(co, observation, source, C, grid, seed, workers, cleanup, connections, channel_system,
             *, shared=None):
    """Finish preflight for each pass before starting any search."""
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError("workers must be a positive integer")
    X, W, C = observation.X, observation.W, matrix(C)
    totals = burdens(X, integer=True)
    for specimen, total in zip(X.cols, totals):
        if not total or int(float(total)) != total:
            raise ValueError(f"invalid or unrepresentable training burden for {specimen!r}")
    rank = observation.rank
    if not 1 <= rank <= X.shape[1] or rank != W.shape[1]:
        raise ValueError("observed rank must agree with W and not exceed the number of trainers")
    profiles(W)
    if shared is None:
        profiles(C)
        shared = Record(producer=provenance(), catalog=fingerprint(C), cornetto=co.provenance())
    warnings = list(observation.warnings)
    channel_system = validate_channels(X, W, C, cleanup=cleanup, connections=connections,
                                       channel_system=channel_system, warnings=warnings)
    if source is None:
        settings, root, origin = co.defaults(), 1, "default"
    else:
        settings, root, origin = observation.settings, validate_seed(observation.seed), "inherited"
    if seed is not None:
        root, origin = validate_seed(seed), "explicit"

    # A custom dissimilarity is historical evidence. Fixed-rank discovery uses
    # no reference populations and never calls that function.
    fixed = co.validate_settings(_fixed_settings(settings, rank), X.shape[1], X.shape[0])
    identity = Record(producer=shared.producer, catalog=shared.catalog, cornetto=shared.cornetto,
                      counts=fingerprint(X), profiles=fingerprint(W))
    return _Experiment(co=co, X=X, W=W, C=C, settings=fixed, grid=grid, seed=root,
                       workers=int(workers), cleanup=cleanup, connections=connections,
                       channel_system=channel_system, warnings=warnings, observation=observation,
                       source=source, origin=origin, totals=totals, identity=identity)


def _calibrate(experiment, mode):
    observation, fixed = experiment.observation, experiment.settings
    X, W, C = experiment.X, experiment.W, experiment.C
    matching, best = experiment.search()
    matched = best.match
    refitting = refit_cutoff = positives = active = None
    if mode == "full":
        refitting, winner = experiment.search(matched)
        refit_cutoff = winner.trial["refit_cutoff"]
        positives = winner.positive_trainers
        active = tuple(label for label, n in zip(matched.panel, positives) if n)

    summary = Record(operation="calibrate", mode=mode, grid=experiment.grid,
                     seed=experiment.seed, workers=experiment.workers,
                     rank=observation.rank, pass_name=observation.pass_name, positions=observation.positions,
                     specimens=X.cols, channels=W.rows, components=W.cols, references=C.cols,
                     cleanup=experiment.cleanup, connections=experiment.connections,
                     channel_system=experiment.channel_system,
                     matching=matching, refitting=refitting, matching_cutoff=matched.cutoff,
                     refit_cutoff=refit_cutoff, panel=matched.panel, positive_trainers=positives,
                     active_panel=active, warnings=experiment.warnings)
    evidence = Record(
        summary, completed=True, match=matched.diagnostics,
        **experiment.identity, observed=experiment.source,
        observed_producer=observation.producer, observed_workers=observation.workers,
        observed_settings=observation.settings, observed_seed=observation.seed,
        history=observation.history, verification=observation.scope, checked=observation.checked,
        burdens=experiment.totals, units="counts", seed_origin=experiment.origin, fixed_settings=fixed,
        dimension=observation.rank if fixed.embedding_dimension is None else fixed.embedding_dimension,
        streams="PCG64 SeedSequence([seed,1,search]), all channels then raw uint64",
        alignment="minimum cosine distance, lexicographically first exact optimum")
    return Record(summary, match=matched, diagnostics=evidence)


def _cohort_result(initial, cleaned, removed_panels):
    final = cleaned if cleaned is not None else initial
    passes = (initial,) if cleaned is None else (initial, cleaned)
    warnings = tuple(Record(pass_name=p.pass_name, cause=w) for p in passes for w in p.warnings)
    diagnostics = Record(operation="calibrate_cohort", completed=True, producer=initial.diagnostics.producer,
                         history=initial.diagnostics.history, catalog=final.diagnostics.catalog,
                         final_pass=final.pass_name, initial=initial.diagnostics,
                         cleaned=None if cleaned is None else cleaned.diagnostics,
                         removed_panels=removed_panels, warnings=warnings)
    return Record(operation="calibrate_cohort", initial=initial, cleaned=cleaned, final=final,
                  removed_panels=removed_panels, warnings=warnings, diagnostics=diagnostics)


def combine_passes(initial: Record, cleaned: Record) -> Record:
    """Combine matching-only initial and fully calibrated cleaned passes.

    Construct a suggested panel for each removed specimen from the active panel
    and its own flagging components. No downstream specimen refit is performed.
    """
    try:
        for result in (initial, cleaned):
            _validate_calibration_summary(result)
            _validate_match_summary(result.match)
        panels = _paired_panels(initial.diagnostics, cleaned.diagnostics)
    except (AttributeError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"incomplete calibration evidence: {exc}") from exc
    return _cohort_result(initial, cleaned, panels)


def calibrate_cohort(X: Matrix | ArrayLike, C: Matrix | ArrayLike, *,
                     discovery: Mapping[str, object], grid: Sequence[float] = DEFAULT_GRID,
                     seed: int | None = None, workers: int = 1, cleanup: bool = True,
                     connections: bool = False, channel_system: str | None = None) -> Record:
    """Run the appropriate one- or two-pass searches on a completed cohort."""
    if not hasattr(discovery, "cleaned") or not hasattr(discovery, "initial"):
        raise ValueError("calibrate_cohort requires a complete Cornetto cohort result")
    co = _cornetto()
    observations = co.verify_cohort(X, discovery=discovery)
    common = (discovery.diagnostics, matrix(C), _grid(grid), seed, workers, cleanup,
              connections, channel_system)
    initial = _prepare(co, observations.initial, *common)
    if observations.cleaned is None:
        return _cohort_result(_calibrate(initial, "full"), None, ())
    cleaned = _prepare(co, observations.cleaned, *common, shared=initial.identity)
    if initial.channel_system != cleaned.channel_system:
        raise ValueError("cohort passes have conflicting channel systems")
    return combine_passes(_calibrate(initial, "matching"), _calibrate(cleaned, "full"))
