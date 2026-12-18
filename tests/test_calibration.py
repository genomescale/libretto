"""Calibration fixtures from §§8, 10 and the reference reproducibility appendix."""

import json
import sys

import numpy as np
import pytest

import libretto.calibration as cal
from libretto import Matrix, NoPanelError, Record, load, load_diagnostics, match, save


@pytest.fixture
def co():
    return pytest.importorskip("cornetto")


def _fixed(monkeypatch, co, W, *, warnings=()):
    """Supply only W* so that fitting, simulation and ranking still run."""
    calls = []

    def discover(X, **options):
        calls.append((X, options))
        rank = W.shape[1]
        return Record(W=W, rank=rank, channels=X.rows, components=tuple(range(rank)),
                      specimens=X.cols, converged=1, retained_converged=1,
                      retained=(0,), warnings=warnings)

    monkeypatch.setattr(co, "discover", discover)
    return calls


def test_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "cornetto", None)
    with pytest.raises(ImportError, match="fixed-rank"):
        cal.calibrate([[1]], [[1]], W=[[1]], cleanup=False)
    assert match([[1]], [[1]], cleanup=False).panel == (0,)


def test_calibration_requires_shared_matrix_type(monkeypatch, co):
    monkeypatch.setattr(co, "Matrix", object)
    with pytest.raises(ImportError, match="Intermezzo"):
        cal.calibrate([[1]], [[1]], W=[[1]], cleanup=False)


@pytest.mark.parametrize("grid", [
    [], [0.1, 0.1], [2, 1], [-1], [False], [np.nan], [np.inf], {0, 1}, 1, None,
])
def test_grid_validation(grid):
    with pytest.raises(ValueError, match="grid"):
        cal._grid(grid)


def test_one_panel_four_trials(monkeypatch, co, tmp_path):
    C = np.eye(96, 2)
    W = C.mean(axis=1, keepdims=True)
    X = C @ [[990], [10]]
    grid = (0.0001, 0.2, 0.5, 5)
    calls = _fixed(monkeypatch, co, W)
    result = cal.calibrate(X, C, W=W, grid=grid, channel_system="SBS96")
    assert len(result.warnings) == 1 and result.warnings[0].kind == "unverified"
    assert result.diagnostics.observed_settings is None
    assert result.positions is None and result.pass_name is None
    assert result.seed == 1 and result.diagnostics.seed_origin == "default"
    assert result.matching_cutoff == grid[0] and result.refit_cutoff == grid[-1]
    assert result.panel == (0, 1) and result.active_panel == (0,)
    assert result.positive_trainers == (1, 0)
    assert result.match.B[:, 0].tolist() == [0.5, 0.5]
    rng = {s: np.random.Generator(np.random.PCG64([1, 1, s])) for s in (1, 2)}
    for (m, opts), search, n in zip(calls, (1, 2, 2, 2, 2), (1000, 1000, 1000, 990, 990), strict=True):
        p = np.r_[990, n-990, np.zeros(94)] / n
        np.testing.assert_array_equal(m.values[:, 0], rng[search].multinomial(n, p))
        assert opts["seed"] == rng[search].bit_generator.random_raw()
    if np.__version__ == "2.5.5":
        assert [tuple(m.values[:2, 0]) for m, _ in calls] == [
            (988, 12), (989, 11), (991, 9), (990, 0), (990, 0)]
        assert [options["seed"] for _, options in calls] == [
            10931060598503623554, 8682697907780455812, 760356732646740581,
            6893768014316384069, 9101395820401907810]
    assert all(opts["min_rank"] == opts["max_rank"] == 1 for _, opts in calls)
    assert result.matching.reference == result.matching.winner == 0
    for trial in result.matching.trials[1:]:
        assert trial.decision == "duplicate" and trial.representative == 0
        assert not set(trial).intersection(("child_seed", "distance", "p"))
    assert result.refitting.reference == 0 and result.refitting.winner == 3
    assert "p" not in result.refitting.trials[0]
    assert result.refitting.trials[1].tail_p == 1
    assert result.refitting.trials[-1].fitted_burden_range == (990, 990)
    path = save(result, tmp_path / "one-panel")
    restored = load(path)
    assert restored.matching == result.matching and restored.refitting == result.refitting
    assert restored.positive_trainers == (1, 0)
    evidence = load_diagnostics(path / "diagnostics.json")
    assert evidence.matching == result.matching and evidence.refitting == result.refitting
    assert evidence.seed == 1 and evidence.verification == "unverified"

    calls.clear()
    first = cal.calibrate(X, C, W=W, grid=grid, channel_system="SBS96", mode="matching")
    assert len(calls) == 1 and first.matching == result.matching
    assert first.refitting is first.refit_cutoff is first.active_panel is first.positive_trainers is None


def test_late_empty_panel_is_fatal(monkeypatch, co):
    X = np.zeros((96, 1))
    X[:12, 0] = 63
    X[12:14, 0] = (744, 3500)
    W = X / 5000
    C = np.zeros((96, 2))
    C[:12, 0] = 1 / 12
    C[12, 1] = 1
    calls = _fixed(monkeypatch, co, W)
    with pytest.raises(NoPanelError, match=r"matching search .*matching cutoff 5.0.*refit cutoff.*targets") as err:
        cal.calibrate(X, C, W=W, grid=(0.0001, 2, 5), channel_system="SBS96")
    assert isinstance(err.value.__cause__, NoPanelError)
    assert len(calls) == 1


def test_unavailable_training_fit_stops_search(monkeypatch, co):
    W = np.array([[1.], [0.]])
    calls = _fixed(monkeypatch, co, W)
    context = r"matching search .*matching cutoff 0.001.*refit cutoff 0.001.*fit target 0"
    with pytest.raises(cal.UnavailableError, match=context) as err:
        cal.calibrate([[0], [2]], W, W=W, cleanup=False, grid=(.001, .01))
    assert isinstance(err.value.__cause__, cal.UnavailableError)
    assert not calls


def test_screening_upper_tail(monkeypatch):
    reference = np.repeat([0.0001, 0.0002], 48)
    challenger = np.repeat([0.0001, 0.0002, 0.0004], [48, 40, 8])
    decision = cal._compare(reference, challenger)
    assert decision["decision"] == "rejected_tail"
    assert decision["p"] == pytest.approx(0.28649, abs=1e-5)
    assert decision["tail_cutoff"] == 0.0002
    assert decision["tail_p"] == pytest.approx(0.0020012, abs=1e-7)
    assert cal._probability(np.arange(5), np.arange(5, 10)) == pytest.approx(1 / 252)
    assert cal._probability(np.zeros(5), np.zeros(5)) == 1
    monkeypatch.setattr(cal, "_probability", lambda a, b: 0.05)
    assert cal._compare(reference, challenger) == dict(decision="rejected_full", p=0.05)
    probabilities = iter((0.5, 0.05))
    monkeypatch.setattr(cal, "_probability", lambda a, b: next(probabilities))
    assert cal._compare(reference, challenger)["decision"] == "rejected_tail"
    # With twenty distinct errors the pooled 95th percentile lies 5% of
    # the way from 18 to 19. Only 19 is strictly above the threshold.
    tests = []
    def boundary(a, b):
        tests.append((a, b))
        return np.nextafter(.05, 1.)

    monkeypatch.setattr(cal, "_probability", boundary)
    result = cal._compare(np.arange(10.), np.arange(10., 20.))
    assert result["decision"] == "accepted" and result["tail_cutoff"] == pytest.approx(18.05)
    np.testing.assert_array_equal(tests[1][0], np.zeros(10))
    np.testing.assert_array_equal(tests[1][1], [0.] * 9 + [19.])


def test_minimum_distance_is_only_the_reference():
    def candidate(index, distance, complexity, value):
        return cal._Candidate(dict(index=index, distance=distance, complexity=complexity),
                              Record(), (), np.full(96, value))

    candidates = [candidate(0, 0.3, 1, 1), candidate(1, 0.1, 3, 0),
                  candidate(2, 0.1, 2, 0), candidate(3, 0.2, 2, 0)]
    reference, winner = cal._winner("matching", candidates)
    assert reference == 1 and winner is candidates[-1]
    assert candidates[0].trial["decision"] == "rejected_full"
    assert "tail_p" not in candidates[0].trial


def test_lexicographic_alignment(co):
    W = Matrix(np.array([[1, 2, 3, 5, 5], [1, 3, 3, 3, 6]]).T / 16)
    recovered = Matrix(np.array([[4, 2, 2, 2, 6], [6, 3, 3, 1, 3]]).T / 16)
    order, distance, errors = cal._align(W, recovered, co.assignment)
    assert order == (0, 1) and distance == 29 / 128 and (errors == 0).sum() == 3
    order, _, errors = cal._align(W, Matrix(W.values[:, ::-1]), co.assignment)
    assert order == (1, 0) and (errors == 0).all()
    for bad in (Matrix(W.values[:, :1]), Matrix(W.values, rows=(0, 1, 2, 4, 3)),
                Matrix(W.values * 0.9)):
        with pytest.raises(ValueError):
            cal._align(W, bad, co.assignment)


def test_burdens_and_stream_boundaries():
    rng = np.random.default_rng(0)
    for value in (0.5, 0, -1, np.inf, np.nan, 2**63):
        with pytest.raises(ArithmeticError, match="specimen 'A'"):
            cal._simulate(rng, np.array([[value]], dtype=float), ("A",))
    sample, _, _ = cal._simulate(rng, np.array([[np.nextafter(.5, 1), 1.5, 2.5],
                                                [0, 0, 0]]), ("A", "B", "C"))
    np.testing.assert_array_equal(sample, [[1, 2, 2], [0, 0, 0]])


def test_partial_support_and_fitted_burden(monkeypatch, co):
    C = np.eye(2, 1)
    calls = _fixed(monkeypatch, co, C)
    result = cal.calibrate([[3], [997]], C, W=C, cleanup=False, grid=[0.001])
    assert result.matching.trials[0].fitted_burden_range == (3, 3)
    assert all(m.values[:, 0].tolist() == [3, 0] for m, _ in calls)

    # The projection of this partially covered trainer sums to exactly 0.5.
    C = np.zeros((96, 1))
    C[:5, 0] = np.array([1, 9, 3, 1, 2]) / 16
    X = np.zeros_like(C)
    X[[2, -1], 0] = (1, 499)
    with pytest.raises(ArithmeticError, match=r"matching search .*specimen 0 .*burden 0.5"):
        cal.calibrate(X, C, W=C, channel_system="SBS96", grid=[0.001])
    assert len(calls) == 2


@pytest.mark.parametrize("search,n,seeds,draws", [
    (1, 4, (17308149877023393455, 4674132565987061277), (4, 0, 4, 3)),
    (1, 3, (6330270687929583104, 6330270687929583104), (4, 4, 4)),
    (2, 3, (17765971898362041266, 2617350537881919017), (3, 4, 3)),
])
def test_full_channel_streams(search, n, seeds, draws):
    x = np.array([[3, 1]] * n, dtype=float)
    if n == 4:
        x[1] = [1, 3]
    for pad, expected in zip((0, 94), seeds):
        rng = np.random.Generator(np.random.PCG64([2**63 + 1, 1, search]))
        counts, child, _ = cal._simulate(rng, np.pad(x.T, ((0, pad), (0, 0))), range(n))
        replay = np.random.Generator(np.random.PCG64([2**63 + 1, 1, search]))
        p = np.pad(x / 4, ((0, 0), (0, pad)))
        np.testing.assert_array_equal(counts.T, [replay.multinomial(4, col) for col in p])
        assert child == replay.bit_generator.random_raw()
        if np.__version__ == "2.5.5":
            assert child == expected
            assert tuple(counts[0]) == (draws if not pad else draws[:-2] + draws[-2:][::-1])
        assert not counts[2:].any() and (counts.sum(axis=0) == 4).all()


@pytest.mark.parametrize("seed", [0, 2**63 + 1, 2**64 - 1])
def test_child_seed_reaches_discovery(monkeypatch, co, seed, tmp_path):
    simulate = cal._simulate

    def controlled(*args):
        counts, _, fitted = simulate(*args)
        return counts, seed, fitted

    monkeypatch.setattr(cal, "_simulate", controlled)
    calls = _fixed(monkeypatch, co, np.ones((1, 1)), warnings=("iteration limit",))
    result = cal.calibrate([[2]], [[1]], W=[[1]], seed=seed, workers=2, grid=[0], cleanup=False)
    assert len(calls) == 2
    assert all(cfg["seed"] == seed and cfg["workers"] == 2 for _, cfg in calls)
    assert result.refitting.trials[0].child_seed == result.matching.trials[0].child_seed == seed
    assert result.seed == seed and result.diagnostics.seed_origin == "explicit"
    assert [w.search for w in result.warnings[1:]] == ["matching", "refitting"]
    restored = load(save(result, tmp_path / "seed"))
    assert restored.seed == restored.refitting.trials[0].child_seed == restored.matching.trials[0].child_seed == seed


def test_validation_precedes_matching(monkeypatch, co):
    monkeypatch.setattr(cal, "_observed", lambda *a, **k: pytest.fail("unexpected matching"))
    for options in [dict(seed=s) for s in (-1, 2**64, False, 1.0)] + [
            dict(workers=0), dict(workers=True), dict(mode="any"), dict(pass_name="initial"),
            dict(H=[[1]]), dict(diagnostics=Record()), dict(discovery=Record())]:
        with pytest.raises(ValueError):
            cal.calibrate([[1]], [[1]], W=[[1]], cleanup=False, **options)
    for X, W in [([[0]], [[1]]), ([[1]], [[1, 1]]), ([[0.5], [0.5]], [[0.5], [0.5]])]:
        with pytest.raises(ValueError):
            cal.calibrate(X, W, W=W, cleanup=False)


def test_rank_above_default_preserved(monkeypatch, co):
    W = np.ones((1, 21))
    calls = _fixed(monkeypatch, co, W)
    cal.calibrate(W, [[1]], W=W, grid=[0.001], cleanup=False)
    assert len(calls) == 2
    assert all(opts["min_rank"] == opts["max_rank"] == 21 for _, opts in calls)


def test_no_redraw_after_failure(monkeypatch, co):
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise ArithmeticError("simulated discovery failed")

    monkeypatch.setattr(co, "discover", fail)
    with pytest.raises(ArithmeticError, match=r"matching search .*refit cutoff .*discovery failed"):
        cal.calibrate([[1]], [[1]], W=[[1]], grid=[0, 1], cleanup=False)
    assert len(calls) == 1


def test_deduplication_preserves_first_order(monkeypatch, co):
    C = Matrix(np.eye(96, 3), cols=("SBS13", "SBS5", "SBS2"), channel_system="SBS96")
    X = C.values @ [[1], [49], [50]]
    W = X / 100
    assert match(W, C, cutoff=0.5, connections=True, cleanup=False).panel == (
        "SBS5", "SBS2", "SBS13")
    calls = _fixed(monkeypatch, co, W)
    result = cal.calibrate(X, C, W=W, cleanup=False, connections=True, grid=[0, 0.5])
    assert result.matching.trials[1].decision == "duplicate"
    assert result.matching_cutoff == 0 and result.panel == C.cols
    assert result.match.B[0, 0] > 0 and len(calls) == 3


def test_partial_groups_and_zero_trainers(monkeypatch, co):
    W = np.eye(96, 1)
    _fixed(monkeypatch, co, W)
    options = dict(W=W, connections=True, grid=[0, 0.01])
    C = Matrix(W, cols=("SBS2",), channel_system="SBS96")
    result = cal.calibrate(10 * W, C, **options)
    partial = [w.cause for w in result.warnings if "cause" in w and w.cause.kind == "partial_group"]
    assert len(partial) == 1 and partial[0].missing == ("SBS13",)
    C = Matrix(np.eye(96, 2), cols=("SBS2", "SBS13"), channel_system="SBS96")
    result = cal.calibrate(10 * W, C, **options)
    assert result.positive_trainers == (1, 0)
    assert result.panel == C.cols and result.active_panel == ("SBS2",)


def test_recipient_panels_per_specimen():
    from libretto._calibration import _recipient_panels

    C = Matrix(np.eye(96, 4), cols=("SBS1", "SBS2", "SBS5", "SBS13"), channel_system="SBS96")
    W = Matrix(C.values[:, 1:3], cols=("first", "second"))
    matched = match(W, C, connections=True)
    removals = (Record(position=0, specimen="A", components=("first",)),
                Record(position=2, specimen="C", components=("second",)))
    panels = _recipient_panels(matched, ("SBS1",), removals)
    assert [(p.specimen, p.panel) for p in panels] == [
        ("A", ("SBS1", "SBS2", "SBS13")), ("C", ("SBS1", "SBS5"))]


def test_real_rediscovery_inherits_settings_and_replays(monkeypatch, co, tmp_path):
    X = Matrix([[20, 10], [10, 20]], rows=("a", "b"), cols=(5, "5"))
    C = Matrix(np.eye(2), rows=X.rows)
    custom = co.GapMetric("rank-only", "1", {}, lambda _: pytest.fail("rank-only metric used"))
    observed = co.discover_cohort(
        X, seed=2**64 - 1, max_rank=1, replicates=2, min_iter=2, max_iter=3,
        check_interval=1, normalize=True, bootstrap=False, burden_multiplier=3,
        gap_distance=custom, embedding_dimension=2, consensus="first", filter=None,
        mean_threshold=0, tolerance=0, workers=2)
    assert observed.cleaned is None
    discover = co.discover
    simulations = []

    def capture(counts, **options):
        result = discover(counts, **options)
        simulations.append((counts, options, result))
        return result

    monkeypatch.setattr(co, "discover", capture)
    cohort = cal.calibrate_cohort(X, C, discovery=observed, grid=[0.001], cleanup=False)
    assert len(simulations) == 2 and cohort.cleaned is None
    final = cohort.final
    assert final.seed == 2**64 - 1 and final.diagnostics.seed_origin == "inherited"
    assert final.diagnostics.observed_settings.gap_distance.name == "rank-only"
    assert final.diagnostics.observed_workers == 2 and final.workers == 1
    assert final.diagnostics.checked == ("X", "W", "H")
    assert final.specimens == (5, "5")
    assert final.diagnostics.dimension == 2
    restored = load(save(cohort, tmp_path / "full"))
    assert restored.initial.mode == "full" and restored.final is restored.initial
    assert restored.cleaned is None and restored.removed_panels == ()
    assert restored.final.diagnostics.observed_settings.gap_distance.name == "rank-only"
    for (counts, options, result), search in zip(simulations, (final.matching, final.refitting)):
        assert counts.cols == X.cols
        assert options["seed"] == search.trials[0].child_seed
        assert options["workers"] == 1 and options["replicates"] == 2
        assert options["filter"] is None and options["consensus"] == "first"
        assert options["normalize"] and not options["bootstrap"]
        assert options["burden_multiplier"] == 3 and options["embedding_dimension"] == 2
        assert options["mean_threshold"] == options["tolerance"] == 0
        assert options["max_iter"] == 3 and options["check_interval"] == 1
        replay = discover(counts, **dict(options, workers=2))
        np.testing.assert_array_equal(result.W, replay.W)
        assert result.retained == replay.retained == search.trials[0].retained
    profiles_only = Matrix(observed.initial.W, rows=X.rows)
    options = dict(W=profiles_only, grid=[0.001], seed=0, cleanup=False, mode="matching")
    overridden = cal.calibrate(X, C, diagnostics=observed.diagnostics, **options)
    assert overridden.seed == 0 and overridden.diagnostics.checked == ("X", "W")
    with pytest.raises(ValueError):
        cal.calibrate(X, C, diagnostics=Record(observed.diagnostics, seed=-1), **options)


def test_equal_cost_permutations_preserve_reference_and_downstream_fit(monkeypatch, co, tmp_path):
    import libretto as li

    W = np.eye(20, 4)
    # Two distinct sets of errors, but both tails sum to 24 and have
    # squared norm 96. The four matched cosine costs are permutations.
    recovered = [W]
    for q, tail in [([32, 32, 32, 128], [4]*6 + [0]*10),
                    ([128, 32, 32, 32], [9] + [1]*15)]:
        q = np.array(q)
        B = np.zeros_like(W)
        B[:4] = np.diag((q - 24) / q)
        B[4:] = np.array(tail)[:, None] / q
        recovered.append(B)
    for order in (slice(None), slice(None, None, -1)):
        distances = [cal._align(Matrix(W[order]), Matrix(y[order]), co.assignment)[1]
                     for y in recovered]
        assert distances[0] == 0 < distances[1] == distances[2]

    samples = iter(recovered)

    def controlled(X, **kwargs):
        return Record(W=next(samples), rank=4, channels=X.rows, components=tuple(range(4)),
                      specimens=X.cols, converged=1, retained_converged=1, retained=(0,), warnings=())

    monkeypatch.setattr(co, "discover", controlled)
    result = cal.calibrate(10*W, W, W=W, grid=[.001, .01], cleanup=False)
    saved = load(save(result, tmp_path / "equal-mean"))
    assert saved.refitting.reference == saved.refitting.winner == 0
    assert saved.refitting.trials[1].decision == "rejected_full"
    assert saved.refit_cutoff == .001 and saved.positive_trainers == (1, 1, 1, 1)
    r = li.refit([9999, 1] + [0]*18, W, panel=saved.panel, cutoff=saved.refit_cutoff, draws=0)
    np.testing.assert_array_equal(r.H[:, 0], [9999, 1, 0, 0])


def test_generated_invalid_count_is_a_calculation_failure(monkeypatch, co):
    def invalid(*args):
        return np.array([[2**53+1]]), 1, (1, 1)

    monkeypatch.setattr(cal, "_simulate", invalid)
    monkeypatch.setattr(co, "discover", lambda *a, **kw: pytest.fail("invalid simulation used"))
    with pytest.raises(ArithmeticError, match=r"matching search .*refit cutoff .*simulated counts") as err:
        cal.calibrate([[2]], [[1]], W=[[1]], grid=[.001], cleanup=False)
    assert isinstance(err.value.__cause__.__cause__, ValueError)


@pytest.mark.parametrize("mode", [np.array("full"), np.array(["matching"])])
def test_mode_requires_a_scalar_string(monkeypatch, co, mode):
    monkeypatch.setattr(cal, "_observed", lambda *a, **k: pytest.fail("unexpected matching"))
    with pytest.raises(ValueError, match="mode"):
        cal.calibrate([[1]], [[1]], W=[[1]], cleanup=False, mode=mode)


def test_single_calibration_rejects_contradictions(monkeypatch, co, tmp_path):
    import libretto as li

    C = np.eye(2)
    W = C.mean(axis=1, keepdims=True)
    _fixed(monkeypatch, co, W)
    r = cal.calibrate([[990], [10]], C, W=W, grid=[.0001, .2, .5, 5], cleanup=False)
    # The matching-stage refit cutoff is provisional, even for an unverified
    # profiles-only input. Both the full and the active panel remain meaningful.
    assert r.matching.trials[0].refit_cutoff == .0001 and r.refit_cutoff == 5
    assert r.positive_trainers == (1, 0) and r.active_panel == (0,)
    with pytest.raises(li.UnavailableError):
        li.refit([0, 3], C, panel=r.active_panel, draws=0)
    assert li.fit([990, 10], C, panel=r.panel, cutoff=r.refit_cutoff).H[:, 0].tolist() == [990, 0]

    def replace_trial(history, i, **values):
        trials = list(history.trials)
        trials[i] = Record(trials[i], **values)
        return Record(history, trials=trials)

    bad = (
        dict(active_panel=None), dict(positive_trainers=(True, 0)),
        dict(refitting=Record(r.refitting, winner=True)),
        dict(refitting=Record(r.refitting, winner=1), refit_cutoff=.2),
        dict(refitting=replace_trial(r.refitting, 3, matching_cutoff=.2)),
        dict(refitting=replace_trial(r.refitting, 3, panel=(1, 0))),
        dict(refitting=replace_trial(r.refitting, 3, complexity=2)),
        dict(refitting=replace_trial(r.refitting, 2, tail_p=.05)),
        dict(matching=Record(r.matching, winner=1)),
        dict(matching=replace_trial(r.matching, 2, representative=1)),
        dict(matching=replace_trial(r.matching, 1, child_seed=0)),
        dict(matching=replace_trial(r.matching, 0, p=0.5)),
    )
    for changed in bad:
        altered = Record(r, **changed, diagnostics=Record(r.diagnostics, **changed))
        with pytest.raises(ValueError):
            save(altered, tmp_path / "invalid")
        assert not (tmp_path / "invalid").exists()

    for changed in [dict(matching=Record(r.matching, winner=False)), dict(active_panel=(False,))]:
        with pytest.raises(ValueError):
            save(Record(r, **changed), tmp_path / "invalid")

    path = save(r, tmp_path / "valid") / "diagnostics.json"
    data = json.loads(path.read_text())
    data["refitting"]["reference"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="reference"):
        load_diagnostics(path)
