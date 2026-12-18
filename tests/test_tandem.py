"""Cross-package acceptance for the shared two-pass experiment."""
import numpy as np
import pytest

import intermezzo
import libretto as li

co = pytest.importorskip("cornetto")

X = np.array([[3, 1, 3, 3], [1, 3, 1, 1]])
C = np.eye(2)
ROOT = 2**63 + 1
KEEP = (0, 2, 3)
OPTIONS = dict(grid=[.001], cleanup=False)


def test_shared_inputs_and_separate_fit_bundles(tmp_path):
    assert co.Matrix is li.Matrix is intermezzo.Matrix
    assert co.Record is li.Record is intermezzo.Record
    x = co.Matrix(X, cols=("a", "b", "c", "d"))
    catalog = co.Matrix(C, cols=("left", "right"))
    assert li.expand_panel(catalog, ["right"]) == ("right",)
    for owner, other, result in [(li, co, li.fit(x, catalog)),
                                 (co, li, co.fit(x, rank=1, seed=1, max_iter=2))]:
        producer = result.diagnostics.producer
        assert producer.package == owner.__name__
        assert producer.libraries.intermezzo == intermezzo.__version__
        path = owner.save(result, tmp_path / owner.__name__)
        with pytest.raises(ValueError, match="unsupported"):
            other.load(path)
        with pytest.raises(ValueError, match="unsupported"):
            other.load_diagnostics(path / "diagnostics.json")
        with pytest.raises(ValueError, match=other.__name__):
            other.save(result, tmp_path / "wrong")
        assert not (tmp_path / "wrong").exists()


def controlled(n):
    """Replace only the observed discovery draws, never the rediscoveries."""
    bootstrap = np.full_like(X, 2) if n == 4 else X[:, KEEP]
    fits = {}
    for k in (1, 2):
        if n == 3:
            start = np.tile(np.array([[.75], [.25]]), (1, k))
        else:
            start = np.array([[49, 15], [15, 49]])/64 if k == 2 else [[.5], [.5]]
        for r in range(2):
            fits[k, r] = dict(bootstrap=bootstrap, P=start, U=np.zeros((k,k)), V=np.zeros((n,k)))
    z = np.array([1, 3, 5, 7]) / 8
    return dict(fits=fits, references={2: [np.array([z, 1-z])]*50})


def experiment(counts=X, workers=1, seed=ROOT):
    return co.discover_cohort(counts, max_rank=2, replicates=2, max_iter=3,
                              min_iter=2, check_interval=1, seed=seed, workers=workers,
                              draws=dict(initial=controlled(4), cleaned=controlled(3)))


@pytest.mark.parametrize("named", [True, False])
def test_two_pass_saved_calibration(tmp_path, named, monkeypatch):
    rows = ("c", 2) if named else None
    cols = ("Z", 1, "1", "Y") if named else None
    x, catalog = co.Matrix(X, rows, cols), li.Matrix(C, rows, ["A", "B"])
    run = experiment(x)
    assert run.initial.selection.consistent_ranks == (1, 2)
    np.testing.assert_allclose(run.initial.ranks[1].dispersion, [.44021325, 0, 0, 0], atol=1e-7)
    np.testing.assert_allclose(run.final.W[:,0], [.75, .25], atol=1e-12)
    np.testing.assert_allclose(run.final.H, [[4, 4, 4]], atol=1e-12)
    output = co.save(run, tmp_path/"discovery")
    restored = co.load(output)
    for result in (run, restored):
        assert [len(rank.replicates) for p in (result.initial, result.cleaned) for rank in p.ranks] == [2]*4
        assert (result.initial.rank, result.cleaned.rank, result.cleaned.positions) == (2, 1, KEEP)
        assert [(r.position, r.components) for r in result.removed] == [(1, (1,))]
    assert restored.final.specimens == tuple(x.cols[i] for i in KEEP)
    diagnostics = co.load_diagnostics(output/"diagnostics.json")
    w = co.read_matrix(output/"cleaned-profiles.tsv")
    h = co.read_matrix(output/"cleaned-exposures.tsv")
    calls = []
    direct = co.discover

    def spy(simulated, **settings):
        assert "draws" not in settings
        result = direct(simulated, **settings)
        calls.append((simulated, settings, result))
        return result

    monkeypatch.setattr(co, "discover", spy)
    calibration = li.calibrate_cohort(x, catalog, discovery=restored, **OPTIONS)
    assert [c[2].rank for c in calls] == [2, 1, 1]
    trials = (calibration.initial.matching.trials[0], calibration.final.matching.trials[0],
              calibration.final.refitting.trials[0])
    for (simulated, settings, result), trial in zip(calls, trials):
        assert trial.child_seed == settings["seed"] and settings["min_rank"] == settings["max_rank"]
        assert result.warnings and trial.warnings
        replay = direct(simulated, **(settings | dict(workers=2)))
        np.testing.assert_array_equal(result.W, replay.W)
        assert replay.retained == result.retained
    assert calibration.initial.refit_cutoff is calibration.initial.positive_trainers is None
    assert calibration.cleaned.matching_cutoff == calibration.cleaned.refit_cutoff == .001
    assert calibration.cleaned.positive_trainers == (3, 3)
    assert calibration.final.panel == calibration.final.active_panel == ("A", "B")
    assert calibration.removed_panels[0].components == (1,)
    reloaded = li.load(li.save(calibration, tmp_path/"calibration"))
    assert reloaded.final.positive_trainers == (3, 3)
    assert reloaded.final.seed == ROOT
    subset = li.Matrix(X[:, KEEP], rows, tuple(cols[i] for i in KEEP) if named else None,
                       positions=None if named else KEEP)
    same = li.calibrate(subset, catalog, diagnostics=diagnostics, W=w, H=h,
                        pass_name="cleaned", workers=2, **OPTIONS)
    assert same.diagnostics.verification == "selected"
    assert same.diagnostics.checked == ("X", "W", "H")
    assert same.seed == ROOT and same.panel == calibration.final.panel
    for i in (1, 2):
        np.testing.assert_array_equal(calls[i][0].values, calls[i+2][0].values)
        assert calls[i][1]["seed"] == calls[i+2][1]["seed"]
    assert same.refit_cutoff == calibration.final.refit_cutoff
    assert same.positive_trainers == calibration.final.positive_trainers
    assert same.matching.trials[0].alignment == calibration.final.matching.trials[0].alignment
    assert same.diagnostics.fixed_settings.embedding_dimension is None
    with pytest.raises(ValueError):
        li.calibrate(x, catalog, discovery=restored, **OPTIONS)
    with pytest.raises(ValueError):
        li.calibrate(X[:,KEEP], catalog, pass_name="cleaned", discovery=restored, **OPTIONS)
    changed = X.copy()
    changed[0,1] += 1
    with pytest.raises(ValueError):
        li.calibrate(co.Matrix(changed, rows, cols), catalog, pass_name="cleaned",
                     discovery=restored, **OPTIONS)
    bad_W = w.values.copy()
    bad_W[0,0] = np.nextafter(bad_W[0,0], 0.)
    with pytest.raises(ValueError):
        li.calibrate(x, catalog, diagnostics=diagnostics, pass_name="cleaned",
                     W=co.Matrix(bad_W, rows), **OPTIONS)
    with pytest.raises(ValueError):
        li.calibrate(x, catalog, diagnostics=diagnostics, pass_name="cleaned",
                     W=w, H=co.Matrix(h.values, cols=["a","b","c"]), **OPTIONS)
    assert len(calls) == 5


def test_custom_metric_roundtrip_and_nondefault_settings(tmp_path):
    def metric(population, factor):
        diff = population[:, :, None] - population[:, None, :]
        return factor*np.sqrt((diff**2).sum(axis=0))
    distance = co.GapMetric("test", "1", {"factor": 2}, metric)
    result = co.discover(X, max_rank=2, seed=2**64-1, replicates=1, max_iter=2,
                         bootstrap=False, embedding_dimension=3, tolerance=0.,
                         filter=None, burden_multiplier=3., gap_distance=distance)
    restored = co.load(co.save(result, tmp_path/"custom"))
    calibration = li.calibrate(X, C, discovery=restored, **OPTIONS)
    calibration = li.load(li.save(calibration, tmp_path / "calibrated"))
    assert calibration.seed == 2**64-1
    assert calibration.diagnostics.observed_settings.gap_distance.parameters.factor == ("int", 2)
    s = calibration.diagnostics.fixed_settings
    assert s.embedding_dimension == 3 and s.burden_multiplier == 3 and s.filter is None
    assert not s.bootstrap and s.tolerance == 0
    assert s.gap_distance == "cosine"


def test_bad_diagnostics_and_combination():
    r = experiment()
    x = li.calibrate(X, C, discovery=r, pass_name="initial", mode="matching", **OPTIONS)
    y = li.calibrate(X, C, discovery=experiment(), pass_name="cleaned", **OPTIONS)
    with pytest.raises(ValueError):
        li.combine_passes(x,y)
    d = r.diagnostics
    for bad in (co.Record(d, seed=2**64), co.Record(d, completed=False),
                co.Record(d, initial=None), co.Record(d, cleaned=None),
                co.Record(d, settings=co.Record(d.settings, replicates=3))):
        with pytest.raises(ValueError):
            li.calibrate(X, C, W=r.final.W, diagnostics=bad, pass_name="cleaned",
                         seed=1, **OPTIONS)


def test_complete_and_standalone_metric_equivalence(tmp_path):
    from cornetto.selection import distances

    def weighted(P, weights, lookup, extra):
        assert weights.dtype == np.float32 and extra.shape == (0, 2)
        return distances(P * weights[:, None])

    metric = co.GapMetric("weighted-cos", "1",
                          {"weights": np.ones(2, dtype=np.float32),
                           "lookup": {1: True, "$mapping": 1}, "extra": np.ones((0, 2))}, weighted)
    run = co.discover_cohort(X, max_rank=2, replicates=2, max_iter=3,
                             min_iter=2, check_interval=1, seed=ROOT, gap_distance=metric,
                             draws=dict(initial=controlled(4), cleaned=controlled(3)))
    path = co.save(run, tmp_path / "weighted")
    bundle, standalone = co.load(path), co.load_diagnostics(path/"diagnostics.json")
    params = run.initial.settings.gap_distance.parameters
    assert params.weights[1:3] == (np.dtype("float32").str, (2,))
    assert params.extra[2] == (0, 2)
    assert params.lookup[1][1] != params.lookup[1]["$mapping"]
    for complete in (run, bundle):
        paired = li.calibrate_cohort(X, C, discovery=complete, **OPTIONS)
        first = li.calibrate(X, C, W=run.initial.W, diagnostics=standalone,
                             pass_name="initial", mode="matching", **OPTIONS)
        second = li.calibrate(X, C, W=run.cleaned.W, diagnostics=standalone,
                              pass_name="cleaned", **OPTIONS)
        for one, two in [(first, paired.cleaned), (paired.initial, second)]:
            assert li.combine_passes(one, two).removed_panels == paired.removed_panels
    assert bundle.initial.settings == standalone.initial.settings == run.initial.settings
    assert bundle.initial.settings.gap_distance.parameters == params
    # The same experiment ID cannot make different historical parameters agree.
    weights = co.Record(params, weights=("array", np.dtype("float32").str, (2,), (1., 2.)))
    altered = co.Record(standalone.settings.gap_distance, parameters=weights)
    settings = co.Record(standalone.settings, gap_distance=altered)
    changed = co.Record(standalone.cleaned, settings=settings)
    with pytest.raises(ValueError, match="cohort settings"):
        co.verify(X, W=run.cleaned.W, diagnostics=co.Record(standalone, cleaned=changed),
                  pass_name="cleaned")
    independent = li.calibrate(X, C, W=run.cleaned.W, diagnostics=changed,
                               pass_name="cleaned", **OPTIONS)
    with pytest.raises(ValueError, match="different screened"):
        li.combine_passes(first, independent)


@pytest.mark.parametrize("named", [True, False])
def test_source_positions_through_calibration(tmp_path, named):
    names = ("Z", "B", 1, "1") if named else None
    x = co.Matrix(X, cols=names, positions=(10, 20, 30, 40))
    run = experiment(x)
    restored = co.load(co.save(run, tmp_path/"observed"))
    a = li.calibrate_cohort(x, C, discovery=restored, **OPTIONS)
    assert a.removed_panels[0].position == 20
    assert a.cleaned.positions == (10, 30, 40)
    selected = co.Matrix(X[:, KEEP], cols=("Z", 1, "1") if named else None,
                         positions=(10, 30, 40))
    sub = li.calibrate(selected, C, discovery=run, pass_name="cleaned", **OPTIONS)
    assert sub.diagnostics.verification == "selected"
    assert sub.refit_cutoff == a.cleaned.refit_cutoff
    assert sub.refitting.trials[0].child_seed == a.cleaned.refitting.trials[0].child_seed
    assert li.combine_passes(a.initial, sub).removed_panels == a.removed_panels
    assert co.read_matrix(tmp_path/"observed"/"cleaned-exposures.tsv").positions == (10, 30, 40)
    with pytest.raises(ValueError):
        li.calibrate(co.Matrix(X, cols=names, positions=(11, 22, 33, 44)), C, discovery=run,
                     pass_name="cleaned", **OPTIONS)


def test_single_verification_and_combination_integrity(monkeypatch):
    run = experiment()
    original = co.verify_cohort
    checks = []

    def verify(*args, **kwargs):
        checks.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(co, "verify_cohort", verify)
    monkeypatch.setattr(co, "verify", lambda *a, **kw: pytest.fail("repeated verification"))
    a = li.calibrate_cohort(X, run.initial.W, discovery=run, **OPTIONS)
    assert len(checks) == 1
    assert a.cleaned.active_panel == (0,) and a.removed_panels[0].panel == (0, 1)
    for altered in (li.Record(a.cleaned, active_panel=()),
                    li.Record(a.cleaned, positive_trainers=(0,)),
                    li.Record(a.cleaned, refitting=li.Record(a.cleaned.refitting, winner=1)),
                    li.Record(a.cleaned, diagnostics=li.Record(a.cleaned.diagnostics,
                                                              verification="unverified"))):
        with pytest.raises(ValueError):
            li.combine_passes(a.initial, altered)
    for counts in (None, (False,), (4,), (0,)):
        changed = li.Record(a.cleaned, positive_trainers=counts,
                            diagnostics=li.Record(a.cleaned.diagnostics, positive_trainers=counts))
        with pytest.raises(ValueError):
            li.combine_passes(a.initial, changed)
    altered_match = li.Record(a.initial.match, direct=((), ()))
    with pytest.raises(ValueError):
        li.combine_passes(li.Record(a.initial, match=altered_match), a.cleaned)


def test_reject_contradictions_before_search(monkeypatch):
    import libretto.calibration as cal
    x = np.array([[6, 2], [2, 6]])
    samples = [x, [[6, 4], [2, 4]], [[7, 7], [1, 1]]]
    fits = {(1, i): dict(bootstrap=s, U=[[0]], V=[[0], [0]]) for i, s in enumerate(samples)}
    r = co.discover(x, max_rank=1, initialization="flat", replicates=3, seed=0,
                    max_iter=3, min_iter=2, check_interval=1, draws={"fits": fits})
    monkeypatch.setattr(cal._Experiment, "search", lambda *a: pytest.fail("unexpected search"))
    for changes in ({"filter": None}, {"filter_multiplier": 100}):
        d = co.Record(r.diagnostics, settings=co.Record(r.settings, **changes))
        with pytest.raises(ValueError):
            li.calibrate(x, np.eye(2), W=r.W, diagnostics=d, **OPTIONS)


def test_changed_draws_share_inputs_but_not_execution():
    a = experiment()
    changed = controlled(3)
    for draw in changed["fits"].values():
        draw["bootstrap"] = np.full((2, 3), 2)
    b = co.discover_cohort(X, max_rank=2, replicates=2, max_iter=3,
                           min_iter=2, check_interval=1, seed=ROOT,
                           draws=dict(initial=controlled(4), cleaned=changed))
    assert a.removed == b.removed and a.initial.settings == b.initial.settings
    np.testing.assert_array_equal(a.initial.W, b.initial.W)
    assert not np.array_equal(a.cleaned.W, b.cleaned.W)
    catalog = [[.75, .5], [.25, .5]]
    first = li.calibrate_cohort(X, catalog, discovery=a, **OPTIONS)
    second = li.calibrate_cohort(X, catalog, discovery=b, **OPTIONS)
    assert first.removed_panels[0].panel == (0, 1)
    assert second.removed_panels[0].panel == (1,)
    one, two = first.initial, second.cleaned
    with pytest.raises(ValueError, match="different screened"):
        li.combine_passes(one, two)
    # A substituted history now agrees locally. The other source still
    # records a different cleaned profile for that same execution.
    changed_history = co.Record(b.cleaned.diagnostics, history=a.diagnostics.history)
    alias = li.calibrate(X, catalog, W=b.cleaned.W, diagnostics=changed_history,
                         pass_name="cleaned", **OPTIONS)
    with pytest.raises(ValueError, match="conflicting observed cleaned"):
        li.combine_passes(one, alias)


def test_calibration_uses_one_observed_warning_and_provenance(monkeypatch):
    import libretto.fitting as fitting
    labels = [a + "[" + b + ">" + c + "]" + d
              for a in "ACGT" for b in "CT" for c in "ACGT" if b != c for d in "ACGT"]
    labels[-1] = "custom"
    counts = co.Matrix(np.eye(96, 1)*100, rows=labels, channel_system="SBS96")
    observed = co.discover(counts, seed=0, replicates=1, max_iter=1, max_rank=1)
    catalog = li.Matrix(np.eye(96, 1), rows=labels, cols=["A"])
    def unexpected(*args):
        pytest.fail("trial collected metadata again")
    monkeypatch.setattr(fitting, "provenance", unexpected)
    monkeypatch.setattr(fitting, "fingerprint", unexpected)
    a = li.calibrate(counts, catalog, discovery=observed, grid=[.0001, .001, .01])
    assert sum(w.get("kind") == "partial_labels" for w in a.warnings) == 1
    assert a.match.diagnostics.catalog == a.diagnostics.catalog
    assert a.match.diagnostics.input == a.diagnostics.profiles
    assert a.match.diagnostics.producer == a.diagnostics.producer


def test_two_pass_cli_and_independent_diagnostics(tmp_path):
    from libretto.cli import main
    from intermezzo.storage import write_table

    source = co.save(experiment(), tmp_path / "observed")
    for name, values in (("counts", X), ("catalog", C)):
        write_table(tmp_path / (name + ".tsv"), values, range(2), range(values.shape[1]),
                    row_named=False, col_named=False)
    inputs = ["--counts", str(tmp_path / "counts.tsv"), "--catalog", str(tmp_path / "catalog.tsv")]
    options = [*inputs, "--no-cleanup", "--grid", "0.001"]
    path = tmp_path / "both"
    main(["calibrate-cohort", *options, "--discovery", str(source), "--out", str(path)])
    both = li.load(path)
    passes = []
    for name, mode in (("initial", "matching"), ("cleaned", "full")):
        main(["calibrate", *options, "--pass", name, "--mode", mode,
              "--profiles", str(source / f"{name}-profiles.tsv"),
              "--exposures", str(source / f"{name}-exposures.tsv"),
              "--diagnostics", str(source / "diagnostics.json"), "--out", str(tmp_path / name)])
        passes.append(li.load(tmp_path / name))
        assert passes[-1].diagnostics.checked == ("X", "W", "H")
        assert passes[-1].matching == both[name].matching
        assert passes[-1].refitting == both[name].refitting
    assert li.combine_passes(*passes).removed_panels == both.removed_panels
    for choice in ("active", "complete"):
        main(["refit", *inputs, "--panel", choice, "--calibration", str(path),
              "--draws", "0", "--out", str(tmp_path / choice)])
        result = li.load(tmp_path / choice)
        assert result.cutoff == both.final.refit_cutoff
        np.testing.assert_array_equal(result.H, X)


def test_conflicting_named_sources_and_local_metadata(tmp_path):
    run = experiment()
    pair = li.calibrate_cohort(X, C, discovery=run, **OPTIONS)
    # Replacing only a local claim must fail even if both cohorts are intact.
    first, second = pair.initial, pair.cleaned
    d = second.diagnostics
    changed_catalog = li.calibrate(X, C[:, ::-1], discovery=run, pass_name="cleaned", **OPTIONS)
    with pytest.raises(ValueError, match="catalog"):
        li.combine_passes(first, changed_catalog)
    for changes in [dict(history=li.Record(d.history, experiment_id="other")),
                    dict(profiles=first.diagnostics.profiles), dict(counts=first.diagnostics.counts),
                    dict(observed_workers=d.observed_workers+1), dict(observed_seed=d.observed_seed+1),
                    dict(burdens=(5, 4, 4))]:
        altered = li.Record(second, diagnostics=li.Record(d, **changes))
        with pytest.raises(ValueError):
            li.combine_passes(first, altered)
        with pytest.raises(ValueError):
            li.save(altered, tmp_path / "bad")
    # In each direction the two local claims agree with their own sources.
    # The other pass in the full cohort contradicts its standalone counterpart.
    for name, unused in (("initial", "cleaned"), ("cleaned", "initial")):
        full = pair[name]
        source = full.diagnostics.observed
        altered = li.Record(source, **{unused: li.Record(source[unused], W_id="0"*64)})
        full = li.Record(full, diagnostics=li.Record(full.diagnostics, observed=altered))
        single = li.calibrate(X, C, discovery=run[unused], pass_name=unused,
                              mode=pair[unused].mode, workers=2, **OPTIONS)
        with pytest.raises(ValueError, match=f"conflicting observed {unused}"):
            li.combine_passes(**{name: full, unused: single})
        good = li.combine_passes(**{name: pair[name], unused: single})
        assert good.removed_panels == pair.removed_panels
        historical = single.diagnostics.observed
        changed = li.Record(historical, workers=2)
        wrong = li.Record(single, diagnostics=li.Record(single.diagnostics,
                                                       observed=changed, observed_workers=2))
        with pytest.raises(ValueError, match="different screened"):
            li.combine_passes(**{name: pair[name], unused: wrong})


def test_reject_altered_matches_or_suggestions(tmp_path):
    import json

    run = experiment()
    pair = li.calibrate_cohort(X, run.initial.W, discovery=run, **OPTIONS)
    assert pair.initial.panel == (0, 1) and pair.cleaned.active_panel == (0,)
    assert pair.removed_panels[0].panel == (0, 1)
    matched = pair.initial.match
    direct = matched.direct[::-1]
    match = li.Record(matched, direct=direct, diagnostics=li.Record(matched.diagnostics, direct=direct))
    first = li.Record(pair.initial, match=match, diagnostics=li.Record(pair.initial.diagnostics,
                                                                       match=match.diagnostics))
    with pytest.raises(ValueError):
        li.combine_passes(first, pair.cleaned)
    with pytest.raises(ValueError):
        li.save(first, tmp_path / "invalid")
    panels = (li.Record(pair.removed_panels[0], panel=(0,)),)
    altered = li.Record(pair, removed_panels=panels, diagnostics=li.Record(pair.diagnostics,
                                                                          removed_panels=panels))
    with pytest.raises(ValueError):
        li.save(altered, tmp_path / "wrong")
    saved = li.save(pair, tmp_path / "control")
    restored = li.load(saved)
    fit = li.refit(X[:, 1], run.initial.W, panel=restored.removed_panels[0].panel,
                   cutoff=restored.cleaned.refit_cutoff, draws=0)
    profile = run.initial.W[:, 1]
    projected = (X[:, 1] @ profile) / (profile @ profile)
    np.testing.assert_allclose(fit.H[:, 0], [0, projected], rtol=1e-12)
    path = saved / "diagnostics.json"
    data = json.loads(path.read_text())
    data["removed_panels"][0]["panel"] = [0]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="recipient"):
        li.load_diagnostics(path)


def test_invalid_cleaned_pass_fails_before_either_search(monkeypatch):
    from libretto import calibration

    run = experiment()
    d = run.diagnostics
    bad = co.Record(run, diagnostics=co.Record(d, cleaned=co.Record(d.cleaned, rank=0)))

    def unexpected(*args, **kwargs):
        pytest.fail("started calibration with invalid cleaned evidence")

    monkeypatch.setattr(calibration._Experiment, "search", unexpected)
    monkeypatch.setattr(calibration, "_observed", unexpected)
    monkeypatch.setattr(calibration, "_simulate", unexpected)
    monkeypatch.setattr(co, "discover", unexpected)
    with pytest.raises(ValueError, match=r"cleaned pass.*rank"):
        li.calibrate_cohort(X, C, discovery=bad, **OPTIONS)
