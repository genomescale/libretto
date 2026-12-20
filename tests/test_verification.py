"""Independent checks of the two-pass example and its decision evidence (§11)."""
import numpy as np
import pytest

import libretto as li

X = np.array([[3, 1, 3, 3], [1, 3, 1, 1]])
# K=1 initially matches the almost-flat reference. The two other references
# give a lower penalized score. Both cleaned panels then tie.
CATALOG = np.array([[.435, .75, .25], [.565, .25, .75]])
KEEP = (0, 2, 3)
ROOT = 2**63 + 1


def experiment(x=X, *, last=False, change_cleaned=False):
    """Use all eight supplied fits and the same catalog in both passes."""
    draws = {}
    for name, n in (("initial", 4), ("cleaned", 3)):
        fits = {}
        for rank in (1, 2):
            if name == "initial":
                counts = np.full((2, n), 2)
                P = [[.5], [.5]] if rank == 1 else np.array([[49, 15], [15, 49]]) / 64
            else:
                counts = np.full((2, n), 2) if change_cleaned else X[:, KEEP]
                P = X[:, KEEP[:rank]] / 4
            for r in range(2):
                fits[rank, r] = dict(bootstrap=counts)
                if rank > 1:
                    fits[rank, r].update(P=P, U=np.zeros((rank, rank)), V=np.zeros((n, rank)))
        draws[name] = dict(fits=fits)
    return li.analyze(X[:, [0, 2, 3, 1]] if last else x, screen=True, catalog=CATALOG,
                              draws=draws, seed=ROOT, starts=1, max_medoids=0,
                              max_rank=2, replicates=2, min_iter=2, max_iter=3, check_interval=1)


@pytest.fixture(scope="module")
def run():
    return experiment()


def test_specification_two_pass(run, tmp_path):
    result = li.load(li.save(run, tmp_path/"observed"))
    d = li.load_diagnostics(tmp_path/"observed"/"diagnostics.json")
    assert result.initial.rank == 2 and result.cleaned.rank == 1
    assert [(r.position, r.components) for r in d.history.removed] == [(1, (1,))]
    assert result.cleaned.positions == KEEP
    for observed in (d.initial, d.cleaned):
        assert all(f.iterations == (0 if rank.rank == 1 else 2) and f.converged for rank in observed.ranks
                   for f in rank.replicates)
        assert all(rank.retained == (0, 1) for rank in observed.ranks)
    assert tuple(row.panel for row in d.initial.ranks) == ((0,), (1, 2))
    def kl(p):
        return p * np.log(p / .435) + (1 - p) * np.log((1 - p) / .565)
    np.testing.assert_allclose(d.initial.selection.scores, [.004 + (3 * kl(.75) + kl(.25)) / 4, .007])
    np.testing.assert_allclose(d.cleaned.selection.scores, [.004, .004], atol=1e-14)
    np.testing.assert_allclose(result.initial.H, np.array([[66, 2, 66, 66], [2, 66, 2, 2]])/17)
    np.testing.assert_array_equal(result.initial.refit.E, [[0, 0, 0, 0], [4, 0, 4, 4], [0, 4, 0, 0]])
    np.testing.assert_allclose(result.cleaned.W, [[.75], [.25]])
    np.testing.assert_allclose(result.cleaned.H, [[4, 4, 4]])
    both = li.verify_analysis(X, analysis=result)
    assert both.initial.seed == both.cleaned.seed == ROOT
    assert both.initial.scope == both.cleaned.scope == "full"
    assert both.initial.checked == both.cleaned.checked == ("X", "W", "H")
    assert both.cleaned.history.experiment_id == run.diagnostics.history.experiment_id
    assert li.verify(X, diagnostics=d, W=result.final.W, pass_name="cleaned").rank == 1
    with pytest.raises(ValueError, match="pass_name"):
        li.verify(X, analysis=result)


def test_mad_and_single_rank_selection():
    data = np.array([[6, 2], [2, 6]])
    samples = [data, [[6, 4], [2, 4]], [[7, 7], [1, 1]]]
    fits = {(1, i): dict(bootstrap=s) for i, s in enumerate(samples)}
    r = li.analyze(data, catalog=[[.8, .2], [.2, .8]], max_rank=1,
                    replicates=3, seed=0, max_iter=3, min_iter=2, check_interval=1, draws={"initial": {"fits": fits}}).final
    assert li.verify(data, analysis=r).rank == 1
    d = r.diagnostics
    bad = li.Record(d, settings=li.Record(d.settings, filter_multiplier=100))
    with pytest.raises(ValueError, match="filter|retained"):
        li.verify(data, W=r.W, diagnostics=bad)
    for change in (dict(rule="unknown"), dict(scores=(0.,)), dict(boundary="upper")):
        bad = li.Record(d, selection=li.Record(d.selection, **change))
        with pytest.raises(ValueError, match="selection"):
            li.verify(data, W=r.W, diagnostics=bad)


def test_filter_evidence():
    r = li.analyze(X, catalog=CATALOG, seed=1, max_rank=1, max_iter=3, replicates=3).final
    d, row = r.diagnostics, r.diagnostics.ranks[0]
    assert li.verify(X, analysis=r).rank == 1
    for changed in (li.Record(row, retained=tuple(reversed(row.retained))),
                    li.Record({k: v for k, v in row.items() if k != "filter_evidence"}),
                    li.Record(row, filter_evidence=li.Record(row.filter_evidence, applied="yes"))):
        with pytest.raises(ValueError):
            li.verify(X, diagnostics=li.Record(d, ranks=[changed]), W=r.W)


@pytest.mark.parametrize("change", [
    dict(silhouettes=[np.nan, 1.]), dict(groups=((0, 1), (1, 2))),
    dict(supports=[3, 1]), dict(pooled_silhouette=.5), dict(mean_silhouette=.4),
    dict(min_silhouette=.2), dict(retained_fraction=.3),
    dict(refit_objectives=[1.]), dict(refit_objectives=[0., 0., 0., 0.]), dict(retained_converged=1),
    dict(embedding_dimension=5), dict(retained=[0]), dict(converged=1),
])
def test_rank_evidence(run, change):
    d = run.initial.diagnostics
    bad = li.Record(d, ranks=(d.ranks[0], li.Record(d.ranks[1], **change)))
    with pytest.raises(ValueError):
        li.verify(X, diagnostics=bad, W=run.initial.W, pass_name="initial")


def test_stopping_and_alignment_evidence(run):
    d = run.initial.diagnostics
    for change in (dict(max_iter=1), dict(min_iter=3), dict(check_interval=3), dict(tolerance=0.)):
        bad = li.Record(d, settings=li.Record(d.settings, **change))
        with pytest.raises(ValueError, match="replicate|stopping"):
            li.verify(X, diagnostics=bad, W=run.initial.W, pass_name="initial")

    # Covers the entire pooled population, but not one component from each fit.
    row = li.Record(d.ranks[1], groups=((0, 1), (2, 3)))
    bad = li.Record(d, ranks=(d.ranks[0], row))
    with pytest.raises(ValueError, match="alignment"):
        li.verify(X, diagnostics=bad, W=run.initial.W, pass_name="initial")


def test_selection_summary(run):
    d = run.initial.diagnostics
    for change in (dict(specimen_limit=True),
                   dict(scores=(0., 1.)), dict(panel_cost=(0., 0.)),
                   dict(selected_rank=1), dict(rule="unknown")):
        bad = li.Record(d, selection=li.Record(d.selection, **change))
        with pytest.raises(ValueError):
            li.verify(X, diagnostics=bad, W=run.initial.W, pass_name="initial")


def test_verify_every_supplied_pass(run):
    d = run.diagnostics
    for which in ("initial", "cleaned"):
        other = "cleaned" if which == "initial" else "initial"
        swapped = li.Record(run[which], H=run[which].H + 1)
        with pytest.raises(ValueError, match="exposures"):
            li.verify(X, analysis=li.Record(run, **{which: swapped}), pass_name=other)
        totals = [5]*len(d[which].specimens)
        bad_burdens = li.Record(d[which], burdens=totals, refit=li.Record(d[which].refit, totals=totals))
        with pytest.raises(ValueError, match="burden"):
            li.verify(X, W=run[other].W, diagnostics=li.Record(d, **{which: bad_burdens}),
                      pass_name=other)
        bad = li.Record(run[which], diagnostics=li.Record(d[which], ranks=()))
        with pytest.raises(ValueError, match="grid"):
            li.verify(X, analysis=li.Record(run, **{which: bad}), pass_name=other)
    with pytest.raises(ValueError, match="pass"):
        li.verify_analysis(X, analysis=li.Record(run, final=run.initial))


def test_cleaned_pass_requires_the_same_catalog(run):
    d = run.diagnostics
    other = li.fingerprint(li.Matrix(CATALOG[:, ::-1]))
    changed = li.Record(d.cleaned, match=li.Record(d.cleaned.match, catalog_id=other),
                        refit=li.Record(d.cleaned.refit, catalog_id=other))
    with pytest.raises(ValueError, match="inconsistent cohort catalog"):
        li.verify(X, W=run.initial.W, diagnostics=li.Record(d, cleaned=changed), pass_name="initial")


def test_changed_cleaned_draws_are_a_distinct_experiment(run):
    other = experiment(change_cleaned=True)
    assert run.seed == other.seed and run.removed == other.removed
    np.testing.assert_array_equal(run.initial.W, other.initial.W)
    np.testing.assert_allclose(other.cleaned.W, [[.5], [.5]])
    a, b = run.diagnostics.history, other.diagnostics.history
    assert a.experiment_id != b.experiment_id
    assert li.Record(a, experiment_id=b.experiment_id) == b
    mixed = li.Record(run.diagnostics, cleaned=other.cleaned.diagnostics)
    with pytest.raises(ValueError, match="history"):
        li.verify(X, W=other.cleaned.W, diagnostics=mixed, pass_name="cleaned")


def test_screen_trace_without_exposures(run):
    d = run.diagnostics
    a, b = d.screen.evidence
    test, = b.tests
    for change in (dict(initial_gini=0., stop="gate"), dict(stop="gate"),
                   dict(tests=[test, test]), dict(tests=[]),
                   dict(tests=[li.Record(test, decrease=.05)]),
                   dict(tests=[li.Record(test, gini=None)])):
        bad = li.Record(d.screen, evidence=(a, li.Record(b, **change)))
        with pytest.raises(ValueError, match="screen"):
            li.verify(X, diagnostics=li.Record(d, screen=bad), W=run.final.W, pass_name="cleaned")
    for change in (dict(gate=.64), dict(decrease=.04), dict(fraction=.21), dict(limit=2),
                   dict(proposed=()), dict(outcome="no proposals")):
        bad = li.Record(d.screen, **change)
        with pytest.raises(ValueError, match="screen"):
            li.verify(X, diagnostics=li.Record(d, screen=bad), W=run.final.W, pass_name="cleaned")


def test_screen_trace_against_exposures(run):
    d = run.diagnostics
    a, b = d.screen.evidence
    changed = li.Record(d.screen, evidence=(li.Record(a, initial_gini=.5), b))
    bad = li.Record(run, diagnostics=li.Record(d, screen=changed))
    with pytest.raises(ValueError, match="screen"):
        li.verify(X, analysis=bad, pass_name="cleaned")


def test_standalone_cleaned_history(run):
    d = run.cleaned.diagnostics
    subset = li.Matrix(X[:, KEEP], positions=KEEP)
    changed = li.Record(d.history, initial_rank=3, initial_components=(0, 1, 2))
    with pytest.raises(ValueError, match="initial rank"):
        li.verify(subset, W=run.final.W, diagnostics=li.Record(d, history=changed), pass_name="cleaned")
    d = li.Record(d, history={k: v for k, v in d.history.items() if k != "initial_id"})
    assert li.verify(subset, W=run.final.W, diagnostics=d, pass_name="cleaned").scope == "selected"
    with pytest.raises(ValueError):
        li.verify(X, W=run.final.W, diagnostics=d, pass_name="cleaned")


@pytest.mark.parametrize("cols", [None, ("Z", "B", 1, "1")])
def test_positions_across_population_changes(cols, tmp_path):
    positions, survivors = (10, 20, 30, 40), (10, 30, 40)
    x = li.Matrix(X, cols=cols, positions=positions)
    result = experiment(x)
    assert result.initial.positions == positions and result.final.positions == survivors
    assert result.removed[0].position == 20 and result.removed[0].specimen == x.cols[1]
    assert result.diagnostics.screen.evidence[1].tests[0].position == 20
    out = li.save(result, tmp_path/"discovery")
    h = li.read_matrix(out/"cleaned_exposures.tsv")
    assert h.positions == survivors and h.cols == result.final.specimens
    d = li.load_diagnostics(out/"diagnostics.json")
    assert d.history.original_positions == positions
    full = li.verify_analysis(x, analysis=li.load(out)).cleaned
    assert full.X.cols == h.cols and full.positions == survivors
    args = dict(W=result.final.W, H=h, diagnostics=d, pass_name="cleaned")
    selected = li.Matrix(X[:, KEEP], cols=h.cols if cols else None, positions=survivors)
    assert li.verify(selected, **args).scope == "selected"
    if cols:
        assert li.verify(li.Matrix(X[:, KEEP], cols=h.cols), **args).scope == "selected"
    for bad in (li.Matrix(X, cols=cols, positions=(11, 22, 33, 44)),
                li.Matrix(X[:, KEEP], cols=h.cols if cols else None, positions=(10, 30, 41))):
        with pytest.raises(ValueError):
            li.verify(bad, **args)
    with pytest.raises(ValueError):
        li.verify(x, **(args | dict(H=li.Matrix(h.values, cols=h.cols if cols else None,
                                               positions=(10, 20, 30)))))


def test_initial_positions_increasing():
    x = li.Matrix(X, positions=(2, 3, 1, 4))
    for screen in (False, True):
        with pytest.raises(ValueError, match="positions"):
            li.analyze(x, screen=screen, catalog=CATALOG, min_rank=1, max_rank=1, replicates=1, max_iter=1)


def test_trailing_removal_still_requires_positions():
    run = experiment(last=True)
    positions = (0, 1, 2)
    assert run.removed[0].position == 3
    args = dict(W=run.final.W, diagnostics=run.diagnostics, pass_name="cleaned")
    x = li.Matrix(X[:, KEEP], positions=positions)
    assert li.verify(x, H=li.Matrix(run.final.H, positions=positions), **args).scope == "selected"
    with pytest.raises(ValueError, match="exposure"):
        li.verify(x, H=run.final.H, **args)
    with pytest.raises(ValueError, match="positions"):
        li.verify(X[:, KEEP], **args)


def test_equal_ratios_survive_standalone_trace_check(tmp_path):
    # Sequential binary64 accumulation can put a true zero Gini just below zero.
    x = np.tile([[3], [1]], (1, 5))
    r = li.analyze(x, screen=True, catalog=CATALOG, max_rank=1, max_iter=1, replicates=1, seed=3)
    d = li.load_diagnostics(li.save(r, tmp_path/"equal")/"diagnostics.json")
    assert d.screen.evidence[0].stop == "gate"
    assert li.verify(x, diagnostics=d, W=r.initial.W).scope == "full"
    assert li.verify_analysis(x, analysis=r).cleaned is None


@pytest.mark.parametrize("key", ["methods", "generator", "sampling", "ordering", "streams"])
def test_cohort_header_conventions(run, key):
    bad = li.Record(run.diagnostics, **{key: "unknown"})
    with pytest.raises(ValueError, match="convention"):
        li.verify(X, W=run.final.W, diagnostics=bad, pass_name="cleaned")


def test_named_single_pass_and_screen_with_source_positions(tmp_path):
    x = li.Matrix(X, cols=(2, "2", "Z", "B"), positions=(10, 20, 30, 40))
    r = li.analyze(x, catalog=CATALOG, seed=2, max_rank=1, max_iter=2, replicates=1).final
    path = li.save(r, tmp_path/"single")
    h = li.read_matrix(path/"exposures.tsv")
    assert h.cols == r.specimens and h.positions == x.positions
    obs = li.verify(li.Matrix(X, cols=x.cols), W=r.W, H=h, diagnostics=r.diagnostics)
    assert obs.positions == obs.X.positions == x.positions
    screen = li.screen(x, [[1, 100, 1, 1]])
    assert screen.proposed[0].position == 20 and screen.proposed[0].specimen == "2"


def test_typed_indices_and_control_flags(run):
    d = run.initial.diagnostics
    for changed in (dict(selected_rank=True), dict(panel_cost=True),
                    dict(specimen_limit=0), dict(tested_ranks=(True, 2))):
        with pytest.raises(ValueError):
            li.verify(X, diagnostics=li.Record(d, selection=li.Record(d.selection, **changed)),
                      W=run.initial.W, pass_name="initial")


@pytest.mark.parametrize("change", [
    dict(fits=((True, 0, ("U",)),)), dict(fits=((1, False, ("P",)),)),
    dict(fits=((0, 0, ()),)), dict(fits=((2, 2, ("U",)),)),
    dict(fits=((2, 0, ("P",)), (2, 0, ("V",)))),
    dict(fits=((1, 0, ("P", "P")),)), dict(fits=((1, 1, ("p",)),)),
    dict(references=()), dict(extra=()),
])
def test_supplied_draw_declarations(run, change):
    d = run.initial.diagnostics
    altered = li.Record(d, supplied=li.Record(d.supplied, **change))
    with pytest.raises(ValueError, match="initial pass"):
        li.verify(X, diagnostics=altered, W=run.initial.W, pass_name="initial")


def test_bootstrap_declaration_and_eligibility(run):
    d = run.initial.diagnostics
    disabled = li.Record(d, settings=li.Record(d.settings, bootstrap=False))
    with pytest.raises(ValueError, match="bootstrap"):
        li.verify(X, W=run.initial.W, diagnostics=disabled, pass_name="initial")
    fixed = li.analyze(X, catalog=CATALOG, min_rank=2, max_rank=2, bootstrap=False,
                        seed=1, max_iter=1, replicates=1).final
    assert li.verify(X, analysis=fixed).rank == 2


@pytest.mark.parametrize("x, valid", [
    ([[.1, .2], [.2, .1]], False), ([[2**63, 1], [0, 1]], False),
    ([[.1, 1], [.2, 1]], True),
])
def test_recorded_bootstrap_trials(x, valid):
    r = li.analyze(x, catalog=CATALOG, bootstrap=False, seed=2, max_rank=1, replicates=1, max_iter=1).final
    assert li.verify(x, analysis=r).scope == "full"
    d = li.Record(r.diagnostics, settings=li.Record(r.settings, bootstrap=True))
    # Without supplied draws the marker cannot establish which mode ran.
    if valid:
        assert li.verify(x, W=r.W, diagnostics=d).scope == "full"
    else:
        with pytest.raises(ValueError, match="trial|bootstrap"):
            li.verify(x, W=r.W, diagnostics=d)


@pytest.mark.parametrize("name", ["initial", "cleaned"])
def test_failures_identify_the_pass_and_fit(run, name):
    d = run.diagnostics
    observed = d[name]
    row = observed.ranks[1]
    bad_fit = li.Record(row.replicates[1], total_error=1e120)
    for changed, expected in [
        (li.Record(row, total_error=1e120), "rank 2.*total"),
        (li.Record(row, replicates=(row.replicates[0], bad_fit)), "rank 2.*replicate 1.*total"),
    ]:
        altered = li.Record(observed, ranks=(observed.ranks[0], changed))
        with pytest.raises(ValueError, match=f"{name} pass.*{expected}"):
            li.verify(X, diagnostics=li.Record(d, **{name: altered}),
                      W=run.initial.W, pass_name="initial")
    with pytest.raises(ValueError, match=f"{name} pass.*exposures"):
        li.verify_analysis(X, analysis=li.Record(run, **{name: li.Record(run[name], H=run[name].H+1)}))


def test_total_error_reduction_does_not_require_pairwise_identity():
    from libretto.verification import _check_errors

    errors = np.r_[1., np.full(4096, 2.**-54)]
    sequential = np.add.accumulate(errors)[-1].item()
    assert sequential != errors.sum()
    for total in (sequential, errors.sum().item()):
        _check_errors(errors, total, len(errors))
    with pytest.raises(ValueError, match="total"):
        _check_errors(errors, 1.01, len(errors))


def test_incompatible_and_compatible_producers(run):
    r = run.initial
    d = r.diagnostics

    def produced_by(**changes):
        producer = li.Record(d.producer, **changes)
        return li.Record(d, producer=producer, match=li.Record(d.match, producer=producer),
                         refit=li.Record(d.refit, producer=producer))

    with pytest.raises(ValueError, match="arithmetic"):
        li.verify(X, W=r.W, diagnostics=produced_by(arithmetic="unknown"), pass_name="initial")
    for bad in (produced_by(solver="nnls"), li.Record(d, solver="nnls")):
        with pytest.raises(ValueError, match="solver"):
            li.verify(X, W=r.W, diagnostics=bad, pass_name="initial")
    wrong = li.Record(d.match, methods={"match": "nnls"})
    with pytest.raises(ValueError, match="method"):
        li.verify(X, W=r.W, diagnostics=li.Record(d, match=wrong), pass_name="initial")
    altered = produced_by(python="another-build")
    checked = li.verify(X, W=r.W, diagnostics=altered, pass_name="initial")
    warning, = checked.warnings
    assert warning.kind == "version" and warning.observed == altered.producer
    assert warning.executing.python == d.producer.python


def test_methods_describe_only_the_operations_that_ran(run, tmp_path):
    assert "solver" not in li.provenance()
    for r, expected in [(li.refit(X, CATALOG), {"refit": "sparse_kl"}),
                        (li.match(X, CATALOG), {"match": "sparse_kl"}),
                        (li.screen(X, X), {"screen": "gini"})]:
        saved = li.load(li.save(r, tmp_path / r.operation))
        assert saved.diagnostics.methods == expected
        assert "solver" not in saved.diagnostics.producer
    d = li.load(li.save(run, tmp_path / "cohort")).diagnostics
    assert d.methods == {**d.initial.methods, "screen": "gini"}
    assert d.screen.methods == {"screen": "gini"}
    for observed in (d.initial, d.cleaned):
        assert observed.methods.rank_one == "pooled"
        assert observed.methods.fit == "cornet"
        assert "NNLS" in observed.methods.projection
        assert observed.methods.selection == "fully_penalized"
        assert "prediction" not in observed.methods
        assert observed.methods.match == observed.methods.refit == "sparse_kl"
        assert observed.match.methods == {"match": "sparse_kl"}
        assert observed.refit.methods == {"refit": "sparse_kl"}
    for k in (1, 2):
        r = li.analyze(X, catalog=CATALOG, min_rank=k, max_rank=k, max_iter=1, replicates=1, seed=2).final
        assert ("rank_one" in r.diagnostics.methods) == (k == 1)
        assert ("fit" in r.diagnostics.methods) == (k > 1)
    isolated = li.fit(X, 1, seed=2, max_iter=1)
    assert isolated.diagnostics.methods.fit == "cornet"
    assert set(isolated.diagnostics.methods) == {"fit", "projection"}


def test_same_panel_requires_identical_per_specimen_losses():
    x = np.array([[12, 7, 11, 31, 3], [9, 18, 7, 4, 3], [5, 9, 14, 3, 2], [8, 31, 5, 6, 19]])
    run = li.analyze(x, catalog=[[.6], [.25], [.1], [.05]], seed=46,
                      replicates=1, max_rank=2, max_iter=2).final
    d = run.diagnostics
    a, b = d.ranks
    assert a.panel == b.panel
    losses = np.array(b.refit_objectives)
    losses[:2] = losses[:2][::-1]
    assert losses[0] != losses[1] and losses.mean() == pytest.approx(np.mean(a.refit_objectives))
    altered = li.Record(d, ranks=(a, li.Record(b, refit_objectives=tuple(losses.tolist()))))
    with pytest.raises(ValueError, match="identical panel"):
        li.verify(x, W=run.W, H=run.H, diagnostics=altered)
