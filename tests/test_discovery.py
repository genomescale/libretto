"""Checks on the public discovery/diagnostic contract (§§1, 8, 9, 11)."""
import numpy as np
import pytest

import libretto as li
from libretto.data import burdens
from libretto.discovery import _prepare

X = np.array([[3, 1, 3, 3], [1, 3, 1, 1]])
CATALOG = np.array([[.8, .2], [.2, .8]])
FAST = dict(max_iter=3, min_iter=2, check_interval=1, replicates=2, max_rank=2)


def test_default_replicates_per_rank():
    result = li.analyze(X, catalog=CATALOG, seed=42, max_rank=2, max_iter=2).final
    assert li.defaults().replicates == result.settings.replicates == 160
    assert [len(rank.replicates) for rank in result.ranks] == [160, 160]
    assert li.defaults().starts == result.settings.starts == 4
    assert li.defaults().max_medoids == result.settings.max_medoids == 4


def test_fixed_rank_experiment():
    data = np.array([[6, 2], [2, 6]])
    samples = [data, [[6, 4], [2, 4]], [[7, 7], [1, 1]]]
    fits = {(1, r): dict(bootstrap=s) for r, s in enumerate(samples)}
    result = li.analyze(data, catalog=CATALOG, max_rank=1, replicates=3, seed=0,
                         draws={"initial": {"fits": fits}}, detail=True).final
    assert result.rank == 1 and tuple(result.retained) == (0, 1)
    assert result.converged == 3 and result.retained_converged == 2
    assert all(f.iterations == 0 and not f.start_objectives for f in result.fits)
    for fit in result.fits:
        np.testing.assert_array_equal(fit.A, [[20., 20.]])
    np.testing.assert_allclose([fit.total_error for fit in result.fits],
                               [2.092992575058, 2.764105078379, 11.299413987606],
                               rtol=0, atol=1e-10)
    # Six times the median minus five times the smallest error.
    boundary = 6 * 2.764105078379 - 5 * 2.092992575058
    assert result.filter_evidence.boundary == pytest.approx(boundary, rel=0, abs=1.2e-9)
    assert result.selection.rule == "fully_penalized" and result.selection.tested_ranks == (1,)
    np.testing.assert_allclose(result.W[:, 0], np.array([9, 7])/16, atol=1e-12)
    np.testing.assert_allclose(result.H[0], np.array([544, 480])/65, atol=1e-12)
    assert result.total_error == pytest.approx(2.252203763794, abs=1e-10)
    assert "stable" not in result and result.supports[0] == 2 and result.mean_silhouette == 1
    np.testing.assert_allclose(result.match.B[:, 0], np.array([29, 19])/48, atol=1e-10)
    np.testing.assert_allclose(result.refit.E, np.array([[22, 2], [2, 22]])/3, atol=1e-10)
    assert result.selection.scores[0] == pytest.approx(.008)


def test_isolated_fit_and_zero_target(tmp_path):
    y = li.Matrix([[2], [4]], ["A", "B"], [1])
    fit = li.fit(y, rank=3, seed=2**64-1, X=np.zeros_like(y.values), max_iter=1)
    assert not fit.converged and fit.warnings and fit.W.shape == (2, 3)
    assert fit.total_error == 0 and not fit.H.any()
    restored = li.load(li.save(fit, tmp_path / "fit"))
    np.testing.assert_array_equal(restored.A, fit.A)
    with pytest.raises(ValueError):
        li.fit(y, rank=1, X=li.Matrix([[1], [2]], ["A", "B"], ["1"]))


@pytest.mark.parametrize("bad", [True, 1., -1, 2**64])
def test_bad_seeds(bad):
    with pytest.raises(ValueError):
        li.analyze(X, catalog=CATALOG, seed=bad)


@pytest.mark.parametrize("kwargs", [
    dict(max_rank=True), dict(min_rank=5), dict(bootstrap=1), dict(embedding_dimension=0),
    dict(min_iter=-1), dict(tolerance=False), dict(workers=0), dict(burden_multiplier=0),
    dict(filter_multiplier=-1)])
def test_preflight(kwargs):
    with pytest.raises(ValueError):
        li.analyze(X, catalog=CATALOG, **kwargs)


@pytest.mark.parametrize("key,value", [
    ("initialization", "random"),
    ("mean_threshold", .7), ("min_threshold", .2), ("retention_threshold", .2),
    ("selection", "fully_penalized"), ("selection_alpha", .05), ("gap_distance", "cosine"),
    ("consensus", "medoid"), ("filter", "mad"), ("filter_alpha", .05), ("tail_percentile", 90.),
])
def test_removed_settings_are_rejected_even_at_their_former_defaults(key, value):
    assert key not in li.defaults()
    with pytest.raises(ValueError, match=f"unknown settings.*{key}"):
        li.analyze(X, catalog=CATALOG, **FAST, **{key: value})


def test_no_initializer_setting_for_isolated_or_cohort_fits():
    with pytest.raises(ValueError, match="initialization"):
        li.fit(X, 2, initialization="random", max_iter=1)
    with pytest.raises(ValueError, match="initialization"):
        li.analyze(X, screen=True, catalog=CATALOG, initialization="flat", **FAST)


def test_draw_containers_and_eligibility_before_scheduling(monkeypatch):
    import libretto.discovery as discovery
    monkeypatch.setattr(discovery, "ThreadPoolExecutor", lambda **kw: pytest.fail("scheduled a worker"))
    for bad in [None, False, 0, []]:
        with pytest.raises(ValueError, match="draws"):
            li.fit(X, rank=1, draws=bad)
        with pytest.raises(ValueError, match="draws"):
            li.analyze(X, screen=True, catalog=CATALOG, draws=bad, **FAST)
        with pytest.raises(ValueError, match="draws"):
            li.analyze(X, catalog=CATALOG, draws=bad, **FAST)
    for draws in [
        {"initial": []}, {"cleaned": {"fits": []}}, {"initial": {"references": {}}},
        {"initial": {"unknown": {}}},
    ]:
        with pytest.raises(ValueError):
            li.analyze(X, screen=True, catalog=CATALOG, draws=draws, **FAST)
    for fits in [
        {1: {}}, {(1,): {}}, {(1, 0): []}, {(1, 0): {"bad": []}},
        {(True, 0): {}}, {(1, False): {}}, {(1, 0.): {}}, {(1, 2): {}},
        {(3, 0): {}}, {(1, 0): {"bootstrap": X}},
    ]:
        with pytest.raises(ValueError):
            li.analyze(X, catalog=CATALOG, bootstrap=False, draws={"initial": {"fits": fits}}, **FAST)


def test_cli_rejects_invalid_fits_before_work(tmp_path, capsys):
    from libretto.cli import main
    x = tmp_path / "counts.tsv"
    x.write_text("id\ts\na\t1\nb\t1\n")
    catalog = tmp_path / "catalog.tsv"
    catalog.write_text("id\tA\na\t1\nb\t1\n")
    config = tmp_path / "config.json"
    config.write_text('{"draws":{"initial":{"fits":[]}}}')
    with pytest.raises(SystemExit) as err:
        main(["analyze", "--counts", str(x), "--catalog", str(catalog), "--settings", str(config),
              "--output-dir", str(tmp_path / "bad")])
    assert err.value.code == 2 and "draws.fits" in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()


def test_counts_and_exact_totals():
    x = li.Matrix([[2**53], [1]])
    assert _prepare(x, li.defaults())[1] == (2**53+1,)
    assert burdens(x) == (2**53+1,)
    with pytest.raises(ValueError):
        li.Matrix([[2**53+1], [0.5]])
    with pytest.raises(ValueError, match="trial count"):
        li.analyze([[2**63], [0]], catalog=CATALOG)
    with pytest.raises(ValueError):
        li.analyze(np.ma.array(X, mask=X == 1), catalog=CATALOG)
    counts = np.ma.array([[0, 1], [0, 1]], mask=False)
    with pytest.raises(ValueError, match="positive burdens"):
        li.analyze(counts, catalog=CATALOG)
    with pytest.raises(ValueError, match="positive burdens"):
        li.analyze(counts, screen=True, catalog=CATALOG, bootstrap=False)
    result = li.analyze(counts, catalog=CATALOG, bootstrap=False, **FAST).final
    assert result.H.shape[1] == 2 and not result.H[:, 0].any()
    assert result.selection.tested_ranks == (1, 2)


@pytest.mark.parametrize("labels", [[None], [True], [""], [1, 1], [1.0]])
def test_invalid_identifiers(labels):
    with pytest.raises(ValueError):
        li.Matrix(np.ones((1, len(labels))), cols=labels)


def test_typed_axes_and_zero_sign():
    a = li.Matrix([[0, 0]], ["c"], ["1", 1])
    b = li.Matrix([[-0., 0]], ["c"], ["1", 1])
    c = li.Matrix([[0, 0]], ["c"], [1, "1"])
    assert li.fingerprint(a) == li.fingerprint(b) != li.fingerprint(c)
    with pytest.raises(ValueError):
        li.Matrix([[1, 1]], cols=[0, False])


@pytest.mark.parametrize("seed", [0, 2**63 + 1, 2**64-1, None])
def test_worker_replay_and_diagnostics(seed, tmp_path):
    state = np.random.get_state()
    first = li.analyze(X, catalog=CATALOG, seed=seed, **FAST).final
    second = li.analyze(X, catalog=CATALOG, seed=first.seed, workers=2, detail=True, **FAST).final
    assert second.rank == first.rank and first.seed == second.diagnostics.seed
    assert first.diagnostics.seed_origin == ("generated" if seed is None else "explicit")
    np.testing.assert_equal(np.random.get_state(), state)
    for a, b, diag in zip(first.ranks, second.ranks, second.diagnostics.ranks, strict=True):
        np.testing.assert_array_equal(a.W, b.W)
        np.testing.assert_array_equal(a.H, b.H)
        assert a.groups == b.groups and a.warnings == b.warnings
        assert "fits" not in a and len(b.fits) == FAST["replicates"]
        assert b.sample_errors is diag.sample_errors and not b.sample_errors.flags.writeable
        assert "sample_errors" not in a.replicates[0] and "sample_errors" not in b.replicates[0]
        assert not b.fits[0].sample_errors.flags.writeable
    path = li.save(first, tmp_path / "saved")
    d = li.load_diagnostics(path / "diagnostics.json")
    assert li.verify(X, diagnostics=d, W=first.W).seed == first.seed
    assert li.verify(X, analysis=li.load(path)).scope == "full"
    with pytest.raises(ValueError):
        li.verify(X, diagnostics=li.Record(d, seed=False), W=first.W)
    with pytest.raises(ValueError):
        li.verify(X, diagnostics=li.Record(d, completed=False), W=first.W)
    with pytest.raises(ValueError):
        li.verify(X, analysis=first, W=first.W)


@pytest.mark.parametrize("h,burden,expected", [
    ([2,2,2,2,2,6,6,90], 512, (6,7)),
    ([3,3,3,3,68], 512, ()), ([3,3,3,3,69], 512, (4,)),
    ([0,0,11,154], 512, ()), ([0,0,11,154], 1000, (3,)),
    ([9,1,1,81,1,1,27,243,1,1,1,3,1,1,1,3,9,1,3,3,1], 512, (3,6,7,16)),
    ([0,0,0,0], 512, ()), ([0,0,1,0], 512, ()), ([1]*8 + [100,100], 512, ()),
    ([.5]*5, [1024] + [65536]*4, (0,))
])
def test_screen(h, burden, expected):
    result = li.screen(np.ones((1,len(h)))*burden, [h])
    assert tuple(p.position for p in result.proposed) == expected
    assert result.removed == () and "seed" not in result.diagnostics


def test_flag_union():
    h = li.Matrix([[3,1,1,1,512,3,1,1,1], [1,3,3,1,512,1,1,1,1]], rows=["A", 2])
    r = li.screen([[1024]*9], h)
    assert [(v.position, v.components) for v in r.proposed] == [(2,(2,)), (4,("A",2)), (5,("A",))]


def test_support_changes_screen():
    for d, count in ((0., 0), (2.**-41, 1)):
        t = d / (.75+d)
        assert len(li.screen([[1024]*4], [[1024*t]*3+[1024]]).proposed) == count
    for col, last, expected in (([32,992,0], [992,32,0], 1), ([0,960,64], [960,0,64], 0)):
        assert len(li.screen([[1024]*4], np.array([col]*3+[last]).T).proposed) == expected


def test_no_second_pass_after_rejected_union(monkeypatch):
    import libretto.discovery as module
    monkeypatch.setattr(module, "_screen", lambda *args: li.screen(
        [[512]*3], [[500,1,1],[1,1,500]]).diagnostics)
    result = li.analyze([[256]*3, [256]*3], screen=True, catalog=CATALOG, **FAST)
    assert len(result.proposed) == 2 and not result.removed
    assert result.cleaned is None and result.final is result.initial
    assert result.diagnostics.screen.outcome == "fewer than two survivors"


def test_failed_cleaned_pass_not_replaced(monkeypatch):
    import libretto.discovery as module
    monkeypatch.setattr(module, "_screen", lambda *args: li.screen([[512]*3], [[500,1,1]]).diagnostics)
    with pytest.raises(ValueError, match="cleaned discovery failed"):
        li.analyze([[256]*3, [256]*3], screen=True, catalog=CATALOG, min_rank=3, max_rank=3, replicates=1, max_iter=1)


def test_publication_error_and_retry(tmp_path, monkeypatch):
    from libretto import storage
    r = li.analyze(X, catalog=CATALOG, seed=1, **FAST).final
    path = tmp_path / "output"
    def interrupt(*args):
        raise OSError("interrupted")
    with monkeypatch.context() as m:
        m.setattr(storage.os, "rename", interrupt)
        with pytest.raises(OSError):
            li.save(r, path)
    assert not path.exists()
    li.save(r, path)
    assert li.load(path).seed == 1
    with pytest.raises(FileExistsError):
        li.save(r, path)
    (path/"arrays.npz").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="altered"):
        li.load(path)


def test_gini_sequential_order_and_screen_constants():
    r = li.screen([[100]*5], [[1, 2, 3, 11, 55]])
    d = r.diagnostics
    assert (d.gate, d.decrease, d.fraction, d.limit) == (.65, .05, .2, 1)
    assert d.evidence[0].initial_gini == np.nextafter(.65, 1)
    assert d.evidence[0].proposals == (4,)


def test_large_screen_preserves_order_and_sequential_prefix_arithmetic():
    rng = np.random.default_rng(113)
    totals = rng.integers(100, 500, 1000)
    h = rng.random(len(totals))
    h[[87, 350]] = 100 * totals[[87, 350]]
    evidence, = li.screen(totals[None, :], h[None, :]).diagnostics.evidence
    order = sorted(range(len(totals)), key=lambda i: h[i] / totals[i])

    def gini():
        total = numerator = 0.
        for i, j in enumerate(order, 1):
            ratio = float(h[j]) / int(totals[j])
            total += ratio
            numerator += (2*i - len(order) - 1) * ratio
        return (1. / (len(order) * total)) * numerator

    assert evidence.initial_gini == gini()
    assert evidence.tests[0].position == 350
    for item in evidence.tests:
        assert item.position == order.pop()
        assert item.gini == gini()


def test_singleton_warning_automatic_only(tmp_path, capsys):
    from libretto.cli import main

    settings = dict(max_rank=2, replicates=1, seed=42, max_iter=200, min_iter=2)
    x = [[1, 1], [2, 3]]
    r = li.analyze(x, catalog=CATALOG, **settings).final
    warnings = [w for w in r.warnings if "by convention" in w]
    assert len(warnings) == 2
    for k, msg in enumerate(warnings, 1):
        assert f"initial rank {k}" in msg and "1 of 1" in msg
    for r in (li.analyze(x, catalog=CATALOG, min_rank=2, **settings).final,
              li.analyze([[1], [1]], catalog=CATALOG, **settings).final):
        assert all("by convention" not in w for w in r.warnings)
    path = tmp_path/"counts.tsv"
    path.write_text("id\tx\ty\na\t1\t1\nb\t2\t3\n")
    catalog = tmp_path/"catalog.tsv"
    catalog.write_text("id\tA\na\t1\nb\t1\n")
    main(["analyze", "--counts", str(path), "--catalog", str(catalog), "--output-dir", str(tmp_path/"run"),
          "--max-rank", "2", "--replicates", "1", "--seed", "42", "--max-iter", "3"])
    assert capsys.readouterr().err.count("by convention") == 2
    d = li.load_diagnostics(tmp_path/"run"/"diagnostics.json")
    assert sum("by convention" in w for w in d.warnings) == 2


@pytest.mark.parametrize("equal", [False, True])
def test_singleton_warning_after_filter(equal):
    data = np.array([[6, 2], [2, 6]])
    samples = [data, data if equal else [[6, 4], [2, 4]]]
    fits = {(1, i): dict(bootstrap=s) for i, s in enumerate(samples)}
    r = li.analyze(data, catalog=CATALOG, seed=5, filter_multiplier=0,
                    draws={"initial": {"fits": fits}}, **FAST).final
    assert len(r.ranks[0].retained) == (2 if equal else 1)
    messages = [w for w in r.ranks[0].warnings if "by convention" in w]
    if equal:
        assert not messages
    else:
        assert len(messages) == 1 and "1 of 2" in messages[0]


@pytest.mark.parametrize("capped", [2, 3])
def test_selected_and_discarded_cap_warnings(capped, monkeypatch):
    import libretto.discovery as module
    original = module.run_fit

    def fit(*args, **kwargs):
        result = original(*args, **kwargs)
        result["converged"] = result["rank"] != capped
        return result

    monkeypatch.setattr(module, "run_fit", fit)
    r = li.analyze([[1, 1, 4], [2, 3, 1]], catalog=CATALOG, min_rank=2, max_rank=3, replicates=1,
                    seed=42, max_iter=3).final
    assert r.rank in (2, 3)
    cap, = [w for w in r.warnings if "reached the iteration cap" in w]
    assert f"rank {capped}" in cap and ("selected consensus" in cap) == (capped == r.rank)


def test_prepare_once_per_population(monkeypatch):
    import libretto.discovery as module
    calls = []
    original = module.fingerprint
    sampling = module.sampling_columns
    x = li.Matrix([[3, 3], [1, 1]])
    digest = li.fingerprint(x)

    def count(matrix):
        value = original(matrix)
        if value == digest:
            calls.append("identity")
        return value

    def totals(matrix):
        calls.append("burden")
        return burdens(matrix)

    def columns(matrix, masses):
        calls.append("sampling")
        return sampling(matrix, masses)

    monkeypatch.setattr(module, "fingerprint", count)
    monkeypatch.setattr(module, "burdens", totals)
    monkeypatch.setattr(module, "sampling_columns", columns)
    for screen in (False, True):
        calls.clear()
        li.analyze(x, catalog=CATALOG, screen=screen, seed=0, max_rank=2, replicates=3, max_iter=2)
        assert calls.count("identity") == calls.count("burden") == calls.count("sampling") == 1
    calls.clear()
    fit = li.fit(x, 1, seed=0, max_iter=2)
    assert fit.diagnostics.Y_id == fit.diagnostics.X_id == digest
    assert calls.count("identity") == calls.count("burden") == 1
    assert "sampling" not in calls
