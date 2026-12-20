"""Check the complete catalog workflow against independently replayed fits."""
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

import libretto as li
from libretto._prediction import scorer
from libretto.discovery import _stream
from libretto.optimizer import prepare, run_fit
from libretto.selection import restart_medoids, retain


X = np.array([[12, 7, 11, 31, 3], [9, 18, 7, 4, 3],
              [5, 9, 14, 3, 2], [8, 31, 5, 6, 19]], float)
C = li.Matrix([[.6, .2, .1], [.25, .1, .25], [.1, .6, .15], [.05, .1, .5]],
              cols=["A", 1, "1"])
# This seed gives two medoids and both initial and restart winners at rank two.
OPTS = dict(seed=46, replicates=12, max_rank=3, max_iter=8, min_iter=2,
            filter_multiplier=1., detail=True)


@pytest.fixture(scope="module")
def serial():
    return li.discover(X, catalog=C, **OPTS)


def test_frozen_sources_and_shared_resamples(serial):
    # Reconstruct every start and restart in two separate loops. In particular,
    # the medoid used by a later replicate must still be the pre-restart fit.
    row = serial.ranks[1]
    s = serial.settings
    assert s.starts == 4 and s.max_medoids == 4 and 1 < len(row.restart_medoids) <= 4
    assert 0 < len(row.retained) < s.replicates
    assert any(f.restart_from is None for f in row.fits if f.replicate in row.retained)
    assert any(f.restart_from is not None for f in row.fits)
    bank, samples = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for r, fit in enumerate(row.fits):
            rng = _stream(serial.seed, 0, 2, r)
            y = prepare(X, s, rng)
            samples.append(y)
            starts = [run_fit(X, 2, r, s, rng if a == 0 else _stream(serial.seed, 2, 2, r, a),
                              prepared=y) for a in range(s.starts)]
            assert fit.start_objectives == tuple(f["last_checked_objective"] for f in starts)
            bank.append(max(starts, key=lambda f: f["last_checked_objective"]))
            assert fit.screen_error == bank[-1]["total_error"]
        kept = retain(bank, s)[0]
        assert row.retained == tuple(kept)
        ids = restart_medoids(np.stack([bank[r]["W"] for r in kept]), s.max_medoids)
        assert row.restart_medoids == tuple(kept[j] for j in ids)
        for r, fit in enumerate(row.fits):
            trials = [bank[r]]
            if r in kept:
                for medoid in row.restart_medoids:
                    m = bank[medoid]
                    draws = dict(P=m["W"], U=m["U"], V=m["V"])
                    trials.append(run_fit(X, 2, r, s, np.random.default_rng(0),
                                          prepared=samples[r], draws=draws))
            assert fit.restart_objectives == tuple(t["last_checked_objective"] for t in trials[1:])
            winner = max(trials, key=lambda t: t["last_checked_objective"])
            np.testing.assert_array_equal(fit.W, winner["W"])
            assert fit.last_checked_objective == winner["last_checked_objective"]


def test_channel_minimum_full_consensus_and_round_trip(serial, tmp_path):
    result = li.discover(X, catalog=C, workers=2, **OPTS)
    run = li.load(li.save(result, tmp_path / "run"))
    assert li.verify(X, discovery=run).rank == serial.rank == 2
    assert run.selection.rule == "channel_minimum"
    assert not run.ranks[0].restart_medoids
    assert all(f.iterations == 0 and not f.start_objectives and "U" not in f
               for f in run.ranks[0].fits)
    assert not {"adjacent", "consistent_ranks", "fallback"}.intersection(run.selection)
    assert run.selection.channel_partitions == 100
    predict = scorer(li.Matrix(X), C, run.settings.channel_seed)
    losses = []
    for row, single in zip(run.ranks, serial.ranks, strict=True):
        assert row.retained == single.retained and row.restart_medoids == single.restart_medoids
        assert not {"gap", "spread", "dispersion", "optimal_groups"}.intersection(row)
        assert row.filter_evidence.method == "mad"
        np.testing.assert_array_equal(row.W, single.W)
        np.testing.assert_array_equal(row.supports, np.full(row.rank, len(row.retained)))
        matched = li.match(row.W, C)
        assert row.panel == matched.panel
        loss = predict(matched.panel)
        np.testing.assert_array_equal(row.channel_loss, loss)
        losses.append(loss.mean())
    np.testing.assert_array_equal(run.selection.channel_deviance, losses)
    assert losses[0] > losses[1] == losses[2]
    assert run.refit.panel == run.match.panel == run.panel == C.cols
    np.testing.assert_array_equal(run.match.B, li.match(run.W, C).B)
    np.testing.assert_array_equal(run.refit.E, li.refit(X, C, panel=run.panel).E)
    np.testing.assert_allclose(run.refit.E.sum(axis=0), X.sum(axis=0))


def test_reject_inconsistent_evidence(serial, tmp_path):
    d = serial.diagnostics
    for missing in ("match", "refit"):
        bad = li.Record({k: v for k, v in d.items() if k != missing})
        with pytest.raises(ValueError, match="catalog evidence"):
            li.verify(X, W=serial.W, diagnostics=bad)
    bad = li.Record(d, selection=li.Record(d.selection, channel_partitions=20))
    with pytest.raises(ValueError, match="selection decision differs for channel_partitions"):
        li.verify(X, W=serial.W, diagnostics=bad)
    bad = li.Record(d, selection={k: v for k, v in d.selection.items() if k != "channel_partitions"})
    with pytest.raises(ValueError, match="missing selection decision field channel_partitions"):
        li.verify(X, W=serial.W, diagnostics=bad)
    row, a, b = d.ranks
    for change in [dict(restart_medoids=()), dict(panel=("unknown",)),
                   dict(channel_loss=-a.channel_loss),
                   dict(replicates=[li.Record(a.replicates[0], start_objectives=()),
                                    *a.replicates[1:]])]:
        bad = li.Record(d, ranks=(row, li.Record(a, **change), b))
        with pytest.raises(ValueError, match="rank 2"):
            li.verify(X, W=serial.W, diagnostics=bad)
    for bad in [li.Record(serial.refit, E=serial.refit.E + 1),
                li.Record(serial.match, B=np.zeros_like(serial.match.B))]:
        with pytest.raises(ValueError, match="catalog"):
            li.save(bad, tmp_path / "bad")
        assert not (tmp_path / "bad").exists()


def test_sbs_cleanup_keeps_raw_solution(tmp_path):
    catalog = np.full((96, 2), 1 / 96)
    catalog[:, 0] *= .02
    catalog[0, 0] += .98
    profiles = catalog @ [[.9], [.1]]
    result = li.match(profiles, catalog)
    assert result.cleanup and result.panel == (0,)
    np.testing.assert_allclose(result.raw_B[:, 0], [.9, .1], atol=1e-7)
    np.testing.assert_array_equal(result.B[:, 0], [1., 0.])
    assert result.fits[0].removed == (1,) and result.fits[0].final_kl > result.fits[0].kl
    raw = li.match(profiles, catalog, cleanup=False)
    assert raw.panel == (0, 1)
    np.testing.assert_array_equal(raw.B, result.raw_B)
    saved = li.load(li.save(result, tmp_path / "match"))
    np.testing.assert_array_equal(saved.raw_B, result.raw_B)
    assert saved.fits == result.fits


def test_refit_zero_specimen_and_restricted_panel(tmp_path):
    x = np.column_stack((X[:, 0], np.zeros(4)))
    result = li.refit(x, C, panel=["1", "A"])
    saved = li.load(li.save(result, tmp_path / "refit"))
    assert saved.panel == ("A", "1") and saved.fits[1] is None and saved.warnings
    np.testing.assert_array_equal(saved.E[1], 0.)
    np.testing.assert_array_equal(saved.fractions[:, 1], 0.)
    np.testing.assert_allclose(saved.E.sum(axis=0), x.sum(axis=0))
    for panel in (["A", "A"], ["missing"], [], "A"):
        with pytest.raises(ValueError, match="panel"):
            li.refit(x, C, panel=panel)
    with pytest.raises(ValueError, match="infeasible"):
        li.refit(x, np.eye(4), panel=[0])


@pytest.mark.parametrize("change", [
    dict(starts=0), dict(starts=True), dict(max_medoids=-1), dict(max_medoids=1.5),
    dict(channel_seed=-1), dict(match_cleanup=True), dict(match_penalty=0),
    dict(refit_penalty=float("inf")), dict(selection="consistency"),
    dict(draws={"fits": {(1, 0): dict(U=[[1.]])}}),
])
def test_catalog_preflight(change):
    with pytest.raises(ValueError):
        li.discover(X, catalog=C, **(OPTS | change))


@pytest.mark.parametrize("discover", [li.discover, li.discover_cohort])
def test_discovery_requires_a_catalog_even_at_a_fixed_rank(discover):
    with pytest.raises(TypeError, match="catalog"):
        discover(X, min_rank=1, max_rank=1)
    with pytest.raises(ValueError, match="requires a catalog"):
        discover(X, catalog=None, min_rank=1, max_rank=1)
    with pytest.raises(ValueError, match="at least two channels"):
        discover([[2, 3]], catalog=[[1]])


def test_isolated_fit_has_no_channel_prediction_requirements():
    fit = li.fit([[2, 3]], rank=1, seed=1, max_iter=1)
    np.testing.assert_array_equal(fit.W, [[1.]])


@pytest.mark.parametrize("dimension", [None, 1, 4])
def test_embedding_dimension_follows_rank_or_stays_fixed_across_ranks(dimension, tmp_path):
    run = li.discover(X, catalog=C, min_rank=2, max_rank=3, seed=46, replicates=2,
                      starts=2, max_iter=2, detail=True, embedding_dimension=dimension)
    run = li.load(li.save(run, tmp_path / "dimensions"))
    li.verify(X, discovery=run)
    assert run.settings.embedding_dimension == dimension
    for row in run.ranks:
        d = row.rank if dimension is None else dimension
        assert row.embedding_dimension == d
        for fit in row.fits:
            assert fit.U.shape == (row.rank, d) and fit.V.shape == (X.shape[1], d)
            assert fit.start_objectives[0] != fit.start_objectives[1]


def test_axis_mismatch():
    x = li.Matrix(X, rows=["a", "b", "c", "d"])
    reversed_rows = li.Matrix(C.values[::-1], rows=x.rows[::-1])
    for catalog in [C, reversed_rows]:
        with pytest.raises(ValueError, match="channel identities"):
            li.discover(x, catalog=catalog, **OPTS)
    with pytest.raises(ValueError, match="channel systems"):
        li.match(li.Matrix(X, channel_system="alpha"), li.Matrix(C.values, channel_system="beta"))


def test_discovery_checks_all_channel_support_before_bootstrapping(monkeypatch):
    monkeypatch.setattr("libretto.discovery._ranks", lambda *a, **kw: pytest.fail("started fitting"))
    x = li.Matrix([[8], [0]], ["a", "b"])
    catalog = li.Matrix([[1], [0]], ["a", "b"])
    with pytest.raises(ValueError, match=r"without support .b."):
        li.discover_cohort(x, catalog=catalog)
    # A direct refit only needs to cover occupied channels.
    assert li.refit(x, catalog).E[0, 0] == 8
