"""Calibration evidence must survive compact serialization and replay."""
import hashlib
import json

import numpy as np
import pytest

import libretto as li


def test_refit_evidence_is_authoritative(tmp_path):
    r = li.refit([3, 2], np.eye(2), draws=5, retain_draws=True, seed=2**64-1)
    path = li.save(r, tmp_path / "refit")
    summary = json.loads((path / "result.json").read_text())
    assert "diagnostics" not in summary and "frequencies" not in summary
    result = li.load(path)
    assert result.bootstrap.seed == r.bootstrap.seed
    assert result.bootstrap.frequencies is result.diagnostics.frequencies
    assert result.bootstrap.intervals.fractions is result.diagnostics.fraction_intervals
    assert result.H is result.diagnostics.H
    assert not result.H.flags.writeable
    assert not result.bootstrap.draws.counts.flags.writeable
    assert result.H.dtype == result.fractions.dtype == np.float64
    assert result.positive.dtype == result.bootstrap.draws.positive.dtype == np.bool_
    assert result.bootstrap.draws.counts.dtype == np.int64
    np.testing.assert_array_equal(result.bootstrap.draws.counts, r.bootstrap.draws.counts)
    np.testing.assert_array_equal(result.bootstrap.draws.exposures, r.bootstrap.draws.exposures)
    np.testing.assert_array_equal(result.bootstrap.intervals.assignments, r.bootstrap.intervals.assignments)
    (path / "diagnostics.json").write_text("{}")
    with pytest.raises(ValueError, match="altered"):
        li.load(path)


def test_large_burden_and_coefficient_shapes(tmp_path):
    r = li.refit([2**53, 2], np.eye(2), draws=0)
    path = li.save(r, tmp_path / "large")
    d = li.load_diagnostics(path / "diagnostics.json")
    assert d.burdens == (2**53 + 2,) and type(d.burdens[0]) is int
    assert d.positive.dtype == np.bool_ and d.H.dtype == np.float64
    np.testing.assert_array_equal(d.H, r.H)
    assert li.load(path).burdens == d.burdens
    payload = path / "result.json"
    state = json.loads(payload.read_text())
    state["assignments"] = state["residuals"]
    payload.write_text(json.dumps(state))
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["sha256"][payload.name] = hashlib.sha256(payload.read_bytes()).hexdigest()
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        li.load(path)


@pytest.mark.parametrize("detail", [False, True])
def test_tandem_saved_once(tmp_path, detail):
    co = pytest.importorskip("cornetto")
    from test_tandem import X, C, ROOT, OPTIONS, controlled

    r = co.discover_cohort(X, max_rank=2, replicates=2, max_iter=3, detail=detail,
                           min_iter=2, check_interval=1, seed=ROOT,
                           draws=dict(initial=controlled(4), cleaned=controlled(3)))
    observed = co.save(r, tmp_path / "discovery")
    restored = co.load(observed)
    assert restored.final is restored.cleaned
    c = li.calibrate_cohort(X, C, discovery=restored, **OPTIONS)
    p = li.save(c, tmp_path / "calibration")
    experiment_id = r.diagnostics.history.experiment_id
    for path in (observed, p):
        text = (path / "diagnostics.json").read_text()
        assert text.count(experiment_id) == 1
        assert text.count('"internal_error"') == 8
        data = (path / "result.json").read_text()
        assert '"internal_error"' not in data and '"final"' not in data
        d = json.loads(text)
        cohort = d if path == observed else d["observed"]
        keys = [(d["history"]["experiment_id"], name, rank["rank"], fit["replicate"])
                for name in ("initial", "cleaned") for rank in cohort[name]["ranks"]
                for fit in rank["replicates"]]
        assert keys == [(experiment_id, name, k, i) for name in ("initial", "cleaned")
                        for k in (1, 2) for i in (0, 1)]
    loaded = li.load(p)
    assert loaded.final is loaded.cleaned
    assert loaded.removed_panels == c.removed_panels
    assert loaded.initial.matching == c.initial.matching
    assert loaded.final.refitting == c.final.refitting
    assert loaded.final.active_panel == c.final.active_panel
    assert loaded.initial.diagnostics.observed is loaded.cleaned.diagnostics.observed
    assert li.load_diagnostics(p / "diagnostics.json").initial.observed.initial.rank == 2
    detached = li.Record(loaded, initial=c.initial, final=c.final)
    li.save(detached, tmp_path / "same")
    with pytest.raises(ValueError):
        li.save(li.Record(detached, final=c.initial), tmp_path / "conflicting")


def test_combined_subset_keeps_its_missing_initial_digest(tmp_path):
    co = pytest.importorskip("cornetto")
    from test_tandem import experiment, X, C, KEEP, OPTIONS

    run = experiment()
    initial = li.calibrate(X, C, discovery=run, pass_name="initial", mode="matching", **OPTIONS)
    d = run.cleaned.diagnostics
    d = co.Record(d, history={k: v for k, v in d.history.items() if k != "initial_id"})
    selected = li.calibrate(li.Matrix(X[:, KEEP], positions=KEEP), C, W=run.cleaned.W,
                            diagnostics=d, pass_name="cleaned", **OPTIONS)
    combined = li.combine_passes(initial, selected)
    path = li.save(combined, tmp_path / "mixed")
    text = (path / "diagnostics.json").read_text()
    assert text.count('"internal_error"') == 8 and text.count(d.history.experiment_id) == 1
    restored = li.load(path)
    first, second = restored.initial, restored.cleaned
    assert first.diagnostics.verification == "full"
    assert second.diagnostics.verification == "selected"
    assert second.diagnostics.history == second.diagnostics.observed.history == d.history
    assert "initial_id" in first.diagnostics.history
    assert li.combine_passes(first, second).removed_panels == combined.removed_panels


@pytest.mark.parametrize("count,level,integer", [
    (1, .95, True), (5, .95, False), (41, .95, True), (100, .95, False), (5, .5, True)])
def test_intervals_follow_draw_axes_and_ranks(tmp_path, count, level, integer):
    # Catalog order differs from the panel. The last channel has zero
    # reconstruction, so it receives fractions in full catalog order.
    C = np.diag([1.000001, 1.0000002, .9999999, 1])
    x = np.array([[1, 2, 2, 0], [0, 3, 0, 0]]).T
    options = dict(panel=[1, 2, 0], cutoff=0, draws=count, level=level)
    r = li.refit(x, C, **options, retain_draws=True)
    b = li.load(li.save(r, tmp_path / "retained")).bootstrap
    summary = li.load(li.save(li.refit(x, C, **options), tmp_path / "summary")).bootstrap
    assert b.intervals.counts.dtype == (np.int64 if integer else np.float64)
    raw = b.draws
    assert raw.assignments.shape == (2, count, 4, 4)
    assert not raw.assignments[..., 3].any()
    np.testing.assert_array_equal(raw.assignments[:, :, 3, :], raw.fractions)
    np.testing.assert_array_equal(raw.positive, raw.exposures > 0)
    np.testing.assert_array_equal(raw.counts - raw.reconstruction, raw.residuals)
    np.testing.assert_array_equal(raw.counts.sum(axis=2), np.tile(x.sum(axis=0), (count, 1)).T)
    np.testing.assert_array_equal(b.frequencies, raw.positive.mean(axis=1).T)
    for field, bounds in b.intervals.items():
        np.testing.assert_array_equal(bounds, summary.intervals[field])
        expected = np.quantile(raw[field], [(1-level)/2, (1+level)/2], axis=1)
        if field != "assignments":
            expected = expected.transpose(0, 2, 1)
        np.testing.assert_allclose(bounds, expected, rtol=1e-13, atol=1e-14)


def test_invalid_public_views_before_publication(tmp_path):
    r = li.refit([3, 2], np.eye(2), draws=3, retain_draws=True)
    b, raw, d = r.bootstrap, r.bootstrap.draws, r.diagnostics
    wrong = [
        li.Record(r, H=r.H[::-1]), li.Record(r, bootstrap=None),
        li.Record(r, bootstrap=li.Record(b, count=4)),
        li.Record(r, bootstrap=li.Record(b, seed=3)),
        li.Record(r, bootstrap=li.Record(b, level=.9)),
        li.Record(r, bootstrap=li.Record(b, frequencies=1-b.frequencies)),
        li.Record(r, bootstrap=li.Record(b, draws=None)),
        li.Record(r, diagnostics=li.Record(d, completed_draws=0)),
        li.Record(r, diagnostics=li.Record(d, retain_draws=False)),
        li.Record(r, assignments=r.assignments.T),
        li.Record(r, fractions=r.fractions[::-1])]
    for fields in [dict(counts=raw.counts+1), dict(positive=~raw.positive),
                   dict(fractions=raw.cosines), dict(positive=raw.positive.astype(int)),
                   dict(residuals=raw.reconstruction), dict(exposures=raw.residuals),
                   dict(assignments=np.zeros_like(raw.assignments)),
                   dict(cosines=np.full_like(raw.cosines, np.nan))]:
        wrong.append(li.Record(r, bootstrap=li.Record(b, draws=li.Record(raw, **fields))))
    for name in ("intervals", "draws"):
        for key in b[name]:
            partial = {k: v for k, v in b[name].items() if k != key}
            wrong.append(li.Record(r, bootstrap=li.Record(b, **{name: partial})))
    for invalid in wrong:
        with pytest.raises(ValueError):
            li.save(invalid, tmp_path / "invalid")
        assert not (tmp_path / "invalid").exists()
    no_draws = li.refit([3, 2], np.eye(2), draws=0, retain_draws=True)
    assert li.load(li.save(no_draws, tmp_path / "no-draws")).bootstrap is None
    with pytest.raises(ValueError):
        li.save(li.Record(no_draws, bootstrap=b), tmp_path / "invalid")


def test_retained_substitution_with_refreshed_checksum(tmp_path):
    r = li.refit([3, 2], np.eye(2), draws=3, retain_draws=True)
    path = li.save(r, tmp_path / "result")
    payload = path / "result.json"
    state = json.loads(payload.read_text())
    state["draws"]["fractions"] = state["draws"]["cosines"]
    payload.write_text(json.dumps(state))
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["sha256"][payload.name] = hashlib.sha256(payload.read_bytes()).hexdigest()
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fractions"):
        li.load(path)


def test_match_direct_hits_must_agree_with_final_weights(tmp_path):
    matched = li.match(np.eye(2), np.eye(2), cleanup=False)
    for direct in [matched.direct[:1], matched.direct[::-1]]:
        d = li.Record(matched.diagnostics, direct=direct)
        wrong = li.Record(matched, direct=direct, diagnostics=d)
        with pytest.raises(ValueError):
            li.build_panel(wrong, components=[0])
        with pytest.raises(ValueError):
            li.save(wrong, tmp_path / "wrong")
    assert li.build_panel(matched, components=[1]) == (1,)


def test_masked_match_cannot_be_published_or_used(tmp_path):
    r = li.match(np.eye(2), np.eye(2), cleanup=False)
    masked = np.ma.array(r.B, mask=[[False, True], [False, False]])
    for d in (r.diagnostics, li.Record(r.diagnostics, B=masked)):
        wrong = li.Record(r, diagnostics=d, B=masked)
        with pytest.raises(ValueError):
            li.build_panel(wrong)
        with pytest.raises(ValueError):
            li.save(wrong, tmp_path / "wrong")
    assert not (tmp_path / "wrong").exists()


def test_assignment_mass_respects_exposures_and_eligibility(tmp_path):
    r = li.refit([2, 0], np.eye(2), draws=0)
    a = r.assignments.copy()
    a[:, 0] = (0, 1)
    with pytest.raises(ValueError, match="zero exposure"):
        li.save(li.Record(r, assignments=a), tmp_path / "wrong")

    r = li.refit([1, 0], np.eye(2), panel=[0], draws=1, retain_draws=True)
    b = r.bootstrap
    a = b.intervals.assignments.copy()
    a[..., 1] = .5
    intervals = li.Record(b.intervals, assignments=a)
    with pytest.raises(ValueError, match="excluded"):
        li.save(li.Record(r, bootstrap=li.Record(b, intervals=intervals)), tmp_path / "wrong")


def test_rounded_midpoint_cannot_reverse_interval(tmp_path):
    r = li.refit([1, 2], [[.75, .1], [.25, .9]], draws=2, level=1e-30,
                 seed=1, retain_draws=True)
    b = li.load(li.save(r, tmp_path / "tiny")).bootstrap
    for field, (lower, upper) in b.intervals.items():
        np.testing.assert_array_equal(lower, upper)
        expected = b.draws[field].mean(axis=1)
        np.testing.assert_allclose(lower, expected if field == "assignments" else expected.T,
                                   rtol=1e-14, atol=1e-15)


def test_summary_frequency_requires_whole_hits(tmp_path):
    r = li.refit([1, 1], np.eye(2), draws=3)
    impossible = np.full_like(r.bootstrap.frequencies, .5)
    changed = li.Record(r, diagnostics=li.Record(r.diagnostics, frequencies=impossible),
                        bootstrap=li.Record(r.bootstrap, frequencies=impossible))
    with pytest.raises(ValueError, match="frequencies"):
        li.save(changed, tmp_path / "wrong")


def test_connected_reversed_subset_keeps_full_assignment_order(tmp_path):
    catalog = li.Matrix(np.eye(96, 3), cols=["SBS2", "unused", "SBS13"], channel_system="SBS96")
    x = np.zeros(96)
    x[[0, 2]] = 1
    options = dict(panel=["SBS13", "SBS2"], connections=True, draws=17, cutoff=20)
    r = li.refit(x, catalog, **options, retain_draws=True)
    assert r.diagnostics.fits[0].restored == ("SBS13",)
    saved = li.load(li.save(r, tmp_path / "connected"))
    raw = saved.bootstrap.draws
    # Only three distinct count spectra exist. Repeated draws keep their
    # own weight and a restored partner can receive the full assignment.
    np.testing.assert_array_equal(raw.exposures, raw.counts[..., :3])
    expected = np.broadcast_to(raw.fractions[:, :, None, :], raw.assignments.shape).copy()
    for j in (0, 2):
        expected[0, raw.positive[0, :, j], j] = np.eye(3)[j]
    np.testing.assert_array_equal(raw.assignments, expected)
    summary = li.refit(x, catalog, **options).bootstrap
    np.testing.assert_array_equal(summary.intervals.assignments, saved.bootstrap.intervals.assignments)
