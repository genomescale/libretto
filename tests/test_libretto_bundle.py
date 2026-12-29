"""One authoritative copy of each discovery decision in a result bundle."""
import hashlib
from importlib.metadata import version
import json

import numpy as np
import pytest

import libretto as li


X = np.array([[6, 2], [2, 6]])
CATALOG = np.array([[.8, .2], [.2, .8]])


def _refresh(path, member, obj):
    payload = path / member
    payload.write_text(json.dumps(obj))
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["sha256"][member] = hashlib.sha256(payload.read_bytes()).hexdigest()
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_rank_evidence_and_detailed_fits(tmp_path):
    result = li.analyze(X, catalog=CATALOG, max_rank=2, replicates=2, max_iter=2, detail=True, seed=0).final
    path = li.save(result, tmp_path / "analysis")
    evidence = json.loads((path / "diagnostics.json").read_text())
    assert evidence["package"] == "libretto" and evidence["producer"]["version"] == version("libretto")
    assert "format" not in evidence and "format" not in json.loads((path / "manifest.json").read_text())
    assert all("sample_errors" not in f for r in evidence["ranks"] for f in r["replicates"])
    data = (path / "result.json").read_text()
    assert '"diagnostics"' not in data and '"internal_error"' not in data
    assert (path / "diagnostics.json").read_text().count('"internal_error"') == 4
    restored = li.load(path)
    assert restored.W is restored.ranks[restored.rank - 1].W
    for rank, reference in zip(restored.ranks, result.ranks, strict=True):
        assert rank.supports is restored.diagnostics.ranks[rank.rank - 1].supports
        assert not rank.supports.flags.writeable
        for fit, raw, recorded in zip(rank.fits, reference.fits, rank.replicates, strict=True):
            assert fit.keys() == raw.keys()
            if rank.rank > 1:
                assert fit.last_checked_objective == raw.last_checked_objective
            else:
                assert fit.iterations == 0 and "last_checked_objective" not in fit
            assert fit.internal_error == recorded.internal_error
            np.testing.assert_array_equal(fit.H, raw.H)
            assert "sample_errors" not in recorded
            np.testing.assert_array_equal(fit.sample_errors, raw.sample_errors)
            assert not fit.sample_errors.flags.writeable
    assert li.verify(X, analysis=restored).scope == "full"


def test_incomplete_evidence_and_mixed_payloads(tmp_path):
    run = li.analyze(X, catalog=CATALOG, max_rank=1, replicates=1, max_iter=2, seed=42).final
    path = li.save(run, tmp_path / "saved")
    evidence = json.loads((path / "diagnostics.json").read_text())
    del evidence["producer"]["version"]
    old = tmp_path / "old.json"
    old.write_text(json.dumps(evidence))
    with pytest.raises(ValueError):
        li.load_diagnostics(old)
    evidence["producer"]["version"] = version("libretto")
    _refresh(path, "diagnostics.json", dict(evidence, seed=0))
    with pytest.raises(ValueError):
        li.load(path)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["completed"] = False
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported"):
        li.load(path)


@pytest.mark.parametrize("operation", ["fit", "pass"])
def test_saved_settings_reject_removed_initializer(tmp_path, operation):
    if operation == "fit":
        run = li.fit(X, 2, seed=1, max_iter=1)
    else:
        run = li.analyze(X, catalog=CATALOG, max_rank=1, replicates=1, seed=1).final
    stale = li.Record(run.diagnostics, settings=dict(run.diagnostics.settings, initialization="random"))
    with pytest.raises(ValueError, match="settings"):
        li.save(li.Record(run, diagnostics=stale), tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    path = li.save(run, tmp_path / operation) / "diagnostics.json"
    evidence = json.loads(path.read_text())
    assert "initialization" not in evidence["settings"]
    evidence["settings"]["initialization"] = "random"
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="settings"):
        li.load_diagnostics(path)


def test_missing_and_swapped_matrix_references(tmp_path):
    result = li.analyze(X, catalog=CATALOG, max_rank=2, replicates=2, max_iter=1, seed=0).final
    path = li.save(result, tmp_path / "discovery")
    data = json.loads((path / "result.json").read_text())
    chosen = data["ranks"][result.rank - 1]
    chosen["W"] = chosen["H"]
    _refresh(path, "result.json", data)
    with pytest.raises(ValueError):
        li.load(path)
    chosen["W"] = {"$array": "absent"}
    _refresh(path, "result.json", data)
    with pytest.raises(ValueError, match="missing numerical array"):
        li.load(path)


def test_conflicting_discovery_views_fail_before_publication(tmp_path):
    r = li.analyze(X, catalog=CATALOG, seed=3, max_rank=2, replicates=2, max_iter=2, detail=True).final
    first, second = r.ranks
    partial = li.Record({k: v for k, v in first.items() if k != "fits"})
    altered = li.Record(first.fits[0], W=np.zeros_like(first.W, dtype=int))
    for changed in (
        dict(W=r.W[::-1] + 1), dict(H=r.H + 1), dict(components=(False,)),
        dict(ranks=(first,)), dict(ranks=(partial, second)),
        dict(ranks=(li.Record(first, fits=(altered, first.fits[1])), second)),
        dict(fits=(li.Record(r.fits[0], H=r.H+1), r.fits[1])),
    ):
        with pytest.raises(ValueError):
            li.save(li.Record(r, **changed), tmp_path/"bad")
        assert not (tmp_path/"bad").exists()
    path = li.save(r, tmp_path/"good")
    restored = li.load(path)
    for name, array in [("profiles", restored.W), ("exposures", restored.H)]:
        np.testing.assert_array_equal(li.read_matrix(path/f"{name}.tsv").values, array)


def test_detail_must_cover_the_same_ranks_and_replicates(tmp_path):
    r = li.analyze(X, catalog=CATALOG, max_rank=2, replicates=2, detail=True, seed=0, max_iter=2).final
    path = li.save(r, tmp_path / "details")
    text = (path/"result.json").read_text()
    data = json.loads(text)
    del data["ranks"][1]["fits"]
    _refresh(path, "result.json", data)
    with pytest.raises(ValueError, match="rank 2.*fits"):
        li.load(path)
    for field, value in [("rank", 1), ("embedding_dimension", 1), ("replicate", 1)]:
        data = json.loads(text)
        data["ranks"][1]["fits"][0][field] = value
        _refresh(path, "result.json", data)
        with pytest.raises(ValueError, match="rank 2"):
            li.load(path)
    data = json.loads(text)
    del data["ranks"][0]["fits"][0]
    _refresh(path, "result.json", data)
    with pytest.raises(ValueError, match="rank 1.*count"):
        li.load(path)


def test_isolated_normalization_and_square_substitution(tmp_path):
    fit = li.fit(X, 2, seed=1, max_iter=3)
    for key, value in [
        ("W", fit.W[::-1]), ("H", -np.ones_like(fit.H)), ("P", fit.P[::-1]),
        ("A", np.full_like(fit.A, np.nan)), ("U", fit.U.astype("float32")),
        ("row_converged", fit.row_steps), ("embedding_dimension", 1),
    ]:
        with pytest.raises(ValueError, match=key):
            li.save(li.Record(fit, **{key: value}), tmp_path / "bad")
        assert not (tmp_path / "bad").exists()
    path = li.save(fit, tmp_path / "isolated")
    data = json.loads((path / "result.json").read_text())
    data["W"], data["H"] = data["H"], data["W"]
    (path / "result.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="altered"):
        li.load(path)
    _refresh(path, "result.json", data)
    with pytest.raises(ValueError, match="W"):
        li.load(path)


def test_standalone_evidence_rejects_impossible_total(tmp_path):
    r = li.analyze(X, catalog=CATALOG, seed=0, max_rank=1, replicates=1, max_iter=1).final
    path = li.save(r, tmp_path / "standalone") / "diagnostics.json"
    data = json.loads(path.read_text())
    data["ranks"][0]["replicates"][0]["total_error"] = 1e120
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="initial pass.*rank 1.*replicate 0.*total"):
        li.load_diagnostics(path)


def test_screen_trace_and_summary_agree(tmp_path):
    result = li.screen([[100]*5], li.Matrix([[1, 2, 3, 11, 55]], rows=["S"], positions=[9, 1, 8, 2, 7]))
    assert result.proposed[0].position == 7
    path = li.save(result, tmp_path / "screen")
    assert li.load(path).components == ("S",)
    original = (path / "diagnostics.json").read_text()
    for field in ("summary", "trace", "removal"):
        evidence = json.loads(original)
        if field == "summary":
            evidence["proposed"] = []
        elif field == "trace":
            evidence["evidence"][0]["tests"][0]["accepted"] = False
        else:
            evidence["removed"] = evidence["proposed"]
        _refresh(path, "diagnostics.json", evidence)
        with pytest.raises(ValueError, match="screen"):
            li.load_diagnostics(path / "diagnostics.json")
    altered = li.Record(result.diagnostics, proposed=())
    with pytest.raises(ValueError, match="screen proposals"):
        li.save(li.Record(result, proposed=(), diagnostics=altered), tmp_path / "bad")
    with pytest.raises(ValueError, match="components"):
        li.save(li.Record(result, components=("other",)), tmp_path / "bad")


def test_compact_and_detailed_decisions_are_identical(tmp_path):
    def round_trip(detail):
        r = li.analyze(X, screen=True, catalog=CATALOG, max_rank=2, replicates=3, max_iter=2,
                               detail=detail, seed=46)
        return li.load(li.save(r, tmp_path / str(detail)))
    compact, detailed = round_trip(False), round_trip(True)
    assert compact.proposed == detailed.proposed and compact.removed == detailed.removed
    assert "fits" not in compact.final and "fits" in detailed.final
    assert compact.final.rank == detailed.final.rank
    for a, b in zip(compact.final.ranks, detailed.final.ranks, strict=True):
        assert a.panel == b.panel and a.retained == b.retained
        assert a.replicates == b.replicates
        np.testing.assert_array_equal(a.refit_objectives, b.refit_objectives)
    np.testing.assert_array_equal(compact.final.refit.E, detailed.final.refit.E)


def test_replicate_cannot_override_detailed_numerical_fields(tmp_path):
    r = li.analyze(X, catalog=CATALOG, max_rank=1, replicates=1, max_iter=2, seed=42, detail=True).final
    path = li.save(r, tmp_path / "details") / "diagnostics.json"
    evidence = json.loads(path.read_text())
    evidence["ranks"][0]["replicates"][0]["sample_errors"] = [-1]
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="replicate fields"):
        li.load_diagnostics(path)
