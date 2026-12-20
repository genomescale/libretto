"""Public CLI, verification and independent evidence checks."""
import json
from pathlib import Path

import numpy as np
import pytest

import libretto as li
from libretto.cli import main

EXAMPLES = Path(__file__).parent.parent / "examples"
CATALOG = EXAMPLES / "catalog.tsv"


@pytest.mark.parametrize("kind", ["file", "directory", "dangling link"])
def test_cli_rejects_occupied_output_before_reading_inputs(tmp_path, kind, capsys):
    out = tmp_path / "taken"
    if kind == "file":
        out.touch()
    elif kind == "directory":
        out.mkdir()
    else:
        out.symlink_to(tmp_path / "absent")
    with pytest.raises(SystemExit) as exc:
        main(["analyze", "--counts", str(tmp_path / "missing.tsv"), "--catalog", str(CATALOG),
              "--output-dir", str(out)])
    assert exc.value.code == 2
    assert f"output exists: {out}" in capsys.readouterr().err


def test_cli_rechecks_output_after_analysis(tmp_path, monkeypatch, capsys):
    out = tmp_path / "occupied-later"
    counts = str(EXAMPLES / "counts.tsv")

    def screen(x, h):
        result = li.screen(x, h)
        out.mkdir()
        return result

    monkeypatch.setattr("libretto.cli.screen", screen)
    with pytest.raises(SystemExit):
        main(["screen", "--counts", counts, "--exposures", counts, "--output-dir", str(out)])
    assert f"output exists: {out}" in capsys.readouterr().err
    assert not list(out.iterdir())


def test_cli_discovery_screen_cohort_fit(tmp_path):
    counts = str(EXAMPLES / "counts.tsv")
    def cli(command, *args):
        path = tmp_path / (command + ("-screen" if "--screen" in args else ""))
        main([command, "--counts", counts, "--output-dir", str(path), *args])
        return li.load(path)
    fast = ("--catalog", str(CATALOG), "--settings", str(EXAMPLES / "short.json"),
            "--seed", "17", "--workers", "2")
    single = cli("analyze", *fast, "--no-bootstrap", "--burden-multiplier", "none").final
    assert single.settings.bootstrap is False and single.settings.burden_multiplier is None
    result = cli("analyze", "--screen", *fast)
    assert result.cleaned is None
    proposed = cli("screen", "--exposures", str(tmp_path / "analyze" / "initial_exposures.tsv"))
    assert not proposed.removed
    fitted = cli("fit", "--prepared", counts, "--rank", "1", "--max-iter", "2")
    assert fitted.iterations == 2


def test_files_typed_positions(tmp_path):
    path = tmp_path / "counts.tsv"
    path.write_text("id\t1\t1\na\t1\t2\nb\t3\t4\n")
    with pytest.raises(ValueError):
        li.read_matrix(path)
    meta = Path(str(path) + ".json")
    meta.write_text(json.dumps(dict(cols=[1,"1"], positions=[1,3])))
    counts = li.read_matrix(path)
    assert counts.cols == (1,"1") and counts.positions == (1,3)
    path.write_text("id\t1\t1\na\t1\t2\nb\t3\t9007199254740993\n")
    with pytest.raises(ValueError):
        li.read_matrix(path)
    path.write_text("id\t1\t1\na\t1\t2\nb\t3\t\n")
    with pytest.raises(ValueError):
        li.read_matrix(path)


def test_verify_rejects_conflicting_history_and_axes():
    x = li.Matrix([[2,3],[2,1]], cols=("a","b"))
    r = li.analyze(x, catalog=np.eye(2), max_rank=1, replicates=1, max_iter=2, seed=3).final
    d = r.diagnostics
    h = li.Matrix(r.H, cols=("b","a"))
    for bad in (li.Record(d, col_named=False),
                li.Record(d, specimens=("A","B"), history=li.Record(d.history, original_specimens=("A","B"))),
                li.Record(d, ranks=(li.Record(d.ranks[0], replicates=(None,)),))):
        with pytest.raises(ValueError):
            li.verify(x, W=r.W, diagnostics=bad)
    with pytest.raises(ValueError):
        li.verify(x, W=r.W, H=h, diagnostics=li.Record(d, H_id=li.fingerprint(h)))
    with pytest.raises(ValueError):
        li.verify(x, analysis=li.Record(r, components=(False,)))
    with pytest.raises(ValueError):
        li.verify(x, analysis=li.Record(r, H=r.H+.1))
    newer = li.Record(d, producer=li.Record(d.producer, version="0.1.1"))
    with pytest.raises(ValueError, match="catalog provenance"):
        li.verify(x, W=r.W, diagnostics=newer)


def test_verified_screen_completed():
    x = np.ones((2, 2))
    d = li.analyze(x, screen=True, catalog=np.eye(2), seed=10, max_rank=1, replicates=1, max_iter=1)
    for screen in (li.Record(d.diagnostics.screen, completed=False),
                   li.Record(d.diagnostics.screen, proposed=(li.Record(position=123),))):
        with pytest.raises(ValueError):
            li.verify(x, W=d.final.W, diagnostics=li.Record(d.diagnostics, screen=screen))


def test_nested_mask_and_logical_matrix_identity():
    from scipy.sparse import csr_array

    values = [[0, 1], [2, 0]]
    dense = li.Matrix(values)
    sparse = li.Matrix(csr_array(values))
    assert li.fingerprint(dense) == li.fingerprint(sparse)
    with pytest.raises(ValueError, match="masked"):
        li.Matrix([np.ma.array([1, 2], mask=[False, True])])


def test_explicit_positional_training_axis_survives_export(tmp_path):
    x = li.Matrix([[3, 3, 3], [1, 1, 1]], positions=(0, 2, 3))
    r = li.analyze(x, catalog=np.eye(2), max_rank=1, replicates=1, max_iter=2, seed=3).final
    path = li.save(r, tmp_path/"discovery")
    h = li.read_matrix(path/"exposures.tsv")
    assert h.cols == (0, 2, 3) and not h.col_named
    assert li.verify(x, W=r.W, H=h, diagnostics=r.diagnostics).X.cols == x.cols
    for key in ("sampling", "generator", "streams", "ordering"):
        bad = li.Record(r.diagnostics, **{key: "unknown"})
        with pytest.raises(ValueError, match="unsupported"):
            li.verify(x, W=r.W, diagnostics=bad)


@pytest.mark.parametrize("token", ["9007199254740993", "9007199254740993.0",
                                   "9007199254740993e0", "-1e-400", "1e-400", "1e400", "nan"])
def test_cli_numeric_token_context(tmp_path, token, capsys):
    x = tmp_path / "input.tsv"
    x.write_text(f"id\tx\na\t{token}\nb\t1\n")
    with pytest.raises(SystemExit):
        main(["analyze", "--counts", str(x), "--catalog", str(CATALOG),
              "--output-dir", str(tmp_path/"bad")])
    assert "input.tsv line 2 column 2" in capsys.readouterr().err


@pytest.mark.parametrize("token,expected", [(".125", 1.125), ("9007199254740992.0", 2**53 + 1),
                                            ("9007199254740994e0", 2**53 + 3)])
def test_cli_fractional_and_integral_observations(tmp_path, token, expected):
    x = tmp_path / "input.tsv"
    x.write_text(f"id\tx\na\t{token}\nb\t1\n")
    main(["analyze", "--counts", str(x), "--catalog", str(CATALOG),
          "--replicates", "1", "--max-iter", "2",
          "--output-dir", str(tmp_path/"good"), "--seed", "1"])
    assert li.load(tmp_path/"good").final.diagnostics.burdens == (expected,)
