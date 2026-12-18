"""Test standalone and integrated command-line operations."""
import json
from pathlib import Path

import numpy as np
import pytest

import libretto as li
from libretto.cli import main

EXAMPLES = Path(__file__).parent.parent / "examples"
X = str(EXAMPLES / "counts.tsv")
C = str(EXAMPLES / "catalog.tsv")


def test_fixed_cutoffs(tmp_path):
    path = tmp_path / "match"
    main(["match", "--profiles", str(EXAMPLES/"profiles.tsv"), "--catalog", C,
          "--no-cleanup", "--out", str(path)])
    panel = tmp_path / "panel.json"
    main(["panel", "--match", str(path), "--out", str(panel)])
    assert json.loads(panel.read_text()) == ["A", "B"]
    for cmd in ("fit", "refit"):
        flags = ["--draws", "4", "--retain-draws", "--seed", str(2**64-1)] if cmd == "refit" else []
        main([cmd, "--counts", X, "--catalog", C, "--panel", str(panel),
              "--out", str(tmp_path / cmd), *flags])
        r = li.load(tmp_path / cmd)
        np.testing.assert_array_equal(r.H, li.read_matrix(X).values)
        if cmd == "refit":
            assert r.bootstrap.draws.exposures.shape == (3,4,2)
            assert r.bootstrap.seed == 2**64 - 1
            np.testing.assert_array_equal(r.bootstrap.draws.counts, r.bootstrap.draws.exposures)


def test_cli_evidence(tmp_path):
    co = pytest.importorskip("cornetto")
    path = tmp_path / "discovery"
    d = co.discover_cohort(li.read_matrix(X), max_rank=1, replicates=2, seed=17,
                           min_iter=2, max_iter=10, check_interval=1)
    co.save(d, path)
    common = ["--counts", X, "--catalog", C, "--no-cleanup", "--grid", "0.001"]
    full = tmp_path / "calibration"
    main(["calibrate-cohort", *common, "--discovery", str(path), "--out", str(full)])
    standalone = tmp_path / "single"
    main(["calibrate", *common, "--profiles", str(path/"initial-profiles.tsv"),
          "--diagnostics", str(path/"diagnostics.json"), "--exposures",
          str(path/"initial-exposures.tsv"), "--out", str(standalone)])
    assert li.load(full).final.panel == li.load(standalone).panel
    main(["refit", "--counts", X, "--catalog", C, "--calibration", str(full),
          "--panel", "active", "--draws", "0", "--out", str(tmp_path/"refit")])
    assert li.load(tmp_path/"refit").cutoff == .001
    main(["refit", "--counts", X, "--catalog", C, "--calibration", str(full),
          "--panel", "complete", "--draws", "0", "--seed", "1", "--out", str(tmp_path/"complete")])
    assert li.load(tmp_path/"complete").diagnostics.seed_origin == "explicit"
    with pytest.raises(SystemExit):
        main(["refit", "--counts", X, "--catalog", C, "--calibration", str(full),
              "--panel", "active", "--cutoff", "2", "--out", str(tmp_path/"invalid")])
    config = tmp_path / "settings.json"
    config.write_text('{"connections":0}')
    with pytest.raises(SystemExit):
        main(["refit", "--counts", X, "--catalog", C, "--calibration", str(full),
              "--panel", "active", "--settings", str(config), "--out", str(tmp_path/"invalid")])
    assert not (tmp_path/"invalid").exists()


def test_nested_missing_and_implicit_zero():
    from scipy.sparse import csr_matrix

    counts = [np.ma.array([1, 2], mask=[False, True])]
    with pytest.raises(ValueError, match="masked"):
        li.fit(counts, [[1]])
    result = li.refit(csr_matrix([[1,0],[0,1]]), np.eye(2), draws=0)
    np.testing.assert_array_equal(result.H, np.eye(2))


def test_exclusive_panel_publication(tmp_path, monkeypatch, capsys):
    import errno
    import os
    from libretto import cli

    saved = li.save(li.match(np.eye(2), np.eye(2), cleanup=False), tmp_path/"matched")
    assert saved.stat().st_mode & 0o077 == 0
    out = tmp_path/"panel.json"
    args = ["panel", "--match", str(saved), "--out", str(out)]
    def broken(path, panel):
        Path(path).write_text("[")
        raise OSError("interrupted")
    with monkeypatch.context() as ctx:
        ctx.setattr(cli, "write_json", broken)
        with pytest.raises(SystemExit):
            main(args)
    assert not out.exists()
    for code in errno.EPERM, errno.ENOTSUP:
        def unsupported(*args):
            raise OSError(code, "unsupported link")
        with monkeypatch.context() as ctx:
            ctx.setattr(os, "link", unsupported)
            with pytest.raises(SystemExit):
                main(args)
        error = capsys.readouterr().err
        assert str(out) in error and "unsupported link" in error
        assert list(tmp_path.iterdir()) == [saved]
    out.symlink_to(tmp_path/"absent")
    with pytest.raises(SystemExit):
        main(args)
    assert out.is_symlink() and not out.exists()
    out.unlink()
    link = os.link
    def competing(src, dest):
        Path(dest).write_text("another writer")
        return link(src, dest)
    with monkeypatch.context() as ctx:
        ctx.setattr(os, "link", competing)
        with pytest.raises(SystemExit):
            main(args)
    with pytest.raises(SystemExit):
        main(args)
    assert out.read_text() == "another writer"
    out.unlink()
    main(args)
    assert json.loads(out.read_text()) == [0, 1]


def test_numeric_policy_and_panel_help(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["fit", "--help"])
    assert "--calibration" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["refit", "--help"])
    assert "--calibration" in capsys.readouterr().out
    path = tmp_path/"matrix.tsv"
    path.write_text("id\ts\na\t1.0000000000000001\nb\t0\n")
    settings = tmp_path/"options.json"
    settings.write_text('{"units":"proportions","draws":0}')
    opts = ["--counts", str(path), "--catalog", C]
    main(["fit", *opts, "--out", str(tmp_path/"fit")])
    main(["refit", *opts, "--settings", str(settings), "--out", str(tmp_path/"refit")])
    assert li.load(tmp_path/"refit").diagnostics.seed_origin == "default"
    for extra in ([], ["--settings", str(settings), "--units", "counts"]):
        with pytest.raises(SystemExit):
            main(["refit", *opts, *extra, "--out", str(tmp_path/"invalid")])
        assert "line 2 column 2" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["fit", *opts, "--calibration", "other", "--out", str(tmp_path/"other")])


def test_cli_count_spellings(tmp_path, capsys):
    path = tmp_path / "input.tsv"
    args = ["refit", "--counts", str(path), "--catalog", C, "--draws", "0"]
    for token in ("9007199254740993", "9007199254740993.0", "9007199254740993e0",
                  "1e-400", "-1e-400", "1e400", "nan", ".125"):
        path.write_text(f"id\ts\na\t{token}\nb\t0\n")
        with pytest.raises(SystemExit):
            main([*args, "--out", str(tmp_path / "invalid")])
        assert "input.tsv line 2 column 2" in capsys.readouterr().err
        assert not (tmp_path / "invalid").exists()
    for n in (2**53, 2**53+2):
        path.write_text(f"id\ts\na\t{n}e0\nb\t0\n")
        out = tmp_path / str(n)
        main([*args, "--out", str(out)])
        assert li.load(out).burdens == (n,)


def test_named_positions_export(tmp_path):
    x = li.Matrix(np.eye(2), cols=[1, "1"], positions=[10, 40])
    for r in (li.refit(x, np.eye(2), draws=0), li.match(x, np.eye(2), cleanup=False)):
        folder = li.save(r, tmp_path / r.operation)
        for filename in (["weights"] if r.operation == "match" else ["exposures", "fractions"]):
            table = li.read_matrix(folder / f"{filename}.tsv")
            assert table.positions == (10, 40) and table.cols == x.cols


def test_explicit_nulls_and_wrong_panel_containers_do_not_widen_fit(tmp_path):
    settings = tmp_path / "settings.json"
    panel = tmp_path / "ids.json"
    out = tmp_path / "result"
    args = ["--catalog", C, "--counts", X, "--out", str(out)]
    for invalid in [None, {}, "A", True, [True], ["A", "A"], [], ["absent"]]:
        panel.write_text(json.dumps(invalid))
        with pytest.raises(SystemExit):
            main(["fit", *args, "--panel", str(panel)])
        assert not out.exists()
    for options in ['{"calibration": "bad"}', '{"panel":null}', '{"panel": ["A"], "panel": ["B"]}']:
        settings.write_text(options)
        with pytest.raises(SystemExit):
            main(["fit", *args, "--settings", str(settings)])
    panel.write_text('["A"]')
    settings.write_text('{"panel":["B"]}')
    main(["fit", *args, "--settings", str(settings), "--panel", str(panel)])
    assert li.load(out).offered == ("A",)


def test_component_export_validates_before_creating_missing_parent(tmp_path):
    saved = li.save(li.match(np.eye(2), np.eye(2), cleanup=False), tmp_path / "match")
    out = tmp_path / "new" / "panel.json"
    components, base = tmp_path / "components", tmp_path / "base"
    args = ["panel", "--match", str(saved), "--out", str(out)]
    for name in ["--components", "--base"]:
        components.write_text("null")
        with pytest.raises(SystemExit):
            main([*args, name, str(components)])
        assert not out.parent.exists()
    components.write_text("[]")
    base.write_text("[1]")
    main([*args, "--components", str(components), "--base", str(base)])
    assert json.loads(out.read_text()) == [1]


def test_proportion_burdens_explicit_or_omitted(tmp_path):
    x = tmp_path / "target.tsv"
    x.write_text("id\ts\na\t0.75\nb\t0.25\n")
    options = tmp_path / "options.json"
    args = ["refit", "--counts", str(x), "--catalog", C, "--units", "proportions", "--draws", "0"]
    for option, body in [("--burdens", "null"), ("--settings", '{"burdens": null}')]:
        options.write_text(body)
        with pytest.raises(SystemExit):
            main([*args, option, str(options), "--out", str(tmp_path / "invalid")])
    for n, payload in enumerate([None, "100", "[100]", '{"s":100}']):
        extra = []
        if payload:
            options.write_text(payload)
            extra = ["--burdens", str(options)]
        out = tmp_path / str(n)
        main([*args, *extra, "--out", str(out)])
        result = li.load(out)
        assert result.units == ("counts" if payload else "proportions")
        np.testing.assert_allclose(result.H[:, 0], [75, 25] if payload else [.75, .25])


def test_export_subset_ids_on_rows_and_columns(tmp_path):
    catalog = li.Matrix(np.eye(2), positions=[2, 5])
    x = li.Matrix(np.eye(2), positions=[10, 40])
    for result in [li.refit(x, catalog, draws=0), li.match(x, catalog, cleanup=False)]:
        path = li.save(result, tmp_path / result.operation)
        assert not li.load(path).reference_named
        for table in path.glob("*.tsv"):
            m = li.read_matrix(table)
            assert m.rows == (2, 5) and m.row_named
            assert m.cols == m.positions == (10, 40) and not m.col_named
            np.testing.assert_array_equal(m.values, np.eye(2))
    path = li.save(li.match(np.eye(2), catalog, cleanup=False), tmp_path / "unnamed")
    assert li.read_matrix(path / "weights.tsv").positions is None
