"""Standalone matrices and the GRITIC-suite specimen interchange."""
import csv
import gzip
import hashlib
from importlib.metadata import version
import json

import numpy as np
import pytest

import libretto as li
from libretto.cli import main
from libretto.inputs import SBS96_CHANNELS
from libretto.storage import write_table


def run(command, out, *args):
    main([command, "--output-dir", str(out), *map(str, args)])
    return li.load(out)


@pytest.mark.parametrize("command", ["analyze", "fit", "screen", "refit"])
def test_cli_preserves_specimens_with_suffix_like_names(tmp_path, command):
    x, c = tmp_path / "X.tsv", tmp_path / "catalog.tsv"
    x.write_text("Type\tA\tA_CI_Low\tA_CI_High\na\t7\t4\t2\nb\t2\t1\t8\n")
    c.write_text("Type\tB\tC\na\t1\t0\nb\t0\t1\n")
    args = ["--counts", x]
    if command in ("analyze", "refit"):
        args.extend(["--catalog", c])
    if command == "analyze":
        args.extend(["--max-rank", 1, "--replicates", 1, "--seed", 42])
    elif command == "fit":
        args.extend(["--rank", 1, "--prepared", x, "--max-iter", 2, "--seed", 42])
    elif command == "screen":
        args.extend(["--exposures", x])
    result = run(command, tmp_path / "all", *args)
    if command == "analyze":
        result = result.initial
    names = ("A", "A_CI_Low", "A_CI_High")
    if command == "refit":
        assert result.targets == names
        single = run(command, tmp_path / "selected", *args, "--sample-id", names[1])
        assert single.targets == (names[1],)
        np.testing.assert_array_equal(single.E[:, 0], result.E[:, 1])
    else:
        assert result.specimens == names


@pytest.mark.parametrize("channels, references, sample, conflict", [
    (["a", "b"], [1, "1"], "sample", "1"),
    ([1, "1"], ["A", "B"], "sample", "1"),
    (["a", "b"], ["Mutation_Type", "B"], "sample", "Mutation_Type"),
    (["a", "b"], ["A", "B"], "Mutation_Type", "Mutation_Type"),
])
def test_plain_specimen_exports_reject_collisions_atomically(tmp_path, capsys, channels, references, sample, conflict):
    x, c, out = tmp_path / "X.tsv", tmp_path / "catalog.tsv", tmp_path / "refit"
    write_table(x, [[80], [20]], channels, [sample])
    write_table(c, np.eye(2), channels, references)
    with pytest.raises(SystemExit) as error:
        run("refit", out, "--counts", x, "--catalog", c)
    assert error.value.code == 2 and not out.exists()
    err = capsys.readouterr().err
    assert "duplicate" in err and conflict in err


def test_mixed_unambiguous_labels_survive_specimen_export(tmp_path):
    x, c, out = tmp_path / "X.tsv", tmp_path / "catalog.tsv", tmp_path / "refit"
    channels, references = [1, "r\r2"], ['s\t"3"\n', 4]
    write_table(x, [[80], [20]], channels, ["sample"])
    write_table(c, np.eye(2), channels, references)
    result = run("refit", out, "--counts", x, "--catalog", c)
    assert result.channels == tuple(channels) and result.references == tuple(references)
    plain = li.read_matrix(out / "sample_channel_assignment_probabilities.tsv")
    assert plain.rows == ("1", "r\r2") and plain.cols == ('s\t"3"\n', "4")
    np.testing.assert_array_equal(plain.values, np.eye(2))


def test_standalone_cli_and_messages(tmp_path, capsys):
    x = tmp_path / "X.csv"
    c = tmp_path / "catalog.txt"
    x.write_text("MutationType,A,B\na,75,25\nb,25,75\n")
    c.write_text("Type\tSBS1\tSBS5\nb\t0.2\t0.8\na\t0.8\t0.2\n")
    dest = tmp_path / "result"
    result = run("analyze", dest, "--screen", "--counts", x, "--catalog", c, "--cohort-id", "Lung",
                 "--seed", "123", "--replicates", "2", "--max-iter", "5", "--details")
    log = capsys.readouterr()
    assert log.out == f"Libretto wrote results for Lung to {dest}\n"
    assert "[libretto] Reading input tables" in log.err and "restart medoids" in log.err
    assert not hasattr(result.initial.ranks[1], "fits")
    assert result.final.match.channels == ("a", "b")
    report = json.loads((dest / "Lung_libretto_diagnostics.json").read_text())
    assert report["version"] == result.diagnostics.producer.version == version("libretto")
    assert report["seed"] == 123 and report["rank"] == result.final.rank
    assert report["settings"] == dict(result.final.settings)
    assert result.final.selection.rule == "fully_penalized"
    with (dest / "Lung_initial_rank_selection.tsv").open() as f:
        scores = list(csv.DictReader(f, delimiter="\t"))
    assert [int(r["Rank"]) for r in scores if r["Selected"] == "True"] == [result.initial.rank]
    np.testing.assert_array_equal([float(r["Penalized_Score"]) for r in scores],
                                  result.initial.selection.scores)
    assert li.read_matrix(dest / "Lung_initial_profiles.tsv").rows == ("a", "b")


def test_saved_match_reorders_catalog_for_new_counts(tmp_path):
    catalog = tmp_path / "catalog.tsv"
    catalog.write_text("Type\tSBS1\tSBS5\na\t0.8\t0.2\nb\t0.2\t0.8\n")
    w = tmp_path / "W.tsv"
    w.write_text("Type\tD1\nb\t0.8\na\t0.2\n")
    x = tmp_path / "X.csv"
    x.write_text("Type,first,second\na,20,80\nb,80,20\n")
    run("match", tmp_path / "panel", "--profiles", w, "--catalog", catalog)
    dest = tmp_path / "fit"
    result = run("refit", dest, "--counts", x, "--catalog", catalog, "--sample-id", "second",
                 "--match", tmp_path / "panel", "--no-diagnostics")
    assert result.targets == ("second",) and result.panel == ("SBS5",)
    assert not (dest / "second_libretto_diagnostics.json").exists()
    assert (dest / "second_channel_counts.tsv").read_text().splitlines() == [
        "Mutation_Type\tsecond", "a\t80", "b\t20"]
    with (dest / "second_signature_exposures.tsv").open() as f:
        entries = list(csv.reader(f, delimiter="\t"))
    assert entries[0] == ["Signature", "Assigned_Mutations", "Fraction", "Assigned"]
    assert [r[-1] for r in entries[1:]] == ["False", "True"]
    np.testing.assert_array_equal([float(r[1]) for r in entries[1:]], result.E[:, 0])


def test_gritic_sample_refit_round_trip(tmp_path, capsys):
    table = tmp_path / "mutations.tsv"
    table.write_text("Ref\tAlt\tContext\nC\tA\tACA>A\nC\tA\tNCA>A\n")
    c = tmp_path / "catalog.tsv"
    c.write_text("Type\tSBS1\tSBS5\n" + "".join(
        f"{ch}\t{int(i == 0)}\t{int(i == 1)}\n" for i, ch in enumerate(SBS96_CHANNELS)))
    dest = tmp_path / "suite"
    result = run("refit", dest, "--mutation-table", table, "--catalog", c, "--sample-id", "A",
                 "--catalog-name", "Custom")
    assert "skipped 1" in capsys.readouterr().err
    assignment = json.loads((dest / "A_signature_assignment.json").read_text())
    assert "skipped 1" in assignment["warnings"][0]
    diagnostics = json.loads((dest / "A_libretto_diagnostics.json").read_text())
    assert diagnostics["warnings"] == assignment["warnings"]
    assert assignment["catalog"] == "Custom" and assignment["method"] == "sparse_kl"
    assert assignment["libretto"]["methods"] == {"refit": "sparse_kl"}
    assert "solver" not in assignment["libretto"]
    assert assignment["catalog_sha256"] == hashlib.sha256(c.read_bytes()).hexdigest()
    assert assignment["assigned_signatures"] == ["SBS1"] and assignment["input_mutations"] == 1
    counts = li.read_matrix(dest / "A_SBS96_counts.tsv", numeric="counts")
    pred = li.reconstruct(counts, li.read_matrix(c), result)
    assert pred.cosine[0] == 1
    np.testing.assert_array_equal(li.read_matrix(dest / "A_SBS96_assignment_probabilities.tsv").values,
                                  pred.probabilities[0])
    assert (dest / "A_SBS96_reconstruction.tsv").read_text().splitlines()[0] == (
        "Mutation_Type\tObserved\tFitted\tResidual")
    with pytest.raises(ValueError, match="does not match"):
        li.reconstruct(li.Matrix(counts.values * 2), li.read_matrix(c), result)


def test_cli_defaults_failures_and_version(tmp_path, capsys):
    main(["defaults"])
    assert json.loads(capsys.readouterr().out) == dict(li.defaults())
    with pytest.raises(SystemExit) as exc:
        main(["defaults", "--catalog"])
    assert exc.value.code == 2 and "unrecognized arguments: --catalog" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr() == (f"libretto {version('libretto')}\n", "")
    out = tmp_path / "absent"
    args = ["refit", "--catalog", "missing.tsv", "--mutation-table", "input.tsv", "--output-dir", str(out)]
    with pytest.raises(SystemExit):
        main(args)
    log = capsys.readouterr()
    assert "--mutation-table requires --sample-id" in log.err and "Traceback" not in log.err
    assert not log.out and not out.exists()
    with pytest.raises(ValueError, match="requires --sample-id"):
        main([*args, "--debug"])
    for bad in ("../escape", "S/0", "S\n", "." * 20, "S.", "CON.txt", "S" * 207):
        with pytest.raises(SystemExit):
            main([*args, "--sample-id", bad])
    assert not out.exists()


def test_catalog_hash_uses_bytes_actually_fitted(tmp_path, monkeypatch):
    catalog = tmp_path / "COSMIC-MuSiCal_v3p2_SBS_WGS.txt.gz"
    raw = gzip.compress(b"Type\tSBS1\na\t1\n")
    catalog.write_bytes(raw)
    counts = tmp_path / "counts.tsv"
    counts.write_text("Type\tS1\na\t10\n")

    def replace_after_read(*args, **kwargs):
        catalog.write_bytes(b"new file")
        return li.refit(*args, **kwargs)

    monkeypatch.setattr("libretto.cli.refit", replace_after_read)
    out = tmp_path / "sample"
    run("refit", out, "--counts", counts, "--catalog", catalog)
    summary = json.loads((out / "S1_signature_assignment.json").read_text())
    assert summary["catalog"] == "COSMIC-MuSiCal_v3p2_SBS_WGS"
    assert summary["catalog_sha256"] == hashlib.sha256(raw).hexdigest()
