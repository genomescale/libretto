"""Catalog-aware discovery and independent sparse KL commands."""
import numpy as np
import pytest

import libretto as li
from libretto.cli import main


@pytest.fixture
def inputs(tmp_path):
    catalog = tmp_path / "catalog.tsv"
    profiles = tmp_path / "profiles.tsv"
    counts = tmp_path / "counts.tsv"
    catalog.write_text("id\tA\tB\na\t0.6\t0.2\nb\t0.3\t0.3\nc\t0.1\t0.5\n")
    profiles.write_text("id\tW1\na\t0.56\nb\t0.30\nc\t0.14\n")
    counts.write_text("id\tS1\tS2\na\t560\t200\nb\t300\t300\nc\t140\t500\n")
    return str(catalog), str(profiles), str(counts)


def test_match_and_refit_with_or_without_the_matched_panel(tmp_path, inputs):
    catalog, profiles, counts = inputs
    (tmp_path / "profiles.tsv.json").write_text('{"positions":[7]}')
    (tmp_path / "counts.tsv.json").write_text('{"positions":[4,11]}')
    matched = tmp_path / "matched"
    main(["match", "--catalog", catalog, "--profiles", profiles, "--penalty", "0.01",
          "--no-cleanup", "--output-dir", str(matched)])
    result = li.load(matched)
    assert result.panel == ("A",)
    np.testing.assert_array_equal(result.B, [[1.], [0.]])
    for name, values in [("matches.tsv", result.B), ("raw_matches.tsv", result.raw_B)]:
        table = li.read_matrix(matched / name)
        assert table.rows == ("A", "B") and table.cols == ("W1",) and table.positions == (7,)
        np.testing.assert_array_equal(table.values, values)
    args = ["refit", "--counts", counts, "--catalog", catalog, "--penalty", "0.001"]
    restricted = tmp_path / "restricted"
    main([*args, "--match", str(matched), "--output-dir", str(restricted)])
    fitted = li.load(restricted)
    np.testing.assert_allclose(fitted.E, [[1000, 1000], [0, 0]])
    for name, values in [("named_exposures.tsv", fitted.E), ("fractions.tsv", fitted.fractions)]:
        table = li.read_matrix(restricted / name)
        assert table.rows == ("A", "B") and table.cols == ("S1", "S2") and table.positions == (4, 11)
        np.testing.assert_array_equal(table.values, values)
    full = tmp_path / "full"
    main([*args, "--output-dir", str(full)])
    np.testing.assert_allclose(li.load(full).E, [[900, 0], [100, 1000]], atol=1e-5)


@pytest.mark.parametrize("command", ["discover", "cohort"])
@pytest.mark.parametrize("start_args,starts", [([], 4), (["--starts", "2"], 2)])
def test_catalog_discovery_and_settings(tmp_path, inputs, command, start_args, starts):
    catalog, _, counts = inputs
    config = tmp_path / "settings.json"
    config.write_text('{"max_rank":2,"replicates":2,"max_iter":4,"min_iter":2,'
                      '"check_interval":1,"channel_seed":17,"match_cleanup":true}')
    out = tmp_path / command
    main([command, "--counts", counts, "--catalog", catalog, "--settings", str(config),
          "--seed", "42", "--channel-seed", "63", *start_args, "--max-medoids", "0",
          "--embedding-dimension", "1",
          "--match-penalty", "0.02", "--refit-penalty", "0.002", "--no-match-cleanup",
          "--output-dir", str(out)])
    result = li.load(out)
    run = result.final if command == "cohort" else result
    assert run.selection.rule == "channel_minimum"
    assert run.settings.starts == starts and run.settings.max_medoids == 0
    assert run.settings.embedding_dimension == run.ranks[1].embedding_dimension == 1
    assert run.settings.channel_seed == 63 and run.settings.match_cleanup is False
    assert run.selection.channel_partitions == 100
    assert run.settings.match_penalty == .02 and run.settings.refit_penalty == .002
    assert run.match.B.shape == (2, run.rank)
    assert run.refit.E.shape == (2, len(run.specimens))
    np.testing.assert_allclose(run.refit.E.sum(axis=0), run.diagnostics.burdens)
    prefix = "initial_" if command == "cohort" else ""
    losses = li.read_matrix(out / (prefix + "channel_loss.tsv"))
    assert losses.rows == (1, 2) and losses.cols == run.specimens and losses.positions == run.positions
    np.testing.assert_array_equal(losses.values, [r.channel_loss for r in run.ranks])
    for name, values in [("matches.tsv", run.match.B), ("raw_matches.tsv", run.match.raw_B),
                         ("named_exposures.tsv", run.refit.E), ("fractions.tsv", run.refit.fractions)]:
        table = li.read_matrix(out / (prefix + name))
        assert table.rows == ("A", "B")
        if name.endswith("matches.tsv"):
            assert not table.col_named and table.cols == run.components
        else:
            assert table.cols == run.specimens and table.positions == run.positions
        np.testing.assert_array_equal(table.values, values)


@pytest.mark.parametrize("command", ["discover", "cohort"])
def test_discovery_requires_a_catalog(tmp_path, inputs, command, capsys):
    _, _, counts = inputs
    out = tmp_path / "missing"
    with pytest.raises(SystemExit) as exc:
        main([command, "--counts", counts, "--output-dir", str(out)])
    assert exc.value.code == 2 and "required: --catalog" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("option", ["selection", "selection-alpha", "gap-distance", "consensus",
                                    "filter", "filter-alpha", "tail-percentile"])
def test_removed_cli_options_are_rejected(tmp_path, inputs, option, capsys):
    catalog, _, counts = inputs
    out = tmp_path / "retired"
    with pytest.raises(SystemExit) as exc:
        main(["discover", "--counts", counts, "--catalog", catalog, "--output-dir", str(out),
              f"--{option}", "unused"])
    assert exc.value.code == 2 and f"unrecognized arguments: --{option}" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("command", ["fit", "discover", "cohort"])
def test_cli_rejects_initializer_flag_and_setting(tmp_path, inputs, command, capsys):
    catalog, _, counts = inputs
    out = tmp_path / command
    args = ["--prepared", counts, "--rank", "2"] if command == "fit" else [
        "--counts", counts, "--catalog", catalog]
    config = tmp_path / "settings.json"
    config.write_text('{"initialization": "random"}')
    for option in (["--initialization", "random"], ["--settings", str(config)]):
        with pytest.raises(SystemExit) as exc:
            main([command, *args, "--output-dir", str(out), *option])
        assert exc.value.code == 2 and "initialization" in capsys.readouterr().err
        assert not out.exists()


def test_refit_requires_the_same_catalog_and_a_match_operation(tmp_path, inputs, capsys):
    catalog, profiles, counts = inputs
    source = tmp_path / "source"
    main(["match", "--catalog", catalog, "--profiles", profiles, "--no-cleanup",
          "--output-dir", str(source)])
    changed = tmp_path / "changed.tsv"
    changed.write_text("id\tA\tB\na\t0.5\t0.2\nb\t0.3\t0.3\nc\t0.2\t0.5\n")
    other = tmp_path / "different-operation"
    main(["refit", "--counts", counts, "--catalog", catalog, "--output-dir", str(other)])
    out = tmp_path / "invalid"
    for directory, reference, error in [(source, str(changed), "catalog differs"),
                                        (other, catalog, "saved match result")]:
        with pytest.raises(SystemExit) as exc:
            main(["refit", "--counts", counts, "--catalog", reference,
                  "--match", str(directory), "--output-dir", str(out)])
        assert exc.value.code == 2 and error in capsys.readouterr().err
        assert not out.exists()


def test_refit_rejects_conflicting_channel_system(tmp_path, inputs, capsys):
    catalog, profiles, counts = inputs
    (tmp_path / "profiles.tsv.json").write_text('{"channel_system":"original"}')
    (tmp_path / "counts.tsv.json").write_text('{"channel_system":"other"}')
    source = tmp_path / "match"
    main(["match", "--catalog", catalog, "--profiles", profiles, "--output-dir", str(source)])
    with pytest.raises(SystemExit) as exc:
        main(["refit", "--counts", counts, "--catalog", catalog,
              "--match", str(source), "--output-dir", str(tmp_path / "bad")])
    assert exc.value.code == 2 and "channel system" in capsys.readouterr().err
