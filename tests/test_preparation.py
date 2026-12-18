"""Public package metadata and early output checks."""
import pytest

import intermezzo
import libretto as li
from libretto import cli


def test_standalone_provenance():
    current = li.provenance()
    assert current["package"] == "libretto"
    assert current["version"] == li.__version__
    assert current["libraries"]["intermezzo"] == intermezzo.__version__
    assert set(current["libraries"]) == {"intermezzo", "numpy", "scipy"}


@pytest.mark.parametrize("kind", ["file", "directory", "dangling link"])
@pytest.mark.parametrize("args", [
    ["panel", "--match", "missing"],
    ["refit", "--counts", "missing", "--catalog", "missing", "--settings", "missing"],
])
def test_occupied_destination_rejected_before_inputs(tmp_path, kind, args, capsys):
    out = tmp_path / "taken"
    if kind == "file":
        out.touch()
    elif kind == "directory":
        out.mkdir()
    else:
        out.symlink_to(tmp_path / "absent")
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--out", str(out)])
    assert exc.value.code == 2
    assert f"output exists: {out}" in capsys.readouterr().err


def test_save_rechecks_destination_after_analysis(tmp_path, monkeypatch, capsys):
    out = tmp_path / "result"

    def analyze(command, args):
        out.symlink_to(tmp_path / "absent")
        return li.fit([1], [[1.]])

    monkeypatch.setattr(cli, "_run", analyze)
    with pytest.raises(SystemExit):
        cli.main(["fit", "--counts", "x", "--catalog", "c", "--out", str(out)])
    assert f"output exists: {out}" in capsys.readouterr().err
    assert out.is_symlink() and not out.exists()
