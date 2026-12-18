"""Exact input totals, reusable provenance and early output checks."""
import numpy as np
import pytest

import libretto as li
from libretto import cli, data


def test_burdens_preserve_integer_and_fractional_boundaries():
    exact = li.Matrix([[2**52, 3], [2**52, 5]])
    values = data.burdens(exact, integer=True)
    assert values == (2**53, 8) and all(isinstance(n, int) for n in values)
    large = li.Matrix([[2**53], [1]])
    assert data.burdens(large, integer=True) == (2**53 + 1,)
    with pytest.raises(ValueError, match="unsupported trial count"):
        data.burdens(li.Matrix([[2**62], [2**62]]), integer=True)
    fractional = li.Matrix([[.5], [2.**-55], [2.**-55], [2.**-55]])
    assert data.burdens(fractional) == (np.nextafter(.5, 1.),)
    with pytest.raises(ValueError, match="non-integer"):
        data.burdens(fractional, integer=True)


def test_library_versions_are_reused_but_mappings_are_private(monkeypatch):
    original = li.provenance()
    original["libraries"]["numpy"] = "changed"
    monkeypatch.setattr(data, "version", lambda name: pytest.fail(f"repeated lookup for {name}"))
    current = li.provenance()
    assert current["libraries"]["numpy"] == np.__version__
    assert set(current["libraries"]) == {"numpy", "scipy"}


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
