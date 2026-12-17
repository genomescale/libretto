"""Human-readable coefficient tables and ordered panel reports."""
from .storage import _dump, _encode, write_table


def _coefficients(r, path, key, prefix=""):
    # An unnamed subset can carry original column positions. On the row
    # axis the table format expresses those positions as explicit typed IDs.
    row_named = r.reference_named or r.references != tuple(range(len(r.references)))
    write_table(path / (prefix + {"B": "weights", "H": "exposures",
                                 "fractions": "fractions"}[key] + ".tsv"),
                r[key], r.references, r.targets, row_named=row_named,
                col_named=r.target_named, positions=r.diagnostics.positions)


def _calibration(r, path, prefix=""):
    _coefficients(r.match, path, "B", prefix)
    _dump(path / (prefix + "calibration.json"), _encode(dict(
        panel=r.panel, active_panel=r.active_panel, positive_trainers=r.positive_trainers,
        matching_cutoff=r.matching_cutoff, refit_cutoff=r.refit_cutoff)))


def summaries(result, path):
    if result.operation in ("fit", "refit", "match"):
        _coefficients(result, path, "B" if result.operation == "match" else "H")
        if result.operation == "refit":
            _coefficients(result, path, "fractions")
        _dump(path / "panel.json", _encode(result.panel))
    elif result.operation == "calibrate":
        _calibration(result, path)
    elif result.operation == "calibrate_cohort":
        _calibration(result.initial, path, "initial-")
        if result.cleaned:
            _calibration(result.cleaned, path, "cleaned-")
        _dump(path / "removed-panels.json", _encode(result.removed_panels))
    else:
        raise ValueError("unknown analysis operation")
