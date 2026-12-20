"""Tabular results for the suite and for subsequent matrix analyses."""
import csv
from math import fsum, isfinite

from .catalog import reconstruct
from .storage import encode, write_json, write_table


def _tsv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        # CRLF ensures bare carriage returns in names are quoted as well.
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def _catalog_tables(r, path, prefix, *, positions=None):
    d = r.diagnostics
    if r.operation == "match":
        tables = (("matches.tsv", r.B), ("raw_matches.tsv", r.raw_B))
    else:
        tables = (("named_exposures.tsv", r.E), ("fractions.tsv", r.fractions))
    for name, data in tables:
        write_table(path / (prefix + name), data, d.references, d.targets, axis="Signature",
                    row_named=d.reference_named, col_named=d.target_named,
                    positions=d.positions if positions is None else positions)


def _pass_tables(r, path, prefix):
    d = r.diagnostics
    write_table(path / (prefix + "profiles.tsv"), r.W, r.channels, r.components,
                axis="Mutation_Type", row_named=d.row_named, col_named=False,
                channel_system=d.get("channel_system"))
    write_table(path / (prefix + "exposures.tsv"), r.H, r.components, r.specimens,
                axis="Component", row_named=False, col_named=d.col_named, positions=d.positions)
    if r.operation == "fit":
        return
    _catalog_tables(r.match, path, prefix)
    _catalog_tables(r.refit, path, prefix, positions=d.positions)
    write_table(path / (prefix + "refit_objectives.tsv"), (row.refit_objectives for row in r.ranks),
                r.selection.tested_ranks, r.specimens, axis="Rank", col_named=d.col_named, positions=d.positions)
    header = ["Rank", "Selected", "Retained_Replicates", "Converged_Retained_Replicates", "Restart_Medoids",
              "Panel_Size", "Refit_Loss", "Panel_Cost", "Penalized_Score"]
    rows = ([row.rank, row.rank == r.rank, len(row.retained), row.retained_converged,
             len(row.restart_medoids), len(row.panel), loss, cost, score]
            for row, loss, cost, score in zip(r.ranks, r.selection.refit_loss, r.selection.panel_cost,
                                               r.selection.scores, strict=True))
    _tsv(path / (prefix + "rank_selection.tsv"), header, rows)


def summaries(result, path, prefix):
    if result.operation == "analyze":
        _pass_tables(result.initial, path, prefix + "initial_")
        if result.cleaned:
            _pass_tables(result.cleaned, path, prefix + "cleaned_")
    elif result.operation in ("pass", "fit"):
        _pass_tables(result, path, prefix)
    elif result.operation in ("match", "refit"):
        _catalog_tables(result, path, prefix)
    elif result.operation == "screen":
        write_json(path / (prefix + "proposals.json"), encode(result.proposed))
    else:
        raise ValueError("unknown analysis operation")


def specimen_tables(path, counts, catalog, result, catalog_name, catalog_path, catalog_digest, notices):
    """Publish a single refit's point estimates in the suite's specimen layout."""
    sid, = counts.cols
    # These plain tables have no typed sidecar. References also serve as headers.
    count_header = ["Mutation_Type", sid]
    probability_header = ["Mutation_Type", *result.references]
    for axis, labels in (("channel", counts.rows), ("count header", count_header),
                         ("probability header", probability_header)):
        seen = set()
        for name in map(str, labels):
            if name in seen:
                raise ValueError(f"duplicate {axis} label {name!r} in plain specimen tables")
            seen.add(name)
    prediction = reconstruct(counts, catalog, result)
    observed, fitted = counts.values[:, 0], prediction.fitted[0]
    exposures = result.E[:, 0]
    system = "SBS96" if result.channel_system == "SBS96" else "channel"
    outputs = {}

    def table(name, header, rows):
        filename = f"{sid}_{name}.tsv"
        _tsv(path / filename, header, rows)
        outputs[name.lower()] = filename

    table("signature_exposures", ["Signature", "Assigned_Mutations", "Fraction", "Assigned"],
          zip(result.references, exposures, result.fractions[:, 0], exposures > 0, strict=True))
    values = [int(v) if v.is_integer() else v for v in observed]
    table(f"{system}_counts", count_header, zip(counts.rows, values, strict=True))
    table(f"{system}_assignment_probabilities", probability_header,
          ([channel, *row] for channel, row in zip(counts.rows, prediction.probabilities[0], strict=True)))
    table(f"{system}_reconstruction", ["Mutation_Type", "Observed", "Fitted", "Residual"],
          zip(counts.rows, values, fitted, observed - fitted, strict=True))
    active = sorted((j for j, value in enumerate(exposures) if value > 0),
                    key=lambda j: (-exposures[j], str(result.references[j])))
    cosine = float(prediction.cosine[0])
    write_json(path / f"{sid}_signature_assignment.json", {
        "sample_id": sid, "input_mutations": result.totals[0], "catalog": catalog_name,
        "catalog_path": str(catalog_path), "catalog_sha256": catalog_digest,
        "catalog_signature_count": len(result.references), "method": result.methods.refit, "penalty": result.penalty,
        "assigned_signature_count": len(active), "assigned_signatures": [result.references[j] for j in active],
        "signature_assignments": [dict(signature=result.references[j], assigned_mutations=float(exposures[j]),
                                       fraction=float(result.fractions[j, 0])) for j in active],
        "cosine_similarity": cosine if isfinite(cosine) else None, "total_fitted_mutations": fsum(exposures),
        "libretto": dict(encode(result.producer), methods=encode(result.methods),
                         input=result.target_id, catalog=result.catalog_id),
        "warnings": [*notices, *result.warnings], "bootstraps": 0, "outputs": outputs,
    })
