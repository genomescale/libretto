"""Discover, screen, match and refit mutational signatures."""
import argparse
import csv
import json
import logging
from pathlib import Path
import re
import sys
import time
import warnings

from .inputs import align_catalog, load_counts
from .storage import _publish, check_destination, encode, read_catalog, read_json, write_json
from .tables import specimen_tables
from . import (__version__, defaults, discover, discover_cohort, fingerprint, fit, load, match,
               read_matrix, refit, screen)


_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def _portable(value):
    # Reserve space for GRITIC's longest sample output suffix.
    return (isinstance(value, str) and len(value) <= 206 and _ID.fullmatch(value)
            and not value.endswith(".")
            and not re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9]", value.partition(".")[0], re.I))


def _identifier(value):
    if not _portable(value):
        raise argparse.ArgumentTypeError(f"expected a portable ID matching {_ID.pattern} up to 206 characters")
    return value


def _catalog_name(name):
    if not name.strip() or any(c in name for c in "\t\r\n"):
        raise ValueError("catalog name must be a nonempty single-line name")
    return name.strip()


def parser():
    root = argparse.ArgumentParser(prog=__package__, description=__doc__, allow_abbrev=False)
    root.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = root.add_subparsers(dest="command", required=True)
    settings = commands.add_parser("defaults", allow_abbrev=False, help="print scientific settings as JSON")
    settings.add_argument("--catalog", action="store_true", help="show the catalog-aware discovery defaults")
    operations = {
        "cohort": "Discover signatures, screen specimens and repeat discovery if needed.",
        "discover": "Run one discovery pass across candidate ranks.",
        "match": "Match de novo profiles to a reference catalog using sparse KL.",
        "refit": "Fit catalog exposures to counts or a single GRITIC mutation table.",
        "screen": "Propose specimen exclusions from counts and de novo exposures.",
        "fit": "Fit a prepared matrix once at a fixed rank.",
    }
    scientific = defaults(catalog=True)
    for cmd, description in operations.items():
        p = commands.add_parser(cmd, help=description, description=description,
                                allow_abbrev=False, argument_default=argparse.SUPPRESS)
        outputs = p.add_argument_group("Outputs and reporting")
        outputs.add_argument("--output-dir", required=True, type=Path, help="new directory for this analysis")
        outputs.add_argument("--details", action="store_true", help="show fit details on standard error")
        outputs.add_argument("--no-diagnostics", action="store_true", help="omit the CLI run report")
        outputs.add_argument("--debug", action="store_true", help="show a traceback on failure")
        if cmd == "refit":
            p.add_argument("--sample-id", type=_identifier, help="select a count column or name the mutation table specimen")
            p.add_argument("--catalog-name", help="catalog name for the assignment report")
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--mutation-table", help="GRITIC TSV with Ref, Alt and Context, requires --sample-id")
        else:
            p.add_argument("--cohort-id", type=_identifier, help="prefix result tables with this cohort ID")
            source = p
        if cmd != "match":
            source.add_argument("--counts", required=cmd not in ("fit", "refit"),
                                help="labeled channel-by-specimen count table (TSV or CSV, optionally gzip)")
        if cmd in ("discover", "cohort", "match", "refit"):
            p.add_argument("--catalog", required=cmd in ("match", "refit"),
                           help="labeled channel-by-signature table (TSV or CSV, optionally gzip)")
        if cmd in ("match", "refit"):
            penalty = scientific.match_penalty if cmd == "match" else scientific.refit_penalty
            p.add_argument("--penalty", type=float, help=f"KL penalty per active signature (default {penalty})")
            if cmd == "match":
                p.add_argument("--profiles", required=True, help="de novo profile table")
                p.add_argument("--cleanup", action=argparse.BooleanOptionalAction,
                               help="apply one SBS96 background cleanup pass")
            else:
                p.add_argument("--match", metavar="DIR",
                               help="restrict candidates to the panel of a saved match")
            continue
        if cmd == "screen":
            p.add_argument("--exposures", required=True, help="original-scale exposure table")
            continue
        p.add_argument("--settings", help="JSON object of scientific settings")
        p.add_argument("--seed", type=int, help="unsigned 64-bit seed, generated if omitted")
        p.add_argument("--initialization")
        p.add_argument("--embedding-dimension", type=int)
        p.add_argument("--max-iter", type=int)
        p.add_argument("--min-iter", type=int)
        p.add_argument("--check-interval", type=int)
        p.add_argument("--tolerance", type=float)
        if cmd == "fit":
            p.add_argument("--prepared", required=True, help="prepared fitting table")
            p.add_argument("--rank", required=True, type=int)
            continue
        p.add_argument("--workers", type=int, help="parallel fitting workers (default 1)")
        p.add_argument("--retain-fits", dest="detail", action=argparse.BooleanOptionalAction,
                       help="retain numerical results for every bootstrap fit")
        for name, explanation in {
            "min_rank": "smallest candidate rank",
            "max_rank": "largest candidate rank, capped by the specimen count",
            "replicates": "bootstrap draws per rank",
            "starts": "initial fits competing on each draw above rank one",
            "max_medoids": "maximum restart medoids, 0 disables restarts",
        }.items():
            p.add_argument("--" + name.replace("_", "-"), type=int,
                           help=f"{explanation} (default {scientific[name]})")
        p.add_argument("--channel-seed", type=int, help="seed for the 20 held-out channel partitions")
        for name in ("bootstrap", "normalize", "match-cleanup"):
            p.add_argument("--" + name, action=argparse.BooleanOptionalAction)
        p.add_argument("--filter", type=lambda s: None if s == "none" else s)
        p.add_argument("--consensus", help="consensus method (defaults to medoid with a catalog)")
        p.add_argument("--selection", help="rank selector (defaults to channel_minimum with a catalog)")
        p.add_argument("--gap-distance")
        p.add_argument("--burden-multiplier", type=lambda s: None if s == "none" else float(s))
        for name in ("filter-multiplier", "filter-alpha", "tail-percentile", "mean-threshold",
                     "min-threshold", "retention-threshold", "selection-alpha",
                     "match-penalty", "refit-penalty"):
            p.add_argument("--" + name, type=float)
    return root


def _message(text):
    print("[libretto]", " ".join(str(text).splitlines()), file=sys.stderr, flush=True)


def _saved_panel(path, counts, catalog):
    saved = load(path)
    if saved.operation != "match":
        raise ValueError("--match requires a saved match result")
    if saved.channel_system and any(m.channel_system not in (None, saved.channel_system)
                                    for m in (counts, catalog)):
        raise ValueError("channel system differs from the saved match")
    # A saved match may have used a different order of the same labeled channels.
    original = catalog
    if saved.channels != catalog.rows:
        from .data import Matrix
        if not catalog.row_named or set(saved.channels) != set(catalog.rows):
            raise ValueError("catalog differs from the saved match")
        indices = {name: i for i, name in enumerate(catalog.rows)}
        original = Matrix(catalog.values[[indices[c] for c in saved.channels]], saved.channels,
                          catalog.cols if catalog.col_named else None)
    if saved.catalog_id != fingerprint(original):
        raise ValueError("catalog differs from the saved match")
    return saved.panel


def _run(command, args, notices):
    start = time.monotonic()
    out = check_destination(args.pop("output_dir"))
    details = args.pop("details", False)
    diagnostics = not args.pop("no_diagnostics", False)
    sample = args.pop("sample_id", None)
    label = args.pop("cohort_id", None)
    catalog_name = args.pop("catalog_name", None)
    files = {name: args[name] for name in ("counts", "mutation_table", "catalog", "match", "settings",
                                           "prepared", "profiles", "exposures") if name in args}
    _message("Reading input tables")
    config = read_json(args.pop("settings")) if "settings" in args else {}
    if not isinstance(config, dict):
        raise ValueError("settings must be a JSON object")
    counts = catalog = None
    if "counts" in args or "mutation_table" in args:
        counts = load_counts(args.pop("counts", None), args.pop("mutation_table", None), sample)
        if details:
            _message(f"Read {counts.shape[0]} channels and {counts.shape[1]} specimens")
    profiles = read_matrix(args.pop("profiles")) if command == "match" else None
    if "catalog" in args:
        catalog_path = Path(args.pop("catalog"))
        original, catalog_digest = read_catalog(catalog_path)
        catalog = align_catalog(original, profiles if command == "match" else counts)
        if command == "refit":
            stem = catalog_path.with_suffix("") if catalog_path.suffix.lower() in (".gz", ".bgz") else catalog_path
            catalog_name = _catalog_name(stem.stem if catalog_name is None else catalog_name)
        if details:
            _message(f"Read {catalog.shape[1]} reference signatures")
    _message(f"Running {command}")
    if command == "match":
        result = match(profiles, catalog, **args)
    elif command == "refit":
        if counts.shape[1] == 1 and sample is None:
            name = counts.cols[0]
            if _portable(name):
                sample = name
        panel = _saved_panel(args.pop("match"), counts, catalog) if "match" in args else None
        result = refit(counts, catalog, panel=panel, **args)
    elif command == "fit":
        result = fit(read_matrix(args.pop("prepared")), args.pop("rank"), X=counts, **(config | args))
    elif command == "screen":
        result = screen(counts, read_matrix(args["exposures"]))
    else:
        func = discover if command == "discover" else discover_cohort
        result = func(counts, catalog=catalog, **(config | args))

    label = sample or label
    prefix = f"{label}_" if label else ""

    def write_extra(stage):
        if sample:
            specimen_tables(stage, counts, catalog, result, catalog_name, catalog_path.resolve(),
                            catalog_digest, notices)
        if diagnostics:
            run = result.final if command == "cohort" else result
            summary = dict(tool=__package__, version=__version__, operation=command,
                           inputs=files, warnings=[*notices, *encode(result.warnings)],
                           outputs=sorted(p.name for p in stage.iterdir()),
                           elapsed_seconds=time.monotonic() - start)
            if catalog is not None:
                summary["catalog_sha256"] = catalog_digest
            for key in ("seed", "rank", "settings", "panel", "penalty"):
                if key in run:
                    summary[key] = encode(run[key])
            write_json(stage / (prefix + "libretto_diagnostics.json"), summary)

    messages = result.warnings
    for message in messages if details else messages[:3]:
        _message(f"warning: {message}")
    if not details and len(messages) > 3:
        _message(f"{len(messages) - 3} further warnings recorded in diagnostics.json")
    _message("Writing results")
    _publish(result, out, prefix=prefix, write_extra=write_extra)
    print(f"Libretto wrote results for {label or command} to {out}")


def main(argv=None):
    root = parser()
    args = vars(root.parse_args(argv))
    command = args.pop("command")
    if command == "defaults":
        print(json.dumps(dict(defaults(catalog=args["catalog"])), indent=2))
        return
    debug = args.pop("debug", False)
    logger = logging.getLogger(f"{__package__}.discovery")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[libretto] %(message)s"))
    level, propagate = logger.level, logger.propagate
    logger.setLevel(logging.DEBUG if args.get("details") else logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        notices = []

        def report_warning(message, *args, **kwargs):
            notices.append(str(message))
            _message(f"warning: {message}")

        with warnings.catch_warnings():
            warnings.simplefilter("always", UserWarning)
            warnings.showwarning = report_warning
            _run(command, args, notices)
    except (ValueError, ArithmeticError, TypeError, RuntimeError, OSError, csv.Error) as error:
        if debug:
            raise
        root.exit(2, f"libretto {command}: {' '.join(str(error).splitlines())}\n")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate
