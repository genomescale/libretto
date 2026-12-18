"""Command-line entry point for fitting, matching, refitting and calibration."""
import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path

from intermezzo.storage import check_destination, read_json, write_json

from . import (build_panel, calibrate, calibrate_cohort, fingerprint, fit,
               load, match, read_matrix, refit, save)


def parser():
    root = argparse.ArgumentParser(prog="libretto", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for cmd in ("fit", "match", "refit", "panel", "calibrate", "calibrate-cohort"):
        p = commands.add_parser(cmd, argument_default=argparse.SUPPRESS)
        p.add_argument("--out", required=True, help="new result directory (panel writes a JSON file)")
        p.add_argument("--connections", action=argparse.BooleanOptionalAction)
        if cmd == "panel":
            p.add_argument("--match", required=True, help="saved match result")
            p.add_argument("--components", help="JSON list of component identifiers")
            p.add_argument("--base", help="JSON list of initial references")
            continue
        p.add_argument("--catalog", required=True, help="catalog matrix TSV")
        p.add_argument("--settings", help="JSON settings file")
        p.add_argument("--channel-system")
        if cmd != "match":
            p.add_argument("--counts", required=True, help="training or target matrix TSV")
        if cmd in ("match", "calibrate"):
            p.add_argument("--profiles", required=cmd == "match", help="profile matrix TSV")
        if cmd in ("fit", "refit", "match"):
            p.add_argument("--cutoff", type=float)
        if cmd in ("fit", "refit"):
            help_text = "JSON file with ordered reference identifiers"
            if cmd == "refit":
                help_text += ", or active/complete with --calibration"
            p.add_argument("--panel", help=help_text)
        if cmd not in ("fit", "refit"):
            p.add_argument("--cleanup", action=argparse.BooleanOptionalAction)
        if cmd in ("fit", "match"):
            continue
        p.add_argument("--seed", type=int)
        if cmd == "refit":
            p.add_argument("--calibration", help="saved full calibration or cohort calibration")
            p.add_argument("--units", choices=["counts", "proportions"])
            p.add_argument("--burdens", help="JSON file with burden(s)")
            p.add_argument("--draws", type=int)
            p.add_argument("--level", type=float)
            p.add_argument("--retain-draws", action=argparse.BooleanOptionalAction)
            continue
        p.add_argument("--discovery", required=cmd == "calibrate-cohort", help="saved Cornetto result")
        p.add_argument("--grid", type=float, nargs="+")
        p.add_argument("--workers", type=int)
        if cmd == "calibrate":
            p.add_argument("--pass", dest="pass_name", choices=["initial", "cleaned"])
            p.add_argument("--mode", choices=["matching", "full"])
            p.add_argument("--diagnostics", help="Cornetto diagnostics JSON accompanying --profiles")
            p.add_argument("--exposures", help="optional original discovery exposure TSV")
    return root


def _ordered(value, name):
    if isinstance(value, str):
        value = read_json(value)
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array of identifiers")
    return value


def _panel(args, catalog):
    if "calibration" in args:
        saved = load(args.pop("calibration"))
        if saved.operation == "calibrate_cohort":
            saved = saved.final
        if saved.operation != "calibrate" or saved.mode != "full":
            raise ValueError("a full calibration is required")
        if saved.diagnostics.catalog != fingerprint(catalog):
            raise ValueError("catalog differs from calibration")
        if args.get("panel") not in ("active", "complete"):
            raise ValueError("specify --panel active or --panel complete")
        args["panel"] = saved.active_panel if args["panel"] == "active" else saved.panel
        for name, value in (("cutoff", saved.refit_cutoff), ("connections", saved.connections),
                            ("channel_system", saved.channel_system)):
            # JSON false and zero compare equal, but they request different types.
            if name in args and (args[name] != value
                                 or isinstance(args[name], bool) != isinstance(value, bool)):
                raise ValueError(f"{name} conflicts with calibration")
            args[name] = value
    elif "panel" in args:
        args["panel"] = _ordered(args["panel"], "panel")


def _run(command, args):
    catalog = read_matrix(args.pop("catalog"))
    if command == "match":
        return match(read_matrix(args.pop("profiles")), catalog, **args)
    integer = (command in ("calibrate", "calibrate-cohort")
               or command == "refit" and args.get("units", "counts") == "counts")
    X = read_matrix(args.pop("counts"), numeric="integer" if integer else "real")
    if command in ("refit", "fit"):
        if command == "fit" and "calibration" in args:
            raise ValueError("calibration is only supported for refit")
        _panel(args, catalog)
        if isinstance(args.get("burdens"), str):
            args["burdens"] = read_json(args["burdens"])
        if "burdens" in args and args["burdens"] is None:
            raise ValueError("burdens cannot be null, omit to use proportions without counts")
        return (refit if command == "refit" else fit)(X, catalog, **args)
    import cornetto
    if "discovery" in args:
        args["discovery"] = cornetto.load(args["discovery"])
    if "diagnostics" in args:
        args["diagnostics"] = cornetto.load_diagnostics(args["diagnostics"])
    if "profiles" in args:
        args["W"] = read_matrix(args.pop("profiles"))
    if "exposures" in args:
        args["H"] = read_matrix(args.pop("exposures"))
    return (calibrate if command == "calibrate" else calibrate_cohort)(X, catalog, **args)


def main(argv=None):
    root = parser()
    args = vars(root.parse_args(argv))
    command, out = args.pop("command"), args.pop("out")
    try:
        destination = check_destination(out)
        if command == "panel":
            saved = load(args.pop("match"))
            for key in ("components", "base"):
                if key in args:
                    args[key] = _ordered(args[key], key)
            panel = build_panel(saved, **args)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
                staged = Path(scratch) / "panel.json"
                write_json(staged, panel)
                try:
                    # Publish only a closed file and never replace a competing path.
                    os.link(staged, destination)
                except OSError as exc:
                    raise OSError(f"cannot publish panel at {out}: {exc}") from exc
        else:
            config = read_json(args.pop("settings")) if "settings" in args else {}
            if not isinstance(config, dict):
                raise ValueError("settings must be a JSON object")
            result = _run(command, config | args)
            save(result, destination)
            for warning in result.warnings:
                print(f"warning: {warning}", file=sys.stderr)
        print(out)
    except (ValueError, ArithmeticError, TypeError, RuntimeError, ImportError, OSError, csv.Error) as e:
        root.error(f"{command}: {e}")
