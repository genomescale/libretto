"""Measure one deterministic work-sharing experiment per fresh process."""
import argparse
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
import json
import resource
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import libretto as li
from intermezzo import numerics
from libretto import calibration, fitting
from benchmark import spectra


def bootstrap(case, retain):
    panel = None
    if case == "high":
        X, W, C = spectra(6)
        panel = li.match(W, C).panel
    else:
        X = [1, int(case == "two")]
        C = [[1, 1], [0, 0]] if case == "duplicate" else np.eye(2)
    return lambda: li.refit(X, C, draws=100, panel=panel, retain_draws=retain)


def discovery(case):
    import cornetto as co

    if case == "short":
        X = np.array([[6, 2], [2, 6]])
        C = np.eye(2)
        result = co.discover(X, max_rank=1, replicates=1, seed=0, max_iter=2)
        grid = (.0001, .001, .01)
    else:
        rng = np.random.default_rng(832)
        C = rng.dirichlet(np.full(96, .25), 12).T
        X = np.stack([rng.multinomial(3000, C @ w)
                      for w in rng.dirichlet(np.full(12, .25), 12)], axis=1)
        result = co.discover(X, min_rank=4, max_rank=4, replicates=2, seed=0, max_iter=10)
        grid = calibration.DEFAULT_GRID
    return lambda: li.calibrate(X, C, discovery=result, cleanup=False, seed=3, grid=grid)


def first_cutoff(run):
    # Only the winning ordered panel returns for a second fit at this cutoff.
    # A fresh cache is local to one experiment with unchanged inputs/settings.
    observed = calibration._observed
    candidates = {}

    def share(operation, X, C, panel, cutoff, *args, **kwargs):
        if operation == "fit" and cutoff == .0001:
            if panel in candidates:
                return candidates[panel]
            result = observed(operation, X, C, panel, cutoff, *args, **kwargs)
            candidates[panel] = SimpleNamespace(H=result.H, warnings=result.warnings)
            return result
        return observed(operation, X, C, panel, cutoff, *args, **kwargs)

    with patch.object(calibration, "_observed", share):
        return run()


def check(a, b):
    if isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b, strict=True)
    elif isinstance(a, Mapping):
        assert a.keys() == b.keys()
        for key in a:
            check(a[key], b[key])
    elif isinstance(a, tuple):
        for x, y in zip(a, b, strict=True):
            check(x, y)
    else:
        assert a == b


def profile(run, enabled, calibrating):
    calls = Counter()
    times = Counter()
    draws = []

    def instrument(module, name):
        original = getattr(module, name)

        def measure(*args, **kwargs):
            start = perf_counter()
            result = original(*args, **kwargs)
            times[name] += 1000 * (perf_counter() - start)
            calls[name] += 1
            if name == "_simulate":
                draws.append(result)
            return result

        return patch.object(module, name, measure)

    with ExitStack() as stack:
        for module, names in ((calibration, ("_observed", "_simulate", "fingerprint", "provenance")),
                              (fitting, ("_target", "fingerprint", "provenance")),
                              # Count refinements across both fitting and rediscovery.
                              (numerics, ("_refine",))):
            for name in names:
                stack.enter_context(instrument(module, name))
        result = run(enabled)
    stats = dict(calls=calls, milliseconds={k: round(v, 3) for k, v in times.items()})
    if calibrating:
        unique = sum(t.decision != "duplicate" for t in result.matching.trials)
        stats.update(distinct_panels=unique, candidate_H_bytes=8 * unique * len(result.specimens)
                     * len(result.references) if enabled else 0)
    return (result, tuple(draws)), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("single", "two", "duplicate", "high", "short", "grid"))
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--retain", action="store_true")
    args = parser.parse_args()
    calibrating = args.case in ("short", "grid")
    if calibrating and args.retain:
        parser.error("only bootstrap draws can be retained")
    analyze = discovery(args.case) if calibrating else bootstrap(args.case, args.retain)

    def run(enabled):
        if calibrating:
            return first_cutoff(analyze) if enabled else analyze()
        with patch.object(fitting, "_SPECTRUM_LIMIT", fitting._SPECTRUM_LIMIT if enabled else 0):
            return analyze()

    run(args.reuse)
    measurements = []
    for _ in range(5):
        start = perf_counter()
        run(args.reuse)
        measurements.append(1000 * (perf_counter() - start))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = rss / (2**20 if sys.platform == "darwin" else 1024)
    # Comparisons, spies and retained control results are outside both measurements.
    actual, stats = profile(run, args.reuse, calibrating)
    control, _ = profile(run, not args.reuse, calibrating)
    check(actual, control)
    print(json.dumps(dict(vars(args), median_ms=round(median(measurements), 2),
                          peak_mib=round(peak, 1), **stats)))


if __name__ == "__main__":
    main()
