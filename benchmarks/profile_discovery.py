"""Targeted warm timing and Numba allocation probes for the discovery benchmark."""
from collections import defaultdict
from contextlib import ExitStack
import json
import math
import statistics
from time import perf_counter
from unittest.mock import patch

import numpy as np
from numba import njit, config
from numba.core.runtime import rtsys
from threadpoolctl import threadpool_limits

from benchmark import check_repeat, problem
from libretto import discovery, numerics, optimizer, selection


def discovery_profile():
    """Collect inclusive call times in one worker so nested costs are separable."""
    x, catalog, _ = problem(128, 4)
    calls = defaultdict(list)

    def timed(name, func):
        def record(*args, **kwargs):
            start = perf_counter()
            result = func(*args, **kwargs)
            calls[name].append(perf_counter() - start)
            return result
        return record

    def run():
        return discovery.discover(x, catalog=catalog, min_rank=4, max_rank=4, replicates=8,
                                  seed=903, workers=1, min_iter=100, max_iter=100)

    baseline = run()
    durations = defaultdict(list)
    make_scorer = discovery.scorer

    def profiled_scorer(*args, **kwargs):
        return timed("channel_prediction", make_scorer(*args, **kwargs))

    with ExitStack() as stack:
        stack.enter_context(patch.object(discovery, "scorer", profiled_scorer))
        for module, names in (
                (discovery, ("_prepare", "burdens", "sampling_columns", "fingerprint", "match", "refit")),
                (optimizer, ("prepare", "_optimize", "project", "nnls")),
                (selection, ("project",)),
                (numerics, ("_project", "_certified", "_uncertain", "_refine"))):
            for name in names:
                stack.enter_context(patch.object(module, name, timed(name, getattr(module, name))))
        for _ in range(5):
            calls.clear()
            start = perf_counter()
            result = run()
            calls["discover"].append(perf_counter() - start)
            calls.setdefault("_uncertain", [])
            calls.setdefault("_refine", [])
            check_repeat(baseline, result)
            for name, samples in calls.items():
                durations[name].append(math.fsum(samples) * 1000)
    return {name: dict(calls=len(calls[name]), ms=statistics.median(times))
            for name, times in durations.items()}


@njit
def row_workspaces(rows, side1, side2, empty, steps, converged, sweeps):
    # Empty rows isolate the fixed setup of each _rows call from arithmetic.
    work = optimizer._row_work(max(len(side1), len(side2)), rows.shape[1])
    for _ in range(sweeps):
        optimizer._rows(rows, side1, empty, empty, rows, 1., 0, steps, converged, work)
        optimizer._rows(rows, side2, empty, empty, rows, 1., 0, steps, converged, work)


@njit
def matrix_workspaces(shapes, sweeps):
    # Allocate one temporary at a time. Exclude BLAS, fills and elementwise work.
    total = 0.
    for s in range(sweeps):
        for a, b in shapes:
            tmp = np.empty((a, b))
            tmp[0, 0] = s
            total += tmp[0, 0]
    return total


def kernel_profile(n, k):
    x, _, rng = problem(n, k)
    z = np.maximum(x.astype(np.float64), optimizer.EPS)
    init = (z, z.sum(axis=0), optimizer.initialize_profiles(z.shape[0], k, rng, {}),
            rng.standard_normal((k, k)), rng.standard_normal((n, k)))
    # Reference allocation cost for the previous per-sweep matrix temporaries.
    shapes = ((k, n), (96, n), (k, n), (k, n), (k, k), (n, k),
              (k, k), (n, k), (96, k), (96, k))
    work = (np.empty((0, k)), init[3], init[4], np.empty(0),
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.bool_))
    probes = {"optimize": (optimizer._optimize, init, (100, 100, 10, 1e-8), 1),
              "row_setup": (row_workspaces, work, (10000,), 100),
              "matrix_alloc": (matrix_workspaces, (), (shapes, 10000), 100)}
    results = {}
    for name, (func, arrays, extra, factor) in probes.items():
        times = []
        for i in range(10):
            values = [a.copy() for a in arrays]
            if i and config.NRT_STATS:
                start_count = rtsys.get_allocation_stats().alloc
            start = perf_counter()
            func(*values, *extra)
            elapsed = perf_counter() - start
            if i:
                times.append(elapsed * 1000 / factor)
        results[name] = dict(ms=statistics.median(times))
        if config.NRT_STATS:
            count = rtsys.get_allocation_stats().alloc - start_count
            results[name]["allocations"] = count / factor
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        print(json.dumps(dict(discovery=discovery_profile(),
                              kernels={f"{n}x{k}": kernel_profile(n, k)
                                       for n, k in ((128, 4), (32, 2), (250, 12))}), indent=2))
