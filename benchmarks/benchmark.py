"""Cold JIT compilation, warm throughput and memory for synthetic SBS96 data."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import sys
from tempfile import TemporaryDirectory
import time


def problem(samples, rank):
    """Synthetic SBS96 counts, their generating catalog and the final RNG state."""
    import numpy as np

    rng = np.random.default_rng(73)
    signatures = rng.dirichlet(np.full(96, .5), size=rank).T
    weights = rng.dirichlet(np.ones(rank), size=samples)
    counts = np.stack([rng.multinomial(1000, signatures @ w) for w in weights], axis=1)
    return counts, signatures, rng


def check_repeat(baseline, result):
    """Check the same bootstrap decisions, profiles, predictions and exposures."""
    import numpy as np

    for name in ("retained", "restart_medoids", "groups", "panel"):
        if baseline[name] != result[name]:
            raise AssertionError(f"{name} changed across runs")
    for name in ("W", "H", "sample_errors", "supports", "silhouettes", "channel_loss"):
        np.testing.assert_array_equal(baseline[name], result[name])
    np.testing.assert_array_equal(baseline.match.B, result.match.B)
    np.testing.assert_array_equal(baseline.refit.E, result.refit.E)


def benchmark(args):
    import numba
    from numba.core.event import install_timer
    import numpy as np
    import scipy

    from libretto.discovery import discover

    counts, catalog, _ = problem(args.samples, args.rank)

    def run(workers):
        start = time.perf_counter()
        result = discover(counts, catalog=catalog, min_rank=args.rank, max_rank=args.rank,
                          replicates=args.replicates, seed=903, workers=workers,
                          min_iter=args.iterations, max_iter=args.iterations)
        return result, time.perf_counter() - start

    timings = []
    with install_timer("numba:compile", timings.append):
        baseline, cold = run(1)

    warm = {}
    for workers in (1, 2, 4):
        durations = []
        for _ in range(args.repeats):
            result, duration = run(workers)
            durations.append(duration)
            check_repeat(baseline, result)
        warm[str(workers)] = statistics.median(durations)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(config=vars(args), platform=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                channel_partitions=baseline.selection.channel_partitions,
                panel_size=len(baseline.panel),
                cold_seconds=cold, jit_seconds=math.fsum(timings), warm_seconds=warm,
                speedup={n: warm["1"] / t for n, t in warm.items()},
                process_peak_MiB=peak / (2**20 if sys.platform == "darwin" else 1024))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(vars(args).values()) < 1 or args.rank > args.samples or args.replicates < 4:
        parser.error("positive sizes, rank <= samples and at least four replicates required")
    # Use a new private cache so all kernels compile even after running tests.
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as cache:
        os.environ["NUMBA_CACHE_DIR"] = cache
        print(json.dumps(benchmark(args), indent=2))


if __name__ == "__main__":
    main()
