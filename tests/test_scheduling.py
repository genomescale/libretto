"""Replicates may overlap across ranks. Scientific decisions and failures stay ordered."""
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, current_thread

import numpy as np
import pytest

import libretto.discovery as discovery


X = np.array([[3, 1, 3, 3], [1, 3, 1, 1], [2, 2, 3, 5]])
OPTIONS = dict(seed=11, max_rank=3, max_iter=2, replicates=2, detail=True)


@pytest.mark.parametrize("failure,expected", [
    ("replicate", "initial rank 1 replicate 0: bad fit"),
    ("summary", "initial rank 1: bad summary"),
])
def test_one_rank_lookahead_reports_earliest_failure(monkeypatch, failure, expected):
    submitted = []
    later_failed = Event()

    class TrackingPool(ThreadPoolExecutor):
        def submit(self, fn, rank, replicate):
            submitted.append((rank, replicate))
            future = super().submit(fn, rank, replicate)
            if (rank, replicate) == (2, 0):
                future.add_done_callback(lambda _: later_failed.set())
            return future

    def fit(x, rank, replicate, *args, **kwargs):
        if rank == 1 and failure == "summary":
            return dict(total_error=0.)
        if (rank, replicate) == (1, 0):
            # The other worker completes (1, 1) and (2, 0) first.
            assert later_failed.wait(timeout=10), "rank 2 never ran"
        raise ValueError("bad fit")

    def summarize(*args, **kwargs):
        assert later_failed.wait(timeout=10), "rank 2 never ran"
        raise ValueError("bad summary")

    monkeypatch.setattr(discovery, "ThreadPoolExecutor", TrackingPool)
    monkeypatch.setattr(discovery, "run_fit", fit)
    monkeypatch.setattr(discovery, "_pooled", lambda x, y, r: fit(x, 1, r))
    monkeypatch.setattr(discovery, "summarize_rank", summarize)
    with pytest.raises(ValueError, match=f"^{expected}$"):
        discovery.discover(X, workers=2, **OPTIONS)
    assert submitted == [(1, 0), (1, 1), (2, 0), (2, 1)]


def test_seeded_replay_when_later_rank_finishes_first(monkeypatch):
    serial = discovery.discover(X, workers=1, **OPTIONS)
    run_fit = discovery.run_fit
    last_fit = Event()

    def fit(x, rank, replicate, *args, **kwargs):
        if (rank, replicate) == (2, 0):
            assert last_fit.wait(timeout=10), "rank 3 never ran"
        result = run_fit(x, rank, replicate, *args, **kwargs)
        if (rank, replicate) == (3, 1):
            last_fit.set()
        return result

    monkeypatch.setattr(discovery, "run_fit", fit)
    parallel = discovery.discover(X, workers=2, **OPTIONS)
    assert serial.selection == parallel.selection
    assert serial.warnings == parallel.warnings
    for a, b in zip(serial.ranks, parallel.ranks, strict=True):
        assert a.retained == b.retained and a.groups == b.groups and a.stable == b.stable
        for key in ("W", "H", "sample_errors", "supports", "silhouettes", "gap", "spread"):
            np.testing.assert_equal(a[key], b[key])
        for left, right in zip(a.fits, b.fits, strict=True):
            np.testing.assert_equal(dict(left), dict(right))


def test_gap_queue_waits_for_fits_and_bounds_live_populations():
    coordinator = current_thread()
    fitting = Future()
    workers = 2
    consumed = 0

    def populations():
        for i in range(50):
            assert i - consumed < 2 * workers
            yield i

    def curve(population, name):
        if population == 0:
            assert current_thread() is coordinator
            fitting.set_result(None)
        else:
            assert current_thread() is not coordinator
        return population, name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = discovery._reference_curves(pool, workers, [fitting], curve, populations(), range(50))
        for value in results:
            assert value == (consumed, consumed)
            consumed += 1
    assert consumed == 50


def test_parallel_gap_errors_are_reported_in_draw_order():
    second = Event()

    def curve(i, name):
        if i == 0:
            assert second.wait(timeout=10)
        else:
            second.set()
        raise ArithmeticError(name)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = discovery._reference_curves(pool, 2, [], curve, range(2), ["first", "second"])
        with pytest.raises(ArithmeticError, match="first"):
            next(results)


def test_large_gap_search_replays_all_draws_and_rank_decisions(monkeypatch):
    counts = np.random.default_rng(48).poisson(10, (96, 13))
    settings = dict(seed=7, min_rank=10, max_rank=11, replicates=10, max_iter=2, filter=None)
    serial = discovery.discover(counts, workers=1, **settings)
    original = discovery._reference_curves
    sizes = []

    def observe(pool, workers, following, curve, populations, names):
        for result in original(pool, workers, following, curve, populations, names):
            sizes.append(len(result))
            yield result

    monkeypatch.setattr(discovery, "_reference_curves", observe)
    parallel = discovery.discover(counts, workers=3, **settings)
    assert len(sizes) == 100
    assert serial.selection == parallel.selection
    for left, right in zip(serial.ranks, parallel.ranks, strict=True):
        assert left.optimal_groups == right.optimal_groups
        for field in ("gap", "spread", "dispersion", "W", "H"):
            np.testing.assert_array_equal(left[field], right[field])
