"""Replicates may overlap across ranks. Scientific decisions and failures stay ordered."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

import libretto.discovery as discovery


X = np.array([[3, 1, 3, 3], [1, 3, 1, 1], [2, 2, 3, 5]])
OPTIONS = dict(catalog=np.eye(3) + .1, seed=11, max_rank=3, max_iter=2, replicates=2, detail=True)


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
        for key in ("W", "H", "sample_errors", "supports", "silhouettes", "channel_loss"):
            np.testing.assert_equal(a[key], b[key])
        for left, right in zip(a.fits, b.fits, strict=True):
            np.testing.assert_equal(dict(left), dict(right))
