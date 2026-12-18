"""An increasing cutoff may reuse a fit only while its search decisions hold."""

from collections import Counter

import numpy as np
import pytest

from libretto import calibration, fitting
from libretto.storage import _encode


def test_reuse_at_deletion_and_reentry_boundaries():
    C = np.array([[3, 1, 1], [7, 5, 6], [2, 6, 5]]) / 12
    x = [21, 7, 14]
    deletion, addition = fitting.fit(x, C, cutoff=.005).diagnostics.fits[0].moves
    loss, gain = deletion[2], addition[2]
    reuse = {}
    # A tie rejects the proposed move in either direction.
    for cutoff, selected in [
        (0., (0, 1)),
        (np.nextafter(loss, 0), (0, 1)),
        (loss, (0, 1)),
        (np.nextafter(loss, np.inf), (0, 2)),
        (np.nextafter(gain, 0), (0, 2)),
        (gain, (0,)),
        (np.nextafter(gain, np.inf), (0,)),
    ]:
        result = fitting._observed("fit", x, C, None, cutoff, False, None, reuse=reuse)
        assert result.selected == (selected,)
        assert _encode(result) == _encode(fitting.fit(x, C, cutoff=cutoff))


def test_calibration_reuses_searches_and_replays_every_simulation(monkeypatch):
    co = pytest.importorskip("cornetto")
    X = np.array([[990, 910], [10, 90]])
    # Duplicate profiles require a warning even when the fit is reused.
    C = np.array([[1., 1., 0.], [0., 0., 1.]])
    observed = co.discover(X, max_rank=1, replicates=1, bootstrap=False, seed=2, max_iter=3)
    grid = (0., .001, .01, .5, 1., 5.)
    search, simulate = fitting._search, calibration._simulate
    searches, simulations = Counter(), []

    def count(basis, *args, **kwargs):
        # Matching uses the full catalog, trainer fits use narrower panels.
        searches["match" if basis.shape[1] == C.shape[1] else "fit"] += 1
        return search(basis, *args, **kwargs)

    def capture(*args):
        draws, child, burdens = simulate(*args)
        simulations.append((draws.tolist(), child, burdens))
        return draws, child, burdens

    def fresh(*args, **kwargs):
        kwargs["reuse"] = None
        return fitting._observed(*args, **kwargs)

    def run():
        searches.clear()
        simulations.clear()
        result = calibration.calibrate(X, C, discovery=observed, cleanup=False, seed=3, grid=grid)
        return result, searches.copy(), simulations.copy()

    monkeypatch.setattr(fitting, "_search", count)
    monkeypatch.setattr(calibration, "_simulate", capture)
    with monkeypatch.context() as patch:
        patch.setattr(calibration, "_observed", fresh)
        baseline, all_searches, draws = run()
    result, searches_used, replay = run()
    assert result.matching.trials[0].panel != result.matching.trials[-1].panel
    assert result.matching.trials[1].warnings[0].cause.kind == "nonunique"
    assert len(replay) == len(grid) + 2 and replay == draws
    assert _encode(result) == _encode(baseline)
    assert searches_used["match"] < all_searches["match"]
    assert searches_used["fit"] < all_searches["fit"]
