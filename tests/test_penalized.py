"""The complete matched panel determines the candidate score and published refit."""
import numpy as np
import pytest

import libretto as li
from libretto import discovery
from libretto.selection import select_rank


def test_weighted_sparse_objective_and_price_of_eligibility():
    # The larger panel saves 0.009 per mutation on average. A third eligible
    # name incurs its full charge, even when no specimen activates it.
    ranks = [dict(rank=1, panel=("A",), refit_objectives=(.011, .001, 0.)),
             dict(rank=2, panel=("A", "B", "C"), refit_objectives=(.001, .001, 0.))]
    decision = select_rank(ranks, (90, 10, 0), .003)
    assert decision["refit_loss"] == pytest.approx((.010, .001))
    assert decision["panel_cost"] == pytest.approx((.003, .009))
    assert decision["scores"] == pytest.approx((.013, .010))
    assert decision["selected_rank"] == 2
    assert select_rank(ranks, (90, 10, 0), .005)["selected_rank"] == 1


def test_match_once_per_rank_refit_once_per_distinct_panel(monkeypatch):
    matches, refits = [], []

    def record_match(*args, **kwargs):
        matches.append(li.match(*args, **kwargs))
        return matches[-1]

    def record_refit(*args, **kwargs):
        refits.append(li.refit(*args, **kwargs))
        return refits[-1]

    monkeypatch.setattr(discovery, "match", record_match)
    monkeypatch.setattr(discovery, "refit", record_refit)
    x = [[30, 25, 15], [10, 15, 25]]
    run = li.analyze(x, catalog=[[.8, .2], [.2, .8]], seed=17, replicates=2, max_rank=2,
                     max_iter=10, min_iter=2, check_interval=1)
    assert run.final is run.initial and run.cleaned is None
    assert len(matches) == 2 and len(refits) == 1
    assert matches[0].panel == matches[1].panel == (0, 1)
    assert run.final.rank == 1
    assert run.final.match is matches[0] and run.final.refit is refits[0]
    assert run.final.selection.scores == pytest.approx((.008, .008))
    assert run.final.selection.scores[0] == run.final.selection.scores[1]
    assert li.verify_analysis(x, analysis=run).initial.scope == "full"


@pytest.mark.parametrize("penalty", [0, -1, np.inf, np.nan, True, None])
def test_invalid_panel_penalty(penalty):
    with pytest.raises(ValueError, match="panel_penalty"):
        li.analyze([[1]], catalog=[[1]], panel_penalty=penalty)


def test_one_channel_and_zero_burden():
    x = [[100, 0]]
    run = li.analyze(x, catalog=[[1]], max_rank=1, bootstrap=False, replicates=1)
    assert run.final.refit_objectives == (.001, 0.)
    assert run.final.selection.scores == (.004,)
    li.verify_analysis(x, analysis=run)


def test_reconstruct_one_specimen_uses_original_identity():
    x = li.Matrix([[3, 0, 7], [2, 0, 1]], cols=[42, "empty", "last"])
    catalog = np.eye(2)
    fit = li.refit(x, catalog)
    all_rows = li.reconstruct(x, catalog, fit)
    for i, name in enumerate(x.cols):
        row = li.reconstruct(x, catalog, fit, specimen=name)
        for k in all_rows:
            np.testing.assert_array_equal(row[k], all_rows[k][i:i+1])
    with pytest.raises(ValueError, match="unknown specimen"):
        li.reconstruct(x, catalog, fit, specimen=0)
