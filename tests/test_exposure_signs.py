"""Support boundaries that change the population in cohort discovery."""
import numpy as np
import pytest

import libretto as li
from libretto.optimizer import project


def test_concentrated_signature_has_no_support_after_removal():
    x = np.array([[384, 384, 384, 386], [640, 640, 640, 638]])
    w = x[:, [0, -1]] / 1024
    draw = dict(P=w, U=np.zeros((2, 2)), V=np.zeros((4, 2)),
                bootstrap=[[385] * 4, [639] * 4])
    run = li.analyze(
        x, screen=True, catalog=w, min_rank=2, max_rank=2, replicates=1, seed=1, max_iter=2,
        min_iter=1, check_interval=1, burden_multiplier=None,
        draws={"initial": {"fits": {(2, 0): draw}}},
    )
    np.testing.assert_array_equal(run.initial.W, w)
    np.testing.assert_array_equal(run.initial.H[1], [0, 0, 0, 1024])
    assert run.removed == () and run.cleaned is None


@pytest.mark.parametrize("d", [2**-15, 2**-29, 2**-40])
def test_parallel_columns_need_sign_refinement_at_all_target_scales(d):
    w = np.array([[.5, .5 + d], [.5, .5 - d]])
    scales = np.exp2([-500., 0., 500.])
    result = project(np.tile(scales, (2, 1)), w)
    np.testing.assert_array_equal(result["H"], [2 * scales, np.zeros(3)])
