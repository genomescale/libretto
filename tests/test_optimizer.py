"""Fixed-draw and boundary cases from Libretto §§1–5, 8–11."""

import numpy as np
import pytest

from libretto.optimizer import (
    EPS, _adjust, _allocate, _direction, _loss, _row_work, _rows, _update_profiles,
    errors, initialize_profiles, prepare, project, run_fit, sampling_columns,
)
from libretto.settings import defaults


def settings(**options):
    return dict(defaults(), **options)


def test_reference_bootstrap_order_and_rounding():
    class Draws:
        def multinomial(self, n, p):
            assert n == 12
            np.testing.assert_allclose(p, np.array([3, 4, 8, 8])/23)
            return [2, 1, 5, 4]

    X = np.array([[0, 4, 2, 4, 0, 1.5], [0, 0, 0, 2.5, 0, 0]]).T
    result = prepare(X, settings(burden_multiplier=None), Draws())
    np.testing.assert_array_equal(result.T, [[0, 4, 1, 5, 0, 2], [0, 0, 0, 2, 0, 0]])


def test_reused_bootstrap_columns_preserve_draw_order_and_generator_state():
    X = np.array([[3., 0, .25], [3, 4, 0], [0, 0, 0], [2.25, 0, 0]])
    columns = sampling_columns(X, (8.25, 4, .25))
    for indices, probabilities in columns:
        assert not indices.flags.writeable and not probabilities.flags.writeable
    rng, reference = np.random.default_rng(73), np.random.default_rng(73)
    for _ in range(3):
        actual = prepare(X, settings(burden_multiplier=None), rng, columns=columns)
        expected = np.zeros_like(actual)
        expected[[3, 1, 0], 0] = reference.multinomial(8, np.array([2.25, 3, 3]) / 8.25)
        expected[1, 1] = 4
        np.testing.assert_array_equal(actual, expected)
    assert rng.bit_generator.state == reference.bit_generator.state


def test_independent_multinomial_sampling_law():
    # Identical spectra must still be resampled independently. Include a
    # structural zero and check both within- and between-sample covariances.
    rng = np.random.default_rng(5879)
    X = np.repeat([[0], [2], [6], [12]], 2, axis=1)
    s = settings(burden_multiplier=None)
    repetitions = 5000
    draws = np.stack([prepare(X, s, rng, trials=(20, 20)) for _ in range(repetitions)])
    assert (draws[:, 0] == 0).all()
    assert (draws.sum(axis=1) == 20).all()
    p = X[:, 0] / 20
    covariance = np.kron(np.eye(2), 20 * (np.diag(p) - np.outer(p, p)))
    centered = (draws - X).transpose(0, 2, 1).reshape(repetitions, -1)
    # Six Monte Carlo standard errors per entry. Center on the true mean so
    # each outer product is an independent unbiased covariance estimate.
    mean_se = np.sqrt(covariance.diagonal() / repetitions)
    assert np.all(np.abs(centered.mean(axis=0)) <= 6 * mean_se)
    products = centered[:, :, None] * centered[:, None, :]
    covariance_se = products.std(axis=0, ddof=1) / np.sqrt(repetitions)
    assert np.all(np.abs(products.mean(axis=0) - covariance) <= 6 * covariance_se)


@pytest.mark.parametrize("trials", [None, (2**53 + 1,)])
def test_exact_trials_and_preservation_of_inputs(trials):
    class Draws:
        def multinomial(self, n, p):
            assert n == 2**53 + 1
            return [0, n]

    X = np.array([[2**53], [1]], dtype=np.float64)
    original = X.copy()
    s = settings(burden_multiplier=None)
    result = prepare(X, s, Draws(), trials=trials)
    np.testing.assert_array_equal(X, original)
    assert result[:, 0].tolist() == [2**53 + 1, 0]
    replay = prepare(X, s, None, trials=trials, draws={"bootstrap": [[2**53 + 1], [0.0]]})
    assert replay[:, 0].tolist() == [2**53 + 1, 0]


def test_unsupported_trial_count_rejected_before_first_draw():
    X = np.array([[1, 2**62], [1, 2**62]], dtype=np.int64)
    with pytest.raises(ValueError, match="unsupported multinomial trial count"):
        prepare(X, settings(), None)


def test_normalization_after_bootstrap_preserves_true_zero():
    X = np.array([[4.0, 0.25], [2.0, 0.0]])
    Y = prepare(X, settings(normalize=True), None, draws={"bootstrap": [[4, 0], [2, 0]]})
    np.testing.assert_allclose(Y, [[80/3, 0], [40/3, 0]])
    assert Y.sum(axis=0).mean() == pytest.approx(20)
    with pytest.raises(ValueError, match="positive mass"):
        prepare(X[:, 1:], settings(), None, draws={"bootstrap": [[0], [0]]})
    with pytest.raises(ValueError, match="support"):
        prepare(np.array([[1.0], [0.0]]), settings(), None, draws={"bootstrap": [[0], [1]]})


def test_subnormal_and_extreme_scaling():
    X = np.full((2, 1), np.nextafter(0.0, 1.0))
    Y = prepare(X, settings(bootstrap=False, normalize=True, burden_multiplier=None), None)
    np.testing.assert_array_equal(Y, [[0.5], [0.5]])
    np.testing.assert_array_equal(prepare(X, settings(bootstrap=False), None), [[10], [10]])
    np.testing.assert_allclose(prepare(np.array([[1e308, 1e308]]), settings(bootstrap=False), None),
                               [[10, 10]])
    projected = project(X, np.array([[0.5], [0.5]]))
    assert projected["H"][0, 0] == 2 * X[0, 0]
    assert projected["total_error"] == 0


@pytest.mark.parametrize("method", ["random", "flat", "spa", "nndsvd", "nndsvda", "nndsvdar"])
def test_initial_profiles(method):
    Z = np.array([[10.0, 2.0], [1.0, 16.0], [3.0, 1.0]])
    rng = np.random.default_rng(0)
    P = initialize_profiles(Z, 2, method, rng, {})
    assert P.shape == (3, 2)
    assert np.all(P >= EPS)
    np.testing.assert_allclose(P.sum(axis=0), np.ones(2), atol=3 * EPS)
    if method == "spa":
        np.testing.assert_allclose(P[:, 0], Z[:, 1] / 19)
    if method == "nndsvd":
        assert np.any(P == EPS)
        assert np.max(P.sum(axis=0)) > 1


def test_repeated_successive_projection_and_blank_singular_value():
    Z = np.ones((2, 2))
    np.testing.assert_allclose(initialize_profiles(Z, 3, "spa", None, {}), 0.5)
    with pytest.raises(ArithmeticError, match="empty"):
        initialize_profiles(Z, 2, "nndsvd", None, {})
    np.testing.assert_allclose(initialize_profiles(Z, 2, "nndsvda", None, {}), 0.5)
    rng = np.random.default_rng(0)
    assert np.all(initialize_profiles(Z, 2, "nndsvdar", rng, {}) > 0)


def test_allocation_identities_and_profile_recovery():
    Z = np.array([[2.5, 4.5], [1.5, 2], [8, 1.5]])
    P = np.array([[2, 1], [1, 1], [1, 2]]) / 4
    A = np.array([[8., 4], [4., 4]])
    J, C = np.empty_like(Z), np.empty_like(A)
    _allocate(Z, P, A, J, C)
    np.testing.assert_allclose(C, [[7, 4.5], [5, 3.5]])
    np.testing.assert_allclose(C.sum(axis=0), Z.sum(axis=0))
    Q = P * (J @ A.T)
    np.testing.assert_allclose(Q.sum(axis=0), C.sum(axis=1))
    np.testing.assert_allclose(Q, [[5, 2], [2, 1.5], [4.5, 5]])
    count = np.zeros(2, dtype=int)
    first = np.zeros(2, dtype=int)
    _update_profiles(P, J, A, count, first, 1, Q)
    np.testing.assert_allclose(P, [[10/23, 4/17], [4/23, 3/17], [9/23, 10/17]])
    A[0, :] = 0
    _update_profiles(P, J, A, count, first, 2, Q)
    _update_profiles(P, J, A, count, first, 3, Q)
    np.testing.assert_allclose(P[:, 0], 1/3)
    np.testing.assert_array_equal(count, [2, 0])
    np.testing.assert_array_equal(first, [2, 0])


@pytest.mark.parametrize("invalid", [0., -1., np.inf, -np.inf, np.nan])
def test_invalid_denominator_rejected_before_using_ratios(invalid):
    Z = np.ones((1, 17))
    A = np.ones_like(Z)
    A[0, -1] = invalid
    C = np.full_like(A, -1.)
    with pytest.raises(ArithmeticError, match="denominator"):
        _allocate(Z, np.ones((1, 1)), A, np.empty_like(Z), C)
    np.testing.assert_array_equal(C, -1.)


def test_reused_row_work_includes_odd_tail_and_ignores_unused_entries():
    # At zero, each rate and the prior precision equal one. The first
    # Newton step therefore has a direct dense solution for any row count.
    L = np.array([[1., 2.], [0., 1.], [2., -1.], [-1., 2.], [1., 1.]])
    work = _row_work(len(L), 2)
    for buffer in work:
        buffer.fill(np.nan)
    for m in (5, 2, 3, 1):
        rows = np.zeros((1, 2))
        terms = L[:m].sum(axis=0, keepdims=True) + [[0.01, -0.02]]
        steps = np.empty(1, dtype=np.int64)
        converged = np.empty(1, dtype=bool)
        _rows(rows, L[:m], np.zeros(1), np.zeros(m), terms, 1., 1, steps, converged, work)
        expected = np.linalg.solve(np.eye(2) + L[:m].T @ L[:m], [0.01, -0.02])
        np.testing.assert_allclose(rows[0], expected, rtol=0., atol=4*np.finfo(float).eps)
        assert steps[0] == 1 and not converged[0]


def test_moving_embeddings_one_sweep():
    Y = np.array([[1., 9.], [8., 1.]])
    draws = dict(P=[[7/8, 1/4], [1/8, 3/4]], U=[[1.5], [0.5]], V=[[0.25], [-2]])
    options = settings(embedding_dimension=1, max_iter=1, check_interval=1, min_iter=0,
                       tolerance=100.0)
    r = run_fit(Y, 2, 0, options, None, prepared=Y, draws=draws)
    assert not r["converged"]
    np.testing.assert_array_equal(r["row_steps"], [5, 4, 3, 3])
    np.testing.assert_array_equal(r["row_converged"], [True, True, True, False])
    for expected, actual in [
        ([-51.929127347033, -20.579130232958, 1.112676857434],
         [r["initial_objective"], r["last_checked_objective"], r["tau"]]),
        ([5.059588507972, 1.192029220221], r["A"][0]),
        ([1.246285157457, 3.175657081951], r["b"]),
        ([-0.195185341209, 0.083379323297], r["a"]),
        ([0.862270591868, 0.648181373696], r["U"][:, 0]),
        ([0.271555856595, -1.792572224396], r["V"][:, 0]),
        ([0.721510946395, 0.453867643199], r["P"][0]),
    ]:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def test_direction_damping_fallback_and_tiny_proposal():
    g = np.array([2.0])
    L, B = np.zeros((1, 1)), np.zeros((1, 1))
    p = np.empty(1)
    assert _direction(B, g, 1.0, L, B.copy(), p) == (4.0, 2.0)  # First damped direction.
    B[0, 0] = -1e20
    assert _direction(B, g, 1.0, L, B.copy(), p) == (2.0, 1.0)  # Normalized gradient.
    assert p[0] == 1.0
    assert _loss(-800., 0., 800.) == 1.0
    assert _loss(0., 1., 1e-10) == pytest.approx(5e-21, abs=1e-30)
    x = np.array([EPS/2])
    _adjust(x, L, 0., np.zeros(1), -g, 1.0, p)
    assert x[0] == EPS/2
    _adjust(x, L, 0., np.zeros(1), g, 1.0, p)
    assert x[0] == EPS


@pytest.mark.parametrize("cap,minimum,interval,tolerance,converged", [
    (2, 2, 1, 1e-8, True), (2, 2, 1, 0.0, False), (3, 3, 2, 1e-8, False),
    (1, 2, 1, 1e-8, False),
])
def test_convergence_boundary(cap, minimum, interval, tolerance, converged):
    Y = np.array([[6., 2.], [2., 6.]])
    draws = dict(U=[[0.0]], V=[[0.0], [0.0]])
    options = settings(initialization="flat", max_iter=cap, min_iter=minimum,
                       check_interval=interval, tolerance=tolerance)
    result = run_fit(np.zeros_like(Y), 1, 0, options, None, prepared=Y, draws=draws)
    assert result["converged"] is converged
    assert result["iterations"] == cap
    assert result["total_error"] == 0
    assert result["internal_error"] > 0
    np.testing.assert_array_equal(result["H"], [[0., 0.]])


def test_kl_cancellation_and_zeros():
    X = np.array([[176.], [848.]])
    Y = np.array([[175.99999999999994], [848.0000000000001]])
    _, total = errors(X, Y)
    assert total == pytest.approx(1.68e-29, rel=0.01, abs=0)
    assert errors(np.zeros_like(X), X)[1] == 1024
    large = errors(np.array([[1.7e308]]), np.array([[4e307]]))[1]
    assert large / 1e308 == pytest.approx(1.7 * np.log(4.25) - 1.3)
    with pytest.raises(ArithmeticError, match="reconstruction"):
        errors(X, np.zeros_like(X))


def test_exact_zero_and_tiny_nnls_support():
    X = np.array([[896., 128.], [128., 896.]])
    for delta in (0., 2**-41):
        W = np.array([[7/8 + delta, 1/8], [1/8 - delta, 7/8]])
        result = project(X, W)
        h = result["H"]
        if delta:
            assert h[1, 0] > 0
            assert h[1, 0] / 1024 == pytest.approx(delta / (0.75 + delta), abs=2e-16)
        else:
            assert h[1, 0] == 0
        np.testing.assert_allclose(W @ h, X, atol=1e-10)
        gradient = W.T @ (W @ h - X)
        assert np.min(gradient) >= -1e-10
        np.testing.assert_allclose(gradient * h, 0, atol=1e-9)
    W = np.array([[7., 1., 4.], [1., 7., 4.]]) / 8
    assert "alternative" in project(np.array([[152.], [872.]]), W)["warnings"][0]


def test_row_norms_at_stopping_boundary():
    from libretto.optimizer import _maxabs, _sumabs

    delta = 4e-5
    for v in (np.nextafter(delta, 0), delta, np.nextafter(delta, np.inf)):
        steps = np.array([v / 4, -v / 4, v / 4, -v / 4])
        predictions = np.array([0., -v, .5*v])
        assert (_sumabs(steps) <= delta) == (v <= delta)
        assert (_maxabs(predictions) <= delta) == (v <= delta)
    # Keep each addition at binary64 precision in input order.
    tiny = np.spacing(delta) / 2
    assert _sumabs(np.array([delta, -tiny, tiny])) == (delta + tiny) + tiny
    for norm in (_sumabs, _maxabs):
        assert norm(np.array([0., -np.inf])) == np.inf
        assert np.isnan(norm(np.array([np.nan, 1.])))


def test_small_coordinate_scan_reaches_the_last_element():
    x = np.array([0., -EPS, 3*EPS, -EPS/2])
    _adjust(x, np.zeros((1, 4)), 0., np.zeros(1), -np.ones(4), 1., np.empty_like(x))
    np.testing.assert_array_equal(x, [0., -EPS, 3*EPS, -EPS])
