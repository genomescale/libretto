"""Decision and reporting regressions for sparse fits and resampling."""
import numpy as np
import pytest

import libretto as li
from libretto import calibration, fitting


def test_weak_coverage_through_deletion_and_readdition():
    C = [[1e-18, 1e-18], [1, 0], [0, 1]]
    for cutoff, active in [(0, [True, True]), (.001, [False, True])]:
        r = li.refit([1, 0, 0], C, cutoff=cutoff, draws=2, retain_draws=True)
        assert r.warnings[0].kind == "weak_support"
        np.testing.assert_array_equal(r.H[:, 0] > 0, active)
        np.testing.assert_array_equal(r.bootstrap.frequencies[:, 0], active)
    with pytest.raises(li.UnavailableError):
        fitting._projection(np.eye(2), np.array([0., 1.]), (0,))


def test_fractional_mass_and_cleanup():
    fitting.profiles(li.Matrix(np.r_[np.full(67, .014925388061194027), np.zeros(29)][:, None]))
    u = np.r_[0, .011, .048, .054, .020, .017, np.full(20, .005), np.zeros(70)]
    C = (4*u)[:, None]
    w = u.copy()
    w[0] = .75
    assert li.match(w, C, channel_system="SBS96").B[0, 0] == .25
    for perm in [slice(None), slice(None, None, -1)]:
        _, removed = fitting._cleanup(C[perm], w[perm], 1, np.array([.25]), [])
        assert not removed


def test_fitted_total_without_double_rounding():
    x = np.array([.5, 2**-54, 2**-54])
    class Simulator:
        bit_generator = np.random.PCG64(1)

        def multinomial(self, n, p):
            assert n == 1
            np.testing.assert_array_equal(p, x / np.nextafter(.5, 1))
            return [1, 0, 0]

    calibration._simulate(Simulator(), x[:, None], ["s"])


@pytest.mark.parametrize("t", [0., 1e200, 1e-200])
def test_range_safe_norm(tmp_path, t):
    r = li.fit([t or 1, t], [[1], [0]])
    assert r.diagnostics.fits[0].residual_norm == t
    assert li.load(li.save(r, tmp_path / "fit")).diagnostics.fits[0].residual_norm == t


def test_mixed_residual_and_invalid_report(monkeypatch):
    x = [1., 3e200, 4e200, 1e-200]
    C = [[1.], [0.], [0.], [0.]]
    scaled = np.asarray(x[1:]) / max(x)
    expected = np.linalg.norm(scaled) * max(x)
    assert abs(li.fit(x, C).diagnostics.fits[0].residual_norm - expected) <= np.spacing(expected)
    monkeypatch.setattr(fitting, "hypot", lambda *xs: np.inf)
    with pytest.raises(ArithmeticError, match="fit target 0.*residual norm"):
        li.fit(x, C)


def test_bootstrap_exact_count_failure():
    C = np.ones((3, 1)) / 3
    n = 2**53+2
    assert li.refit([n, 0, 0], C, seed=1, draws=2).burdens == (n,)
    X = [2**53, 1, 1]
    rng = np.random.default_rng(1)
    raw = [rng.multinomial(n, np.asarray(X)/n) for _ in range(2)]
    unsafe = next(((i, j, v) for i, draw in enumerate(raw) for j, v in enumerate(draw)
                   if int(float(v)) != int(v)), None)
    if unsafe:
        i, j, value = unsafe
        with pytest.raises(li.BootstrapError, match=f"draw {i}.*channel {j}.*{value}") as exc:
            li.refit(X, C, seed=1, draws=2)
        assert not exc.value.observed.diagnostics.completed
    else:
        r = li.refit(X, C, seed=1, draws=2, retain_draws=True)
        np.testing.assert_array_equal(r.bootstrap.draws.counts[0], raw)


@pytest.mark.parametrize("units", ["counts", "proportions"])
def test_controlled_unsafe_draw_stops_before_projection(monkeypatch, units):
    n = 2**53 + 2
    values = np.array([2**53, 1, 1])
    options = {} if units == "counts" else dict(units=units, burdens=n)
    X = values if units == "counts" else values / n
    calls = []
    target = fitting._target
    def capture(*args, **kwargs):
        calls.append(args[1].copy())
        return target(*args, **kwargs)

    class Simulator:
        def __init__(self, _):
            self.draws = iter(([2**53, 2, 0], [2**53+1, 1, 0]))

        def multinomial(self, burden, probabilities):
            assert burden == n and len(probabilities) == 3
            return next(self.draws)

    monkeypatch.setattr(fitting, "_target", capture)
    monkeypatch.setattr(np.random, "Generator", Simulator)
    with pytest.raises(li.BootstrapError, match="channel 'a'.*9007199254740993") as err:
        li.refit(li.Matrix(X[:, None], rows=("a", "b", "c"), cols=["S"]),
                 li.Matrix(np.ones((3, 1))/3, rows=("a", "b", "c")), draws=3, **options)
    assert err.value.specimen == "S" and err.value.draw == 1
    assert err.value.observed.bootstrap is None
    assert not err.value.observed.diagnostics.completed
    d = err.value.observed.diagnostics
    assert d.units == "counts" and d.input_units == units
    assert d.seed == 1 and d.seed_origin == "default" and d.requested_draws == 3
    assert "frequencies" not in d and "exposure_intervals" not in d
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[1], [2**53, 2, 0])


def test_reuse_exact_ordered_basis(monkeypatch):
    calls = []
    solver = fitting.nnls
    def count(M, x, **options):
        calls.append((M.shape[1], options["check_support"]))
        return solver(M, x, **options)
    monkeypatch.setattr(fitting, "nnls", count)
    li.fit([1, 1], np.eye(2), cutoff=100)
    # The ordered pair is solved at the start and again in the next iteration.
    # Immediate re-addition uses its existing score and the final fit is a singleton.
    assert calls.count((2, True)) == 1
    assert calls.count((2, False)) == 1
    assert calls.count((1, False)) == 2


@pytest.mark.parametrize("enabled", ["cleanup", "connections"])
def test_partly_recognized_axis(tmp_path, enabled, capsys):
    from libretto.cli import main
    from intermezzo.storage import write_table

    keys = [a + "[" + b + ">" + c + "]" + d
            for a in "ACGT" for b in "CT" for c in "ACGT" if b != c for d in "ACGT"]
    keys[-1] = "BOGUS"
    x = li.Matrix(np.eye(96, 1), rows=keys, cols=["x"])
    call = li.match if enabled == "cleanup" else li.fit
    kwargs = {enabled: True}
    with pytest.raises(ValueError, match=enabled):
        call(x, x, **kwargs)
    r = call(x, x, channel_system="SBS96", **kwargs)
    assert len(r.warnings) == 1
    w = li.load(li.save(r, tmp_path / "r")).diagnostics.warnings[0]
    assert w.kind == "partial_labels" and w.recognized == 95 and w.example == "BOGUS"
    wrong = li.Matrix(x.values, rows=keys[::-1], cols=x.cols)
    with pytest.raises(ValueError, match=enabled):
        call(wrong, x, channel_system="SBS96", **kwargs)
    path = tmp_path / "x.tsv"
    write_table(path, x.values, keys, x.cols, channel_system="SBS96")
    command = ["match", "--profiles"] if enabled == "cleanup" else ["fit", "--connections", "--counts"]
    main([*command, str(path), "--catalog", str(path), "--out", str(tmp_path / "cli")])
    assert capsys.readouterr().err.count("partial_labels") == 1
    assert li.load(tmp_path / "cli").diagnostics.warnings == (w,)


def test_cleanup_disabled_saved_evidence(tmp_path):
    W = np.eye(96, 2)
    for flag in (True, False):
        matched = li.match(W, W, cleanup=flag, channel_system="SBS96")
        r = li.load(li.save(matched, tmp_path / str(flag)))
        assert r.cleanup is flag
        for j, fit in enumerate(r.diagnostics.fits):
            positive = tuple((k, v) for k, v in zip(r.references, r.B[:, j]) if v > 0)
            assert positive == ((j, 1.),)
            if flag:
                assert fit.before_cleanup == positive and fit.removals == ()
            else:
                assert "before_cleanup" not in fit and "removals" not in fit


@pytest.mark.parametrize("retain", [False, True])
def test_repeated_draw_index_reuse(monkeypatch, retain):
    X = [[1, 1], [1, 1]]
    C = [[1., 1., 0.], [0., 0., 1.]]
    options = dict(seed=37, draws=50, retain_draws=retain)
    calls = []
    target = fitting._target
    def record(*args, **kwargs):
        if not kwargs.get("audit", True):
            calls.append(tuple(args[1]))
        return target(*args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(fitting, "_SPECTRUM_LIMIT", 0)
        baseline = li.refit(X, C, **options)
    monkeypatch.setattr(fitting, "_target", record)
    updated = li.refit(X, C, **options)
    assert len(calls) == 6 and calls[:3] == calls[3:]
    assert updated.warnings == baseline.warnings
    assert any("draw" in w and w.draw > 3 for w in updated.warnings)
    for name in ("frequencies", "intervals", "draws"):
        first, second = baseline.bootstrap[name], updated.bootstrap[name]
        if isinstance(first, li.Record):
            assert set(first) == set(second)
            for key in first:
                np.testing.assert_array_equal(first[key], second[key])
        elif first is not None:
            np.testing.assert_array_equal(first, second)
        else:
            assert second is None
