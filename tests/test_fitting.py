"""Independent conformance examples from Libretto §§2–7 and §§10–11."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from libretto import expand_panel, fitting, numerics
from libretto.data import Matrix
from libretto.fitting import (BootstrapError, NoPanelError, UnavailableError,
                              build_panel, fit, match, refit)
from libretto.numerics import nnls


def padded(x):
    values = np.asarray(x)
    return np.pad(values, [(0, 96-len(values))] + [(0, 0)] * (values.ndim - 1))


def test_reentry_and_scale():
    C = np.array([[3, 1, 1], [7, 5, 6], [2, 6, 5]]) / 12
    x = np.array([21, 7, 14])
    h, z = nnls(C, x)
    assert_allclose(h, [15, 15, 0], atol=1e-12)
    assert_array_equal(z, C @ h)
    basic = fit(x, C, cutoff=0.005)
    assert basic.selected == ((0, 2),)
    assert [v[:2] for v in basic.diagnostics.fits[0].moves] == [("delete", 1), ("add", 2)]
    assert_allclose(basic.H, [[20], [0], [8]])
    assert_allclose(basic.reconstruction[:, 0], np.array([17, 47, 20])/3)
    assert_allclose(basic.residuals[:, 0], x-basic.reconstruction[:, 0])
    assert_allclose(np.sum(basic.residuals ** 2), 364)
    specimen = refit(x, C, cutoff=0.005, draws=0)
    component = match(x/42, C, cutoff=0.005, cleanup=False)
    assert_allclose(specimen.H, basic.H)
    assert_allclose(component.B*42, basic.H)
    assert_allclose(specimen.fractions[:, 0], [5/7, 0, 2/7])
    assert_allclose(specimen.assignments[0, 0], [15/17, 0, 2/17])
    assert_allclose(specimen.assignments.sum(axis=2), 1)
    assert specimen.bootstrap is None and specimen.targets == (0,)


def test_ties_equal_to_cutoff_and_reordered_panel():
    C = Matrix(np.eye(96, 2), cols=["SBS2", "SBS13"], channel_system="SBS96")
    x = padded([1, 1])
    plain = refit(x, C, cutoff=20, draws=0)
    assert_array_equal(plain.H[:, 0], [0, 1])
    assert_array_equal(plain.assignments[0, 0], [0, 1])
    reverse = fit(x, C, panel=["SBS13", "SBS2"], cutoff=20)
    assert_array_equal(reverse.H[:, 0], [1, 0])
    loss = plain.diagnostics.fits[0].moves[0][2]
    assert fit(x, C, cutoff=loss).selected == (C.cols,)
    assert fit(x, C, cutoff=np.nextafter(loss, np.inf)).selected == (("SBS13",),)
    connected = refit(x, C, cutoff=20, connections=True, draws=0)
    assert_array_equal(connected.H[:, 0], [1, 1])
    assert connected.selected == (("SBS13",),)
    assert connected.diagnostics.fits[0].restored == ("SBS2",)


def test_forward_equal_gain_and_no_iteration_capacity(monkeypatch):
    C = np.array([[3, 1, 1], [7, 5, 6], [2, 6, 5]]) / 12
    x = [21, 7, 14]
    gain = fit(x, C, cutoff=.005).diagnostics.fits[0].moves[1][2]
    assert fit(x, C, cutoff=gain).selected == ((0,),)
    assert fit(x, C, cutoff=np.nextafter(gain, 0)).selected == ((0, 2),)
    monkeypatch.setattr(fitting, "_LIMIT", 1)
    assert fit([1], [[1]]).H[0, 0] == 1
    with pytest.raises(ArithmeticError, match="target 0.*iterations"):
        fit(x, C, cutoff=.005)


def test_invalid_trials_and_immediate_reversal(monkeypatch):
    original = numerics._project

    def invalid(M, x):
        return (np.full(2, np.nan), 0.) if M.shape[1] == 2 else original(M, x)

    with monkeypatch.context() as context:
        context.setattr(numerics, "_project", invalid)
        with pytest.raises(ArithmeticError, match="invalid NNLS"):
            fit([1, 1, 1], np.eye(3))
    # The restored basis reuses its pre-deletion score. Inject a reversed
    # gain at candidate selection rather than forcing a redundant fourth solve.
    def reverse(trials, key):
        (gain, index, trial, score), = trials
        assert gain == 0 and index == 0
        return 1., index, trial, score
    monkeypatch.setattr(fitting, "_score", lambda *args: 0.)
    monkeypatch.setattr(fitting, "max", reverse, raising=False)
    with pytest.raises(ArithmeticError, match="immediate reversal"):
        fit([1, 1], np.eye(2))


@pytest.mark.parametrize("value", [0, -1, True, 1.0, 2**63, 2**53+1])
def test_bad_proportion_burdens(value):
    with pytest.raises(ValueError, match="burden"):
        refit([1], [[1]], units="proportions", burdens=value)


@pytest.mark.parametrize("panel", [[], [0, 0], ["2"], [True], [0.0], {0}, "A"])
def test_bad_panels(panel):
    with pytest.raises(ValueError):
        fit([1], [[1]], panel=panel)


@pytest.mark.parametrize("options", [
    dict(draws=-1), dict(draws=1.0), dict(draws=True), dict(level=0), dict(level=1),
    dict(level="NaN"), dict(seed=True), dict(seed=1.0), dict(seed=-1), dict(seed=2**64),
    dict(cutoff=True), dict(cutoff=-1), dict(cutoff=np.inf), dict(cutoff=np.nan),
    dict(burdens=1), dict(connections=1), dict(units="invalid"), dict(retain_draws=1),
])
def test_bad_options(options):
    with pytest.raises(ValueError):
        refit([1], [[1]], **options)


def test_positive_totals_label_order_and_rounded_profiles():
    for x in ([0, 0], [1, -1], [np.inf, 0], [np.nan, 0], [2**53, 1]):
        with pytest.raises(ValueError):
            refit(x, np.eye(2))
    with pytest.raises(ValueError):
        refit([.5, .5], np.eye(2))
    with pytest.raises(ValueError):
        match([1, .01], np.eye(2), cleanup=False)
    with pytest.raises(ValueError):
        fit([2], [[.99]])
    eta = 1e-6 + 1e-10
    for entry in (1 + eta, np.nextafter(1 - eta, 1), 1.000001):
        h = fit([1], [[entry]]).H[0, 0]
        assert h > 0
        assert h == pytest.approx(1 / entry, rel=1e-12, abs=0)
    for entry in (np.nextafter(1 + eta, np.inf), 1 - eta):
        with pytest.raises(ValueError, match="unit probability"):
            fit([1], [[entry]])
    C = Matrix(np.eye(2), rows=["u", "v"], cols=[1, "1"])
    x = Matrix([[1], [1]], rows=["u", "v"], cols=["1"])
    for target in ([1, 1], Matrix(x.values, rows=["v", "u"])):
        with pytest.raises(ValueError, match="channel"):
            fit(target, C)
    assert fit(x, C, panel=["1"]).selected == (("1",),)


def test_sbs96_recognition_and_declaration():
    rows = [f"{a}[{u}>{v}]{b}" for u in "CT" for v in "ACGT" if v != u
            for a in "ACGT" for b in "ACGT"]
    C = Matrix(np.eye(96, 2), rows=rows, cols=["A", "B"])
    assert match(C, C).channel_system == "SBS96"
    with pytest.raises(ValueError, match="conflict"):
        match(C, C, channel_system="other")
    labels = [f"channel-{i}" for i in range(96)]
    custom = Matrix(C.values, rows=labels, cols=C.cols)
    with pytest.raises(ValueError, match="cleanup"):
        match(custom, custom)
    with pytest.raises(ValueError, match="connections"):
        fit(custom, custom, connections=True)
    assert match(custom, custom, channel_system="SBS96").panel == ("A", "B")
    with pytest.raises(ValueError, match="named"):
        fit(C.values, C.values, connections=True, channel_system="SBS96")
    incompatible = Matrix(C.values, rows=["A[A>G]T"]+rows[1:])
    with pytest.raises(ValueError, match="conflict"):
        match(incompatible, incompatible, channel_system="SBS96")


def test_single_cleanup_and_distinct_specimen_rules():
    C = padded([[.5, 0], [.5, 0], [0, 1]])
    W = padded([.45, .45, .1])
    result = match(W, C, cutoff=.01, channel_system="SBS96")
    assert_allclose(result.B[:, 0], [.9, 0])
    assert_allclose(result.reconstruction.sum(), .9)
    removal = result.diagnostics.fits[0].removals[0]
    assert removal.reference == 1 and removal.mass == pytest.approx(.1)
    assert removal.peak_ratio == pytest.approx(2/9)
    assert_allclose(match(W, C, cutoff=.01, cleanup=False).B[:, 0], [.9, .1])
    assert_allclose(refit(W*1000, C, cutoff=.01, draws=0).H[:, 0], [900, 100])
    with pytest.raises(UnavailableError, match="specimen 0.*channels.*2"):
        refit(W*1000, C, panel=result.panel, draws=0)
    assert fit(W*1000, C, panel=result.panel).H[1, 0] == 0


@pytest.mark.parametrize("C,w,a,removed", [
    ([[1, .5], [0, .5]], [.95, .05], .95, 1),
    ([[.5, 0, .4], [.5, 0, .2], [0, 1, .4]], [.45, .45, .10], .9, 1),
    ([[.75, .65, .9], [.25, .35, 0], [0, 0, .1]], [.748, .240, .012], .9936, 2),
])
def test_cleanup_reestimates_only_positive_survivors(C, w, a, removed):
    result = match(padded(w), padded(C), channel_system="SBS96")
    assert result.panel == (0,) and result.direct == ((0,),)
    assert result.B[0, 0] == pytest.approx(a)
    assert result.diagnostics.fits[0].removals[0].reference == removed


def test_cleanup_thresholds():
    def removed(values, peak=1, weight=.5):
        C = np.array(values)[:, None] / weight
        _, removals = fitting._cleanup(C, np.array([peak]), peak, np.array([weight]), [])
        return bool(removals)

    assert removed([.01]*16)
    assert not removed([np.nextafter(.01, 1)]*16)
    assert removed([np.nextafter(.15, 0)])
    assert not removed([.15])
    assert not removed([np.nextafter(.15, 1)])
    assert removed([np.nextafter(.125, 0)], .5)
    assert not removed([.125], .5)
    assert not removed([np.nextafter(.125, 1)], .5)
    assert removed([0.005], weight=np.nextafter(1., 0))
    assert not removed([0.005], weight=1.)


def test_unmatched_retains_identity():
    C = np.eye(96, 1)
    W = padded([[.1, 1], [.9, 0]])
    result = match(W, C, channel_system="SBS96")
    assert result.unmatched == (True, False)
    assert result.cosines == (None, 1)
    assert result.direct == ((), (0,))
    with pytest.raises(NoPanelError):
        build_panel(result, [0])
    with pytest.raises(NoPanelError):
        match(W[:, 0], C, channel_system="SBS96")
    with pytest.raises(UnavailableError):
        fit(padded([0, 1]), C)


def test_direct_only_partners_and_base():
    C = Matrix(np.eye(96, 3), cols=["SBS13", "SBS5", "SBS2"], channel_system="SBS96")
    W = Matrix(C.values[:, [2, 1]], cols=[1, "1"])
    result = match(W, C, connections=True)
    assert result.panel == ("SBS5", "SBS2", "SBS13")
    assert result.added_partners == ("SBS13",)
    assert not result.B[0].any()
    assert build_panel(result, [1], base=["SBS2"]) == ("SBS2", "SBS13")
    assert build_panel(result, ["1"], base=["SBS2"]) == ("SBS5", "SBS2")
    assert build_panel(result, connections=False) == ("SBS5", "SBS2")
    with pytest.raises(ValueError):
        build_panel(result, [3])
    with pytest.raises(ValueError):
        build_panel(result, base=["unknown"])


def test_explicit_references_expand_only_direct_partners():
    catalog = ("SBS17b", "SBS13", "SBS5", "SBS2", "SBS17a")
    matrix = Matrix(np.eye(96, 5), cols=catalog, channel_system="SBS96")
    for source in (catalog, matrix):
        assert expand_panel(source, ["SBS2"], base=["SBS5"]) == ("SBS5", "SBS2")
        assert expand_panel(source, ["SBS2"], base=["SBS17a", "SBS2"], connections=True) == (
            "SBS2", "SBS17a", "SBS13")
        assert expand_panel(source, ["SBS17a", "SBS2"], connections=True) == (
            "SBS2", "SBS17a", "SBS13", "SBS17b")
        assert expand_panel(source, [], base=["SBS2"], connections=True) == ("SBS2",)
    assert expand_panel(["SBS2"], ["SBS2"], connections=True) == ("SBS2",)
    assert expand_panel([1, "1"], ["1"], base=[1]) == (1, "1")


def test_explicit_panel_validates_identifiers_and_channel_system():
    with pytest.raises(NoPanelError):
        expand_panel(["A"], [])
    for catalog, direct, base in [
        (["A", "A"], ["A"], []), ({"A"}, ["A"], []), (["A"], ["B"], []),
        (["A"], ["A", "A"], []), (["A"], ["A"], ["B"]), (["A"], "A", []),
    ]:
        with pytest.raises(ValueError):
            expand_panel(catalog, direct, base=base)
    with pytest.raises(ValueError, match="SBS96"):
        expand_panel(Matrix([[1]], cols=["SBS2"]), ["SBS2"], connections=True)
    with pytest.raises(ValueError, match="named"):
        expand_panel(Matrix(np.eye(96, 1), channel_system="SBS96"), [0], connections=True)
    with pytest.raises(ValueError, match="boolean"):
        expand_panel(["A"], ["A"], connections=1)


def test_partial_group_warning_once_per_panel_and_weak_support():
    C = Matrix(np.eye(96, 3), cols=["SBS10a", "SBS10b", "SBS28"], channel_system="SBS96")
    r = refit(C.values, C, draws=4, connections=True)
    assert len(r.warnings) == 1
    assert r.warnings[0].missing == ("SBS10c", "SBS10d")
    assert r.warnings[0].present == C.cols
    weak = refit([1, 1], [[1], [1e-18]], draws=0)
    assert weak.warnings[0].kind == "weak_support" and weak.warnings[0].channel == 1
    assert weak.reconstruction[1, 0] == weak.H[0, 0]*1e-18


def test_nonunique_support_and_kkt():
    C = np.array([[1, 0, .5], [0, 1, .5]])
    result = match(C[:, 2], C, cleanup=False)
    assert result.panel == (0, 1)
    assert result.warnings[0].solutions[0].alternatives == ((2,),)
    rng = np.random.default_rng(1)
    for size in (1, 4, 7, 15):
        M = rng.random((12, size))
        x = rng.random(12)
        h, z = nnls(M, x)
        assert_array_equal(z, M @ h)
        g = M.T @ (z - x)
        assert (h >= 0).all() and (g >= -1e-12).all()
        assert_allclose(h * g, 0, atol=1e-12)


@pytest.mark.parametrize("d,positive,frequency", [(0, False, .43), (2**-41, True, .48)])
def test_near_zero_coefficient_and_replication(d, positive, frequency):
    C = Matrix(padded([[7/8+d, 1/8], [1/8-d, 7/8]]), cols=["SBS2", "SBS13"], channel_system="SBS96")
    X = padded([[449, 448, 447], [63, 64, 65]])
    observed = refit(X, C, connections=True, draws=0)
    assert_array_equal(observed.positive[1], [False, positive, True])
    assert observed.fractions[1, 1] == pytest.approx(d/(.75+d), abs=1e-22)
    result = refit(X[:, 1], C, connections=True, retain_draws=True)
    y = result.bootstrap.draws.counts[0, :, 1]
    assert result.bootstrap.frequencies[1, 0] == (y / 512 > 1/8 - d).mean()
    if np.__version__ == "2.5.5":
        assert result.bootstrap.frequencies[1, 0] == frequency
        assert (y == 64).sum() == 5


def test_reference_five_draws_and_summary_only():
    options = dict(panel=[0, 1], draws=5, level=.75, cutoff=.01)
    r = refit([1, 1, 0], np.eye(3), **options, retain_draws=True).bootstrap
    expected = np.random.default_rng(1).multinomial(2, [.5, .5], size=5)
    assert_array_equal(r.draws.counts[0, :, :2], expected)
    assert_array_equal(r.draws.exposures, r.draws.counts)
    assert_array_equal(r.draws.assignments[0, :, 2], r.draws.fractions[0])
    assert_array_equal(r.frequencies[:, 0], (r.draws.counts[0] > 0).mean(axis=0))
    bounds = np.quantile(r.draws.counts[0], [.125, .875], axis=0)
    assert_array_equal(r.intervals.exposures[:, :, 0], bounds)
    assert_array_equal(r.intervals.fractions[:, :, 0], bounds / 2)
    if np.__version__ == "2.5.5":
        assert_array_equal(r.draws.counts[0], [[1, 1, 0], [2, 0, 0], [0, 2, 0], [2, 0, 0], [1, 1, 0]])
    summary = refit([1, 1, 0], np.eye(3), **options).bootstrap
    assert summary.draws is None
    for name in r.intervals:
        assert_array_equal(summary.intervals[name], r.intervals[name])


def test_exact_ranks_and_single_draw():
    X = np.r_[0, 0, np.ones(39)]
    ranks = fitting._ranks(len(X), .95)
    assert ranks[0] == (1, 39)
    assert_array_equal(fitting._bounds_in_place(X, ranks), [0, 1])
    result = refit([1, 0], np.eye(2), draws=1, level="0.94999999999999999")
    assert result.bootstrap.level == .95
    assert_array_equal(result.bootstrap.intervals.exposures[:, :, 0], [[1, 0], [1, 0]])


@pytest.mark.parametrize("seed", [0, 2**63 + 1, 2**64 - 1])
def test_seeded_batch_and_proportions(seed):
    C = np.eye(2)
    X = Matrix([[448, 448], [64, 64]], cols=["a", "b"])
    options = dict(draws=4, seed=seed, retain_draws=True)
    single = refit(X.values[:, 0], C, **options)
    batch = refit(X, C, **options)
    p = Matrix(X.values/512, cols=X.cols)
    assumed = refit(p, C, units="proportions", burdens={"a":512, "b":512}, **options)
    assert batch.bootstrap.seed == seed
    assert_array_equal(single.bootstrap.draws.counts[0], batch.bootstrap.draws.counts[1])
    assert_array_equal(batch.bootstrap.draws.counts, assumed.bootstrap.draws.counts)
    assert_array_equal(batch.H, assumed.H)
    for burden in (None, 512, [512], {"b":512, "a":512}):
        with pytest.raises(ValueError):
            refit(p, C, units="proportions", burdens=burden)
    profile = refit(p, C, units="proportions", draws=0)
    assert_array_equal(profile.H, p.values)
    assert profile.burdens is None


def test_failed_draw_retains_observation(monkeypatch):
    target = fitting._target

    def fail_bootstrap(*args, **kwargs):
        if not kwargs.get("audit", True):
            raise ArithmeticError("projection failed")
        return target(*args, **kwargs)

    monkeypatch.setattr(fitting, "_target", fail_bootstrap)
    with pytest.raises(BootstrapError, match="draw 0") as error:
        refit([1], [[1]])
    assert error.value.observed.bootstrap is None
    assert error.value.observed.H[0, 0] == 1


def test_seeded_distribution_and_structural_zeros():
    draws = refit([3, 0, 5], np.eye(3), draws=2048, seed=761,
                  retain_draws=True).bootstrap.draws.counts[0]
    p = np.array([3/8, 0, 5/8])
    assert_array_equal(draws.sum(axis=1), 8)
    assert not draws[:, 1].any()
    assert_allclose(draws.mean(axis=0), p*8, atol=.15)
    assert_allclose(np.cov(draws.T), 8*(np.diag(p) - np.outer(p, p)), atol=.24)


def test_independent_multinomial_draws_with_monte_carlo_bounds():
    # An intentionally different fitted distribution catches accidental
    # sampling from the fitted intensities instead of the observations.
    x = np.array([2, 3, 5])
    n, repeats = x.sum(), 4096
    p = x / n
    draws = refit(x, np.full((3, 1), 1/3), draws=repeats, seed=5849,
                  retain_draws=True).bootstrap.draws.counts[0]
    centered = draws - n*p
    single = np.diag(p) - np.outer(p, p)
    covariance = n * single
    mean_se = np.sqrt(covariance.diagonal() / repeats)
    assert np.all(np.abs(centered.mean(axis=0)) <= 6 * mean_se)

    # Exact mixed fourth moments of the sum of n independent categorical
    # indicators give standard errors for products around the known mean.
    squared = (np.eye(len(p)) - p)**2
    fourth = n * squared.T @ (p[:, None] * squared)
    fourth += n*(n-1) * (np.outer(single.diagonal(), single.diagonal()) + 2*single**2)
    covariance_se = np.sqrt((fourth - covariance**2) / repeats)
    empirical = centered.T @ centered / repeats
    assert np.all(np.abs(empirical - covariance) <= 6 * covariance_se)

    # Disjoint adjacent pairs also test for dependence between draws.
    pairs = repeats // 2
    cross = centered[::2].T @ centered[1::2] / pairs
    cross_se = np.sqrt(np.outer(covariance.diagonal(), covariance.diagonal()) / pairs)
    assert np.all(np.abs(cross) <= 6 * cross_se)


def test_replay_diagnostics_and_roundtrip(tmp_path):
    from libretto import load, load_diagnostics, save

    C = Matrix(np.eye(2), cols=[0, "0"])
    X = Matrix([[3], [1]], cols=["Z"])
    results = (fit(X, C), match(X.values/4, C, cleanup=False),
               refit(X, C, seed=2**64-1, level="0.94999999999999999", draws=41, retain_draws=True))
    for original in results:
        path = save(original, tmp_path / original.operation)
        restored = load(path)
        diagnostics = load_diagnostics(path / "diagnostics.json")
        assert diagnostics.completed and diagnostics.operation == original.operation
        assert diagnostics.targets == original.targets and diagnostics.references == (0, "0")
        assert diagnostics.selected == restored.selected
        assert_array_equal(original.reconstruction, restored.reconstruction)
    assert restored.diagnostics.seed == 2**64-1
    assert restored.bootstrap.level == .95
    assert_array_equal(restored.bootstrap.draws.counts, results[-1].bootstrap.draws.counts)
    assert_array_equal(restored.diagnostics.frequencies, results[-1].bootstrap.frequencies)


def test_exact_total_preserved_above_float_step():
    observed = refit([2**53, 1, 1], np.ones((3, 1))/3, draws=0)
    assert observed.burdens == (2**53+2,)
    assert observed.diagnostics.fits[0].observed_total == 2**53+2
