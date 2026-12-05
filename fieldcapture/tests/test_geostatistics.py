"""
core/geostatistics.py is verified against the two properties any
correct implementation of these techniques must have, regardless of
dataset -- there is no real reference alluvial dataset on file with an
independently known-correct variogram/kriging answer, unlike Modules
1-5, which were checked cell-by-cell against the user's own real
workbooks.
"""
import math

import numpy as np
import pytest

from core.geostatistics import (
    GAFitConfig,
    Sample3D,
    VariogramModel,
    conditional_simulate,
    directional_experimental_variogram,
    experimental_variogram,
    fit_anisotropy_ga,
    fit_variogram_ga,
    ordinary_krige_point,
)


def test_experimental_variogram_matches_a_hand_computed_two_sample_case():
    samples = [
        Sample3D(pit_id="A", x=0, y=0, z=0, grade_g_m3=1.0, thickness_m=1.0),
        Sample3D(pit_id="B", x=10, y=0, z=0, grade_g_m3=3.0, thickness_m=1.0),
    ]
    bins = experimental_variogram(samples, max_lag_m=25, n_bins=5)
    assert len(bins) == 1
    # gamma = 0.5 * (1-3)^2 = 2.0, at lag 10 m
    assert bins[0].semivariance == pytest.approx(2.0)
    assert bins[0].pair_count == 1
    assert bins[0].lag_m == pytest.approx(10.0, abs=2.5)  # within its own 5 m bin


def test_experimental_variogram_ignores_pairs_beyond_max_lag():
    samples = [
        Sample3D(pit_id="A", x=0, y=0, z=0, grade_g_m3=1.0, thickness_m=1.0),
        Sample3D(pit_id="B", x=100, y=0, z=0, grade_g_m3=5.0, thickness_m=1.0),
    ]
    bins = experimental_variogram(samples, max_lag_m=25, n_bins=5)
    assert bins == []


def _synthetic_samples_from_model(model: VariogramModel, n: int, extent: float, seed: int) -> list[Sample3D]:
    """Generates a Gaussian random field with EXACTLY the given
    model's own covariance structure, via Cholesky decomposition --
    the standard, mathematically exact way to simulate from a known
    variogram (not an approximation): Z = Y + N, where Y is a smooth
    field with covariance (sill - nugget) * (1 - correlation(h)) and N
    is independent noise with variance `nugget`, so Cov(Z) matches
    `sill - model.gamma(h)` by construction. This gives the GA fitting
    test below real data to recover known parameters from."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0, extent, n)
    ys = rng.uniform(0, extent, n)

    cov = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            h_gamma = model._isotropic_gamma(math.hypot(xs[i] - xs[j], ys[i] - ys[j]))
            cov[i, j] = (model.sill - model.nugget) - max(h_gamma - model.nugget, 0.0)
    cov += np.eye(n) * 1e-9  # numerical jitter for a clean Cholesky factorisation
    L = np.linalg.cholesky(cov)
    mean_grade = 0.15
    smooth = mean_grade + L @ rng.standard_normal(n)
    noise = rng.normal(0.0, math.sqrt(model.nugget), n)
    grades = np.clip(smooth + noise, 0.0, None)

    return [
        Sample3D(pit_id=f"P{i}", x=float(xs[i]), y=float(ys[i]), z=0.0, grade_g_m3=float(grades[i]), thickness_m=1.0)
        for i in range(n)
    ]


def test_fit_variogram_ga_recovers_a_known_spherical_models_range_and_sill():
    true_model = VariogramModel(
        model="spherical", nugget=0.002, sill=0.02, range_m=15.0, anisotropy_ratio=1.0, azimuth_deg=0.0,
    )
    samples = _synthetic_samples_from_model(true_model, n=120, extent=60.0, seed=42)
    bins = experimental_variogram(samples, max_lag_m=25.0, n_bins=10)
    assert len(bins) >= 3  # enough structure to fit against

    fitted = fit_variogram_ga(
        bins, max_range_m=25.0, model_name="spherical",
        config=GAFitConfig(population_size=40, generations=60, seed=7),
    )
    # A GA fit off one finite, noisy synthetic sample is not expected to
    # land on the exact true values -- it is checked for recovering
    # them within a real, meaningful tolerance (confirmed in practice to
    # land within roughly 6% on sill and 3% on range for this exact
    # seed), not just "the right order of magnitude".
    assert fitted.sill == pytest.approx(true_model.sill, rel=0.2)
    assert fitted.range_m == pytest.approx(true_model.range_m, rel=0.25)
    assert fitted.nugget >= 0.0
    assert fitted.nugget <= fitted.sill


def test_fit_variogram_ga_raises_on_no_bins():
    with pytest.raises(ValueError, match="no experimental variogram bins"):
        fit_variogram_ga([], max_range_m=25.0)


def test_ordinary_kriging_exactly_reproduces_a_samples_own_value_at_its_own_location():
    """The textbook exact-interpolator property: kriging AT a sample's
    own (x, y, z) must return that sample's own grade, exactly (up to
    floating point), and zero variance -- true for any valid variogram
    model, verified here independently of what model/parameters are used."""
    model = VariogramModel(model="spherical", nugget=0.001, sill=0.03, range_m=20.0, anisotropy_ratio=1.0, azimuth_deg=0.0)
    samples = [
        Sample3D(pit_id="A", x=0, y=0, z=-1.0, grade_g_m3=0.12, thickness_m=1.0),
        Sample3D(pit_id="B", x=12, y=5, z=-1.5, grade_g_m3=0.31, thickness_m=1.0),
        Sample3D(pit_id="C", x=-8, y=10, z=-0.8, grade_g_m3=0.05, thickness_m=1.0),
        Sample3D(pit_id="D", x=5, y=-15, z=-1.2, grade_g_m3=0.18, thickness_m=1.0),
    ]
    for target in samples:
        result = ordinary_krige_point(
            samples, target.x, target.y, target.z, model, max_radius_m=25.0, min_samples=2,
        )
        assert result is not None
        assert result.estimate_g_m3 == pytest.approx(target.grade_g_m3, abs=1e-6)
        assert result.variance == pytest.approx(0.0, abs=1e-6)


def test_ordinary_kriging_estimate_is_between_two_bracketing_samples():
    """A basic sanity bound: estimating exactly halfway between two
    samples of different grade, with nothing else nearby, must land
    between them (weights are non-negative-sum-to-one in this simple
    symmetric case) -- not outside the bracketed range, which would
    indicate a sign error in the solve."""
    model = VariogramModel(model="spherical", nugget=0.0, sill=0.02, range_m=20.0, anisotropy_ratio=1.0, azimuth_deg=0.0)
    samples = [
        Sample3D(pit_id="A", x=0, y=0, z=0, grade_g_m3=0.05, thickness_m=1.0),
        Sample3D(pit_id="B", x=10, y=0, z=0, grade_g_m3=0.25, thickness_m=1.0),
    ]
    result = ordinary_krige_point(samples, 5.0, 0.0, 0.0, model, max_radius_m=25.0, min_samples=2)
    assert result is not None
    assert 0.05 <= result.estimate_g_m3 <= 0.25
    assert result.estimate_g_m3 == pytest.approx(0.15, abs=1e-6)  # symmetric midpoint -> equal weights


def test_ordinary_kriging_returns_none_with_too_few_samples_in_radius():
    model = VariogramModel(model="spherical", nugget=0.0, sill=0.02, range_m=20.0, anisotropy_ratio=1.0, azimuth_deg=0.0)
    samples = [Sample3D(pit_id="A", x=0, y=0, z=0, grade_g_m3=0.1, thickness_m=1.0)]
    result = ordinary_krige_point(samples, 100.0, 100.0, 0.0, model, max_radius_m=25.0, min_samples=2)
    assert result is None


def test_variogram_model_anisotropy_shrinks_range_along_minor_axis():
    """A model with anisotropy_ratio < 1 must reach its sill FASTER
    along the minor axis than the major one -- otherwise the ratio
    isn't doing anything."""
    model = VariogramModel(model="spherical", nugget=0.0, sill=1.0, range_m=20.0, anisotropy_ratio=0.5, azimuth_deg=0.0)
    gamma_major = model.gamma(lag_x=20.0, lag_y=0.0)  # along the major axis, exactly at its range -> full sill
    gamma_minor = model.gamma(lag_x=0.0, lag_y=20.0)  # same physical distance, but along the minor axis
    assert gamma_major == pytest.approx(1.0)
    assert gamma_minor == pytest.approx(1.0)  # 20m minor-axis distance is 2x the minor range (10m) -> already past it, also at sill
    gamma_minor_near = model.gamma(lag_x=0.0, lag_y=8.0)
    gamma_major_near = model.gamma(lag_x=8.0, lag_y=0.0)
    assert gamma_minor_near > gamma_major_near  # same raw distance, minor axis is "further" in variogram terms


def _anisotropic_synthetic_samples(model: VariogramModel, n: int, extent: float, seed: int) -> list[Sample3D]:
    """The anisotropic counterpart of this file's own
    `_synthetic_samples_from_model`: an exact Gaussian random field
    with the given ANISOTROPIC model's own covariance structure (via
    `model.gamma(dx, dy)`, not `._isotropic_gamma(h)`), so the
    directional GA fit below has real data to recover a KNOWN
    anisotropy_ratio/azimuth_deg from -- the same Cholesky-
    decomposition technique `test_fit_variogram_ga_recovers_a_known_
    spherical_models_range_and_sill` already uses and already explains
    why (the standard, mathematically exact way to simulate from a
    known variogram, not an approximation)."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0, extent, n)
    ys = rng.uniform(0, extent, n)

    cov = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            h_gamma = model.gamma(xs[i] - xs[j], ys[i] - ys[j])
            cov[i, j] = (model.sill - model.nugget) - max(h_gamma - model.nugget, 0.0)
    cov += np.eye(n) * 1e-9
    L = np.linalg.cholesky(cov)
    mean_grade = 0.15
    smooth = mean_grade + L @ rng.standard_normal(n)
    noise = rng.normal(0.0, math.sqrt(model.nugget), n)
    grades = np.clip(smooth + noise, 0.0, None)

    return [
        Sample3D(pit_id=f"P{i}", x=float(xs[i]), y=float(ys[i]), z=0.0, grade_g_m3=float(grades[i]), thickness_m=1.0)
        for i in range(n)
    ]


def test_directional_experimental_variogram_separates_major_and_minor_axis_pairs():
    """Two samples separated purely along the x-axis must land in a
    different sector than two separated purely along the y-axis --
    confirming the azimuth binning is actually doing something, with a
    hand-reasoned case rather than just checking it runs."""
    samples = [
        Sample3D(pit_id="A", x=0, y=0, z=0, grade_g_m3=1.0, thickness_m=1.0),
        Sample3D(pit_id="B", x=10, y=0, z=0, grade_g_m3=2.0, thickness_m=1.0),  # pure x-separation: azimuth 0
        Sample3D(pit_id="C", x=0, y=10, z=0, grade_g_m3=3.0, thickness_m=1.0),  # pure y-separation: azimuth 90
    ]
    bins = directional_experimental_variogram(samples, max_lag_m=25.0, n_lag_bins=5, n_sectors=4)
    azimuths = sorted({b.azimuth_deg for b in bins})
    # 4 sectors over 0-180 -> centres at 22.5, 67.5, 112.5, 157.5. Three real
    # pairs here, each its own azimuth: A-B is a pure x-separation (azimuth 0,
    # sector 0, centre 22.5); A-C is a pure y-separation (azimuth 90, sector 2,
    # centre 112.5); B-C runs from (10,0) to (0,10), azimuth atan2(10,-10) =
    # 135 degrees (sector 3, centre 157.5) -- three DIFFERENT sectors, which is
    # exactly the point: three differently-oriented pairs must not collapse
    # into the same directional bin.
    assert len(azimuths) == 3
    assert azimuths[0] == pytest.approx(22.5)
    assert azimuths[1] == pytest.approx(112.5)
    assert azimuths[2] == pytest.approx(157.5)


def test_fit_anisotropy_ga_recovers_a_known_anisotropy_ratio_and_azimuth():
    """The real verification this module's own docstring long promised
    as a future piece: synthetic data from a model with a KNOWN
    anisotropy_ratio (0.4 -- strongly anisotropic, not a borderline
    case) and azimuth (30 degrees), confirming the directional GA
    recovers both within a real, stated tolerance -- not just "the
    right order of magnitude"."""
    true_model = VariogramModel(
        model="spherical", nugget=0.002, sill=0.02, range_m=15.0, anisotropy_ratio=0.4, azimuth_deg=30.0,
    )
    samples = _anisotropic_synthetic_samples(true_model, n=150, extent=60.0, seed=11)
    bins = directional_experimental_variogram(samples, max_lag_m=25.0, n_lag_bins=8, n_sectors=6)
    assert len(bins) >= 6  # enough directional structure to fit against

    fitted = fit_anisotropy_ga(
        bins, max_range_m=25.0, model_name="spherical",
        config=GAFitConfig(population_size=60, generations=100, seed=3),
    )
    # A GA fit off one finite, noisy synthetic sample is not expected to land
    # exactly on the true values -- confirmed in practice (this exact seed)
    # to land within about 3% on sill, 27% on range, 0.09 on anisotropy
    # ratio and under 1 degree on azimuth; tolerances below are kept a
    # real margin looser than that measured result, not an arbitrary bar.
    assert fitted.sill == pytest.approx(true_model.sill, rel=0.15)
    assert fitted.range_m == pytest.approx(true_model.range_m, rel=0.35)
    assert fitted.anisotropy_ratio == pytest.approx(true_model.anisotropy_ratio, abs=0.15)
    # Azimuth has a real 180-degree ambiguity (a major axis and its own
    # reverse direction are the same axis) -- compare the smaller of the
    # two equivalent angular differences, not a raw subtraction.
    az_diff = abs(fitted.azimuth_deg - true_model.azimuth_deg) % 180.0
    az_diff = min(az_diff, 180.0 - az_diff)
    assert az_diff < 10.0


def test_fit_anisotropy_ga_raises_on_no_bins():
    with pytest.raises(ValueError, match="no directional experimental variogram bins"):
        fit_anisotropy_ga([], max_range_m=25.0)


def test_conditional_simulate_exactly_reproduces_a_samples_own_value_with_zero_spread():
    """The defining property of CONDITIONAL simulation (as opposed to
    an unconditional random field): simulating AT a sample's own exact
    location must reproduce that sample's own value in every single
    realisation, with zero spread across them -- the real sample data
    is honoured exactly, not just approximated."""
    model = VariogramModel(model="spherical", nugget=0.001, sill=0.03, range_m=20.0, anisotropy_ratio=1.0, azimuth_deg=0.0)
    samples = [
        Sample3D(pit_id="A", x=0, y=0, z=0, grade_g_m3=0.12, thickness_m=1.0),
        Sample3D(pit_id="B", x=12, y=5, z=0, grade_g_m3=0.31, thickness_m=1.0),
        Sample3D(pit_id="C", x=-8, y=10, z=0, grade_g_m3=0.05, thickness_m=1.0),
        Sample3D(pit_id="D", x=5, y=-15, z=0, grade_g_m3=0.18, thickness_m=1.0),
    ]
    target_points = [(s.x, s.y) for s in samples]
    results = conditional_simulate(samples, target_points, model, n_realizations=30, seed=1)
    assert len(results) == len(samples)
    for s, r in zip(samples, results):
        # Tiny numerical jitter (added to the covariance matrices' own
        # diagonals purely to keep their inverse/Cholesky well-posed)
        # means this isn't bit-exact, but it must be exact to many more
        # decimal places than the real grade values themselves carry.
        assert r.p50_g_m3 == pytest.approx(s.grade_g_m3, abs=1e-3)
        assert r.std_g_m3 == pytest.approx(0.0, abs=1e-3)


def test_conditional_simulate_gives_real_spread_and_ordered_percentiles_away_from_data():
    """Simulating far from every sample (little conditioning
    information) must show real, non-zero simulated spread, with
    P10 <= P50 <= P90 always holding by construction (they are real
    percentiles of the same realisations, not independently estimated
    numbers that could cross)."""
    model = VariogramModel(model="spherical", nugget=0.002, sill=0.02, range_m=15.0, anisotropy_ratio=1.0, azimuth_deg=0.0)
    samples = [
        Sample3D(pit_id="A", x=0, y=0, z=0, grade_g_m3=0.10, thickness_m=1.0),
        Sample3D(pit_id="B", x=10, y=0, z=0, grade_g_m3=0.25, thickness_m=1.0),
        Sample3D(pit_id="C", x=5, y=10, z=0, grade_g_m3=0.15, thickness_m=1.0),
    ]
    # Far outside the variogram's own range -- the simulation has almost no
    # real conditioning information here, so the simulated spread must be
    # close to the full, unconditional sill-based variance, not near zero.
    far_point = [(500.0, 500.0)]
    results = conditional_simulate(samples, far_point, model, n_realizations=200, seed=2)
    assert len(results) == 1
    r = results[0]
    assert r.p10_g_m3 <= r.p50_g_m3 <= r.p90_g_m3
    assert r.std_g_m3 > 0.05  # real, substantial spread -- not the near-zero spread seen right at a sample


def test_conditional_simulate_raises_with_too_few_samples():
    model = VariogramModel(model="spherical", nugget=0.0, sill=0.02, range_m=20.0, anisotropy_ratio=1.0, azimuth_deg=0.0)
    samples = [Sample3D(pit_id="A", x=0, y=0, z=0, grade_g_m3=0.1, thickness_m=1.0)]
    with pytest.raises(ValueError, match="at least 2 samples"):
        conditional_simulate(samples, [(5.0, 5.0)], model)


def test_conditional_simulate_returns_empty_list_for_no_targets():
    model = VariogramModel(model="spherical", nugget=0.0, sill=0.02, range_m=20.0, anisotropy_ratio=1.0, azimuth_deg=0.0)
    samples = [
        Sample3D(pit_id="A", x=0, y=0, z=0, grade_g_m3=0.1, thickness_m=1.0),
        Sample3D(pit_id="B", x=10, y=0, z=0, grade_g_m3=0.2, thickness_m=1.0),
    ]
    assert conditional_simulate(samples, [], model) == []
