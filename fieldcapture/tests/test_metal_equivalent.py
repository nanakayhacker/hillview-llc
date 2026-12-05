import pytest

from core.metal_equivalent import MetalEquivalentFactor, compute_au_eq_grade


def test_compute_au_eq_grade_adds_a_converted_secondary_grade_onto_au():
    factors = [MetalEquivalentFactor(analyte="Ag", price_ratio_to_au=0.02, recovery_ratio_to_au=0.9)]
    # 0.5 Au + (10.0 Ag * 0.02 * 0.9) = 0.5 + 0.18 = 0.68
    result = compute_au_eq_grade(0.5, {"Ag": 10.0}, factors)
    assert result == pytest.approx(0.68)


def test_compute_au_eq_grade_is_none_without_an_au_grade():
    factors = [MetalEquivalentFactor(analyte="Ag", price_ratio_to_au=0.02, recovery_ratio_to_au=0.9)]
    assert compute_au_eq_grade(None, {"Ag": 10.0}, factors) is None


def test_compute_au_eq_grade_is_none_without_any_configured_factors():
    """No factors configured for this project at all -- never silently
    reported as equal to au_grade_g_m3 (which would look configured when
    it isn't)."""
    assert compute_au_eq_grade(0.5, {"Ag": 10.0}, []) is None


def test_compute_au_eq_grade_ignores_an_analyte_with_no_configured_factor():
    factors = [MetalEquivalentFactor(analyte="Ag", price_ratio_to_au=0.02, recovery_ratio_to_au=0.9)]
    # "Cu" is logged but has no configured factor -- contributes nothing, never guessed.
    result = compute_au_eq_grade(0.5, {"Ag": 10.0, "Cu": 100.0}, factors)
    assert result == pytest.approx(0.68)


def test_compute_au_eq_grade_with_factors_configured_but_no_secondary_grades_logged():
    """A project with metal-equivalent factors configured, but this
    particular block/intercept has no secondary grade at all -- the
    result is just Au's own grade, unconverted."""
    factors = [MetalEquivalentFactor(analyte="Ag", price_ratio_to_au=0.02, recovery_ratio_to_au=0.9)]
    assert compute_au_eq_grade(0.5, {}, factors) == pytest.approx(0.5)
