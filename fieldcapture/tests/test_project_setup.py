import pytest

from core.project_setup import (
    DATA_CAPTURE_ELIGIBLE_STAGES,
    TENEMENT_STAGES,
    normalize_country,
    suggest_project_code,
    validate_country,
    validate_project_code,
)


def test_suggest_project_code_mirrors_the_short_first_word_case():
    assert suggest_project_code("ASUNAFU") == "ASU"


def test_suggest_project_code_handles_multi_word_names():
    assert suggest_project_code("Puruni 3 Blocks") == "PUR"


def test_suggest_project_code_handles_empty_name():
    assert suggest_project_code("") == ""


@pytest.mark.parametrize("code", ["PRN", "AS", "KCM2", "ab", "A1B2C3D4"])
def test_valid_codes_pass(code):
    assert validate_project_code(code.upper()) is None


@pytest.mark.parametrize("code", ["", "P", "THISISTOOLONG", "PR-N", "PR N"])
def test_invalid_codes_are_rejected(code):
    assert validate_project_code(code) is not None


def test_validate_country_requires_non_empty():
    assert validate_country("") is not None
    assert validate_country("   ") is not None
    assert validate_country("Guyana") is None


def test_normalize_country_groups_case_variants():
    assert normalize_country("ghana") == normalize_country("GHANA") == normalize_country("Ghana") == "Ghana"


def test_tenement_stages_and_eligibility_are_consistent():
    assert set(DATA_CAPTURE_ELIGIBLE_STAGES).issubset(set(TENEMENT_STAGES))
    # the pre-field-work stages are explicitly NOT data-capture eligible
    for stage in ("jurisdictional_phase", "legal_statutory_probity", "mineral_holder_negotiation"):
        assert stage in TENEMENT_STAGES
        assert stage not in DATA_CAPTURE_ELIGIBLE_STAGES
    for stage in ("reconnaissance", "prospecting", "feasibility_assessment", "mine_development", "mine_operationalization"):
        assert stage in DATA_CAPTURE_ELIGIBLE_STAGES
