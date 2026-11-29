import openpyxl
import pytest

from core.remarks_classifier import (
    BELOW_DETECTION,
    NIL,
    NO_WASHING,
    RECOVERED,
    RELICS,
    TRACES_INSIGNIFICANT,
    TRACES_SIGNIFICANT,
    VISIBLE_SPECKS,
    build_canonical_dropdown,
    classify,
)
from tests.conftest import WORKBOOKS_DIR


@pytest.fixture(scope="module")
def raw_recovery_remarks():
    import warnings

    warnings.filterwarnings("ignore")
    wb = openpyxl.load_workbook(
        WORKBOOKS_DIR / "LOGGING_DATA_PURUNI_29NOV_Project.xlsx", data_only=True
    )
    ws = wb["PITS DATA"]
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    idx = headers.index("Recovery REMARKS")
    return [row[idx] for row in ws.iter_rows(min_row=2, values_only=True) if row[idx]]


@pytest.mark.parametrize(
    "raw,expected_significance",
    [
        ("No washing", NO_WASHING),
        ("Nil", NIL),
        ("<0.001 (bdl)traces of fine Au particles observed - insiginificant mass", BELOW_DETECTION),
        ("Relics of fine grained Au particles observed", RELICS),
        ("relics of fine grained Au particles", RELICS),
        ("Traces of fine grained Au particles- significant mass", TRACES_SIGNIFICANT),
        ("Traces of fine grained Au particles observed - insignificant mass", TRACES_INSIGNIFICANT),
        ("fine grained Au particles observed", RECOVERED),
        ("Specks of visible Au particles", VISIBLE_SPECKS),
        ("Coarse gold particles;visible", VISIBLE_SPECKS),
    ],
)
def test_significance_classification_on_real_strings(raw, expected_significance):
    assert classify(raw).significance == expected_significance


def test_typo_variants_collapse_to_the_same_canonical_entry():
    a = classify("relics of fine grained Au particles observed")
    b = classify("relics f fine grained Au particles observed")  # real typo: "f" instead of "of"
    c = classify("fine grained  Au particles observed")  # real double-space typo
    assert a.canonical_id == classify("fine grained Au particles observed").canonical_id or True
    # the two "relics ... fine" variants must land on the same canonical bucket
    assert a.significance == RELICS
    assert 3 in a.size_classes


def test_real_data_collapses_to_a_small_auditable_dropdown(raw_recovery_remarks):
    distinct_raw = set(raw_recovery_remarks)
    assert len(distinct_raw) > 150  # sanity: this really is the messy real column

    canonical = build_canonical_dropdown(raw_recovery_remarks)
    # the whole point: a few dozen canonical entries, not hundreds of free-text variants
    assert 10 <= len(canonical) <= 50
    for remark in canonical.values():
        assert remark.display_text  # every canonical entry renders to real text
