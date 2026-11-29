import datetime as dt

import pytest

from core.models import IntervalInput, PitHeader
from core.validation import (
    check_total_depth_consistency,
    duplicate_pit_id_error,
    validate_au_weight,
    validate_interval_chain,
    would_exceed_max_depth,
)

PIT = PitHeader(
    pit_id="PRN900",
    project="Puruni 3 Blocks",
    prospect="J87-1",
    max_depth_m=3.0,
    planned_intervals=3,
    easting=230000,
    northing=696000,
    rl=99,
    logger="John Owusu Konduah",
    date=dt.date(2026, 4, 5),
    landform="alluvial",
    comments="Logging completed and pit rehabed",
)


def _chain(*bounds: tuple[float, float]) -> list[IntervalInput]:
    return [
        IntervalInput(pit_id="PRN900", seq=i + 1, from_m=f, to_m=t, lithology="GRAVEL", color="BR", zone="ORE")
        for i, (f, t) in enumerate(bounds)
    ]


def test_valid_chain_has_no_errors():
    intervals = _chain((0, 1), (1, 2), (2, 3))
    assert validate_interval_chain(intervals) == []
    assert check_total_depth_consistency(PIT, intervals) == []


def test_first_interval_must_start_at_zero():
    intervals = _chain((0.5, 1.5))
    errors = validate_interval_chain(intervals)
    assert any(e.field == "from_m" for e in errors)


def test_gap_between_intervals_is_an_error():
    intervals = _chain((0, 1), (1.2, 2))  # gap between 1 and 1.2
    errors = validate_interval_chain(intervals)
    assert any(e.field == "from_m" and e.seq == 2 for e in errors)


def test_total_depth_mismatch_is_flagged_not_fixed():
    intervals = _chain((0, 1), (1, 2))  # only reaches 2m, pit declares 3m
    errors = check_total_depth_consistency(PIT, intervals)
    assert len(errors) == 1
    assert "difference" in errors[0].message


def test_would_exceed_max_depth_guard():
    assert would_exceed_max_depth(PIT, 3.5) is True
    assert would_exceed_max_depth(PIT, 3.0) is False


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, None),
        ("", None),
        (0, 0.0),
        (0.0634567, 0.0635),
        ("0.063", 0.063),
        (5, 5.0),  # whole-gram assay still accepted, just formatted to 4dp
    ],
)
def test_validate_au_weight_accepts(raw, expected):
    value, error = validate_au_weight(raw)
    assert error is None
    assert value == expected


@pytest.mark.parametrize("raw", [-0.01, "not a number", "abc", True])
def test_validate_au_weight_rejects(raw):
    value, error = validate_au_weight(raw)
    assert value is None
    assert error is not None


def test_duplicate_pit_id_error_message():
    err = duplicate_pit_id_error("PRN001")
    assert err.pit_id == "PRN001"
    assert "already exists" in err.message
