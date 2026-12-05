"""
core/time_series.py -- verified against hand-computed numbers over a
small, fully-controlled synthetic dataset (not real project data, since
the point here is to pin down the arithmetic exactly, the same
discipline core/computations.py's own golden tests use).
"""
import datetime as dt

import pytest

from core.models import IntervalInput, PitHeader
from core.time_series import (
    aggregate_by_period,
    build_pivot_table,
    compare_consecutive_periods,
    current_period_comparison,
    period_bounds,
    period_key,
)
from db.repository import Repository


@pytest.fixture
def repo():
    r = Repository(":memory:")
    r.add_project("TS", "TS", country="Guyana")
    r.add_prospect("P", "TS")
    yield r
    r.close()


def _pit(repo, pit_id, date, logger, au_weight, headpan=80, assayed=True):
    repo.create_pit(PitHeader(
        pit_id=pit_id, project="TS", prospect="P", max_depth_m=1.0, planned_intervals=1,
        easting=1.0, northing=1.0, rl=1.0, logger=logger, date=date,
        landform="alluvial", comments="washing completed",
    ))
    repo.save_interval(IntervalInput(
        pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE",
        headpan_count=headpan, au_weight_g=(au_weight if assayed else None),
    ))


def test_period_key_formats():
    assert period_key(dt.date(2026, 3, 15), "day") == "2026-03-15"
    assert period_key(dt.date(2026, 3, 15), "month") == "2026-03"
    assert period_key(dt.date(2026, 3, 15), "quarter") == "2026-Q1"
    assert period_key(dt.date(2026, 11, 2), "quarter") == "2026-Q4"
    assert period_key(dt.date(2026, 3, 15), "year") == "2026"
    y, w, _ = dt.date(2026, 3, 15).isocalendar()
    assert period_key(dt.date(2026, 3, 15), "week") == f"{y}-W{w:02d}"


def test_aggregate_by_period_monthly_with_known_numbers(repo):
    # box_vol = headpan*0.1/8; for a single-interval pit with from=0 (so
    # theoretical_bank_vol == thickness), Pit Block Grade (section_grade_adj,
    # see core/computations.py) reduces to 1.2 * au_weight_g / box_vol_m3.
    _pit(repo, "TS001", dt.date(2026, 1, 5), "Alice", au_weight=0.1, headpan=80)   # box_vol=1.0, grade=0.12
    _pit(repo, "TS002", dt.date(2026, 1, 20), "Bob", au_weight=0.2, headpan=80)    # box_vol=1.0, grade=0.24
    _pit(repo, "TS003", dt.date(2026, 2, 3), "Alice", au_weight=0.3, headpan=80, assayed=False)  # not yet assayed

    rows = aggregate_by_period(repo, "TS", "month")
    assert [r.period for r in rows] == ["2026-01", "2026-02"]

    jan = rows[0]
    assert jan.pits_logged == 2
    assert jan.pct_fully_assayed == pytest.approx(100.0)
    assert jan.avg_grade_g_m3 == pytest.approx((0.12 + 0.24) / 2)
    assert jan.washed_volume_m3 == pytest.approx(2.0)  # two pits, 1.0 m3 each

    feb = rows[1]
    assert feb.pits_logged == 1
    assert feb.pct_fully_assayed == pytest.approx(0.0)  # the one pit isn't assayed
    assert feb.avg_grade_g_m3 == pytest.approx(0.0)      # no grade to average -- not yet assayed
    assert feb.washed_volume_m3 == pytest.approx(1.0)    # box volume is known even pre-assay


def test_compare_consecutive_periods_pct_change(repo):
    _pit(repo, "TS001", dt.date(2026, 1, 5), "Alice", au_weight=0.1, headpan=80)
    _pit(repo, "TS002", dt.date(2026, 1, 20), "Bob", au_weight=0.1, headpan=80)
    _pit(repo, "TS003", dt.date(2026, 2, 3), "Alice", au_weight=0.1, headpan=80)

    rows = aggregate_by_period(repo, "TS", "month")
    comparisons = compare_consecutive_periods(rows)

    jan_pits_logged = next(c for c in comparisons if c.current_period == "2026-01" and c.metric == "pits_logged")
    assert jan_pits_logged.previous_period is None
    assert jan_pits_logged.pct_change is None

    feb_pits_logged = next(c for c in comparisons if c.current_period == "2026-02" and c.metric == "pits_logged")
    assert feb_pits_logged.previous_period == "2026-01"
    assert feb_pits_logged.current_value == 1
    assert feb_pits_logged.previous_value == 2
    assert feb_pits_logged.pct_change == pytest.approx(-50.0)  # 1 vs 2 -> -50%


def test_current_period_comparison_is_the_last_periods_own_rows(repo):
    _pit(repo, "TS001", dt.date(2026, 1, 5), "Alice", au_weight=0.1, headpan=80)
    _pit(repo, "TS002", dt.date(2026, 2, 3), "Alice", au_weight=0.1, headpan=80)
    _pit(repo, "TS003", dt.date(2026, 2, 10), "Bob", au_weight=0.1, headpan=80)

    rows = aggregate_by_period(repo, "TS", "month")
    current = current_period_comparison(rows)
    assert all(c.current_period == "2026-02" for c in current)
    pits_logged = next(c for c in current if c.metric == "pits_logged")
    assert pits_logged.current_value == 2
    assert pits_logged.previous_value == 1
    assert pits_logged.pct_change == pytest.approx(100.0)


def test_build_pivot_table_period_by_logger(repo):
    _pit(repo, "TS001", dt.date(2026, 1, 5), "Alice", au_weight=0.1, headpan=80)   # box_vol 1.0
    _pit(repo, "TS002", dt.date(2026, 1, 20), "Alice", au_weight=0.1, headpan=40)  # box_vol 0.5
    _pit(repo, "TS003", dt.date(2026, 1, 25), "Bob", au_weight=0.1, headpan=80)    # box_vol 1.0
    _pit(repo, "TS004", dt.date(2026, 2, 1), "Bob", au_weight=0.1, headpan=80)     # box_vol 1.0

    periods, loggers, table = build_pivot_table(repo, "TS", "month", value="pits_logged")
    assert periods == ["2026-01", "2026-02"]
    assert loggers == ["Alice", "Bob"]
    assert table["2026-01"]["Alice"] == 2
    assert table["2026-01"]["Bob"] == 1
    assert table["2026-02"].get("Alice", 0) == 0
    assert table["2026-02"]["Bob"] == 1

    _, _, volume_table = build_pivot_table(repo, "TS", "month", value="washed_volume_m3")
    assert volume_table["2026-01"]["Alice"] == pytest.approx(1.5)
    assert volume_table["2026-01"]["Bob"] == pytest.approx(1.0)
    assert volume_table["2026-02"]["Bob"] == pytest.approx(1.0)


def test_build_pivot_table_rejects_an_unsupported_value(repo):
    with pytest.raises(ValueError):
        build_pivot_table(repo, "TS", "month", value="avg_grade_g_m3")


def test_period_bounds_round_trips_every_granularity():
    assert period_bounds("2026-03-15", "day") == (dt.date(2026, 3, 15), dt.date(2026, 3, 15))

    y, w, _ = dt.date(2026, 3, 15).isocalendar()
    start, end = period_bounds(f"{y}-W{w:02d}", "week")
    assert (end - start).days == 6
    assert start.weekday() == 0  # Monday
    assert start <= dt.date(2026, 3, 15) <= end

    assert period_bounds("2026-02", "month") == (dt.date(2026, 2, 1), dt.date(2026, 2, 28))  # 2026 not a leap year
    assert period_bounds("2024-02", "month") == (dt.date(2024, 2, 1), dt.date(2024, 2, 29))  # real leap year

    assert period_bounds("2026-Q1", "quarter") == (dt.date(2026, 1, 1), dt.date(2026, 3, 31))
    assert period_bounds("2026-Q4", "quarter") == (dt.date(2026, 10, 1), dt.date(2026, 12, 31))

    assert period_bounds("2026", "year") == (dt.date(2026, 1, 1), dt.date(2026, 12, 31))

    # Every period_key() output must round-trip back through period_bounds()
    # to a range that still contains the original date -- the exact property
    # the Analytics page's own drill-down links depend on.
    for d in (dt.date(2026, 1, 1), dt.date(2026, 6, 30), dt.date(2026, 12, 31)):
        for g in ("day", "week", "month", "quarter", "year"):
            start, end = period_bounds(period_key(d, g), g)
            assert start <= d <= end


def test_aggregate_by_period_date_range_scopes_to_one_coarser_periods_own_bounds(repo):
    """The literal drill-down case: a quarter's own weekly breakdown
    must include ONLY that quarter's pits, not the project's whole
    history, even though more pits exist outside the range."""
    _pit(repo, "TS001", dt.date(2026, 1, 5), "Alice", au_weight=0.1, headpan=80)   # in Q1
    _pit(repo, "TS002", dt.date(2026, 3, 20), "Bob", au_weight=0.1, headpan=80)    # in Q1
    _pit(repo, "TS003", dt.date(2026, 4, 2), "Alice", au_weight=0.1, headpan=80)   # in Q2 -- must be excluded

    q1_start, q1_end = period_bounds("2026-Q1", "quarter")
    weekly_in_q1 = aggregate_by_period(repo, "TS", "week", date_from=q1_start, date_to=q1_end)
    assert sum(r.pits_logged for r in weekly_in_q1) == 2  # TS001 + TS002 only

    # Scoping the pivot table the same way must agree with the above.
    periods, loggers, table = build_pivot_table(repo, "TS", "week", date_from=q1_start, date_to=q1_end)
    total = sum(v for row in table.values() for v in row.values())
    assert total == 2

    # No date filter at all is unchanged: still sees the whole project history.
    full_history = aggregate_by_period(repo, "TS", "week")
    assert sum(r.pits_logged for r in full_history) == 3


def test_pit_ids_narrows_independently_of_the_date_range(repo):
    """Feature 3's shape/grade filter composes with the existing date-range
    drill-down rather than replacing it: both _project_pits parameters
    apply together, and omitting pit_ids is unchanged from before it
    existed."""
    _pit(repo, "TS001", dt.date(2026, 1, 5), "Alice", au_weight=0.1, headpan=80)
    _pit(repo, "TS002", dt.date(2026, 1, 20), "Bob", au_weight=0.1, headpan=80)

    rows = aggregate_by_period(repo, "TS", "month", pit_ids=["TS001"])
    assert sum(r.pits_logged for r in rows) == 1

    periods, loggers, table = build_pivot_table(repo, "TS", "month", pit_ids=["TS001"])
    assert loggers == ["Alice"]

    unfiltered_default = aggregate_by_period(repo, "TS", "month")
    unfiltered_explicit = aggregate_by_period(repo, "TS", "month", pit_ids=None)
    assert unfiltered_default == unfiltered_explicit
