"""
core/dashboard.py -- checked against a real Repository with real logged
intervals (the reactive cascade computes the actual Pit Block Grades
and Module 3 intercepts these charts read; nothing here is stubbed).
"""
import datetime as dt

import pytest

pytest.importorskip("plotly")

from core.dashboard import (
    CATEGORICAL,
    build_grade_trend,
    build_lithology_donut,
    build_significant_intercepts_3d,
    build_team_spider,
    build_washing_kpi_bar,
    render_dashboard_fragments,
)
from core.models import IntervalInput, PitHeader
from db.repository import Repository


@pytest.fixture
def repo():
    r = Repository(":memory:")
    r.add_project("Puruni 3 Blocks", "PRN")
    r.add_prospect("J87-1", "Puruni 3 Blocks")
    yield r
    r.close()


def _seed(repo, pit_id, logger, week_offset, lithology, grade, easting=230000, northing=697000):
    pit = PitHeader(
        pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=2.0, planned_intervals=2,
        easting=easting, northing=northing, rl=90, logger=logger,
        date=dt.date(2026, 1, 1) + dt.timedelta(weeks=week_offset),
        landform="alluvial", comments="washing completed",
    )
    repo.create_pit(pit)
    repo.save_interval(
        IntervalInput(pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology=lithology, color="BR", zone="ORE",
                      headpan_count=80, au_weight_g=grade)
    )
    repo.save_interval(
        IntervalInput(pit_id=pit_id, seq=2, from_m=1, to_m=2, lithology="SAPROCK", color="YE", zone="SAPROCK",
                      headpan_count=80, au_weight_g=0.0)
    )


def test_lithology_donut_counts_real_logged_metres(repo):
    _seed(repo, "PRN001", "A", 0, "GRAVEL", 0.1)
    _seed(repo, "PRN002", "A", 0, "GRAVEL", 0.1)
    fig = build_lithology_donut(repo, "Puruni 3 Blocks")
    pie = fig.data[0]
    values = dict(zip(pie.labels, pie.values))
    assert values["GRAVEL"] == pytest.approx(2.0)  # 2 pits x 1 m of GRAVEL each
    assert values["SAPROCK"] == pytest.approx(2.0)
    assert list(pie.marker.colors[: len(CATEGORICAL)]) == list(CATEGORICAL[: len(pie.labels)])


def test_grade_trend_is_one_series_one_axis_by_real_week(repo):
    _seed(repo, "PRN001", "A", 0, "GRAVEL", 0.1)
    _seed(repo, "PRN002", "A", 2, "GRAVEL", 0.3)
    fig = build_grade_trend(repo, "Puruni 3 Blocks")
    assert len(fig.data) == 1
    assert len(fig.data[0].x) == 2  # two distinct weeks, from real pit dates


def test_team_spider_one_trace_per_logger_with_fixed_colour_order(repo):
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.1)
    _seed(repo, "PRN002", "Bob", 0, "GRAVEL", 0.2)
    fig = build_team_spider(repo, "Puruni 3 Blocks")
    assert len(fig.data) == 2
    names = [t.name for t in fig.data]
    assert set(names) == {"Alice", "Bob"}
    colors = [t.line.color for t in fig.data]
    assert colors == [CATEGORICAL[0], CATEGORICAL[1]]  # fixed order, never cycled/reassigned


def test_team_spider_handles_a_single_logger_without_divide_by_zero(repo):
    """min == max for every metric when there's only one logger --
    _norm must not divide by zero."""
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.1)
    fig = build_team_spider(repo, "Puruni 3 Blocks")
    assert len(fig.data) == 1
    assert all(0 <= r <= 100 for r in fig.data[0].r)


def test_washing_kpi_bar_sums_real_box_volume_sorted_descending(repo):
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.1)  # 80 headpans -> Box Volume = 80*0.1/8 = 1.0 m3 for seq1
    _seed(repo, "PRN002", "Bob", 0, "GRAVEL", 0.1)
    _seed(repo, "PRN003", "Bob", 0, "GRAVEL", 0.1)  # Bob logged 2 pits -> double Alice's volume
    fig = build_washing_kpi_bar(repo, "Puruni 3 Blocks")
    assert list(fig.data[0].x) == ["Bob", "Alice"]  # descending by volume
    assert fig.data[0].y[0] > fig.data[0].y[1]


def test_significant_intercepts_3d_only_includes_fully_assayed_pits_with_real_intercepts(repo):
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.5, easting=230000, northing=697000)  # well above 0.09 cutoff
    fig = build_significant_intercepts_3d(repo, "Puruni 3 Blocks")
    assert len(fig.data) == 1
    trace = fig.data[0]
    assert trace.x[0] == 230000
    assert trace.y[0] == 697000
    assert trace.z[0] <= 0 and trace.z[1] <= 0  # depth, negative down


def test_significant_intercepts_3d_empty_when_nothing_qualifies(repo):
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.01)  # below the 0.09 cutoff
    fig = build_significant_intercepts_3d(repo, "Puruni 3 Blocks")
    assert len(fig.data) == 0


def test_render_dashboard_fragments_returns_five_html_fragments_without_inlining_plotly(repo):
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.5)
    fragments = render_dashboard_fragments(repo, "Puruni 3 Blocks")
    assert len(fragments) == 5
    for frag in fragments:
        assert "<div" in frag
        assert "plotly-2" not in frag.lower()  # include_plotlyjs=False: no (re-)bundled library source
