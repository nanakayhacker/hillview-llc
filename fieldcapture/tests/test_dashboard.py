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
    build_cumulative_pits_trend,
    build_grade_histogram,
    build_grade_trend,
    build_lithology_donut,
    build_pit_status_bar,
    build_recovery_significance_donut,
    build_secondary_analyte_correlation,
    build_significant_intercepts_3d,
    build_team_spider,
    build_washing_kpi_bar,
    build_zone_donut,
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


def test_render_dashboard_fragments_returns_ten_html_fragments_without_inlining_plotly(repo):
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.5)
    fragments = render_dashboard_fragments(repo, "Puruni 3 Blocks")
    assert len(fragments) == 10
    for frag in fragments:
        assert "<div" in frag
        assert "plotly-2" not in frag.lower()  # include_plotlyjs=False: no (re-)bundled library source


def test_zone_donut_counts_real_logged_metres_by_zone(repo):
    _seed(repo, "PRN001", "A", 0, "GRAVEL", 0.1)  # ORE (seq1) + SAPROCK (seq2), 1m each -- see _seed()
    fig = build_zone_donut(repo, "Puruni 3 Blocks")
    values = dict(zip(fig.data[0].labels, fig.data[0].values))
    assert values["ORE"] == pytest.approx(1.0)
    assert values["SAPROCK"] == pytest.approx(1.0)


def test_recovery_significance_donut_excludes_unremarked_intervals(repo):
    repo.add_project("RS", "RS")
    repo.add_prospect("P", "RS")
    repo.create_pit(PitHeader(
        pit_id="RS001", project="RS", prospect="P", max_depth_m=2.0, planned_intervals=2,
        easting=1, northing=1, rl=1, logger="A", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))
    repo.save_interval(IntervalInput(
        pit_id="RS001", seq=1, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE",
        headpan_count=80, au_weight_g=0.1, recovery_remarks="Nil / no Au observed|none",
    ))
    repo.save_interval(IntervalInput(
        pit_id="RS001", seq=2, from_m=1, to_m=2, lithology="GRAVEL", color="BR", zone="ORE",
        headpan_count=80, au_weight_g=0.1, recovery_remarks=None,
    ))
    fig = build_recovery_significance_donut(repo, "RS")
    assert list(fig.data[0].labels) == ["Nil / no Au observed"]
    assert list(fig.data[0].values) == [1]  # the unremarked interval is excluded, not counted as Nil


def test_grade_histogram_counts_real_significant_intercepts(repo):
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.5)  # well above the 0.09 cutoff -> one real intercept
    fig = build_grade_histogram(repo, "Puruni 3 Blocks")
    assert sum(fig.data[0].x is not None for _ in [0]) == 1  # a real Histogram trace was built
    assert len(fig.data[0].x) == 1


def test_pit_status_bar_reflects_real_pit_status(repo):
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.1)
    _seed(repo, "PRN002", "Alice", 0, "GRAVEL", 0.1)
    repo.update_pit_header("PRN002", {"comments": "washing completed"})  # no-op write, pit stays "open" by default
    fig = build_pit_status_bar(repo, "Puruni 3 Blocks")
    assert dict(zip(fig.data[0].x, fig.data[0].y)) == {"Open": 2}


def test_cumulative_pits_trend_is_monotonically_non_decreasing(repo):
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.1)
    _seed(repo, "PRN002", "Alice", 1, "GRAVEL", 0.1)
    _seed(repo, "PRN003", "Alice", 2, "GRAVEL", 0.1)
    fig = build_cumulative_pits_trend(repo, "Puruni 3 Blocks")
    values = list(fig.data[0].y)
    assert values == [1, 2, 3]
    assert values == sorted(values)


def test_pit_ids_none_is_unchanged_from_before_the_parameter_existed(repo):
    """Regression guard for the Feature 3 refactor: every build_* function's
    new `pit_ids` parameter must default to the exact same unfiltered
    behaviour as calling with no third argument at all."""
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.5)
    _seed(repo, "PRN002", "Bob", 1, "GRAVEL", 0.3)
    assert build_lithology_donut(repo, "Puruni 3 Blocks").data[0].values == \
        build_lithology_donut(repo, "Puruni 3 Blocks", None).data[0].values
    assert build_zone_donut(repo, "Puruni 3 Blocks").data[0].values == \
        build_zone_donut(repo, "Puruni 3 Blocks", pit_ids=None).data[0].values
    assert list(build_team_spider(repo, "Puruni 3 Blocks").data[0].r) == \
        list(build_team_spider(repo, "Puruni 3 Blocks", pit_ids=None).data[0].r)
    assert render_dashboard_fragments(repo, "Puruni 3 Blocks") == \
        render_dashboard_fragments(repo, "Puruni 3 Blocks", pit_ids=None)


def test_pit_ids_narrows_every_chart_to_just_that_subset(repo):
    """One representative chart per underlying aggregation path
    (_project_pits directly, and _team_metrics) -- a pit left out of
    `pit_ids` must not contribute to the figure at all."""
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.5)
    _seed(repo, "PRN002", "Bob", 1, "QUARTZ", 0.3)

    fig = build_lithology_donut(repo, "Puruni 3 Blocks", pit_ids=["PRN001"])
    labels = set(fig.data[0].labels)
    assert "GRAVEL" in labels and "QUARTZ" not in labels

    fig = build_pit_status_bar(repo, "Puruni 3 Blocks", pit_ids=["PRN001"])
    assert dict(zip(fig.data[0].x, fig.data[0].y)) == {"Open": 1}

    fig = build_team_spider(repo, "Puruni 3 Blocks", pit_ids=["PRN001"])
    assert [t.name for t in fig.data] == ["Alice"]

    fragments = render_dashboard_fragments(repo, "Puruni 3 Blocks", pit_ids=["PRN001"])
    assert len(fragments) == 10


def test_secondary_analyte_correlation_pairs_au_with_the_chosen_analyte_per_intercept(repo):
    _seed(repo, "PRN001", "A", 0, "GRAVEL", 0.1)
    repo.save_interval_secondary_grades("PRN001", 1, {"Ag": 2.0})
    fig = build_secondary_analyte_correlation(repo, "Puruni 3 Blocks", "Ag")
    assert len(fig.data) == 1
    trace = fig.data[0]
    assert len(trace.x) == 1  # one significant intercept, one paired point
    assert trace.x[0] > 0  # the real Au grade from that intercept
    assert trace.y[0] > 0  # the real Ag grade from that intercept


def test_secondary_analyte_correlation_with_no_data_is_an_honest_empty_chart(repo):
    _seed(repo, "PRN001", "A", 0, "GRAVEL", 0.1)  # no secondary grade logged for Ag anywhere
    fig = build_secondary_analyte_correlation(repo, "Puruni 3 Blocks", "Ag")
    assert len(fig.data) == 0
    assert "no intercept has both grades" in fig.layout.title.text


def test_render_dashboard_fragments_adds_one_chart_per_logged_secondary_analyte(repo):
    _seed(repo, "PRN001", "A", 0, "GRAVEL", 0.1)
    assert len(render_dashboard_fragments(repo, "Puruni 3 Blocks")) == 10
    repo.save_interval_secondary_grades("PRN001", 1, {"Ag": 2.0})
    assert len(render_dashboard_fragments(repo, "Puruni 3 Blocks")) == 11
