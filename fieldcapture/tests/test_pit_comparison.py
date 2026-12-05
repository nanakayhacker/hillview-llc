"""
Feature 10 -- side-by-side pit comparison. `build_pit_comparison`
reuses `core.computations.compute_interval` directly (no new grade
formula); `build_pit_comparison_figure` is pure Plotly and needs no
real data beyond what `build_pit_comparison` already produced.
"""
import datetime as dt

import pytest

from core.models import IntervalInput, PitHeader
from core.pit_comparison import build_pit_comparison, build_pit_comparison_figure
from db.repository import Repository


@pytest.fixture
def repo():
    r = Repository(":memory:")
    yield r
    r.close()


def _pit(repo, pit_id, planned_intervals=1):
    repo.create_pit(PitHeader(
        pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=1.5,
        planned_intervals=planned_intervals, easting=230000, northing=696000, rl=99, logger="T",
        date=dt.date(2026, 4, 5), landform="alluvial", comments="washing completed",
    ))


def _interval(repo, pit_id, seq, from_m, to_m, headpan_count=100, au_weight_g=0.1):
    errors = repo.save_interval(IntervalInput(
        pit_id=pit_id, seq=seq, from_m=from_m, to_m=to_m, lithology="GRAVEL", color="BR", zone="ORE",
        headpan_count=headpan_count, au_weight_g=au_weight_g,
    ))
    assert errors == [], errors


def test_build_pit_comparison_returns_one_column_per_real_pit_in_the_order_given(repo):
    _pit(repo, "PRN900")
    _interval(repo, "PRN900", 1, 0.0, 1.5)
    _pit(repo, "PRN901")
    _interval(repo, "PRN901", 1, 0.0, 1.5, au_weight_g=0.5)

    columns = build_pit_comparison(repo, ["PRN901", "PRN900"])
    assert [c.pit.pit_id for c in columns] == ["PRN901", "PRN900"]
    assert len(columns[0].rows) == 1
    assert columns[0].rows[0].washed_sect_grade_g_m3 is not None


def test_build_pit_comparison_silently_skips_an_unknown_pit_id(repo):
    _pit(repo, "PRN900")
    _interval(repo, "PRN900", 1, 0.0, 1.5)
    columns = build_pit_comparison(repo, ["PRN900", "NOSUCHPIT"])
    assert [c.pit.pit_id for c in columns] == ["PRN900"]


def test_build_pit_comparison_figure_with_no_columns_is_a_real_empty_labelled_scene():
    fig = build_pit_comparison_figure([])
    assert len(fig.data) == 0
    assert "No pits selected" in fig.layout.title.text


def test_build_pit_comparison_figure_has_one_trace_per_pit(repo):
    _pit(repo, "PRN900")
    _interval(repo, "PRN900", 1, 0.0, 1.5)
    _pit(repo, "PRN901")
    _interval(repo, "PRN901", 1, 0.0, 1.5, au_weight_g=0.5)

    columns = build_pit_comparison(repo, ["PRN900", "PRN901"])
    fig = build_pit_comparison_figure(columns)
    assert len(fig.data) == 2
    names = {t.name for t in fig.data}
    assert names == {"PRN900", "PRN901"}


def test_build_pit_comparison_figure_omits_intervals_with_no_computed_grade(repo):
    _pit(repo, "PRN900", planned_intervals=2)
    _interval(repo, "PRN900", 1, 0.0, 0.5, headpan_count=None, au_weight_g=None)  # no Box Volume -> no grade
    _interval(repo, "PRN900", 2, 0.5, 1.0, headpan_count=100, au_weight_g=0.1)

    columns = build_pit_comparison(repo, ["PRN900"])
    fig = build_pit_comparison_figure(columns)
    assert len(fig.data[0].y) == 1  # only the second interval contributed a bar
