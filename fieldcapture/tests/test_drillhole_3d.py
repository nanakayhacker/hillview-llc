import datetime as dt

import pytest

from core.drillhole_3d import NOT_ASSAYED_COLOR, build_drillhole_3d
from core.mapping import GRADE_CLASS_COLORS
from core.models import IntervalInput, PitHeader
from db.repository import Repository


@pytest.fixture
def repo():
    r = Repository(":memory:")
    r.add_project("DH", "DH", country="Guyana")
    r.add_prospect("P", "DH")
    yield r
    r.close()


def _pit(repo, pit_id, easting, northing, rl):
    repo.create_pit(PitHeader(
        pit_id=pit_id, project="DH", prospect="P", max_depth_m=2.0, planned_intervals=2,
        easting=easting, northing=northing, rl=rl, logger="T", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))
    repo.save_interval(IntervalInput(
        pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology="OVERBURDEN", color="BR", zone="OVERBURDEN",
        description="topsoil", headpan_count=80, au_weight_g=0.0,
    ))
    repo.save_interval(IntervalInput(
        pit_id=pit_id, seq=2, from_m=1, to_m=2, lithology="GRAVEL", color="YE", zone="ORE",
        description="ore gravel", headpan_count=80, au_weight_g=0.1, recovery_remarks="Relics of fine Au",
    ))


def test_build_drillhole_3d_one_pit_has_one_trace_per_interval(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig = build_drillhole_3d(repo, ["DH001"])
    assert len(fig.data) == 2  # one Scatter3d trace per logged interval
    trace0, trace1 = fig.data
    # z runs from RL-from to RL-to: 50-0=50 down to 50-1=49 for interval 1
    assert trace0.z == (50.0, 49.0)
    assert trace1.z == (49.0, 48.0)
    assert trace0.x == (100.0, 100.0)
    assert trace0.y == (200.0, 200.0)


def test_build_drillhole_3d_hover_includes_grade_and_description(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig = build_drillhole_3d(repo, ["DH001"])
    ore_trace = fig.data[1]
    assert "ore gravel" in ore_trace.hovertemplate
    assert "Relics of fine Au" in ore_trace.hovertemplate
    assert "g/m³" in ore_trace.hovertemplate


def test_build_drillhole_3d_unassayed_interval_says_so(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    repo.save_interval(IntervalInput(
        pit_id="DH001", seq=1, from_m=0, to_m=1, lithology="OVERBURDEN", color="BR", zone="OVERBURDEN",
        headpan_count=80, au_weight_g=None,
    ))
    fig = build_drillhole_3d(repo, ["DH001"])
    assert "not yet assayed" in fig.data[0].hovertemplate


def test_build_drillhole_3d_multiple_pits_combines_traces(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    _pit(repo, "DH002", easting=150.0, northing=250.0, rl=55.0)
    fig = build_drillhole_3d(repo, ["DH001", "DH002"])
    assert len(fig.data) == 4
    assert "DH001" in fig.layout.title.text and "DH002" in fig.layout.title.text


def test_build_drillhole_3d_same_lithology_shares_a_color_and_legend_entry(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    _pit(repo, "DH002", easting=150.0, northing=250.0, rl=55.0)
    fig = build_drillhole_3d(repo, ["DH001", "DH002"])
    overburden_traces = [t for t in fig.data if t.name == "OVERBURDEN"]
    assert len(overburden_traces) == 2
    assert overburden_traces[0].line.color == overburden_traces[1].line.color
    # only the first occurrence of a lithology shows in the legend
    assert overburden_traces[0].showlegend is True
    assert overburden_traces[1].showlegend is False


def test_build_drillhole_3d_empty_pit_list_renders_an_empty_figure(repo):
    fig = build_drillhole_3d(repo, [])
    assert len(fig.data) == 0


def test_build_drillhole_3d_default_color_by_is_lithology_unchanged(repo):
    """Regression guard: adding the `color_by` parameter must not change a
    single thing about the default call -- same names/colors/legend as
    calling with the explicit default, and the same lithology-named traces
    this module has always produced."""
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig_default = build_drillhole_3d(repo, ["DH001"])
    fig_explicit = build_drillhole_3d(repo, ["DH001"], color_by="lithology")
    assert len(fig_default.data) == len(fig_explicit.data) == 2
    for t_default, t_explicit in zip(fig_default.data, fig_explicit.data):
        assert t_default.name == t_explicit.name
        assert t_default.line.color == t_explicit.line.color
        assert t_default.showlegend == t_explicit.showlegend
        assert t_default.hovertemplate == t_explicit.hovertemplate
    assert fig_default.data[0].name == "OVERBURDEN"
    assert fig_default.data[1].name == "GRAVEL"


def test_build_drillhole_3d_color_by_grade_uses_grade_class_colors(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig = build_drillhole_3d(repo, ["DH001"], color_by="grade")
    assert len(fig.data) == 2
    for trace in fig.data:
        assert trace.line.color in GRADE_CLASS_COLORS
        # grade-mode legend entries are "<low> - <high> (<count>)" range labels,
        # never a lithology name -- the whole point of this colour mode.
        assert trace.name not in ("OVERBURDEN", "GRAVEL")


def test_build_drillhole_3d_color_by_grade_unassayed_segment_is_grey(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    repo.save_interval(IntervalInput(
        pit_id="DH001", seq=1, from_m=0, to_m=1, lithology="OVERBURDEN", color="BR", zone="OVERBURDEN",
        headpan_count=80, au_weight_g=None,
    ))
    fig = build_drillhole_3d(repo, ["DH001"], color_by="grade")
    unassayed_trace = fig.data[0]
    assert unassayed_trace.name == "Not yet assayed"
    assert unassayed_trace.line.color == NOT_ASSAYED_COLOR


def test_build_drillhole_3d_unknown_color_by_falls_back_to_lithology(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig_bogus = build_drillhole_3d(repo, ["DH001"], color_by="not-a-real-mode")
    fig_lithology = build_drillhole_3d(repo, ["DH001"], color_by="lithology")
    assert [t.name for t in fig_bogus.data] == [t.name for t in fig_lithology.data]
    assert [t.line.color for t in fig_bogus.data] == [t.line.color for t in fig_lithology.data]
