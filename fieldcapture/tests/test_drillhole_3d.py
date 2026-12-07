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


def _interval_traces(fig):
    return [t for t in fig.data if t.name != "Collars"]


def _segments(trace):
    """(z_from, z_to) pairs of one grouped trace -- intervals are separated by None gaps."""
    zs, out = list(trace.z), []
    for i in range(0, len(zs), 3):
        out.append((zs[i], zs[i + 1]))
        assert zs[i + 2] is None
    return out


def test_build_drillhole_3d_one_pit_places_each_interval_down_the_hole(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig = build_drillhole_3d(repo, ["DH001"])
    traces = _interval_traces(fig)
    assert [t.name for t in traces] == ["OVERBURDEN", "GRAVEL"]
    # z runs from RL-from to RL-to: 50-0=50 down to 50-1=49 for interval 1
    assert _segments(traces[0]) == [(50.0, 49.0)]
    assert _segments(traces[1]) == [(49.0, 48.0)]
    assert traces[0].x[:2] == (100.0, 100.0)
    assert traces[0].y[:2] == (200.0, 200.0)
    collars = [t for t in fig.data if t.name == "Collars"][0]
    assert collars.text == ("DH001",) and collars.z == (50.0,)


def test_build_drillhole_3d_hover_includes_grade_depth_and_description(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig = build_drillhole_3d(repo, ["DH001"])
    ore = _interval_traces(fig)[1]
    assert "ore gravel" in ore.text[0]
    assert "Relics of fine Au" in ore.text[0]
    assert "g/m³" in ore.text[0]
    assert "1-2 m" in ore.text[0]
    assert ore.hovertemplate == "%{text}<extra></extra>"


def test_build_drillhole_3d_unassayed_interval_says_so(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    repo.save_interval(IntervalInput(
        pit_id="DH001", seq=1, from_m=0, to_m=1, lithology="OVERBURDEN", color="BR", zone="OVERBURDEN",
        headpan_count=80, au_weight_g=None,
    ))
    fig = build_drillhole_3d(repo, ["DH001"])
    assert "not yet assayed" in _interval_traces(fig)[0].text[0]


def test_build_drillhole_3d_groups_intervals_of_many_pits_into_one_trace_per_class(repo):
    """One trace per lithology, not per interval: 40 pits are still 2 interval traces (this is what keeps a large
    project from freezing the browser)."""
    for i in range(40):
        _pit(repo, f"DH{i:03d}", easting=100.0 + 10 * i, northing=200.0, rl=50.0)
    ids = [f"DH{i:03d}" for i in range(40)]
    fig = build_drillhole_3d(repo, ids)
    traces = _interval_traces(fig)
    assert len(traces) == 2
    assert len(_segments(traces[0])) == 40
    assert "40 pits" in fig.layout.title.text


def test_build_drillhole_3d_multiple_pits_title_names_them(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    _pit(repo, "DH002", easting=150.0, northing=250.0, rl=55.0)
    fig = build_drillhole_3d(repo, ["DH001", "DH002"])
    assert len(_interval_traces(fig)) == 2
    assert "DH001" in fig.layout.title.text and "DH002" in fig.layout.title.text


def test_build_drillhole_3d_keeps_true_horizontal_proportions(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    _pit(repo, "DH002", easting=500.0, northing=300.0, rl=55.0)
    ar = build_drillhole_3d(repo, ["DH001", "DH002"]).layout.scene.aspectratio
    assert ar.x == 1.0 and abs(ar.y - 0.25) < 1e-9
    assert 0 < ar.z <= 1


def test_build_drillhole_3d_empty_pit_list_renders_an_empty_figure(repo):
    fig = build_drillhole_3d(repo, [])
    assert len(fig.data) == 0


def test_build_drillhole_3d_default_color_by_is_lithology(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig_default = build_drillhole_3d(repo, ["DH001"])
    fig_explicit = build_drillhole_3d(repo, ["DH001"], color_by="lithology")
    assert [t.name for t in fig_default.data] == [t.name for t in fig_explicit.data]
    assert [t.line.color for t in _interval_traces(fig_default)] == [t.line.color for t in _interval_traces(fig_explicit)]
    assert [t.name for t in _interval_traces(fig_default)] == ["OVERBURDEN", "GRAVEL"]


def test_build_drillhole_3d_color_by_grade_uses_grade_class_colors(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig = build_drillhole_3d(repo, ["DH001"], color_by="grade")
    traces = _interval_traces(fig)
    assert traces
    for trace in traces:
        assert trace.line.color in GRADE_CLASS_COLORS
        assert trace.name not in ("OVERBURDEN", "GRAVEL")


def test_build_drillhole_3d_color_by_grade_unassayed_segment_is_grey(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    repo.save_interval(IntervalInput(
        pit_id="DH001", seq=1, from_m=0, to_m=1, lithology="OVERBURDEN", color="BR", zone="OVERBURDEN",
        headpan_count=80, au_weight_g=None,
    ))
    fig = build_drillhole_3d(repo, ["DH001"], color_by="grade")
    unassayed_trace = _interval_traces(fig)[0]
    assert unassayed_trace.name == "Not yet assayed"
    assert unassayed_trace.line.color == NOT_ASSAYED_COLOR


def test_build_drillhole_3d_color_by_zone(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig = build_drillhole_3d(repo, ["DH001"], color_by="zone")
    assert {t.name for t in _interval_traces(fig)} == {"OVERBURDEN", "ORE"}


def test_build_drillhole_3d_unknown_color_by_falls_back_to_lithology(repo):
    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    fig_bogus = build_drillhole_3d(repo, ["DH001"], color_by="not-a-real-mode")
    fig_lithology = build_drillhole_3d(repo, ["DH001"], color_by="lithology")
    assert [t.name for t in fig_bogus.data] == [t.name for t in fig_lithology.data]


def test_drillhole_kpis(repo):
    from core.drillhole_3d import drillhole_kpis

    _pit(repo, "DH001", easting=100.0, northing=200.0, rl=50.0)
    _pit(repo, "DH002", easting=150.0, northing=250.0, rl=55.0)
    k = drillhole_kpis(repo, ["DH001", "DH002"])
    assert k["pits"] == 2 and k["intervals"] == 4 and k["metres"] == 4.0
    assert k["ore_m"] == 2.0 and k["ore_pct"] == 50.0 and k["assayed_pct"] == 100.0
    assert k["best"]["from"] == 1 and k["best"]["grade"] > 0
    assert 0 < k["mean_grade"] < k["best"]["grade"]
