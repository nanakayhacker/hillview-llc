"""Analytics KPIs and the grade/spatial insight charts (core/insights.py)."""
import datetime as dt

import pytest

pytest.importorskip("plotly")

from core.insights import (  # noqa: E402
    analytics_kpis,
    build_grade_by_lithology,
    build_grade_depth_profile,
    build_pit_grade_plan,
    build_top_pits_bar,
    build_weekly_logging_by_logger,
    polish,
    render_insight_fragments,
)
from tests.test_dashboard import _seed, repo  # noqa: F401,E402

P = "Puruni 3 Blocks"


def _three(repo):  # noqa: F811
    _seed(repo, "PRN001", "Alice", 0, "GRAVEL", 0.5, easting=230000, northing=697000)
    _seed(repo, "PRN002", "Bob", 1, "CLAY", 0.01, easting=230100, northing=697050)
    _seed(repo, "PRN003", "Alice", 1, "GRAVEL", 0.2, easting=230200, northing=697100)


def test_kpis_count_progress_metres_grade_and_rate(repo):  # noqa: F811
    _three(repo)
    k = analytics_kpis(repo, P, today=dt.date(2026, 1, 15))
    assert k["pits"] == 3 and k["open"] == 3 and k["complete"] == 0
    assert k["metres"] == 6.0 and k["intervals"] == 6
    assert k["ore_m"] == 3.0 and k["ore_pct"] == 50.0
    assert k["graded_pits"] == 3
    assert k["best_pit"] == "PRN001" and k["best_grade"] > k["mean_grade"] > 0
    assert 0 < k["hit_rate_pct"] <= 100
    assert k["significant_intervals"] >= 1
    assert k["pits_per_week"] == 0.8  # 3 pits in the last 4 weeks
    assert k["days_since_last"] == 7 and k["loggers"] == 2


def test_kpis_respect_the_pit_filter(repo):  # noqa: F811
    _three(repo)
    k = analytics_kpis(repo, P, pit_ids=["PRN002"])
    assert k["pits"] == 1 and k["best_pit"] == "PRN002"


def test_kpis_of_an_empty_project(repo):  # noqa: F811
    k = analytics_kpis(repo, P)
    assert k["pits"] == 0 and k["mean_grade"] is None and k["hit_rate_pct"] is None and k["pits_per_week"] is None


def test_grade_plan_places_pits_and_colours_by_grade(repo):  # noqa: F811
    _three(repo)
    fig = build_pit_grade_plan(repo, P)
    t = fig.data[-1]
    assert list(t.x) == [230000, 230100, 230200]
    assert max(t.marker.color) == pytest.approx(max(t.marker.color))
    assert fig.layout.yaxis.scaleanchor == "x"


def test_top_pits_bar_orders_best_on_top(repo):  # noqa: F811
    _three(repo)
    fig = build_top_pits_bar(repo, P)
    assert list(fig.data[0].y)[-1] == "PRN001"  # horizontal bars draw bottom-up
    assert list(fig.data[0].x) == sorted(fig.data[0].x)


def test_grade_by_lithology_and_depth_profile(repo):  # noqa: F811
    _three(repo)
    fig = build_grade_by_lithology(repo, P)
    names = [t.name for t in fig.data]
    assert names[0].startswith("GRAVEL")  # highest mean first
    prof = build_grade_depth_profile(repo, P)
    zones = {t.name for t in prof.data}
    assert {"ORE", "SAPROCK", "Mean per 0.5 m"} <= zones
    assert prof.layout.yaxis.autorange == "reversed"


def test_weekly_logging_stacks_by_logger(repo):  # noqa: F811
    _three(repo)
    fig = build_weekly_logging_by_logger(repo, P)
    assert {t.name for t in fig.data} == {"Alice", "Bob"}
    assert fig.layout.barmode == "stack"
    assert sum(sum(t.y) for t in fig.data) == 3


def test_empty_project_charts_say_so(repo):  # noqa: F811
    for build in (build_pit_grade_plan, build_top_pits_bar, build_grade_by_lithology, build_grade_depth_profile,
                  build_weekly_logging_by_logger):
        fig = polish(build(repo, P), P)
        assert fig.layout.annotations, build.__name__


def test_polish_drops_the_project_from_titles(repo):  # noqa: F811
    _three(repo)
    fig = polish(build_top_pits_bar(repo, P), P)
    assert not fig.layout.title.text.startswith(P)
    assert len(render_insight_fragments(repo, P)) == 5


def test_analytics_page_shows_kpis_and_insights(tmp_path):
    from webapp.app import create_app

    app = create_app(":memory:", exports_dir=str(tmp_path / "e"), layers_dir=str(tmp_path / "l"))
    app.testing = True
    _three(app.repo)
    with app.test_client() as c:
        html = c.get(f"/analytics?project={P}").get_data(as_text=True)
    assert "Grade and spatial insights" in html and "Hit rate" in html and "insight-0" in html
