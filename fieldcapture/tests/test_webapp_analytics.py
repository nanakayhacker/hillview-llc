"""
Route-level tests for the Analytics page's own drill-down interaction
(/analytics?granularity=...&from=...&to=...) through Flask's real test
client -- the same real-HTTP-workflow standard the rest of this app's
webapp tests already hold themselves to.
"""
import datetime as dt
import re

from core.models import IntervalInput, PitHeader
from webapp.app import create_app


def _client():
    app = create_app(":memory:")
    app.testing = True
    return app, app.test_client()


def _pit(app, pit_id, date, logger="Alice"):
    app.repo.create_pit(PitHeader(
        pit_id=pit_id, project="Drill Test", prospect="Drill Test", max_depth_m=1.0, planned_intervals=1,
        easting=1.0, northing=1.0, rl=1.0, logger=logger, date=date,
        landform="alluvial", comments="washing completed",
    ))
    app.repo.save_interval(IntervalInput(
        pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE",
        headpan_count=80, au_weight_g=0.1,
    ))


def _seed(app):
    app.repo.add_project("Drill Test", "DT")
    app.repo.add_prospect("Drill Test", "Drill Test")
    _pit(app, "DT001", dt.date(2026, 1, 5))   # Q1
    _pit(app, "DT002", dt.date(2026, 3, 20))  # Q1
    _pit(app, "DT003", dt.date(2026, 4, 2))   # Q2 -- must be excluded from a Q1 drill-down


def test_analytics_page_quarterly_view_offers_a_drill_down_link_per_period():
    app, c = _client()
    _seed(app)
    resp = c.get("/analytics?project=Drill Test&granularity=quarter")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    # a drill-down link to the monthly view, scoped to Q1's own real calendar bounds
    assert re.search(r'href="[^"]*granularity=month[^"]*from=2026-01-01[^"]*to=2026-03-31', text)


def test_analytics_page_drill_down_scopes_to_only_the_requested_date_range():
    app, c = _client()
    _seed(app)
    resp = c.get("/analytics?project=Drill Test&granularity=month&from=2026-01-01&to=2026-03-31")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert "2026-01-01 to 2026-03-31" in text  # the breadcrumb
    assert "View full history" in text         # the safe way back out
    # Q2's own pit (DT003, logged 2026-04-02) must not be counted here.
    total_pits_logged = sum(int(n) for n in re.findall(r"<td>(\d+)</td>", text.split("period-by-period")[1].split("Pivot table")[0]))
    assert total_pits_logged == 2  # DT001 + DT002 only, not DT003


def test_analytics_page_with_no_drill_shows_the_whole_project_history():
    app, c = _client()
    _seed(app)
    resp = c.get("/analytics?project=Drill Test&granularity=month")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert "View full history" not in text  # no breadcrumb when not drilled down
    assert "2026-01" in text and "2026-04" in text  # all three months present


def test_analytics_page_ignores_a_malformed_date_instead_of_500ing():
    app, c = _client()
    _seed(app)
    resp = c.get("/analytics?project=Drill Test&granularity=month&from=not-a-date")
    assert resp.status_code == 200  # falls back to the full history, never crashes


def test_analytics_export_csv_respects_the_same_drill_down_range():
    app, c = _client()
    _seed(app)
    resp = c.get("/analytics/export.csv?project=Drill Test&granularity=month&from=2026-01-01&to=2026-03-31")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert "2026-04" not in text  # Q2's own month is excluded from a Q1-scoped export


def test_analytics_page_offers_a_shape_filter_scoped_to_the_projects_own_blocks():
    from core.models import Block

    app, c = _client()
    _seed(app)
    app.repo.create_block(Block(block_id="B1", target_name=None, area_sqm=1.0, density_t_m3=1.0, pit_ids=["DT001"]))
    resp = c.get("/analytics?project=Drill Test&granularity=month")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert "Scope to shape" in text
    assert "Block: B1" in text


def test_analytics_page_shape_filter_narrows_the_period_table_to_just_that_blocks_pits():
    from core.models import Block

    app, c = _client()
    _seed(app)
    app.repo.create_block(Block(block_id="B1", target_name=None, area_sqm=1.0, density_t_m3=1.0, pit_ids=["DT001"]))
    resp = c.get("/analytics?project=Drill Test&granularity=month&shape=block:B1")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    total_pits_logged = sum(
        int(n) for n in re.findall(r"<td>(\d+)</td>", text.split("period-by-period")[1].split("Pivot table")[0])
    )
    assert total_pits_logged == 1  # DT001 only -- DT002/DT003 are not in block B1


def test_analytics_page_grade_filter_excludes_pits_outside_the_range():
    app, c = _client()
    _seed(app)  # every seeded pit's grade is well above 0 g/m3 (au_weight_g=0.1)
    resp = c.get("/analytics?project=Drill Test&granularity=month&grade_min=999")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    total_pits_logged = sum(
        int(n) for n in re.findall(r"<td>(\d+)</td>", text.split("period-by-period")[1].split("Pivot table")[0])
    )
    assert total_pits_logged == 0  # nothing has a grade anywhere near 999 g/m3


def test_analytics_page_with_no_shape_or_grade_filter_is_unchanged():
    app, c = _client()
    _seed(app)
    with_filter_arg = c.get("/analytics?project=Drill Test&granularity=month&shape=none:").get_data(as_text=True)
    without_filter_arg = c.get("/analytics?project=Drill Test&granularity=month").get_data(as_text=True)
    assert with_filter_arg.split("period-by-period")[1] == without_filter_arg.split("period-by-period")[1]


def test_analytics_page_ignores_an_invalid_grade_bound_instead_of_500ing():
    app, c = _client()
    _seed(app)
    resp = c.get("/analytics?project=Drill Test&granularity=month&grade_min=not-a-number")
    assert resp.status_code == 200  # falls back to unfiltered, with a flashed message, never crashes
