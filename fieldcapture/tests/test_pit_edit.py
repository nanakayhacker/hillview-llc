"""
Tests for editing an existing pit's collar/header data --
Repository.update_pit_header and the /pits/<pit_id>/edit route.
"""
import datetime as dt

import pytest

from core.models import IntervalInput, PitHeader
from db.repository import Repository
from webapp.app import create_app


@pytest.fixture
def repo():
    r = Repository(":memory:")
    r.add_project("Proj", "PRJ", country="Guyana")
    r.add_prospect("Prospect", "Proj")
    pit = PitHeader(
        pit_id="PRJ001", project="Proj", prospect="Prospect", max_depth_m=2.0, planned_intervals=2,
        easting=100.0, northing=200.0, rl=50.0, logger="Alice", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    )
    r.create_pit(pit)
    r.save_interval(IntervalInput(pit_id="PRJ001", seq=1, from_m=0, to_m=1, lithology="GRAVEL",
                                   color="BR", zone="ORE", headpan_count=80, au_weight_g=0.1))
    r.save_interval(IntervalInput(pit_id="PRJ001", seq=2, from_m=1, to_m=2, lithology="SAPROCK",
                                   color="YE", zone="SAPROCK", headpan_count=80, au_weight_g=0.0))
    yield r
    r.close()


def test_update_pit_header_changes_fields_and_writes_audit_log(repo):
    errors = repo.update_pit_header("PRJ001", {"logger": "Bob", "rl": 55.0})
    assert errors == []
    updated = repo.get_pit("PRJ001")
    assert updated.logger == "Bob"
    assert updated.rl == 55.0
    # untouched fields stay as they were
    assert updated.easting == 100.0

    log_rows = repo.conn.execute("SELECT * FROM audit_log WHERE pit_id='PRJ001'").fetchall()
    fields_logged = {r["field"] for r in log_rows}
    assert fields_logged == {"logger", "rl"}
    logger_row = next(r for r in log_rows if r["field"] == "logger")
    assert logger_row["old_value"] == "Alice"
    assert logger_row["new_value"] == "Bob"


def test_update_pit_header_rejects_max_depth_below_logged_max_to(repo):
    errors = repo.update_pit_header("PRJ001", {"max_depth_m": 1.5})
    assert errors
    assert "already-logged max(TO)" in errors[0].message
    assert repo.get_pit("PRJ001").max_depth_m == 2.0  # unchanged


def test_update_pit_header_allows_raising_max_depth(repo):
    errors = repo.update_pit_header("PRJ001", {"max_depth_m": 5.0})
    assert errors == []
    assert repo.get_pit("PRJ001").max_depth_m == 5.0


def test_update_pit_header_rejects_unknown_fields(repo):
    errors = repo.update_pit_header("PRJ001", {"pit_id": "NEWID"})
    assert errors
    assert "not an editable collar field" in errors[0].message


def test_update_pit_header_missing_pit(repo):
    errors = repo.update_pit_header("NOPE", {"logger": "X"})
    assert errors
    assert "No such pit" in errors[0].message


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield app, c


def test_pit_edit_route_shows_prefilled_form(client):
    app, c = client
    app.repo.add_project("Proj", "PRJ", country="Guyana")
    app.repo.add_prospect("Prospect", "Proj")
    app.repo.create_pit(PitHeader(
        pit_id="PRJ001", project="Proj", prospect="Prospect", max_depth_m=2.0, planned_intervals=2,
        easting=100.0, northing=200.0, rl=50.0, logger="Alice", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))
    resp = c.get("/pits/PRJ001/edit")
    assert resp.status_code == 200
    assert b'value="100.0"' in resp.data
    assert b"Alice" in resp.data


def test_pit_edit_route_saves_and_redirects(client):
    app, c = client
    app.repo.add_project("Proj", "PRJ", country="Guyana")
    app.repo.add_prospect("Prospect", "Proj")
    app.repo.create_pit(PitHeader(
        pit_id="PRJ001", project="Proj", prospect="Prospect", max_depth_m=2.0, planned_intervals=2,
        easting=100.0, northing=200.0, rl=50.0, logger="Alice", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))
    resp = c.post(
        "/pits/PRJ001/edit",
        data={
            "easting": "111.0", "northing": "200.0", "rl": "50.0", "logger": "Carol",
            "date": "2026-01-01", "landform": "alluvial", "comments": "washing completed",
            "max_depth_m": "2.0",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"collar data updated" in resp.data
    assert app.repo.get_pit("PRJ001").easting == 111.0
    assert app.repo.get_pit("PRJ001").logger == "Carol"
