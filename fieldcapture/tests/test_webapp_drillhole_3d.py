import datetime as dt

import pytest

from core.models import IntervalInput, PitHeader
from webapp.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield app, c


def _seed(app):
    app.repo.add_company("Acme Mining")
    app.repo.add_project("Hopeful Hill", "HH", company="Acme Mining", country="Guyana")
    app.repo.add_prospect("HH Prospect", "Hopeful Hill")
    app.repo.create_pit(PitHeader(
        pit_id="HH001", project="Hopeful Hill", prospect="HH Prospect", max_depth_m=1.0, planned_intervals=1,
        easting=100.0, northing=200.0, rl=50.0, logger="T", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))
    app.repo.save_interval(IntervalInput(
        pit_id="HH001", seq=1, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE",
        headpan_count=80, au_weight_g=0.1,
    ))


def test_drillhole_3d_page_with_no_data(client):
    app, c = client
    resp = c.get("/drillhole-3d")
    assert resp.status_code == 200
    assert b"No pits to plot yet" in resp.data


def test_drillhole_3d_page_renders_a_chart_for_a_seeded_pit(client):
    app, c = client
    _seed(app)
    resp = c.get("/drillhole-3d?company=Acme Mining&project=Hopeful Hill")
    assert resp.status_code == 200
    assert b"HH001" in resp.data
    assert b"drillhole-3d-chart" in resp.data


def test_drillhole_3d_page_filters_by_selected_pits(client):
    app, c = client
    _seed(app)
    app.repo.create_pit(PitHeader(
        pit_id="HH002", project="Hopeful Hill", prospect="HH Prospect", max_depth_m=1.0, planned_intervals=1,
        easting=110.0, northing=210.0, rl=50.0, logger="T", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))
    resp = c.get("/drillhole-3d?company=Acme Mining&project=Hopeful Hill&pit=HH001")
    assert resp.status_code == 200
    assert b"HH001" in resp.data
