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


def test_drillhole_3d_page_caps_the_default_render_instead_of_plotting_every_pit_at_once(client):
    """Real bug, reported directly: landing on this page with no
    explicit pit choice used to render EVERY pit in the project at
    once -- for a real project with 137 real pits, hundreds of 3D
    WebGL traces, heavy enough to freeze the whole tab (including its
    own nav bar), leaving no safe way to click back out. Confirmed
    fixed here with a project big enough to actually trigger the old
    unbounded default (DRILLHOLE_3D_DEFAULT_PIT_LIMIT + 5 pits)."""
    from webapp.app import DRILLHOLE_3D_DEFAULT_PIT_LIMIT

    app, c = client
    app.repo.add_project("Big Project", "BP")
    app.repo.add_prospect("BP Prospect", "Big Project")
    n = DRILLHOLE_3D_DEFAULT_PIT_LIMIT + 5
    for i in range(n):
        pit_id = f"BP{i:03d}"
        app.repo.create_pit(PitHeader(
            pit_id=pit_id, project="Big Project", prospect="BP Prospect", max_depth_m=1.0, planned_intervals=1,
            easting=100.0 + i, northing=200.0, rl=50.0, logger="T", date=dt.date(2026, 1, 1),
            landform="alluvial", comments="washing completed",
        ))
        app.repo.save_interval(IntervalInput(
            pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE",
            headpan_count=80, au_weight_g=0.1,
        ))

    resp = c.get("/drillhole-3d?project=Big Project")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert "showing the first" in text
    assert f"{n} pits" in text
    # Every pit's own checkbox always renders (so a geologist can pick beyond the
    # default), but only the capped subset should come back pre-CHECKED.
    import re

    checked_count = len(re.findall(r'value="BP\d+" checked', text))
    assert checked_count == DRILLHOLE_3D_DEFAULT_PIT_LIMIT

    # explicitly selecting a pit outside the default window still works -- the cap
    # only governs the *default*, it never blocks a geologist's own explicit choice.
    last_pit = f"BP{n - 1:03d}"
    resp2 = c.get(f"/drillhole-3d?project=Big Project&pit={last_pit}")
    assert resp2.status_code == 200
    assert last_pit in resp2.get_data(as_text=True)
    assert "showing the first" not in resp2.get_data(as_text=True)
