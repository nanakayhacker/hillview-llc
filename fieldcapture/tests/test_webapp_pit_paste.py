"""
Route-level test for /pits/paste -- end to end through Flask's real
test client, using the user's own real PRN134 field log.
"""
import pytest

from webapp.app import create_app

PRN134_RAW = """PRN134
230555E, 699215N, RL = 87
0.0 m -0.8 m
Overburden
0.1m³
Traces of Au particles

0.8m - 1.0m
Brownish sandy gravel with sub-rounded cobbles and pebbles
0.80m³
Relics of Au particles

1.0m - 1.2m
Greenish grey clayey saprolite
0.70m³
Specks of fine gold Au particles """


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield app, c


def test_pit_paste_page_loads(client):
    app, c = client
    resp = c.get("/pits/paste")
    assert resp.status_code == 200
    assert b"Paste a raw field log" in resp.data


def test_pit_paste_creates_a_pit_and_its_intervals(client):
    app, c = client
    resp = c.post(
        "/pits/paste",
        data={
            "prospect": "J87-1", "date": "2026-02-01", "logger": "Field Geo",
            "landform": "alluvial", "comments": "washing completed", "raw_text": PRN134_RAW,
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"3 interval(s) saved" in resp.data  # all 3 -- lithology/zone resolved for every one

    pit = app.repo.get_pit("PRN134")
    assert pit is not None
    assert pit.project == "Puruni 3 Blocks"
    assert pit.easting == 230555.0
    assert pit.northing == 699215.0
    assert pit.rl == 87.0
    assert pit.max_depth_m == 1.2

    intervals = app.repo.get_intervals("PRN134")
    assert len(intervals) == 3
    assert intervals[0].lithology == "TOPSOIL"
    assert intervals[0].zone == "OVERBURDEN"
    assert intervals[0].color == "UNKNOWN"  # could not be inferred from "Overburden" alone
    assert intervals[0].au_weight_g is None  # never set by the parser -- assay stays a separate step
    assert intervals[1].lithology == "GRAVEL"
    assert intervals[1].color == "BR"
    assert intervals[2].lithology == "SAPROLITE"


def test_pit_paste_flags_a_missing_rl(client):
    app, c = client
    raw_no_rl = "PRN116\n230462E, 699472N\n0.0m - 1.0m\nOverburden\n0.1m³\nTraces"
    resp = c.post(
        "/pits/paste",
        data={
            "prospect": "J87-1", "date": "2026-02-01", "logger": "Field Geo",
            "landform": "alluvial", "comments": "washing completed", "raw_text": raw_no_rl,
        },
        follow_redirects=True,
    )
    assert b"RL was not in the pasted text" in resp.data
    assert app.repo.get_pit("PRN116").rl == 0.0


def test_pit_paste_requires_a_valid_prospect(client):
    app, c = client
    resp = c.post(
        "/pits/paste",
        data={"prospect": "", "date": "2026-02-01", "logger": "X", "landform": "alluvial",
              "comments": "washing completed", "raw_text": PRN134_RAW},
        follow_redirects=True,
    )
    assert b"Pick a known Prospect" in resp.data
    assert app.repo.get_pit("PRN134") is None


def test_pit_paste_rejects_unparseable_text(client):
    app, c = client
    resp = c.post(
        "/pits/paste",
        data={"prospect": "J87-1", "date": "2026-02-01", "logger": "X", "landform": "alluvial",
              "comments": "washing completed", "raw_text": "this is not a field log"},
        follow_redirects=True,
    )
    assert b"Could not parse that text" in resp.data
