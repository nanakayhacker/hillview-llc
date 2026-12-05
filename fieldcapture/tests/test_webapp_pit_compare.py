"""
Feature 10 (webapp UI) -- route-level tests for /pits/compare through
Flask's real test client.
"""
import pytest

from webapp.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield c


def _make_pit_with_one_interval(client, pit_id, au_weight_g="0.1"):
    client.post(
        "/pits/new",
        data={
            "prospect": "J87-1", "pit_number": pit_id[3:], "max_depth_m": "0.5", "planned_intervals": "1",
            "easting": "230000", "northing": "696000", "rl": "99", "date": "2026-04-05",
            "logger": "John Owusu Konduah", "landform": "alluvial",
            "comments": "washing completed", "pit_type": "", "pit_condition": "",
        },
        follow_redirects=True,
    )
    client.post(
        f"/pits/{pit_id}/intervals/new",
        data={
            "to_m": "0.5", "lithology": "GRAVEL", "color": "BR", "zone": "ORE",
            "description": "", "headpan_count": "100", "significance": "", "size_classes": [],
        },
        follow_redirects=True,
    )
    client.post(f"/pits/{pit_id}/intervals/1/assay", data={"au_weight_g": au_weight_g}, follow_redirects=True)


def test_pit_compare_page_with_nothing_selected_shows_the_picker(client):
    _make_pit_with_one_interval(client, "PRN900")
    resp = client.get("/pits/compare?project=Puruni 3 Blocks")
    assert resp.status_code == 200
    assert b"PRN900" in resp.data
    assert b"pit-compare-chart" not in resp.data


def test_pit_compare_page_with_one_pit_asks_for_at_least_two(client):
    _make_pit_with_one_interval(client, "PRN900")
    resp = client.get("/pits/compare?project=Puruni 3 Blocks&pit=PRN900")
    assert resp.status_code == 200
    assert b"Pick at least two pits" in resp.data


def test_pit_compare_page_with_two_real_pits_renders_the_chart_and_both_tables(client):
    _make_pit_with_one_interval(client, "PRN900", au_weight_g="0.1")
    _make_pit_with_one_interval(client, "PRN901", au_weight_g="0.5")
    resp = client.get("/pits/compare?project=Puruni 3 Blocks&pit=PRN900&pit=PRN901")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert "pit-compare-chart" in text
    assert "PRN900" in text and "PRN901" in text


def test_pit_compare_page_ignores_a_pit_id_not_in_this_project(client):
    _make_pit_with_one_interval(client, "PRN900")
    resp = client.get("/pits/compare?project=Puruni 3 Blocks&pit=PRN900&pit=NOSUCHPIT")
    assert resp.status_code == 200
    assert b"Pick at least two pits" in resp.data  # NOSUCHPIT silently doesn't count
