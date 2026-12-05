"""
Feature 7 (webapp UI) -- route-level smoke tests for the Data Health
page through Flask's test client.
"""
import pytest

from webapp.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield c


def _make_pit_with_one_interval(client, pit_id="PRN900", au_weight_g="0.1"):
    client.post(
        "/pits/new",
        data={
            "prospect": "J87-1", "pit_number": pit_id[3:], "max_depth_m": "0.5", "planned_intervals": "1",
            "easting": "230000", "northing": "696000", "rl": "99", "date": "2026-04-05",
            "logger": "John Owusu Konduah", "landform": "alluvial",
            "comments": "Logging completed and pit rehabed", "pit_type": "", "pit_condition": "",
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


def test_data_health_page_shows_no_issues_for_a_clean_project(client):
    _make_pit_with_one_interval(client)
    resp = client.get("/projects/Puruni 3 Blocks/data-health")
    assert resp.status_code == 200
    assert b"No issues found" in resp.data


def test_data_health_page_flags_a_pit_awaiting_assay(client):
    _make_pit_with_one_interval(client, au_weight_g="")
    resp = client.get("/projects/Puruni 3 Blocks/data-health")
    assert resp.status_code == 200
    assert b"awaiting an assay" in resp.data or b"status_mismatch" in resp.data


def test_data_health_page_404s_for_an_unknown_project(client):
    resp = client.get("/projects/Nonexistent/data-health", follow_redirects=True)
    assert b"No such project" in resp.data
