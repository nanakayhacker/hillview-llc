"""
Feature 1b (webapp UI) -- route-level smoke tests through Flask's test
client, same convention tests/test_webapp.py already holds the rest of
the app to: pit init -> interval capture -> assay entry (Au + a
secondary analyte) -> automatic secondary intercept -> block -> metal-
equivalent config -> automatic AuEq, with no direct repository call
bypassing the UI.
"""
import pytest

from webapp.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield c


def _make_pit_with_three_intervals(client, pit_id="PRN900"):
    client.post(
        "/pits/new",
        data={
            "prospect": "J87-1", "pit_number": pit_id[3:], "max_depth_m": "1.5", "planned_intervals": "3",
            "easting": "230000", "northing": "696000", "rl": "99", "date": "2026-04-05",
            "logger": "John Owusu Konduah", "landform": "alluvial",
            "comments": "Logging completed and pit rehabed", "pit_type": "", "pit_condition": "",
        },
        follow_redirects=True,
    )
    for seq, (to_m, headpan) in enumerate([(0.5, 100), (1.0, 100), (1.5, 100)], start=1):
        client.post(
            f"/pits/{pit_id}/intervals/new",
            data={
                "to_m": str(to_m), "lithology": "GRAVEL", "color": "BR", "zone": "ORE",
                "description": "", "headpan_count": str(headpan), "significance": "", "size_classes": [],
            },
            follow_redirects=True,
        )


def test_assay_entry_shows_new_analyte_fields_when_none_logged_yet(client):
    _make_pit_with_three_intervals(client)
    resp = client.get("/pits/PRN900/assay")
    assert resp.status_code == 200
    assert b"No secondary analytes logged for this project yet" in resp.data
    assert b"new_analyte_name" in resp.data


def test_assay_save_with_a_new_secondary_analyte_triggers_the_cascade(client):
    _make_pit_with_three_intervals(client)
    client.post(
        "/blocks/new", data={"block_id": "1A", "target_name": "", "area_sqm": "1000", "density_t_m3": "1.5"}
    )
    client.post("/blocks/1A/assign", data={"pit_id": "PRN900"})

    # Assay interval 1 with both Au and a brand-new secondary analyte (Ag).
    resp = client.post(
        "/pits/PRN900/intervals/1/assay",
        data={"au_weight_g": "0.1125", "new_analyte_name": "Ag", "new_analyte_weight_g": "5.0"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    for seq in (2, 3):
        client.post(f"/pits/PRN900/intervals/{seq}/assay", data={"au_weight_g": "0.1125"}, follow_redirects=True)

    # Now that Ag is a known project analyte, the assay page offers it as
    # its own column on every row, not just a "new analyte" free-text pair.
    resp = client.get("/pits/PRN900/assay")
    assert b"secondary__Ag" in resp.data

    # The block's own estimate shows the Ag grade, with no AuEq yet
    # (no factors configured for this project).
    resp = client.get("/blocks/1A")
    assert b"Ag Grade" in resp.data
    assert b"AuEq Grade" not in resp.data


def test_metal_equivalent_settings_page_adds_and_removes_a_factor(client):
    _make_pit_with_three_intervals(client)
    client.post(
        "/blocks/new", data={"block_id": "1A", "target_name": "", "area_sqm": "1000", "density_t_m3": "1.5"}
    )
    client.post("/blocks/1A/assign", data={"pit_id": "PRN900"})
    client.post(
        "/pits/PRN900/intervals/1/assay",
        data={"au_weight_g": "0.1125", "new_analyte_name": "Ag", "new_analyte_weight_g": "5.0"},
        follow_redirects=True,
    )
    for seq in (2, 3):
        client.post(f"/pits/PRN900/intervals/{seq}/assay", data={"au_weight_g": "0.1125"}, follow_redirects=True)

    resp = client.get("/projects/Puruni 3 Blocks/metal-equivalents")
    assert resp.status_code == 200
    assert b"No metal-equivalent factors configured yet" in resp.data

    resp = client.post(
        "/projects/Puruni 3 Blocks/metal-equivalents",
        data={"action": "set", "analyte": "Ag", "price_ratio_to_au": "0.02", "recovery_ratio_to_au": "0.9"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"AuEq recomputed across the project" in resp.data

    resp = client.get("/blocks/1A")
    assert b"AuEq Grade" in resp.data

    resp = client.post(
        "/projects/Puruni 3 Blocks/metal-equivalents",
        data={"action": "delete", "analyte": "Ag"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    resp = client.get("/blocks/1A")
    assert b"AuEq Grade" not in resp.data


def test_metal_equivalent_settings_page_404s_for_an_unknown_project(client):
    resp = client.get("/projects/Nonexistent/metal-equivalents", follow_redirects=True)
    assert b"No such project" in resp.data
