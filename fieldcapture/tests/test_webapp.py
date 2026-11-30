"""
Smoke tests through Flask's test client -- the Phase-2 verification plan's
"exercise it with the dev server before packaging either platform," done
headlessly. Walks the full workflow through real HTTP routes: pit init ->
interval capture -> assay entry -> automatic intercept -> block -> automatic
resource estimate, with no direct repository calls bypassing the UI.
"""
import pytest

from webapp.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield c


def test_dashboard_loads_empty(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"No pits yet" in resp.data


def test_pit_new_form_lists_seeded_prospects(client):
    resp = client.get("/pits/new")
    assert resp.status_code == 200
    assert b"J87-1" in resp.data
    assert b"AKROFUFU" in resp.data


def test_full_workflow_through_http(client):
    # 1. Initialise a pit.
    resp = client.post(
        "/pits/new",
        data={
            "prospect": "J87-1", "pit_number": "900", "max_depth_m": "1.5", "planned_intervals": "3",
            "easting": "230000", "northing": "696000", "rl": "99", "date": "2026-04-05",
            "logger": "John Owusu Konduah", "landform": "alluvial",
            "comments": "Logging completed and pit rehabed", "pit_type": "", "pit_condition": "",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Interval 1" in resp.data  # redirected straight into interval capture

    # 2. Log three intervals.
    for seq, (to_m, headpan) in enumerate([(0.5, 100), (1.0, 100), (1.5, 100)], start=1):
        resp = client.post(
            f"/pits/PRN900/intervals/new",
            data={
                "to_m": str(to_m), "lithology": "GRAVEL", "color": "BR", "zone": "ORE",
                "description": "", "headpan_count": str(headpan), "significance": "", "size_classes": [],
            },
            follow_redirects=True,
        )
        assert resp.status_code == 200

    resp = client.get("/pits/PRN900")
    assert b"PRN900" in resp.data
    assert b"not yet assayed" in resp.data  # Au Weight still unset

    # 3. No intercepts/block estimate yet -- not fully assayed.
    resp = client.get("/blocks/new")
    client.post("/blocks/new", data={"block_id": "1A", "target_name": "", "area_sqm": "1000", "density_t_m3": "1.5"})
    client.post("/blocks/1A/assign", data={"pit_id": "PRN900"})
    resp = client.get("/blocks/1A")
    assert b"No qualifying significant intercepts yet" in resp.data

    # 4. Assay all three intervals at grade 0.09 (0.1125 g over 1.25 m3 box volume).
    for seq in (1, 2, 3):
        resp = client.post(f"/pits/PRN900/intervals/{seq}/assay", data={"au_weight_g": "0.1125"}, follow_redirects=True)
        assert resp.status_code == 200

    # 5. The whole cascade should now have fired automatically: pit grade,
    # Module 3 intercept, Module 4 block estimate -- no manual trigger
    # anywhere in this test beyond the three assay POSTs above.
    resp = client.get("/pits/PRN900")
    assert b"0.0900" in resp.data  # Pit Washed/Block Grade

    resp = client.get("/blocks/1A")
    assert b"No qualifying significant intercepts yet" not in resp.data
    assert b"0.0900" in resp.data  # block average grade


def test_data_issues_page_renders_the_real_doc(client):
    resp = client.get("/data-issues")
    assert resp.status_code == 200
    assert b"Nil in Gravels" in resp.data


def test_export_generates_and_serves_the_five_workbooks(client):
    resp = client.get("/export")
    assert b"Nothing exported yet" in resp.data

    resp = client.post("/export/generate", follow_redirects=True)
    assert resp.status_code == 200
    assert b"Regenerated 5 workbooks" in resp.data

    resp = client.get("/export")
    assert b"LOGGING_DATA.xlsx" in resp.data
    assert b"3D_DATA_FORMAT.xlsx" in resp.data

    resp = client.get("/export/download/FieldCapture_LOGGING_DATA.xlsx")
    assert resp.status_code == 200
    assert resp.data[:2] == b"PK"  # a real .xlsx (zip) payload, not an error page
