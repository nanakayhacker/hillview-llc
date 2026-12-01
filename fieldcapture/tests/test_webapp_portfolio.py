"""
Route-level tests for the tenement portfolio module (/portfolio,
/portfolio/<company>.geojson).
"""
import json

import pytest

from webapp.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield app, c


def test_portfolio_page_with_no_companies(client):
    app, c = client
    resp = c.get("/portfolio")
    assert resp.status_code == 200
    assert b"No companies yet" in resp.data


def test_portfolio_page_lists_a_companys_projects_by_country_and_stage(client):
    app, c = client
    c.post("/companies/new", data={"name": "Acme Mining"})
    c.post(
        "/projects/new",
        data={
            "name": "Hopeful Hill", "pit_prefix": "HH1", "country": "Guyana",
            "company": "Acme Mining", "tenement_stage": "prospecting", "redirect_to": "projects_page",
        },
    )
    resp = c.get("/portfolio?company=Acme Mining")
    assert resp.status_code == 200
    assert b"Hopeful Hill" in resp.data
    assert b"Guyana" in resp.data
    assert b"Prospecting" in resp.data


def test_portfolio_geojson_degrades_gracefully_with_no_boundary_uploaded(client):
    app, c = client
    c.post("/companies/new", data={"name": "Acme Mining"})
    c.post(
        "/projects/new",
        data={
            "name": "Hopeful Hill", "pit_prefix": "HH1", "country": "Guyana",
            "company": "Acme Mining", "tenement_stage": "prospecting", "redirect_to": "projects_page",
        },
    )
    resp = c.get("/portfolio/Acme Mining.geojson")
    assert resp.status_code == 200
    assert json.loads(resp.data) == {"type": "FeatureCollection", "features": []}


def test_portfolio_geojson_includes_an_uploaded_boundary_colored_by_stage(client, tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon
    import io
    import zipfile

    app, c = client
    c.post("/companies/new", data={"name": "Acme Mining"})
    c.post(
        "/projects/new",
        data={
            "name": "Hopeful Hill", "pit_prefix": "HH1", "country": "Guyana",
            "company": "Acme Mining", "tenement_stage": "mine_development", "redirect_to": "projects_page",
        },
    )

    build_dir = tmp_path / "build_boundary"
    build_dir.mkdir()
    poly = Polygon([(229200, 699500), (231700, 700100), (232100, 697600), (229000, 696900)])
    gpd.GeoDataFrame({"n": ["b"]}, geometry=[poly], crs="EPSG:32621").to_file(build_dir / "boundary.shp")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for f in build_dir.iterdir():
            zf.write(f, f.name)
    buf.seek(0)
    c.post(
        "/gis/upload",
        data={"project": "Hopeful Hill", "purpose": "boundary", "file": (buf, "boundary.zip")},
        content_type="multipart/form-data",
    )

    resp = c.get("/portfolio/Acme Mining.geojson")
    geojson = json.loads(resp.data)
    assert len(geojson["features"]) == 1
    props = geojson["features"][0]["properties"]
    assert props["project"] == "Hopeful Hill"
    assert props["tenement_stage"] == "mine_development"
    assert props["color"] == "#FB923C"
