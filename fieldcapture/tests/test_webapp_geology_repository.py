"""
Route-level tests for the geological repository module
(/geology-repository, upload, delete, and its .geojson endpoint).
"""
import datetime as dt
import io
import json
import zipfile

import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import Polygon  # noqa: E402

from core.models import PitHeader
from webapp.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield app, c


def _zipped_shapefile(tmp_path, name, geometry, epsg=32621):
    build_dir = tmp_path / f"build_{name}"
    build_dir.mkdir()
    gpd.GeoDataFrame({"n": [name]}, geometry=[geometry], crs=f"EPSG:{epsg}").to_file(build_dir / f"{name}.shp")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for f in build_dir.iterdir():
            zf.write(f, f.name)
    buf.seek(0)
    return buf


def test_geology_repository_page_with_no_countries_yet(client):
    app, c = client
    # :memory: auto-seeds the two real projects (Guyana, Ghana) -- clear
    # them to exercise the genuinely-empty case.
    for row in app.repo.list_projects():
        app.repo.delete_project(row["name"])
    resp = c.get("/geology-repository")
    assert resp.status_code == 200
    assert b"No projects with a country set yet" in resp.data


def test_full_geology_repository_workflow(client, tmp_path):
    app, c = client
    app.repo.add_project("Hopeful Hill", "HH", country="Guyana")
    app.repo.add_prospect("HH Prospect", "Hopeful Hill")
    app.repo.set_project_epsg_code("Hopeful Hill", 32621)
    app.repo.create_pit(PitHeader(
        pit_id="HH001", project="Hopeful Hill", prospect="HH Prospect", max_depth_m=1.0, planned_intervals=1,
        easting=230279, northing=696988, rl=99, logger="T", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))

    # :memory: also seeds "Puruni 3 Blocks" under Guyana already, so
    # Guyana is not the only country -- select it explicitly rather than
    # relying on whichever one sorts first.
    resp = c.get("/geology-repository?country=Guyana")
    assert resp.status_code == 200
    assert b"Guyana" in resp.data
    assert b"Hopeful Hill" in resp.data

    geology_poly = Polygon([(220000, 690000), (240000, 690000), (240000, 705000), (220000, 705000)])
    zip_buf = _zipped_shapefile(tmp_path, "country_geology", geology_poly)
    resp = c.post(
        "/geology-repository/upload",
        data={"country": "Guyana", "file": (zip_buf, "geology.zip")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"base geology layer" in resp.data
    layers = app.repo.list_country_geology_layers("Guyana")
    assert len(layers) == 1

    resp = c.get("/geology-repository/Guyana.geojson?project=Hopeful Hill")
    assert resp.status_code == 200
    geojson = json.loads(resp.data)
    roles = {f["properties"]["role"] for f in geojson["features"]}
    assert "base_geology" in roles
    assert "pit" in roles
    pit_feature = next(f for f in geojson["features"] if f["properties"]["role"] == "pit")
    assert pit_feature["properties"]["pit_id"] == "HH001"
    lon, lat = pit_feature["geometry"]["coordinates"]
    assert -60 < lon < -59 and 6 < lat < 7  # the real pit's own real location, Guyana

    resp = c.post(
        f"/geology-repository/{layers[0].id}/delete", data={"country": "Guyana"}, follow_redirects=True,
    )
    assert b"Layer removed" in resp.data
    assert app.repo.list_country_geology_layers("Guyana") == []


def test_geology_repository_geojson_with_no_project_selected_still_returns_base_layer(client, tmp_path):
    app, c = client
    app.repo.add_project("Hopeful Hill", "HH", country="Guyana")
    geology_poly = Polygon([(220000, 690000), (240000, 690000), (240000, 705000), (220000, 705000)])
    zip_buf = _zipped_shapefile(tmp_path, "country_geology", geology_poly)
    c.post(
        "/geology-repository/upload",
        data={"country": "Guyana", "file": (zip_buf, "geology.zip")},
        content_type="multipart/form-data",
    )
    resp = c.get("/geology-repository/Guyana.geojson")
    assert resp.status_code == 200
    geojson = json.loads(resp.data)
    assert len(geojson["features"]) == 1
    assert geojson["features"][0]["properties"]["role"] == "base_geology"
