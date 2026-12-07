"""The GIS 2D/3D viewer: terrain from contours, geology drape, streams and pits, and the clean-up of the static maps
(contours, streams and categorical line layers that used to crash or swamp the pit-grade map)."""
import io
import zipfile

import pytest

gpd = pytest.importorskip("geopandas")
import numpy as np  # noqa: E402
from shapely.geometry import LineString, Polygon  # noqa: E402

from tests.test_webapp_gis import _seed_real_pit
from webapp.app import create_app

P = "Puruni 3 Blocks"


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield app, c


def _zip(tmp_path, name, gdf):
    d = tmp_path / f"b_{name}"
    d.mkdir()
    gdf.to_file(d / f"{name}.shp")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for f in d.iterdir():
            zf.write(f, f.name)
    buf.seek(0)
    return buf


def _upload(c, tmp_path, name, purpose, gdf):
    r = c.post("/gis/upload", data={"project": P, "purpose": purpose, "file": (_zip(tmp_path, name, gdf), f"{name}.zip")},
               content_type="multipart/form-data")
    assert r.status_code == 302


def _layers(tmp_path, c):
    x0, y0 = 230279, 696988
    # a hill: concentric square contours every 1 m (dense, like the real survey)
    rows = []
    for elev in range(90, 131):
        r = (131 - elev) * 4.0  # fits inside the frame drawn around a single pit
        rows.append({"ELEV": float(elev), "geometry": LineString([(x0 - r, y0 - r), (x0 + r, y0 - r), (x0 + r, y0 + r),
                                                                    (x0 - r, y0 + r), (x0 - r, y0 - r)])})
    _upload(c, tmp_path, "Contour", "other", gpd.GeoDataFrame(rows, crs="EPSG:32621"))
    geo = gpd.GeoDataFrame({"Lithology": ["Granite", "Greenstone"], "Geo_id": [1, 2]}, geometry=[
        Polygon([(x0 - 1200, y0 - 1200), (x0, y0 - 1200), (x0, y0 + 1200), (x0 - 1200, y0 + 1200)]),
        Polygon([(x0, y0 - 1200), (x0 + 1200, y0 - 1200), (x0 + 1200, y0 + 1200), (x0, y0 + 1200)])], crs="EPSG:32621")
    _upload(c, tmp_path, "Geology", "geology", geo)
    streams = gpd.GeoDataFrame({"Strm_val": [1, 2, 3]}, geometry=[
        LineString([(x0 - 900, y0 - 900), (x0 - 300, y0 - 200)]), LineString([(x0 - 300, y0 - 200), (x0 + 100, y0 + 50)]),
        LineString([(x0 + 100, y0 + 50), (x0 + 900, y0 + 800)])], crs="EPSG:32621")
    _upload(c, tmp_path, "Stream", "other", streams)


def test_scene_builds_terrain_geology_streams_and_pits(client, tmp_path):
    app, c = client
    _seed_real_pit(app)
    assert c.post("/gis/epsg", data={"project": P, "epsg_code": "32621"}).status_code == 302
    _layers(tmp_path, c)

    assert c.get(f"/gis/viewer?project={P}").status_code == 200
    r = c.get(f"/gis/scene.json?project={P}")
    assert r.status_code == 200, r.get_json()
    s = r.get_json()
    t = s["terrain"]
    assert t and "contours" in t["source"]
    z = np.array(t["z"], float)
    assert z.shape == (len(t["y"]), len(t["x"]))
    assert 89 <= np.nanmin(z) and np.nanmax(z) <= 131 and np.nanmax(z) - np.nanmin(z) > 10
    # the hill top is at the pit, in the middle
    iy, ix = np.unravel_index(np.nanargmax(z), z.shape)
    assert abs(t["x"][ix] - 230279) < 150 and abs(t["y"][iy] - 696988) < 150
    g = s["geology"]
    assert {c_["label"] for c_ in g["classes"]} == {"Granite", "Greenstone"}
    grid = np.array(g["grid"])
    assert grid.shape == z.shape
    # Granite is the west half, Greenstone the east half -- the drape is not flipped or mirrored
    west, east = grid[:, 2], grid[:, -3]
    labels = [c_["label"] for c_ in g["classes"]]
    assert labels[int(np.median(west[west >= 0]))] == "Granite"
    assert labels[int(np.median(east[east >= 0]))] == "Greenstone"
    assert any(l["purpose"] == "streams" for l in s["lines"])  # recognised by name although uploaded as "other"
    assert s["contours"]["interval"] >= 1 and s["contours"]["index_step"] == 5 * s["contours"]["interval"]
    assert s["pits"]["id"] == ["PRN001"] and s["pits"]["grade"][0] is not None
    assert 90 <= s["pits"]["z"][0] <= 131


def test_scene_without_crs_is_a_clean_error(client):
    app, c = client
    _seed_real_pit(app)
    r = c.get(f"/gis/scene.json?project={P}")
    assert r.status_code == 400 and "coordinate reference system" in r.get_json()["error"]


def test_pit_grade_map_with_contours_streams_and_geology(client, tmp_path):
    """Contour and stream line layers used to crash this map (IndexError in matplotlib's legend)."""
    app, c = client
    _seed_real_pit(app)
    c.post("/gis/epsg", data={"project": P, "epsg_code": "32621"})
    _layers(tmp_path, c)
    r = c.post("/gis/generate/pit-grade-map", data={"project": P}, follow_redirects=True)
    assert r.status_code == 200
    maps = list((app.layers_dir / P / "maps").glob("*.png"))
    assert maps and maps[0].stat().st_size > 20000
