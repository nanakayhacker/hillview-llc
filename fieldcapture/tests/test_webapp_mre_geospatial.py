"""
Module 4B webapp wiring -- real HTTP workflow through Flask's test
client: upload a boundary polygon, create a target, run the estimation,
then fetch its map and all three report formats, the same real-request
standard tests/test_webapp_gis.py already holds Module 6 to.
"""
import datetime as dt
import io
import zipfile

import pytest

gpd = pytest.importorskip("geopandas")
pytest.importorskip("docx")
pytest.importorskip("reportlab")
from shapely.geometry import Polygon  # noqa: E402

from core.models import IntervalInput, PitHeader
from webapp.app import create_app

EPSG = 32621
BOUNDARY = Polygon([(500000, 6000000), (500100, 6000000), (500100, 6000100), (500000, 6000100)])


@pytest.fixture
def app_and_client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield app, c


def _zipped_shapefile(tmp_path, name, geometry, epsg=EPSG):
    build_dir = tmp_path / f"build_{name}"
    build_dir.mkdir()
    gpd.GeoDataFrame({"n": [name]}, geometry=[geometry], crs=f"EPSG:{epsg}").to_file(build_dir / f"{name}.shp")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for f in build_dir.iterdir():
            zf.write(f, f.name)
    buf.seek(0)
    return buf


def _seed_pits_and_crs(app):
    app.repo.add_project("Puruni 3 Blocks", "PRN")
    app.repo.set_project_epsg_code("Puruni 3 Blocks", EPSG)
    app.repo.add_prospect("J87-1", "Puruni 3 Blocks")
    for i in range(1, 16):
        pit_id = f"PRN{i:03d}"
        app.repo.create_pit(PitHeader(
            pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=2.0, planned_intervals=2,
            easting=500010 + (i % 5) * 20, northing=6000010 + (i // 5) * 20, rl=100.0, logger="Test",
            date=dt.date(2026, 1, 1), landform="alluvial", comments="washing completed",
        ))
        app.repo.save_interval(IntervalInput(pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology="TOPSOIL",
                                              color="BR", zone="OVERBURDEN", headpan_count=80, au_weight_g=0.0))
        app.repo.save_interval(IntervalInput(pit_id=pit_id, seq=2, from_m=1, to_m=2, lithology="GRAVEL",
                                              color="YE", zone="ORE", headpan_count=80, au_weight_g=0.5))


def test_full_geospatial_mre_workflow_through_http(app_and_client, tmp_path):
    app, client = app_and_client
    _seed_pits_and_crs(app)

    zip_buf = _zipped_shapefile(tmp_path, "target_boundary", BOUNDARY)
    resp = client.post(
        "/gis/upload",
        data={"project": "Puruni 3 Blocks", "purpose": "block", "file": (zip_buf, "target_boundary.zip")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 302
    layer = app.repo.list_gis_layers("Puruni 3 Blocks", purpose="block")[0]

    resp = client.get("/mre-targets/new?project=Puruni 3 Blocks")
    assert resp.status_code == 200
    assert b"target_boundary" in resp.data

    resp = client.post("/mre-targets/new", data={
        "project": "Puruni 3 Blocks", "target_id": "TGT1", "boundary_layer_id": str(layer.id),
        "dilution_pct": "10", "specific_gravity": "1.35",
    })
    assert resp.status_code == 302
    assert app.repo.get_mre_target("TGT1") is not None

    resp = client.get("/mre-targets/TGT1")
    assert resp.status_code == 200
    assert b"Not yet estimated" in resp.data

    resp = client.post("/mre-targets/TGT1/estimate")
    assert resp.status_code == 302
    target = app.repo.get_mre_target("TGT1")
    assert target.estimated_at is not None
    blocks = app.repo.get_mre_target_blocks("TGT1")
    assert len(blocks) > 0

    resp = client.get("/mre-targets/TGT1")
    assert resp.status_code == 200
    assert b"Measured" in resp.data or b"Indicated" in resp.data or b"Inferred" in resp.data

    resp = client.get("/mre-targets/TGT1/map.jpg")
    assert resp.status_code == 200
    assert resp.data[:2] == b"\xff\xd8"  # JPEG magic bytes

    resp = client.get("/mre-targets/TGT1/report.xlsx")
    assert resp.status_code == 200
    resp = client.get("/mre-targets/TGT1/report.docx")
    assert resp.status_code == 200
    resp = client.get("/mre-targets/TGT1/report.pdf")
    assert resp.status_code == 200
    assert resp.data[:5] == b"%PDF-"


def test_mre_target_new_shows_prompt_when_no_boundary_layer_uploaded(app_and_client):
    app, client = app_and_client
    app.repo.add_project("Puruni 3 Blocks", "PRN")
    resp = client.get("/mre-targets/new?project=Puruni 3 Blocks")
    assert resp.status_code == 200
    assert b"no uploaded boundary polygon yet" in resp.data
