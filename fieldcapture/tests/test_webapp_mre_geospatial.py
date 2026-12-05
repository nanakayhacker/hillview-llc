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


def test_mre_target_report_always_regenerates_the_map_image_never_a_stale_one(app_and_client, tmp_path, monkeypatch):
    """Real bug: the report route used to reuse whatever map.jpg already
    sat on disk from an earlier run (`if not map_path.exists(): ...`),
    so a target re-estimated after its first report kept embedding the
    FIRST run's own stale map in every later PDF/DOCX -- out of step
    with that same report's own current block table. The standalone
    /map.jpg route never had this bug (it always regenerates); this
    confirms the report route now matches it exactly."""
    import webapp.app as app_module

    app, client = app_and_client
    _seed_pits_and_crs(app)
    zip_buf = _zipped_shapefile(tmp_path, "target_boundary", BOUNDARY)
    client.post(
        "/gis/upload",
        data={"project": "Puruni 3 Blocks", "purpose": "block", "file": (zip_buf, "target_boundary.zip")},
        content_type="multipart/form-data",
    )
    layer = app.repo.list_gis_layers("Puruni 3 Blocks", purpose="block")[0]
    client.post("/mre-targets/new", data={
        "project": "Puruni 3 Blocks", "target_id": "TGT1", "boundary_layer_id": str(layer.id),
        "dilution_pct": "10", "specific_gravity": "1.35",
    })
    client.post("/mre-targets/TGT1/estimate")

    calls = []
    real_generate = app_module.generate_target_resource_map

    def counting_generate(*args, **kwargs):
        calls.append(1)
        return real_generate(*args, **kwargs)

    monkeypatch.setattr(app_module, "generate_target_resource_map", counting_generate)

    resp = client.get("/mre-targets/TGT1/report.pdf")
    assert resp.status_code == 200
    assert len(calls) == 1

    # A second report request -- with the map.jpg from the first request
    # still sitting on disk -- must regenerate again, not reuse it.
    resp = client.get("/mre-targets/TGT1/report.docx")
    assert resp.status_code == 200
    assert len(calls) == 2

    resp = client.get("/mre-targets/TGT1/report.pdf")
    assert resp.status_code == 200
    assert len(calls) == 3


def test_mre_target_new_shows_prompt_when_no_boundary_layer_uploaded(app_and_client):
    app, client = app_and_client
    app.repo.add_project("Puruni 3 Blocks", "PRN")
    resp = client.get("/mre-targets/new?project=Puruni 3 Blocks")
    assert resp.status_code == 200
    assert b"no uploaded boundary polygon yet" in resp.data


def _create_target_and_boundary(app, client, tmp_path, **extra_form):
    _seed_pits_and_crs(app)
    zip_buf = _zipped_shapefile(tmp_path, "target_boundary", BOUNDARY)
    client.post(
        "/gis/upload",
        data={"project": "Puruni 3 Blocks", "purpose": "block", "file": (zip_buf, "target_boundary.zip")},
        content_type="multipart/form-data",
    )
    layer = app.repo.list_gis_layers("Puruni 3 Blocks", purpose="block")[0]
    form = {
        "project": "Puruni 3 Blocks", "target_id": "TGT1", "boundary_layer_id": str(layer.id),
        "dilution_pct": "10", "specific_gravity": "1.35",
    }
    form.update(extra_form)
    client.post("/mre-targets/new", data=form)
    return layer


def test_mre_target_new_accepts_editable_estimation_parameters(app_and_client, tmp_path):
    app, client = app_and_client
    _create_target_and_boundary(
        app, client, tmp_path,
        variogram_model_choice="exponential", block_size_m="50", max_search_radius_m="25",
        ga_population_size="20", ga_generations="30",
    )
    target = app.repo.get_mre_target("TGT1")
    assert target is not None
    assert target.variogram_model_choice == "exponential"
    assert target.block_size_m == 50.0
    assert target.ga_population_size == 20
    assert target.ga_generations == 30


def test_mre_target_params_edit_changes_the_next_estimation_and_clears_a_stale_block_model(app_and_client, tmp_path):
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)

    resp = client.post("/mre-targets/TGT1/estimate")
    assert resp.status_code == 302
    target = app.repo.get_mre_target("TGT1")
    assert target.estimated_at is not None
    assert target.variogram_model_choice == "spherical"

    # editing parameters after a run must clear the now-stale block model.
    resp = client.post("/mre-targets/TGT1/params", data={
        "dilution_pct": "10", "specific_gravity": "1.35", "variogram_model_choice": "exponential",
        "block_size_m": "50", "max_search_radius_m": "25", "ga_population_size": "40", "ga_generations": "60",
    }, follow_redirects=True)
    assert resp.status_code == 200
    assert b"previous block model was cleared" in resp.data

    target = app.repo.get_mre_target("TGT1")
    assert target.variogram_model_choice == "exponential"
    assert target.block_size_m == 50.0
    assert target.estimated_at is None
    assert app.repo.get_mre_target_blocks("TGT1") == []

    # re-running now actually uses the newly-edited parameters.
    resp = client.post("/mre-targets/TGT1/estimate")
    assert resp.status_code == 302
    target = app.repo.get_mre_target("TGT1")
    assert target.estimated_at is not None
    assert target.variogram_model == "exponential"
    assert len(app.repo.get_mre_target_blocks("TGT1")) <= 4  # 100m boundary / 50m blocks


def test_mre_target_params_rejects_an_out_of_range_value_without_changing_anything(app_and_client, tmp_path):
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)

    resp = client.post("/mre-targets/TGT1/params", data={
        "dilution_pct": "50", "specific_gravity": "1.35", "variogram_model_choice": "spherical",
        "block_size_m": "20", "max_search_radius_m": "25", "ga_population_size": "40", "ga_generations": "60",
    }, follow_redirects=True)
    assert resp.status_code == 200
    assert b"Could not update parameters" in resp.data
    target = app.repo.get_mre_target("TGT1")
    assert target.dilution_pct == 10.0  # unchanged


def test_mre_target_blocks_shapefile_download_returns_a_real_attachment_zip(app_and_client, tmp_path):
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)
    client.post("/mre-targets/TGT1/estimate")

    resp = client.get("/mre-targets/TGT1/blocks.zip")
    assert resp.status_code == 200
    assert "attachment" in resp.headers.get("Content-Disposition", "")

    import zipfile
    import io

    with zipfile.ZipFile(io.BytesIO(resp.data)) as zf:
        assert any(n.endswith(".shp") for n in zf.namelist())


def test_mre_target_blocks_shapefile_download_before_estimation_flashes_an_error(app_and_client, tmp_path):
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)

    resp = client.get("/mre-targets/TGT1/blocks.zip", follow_redirects=True)
    assert resp.status_code == 200
    assert b"has not been estimated yet" in resp.data


# ----------------------------------------------------------------------
# The real 3D block-model "buildup" view -- the actual gap the user
# reported: until now a geologist could only see a flat 2D block map or
# a 3D wireframe with no blocks in it. These are an end-to-end real-HTTP
# check of that new /mre-targets/<id>/block-model-3d route, the same
# standard the rest of this file already holds Module 4B's webapp
# wiring to.
# ----------------------------------------------------------------------


def test_mre_target_detail_page_links_to_the_3d_block_model_view(app_and_client, tmp_path):
    """The link lives in the same already-estimated "Reports" section
    as the map/report/shapefile links right next to it -- there is
    nothing real to show in a 3D block-model view before a target has
    any blocks, same as those."""
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)
    client.post("/mre-targets/TGT1/estimate")
    resp = client.get("/mre-targets/TGT1")
    assert resp.status_code == 200
    assert b'href="/mre-targets/TGT1/block-model-3d"' in resp.data


def test_mre_target_block_model_3d_before_estimation_redirects_with_an_error(app_and_client, tmp_path):
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)
    resp = client.get("/mre-targets/TGT1/block-model-3d", follow_redirects=True)
    assert resp.status_code == 200
    assert b"has not been estimated yet" in resp.data


def test_mre_target_block_model_3d_renders_a_real_chart_after_estimation(app_and_client, tmp_path):
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)
    resp = client.post("/mre-targets/TGT1/estimate")
    assert resp.status_code == 302

    resp = client.get("/mre-targets/TGT1/block-model-3d")
    assert resp.status_code == 200
    assert b"block-model-3d-chart" in resp.data
    assert b"No blocks yet" not in resp.data


def test_mre_target_block_model_3d_supports_the_classification_color_mode(app_and_client, tmp_path):
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)
    client.post("/mre-targets/TGT1/estimate")

    resp = client.get("/mre-targets/TGT1/block-model-3d?color_by=classification")
    assert resp.status_code == 200
    assert b"block-model-3d-chart" in resp.data

    # an unrecognised color_by must never 500 -- it just falls back to the default.
    resp = client.get("/mre-targets/TGT1/block-model-3d?color_by=not-a-real-choice")
    assert resp.status_code == 200
    assert b"block-model-3d-chart" in resp.data


def test_mre_target_block_model_3d_supports_the_shell_color_mode(app_and_client, tmp_path):
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)
    client.post("/mre-targets/TGT1/estimate")

    # No shells configured yet -- an honest empty-by-design chart, not a 500.
    resp = client.get("/mre-targets/TGT1/block-model-3d?color_by=shell")
    assert resp.status_code == 200
    assert b"block-model-3d-chart" in resp.data

    blocks = app.repo.get_mre_target_blocks("TGT1")
    cutoff = sorted(b.diluted_grade_g_m3 for b in blocks)[0]
    app.repo.add_mre_target_shell("TGT1", cutoff_g_m3=cutoff, colour_hex="#ffcc00", label="Low grade")

    resp = client.get("/mre-targets/TGT1/block-model-3d?color_by=shell")
    assert resp.status_code == 200
    assert b"block-model-3d-chart" in resp.data


def test_mre_target_block_model_3d_caps_the_default_render_instead_of_plotting_every_block_at_once(app_and_client, tmp_path, monkeypatch):
    """Same real 'never trap the user' care as
    `drillhole_3d_page`'s own pit-count cap
    (`tests/test_webapp_drillhole_3d.py`) -- confirmed here by lowering
    `BLOCK_MODEL_3D_DEFAULT_BLOCK_LIMIT` to well below this target's own
    real 25-block (5x5, 20m) model, rather than needing to seed hundreds
    of real pits just to reach the real production default."""
    import webapp.app as app_module

    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)
    client.post("/mre-targets/TGT1/estimate")
    n_blocks = len(app.repo.get_mre_target_blocks("TGT1"))
    assert n_blocks > 5

    monkeypatch.setattr(app_module, "BLOCK_MODEL_3D_DEFAULT_BLOCK_LIMIT", 5)
    resp = client.get("/mre-targets/TGT1/block-model-3d")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert "showing the first 5" in text
    assert f"{n_blocks} blocks" in text


def test_mre_target_shells_add_list_and_remove_through_http(app_and_client, tmp_path):
    """Feature 2a: pit-shell nested-floor export, end to end through
    real HTTP routes -- add a cutoff, see its live-computed geometry
    stats on the page, download its shapefile, then remove it."""
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)
    client.post("/mre-targets/TGT1/estimate")
    blocks = app.repo.get_mre_target_blocks("TGT1")
    assert blocks
    cutoff = sorted(b.diluted_grade_g_m3 for b in blocks)[0]

    resp = client.get("/mre-targets/TGT1/shells")
    assert resp.status_code == 200
    assert b"No shells configured yet" in resp.data

    resp = client.post(
        "/mre-targets/TGT1/shells",
        data={"label": "Low grade", "cutoff_g_m3": str(cutoff), "colour_hex": "#ffcc00"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Low grade" in resp.data
    assert b"ffcc00" in resp.data

    shells = app.repo.list_mre_target_shells("TGT1")
    assert len(shells) == 1

    resp = client.get("/mre-targets/TGT1/shells.zip")
    assert resp.status_code == 200
    assert resp.data[:2] == b"PK"

    resp = client.post(
        f"/mre-targets/TGT1/shells/{shells[0].id}/delete", follow_redirects=True
    )
    assert resp.status_code == 200
    assert app.repo.list_mre_target_shells("TGT1") == []


def test_mre_target_shells_page_before_estimation_shows_no_geometry_yet(app_and_client, tmp_path):
    app, client = app_and_client
    _create_target_and_boundary(app, client, tmp_path)
    resp = client.get("/mre-targets/TGT1/shells")
    assert resp.status_code == 200
    assert b"has not been estimated yet" in resp.data

    client.post(
        "/mre-targets/TGT1/shells",
        data={"label": "Any", "cutoff_g_m3": "0.1", "colour_hex": "#ffcc00"},
        follow_redirects=True,
    )
    resp = client.get("/mre-targets/TGT1/shells")
    assert b"no qualifying blocks" in resp.data  # configured, but nothing built from yet
