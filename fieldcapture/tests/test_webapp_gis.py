"""
Route-level tests for Modules 6/7 through Flask's real test client -- the
same real-HTTP-workflow standard tests/test_webapp.py already holds
itself to, including a genuine zipped-shapefile upload (not a mocked
file), the exact format the GIS Maps page asks a geologist to provide.
"""
import datetime as dt
import io
import json
import zipfile
from pathlib import Path

import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import MultiPolygon, Polygon  # noqa: E402

from core.models import Block, GisLayer, IntervalInput, PitHeader
from webapp.app import create_app


@pytest.fixture
def app_and_client(tmp_path):
    app = create_app(
        ":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers")
    )
    app.testing = True
    with app.test_client() as c:
        yield app, c


def _zipped_vector_file(tmp_path, name, geometries, epsg=32621, driver="ESRI Shapefile", ext="shp"):
    """Generalises the original `_zipped_shapefile` to any GDAL-backed
    vector format/driver -- used to build real MapInfo (.tab/.mif)
    fixtures too, the same way the shapefile ones are built: a real
    geopandas/fiona write, never a hand-crafted/mocked file."""
    build_dir = tmp_path / f"build_{name}"
    build_dir.mkdir()
    gdf = gpd.GeoDataFrame({"n": list(range(len(geometries)))}, geometry=geometries, crs=f"EPSG:{epsg}")
    gdf.to_file(build_dir / f"{name}.{ext}", driver=driver)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for f in build_dir.iterdir():
            zf.write(f, f.name)
    buf.seek(0)
    return buf


def _zipped_shapefile(tmp_path, name, geometry, epsg=32621):
    return _zipped_vector_file(tmp_path, name, [geometry], epsg=epsg)


def _seed_real_pit(app):
    app.repo.add_project("Puruni 3 Blocks", "PRN")
    app.repo.add_prospect("J87-1", "Puruni 3 Blocks")
    pit = PitHeader(
        pit_id="PRN001", project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=2.0, planned_intervals=2,
        easting=230279, northing=696988, rl=99, logger="Test", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    )
    app.repo.create_pit(pit)
    app.repo.save_interval(IntervalInput(pit_id="PRN001", seq=1, from_m=0, to_m=1, lithology="GRAVEL",
                                          color="BR", zone="ORE", headpan_count=80, au_weight_g=0.1))
    app.repo.save_interval(IntervalInput(pit_id="PRN001", seq=2, from_m=1, to_m=2, lithology="SAPROCK",
                                          color="YE", zone="SAPROCK", headpan_count=80, au_weight_g=0.0))


def test_gis_page_loads_with_the_seeded_projects(app_and_client):
    """A fresh :memory: app seeds the real known projects (db/seed.py) --
    the page picker lists them even before any pit/layer exists."""
    app, client = app_and_client
    resp = client.get("/gis")
    assert resp.status_code == 200
    assert b"ASUNAFU" in resp.data
    assert b"No layers uploaded yet" in resp.data


def test_full_gis_workflow_through_http(app_and_client, tmp_path):
    app, client = app_and_client
    _seed_real_pit(app)

    resp = client.post("/gis/epsg", data={"project": "Puruni 3 Blocks", "epsg_code": "32621"})
    assert resp.status_code == 302
    assert app.repo.get_project_epsg_code("Puruni 3 Blocks") == 32621

    boundary = Polygon([(229200, 699500), (231700, 700100), (232100, 697600), (229000, 696900)])
    zip_buf = _zipped_shapefile(tmp_path, "boundary", boundary)
    resp = client.post(
        "/gis/upload",
        data={"project": "Puruni 3 Blocks", "purpose": "boundary", "file": (zip_buf, "boundary.zip")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 302
    layers = app.repo.list_gis_layers("Puruni 3 Blocks")
    assert len(layers) == 1
    assert layers[0].purpose == "boundary"
    assert layers[0].epsg_code == 32621

    resp = client.post("/gis/generate/pit-grade-map", data={"project": "Puruni 3 Blocks"})
    assert resp.status_code == 302
    resp = client.get("/gis?project=Puruni 3 Blocks")
    assert b".png" in resp.data

    resp = client.post(f"/gis/layers/{layers[0].id}/delete", data={"project": "Puruni 3 Blocks"})
    assert resp.status_code == 302
    assert app.repo.list_gis_layers("Puruni 3 Blocks") == []


def test_gis_upload_rejects_unsupported_file_type(app_and_client):
    app, client = app_and_client
    app.repo.add_project("Puruni 3 Blocks", "PRN")
    resp = client.post(
        "/gis/upload",
        data={"project": "Puruni 3 Blocks", "purpose": "other", "file": (io.BytesIO(b"not geo"), "notes.txt")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"Unsupported file type" in resp.data


def test_live_map_page_and_geojson_with_real_data(app_and_client):
    app, client = app_and_client
    _seed_real_pit(app)
    app.repo.set_project_epsg_code("Puruni 3 Blocks", 32621)

    resp = client.get("/map?project=Puruni 3 Blocks")
    assert resp.status_code == 200

    resp = client.get("/map/Puruni 3 Blocks.geojson")
    assert resp.status_code == 200
    geojson = json.loads(resp.data)
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == 1
    feature = geojson["features"][0]
    assert feature["geometry"]["type"] == "Point"
    lon, lat = feature["geometry"]["coordinates"]
    assert -60 < lon < -59 and 6 < lat < 7  # the real pit's own real location, Guyana
    assert feature["properties"]["pit_id"] == "PRN001"


def test_live_map_page_offers_a_satellite_plain_basemap_toggle(app_and_client):
    """Feature 9 -- previously satellite imagery was the live map's only,
    always-on basemap; this adds an on/off toggle to a plain (CARTO)
    basemap, matching GeoChem Explorer's own "satellite toggle" framing."""
    app, client = app_and_client
    _seed_real_pit(app)
    app.repo.set_project_epsg_code("Puruni 3 Blocks", 32621)

    resp = client.get("/map?project=Puruni 3 Blocks")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert 'id="basemap-toggle"' in text
    assert "basemaps.cartocdn.com" in text
    assert "mt1.google.com" in text  # satellite stays the default layer


def test_live_map_page_offers_a_distance_measuring_tool(app_and_client):
    """Feature 11 -- a simple click-to-measure ruler on the live map."""
    app, client = app_and_client
    _seed_real_pit(app)
    app.repo.set_project_epsg_code("Puruni 3 Blocks", 32621)

    resp = client.get("/map?project=Puruni 3 Blocks")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert 'id="measure-toggle-btn"' in text
    assert 'id="measure-clear-btn"' in text
    assert "distanceTo" in text  # real geodesic distance, not a flat-plane approximation


def test_live_map_geojson_includes_every_layer_purpose_with_attribute_symbology(app_and_client, tmp_path):
    """Real bug, reported directly: only `purpose='boundary'` layers
    ever reached the live map -- a geology/contour/block/other layer a
    geologist uploaded was completely invisible on this page, with no
    error anywhere (it just never got into the response at all). Also
    confirms the new per-feature `class_index` lines up with the
    layer's own real categorical attribute column, the live-map
    equivalent of `core.mapping.pick_layer_symbology`."""
    app, client = app_and_client
    _seed_real_pit(app)
    app.repo.set_project_epsg_code("Puruni 3 Blocks", 32621)

    build_dir = tmp_path / "geology_build"
    build_dir.mkdir()
    gdf = gpd.GeoDataFrame(
        {"LITHOLOGY": ["GRAVEL", "CLAY", "GRAVEL"]},
        geometry=[
            Polygon([(229200, 699500), (229400, 699500), (229400, 699700), (229200, 699700)]),
            Polygon([(229500, 699500), (229700, 699500), (229700, 699700), (229500, 699700)]),
            Polygon([(229800, 699500), (230000, 699500), (230000, 699700), (229800, 699700)]),
        ],
        crs="EPSG:32621",
    )
    gdf.to_file(build_dir / "geology.shp")
    layers_dir = Path(app.layers_dir)
    dest_dir = layers_dir / "Puruni 3 Blocks" / "geology_layer"
    dest_dir.mkdir(parents=True)
    for f in build_dir.iterdir():
        f.rename(dest_dir / f.name)
    layer_id = app.repo.add_gis_layer(GisLayer(
        id=None, project="Puruni 3 Blocks", purpose="geology", kind="vector",
        file_path=str((dest_dir / "geology.shp").relative_to(layers_dir)),
        display_name="Regional geology", epsg_code=32621, geometry_type="Polygon",
        uploaded_at=dt.datetime.now(),
    ))

    resp = client.get("/map/Puruni 3 Blocks.geojson")
    assert resp.status_code == 200
    geojson = json.loads(resp.data)

    layer_meta = next(m for m in geojson["layers"] if m["layer_id"] == layer_id)
    assert layer_meta["symbology"]["kind"] == "categorical"
    assert layer_meta["symbology"]["field"] == "LITHOLOGY"
    assert len(layer_meta["symbology"]["entries"]) == 2  # GRAVEL, CLAY

    layer_features = [f for f in geojson["features"] if f["properties"].get("layer_id") == layer_id]
    assert len(layer_features) == 3
    # The two GRAVEL polygons got the SAME class index (the same colour); CLAY got a different one.
    class_indices = [f["properties"]["class_index"] for f in layer_features]
    assert len(set(class_indices)) == 2
    assert class_indices[0] == class_indices[2]  # both GRAVEL rows (index 0 and 2 in the fixture)
    assert class_indices[1] != class_indices[0]  # the CLAY row


def test_live_map_geojson_shows_a_raster_layers_footprint(app_and_client, tmp_path):
    """Leaflet cannot render an arbitrary GeoTIFF's own pixels without a
    tile server (not attempted here, see docs/GIS_MAPPING.md) -- but a
    raster layer's own extent should still appear as a visible
    footprint outline, rather than being completely absent from this
    page the way every uploaded raster used to be."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    import numpy as np

    app, client = app_and_client
    _seed_real_pit(app)
    app.repo.set_project_epsg_code("Puruni 3 Blocks", 32621)

    layers_dir = Path(app.layers_dir)
    project_dir = layers_dir / "Puruni 3 Blocks"
    project_dir.mkdir(parents=True, exist_ok=True)
    raster_path = project_dir / "imagery.tif"
    transform = from_origin(229000, 697600, 10, 10)
    with rasterio.open(
        raster_path, "w", driver="GTiff", height=10, width=10, count=1, dtype="uint8",
        crs="EPSG:32621", transform=transform,
    ) as dst:
        dst.write(np.zeros((1, 10, 10), dtype="uint8"))

    layer_id = app.repo.add_gis_layer(GisLayer(
        id=None, project="Puruni 3 Blocks", purpose="other", kind="raster",
        file_path=str(raster_path.relative_to(layers_dir)), display_name="Site imagery",
        epsg_code=32621, geometry_type=None, uploaded_at=dt.datetime.now(),
    ))

    resp = client.get("/map/Puruni 3 Blocks.geojson")
    assert resp.status_code == 200
    geojson = json.loads(resp.data)

    layer_meta = next(m for m in geojson["layers"] if m["layer_id"] == layer_id)
    assert layer_meta["is_raster_footprint"] is True

    footprint_features = [f for f in geojson["features"] if f["properties"].get("layer_id") == layer_id]
    assert len(footprint_features) == 1
    assert footprint_features[0]["geometry"]["type"] == "Polygon"


def test_live_map_geojson_auto_detects_the_crs_when_not_explicitly_set(app_and_client):
    """No project EPSG explicitly set -- but "Puruni 3 Blocks" is a known
    project by name, so the CRS auto-detection agent (core.gis.
    detect_epsg_for_project, wired in via webapp.app._suggested_epsg)
    still places the pit correctly, with no manual EPSG step at all."""
    app, client = app_and_client
    _seed_real_pit(app)  # epsg_code deliberately left unset
    resp = client.get("/map/Puruni 3 Blocks.geojson")
    assert resp.status_code == 200
    features = json.loads(resp.data)["features"]
    assert len(features) == 1
    lon, lat = features[0]["geometry"]["coordinates"]
    assert -60 < lon < -59 and 6 < lat < 7  # the real pit's own real location, Guyana


def test_live_map_geojson_has_no_features_when_the_crs_cannot_be_detected_at_all(app_and_client):
    """A project neither explicitly EPSG-set, nor known by name, nor with
    a country this app's table recognises -- GisError is caught at every
    stage, and the page still returns valid (empty) GeoJSON rather than
    500ing."""
    app, client = app_and_client
    app.repo.add_project("Mystery Project", "MYS", country="Atlantis")
    app.repo.add_prospect("Mystery Prospect", "Mystery Project")
    pit = PitHeader(
        pit_id="MYS001", project="Mystery Project", prospect="Mystery Prospect", max_depth_m=1.0,
        planned_intervals=1, easting=100, northing=100, rl=1, logger="Test", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    )
    app.repo.create_pit(pit)
    resp = client.get("/map/Mystery Project.geojson")
    assert resp.status_code == 200
    assert json.loads(resp.data)["features"] == []


def test_analytics_page_renders_with_real_data(app_and_client):
    app, client = app_and_client
    _seed_real_pit(app)
    resp = client.get("/analytics?project=Puruni 3 Blocks")
    assert resp.status_code == 200
    assert b"chart-0" in resp.data
    assert b"chart-4" in resp.data  # all five figures present


def test_resource_map_route_with_a_real_block(app_and_client, tmp_path):
    app, client = app_and_client
    _seed_real_pit(app)
    app.repo.set_project_epsg_code("Puruni 3 Blocks", 32621)
    app.repo.create_block(Block(block_id="B1", target_name=None, area_sqm=1000, density_t_m3=1.5, pit_ids=["PRN001"]))

    block_poly = Polygon([(229400, 696950), (231000, 697300), (230800, 698200), (229300, 697800)])
    zip_buf = _zipped_shapefile(tmp_path, "block", block_poly)
    client.post(
        "/gis/upload",
        data={"project": "Puruni 3 Blocks", "purpose": "block", "file": (zip_buf, "block.zip")},
        content_type="multipart/form-data",
    )

    resp = client.post("/gis/generate/resource-map", data={"project": "Puruni 3 Blocks", "block_id": "B1"})
    assert resp.status_code == 302
    resp = client.get("/gis?project=Puruni 3 Blocks")
    assert b"resource_map" in resp.data


def test_live_map_page_supports_selecting_multiple_projects(app_and_client):
    app, client = app_and_client
    _seed_real_pit(app)
    app.repo.set_project_epsg_code("Puruni 3 Blocks", 32621)
    app.repo.add_project("ASUNAFU", "AS", country="Ghana")
    app.repo.add_prospect("AKROFUFU", "ASUNAFU")
    app.repo.create_pit(PitHeader(
        pit_id="AS001", project="ASUNAFU", prospect="AKROFUFU", max_depth_m=1.0, planned_intervals=1,
        easting=752993, northing=704590, rl=50, logger="Test", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))

    resp = client.get("/map?project=Puruni 3 Blocks&project=ASUNAFU")
    assert resp.status_code == 200
    assert b"Puruni 3 Blocks" in resp.data
    assert b"ASUNAFU" in resp.data

    resp = client.get("/map/ASUNAFU.geojson")
    assert resp.status_code == 200
    feature = json.loads(resp.data)["features"][0]
    lon, lat = feature["geometry"]["coordinates"]
    assert -1 < lon < 1 and 5 < lat < 7  # the real pit's own real location, Ghana


def test_analytics_page_shows_time_slicer_and_pivot_table(app_and_client):
    app, client = app_and_client
    _seed_real_pit(app)
    resp = client.get("/analytics?project=Puruni 3 Blocks&granularity=month&pivot_value=pits_logged")
    assert resp.status_code == 200
    assert b"Monthly comparison" in resp.data
    assert b"Pivot table" in resp.data
    assert b"Test" in resp.data  # the seeded pit's own logger name, as a pivot column


def test_analytics_page_defaults_to_monthly_granularity_for_bad_input(app_and_client):
    app, client = app_and_client
    _seed_real_pit(app)
    resp = client.get("/analytics?project=Puruni 3 Blocks&granularity=not-a-real-one")
    assert resp.status_code == 200
    assert b"Monthly" in resp.data


def test_analytics_export_csv_contains_the_period_and_pivot_tables(app_and_client):
    app, client = app_and_client
    _seed_real_pit(app)
    resp = client.get("/analytics/export.csv?project=Puruni 3 Blocks&granularity=month&pivot_value=pits_logged")
    assert resp.status_code == 200
    assert resp.mimetype == "text/csv"
    body = resp.data.decode()
    assert "period-by-period" in body
    assert "Pivot table" in body
    assert "Test" in body  # the seeded pit's own logger name, as a pivot column
    assert "attachment" in resp.headers.get("Content-Disposition", "")


def test_gis_upload_handles_a_malformed_zip_without_crashing(app_and_client):
    """Real bug, found by actually clicking the real Upload button in a
    real browser against a malformed file and watching it crash with a
    raw 500: zipfile.ZipFile(...) was never wrapped, so any file that
    isn't a well-formed zip (not just a wrong extension) crashed the
    whole route instead of flashing a clean message."""
    app, client = app_and_client
    app.repo.add_project("Puruni 3 Blocks", "PRN")
    resp = client.post(
        "/gis/upload",
        data={"project": "Puruni 3 Blocks", "purpose": "boundary",
              "file": (io.BytesIO(b"this is not a real zip file at all"), "boundary.zip")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"is not a valid zip file" in resp.data


def test_geology_repository_upload_handles_a_malformed_zip_without_crashing(app_and_client):
    app, client = app_and_client
    resp = client.post(
        "/geology-repository/upload",
        data={"country": "Guyana",
              "file": (io.BytesIO(b"this is not a real zip file at all"), "geology.zip")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"is not a valid zip file" in resp.data


def test_live_map_geojson_skips_an_unreadable_boundary_layer_instead_of_crashing(app_and_client):
    """Real bug, found by reasoning about the Windows report "uploaded
    file not visualized" and confirmed directly: a catalogued layer
    whose on-disk file can no longer be read (moved, deleted, locked,
    corrupted after the fact) used to crash this whole .geojson
    endpoint with an unhandled 500 -- and the page's own client-side JS
    swallowed that fetch failure completely silently, so nothing ever
    appeared on the map with no error anywhere."""
    from core.models import GisLayer
    import datetime as dt

    app, client = app_and_client
    _seed_real_pit(app)
    app.repo.set_project_epsg_code("Puruni 3 Blocks", 32621)
    app.repo.add_gis_layer(GisLayer(
        id=None, project="Puruni 3 Blocks", purpose="boundary", kind="vector",
        file_path="Puruni 3 Blocks/missing/boundary.shp", display_name="boundary",
        epsg_code=32621, geometry_type="Polygon", uploaded_at=dt.datetime.now(),
    ))
    resp = client.get("/map/Puruni 3 Blocks.geojson")
    assert resp.status_code == 200
    geojson = json.loads(resp.data)
    # the pit point still renders even though the boundary layer couldn't be read
    assert len(geojson["features"]) == 1
    assert geojson["features"][0]["properties"]["pit_id"] == "PRN001"


def test_import_error_message_blames_android_only_when_the_platform_marker_says_so(monkeypatch):
    """Real bug, reported directly by a user screenshot: a geologist
    running the DESKTOP app got "GIS Maps needs the Desktop app --
    this feature isn't available on Android" when geopandas itself
    failed to import inside a real Windows build -- a genuine
    packaging bug mislabelled as an expected Android limitation.
    `FIELDCAPTURE_PLATFORM` (set only by the Android launcher,
    android/.../server_boot.py) is what tells the two apart."""
    from webapp.app import _import_error_message

    monkeypatch.delenv("FIELDCAPTURE_PLATFORM", raising=False)
    desktop_message = _import_error_message("GIS Maps", ModuleNotFoundError("No module named 'pyogrio'"))
    assert "isn't available on Android" not in desktop_message
    assert "packaging bug" in desktop_message
    assert "pyogrio" in desktop_message

    monkeypatch.setenv("FIELDCAPTURE_PLATFORM", "android")
    android_message = _import_error_message("GIS Maps", ModuleNotFoundError("No module named 'geopandas'"))
    assert android_message == "GIS Maps needs the Desktop app -- this feature isn't available on Android."


def test_gis_upload_shows_the_honest_desktop_message_when_geopandas_import_fails(app_and_client, monkeypatch, tmp_path):
    """The real route, not just the helper in isolation: forces
    `inspect_vector_file` to raise the same `ImportError` a broken
    Windows build raised for real, and confirms the Desktop-run app
    (no FIELDCAPTURE_PLATFORM=android here) shows the honest "packaging
    bug" message, not the Android one."""
    import webapp.app as webapp_app_module

    app, client = app_and_client
    monkeypatch.delenv("FIELDCAPTURE_PLATFORM", raising=False)

    def _broken_inspect_vector_file(path):
        raise ImportError("DLL load failed while importing _io: The specified module could not be found.")

    monkeypatch.setattr(webapp_app_module, "inspect_vector_file", _broken_inspect_vector_file)

    zip_buf = _zipped_shapefile(tmp_path, "boundary", Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]))
    resp = client.post(
        "/gis/upload",
        data={"project": "ASUNAFU", "purpose": "boundary", "file": (zip_buf, "boundary.zip")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"isn't available on Android" not in resp.data
    assert b"packaging bug" in resp.data
    assert b"DLL load failed" in resp.data


def test_gis_upload_accepts_a_mix_of_polygon_and_multipolygon_features(app_and_client, tmp_path):
    """Real bug, confirmed directly: a shapefile with a Polygon feature
    next to a MultiPolygon one (an ordinary real-world situation -- a
    tenement boundary with a disjoint exclusion area, say) used to be
    wrongly rejected as "mixed geometry types ... not supported",
    since `Polygon` and `MultiPolygon` are the same geometry's single-
    and multi-part forms, not an incompatible mix."""
    app, client = app_and_client
    single = Polygon([(229200, 699500), (231700, 700100), (232100, 697600), (229000, 696900)])
    multi = MultiPolygon([
        Polygon([(100000, 600000), (100100, 600000), (100100, 600100), (100000, 600100)]),
        Polygon([(200000, 600000), (200100, 600000), (200100, 600100), (200000, 600100)]),
    ])
    zip_buf = _zipped_vector_file(tmp_path, "mixed", [single, multi])
    resp = client.post(
        "/gis/upload",
        data={"project": "ASUNAFU", "purpose": "boundary", "file": (zip_buf, "mixed.zip")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Could not use that file" not in resp.data
    layers = app.repo.list_gis_layers("ASUNAFU")
    assert len(layers) == 1
    assert layers[0].geometry_type == "Polygon"


def test_gis_upload_accepts_a_zipped_mapinfo_tab_file(app_and_client, tmp_path):
    """Real gap, confirmed directly: `inspect_vector_file` already reads
    a MapInfo TAB bundle correctly via GDAL's own "MapInfo File" driver
    with no changes needed, but the upload route used to look for a
    `.shp` file inside the extracted zip ONLY, so a zipped TAB bundle
    (which has no `.shp` at all) was wrongly rejected as "the uploaded
    zip has no .shp file in it"."""
    app, client = app_and_client
    boundary = Polygon([(229200, 699500), (231700, 700100), (232100, 697600), (229000, 696900)])
    zip_buf = _zipped_vector_file(tmp_path, "tabfile", [boundary], driver="MapInfo File", ext="tab")
    resp = client.post(
        "/gis/upload",
        data={"project": "ASUNAFU", "purpose": "boundary", "file": (zip_buf, "tabfile.zip")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Could not use that file" not in resp.data
    assert b"has no .shp" not in resp.data
    layers = app.repo.list_gis_layers("ASUNAFU")
    assert len(layers) == 1
    assert layers[0].epsg_code == 32621
    assert layers[0].geometry_type == "Polygon"


def test_gis_upload_accepts_a_zipped_mapinfo_mif_file(app_and_client, tmp_path):
    """The plain-text MIF/MID MapInfo interchange pair, zipped the same
    way a shapefile's own multi-file set already is."""
    app, client = app_and_client
    boundary = Polygon([(229200, 699500), (231700, 700100), (232100, 697600), (229000, 696900)])
    zip_buf = _zipped_vector_file(tmp_path, "miffile", [boundary], driver="MapInfo File", ext="mif")
    resp = client.post(
        "/gis/upload",
        data={"project": "ASUNAFU", "purpose": "boundary", "file": (zip_buf, "miffile.zip")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Could not use that file" not in resp.data
    layers = app.repo.list_gis_layers("ASUNAFU")
    assert len(layers) == 1
    assert layers[0].epsg_code == 32621


def test_live_map_geojson_serializes_a_multipolygon_boundary_layer_correctly(app_and_client, tmp_path):
    """shapely's own `__geo_interface__` (what every GeoJSON-producing
    route here uses) already serializes MultiPolygon/MultiLineString/
    MultiPoint geometries correctly natively -- confirmed here with a
    real two-part boundary, not assumed, since this is what the
    Leaflet frontend actually renders."""
    app, client = app_and_client
    _seed_real_pit(app)
    app.repo.set_project_epsg_code("Puruni 3 Blocks", 32621)

    multi_boundary = MultiPolygon([
        Polygon([(229200, 699500), (230000, 699500), (230000, 700100), (229200, 700100)]),
        Polygon([(230500, 697000), (231700, 697000), (231700, 697600), (230500, 697600)]),
    ])
    # Built directly under app.layers_dir so the route can find it at its own stored relative path.
    real_dir = app.layers_dir / "Puruni 3 Blocks"
    real_dir.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame({"n": ["b"]}, geometry=[multi_boundary], crs="EPSG:32621").to_file(real_dir / "boundary.shp")
    app.repo.add_gis_layer(GisLayer(
        id=None, project="Puruni 3 Blocks", purpose="boundary", kind="vector",
        file_path="Puruni 3 Blocks/boundary.shp", display_name="boundary",
        epsg_code=32621, geometry_type="MultiPolygon", uploaded_at=dt.datetime.now(),
    ))

    resp = client.get("/map/Puruni 3 Blocks.geojson")
    assert resp.status_code == 200
    features = json.loads(resp.data)["features"]
    boundary_features = [f for f in features if f["properties"].get("layer") == "boundary"]
    assert len(boundary_features) == 1
    geom = boundary_features[0]["geometry"]
    assert geom["type"] == "MultiPolygon"
    assert len(geom["coordinates"]) == 2  # both disjoint parts present


def test_geology_repository_upload_accepts_a_zipped_mapinfo_tab_file(app_and_client, tmp_path):
    """The same MapInfo-format fix, through the Geological Repository
    module's own (previously duplicated) upload route."""
    app, client = app_and_client
    boundary = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    zip_buf = _zipped_vector_file(tmp_path, "country_tab", [boundary], driver="MapInfo File", ext="tab")
    resp = client.post(
        "/geology-repository/upload",
        data={"country": "Guyana", "file": (zip_buf, "country_tab.zip")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Could not use that file" not in resp.data
    layers = app.repo.list_country_geology_layers("Guyana")
    assert len(layers) == 1
