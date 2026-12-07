"""
Module 4B report generation (core/mre_report.py, core/mapping.py's
`generate_target_resource_map`) -- verified by actually generating each
real file format (XLSX/DOCX/PDF/map image) and reading it back, the
same standard the rest of this app's export/mapping tests hold
themselves to, rather than mocking the writer libraries.
"""
import datetime as dt

import pytest

gpd = pytest.importorskip("geopandas")
pytest.importorskip("docx")
pytest.importorskip("reportlab")
from shapely.geometry import Polygon  # noqa: E402

from core.gis import GisError
from core.mapping import generate_target_resource_map
from core.models import GisLayer, IntervalInput, MreTarget, PitHeader
from core.mre_geospatial import estimate_target
from core.mre_report import JORC_DISCLAIMER, generate_target_docx, generate_target_pdf, generate_target_xlsx
from db.repository import Repository

EPSG = 32621
BOUNDARY = Polygon([(500000, 6000000), (500100, 6000000), (500100, 6000100), (500000, 6000100)])


@pytest.fixture
def estimated_target(tmp_path):
    repo = Repository(":memory:")
    repo.add_project("Puruni 3 Blocks", "PRN")
    repo.set_project_epsg_code("Puruni 3 Blocks", EPSG)
    repo.add_prospect("J87-1", "Puruni 3 Blocks")

    shp_dir = tmp_path / "boundary_shp"
    shp_dir.mkdir()
    gpd.GeoDataFrame({"n": ["target"]}, geometry=[BOUNDARY], crs=f"EPSG:{EPSG}").to_file(shp_dir / "boundary.shp")
    layer = GisLayer(
        id=None, project="Puruni 3 Blocks", purpose="block", kind="vector",
        file_path="boundary_shp/boundary.shp", display_name="Target boundary",
        epsg_code=EPSG, geometry_type="Polygon", uploaded_at=dt.datetime.now(),
    )
    layer_id = repo.add_gis_layer(layer)

    for i in range(1, 16):
        pit_id = f"PRN{i:03d}"
        repo.create_pit(PitHeader(
            pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=2.0, planned_intervals=2,
            easting=500010 + (i % 5) * 20, northing=6000010 + (i // 5) * 20, rl=100.0, logger="Test",
            date=dt.date(2026, 1, 1), landform="alluvial", comments="washing completed",
        ))
        repo.save_interval(IntervalInput(pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology="TOPSOIL",
                                          color="BR", zone="OVERBURDEN", headpan_count=80, au_weight_g=0.0))
        repo.save_interval(IntervalInput(pit_id=pit_id, seq=2, from_m=1, to_m=2, lithology="GRAVEL",
                                          color="YE", zone="ORE", headpan_count=80, au_weight_g=0.5))

    target = MreTarget(
        target_id="TGT1", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    )
    repo.create_mre_target(target)
    result = estimate_target(repo, target, layer, tmp_path)
    repo.save_target_estimation("TGT1", result.variogram, result.blocks)
    stored_target = repo.get_mre_target("TGT1")
    return repo, stored_target, layer, result.blocks, tmp_path


def test_generate_target_resource_map_draws_boundary_blocks_and_pits(estimated_target):
    repo, target, layer, blocks, tmp_path = estimated_target
    out = generate_target_resource_map(repo, target, layer, tmp_path, tmp_path / "map.jpg")
    assert out.exists()
    assert out.stat().st_size > 0


def test_generate_target_xlsx_has_summary_and_block_sheets(estimated_target):
    import openpyxl

    _, target, _, blocks, tmp_path = estimated_target
    out = generate_target_xlsx(target, blocks, tmp_path / "report.xlsx")
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["Resource Summary", "Block Model", "Grade-Tonnage"]
    assert wb["Block Model"].max_row == len(blocks) + 1


def test_generate_target_docx_mentions_jorc_disclaimer_and_methodology(estimated_target):
    from docx import Document

    _, target, _, blocks, tmp_path = estimated_target
    out = generate_target_docx(target, blocks, None, tmp_path / "report.docx")
    text = "\n".join(p.text for p in Document(out).paragraphs)
    assert "Competent Person" in text
    assert target.variogram_model in text


def test_generate_target_pdf_builds_a_real_pdf_file(estimated_target):
    _, target, _, blocks, tmp_path = estimated_target
    out = generate_target_pdf(target, blocks, None, tmp_path / "report.pdf")
    assert out.exists()
    assert out.read_bytes()[:5] == b"%PDF-"


def test_jorc_disclaimer_is_explicit_about_not_being_compliant_on_its_own():
    assert "NOT" in JORC_DISCLAIMER
    assert "Competent Person" in JORC_DISCLAIMER


def test_generate_target_resource_map_raises_a_clean_giserror_when_the_boundary_file_is_unreadable(estimated_target):
    """Real bug, reported directly: a user could not download a
    target's report at all. Root cause: `core.mapping._load_layer_gdf`
    let a raw pyogrio/fiona driver exception escape uncaught whenever
    the boundary layer's own file failed to read for any reason (moved,
    deleted, a transient Windows file lock) -- which every caller's own
    `except (GisError, ImportError)` in webapp/app.py's report/map
    routes never caught, so the whole download 500'd instead of
    cleanly flashing an error. Reproduced here directly by pointing the
    boundary layer at a file that no longer exists."""
    repo, target, layer, blocks, tmp_path = estimated_target
    missing_layer = GisLayer(
        id=layer.id, project=layer.project, purpose=layer.purpose, kind=layer.kind,
        file_path="no/such/file.shp", display_name=layer.display_name,
        epsg_code=layer.epsg_code, geometry_type=layer.geometry_type, uploaded_at=layer.uploaded_at,
    )
    with pytest.raises(GisError, match="could not be read"):
        generate_target_resource_map(repo, target, missing_layer, tmp_path, tmp_path / "map.jpg")
