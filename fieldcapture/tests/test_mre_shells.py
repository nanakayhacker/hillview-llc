"""
Feature 2a -- pit-shell nested-floor export (Module 4B only). Shells are
a LIVE view over a target's own stored block model, never stored
precomputed -- the same standard the rest of Module 4B already holds
itself to (block_estimates/mre_target_blocks). Uses the same real
boundary-shapefile fixture pattern tests/test_mre_geospatial.py already
holds this module to.
"""
import datetime as dt

import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import Polygon  # noqa: E402

from core.gis import GisError
from core.models import MreTarget, MreTargetShell
from core.mre_geospatial import build_target_shells, estimate_target, export_target_shells_shapefile
from db.repository import Repository
from tests.test_mre_geospatial import EPSG, _boundary_layer, _repo_with_pits


def _estimated_target(tmp_path, n_pits: int = 15):
    coords = [
        (f"PRN{i:03d}", 500010 + (i % 5) * 20, 6000010 + (i // 5) * 20)
        for i in range(1, n_pits + 1)
    ]
    repo = _repo_with_pits(tmp_path, coords)
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT1", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    ))
    result = estimate_target(repo, target, layer, tmp_path)
    repo.save_target_estimation("TGT1", result.variogram, result.blocks)
    return repo, repo.get_mre_target("TGT1")


def test_repository_shell_crud(tmp_path):
    repo, target = _estimated_target(tmp_path)
    assert repo.list_mre_target_shells(target.target_id) == []

    repo.add_mre_target_shell(target.target_id, cutoff_g_m3=0.05, colour_hex="#ffcc00", label="Low grade")
    repo.add_mre_target_shell(target.target_id, cutoff_g_m3=0.15, colour_hex="#cc6600", label="High grade")

    shells = repo.list_mre_target_shells(target.target_id)
    assert [s.cutoff_g_m3 for s in shells] == [0.05, 0.15]  # ordered ascending
    assert all(isinstance(s, MreTargetShell) for s in shells)

    repo.delete_mre_target_shell(shells[0].id)
    remaining = repo.list_mre_target_shells(target.target_id)
    assert [s.cutoff_g_m3 for s in remaining] == [0.15]


def test_build_target_shells_nests_a_lower_cutoff_around_a_higher_one(tmp_path):
    repo, target = _estimated_target(tmp_path)
    blocks = repo.get_mre_target_blocks(target.target_id)
    assert len(blocks) > 1
    grades = sorted(b.diluted_grade_g_m3 for b in blocks)
    low_cutoff = grades[0]
    high_cutoff = grades[len(grades) // 2]

    shells_config = [
        MreTargetShell(id=None, target_id=target.target_id, cutoff_g_m3=low_cutoff, colour_hex="#ffcc00", label="Low"),
        MreTargetShell(id=None, target_id=target.target_id, cutoff_g_m3=high_cutoff, colour_hex="#cc0000", label="High"),
    ]
    shells = build_target_shells(repo, target, shells_config)
    assert [s.cutoff_g_m3 for s in shells] == [low_cutoff, high_cutoff]  # outermost (smallest) first

    low_shell, high_shell = shells
    # The higher cutoff's own shell can never include more blocks than
    # the lower cutoff's own shell -- it is strictly nested inside it.
    assert high_shell.n_blocks <= low_shell.n_blocks
    assert high_shell.avg_grade_g_m3 >= low_shell.avg_grade_g_m3 - 1e-9

    for shell in shells:
        assert shell.geometry.area > 0
        assert shell.tonnage_t > 0
        # floor_rl is the DEEPEST qualifying block's own bottom face, not an average.
        qualifying = [b for b in blocks if b.diluted_grade_g_m3 >= shell.cutoff_g_m3]
        expected_floor = min(b.block_top_rl - b.thickness_m for b in qualifying)
        assert shell.floor_rl == pytest.approx(expected_floor)


def test_build_target_shells_omits_a_cutoff_with_no_qualifying_blocks(tmp_path):
    repo, target = _estimated_target(tmp_path)
    blocks = repo.get_mre_target_blocks(target.target_id)
    impossible_cutoff = max(b.diluted_grade_g_m3 for b in blocks) + 1000.0
    shells_config = [
        MreTargetShell(id=None, target_id=target.target_id, cutoff_g_m3=impossible_cutoff, colour_hex="#000000", label="Impossible"),
    ]
    assert build_target_shells(repo, target, shells_config) == []


def test_export_target_shells_shapefile_writes_a_real_zip(tmp_path):
    repo, target = _estimated_target(tmp_path)
    blocks = repo.get_mre_target_blocks(target.target_id)
    cutoff = sorted(b.diluted_grade_g_m3 for b in blocks)[0]
    shells_config = [
        MreTargetShell(id=None, target_id=target.target_id, cutoff_g_m3=cutoff, colour_hex="#ffcc00", label="Low"),
    ]
    shells = build_target_shells(repo, target, shells_config)

    out_dir = tmp_path / "out"
    zip_path = export_target_shells_shapefile(repo, target, shells, tmp_path, out_dir)
    assert zip_path.exists()
    assert zip_path.read_bytes()[:2] == b"PK"


def test_export_target_shells_shapefile_raises_with_no_shells(tmp_path):
    repo, target = _estimated_target(tmp_path)
    with pytest.raises(GisError, match="no shells to export"):
        export_target_shells_shapefile(repo, target, [], tmp_path, tmp_path / "out")
