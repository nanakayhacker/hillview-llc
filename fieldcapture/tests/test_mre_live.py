"""Live variography, the regular block model's web views, drillhole sections and the enriched reports, on the
synthetic NE-trending channel of tests/mre_synthetic.py."""
import io
import math
import zipfile

import pytest

pytest.importorskip("geopandas")
pytest.importorskip("plotly")
pytest.importorskip("reportlab")
pytest.importorskip("docx")

from tests import mre_synthetic  # noqa: E402
from webapp.app import create_app  # noqa: E402

TID = "SYN-T1"


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("syn")
    layers = tmp / "layers"
    layers.mkdir()
    app = create_app(":memory:", exports_dir=str(tmp / "exports"), layers_dir=str(layers))
    app.testing = True
    mre_synthetic.build(layers, repo=app.repo)
    return app


@pytest.fixture(scope="module")
def client(synthetic):
    with synthetic.test_client() as c:
        yield c


@pytest.fixture(scope="module")
def estimated(synthetic, client):
    resp = client.post(f"/mre-targets/{TID}/estimate")
    assert resp.status_code == 302
    return synthetic


def _angle_diff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


# ------------------------------------------------------------------------------------------- variography
def test_variography_core_recovers_channel_direction(synthetic):
    from core.mre_geospatial import target_composites
    from core.variography import auto_fit, experimental_set

    repo = synthetic.repo
    target = repo.get_mre_target(TID)
    layer = repo.get_gis_layer(target.boundary_layer_id)
    pits, samples, comps = target_composites(repo, target, layer, synthetic.layers_dir, "surface")
    assert comps.n > 100
    model, info = auto_fit(comps)
    assert _angle_diff(model.azimuth, mre_synthetic.CHANNEL_AZIMUTH) <= 15
    s = model.main
    assert s.major > s.semi > s.minor
    assert not model.validate()
    exp = experimental_set(comps, model.azimuth, 25.0, 8, 22.5, None, 1.0, 0.5, 0.0)
    assert exp["major"] and exp["semi"] and exp["downhole"]
    # Grades vary less along the channel than across it at the same separation.
    g_major = {round(p["lag"]): p["gamma"] for p in exp["major"]}
    g_semi = {round(p["lag"]): p["gamma"] for p in exp["semi"]}
    common = sorted(set(g_major) & set(g_semi))[:3]
    assert common and sum(g_major[k] for k in common) < sum(g_semi[k] for k in common)


def test_variogram3d_roundtrip_and_anisotropy():
    from core.variography import Structure, Variogram3D

    m = Variogram3D(nugget=0.1, azimuth=45.0, structures=[Structure("spherical", 0.9, 100.0, 25.0, 3.0)])
    m2 = Variogram3D.from_dict(m.to_dict())
    assert m2.to_dict() == m.to_dict()
    ue, un = math.sin(math.radians(45)), math.cos(math.radians(45))
    # 50 m along the major direction is half its range; 50 m across is past the semi-major range (sill).
    along = float(m.gamma(50 * ue, 50 * un, 0.0))
    across = float(m.gamma(50 * un, -50 * ue, 0.0))
    assert along < across == pytest.approx(1.0)
    assert float(m.cov(0.0, 0.0, 0.0)) == pytest.approx(1.0)
    assert float(m.gamma(0.0, 0.0, 2.0)) > float(m.gamma(0.0, 0.0, 1.0)) > 0.1  # vertical range 3 m
    bad = Variogram3D(nugget=-1, azimuth=0, structures=[Structure("spherical", 1, 10, 10, 1)])
    assert bad.validate()


def test_variography_page_and_json_api(synthetic, client):
    resp = client.get(f"/mre-targets/{TID}/variography")
    assert resp.status_code == 200
    for marker in (b"Live variography", b"p-downhole", b"p-map", b"p-rose", b"p-major", b"btn-save"):
        assert marker in resp.data

    resp = client.get(f"/mre-targets/{TID}/variography/data.json?lag=20&n_lags=8&azimuth=45")
    data = resp.get_json()
    assert data["settings"]["lag"] == 20 and data["settings"]["n_lags"] == 8
    assert {"stats", "downhole", "map", "radial", "major", "semi"} <= set(data)

    resp = client.post(f"/mre-targets/{TID}/variography/fit.json", json={"lag": 25, "azimuth": 60, "keep_azimuth": True,
                                                                         "type": "exponential"})
    fit = resp.get_json()
    assert fit["model"]["azimuth"] == pytest.approx(60)
    assert fit["model"]["structures"][0]["type"] == "exponential"

    model = fit["model"]
    model["nugget"] = 0.02
    resp = client.post(f"/mre-targets/{TID}/variography/save", json={"model": model, "settings": {"lag": 25,
                                                                                                    "flatten": "surface"}})
    assert resp.get_json()["ok"] is True
    saved = synthetic.repo.get_mre_target_settings(TID)["variogram"]
    assert saved["use"] and saved["model"]["source"] == "live" and saved["model"]["nugget"] == 0.02

    bad = dict(model, nugget=-1)
    resp = client.post(f"/mre-targets/{TID}/variography/save", json={"model": bad})
    assert resp.status_code == 400 and resp.get_json()["ok"] is False

    # The saved live model is the one the estimate uses.
    client.post(f"/mre-targets/{TID}/estimate")
    run = synthetic.repo.get_mre_target_settings(TID)["run"]
    assert run["variogram"]["source"] == "live" and run["variogram"]["azimuth"] == pytest.approx(60)

    client.post(f"/mre-targets/{TID}/variography/reset")
    assert "variogram" not in synthetic.repo.get_mre_target_settings(TID)
    client.post(f"/mre-targets/{TID}/estimate")
    assert synthetic.repo.get_mre_target_settings(TID)["run"]["variogram"]["source"] == "auto"


def test_estimation_settings_form_validates_and_applies(synthetic, client):
    resp = client.post(f"/mre-targets/{TID}/estimation-settings", data={"block_height_m": "0.5", "max_samples": "12"},
                       follow_redirects=True)
    assert b"Estimation settings saved" in resp.data
    client.post(f"/mre-targets/{TID}/estimate")
    blocks = synthetic.repo.get_mre_target_blocks(TID)
    assert blocks and {round(b.thickness_m, 6) for b in blocks} == {0.5}
    resp = client.post(f"/mre-targets/{TID}/estimation-settings", data={"min_samples": "20", "max_samples": "5"},
                       follow_redirects=True)
    assert b"not saved" in resp.data
    client.post(f"/mre-targets/{TID}/estimation-settings", data={"block_height_m": "1.0", "max_samples": "16"})
    client.post(f"/mre-targets/{TID}/estimate")
    assert {round(b.thickness_m, 6) for b in synthetic.repo.get_mre_target_blocks(TID)} == {1.0}


# ------------------------------------------------------------------------------------------ model views
def test_detail_page_shows_regular_model_and_workflow(estimated, client):
    resp = client.get(f"/mre-targets/{TID}")
    assert resp.status_code == 200
    assert b"no sub-blocks" in resp.data
    assert b"sub-blocked" not in resp.data
    for href in (f"/mre-targets/{TID}/variography", f"/mre-targets/{TID}/plans", f"/mre-targets/{TID}/block-model-3d"):
        assert href.encode() in resp.data


@pytest.mark.parametrize("color_by", ["grade", "grade_continuous", "classification", "kriging_variance", "slope",
                                      "efficiency", "pass", "depth"])
def test_block_model_3d_colour_options(estimated, client, color_by):
    resp = client.get(f"/mre-targets/{TID}/block-model-3d?color_by={color_by}&cutoff=0.1&ve=6")
    assert resp.status_code == 200
    assert b'id="block-model-3d-chart"' in resp.data


def test_plans_page_and_figures(estimated, client):
    resp = client.get(f"/mre-targets/{TID}/plans?value=thickness&cutoff=0.3")
    assert resp.status_code == 200
    for div in (b'id="plan-chart"', b'id="level-chart"', b'id="gt-chart"', b'id="swath-chart"'):
        assert div in resp.data
    for name in ("variography", "plan_accumulation", "plan_classification", "block_model_3d", "grade_tonnage",
                 "swath", "section_long", "section_cross"):
        resp = client.get(f"/mre-targets/{TID}/figures/{name}.png")
        assert resp.status_code == 200 and resp.data[:8] == b"\x89PNG\r\n\x1a\n", name
    assert client.get(f"/mre-targets/{TID}/figures/nonsense.png").status_code == 404


def test_reports_carry_variogram_settings_and_figures(estimated, client):
    import openpyxl
    from docx import Document

    resp = client.get(f"/mre-targets/{TID}/report.xlsx")
    wb = openpyxl.load_workbook(io.BytesIO(resp.data))
    assert "Grade-Tonnage" in wb.sheetnames
    params = {r[0]: r[1] for r in wb["Resource Summary"].iter_rows(values_only=True) if r and r[0]}
    assert params["Sub-blocking"] == "none (regular block model)"
    assert "Major azimuth (°)" in params
    header = [c.value for c in wb["Block Model"][1]]
    assert {"Block Z (RL)", "Slope of Regression", "Pits Used", "Pass"} <= set(header)

    resp = client.get(f"/mre-targets/{TID}/report.docx")
    doc = Document(io.BytesIO(resp.data))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "no sub-blocking" in text and "Figure 1." in text and "major direction" in text
    assert len(doc.inline_shapes) >= 8

    resp = client.get(f"/mre-targets/{TID}/report.pdf")
    assert resp.data[:5] == b"%PDF-" and len(resp.data) > 300_000


def test_block_export_has_columns_and_3d_csv(estimated, client):
    resp = client.get(f"/mre-targets/{TID}/blocks.zip")
    names = zipfile.ZipFile(io.BytesIO(resp.data)).namelist()
    assert any(n.endswith("_blocks_3d.csv") for n in names)
    assert any(n.endswith(".shp") for n in names)


# ------------------------------------------------------------------------------------------ sections
def test_section_geometry_and_projection(estimated):
    from core import drillhole_sections as S

    repo = estimated.repo
    pits = [p for p in repo.list_pits() if p.project == mre_synthetic.PROJECT]
    sec = S.Section("A", (600000.0, 700000.0), (600100.0, 700000.0), 10.0)
    assert sec.azimuth == pytest.approx(90) and sec.length == pytest.approx(100)
    assert sec.chainage(600030, 700005) == pytest.approx(30) and sec.offset(600030, 700005) == pytest.approx(-5)
    assert sec.contains(600030, 700005) and not sec.contains(600030, 700020)
    series = S.section_series(sec, 25, 3)
    assert len(series) == 3
    assert series[1].start == pytest.approx(sec.start)            # the series is centred on the base section
    assert abs(series[0].start[1] - sec.start[1]) == pytest.approx(25)
    assert series[0].start[0] == pytest.approx(sec.start[0])      # shifted perpendicular to an E-W line

    auto = S.auto_section(pits, 135.0, 12.0)
    blocks = repo.get_mre_target_blocks(TID)
    sd = S.build_section(repo, pits, auto, blocks, domain_radius=40.0)
    assert sd.holes and all(abs(h.offset) <= 12.0 + 1e-9 for h in sd.holes)
    assert all(0 <= h.chainage <= auto.length + 1e-6 for h in sd.holes)
    assert sd.blocks, "a section through the estimated model must cut blocks"
    assert any(h.intercepts for h in sd.holes)
    assert 1 <= S.auto_exaggeration(sd) <= 50


def test_sections_page_and_exports(estimated, client):
    resp = client.get("/drillhole-sections")
    assert resp.status_code == 200 and b"Drillhole sections" in resp.data
    q = f"project={mre_synthetic.PROJECT}&target={TID}&azimuth=135&count=3&spacing=40"
    resp = client.get(f"/drillhole-sections?{q}&idx=1&color_by=grade&flattened=1")
    assert resp.status_code == 200
    for div in (b'id="section-plan"', b'id="section-chart"', b'id="section-3d"', b"2 / 3"):
        assert div in resp.data
    resp = client.get(f"/drillhole-sections?project={mre_synthetic.PROJECT}&x1=600050&y1=700050&x2=600250&y2=700180")
    assert resp.status_code == 200 and b'id="section-chart"' in resp.data
    resp = client.get(f"/drillhole-sections/export.png?{q}")
    assert resp.status_code == 200 and resp.data[:4] == b"\x89PNG"
    resp = client.get(f"/drillhole-sections/export.pdf?{q}")
    assert resp.status_code == 200 and resp.data[:5] == b"%PDF-"
    assert client.get(f"/drillhole-sections/export.svg?{q}").status_code == 404
