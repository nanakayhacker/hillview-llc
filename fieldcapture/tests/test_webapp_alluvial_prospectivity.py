"""The Alluvial Prospectivity Mapping module as mounted by the real create_app(): its menu in the top bar, its
pages under /alluvial-prospectivity, its data folder beside the GIS layers folder, and the ImportError guard
that keeps the rest of the app working where the module's scikit-learn/SciPy engine is absent (Android)."""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("sklearn")

from webapp.app import create_app  # noqa: E402

FIELDCAPTURE_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "gis_layers"))
    app.testing = True
    return app, app.test_client(), tmp_path


def test_module_is_mounted_with_its_menu(client):
    app, c, tmp_path = client
    assert app.alluvial_prospectivity is True
    home = c.get("/").get_data(as_text=True)
    assert "/alluvial-prospectivity/" in home and "Prospectivity" in home
    assert app.extensions["alluvial_prospectivity"]["root"] == tmp_path / "alluvial_prospectivity"


@pytest.mark.parametrize("path", ["/alluvial-prospectivity/", "/alluvial-prospectivity/guide",
                                  "/alluvial-prospectivity/catalog.json"])
def test_module_pages_render_inside_the_host_layout(client, path):
    _app, c, _ = client
    r = c.get(path)
    assert r.status_code == 200
    if path.endswith("/") or path.endswith("guide"):
        body = r.get_data(as_text=True)
        assert "FieldCapture" in body                       # rendered inside the host's base.html
        assert "Alluvial Prospectivity Mapping" in body


def test_project_lifecycle_through_the_host(client):
    _app, c, tmp_path = client
    r = c.post("/alluvial-prospectivity/projects", data={"name": "Puruni 3 Blocks Area"})
    assert r.status_code == 302
    pid = r.headers["Location"].split("/p/")[1].split("/")[0]
    assert c.get(f"/alluvial-prospectivity/p/{pid}/data").status_code == 200
    assert c.get(f"/alluvial-prospectivity/p/{pid}/params").status_code == 200
    assert (tmp_path / "alluvial_prospectivity" / "projects" / pid).is_dir()


def test_host_pages_unchanged(client):
    _app, c, _ = client
    for path in ("/", "/gis", "/data-issues"):
        assert c.get(path).status_code in (200, 302)


def test_app_starts_without_the_module_engine():
    """Same subprocess technique as test_android_import_safety.py: block scikit-learn, then create the app."""
    script = textwrap.dedent("""
        import sys
        sys.modules["sklearn"] = None
        import webapp.app
        app = webapp.app.create_app(":memory:")
        assert app.alluvial_prospectivity is False
        with app.test_client() as c:
            assert c.get("/").status_code == 200
            assert "/alluvial-prospectivity/" not in c.get("/").get_data(as_text=True)
            assert c.get("/alluvial-prospectivity/").status_code == 404
        print("ok")
    """)
    r = subprocess.run([sys.executable, "-c", script], cwd=str(FIELDCAPTURE_ROOT), capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr
