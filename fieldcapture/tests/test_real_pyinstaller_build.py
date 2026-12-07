"""
Stronger than the stub-based `test_launcher_spec.py`: when PyInstaller is
actually importable (it is cross-platform -- this sandbox has no Windows
machine, but a REAL PyInstaller build of `desktop/launcher.spec` still
runs here, producing a Linux executable instead of a `.exe`), this test
really builds it and really runs the result, and confirms:

- the frozen binary's Flask server starts and serves a real page (proving
  `webapp/app.py`'s frozen template/static resolution actually works,
  not just that the spec LISTS the right files);
- `db/schema.sql` was found (proving the Repository initialised --
  the dashboard page cannot render otherwise);
- the amop `grade.py` cross-project import resolved (proving
  `core/remarks_classifier.py`'s frozen path logic works -- importing
  `webapp.app` necessarily imports it);
- a REAL zipped shapefile can actually be uploaded through Module 6's
  `/gis/upload` route against the frozen binary -- i.e. geopandas (and
  its own native GDAL/PROJ dependencies: fiona/pyogrio/pyproj/shapely)
  actually IMPORTS and WORKS inside the frozen build, not just inside
  this sandbox's own unfrozen `pytest` process. This is the exact gap a
  real user hit on a real Windows build (the frozen exe's `import
  geopandas` raised `ImportError` -- caught by webapp/app.py's generic
  "needs the Desktop app, not available on Android" handler, which is
  wrong on Desktop: it mistook a packaging bug for an expected Android
  limitation) that `test_real_pyinstaller_build_serves_a_real_page`
  alone never exercised, because hitting `/` needs none of Module 6's
  geopandas-dependent code to run at all.

The only thing this CANNOT prove without a real Windows machine is the
native window itself (pywebview's WebView2 integration) -- see
docs/DESKTOP_APP.md for what that still needs. PyInstaller does not
cross-compile, so this sandbox's own run of this file builds and
exercises a real LINUX binary; the Windows CI job
(.github/workflows/windows-build.yml) runs this exact same test again
on a real `windows-latest` machine, which is what actually proves the
Windows packaging gap this file's second test guards against is fixed.

Skipped entirely if PyInstaller isn't installed, so this never blocks a
normal `pytest` run in an environment that hasn't set it up.
"""
import http.cookiejar
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("PyInstaller")
gpd = pytest.importorskip("geopandas")
from shapely.geometry import Polygon  # noqa: E402

FIELDCAPTURE_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = FIELDCAPTURE_ROOT / "desktop" / "launcher.spec"


def _zipped_shapefile_bytes(tmp_path, epsg=32621) -> bytes:
    """A real zipped shapefile (.shp+.shx+.dbf+.prj), the exact format
    Module 6's upload form asks a geologist for -- built with the same
    geopandas/shapely this frozen binary itself needs to read it back,
    not a hand-crafted fake."""
    build_dir = tmp_path / f"shp_{uuid.uuid4().hex[:8]}"
    build_dir.mkdir()
    boundary = Polygon([(229200, 699500), (231700, 700100), (232100, 697600), (229000, 696900)])
    gpd.GeoDataFrame({"n": ["boundary"]}, geometry=[boundary], crs=f"EPSG:{epsg}").to_file(build_dir / "boundary.shp")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for f in build_dir.iterdir():
            zf.write(f, f.name)
    return buf.getvalue()


def _post_multipart_upload(
    opener, url: str, fields: dict, file_field: str, filename: str, file_bytes: bytes,
) -> tuple[int, bytes, str | None]:
    """A plain `urllib`-only multipart/form-data POST -- no `requests`
    dependency needed just for this one test. `opener` carries a shared
    cookie jar so Flask's `flash()` session cookie (set on this
    response) can be read back on the follow-up GET -- without it, the
    redirect target would never show the flashed success/error message
    at all, since a bare `urllib.request.urlopen` call drops cookies."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: application/zip\r\n\r\n".encode() + file_bytes + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        resp = opener.open(req, timeout=10)
        return resp.status, resp.read(), resp.geturl()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.geturl()


@pytest.mark.slow
def test_real_pyinstaller_build_serves_a_real_page(tmp_path):
    dist_dir = tmp_path / "dist"
    work_dir = tmp_path / "work"

    result = subprocess.run(
        [
            sys.executable, "-m", "PyInstaller", str(SPEC_PATH), "--noconfirm",
            "--distpath", str(dist_dir), "--workpath", str(work_dir),
        ],
        cwd=str(FIELDCAPTURE_ROOT),
        capture_output=True,
        text=True,
        # 180 s was enough before the Alluvial Prospectivity module's
        # scikit-learn/SciPy/xgboost stack joined the bundle.
        timeout=900,
    )
    assert result.returncode == 0, f"PyInstaller build failed:\n{result.stdout}\n{result.stderr}"

    exe_name = "FieldCapture.exe" if sys.platform == "win32" else "FieldCapture"
    exe = dist_dir / "FieldCapture" / exe_name
    assert exe.exists(), f"built executable not found at {exe}"

    proc_env = dict(os.environ)
    # See desktop/launcher.py's own comment on this flag: this sandbox
    # has no GTK/QT, so without it `webview.start()` crashes the whole
    # process moments after Flask reports it's up -- a real but
    # unrelated race this test's own HTTP checks below should not be at
    # the mercy of. The real shipped app never sets this.
    proc_env["FIELDCAPTURE_SKIP_NATIVE_WINDOW"] = "1"
    proc = subprocess.Popen(
        [str(exe)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=proc_env,
    )
    lines: list[str] = []

    def _read_output():
        for line in proc.stdout:
            lines.append(line)

    reader = threading.Thread(target=_read_output, daemon=True)
    reader.start()

    try:
        port = None
        deadline = time.time() + 30
        while time.time() < deadline and port is None:
            for line in lines:
                m = re.search(r"Running on http://127\.0\.0\.1:(\d+)", line)
                if m:
                    port = int(m.group(1))
                    break
            if port is None:
                time.sleep(0.2)

        assert port is not None, f"server never reported a port; output so far:\n{''.join(lines)}"

        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read()
        assert b"FieldCapture" in body
        assert b"No pits yet" in body

        # The real gap a user hit on a real Windows build: Module 6's
        # `import geopandas` (and its own native fiona/pyogrio/pyproj/
        # shapely dependencies) failing to IMPORT inside the frozen
        # binary, not just something the unfrozen `pytest` process never
        # needed to prove. Uploading a real zipped shapefile exercises
        # that exact import, for real, inside the frozen app.
        cookiejar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookiejar))
        zip_bytes = _zipped_shapefile_bytes(tmp_path)
        status, resp_body, _ = _post_multipart_upload(
            opener, f"http://127.0.0.1:{port}/gis/upload",
            fields={"project": "ASUNAFU", "purpose": "boundary"},
            file_field="file", filename="boundary.zip", file_bytes=zip_bytes,
        )
        assert status == 200, f"upload round-trip failed (HTTP {status}):\n{resp_body.decode(errors='replace')}"
        text = resp_body.decode(errors="replace")
        assert "isn't available on Android" not in text, (
            "geopandas failed to import inside the frozen binary -- a real packaging gap, "
            "not an expected Android limitation (see docs/DESKTOP_APP.md)"
        )
        assert "not a valid zip file" not in text
        assert "Could not use that file" not in text
        # display_name is the UPLOADED zip's own stem ("boundary.zip" -> "boundary"),
        # not the zip's full filename -- webapp/app.py's gis_upload route sets it
        # from Path(upload.filename).stem.
        assert ">boundary<" in text, f"uploaded layer not shown as catalogued:\n{text}"
        assert "EPSG:32621" in text, f"uploaded layer's own CRS not detected/shown:\n{text}"

        # Alluvial Prospectivity Mapping: webapp/app.py mounts it behind an
        # ImportError guard, so a build that missed scikit-learn, SciPy or
        # one of the module's own files would still serve "/" -- without
        # the module. Check its pages, its menu, and its self-test, which
        # imports every engine library, writes GeoTIFF/GeoPackage/shapefile
        # and PDF/DOCX files, and fits all 14 algorithms inside this binary.
        home = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read()
        assert b"/alluvial-prospectivity/" in home, "Prospectivity menu missing from the frozen app's top bar"
        ap = urllib.request.urlopen(f"http://127.0.0.1:{port}/alluvial-prospectivity/", timeout=10).read()
        assert b"Alluvial Prospectivity Mapping" in ap
        guide = urllib.request.urlopen(f"http://127.0.0.1:{port}/alluvial-prospectivity/guide", timeout=10).read()
        assert b"Dog-mating" in guide
        selftest = json.loads(urllib.request.urlopen(
            f"http://127.0.0.1:{port}/alluvial-prospectivity/selftest.json", timeout=300).read())
        failed = {k: v["detail"] for k, v in selftest["checks"].items() if not v["ok"] and not v.get("optional")}
        assert selftest["ok"] and not failed, f"module self-test failed inside the frozen app: {failed}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(dist_dir, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)
