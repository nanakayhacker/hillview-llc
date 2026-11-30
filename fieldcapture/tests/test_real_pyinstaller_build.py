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
  `webapp.app` necessarily imports it).

The only thing this CANNOT prove without a real Windows machine is the
native window itself (pywebview's WebView2 integration) -- see
docs/DESKTOP_APP.md for what that still needs.

Skipped entirely if PyInstaller isn't installed, so this never blocks a
normal `pytest` run in an environment that hasn't set it up.
"""
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("PyInstaller")

FIELDCAPTURE_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = FIELDCAPTURE_ROOT / "desktop" / "launcher.spec"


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
        timeout=180,
    )
    assert result.returncode == 0, f"PyInstaller build failed:\n{result.stdout}\n{result.stderr}"

    exe_name = "FieldCapture.exe" if sys.platform == "win32" else "FieldCapture"
    exe = dist_dir / "FieldCapture" / exe_name
    assert exe.exists(), f"built executable not found at {exe}"

    proc = subprocess.Popen(
        [str(exe)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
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
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(dist_dir, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)
