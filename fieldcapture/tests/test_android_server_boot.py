"""
No Android device or emulator is available in this sandbox, so the Java
side of android/ (MainActivity.java, Chaquopy itself) can't be exercised
here. But android/app/src/main/python/server_boot.py is plain Python with
no Android-specific imports -- it only ever receives a plain string
(`data_dir`) from MainActivity's `getFilesDir().getAbsolutePath()` -- so
its actual logic (port fallback, binding, wiring data_dir into
create_app(), surviving an already-running server) is fully testable
directly, on a background thread, the same way desktop/launcher.py's
_run_flask_server is tested.
"""
import importlib.util
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

SERVER_BOOT_PATH = (
    Path(__file__).resolve().parent.parent / "android" / "app" / "src" / "main" / "python" / "server_boot.py"
)


@pytest.fixture
def server_boot(monkeypatch):
    """A fresh module object each test -- server_boot.py keeps its
    started-server state in module globals, so tests must not share one
    import the way a normal `import server_boot` would."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    spec = importlib.util.spec_from_file_location("fieldcapture_test_server_boot", SERVER_BOOT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    if module._server is not None:
        module._server.shutdown()


def _wait_for(port: int, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)
            return True
        except Exception:
            time.sleep(0.2)
    return False


def test_start_serves_the_real_app_and_writes_data_under_data_dir(server_boot, tmp_path):
    port = server_boot.start(str(tmp_path))
    assert port > 0
    assert server_boot.last_error() == ""
    assert _wait_for(port)

    body = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read()
    assert b"FieldCapture" in body
    assert (tmp_path / "fieldcapture.db").exists()
    assert not (tmp_path / "exports").exists()  # exports/ is created lazily, only when export_all actually runs


def test_start_is_idempotent_across_activity_recreation(server_boot, tmp_path):
    """MainActivity can be destroyed and recreated (e.g. on rotation) and
    calls `start()` again each time -- must return the SAME port and must
    not spin up a second server."""
    port1 = server_boot.start(str(tmp_path))
    thread1 = server_boot._thread
    port2 = server_boot.start(str(tmp_path))
    assert port1 == port2
    assert server_boot._thread is thread1  # same server, not a new one


def test_start_falls_back_to_the_next_port_when_the_preferred_one_is_busy(server_boot, tmp_path):
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", server_boot.PORT))
    blocker.listen(1)
    try:
        port = server_boot.start(str(tmp_path))
        assert port > server_boot.PORT
        assert port in server_boot._PORTS
    finally:
        blocker.close()


def test_last_error_is_empty_before_anything_runs(server_boot):
    assert server_boot.last_error() == ""


def test_start_without_data_dir_falls_back_to_create_apps_own_default(server_boot, monkeypatch, tmp_path):
    """Only exercised for ad-hoc testing -- MainActivity always passes a
    real data_dir in production -- but must not crash if called bare.
    webapp.app's own default paths are repo-relative (`__file__`-based,
    not cwd-relative), so they're redirected into tmp_path here too,
    rather than letting this test write a stray fieldcapture.db into the
    real checkout."""
    from webapp import app as webapp_app_module

    monkeypatch.setattr(webapp_app_module, "DEFAULT_DB_PATH", tmp_path / "fieldcapture.db")
    monkeypatch.setattr(webapp_app_module, "DEFAULT_EXPORTS_DIR", tmp_path / "exports")

    port = server_boot.start("")
    assert port > 0
    assert _wait_for(port)
    assert (tmp_path / "fieldcapture.db").exists()
