"""
desktop/launcher.py isn't on the normal `core`/`db`/`webapp` import path
(by design -- it's a standalone entry point PyInstaller builds from, not
a package other code imports), so these tests load it by file path, the
same way Python itself runs it. Covers everything testable without a
real Windows machine or display: port/server-wait plumbing and the
frozen-vs-source path resolution. The actual pywebview window is not
exercised here (and can't be, from a headless Linux sandbox) -- see
docs/DESKTOP_APP.md for what still needs confirming on a real machine.
"""
import importlib.util
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

LAUNCHER_PATH = Path(__file__).resolve().parent.parent / "desktop" / "launcher.py"


def _load_launcher():
    spec = importlib.util.spec_from_file_location("fieldcapture_desktop_launcher", LAUNCHER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_enable_downloads_turns_on_pywebviews_own_download_setting():
    """Real bug report: report/export downloads silently did nothing in
    the Windows app. Root cause, confirmed directly against the real
    `webview` package: `webview.settings["ALLOW_DOWNLOADS"]` defaults to
    False, so pywebview refuses every Content-Disposition: attachment
    response instead of showing its native Save As dialog. This asserts
    the fix against the real dependency, not a stand-in.

    `pywebview` is `win32`-only in requirements.txt (see its own comment),
    so this skips rather than fails on the Linux/macOS CI jobs where it's
    never installed -- the Windows CI job (windows-build.yml) still runs
    it for real."""
    webview = pytest.importorskip("webview")
    launcher = _load_launcher()

    webview.settings["ALLOW_DOWNLOADS"] = False  # the real, confirmed default
    launcher._enable_downloads(webview)
    assert webview.settings["ALLOW_DOWNLOADS"] is True


def test_find_free_port_returns_a_bindable_port():
    launcher = _load_launcher()
    port = launcher._find_free_port()
    assert 1024 < port < 65536
    # must really be free -- bind it ourselves to prove it
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", port))


def test_project_root_is_the_fieldcapture_directory_when_not_frozen():
    launcher = _load_launcher()
    assert not getattr(sys, "frozen", False)
    root = Path(launcher._project_root())
    assert (root / "webapp" / "app.py").exists()
    assert (root / "db" / "schema.sql").exists()


def test_project_root_uses_meipass_when_frozen(monkeypatch, tmp_path):
    launcher = _load_launcher()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    try:
        assert launcher._project_root() == str(tmp_path)
    finally:
        monkeypatch.delattr(sys, "frozen", raising=False)
        monkeypatch.delattr(sys, "_MEIPASS", raising=False)


def test_data_dir_is_outside_the_app_folder_and_gets_created(monkeypatch, tmp_path):
    launcher = _load_launcher()
    fake_home = tmp_path / "home"
    monkeypatch.setattr(launcher.os.path, "expanduser", lambda p: str(fake_home) if p == "~" else p)
    data_dir = Path(launcher._data_dir())
    assert data_dir == fake_home / ".fieldcapture"
    assert data_dir.exists()  # created, not just computed
    # a second call must not fail on an already-existing directory
    assert Path(launcher._data_dir()) == data_dir


def test_data_dir_is_named_differently_from_the_build_scratch_folder():
    """build_windows.bat's own scratch space is `%LOCALAPPDATA%\\
    FieldCapture` (venv/dist/work) -- live data must NOT share that name,
    or a future `rd /s /q` on the whole scratch folder (uninstall_windows.bat
    only removes its subfolders today, deliberately) would destroy
    captured field data along with build junk."""
    launcher = _load_launcher()
    data_dir = Path(launcher._data_dir())
    assert data_dir.name != "FieldCapture"


def test_wait_for_server_detects_a_real_local_server():
    launcher = _load_launcher()

    port = launcher._find_free_port()
    import http.server

    class _OkHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 -- http.server's own naming convention
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):  # quiet the test output
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", port), _OkHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        assert launcher._wait_for_server(port, timeout=5.0) is True
    finally:
        httpd.shutdown()


def test_wait_for_server_times_out_if_nothing_is_listening():
    launcher = _load_launcher()
    port = launcher._find_free_port()  # confirmed free; nothing binds it
    start = time.time()
    assert launcher._wait_for_server(port, timeout=1.0) is False
    assert time.time() - start < 3.0  # actually respects the timeout, doesn't hang


def test_run_flask_server_is_reachable_end_to_end(monkeypatch, tmp_path):
    """The real integration: _run_flask_server starts the actual
    webapp.app Flask app (not a stand-in) on a background thread, and a
    plain HTTP GET gets back the real dashboard page -- the same
    cross-thread path desktop packaging and the Android WebView both
    rely on."""
    launcher = _load_launcher()
    fake_home = tmp_path / "home"
    monkeypatch.setattr(launcher.os.path, "expanduser", lambda p: str(fake_home) if p == "~" else p)

    port = launcher._find_free_port()
    thread = threading.Thread(target=launcher._run_flask_server, args=(port,), daemon=True)
    thread.start()
    assert launcher._wait_for_server(port, timeout=15.0) is True

    import urllib.request

    body = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read()
    assert b"FieldCapture" in body
    assert (fake_home / ".fieldcapture" / "fieldcapture.db").exists()
