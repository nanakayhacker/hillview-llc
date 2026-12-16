"""Desktop entry point: runs the Flask app (webapp/app.py -- the SAME app
the Android build points its WebView at, nothing reimplemented here) in a
background thread, then shows it in its own native window via pywebview
instead of a browser tab. This is what build_windows.bat packages into a
single app folder with PyInstaller.

Running this file directly (`python desktop/launcher.py`) also works for
testing before building the .exe -- the one difference is that a
frozen build also has to find its own data files (templates, schema.sql,
the small amop import) inside the bundle rather than next to this
module's own `__file__`; see the matching comments in webapp/app.py,
db/repository.py and core/remarks_classifier.py.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
import urllib.request


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _project_root() -> str:
    """The folder that holds webapp/, core/, db/ -- whether running from
    source or from inside a PyInstaller-frozen bundle."""
    if getattr(sys, "frozen", False):
        return sys._MEIPASS  # type: ignore[attr-defined]
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _data_dir() -> str:
    """Saved pits/blocks/exports live under the user's own home directory,
    in a DIFFERENTLY NAMED folder from build_windows.bat's own
    `%LOCALAPPDATA%\\FieldCapture` scratch space (venv/dist/work) --
    deliberately, not just incidentally: `uninstall_windows.bat` removes
    that scratch folder's subfolders, and a future edit to it that
    simplified to one `rd /s /q` on the whole thing would otherwise wipe
    a geologist's already-captured data along with the build junk. Same
    separation the betpredictor project's own build already makes
    (`%LOCALAPPDATA%\\AgenticBetPredictor` for its build, `~/.betpredictor`
    for its data) -- followed here, not reinvented."""
    data_dir = os.path.join(os.path.expanduser("~"), ".fieldcapture")
    os.makedirs(data_dir, exist_ok=True)
    return data_dir


def _run_flask_server(port: int) -> None:
    sys.path.insert(0, _project_root())
    from webapp.app import create_app

    data_dir = _data_dir()
    app = create_app(
        db_path=os.path.join(data_dir, "fieldcapture.db"),
        exports_dir=os.path.join(data_dir, "exports"),
        # Same reasoning as exports_dir just above: uploaded GIS layers and
        # generated maps are the geologist's own data, not build output --
        # they must live under ~/.fieldcapture/, never inside the frozen
        # bundle itself (which create_app's own default would otherwise
        # resolve to; see webapp/app.py's DEFAULT_LAYERS_DIR).
        layers_dir=os.path.join(data_dir, "gis_layers"),
    )
    # threaded=True: safety here comes from db/repository.py's own RLock
    # around every public Repository call, not from Werkzeug serialising
    # requests -- see that module's `_locked` decorator and its docstring
    # for why (this is the exact bug a real dev-server run caught during
    # Phase 2, before packaging ever made it unavoidable).
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)


def _wait_for_server(port: int, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}"
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=1)
            return True
        except Exception:
            time.sleep(0.3)
    return False


def _enable_downloads(webview_module) -> None:
    """pywebview defaults `settings["ALLOW_DOWNLOADS"]` to False, so every
    report/export route in webapp/app.py (any Content-Disposition:
    attachment response) is silently refused instead of triggering the
    native window's own Save As dialog -- confirmed real bug report
    ("reporting files cannot be downloaded into the computer's own
    Downloads folder"), not a hypothetical. Factored out of `main` so it
    can be verified against the real `webview` module without opening a
    native window."""
    webview_module.settings["ALLOW_DOWNLOADS"] = True


def main() -> None:
    port = _find_free_port()
    server_thread = threading.Thread(target=_run_flask_server, args=(port,), daemon=True)
    server_thread.start()

    if not _wait_for_server(port):
        raise RuntimeError(
            "FieldCapture's local server did not start in time. "
            "Try running `python -m webapp.app` directly to see the error."
        )

    if os.environ.get("FIELDCAPTURE_SKIP_NATIVE_WINDOW") == "1":
        # Test-harness-only escape hatch (tests/test_real_pyinstaller_
        # build.py): a headless Linux sandbox has no GTK/QT, so
        # `webview.start()` below always raises and brings down this
        # whole process (a daemon thread dies with it) -- a real,
        # pre-existing race against whatever HTTP check a test makes
        # right after seeing Flask's own "Running on ..." line, with
        # NOTHING to do with Flask/webapp.app itself. Skipping straight
        # to just keeping the server thread alive here lets a test
        # verify the bundled Flask app for real (including routes that
        # actually exercise geopandas, Module 6's own real packaging
        # gap found on a real Windows build) without that unrelated
        # race. Never set by the real shipped app -- a geologist always
        # gets the native window below.
        server_thread.join()
        return

    try:
        import webview

        _enable_downloads(webview)
        webview.create_window(
            "FieldCapture",
            f"http://127.0.0.1:{port}",
            width=1280,
            height=860,
            min_size=(900, 600),
        )
        webview.start()
    except Exception as exc:  # noqa: BLE001 -- any failure to open the native window
        _open_in_browser_instead(port, server_thread, exc)


def _open_in_browser_instead(port: int, server_thread: threading.Thread, exc: BaseException) -> None:
    """The native window could not start (for example .NET refused to load pythonnet's assembly; see
    rthook_windows_paths.py point 3). The app still works in the default browser, so it opens there instead of
    stopping with a traceback. The reason is written to ~/.fieldcapture/window_error.txt. On Windows a message box
    explains this, and pressing OK closes FieldCapture, so no server is left running unseen."""
    import traceback
    import webbrowser

    url = f"http://127.0.0.1:{port}"
    log = os.path.join(_data_dir(), "window_error.txt")
    try:
        with open(log, "w", encoding="utf-8") as f:
            f.write(f"The FieldCapture window could not open, so FieldCapture opened in the browser at {url}.\n")
            f.write(f"Start-up fixes: {os.environ.get('FIELDCAPTURE_STARTUP_FIXES', '')}\n\n")
            f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    except OSError:
        pass
    webbrowser.open(url)
    if sys.platform == "win32":
        import ctypes
        text = (
            "FieldCapture's own window could not open on this computer, so FieldCapture has opened in your web "
            f"browser instead ({url}). Everything works the same there.\n\n"
            "Keep this message open while you work. Press OK to close FieldCapture.\n\n"
            "Usual cause: Windows marked the app's files as downloaded from the internet. To get the app window "
            "back, close FieldCapture, right-click the downloaded zip, choose Properties, tick Unblock, press OK, "
            "and extract the zip again.\n\n"
            f"Details: {log}"
        )
        ctypes.windll.user32.MessageBoxW(None, text, "FieldCapture", 0x40 | 0x40000)  # information, topmost
        return
    print(f"The native window could not open ({exc}); FieldCapture is running at {url}", file=sys.stderr)
    server_thread.join()


if __name__ == "__main__":
    main()
