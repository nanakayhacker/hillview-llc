"""Entry point MainActivity calls into via Chaquopy -- starts the SAME
Flask app webapp/app.py defines (nothing reimplemented here), bound to
loopback only, on a background thread, so the WebView has something to
load by the time the Activity shows it.

Not part of the fieldcapture package itself: this file is purely the
Android launcher's own glue, with nothing in it the desktop build or the
standalone Flask app's own tests need to know about. Adapted from the
betpredictor project's own server_boot.py (same author, same proven
pattern for the same problem); the "warmup" step that project does after
starting (pre-running an expensive first calculation) is dropped here --
FieldCapture has no equivalent one-off cost, just a small SQLite schema
init that `create_app()` already does synchronously and fast.

Two things this does differently from a bare `app.run()` in a thread:

* The socket is bound HERE, on the calling thread, via werkzeug's
  `make_server`, not inside the background thread. A bind failure (port
  already taken, or the OS refusing the socket) therefore surfaces
  immediately as a recorded reason (`last_error()`), instead of dying
  silently in a thread while the WebView waits for a server that will
  never answer.
* If the preferred port is busy, the next few are tried.
* The Flask app is imported inside `start()`, so an import problem is
  also recorded and shown, rather than crashing the whole app at launch.
"""
import threading
import traceback

PORT = 8765  # preferred
_PORTS = range(PORT, PORT + 11)

_thread = None
_server = None
_port = None
_error = ""


def start(data_dir: str = "") -> int:
    """Starts the backend if it is not already running. `data_dir` is the
    app's own private storage directory (MainActivity passes
    `getFilesDir().getAbsolutePath()`) -- where `fieldcapture.db` and
    exported workbooks live, kept across app updates and never touched by
    reinstalling the APK over itself (uninstalling it entirely does clear
    it, same as any other Android app's private storage). Returns the
    port it is listening on, or -1 if it could not start (the reason is
    in `last_error()`)."""
    global _thread, _server, _port, _error
    if _thread is not None and _thread.is_alive():
        return _port  # already running -- MainActivity re-created (e.g. after rotation) must not start a second server
    try:
        import os

        # Read by webapp/app.py's `except ImportError` handlers around
        # every geopandas-dependent route, so a genuinely-missing GIS
        # stack here (expected: requirements-android.txt deliberately
        # excludes it) is never confused with the same exception raised
        # by an actual Desktop packaging bug -- see that module's
        # `_is_android_runtime` and docs/GIS_MAPPING.md.
        os.environ["FIELDCAPTURE_PLATFORM"] = "android"

        from werkzeug.serving import make_server

        from webapp.app import create_app

        if data_dir:
            db_path = os.path.join(data_dir, "fieldcapture.db")
            exports_dir = os.path.join(data_dir, "exports")
            # Module 6 (GIS mapping) itself is Desktop-only -- geopandas/
            # rasterio aren't in requirements-android.txt (see docs/
            # GIS_MAPPING.md) -- but the /gis page still lists whatever
            # layers a desktop session already catalogued for this
            # project, so this still needs a real, writable path here too.
            layers_dir = os.path.join(data_dir, "gis_layers")
        else:
            db_path = None  # create_app()'s own default -- only hit if called without data_dir, e.g. ad-hoc testing
            exports_dir = None
            layers_dir = None
        app = create_app(db_path=db_path, exports_dir=exports_dir, layers_dir=layers_dir)

        server = None
        failure = None
        for candidate in _PORTS:
            try:
                # threaded=True: Flask's dev server can otherwise serialise
                # requests one at a time, which would make one slow page
                # (a large export) block every other request meanwhile --
                # safety here comes from db/repository.py's own RLock
                # around every public Repository call, not from
                # single-threaded serving (see that module's docstring).
                server = make_server("127.0.0.1", candidate, app, threaded=True)
                _port = candidate
                break
            except (OSError, SystemExit) as exc:
                # werkzeug does not always raise when a port is taken: it
                # can instead print a message and call sys.exit(1) --
                # verified directly in this sandbox (a bare `except
                # OSError` here let a SystemExit escape uncaught, which
                # propagated past this whole function and made `start()`
                # report total failure instead of trying the next port).
                failure = exc if isinstance(exc, OSError) else OSError(f"port {candidate} is already in use")
        if server is None:
            raise failure if failure is not None else OSError("no free port")
    except BaseException:  # noqa: BLE001 -- anything at all: record it, show it, never crash the launcher
        _error = traceback.format_exc()
        return -1
    _server = server
    _thread = threading.Thread(target=server.serve_forever, name="fieldcapture-server", daemon=True)
    _thread.start()
    _error = ""
    return _port


def last_error() -> str:
    """Why the last `start()` failed, as text; "" if it did not."""
    return _error
