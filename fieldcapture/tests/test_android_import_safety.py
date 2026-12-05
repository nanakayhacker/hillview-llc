"""
Real bug, reported directly by a user screenshot: the Android app
failed to start at all -- "ModuleNotFoundError: No module named
'numpy'", raised from inside `java.chaquopy.import_override`, before a
single request was ever served. Root cause: `core/geostatistics.py`
(Module 4B) has a real, substantial `import numpy as np` at its own
module top; `core/mre_geospatial.py` used to import names from it at
ITS OWN module top too; and `webapp/app.py` imports names from
`core.mre_geospatial` at ITS OWN top -- so merely importing
`webapp.app` (which `android/.../server_boot.py` does unconditionally
at Android app launch) pulled in numpy eagerly, which
`requirements-android.txt` deliberately does not install (same
reasoning as geopandas/rasterio/shapely/fiona/pyproj -- Module 4B's own
boundary-polygon upload step is Desktop-only regardless).

Fixed by making `core/mre_geospatial.py`'s own import of
`core.geostatistics` lazy -- done only inside the two functions that
actually construct/call its names at runtime (`samples_from_pits`,
`estimate_target`) -- the same lazy-import pattern core/gis.py and
core/mapping.py already use for geopandas/rasterio/shapely, for exactly
this reason.

This test runs in a REAL SUBPROCESS, not in-process, because by the
time this test file itself runs inside a shared pytest session, numpy
is almost certainly already sitting in `sys.modules` from some earlier,
unrelated test's own import of geopandas -- which would make an
in-process `sys.modules`/`sys.meta_path` check meaningless. A fresh
interpreter, with numpy's own import deliberately blocked via a
`sys.meta_path` hook (simulating Android's Chaquopy environment, which
genuinely has no numpy installed), is the only way to actually prove
`webapp.app` doesn't need it just to import and create an app.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

FIELDCAPTURE_ROOT = Path(__file__).resolve().parent.parent

_SCRIPT = textwrap.dedent(
    """
    import sys

    # Setting a module to None in sys.modules is the standard, reliable
    # way to force `import numpy` to raise ImportError -- a custom
    # sys.meta_path finder using the legacy find_module()/load_module()
    # protocol (PEP 302) was tried first and silently did NOT work: that
    # protocol was removed from CPython's real import machinery in 3.12,
    # so it never actually intercepted anything, and this test passed
    # even with the bug it's meant to catch still present -- confirmed
    # directly by reverting the fix and seeing it pass regardless.
    sys.modules["numpy"] = None

    import webapp.app

    app = webapp.app.create_app(":memory:")
    app.testing = True
    with app.test_client() as c:
        resp = c.get("/")
        assert resp.status_code == 200, f"GET / failed: {resp.status_code}"
        resp2 = c.get("/mre-targets")
        assert resp2.status_code == 200, f"GET /mre-targets failed: {resp2.status_code}"
    print("OK")
    """
)


def test_webapp_app_imports_and_serves_requests_with_numpy_unavailable():
    """Simulates Android's Chaquopy environment (no numpy installed) by
    blocking the import at the interpreter level, then confirms
    `webapp.app` -- the exact module `android/.../server_boot.py`
    imports at launch -- still imports cleanly and serves real
    requests. A regression here means the Android app fails to start
    at all, the same way `tests/test_real_pyinstaller_build.py` guards
    the equivalent Windows packaging gap."""
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        cwd=str(FIELDCAPTURE_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "OK" in result.stdout


_AI_ASSISTANT_SCRIPT = textwrap.dedent(
    """
    import sys

    for name in ("numpy", "geopandas", "shapely", "gempy"):
        sys.modules[name] = None

    import core.ai_assistant

    assert core.ai_assistant.DEFAULT_AI_MODEL
    assert "list_pits" in core.ai_assistant.TOOL_REGISTRY
    print("OK")
    """
)


def test_core_ai_assistant_imports_cleanly_with_every_geospatial_dependency_blocked():
    """Feature 4a's `core/ai_assistant.py` is pure stdlib (`urllib.request`
    only) by design -- unlike the rest of `core/`, it needs no lazy-import
    discipline because it has no numpy/geopandas/shapely/gempy dependency
    at all. Blocks all four the same way the test above blocks numpy
    alone, and confirms the module still imports and its registry is
    still usable."""
    result = subprocess.run(
        [sys.executable, "-c", _AI_ASSISTANT_SCRIPT],
        cwd=str(FIELDCAPTURE_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "OK" in result.stdout
