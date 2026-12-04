"""
The exact same real regression class as tests/test_android_import_
safety.py (see its own docstring) -- but for gempy specifically, the
one new heavy dependency this session's own gempy-based 3D drillhole
overhaul (core/geomodel_3d.py) adds. Android's requirements-android.txt
deliberately never installs gempy, gempy_engine, or the numpy stack
beneath them. This test is NON-NEGOTIABLE given this app's own real
history of this exact class of regression (see test_android_import_
safety.py) -- it must keep passing for every future change to
core/geomodel_3d.py or webapp/app.py's own drillhole-3d route.

Runs in a REAL SUBPROCESS, not in-process, for the same reason
test_android_import_safety.py does: by the time this test file runs
inside a shared pytest session, gempy/numpy are almost certainly
already sitting in `sys.modules` from some earlier, unrelated test's
own import -- which would make an in-process `sys.modules` check
meaningless.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

FIELDCAPTURE_ROOT = Path(__file__).resolve().parent.parent

_SCRIPT = textwrap.dedent(
    """
    import datetime as dt
    import sys
    sys.modules["gempy"] = None
    sys.modules["gempy_engine"] = None
    sys.modules["numpy"] = None

    import webapp.app
    import core.geomodel_3d
    from core.models import IntervalInput, PitHeader
    from db.repository import Repository

    app = webapp.app.create_app(":memory:")
    app.testing = True
    with app.test_client() as c:
        resp = c.get("/")
        assert resp.status_code == 200, f"GET / failed: {resp.status_code}"
        resp2 = c.get("/drillhole-3d")
        assert resp2.status_code == 200, f"GET /drillhole-3d failed: {resp2.status_code}"

    # Directly prove core.geomodel_3d's own Desktop-only contract: with
    # real data that WOULD build a real wireframe, the only failure is a
    # real, catchable ImportError at the point gempy is actually needed
    # (never a crash at module-import time, and never numpy being
    # needed just to reach that point).
    repo = Repository(":memory:")
    repo.add_project("Puruni 3 Blocks", "PRN")
    repo.add_prospect("J87-1", "Puruni 3 Blocks")
    for i in range(1, 5):
        pit_id = f"PRN{i:03d}"
        repo.create_pit(PitHeader(
            pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=6.0, planned_intervals=3,
            easting=500000 + i * 20, northing=6000000, rl=100.0, logger="Test", date=dt.date(2026, 1, 1),
            landform="alluvial", comments="washing completed",
        ))
        for seq, from_m, to_m, zone, grade in [
            (1, 0.0, 2.0, "OVERBURDEN", 0.0), (2, 2.0, 5.0, "ORE", 0.4), (3, 5.0, 6.0, "SAPROCK", 0.0),
        ]:
            repo.save_interval(IntervalInput(
                pit_id=pit_id, seq=seq, from_m=from_m, to_m=to_m, lithology="GRAVEL", color="YE",
                zone=zone, headpan_count=80, au_weight_g=grade,
            ))
    try:
        core.geomodel_3d.build_ore_zone_wireframe(repo, [f"PRN{i:03d}" for i in range(1, 5)])
        raise AssertionError("expected ImportError with gempy blocked, got no exception")
    except ImportError:
        pass
    print("OK")
    """
)


def test_webapp_app_and_geomodel_3d_import_and_serve_requests_with_gempy_unavailable():
    """Simulates Android's Chaquopy environment (no gempy, no numpy
    installed) by blocking both imports at the interpreter level, then
    confirms `webapp.app` and `core.geomodel_3d` -- the exact modules
    `android/.../server_boot.py` imports at launch, directly and
    transitively -- still import cleanly and serve real requests, and
    that `build_ore_zone_wireframe` itself fails only with a real,
    catchable `ImportError` at the point gempy is actually needed
    (exactly what webapp/app.py's own `/drillhole-3d` route already
    catches), never a crash at module-import time."""
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        cwd=str(FIELDCAPTURE_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "OK" in result.stdout
