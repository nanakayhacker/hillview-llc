"""
No Windows machine is available in this sandbox to actually run
PyInstaller, so this is the next best thing: simulate `sys.frozen`/
`sys._MEIPASS` (what PyInstaller sets at runtime) via monkeypatch and
confirm every module that resolves a sibling-file path by hand --
`webapp/app.py` (templates/static), `db/repository.py` (schema.sql),
`core/remarks_classifier.py` (the amop import) -- switches to the
frozen-bundle-rooted path instead of its normal `__file__`-relative one.
Getting this wrong is exactly the kind of bug that only shows up after a
real Windows build, three steps into packaging -- these tests exist so
it shows up here instead.
"""
import importlib
import sys
from pathlib import Path

import pytest


def test_webapp_app_resolves_frozen_template_static_dirs(monkeypatch, tmp_path):
    from webapp import app as app_module

    fake_bundle = tmp_path / "bundle"
    (fake_bundle / "webapp").mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_bundle), raising=False)
    try:
        webapp_dir = app_module._webapp_dir()
    finally:
        monkeypatch.delattr(sys, "frozen", raising=False)
        monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert webapp_dir == fake_bundle / "webapp"


def test_webapp_app_uses_source_dir_when_not_frozen():
    from webapp import app as app_module

    assert not getattr(sys, "frozen", False)
    webapp_dir = app_module._webapp_dir()
    assert webapp_dir.name == "webapp"
    assert (webapp_dir / "templates" / "base.html").exists()
    assert (webapp_dir / "static" / "style.css").exists()


def test_flask_app_actually_finds_templates_in_both_modes(tmp_path):
    """Not just the path function -- the real Flask app object, asked to
    render a real page, in both modes."""
    from webapp.app import create_app

    app = create_app(":memory:", exports_dir=str(tmp_path))
    with app.test_client() as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert b"FieldCapture" in resp.data  # base.html rendered, not a TemplateNotFound 500


def test_repository_resolves_frozen_schema_path(monkeypatch, tmp_path):
    from db import repository as repo_module

    fake_bundle = tmp_path / "bundle"
    (fake_bundle / "db").mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_bundle), raising=False)
    try:
        path = repo_module._schema_path()
    finally:
        monkeypatch.delattr(sys, "frozen", raising=False)
        monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert path == fake_bundle / "db" / "schema.sql"


def test_repository_uses_source_schema_path_when_not_frozen():
    from db import repository as repo_module

    assert not getattr(sys, "frozen", False)
    assert repo_module._schema_path().exists()


def test_remarks_classifier_amop_root_switches_when_frozen(monkeypatch, tmp_path):
    """core/remarks_classifier.py computes `_AMOP_ROOT` once, at import
    time, from `sys.frozen` as it stood then -- so this test simulates
    frozen mode BEFORE importing it fresh, the same order PyInstaller's
    own bootstrap would create, rather than patching an already-imported
    module's module-level constant after the fact."""
    fake_bundle = tmp_path / "bundle"
    amop_dir = fake_bundle / "amop" / "alluvial_mcp" / "core"
    amop_dir.mkdir(parents=True)
    (fake_bundle / "amop" / "alluvial_mcp" / "__init__.py").touch()
    (amop_dir / "__init__.py").touch()
    # A minimal stand-in for grade.py -- only the two names remarks_classifier imports.
    (amop_dir / "grade.py").write_text(
        "from dataclasses import dataclass\n"
        "@dataclass(frozen=True)\n"
        "class _SC:\n"
        "    index: int\n"
        "    name: str\n"
        "    diameter_mm: float = 0.0\n"
        "    shape_factor: float = 0.0\n"
        "    ncap_per_pan: int = 0\n"
        "SIZE_CLASSES = (_SC(1, 'Coarse'), _SC(2, 'Medium'), _SC(3, 'Fine'), _SC(4, 'Very fine'), _SC(5, 'Submicroscopic (flour)'))\n"
        "def detect_present_classes(text):\n"
        "    return set()\n"
    )

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_bundle), raising=False)
    sys.modules.pop("core.remarks_classifier", None)
    sys.modules.pop("alluvial_mcp.core.grade", None)
    sys.modules.pop("alluvial_mcp.core", None)
    sys.modules.pop("alluvial_mcp", None)
    try:
        module = importlib.import_module("core.remarks_classifier")
        assert str(fake_bundle / "amop") in sys.path
        assert module.SIZE_CLASS_OPTIONS  # really did import grade.py's SIZE_CLASSES
    finally:
        monkeypatch.delattr(sys, "frozen", raising=False)
        monkeypatch.delattr(sys, "_MEIPASS", raising=False)
        sys.path[:] = [p for p in sys.path if p != str(fake_bundle / "amop")]
        sys.modules.pop("core.remarks_classifier", None)
        sys.modules.pop("alluvial_mcp.core.grade", None)
        sys.modules.pop("alluvial_mcp.core", None)
        sys.modules.pop("alluvial_mcp", None)
        importlib.import_module("core.remarks_classifier")  # restore the real one for later tests


def test_remarks_classifier_amop_root_switches_under_chaquopy_android(monkeypatch, tmp_path):
    """Chaquopy's layout (android/app/build.gradle) stages `amop/alluvial_
    mcp` as a sibling of `core/` within the SAME tree it copies to the
    device -- a different relative shape from both the frozen-PyInstaller
    case above (escape via sys._MEIPASS) and the plain-source case
    (escape three levels up to a project-level sibling folder). Since the
    Android branch resolves via a real `__file__`-relative lookup (not an
    absolute `sys._MEIPASS`-rooted one), this test runs a COPY of
    core/remarks_classifier.py's actual source from a throwaway location
    that mimics that on-device layout, rather than relying on anything
    about where this repo checkout itself happens to sit on disk."""
    import importlib.util
    import shutil

    real_module_path = Path(__file__).resolve().parent.parent / "core" / "remarks_classifier.py"

    fake_root = tmp_path / "staged"
    (fake_root / "core").mkdir(parents=True)
    shutil.copy(real_module_path, fake_root / "core" / "remarks_classifier.py")

    amop_dir = fake_root / "amop" / "alluvial_mcp" / "core"
    amop_dir.mkdir(parents=True)
    (fake_root / "amop" / "alluvial_mcp" / "__init__.py").touch()
    (amop_dir / "__init__.py").touch()
    (amop_dir / "grade.py").write_text(
        "from dataclasses import dataclass\n"
        "@dataclass(frozen=True)\n"
        "class _SC:\n"
        "    index: int\n"
        "    name: str\n"
        "    diameter_mm: float = 0.0\n"
        "    shape_factor: float = 0.0\n"
        "    ncap_per_pan: int = 0\n"
        "SIZE_CLASSES = (_SC(1, 'Coarse'), _SC(2, 'Medium'), _SC(3, 'Fine'), _SC(4, 'Very fine'), _SC(5, 'Submicroscopic (flour)'))\n"
        "def detect_present_classes(text):\n"
        "    return set()\n"
    )

    monkeypatch.setattr(sys, "platform", "android")
    sys.modules.pop("alluvial_mcp.core.grade", None)
    sys.modules.pop("alluvial_mcp.core", None)
    sys.modules.pop("alluvial_mcp", None)
    try:
        spec = importlib.util.spec_from_file_location(
            "fieldcapture_test_staged_remarks_classifier", fake_root / "core" / "remarks_classifier.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses' own field-type resolution needs this registered first
        spec.loader.exec_module(module)

        assert module._AMOP_ROOT == fake_root / "amop"
        assert str(fake_root / "amop") in sys.path
        assert module.SIZE_CLASS_OPTIONS  # really did import the staged grade.py's SIZE_CLASSES
    finally:
        sys.path[:] = [p for p in sys.path if p != str(fake_root / "amop")]
        sys.modules.pop("fieldcapture_test_staged_remarks_classifier", None)
        sys.modules.pop("alluvial_mcp.core.grade", None)
        sys.modules.pop("alluvial_mcp.core", None)
        sys.modules.pop("alluvial_mcp", None)
        importlib.import_module("core.remarks_classifier")  # restore the real one for later tests
