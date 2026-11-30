"""
No Windows machine is available here to actually run PyInstaller, so this
test does the next best thing: executes `desktop/launcher.spec` as the
real Python code it is (PyInstaller spec files run as plain Python with
a handful of names -- `SPECPATH`, `Analysis`, `PYZ`, `EXE`, `COLLECT` --
injected into globals), with those names stubbed out just enough to
capture the final `datas`/`binaries` lists the spec builds, then asserts
every source path in it actually exists on this disk.

This is the one thing most likely to silently rot: a future rename of
`webapp/templates`, `db/schema.sql`, or the amop `grade.py` file would
break the real Windows build with no local signal at all otherwise --
this test turns that into an ordinary, immediate CI failure instead.
"""
from pathlib import Path

import pytest

# desktop/launcher.spec itself does `from PyInstaller.utils.hooks import
# ...` -- executing it below needs that importable, same as
# test_real_pyinstaller_build.py's own guard. Found the hard way: this
# passed locally only because PyInstaller happened to already be
# installed in that shell from earlier exploration in the same session;
# a clean CI environment (requirements.txt only installs PyInstaller on
# win32) hit a bare ModuleNotFoundError here instead of skipping.
pytest.importorskip("PyInstaller")

SPEC_PATH = Path(__file__).resolve().parent.parent / "desktop" / "launcher.spec"


class _StubAnalysis:
    def __init__(self, *args, **kwargs):
        self.pure = []
        self.scripts = []
        self.binaries = kwargs.get("binaries", [])
        self.datas = kwargs.get("datas", [])


def _exec_spec_and_capture_datas() -> tuple[list[tuple], list[tuple]]:
    namespace = {
        "SPECPATH": str(SPEC_PATH.parent),
        "Analysis": _StubAnalysis,
        "PYZ": lambda *a, **k: None,
        "EXE": lambda *a, **k: None,
        "COLLECT": lambda *a, **k: None,
    }
    exec(compile(SPEC_PATH.read_text(), str(SPEC_PATH), "exec"), namespace)
    return namespace["datas"], namespace["binaries"]


def test_every_bundled_data_source_path_exists_on_disk():
    datas, _binaries = _exec_spec_and_capture_datas()
    # at least the webapp/templates, webapp/static, db/schema.sql and the
    # three amop files -- collect_data_files("webview", ...) may add zero
    # entries on a machine with no webview lib data to find, which is fine.
    assert len(datas) >= 6
    missing = [src for src, _dest in datas if not Path(src).exists()]
    assert missing == [], f"desktop/launcher.spec references data files that don't exist: {missing}"


def test_amop_grade_module_is_bundled_and_self_contained():
    """The one cross-project dependency: confirms grade.py is in the
    bundle list, AND -- since the spec deliberately bundles ONLY this one
    file plus its two __init__.py files, not the whole amop/ package --
    that grade.py still doesn't secretly import something else from
    alluvial_mcp that would be missing from a frozen build."""
    datas, _ = _exec_spec_and_capture_datas()
    bundled_names = {Path(src).name for src, _dest in datas}
    assert "grade.py" in bundled_names

    grade_py = [src for src, _dest in datas if Path(src).name == "grade.py"][0]
    source = Path(grade_py).read_text()
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("from alluvial_mcp") or stripped.startswith("import alluvial_mcp"):
            raise AssertionError(
                f"grade.py imports another alluvial_mcp module ({stripped!r}) that "
                "desktop/launcher.spec does not bundle -- add it there too."
            )


def test_webapp_templates_and_schema_sql_are_bundled():
    datas, _ = _exec_spec_and_capture_datas()
    dests = [dest for _src, dest in datas]
    assert any("templates" in d for d in dests)
    assert any("static" in d for d in dests)
    assert any(d == "db" for d in dests)
