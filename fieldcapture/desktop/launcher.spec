# PyInstaller spec for the desktop build. Built by build_windows.bat --
# you shouldn't need to run `pyinstaller` by hand, but if you do:
#   pyinstaller desktop/launcher.spec --noconfirm
#
# Uses --onedir (a folder, not a single .exe) deliberately, same reason
# as the betpredictor project's own spec: more reliable file-loading
# behaviour than --onefile's extract-to-a-temp-dir-on-every-launch
# approach, and it makes exactly which files got bundled inspectable
# (open the dist folder and look) rather than hidden inside one archive.
#
# All paths below are built from SPECPATH (a builtin PyInstaller provides
# -- the directory this .spec file lives in) rather than relative paths,
# so this builds correctly whether you run `pyinstaller` from this
# directory or, as build_windows.bat does, from the project root.
import os

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

PROJECT_ROOT = os.path.dirname(SPECPATH)  # noqa: F821 -- SPECPATH is injected by PyInstaller
REPO_ROOT = os.path.dirname(PROJECT_ROOT)  # the hillview-llc checkout, one level up from fieldcapture/

datas = []
binaries = []
hiddenimports = []

# ---------------------------------------------------------------------------
# Data files this app loads BY PATH at runtime, not through a normal Python
# `import` statement -- PyInstaller's static analysis only follows real
# imports, so each of these would silently be missing from the build
# without being listed here explicitly. See the matching frozen-path
# comments in webapp/app.py, db/repository.py and core/remarks_classifier.py
# for exactly which runtime code depends on each of these landing at this
# same relative path under sys._MEIPASS.
# ---------------------------------------------------------------------------

# webapp/app.py's Flask instance (templates/static -- Jinja2 templates and
# the stylesheet are not .py files, so Analysis never sees them on its own).
datas += [
    (os.path.join(PROJECT_ROOT, "webapp", "templates"), os.path.join("webapp", "templates")),
    (os.path.join(PROJECT_ROOT, "webapp", "static"), os.path.join("webapp", "static")),
]

# db/repository.py reads this file's text directly (sqlite3.executescript),
# not via `import`.
datas += [
    (os.path.join(PROJECT_ROOT, "db", "schema.sql"), "db"),
]

# core/remarks_classifier.py imports `alluvial_mcp.core.grade` from the
# SIBLING amop/ project at this same repo's root -- a real cross-project
# dependency (see that module's own docstring on why it's imported rather
# than copy-pasted). Only the one file it actually needs, plus the two
# `__init__.py` files that make it importable as a package, not the whole
# amop/ tree (which pulls in streamlit, scipy, pyswarms and everything else
# AMOP depends on -- none of it needed here). If grade.py ever gains an
# import of its own beyond the Python standard library, this list needs a
# matching entry, or the frozen build breaks with an ImportError that only
# shows up after packaging, not here.
_AMOP_ALLUVIAL_MCP = os.path.join(REPO_ROOT, "amop", "alluvial_mcp")
datas += [
    (os.path.join(_AMOP_ALLUVIAL_MCP, "__init__.py"), os.path.join("amop", "alluvial_mcp")),
    (os.path.join(_AMOP_ALLUVIAL_MCP, "core", "__init__.py"), os.path.join("amop", "alluvial_mcp", "core")),
    (os.path.join(_AMOP_ALLUVIAL_MCP, "core", "grade.py"), os.path.join("amop", "alluvial_mcp", "core")),
]

# ---------------------------------------------------------------------------
# pywebview (the native window) needs its own DLLs -- the WebView2 loader
# and the Microsoft.Web.WebView2.{Core,WinForms}.dll files, in webview/lib
# -- next to its Python files at run time. Its PyInstaller hook normally
# adds these; stated outright here too so a missing/outdated hook can never
# leave the built app without them ("Cannot find
# Microsoft.Web.WebView2.WinForms.dll" at launch).
# ---------------------------------------------------------------------------
try:
    datas += collect_data_files("webview", subdir="lib") + collect_data_files("webview", subdir="js")
    binaries += collect_dynamic_libs("webview")
except Exception:
    pass

a = Analysis(
    [os.path.join(SPECPATH, "launcher.py")],  # noqa: F821
    pathex=[PROJECT_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FieldCapture",
    debug=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="FieldCapture",
)
