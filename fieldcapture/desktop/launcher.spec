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

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

PROJECT_ROOT = os.path.dirname(SPECPATH)  # noqa: F821 -- SPECPATH is injected by PyInstaller
REPO_ROOT = os.path.dirname(PROJECT_ROOT)  # the hillview-llc checkout, one level up from fieldcapture/

datas = []
binaries = []
hiddenimports = []

# ---------------------------------------------------------------------------
# Module 6/4B's geospatial stack (geopandas and its own dependencies --
# see core/gis.py's module docstring for the full list) is where a real
# Windows build broke in practice: a geologist's zipped-shapefile upload
# raised a bare `ImportError` inside the frozen .exe (webapp/app.py's
# own `except ImportError` handler then wrongly reported it as "not
# available on Android", since nothing had ever been packaged and run
# against a REAL shapefile on a real Windows machine before -- the
# existing `tests/test_real_pyinstaller_build.py` only ever hit `/`,
# which needs none of this). `geopandas`/`fiona`/`pyproj`/`shapely` each
# already have an official PyInstaller hook (pyinstaller-hooks-contrib)
# that collects their own native GDAL/PROJ data and DLLs automatically
# -- but `pyogrio` (geopandas's own DEFAULT file-reading engine since
# geopandas 1.0, confirmed installed here: requirements.txt's
# `geopandas>=1.2`) and `rasterio` have NO such official hook in the
# installed pyinstaller-hooks-contrib version, so their own native
# extension modules and bundled GDAL shared libraries (Windows wheels
# ship these via `delvewheel`, in a sibling `*.libs` folder PyInstaller's
# plain dependency walker does not always find) were never collected.
# `collect_all` pulls in each package's submodules, data files AND
# binaries in one call -- the standard, most robust approach for
# exactly this class of "native-extension package with no PyInstaller
# hook" gap, rather than hand-listing individual hidden imports that
# would silently go stale the next time either package changes its own
# internal module layout.
# ---------------------------------------------------------------------------
for _pkg in ("pyogrio", "rasterio"):
    try:
        _datas, _binaries, _hiddenimports = collect_all(_pkg)
        datas += _datas
        binaries += _binaries
        hiddenimports += _hiddenimports
    except Exception:
        # Desktop-only packages (requirements.txt, not requirements-
        # android.txt) -- if a future environment building this spec
        # genuinely doesn't have one installed, degrade to "not
        # bundled" rather than fail the whole build; webapp/app.py's
        # own `except ImportError` handling is what then surfaces
        # that gap honestly, at runtime, rather than silently here.
        pass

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
