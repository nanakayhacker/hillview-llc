"""PyInstaller runtime hook, run inside the frozen Windows app before any of its own code (listed first in
desktop/launcher.spec, so it also runs before PyInstaller's own runtime hooks). It fixes three problems that stop the
geospatial libraries or the app window from loading on some computers:

1. A deep install folder. Windows refuses to load a DLL whose full path is longer than 260 characters
   ("ImportError: DLL load failed while importing _base: The filename or extension is too long."). The deepest
   native libraries in this bundle sit about 95 characters below the _internal folder, so an app unzipped into a
   folder whose path is longer than about 165 characters (for example a zip extracted inside a long Downloads
   sub-folder that repeats the zip's name) cannot load rasterio, pyogrio or scikit-learn. A CI run reproduced this
   at 186 characters and showed 160 characters still works.

   When the _internal folder's path is longer than REDIRECT_ABOVE characters, this hook creates a directory
   junction with a short path that points at it (a junction needs no administrator rights), and points
   sys._MEIPASS, sys.path and the DLL search path at the junction. Everything imported afterwards is then
   loaded through the short path. Modules already imported keep the long path; they are short stdlib files.

2. Another GDAL/PROJ installation (QGIS, OSGeo4W, ArcGIS, conda) whose environment variables point at its own
   data. PROJ then reads a proj.db of the wrong version ("proj.db contains DATABASE.LAYOUT.VERSION.MINOR = 5
   whereas a number >= 6 is expected"), and every reprojection fails. Those variables are removed for this
   process when they point outside the bundle, as are PATH entries that hold another GDAL or PROJ DLL.

3. A zip downloaded from the internet and extracted with File Explorer. Explorer gives every extracted file the
   download mark (a Zone.Identifier stream with ZoneId=3), and .NET Framework refuses to load an assembly that carries
   it ("Operation is not supported", HRESULT 0x80131515). pythonnet then cannot load Python.Runtime.dll, so the native
   window cannot start ("Failed to resolve Python.Runtime.Loader.Initialize"). A Windows CI run reproduced this with
   the shipped build. The mark is removed here from the bundle's own .NET assemblies (pythonnet, clr_loader and
   pywebview's), which is what right-click > Properties > Unblock does, before anything loads .NET. Where that is
   not possible, FieldCapture.exe.config beside the exe (written by launcher.spec) lets .NET load them anyway.

What was done is recorded in the FIELDCAPTURE_STARTUP_FIXES environment variable (JSON), which the installation
self-test shows. Nothing here runs outside a frozen Windows build.
"""
import json
import os
import sys

REDIRECT_ABOVE = 80
FOREIGN_DATA_VARS = ('GDAL_DATA', 'GDAL_DRIVER_PATH', 'PROJ_LIB', 'PROJ_DATA', 'PROJ_CURL_CA_BUNDLE')
# Exact names of GDAL/PROJ/GEOS libraries as other installs ship them (gdal.dll, gdal309.dll, gdal_309.dll,
# proj.dll, proj_9.dll, proj_9_3.dll, geos.dll, geos_c.dll). A bare prefix is not enough: System32 holds
# ProjectedFSLib.dll, and an earlier prefix test dropped System32 from PATH.
FOREIGN_DLL_PATTERN = r'^(gdal_?\d*|proj(_\d+)*|geos(_c)?)\.dll$'


def _norm(p):
    return os.path.normcase(os.path.normpath(p))


def _inside(path, roots):
    p = _norm(path)
    return any(p == r or p.startswith(r + os.sep) for r in roots)


def _junction_target(junction):
    try:
        t = os.readlink(junction)
    except OSError:
        return None
    if t.startswith('\\\\?\\'):
        t = t[4:]
    return t


def _make_junction(target, candidates):
    import hashlib
    import _winapi
    key = hashlib.sha1(_norm(target).encode('utf-8')).hexdigest()[:8]
    for base in candidates:
        if not base:
            continue
        junction = os.path.join(base, key)
        if len(junction) >= len(target) - 10:
            continue
        try:
            os.makedirs(base, exist_ok=True)
            if os.path.lexists(junction):
                current = _junction_target(junction)
                if current is not None and _norm(current) == _norm(target):
                    return junction
                os.rmdir(junction)          # removes the junction itself, never the folder it points at
            _winapi.CreateJunction(target, junction)
            if os.path.exists(os.path.join(junction, 'base_library.zip')):
                return junction
        except OSError:
            continue
    return None


def _redirect(old, new, fixes):
    import importlib
    imp = sys.modules.get('pyimod02_importers')
    if imp is not None and hasattr(imp, '_TOP_LEVEL_DIRECTORY_PATHS'):
        imp._TOP_LEVEL_DIRECTORY_PATHS.insert(0, os.path.normpath(new))
    old_n = _norm(old)
    sys.path[:] = [new + p[len(old):] if _norm(p).startswith(old_n) else p for p in sys.path]
    sys._MEIPASS = new
    sys.path_importer_cache.clear()
    importlib.invalidate_caches()
    try:
        os.add_dll_directory(new)
    except (AttributeError, OSError):
        pass
    try:
        import ctypes
        ctypes.windll.kernel32.SetDllDirectoryW(new)
    except Exception:  # noqa: BLE001 -- best effort; the PATH entry below covers the same ground
        pass
    os.environ['PATH'] = new + os.pathsep + os.environ.get('PATH', '')
    fixes['redirected_to'] = new


DOTNET_DIRS = ('pythonnet', 'clr_loader', 'webview')


def _unblock_dotnet(root, fixes):
    """Removes the internet download mark from the bundle's .NET assemblies (see point 3 above)."""
    done, failed = 0, []
    for sub in DOTNET_DIRS:
        base = os.path.join(root, sub)
        if not os.path.isdir(base):
            continue
        for folder, _, names in os.walk(base):
            for n in names:
                if not n.lower().endswith('.dll'):
                    continue
                stream = os.path.join(folder, n) + ':Zone.Identifier'
                try:
                    os.remove(stream)
                    done += 1
                except FileNotFoundError:
                    pass                     # not marked: nothing to do
                except OSError as e:
                    failed.append(f'{os.path.relpath(os.path.join(folder, n), root)}: {e.strerror or e}')
    if done:
        fixes['unblocked_dotnet'] = done
    if failed:
        fixes['unblock_failed'] = failed[:5]


def _clean_environment(bundle_roots, fixes):
    removed = {}
    for var in FOREIGN_DATA_VARS:
        val = os.environ.get(var)
        if val and not _inside(val, bundle_roots):
            removed[var] = val
            del os.environ[var]
    if removed:
        fixes['removed_env'] = removed

    import re
    pattern = re.compile(FOREIGN_DLL_PATTERN, re.IGNORECASE)
    system_roots = [_norm(r) for r in (os.environ.get('SystemRoot'), os.environ.get('windir')) if r]
    kept, dropped = [], []
    for entry in os.environ.get('PATH', '').split(os.pathsep):
        foreign = False
        if (entry and not _inside(entry, bundle_roots) and not _inside(entry, system_roots)
                and os.path.isdir(entry)):
            try:
                names = os.listdir(entry)
            except OSError:
                names = []
            foreign = any(pattern.match(n) for n in names)
        (dropped if foreign else kept).append(entry)
    if dropped:
        os.environ['PATH'] = os.pathsep.join(kept)
        fixes['removed_from_path'] = dropped


def main():
    if sys.platform != 'win32' or not getattr(sys, 'frozen', False) or not hasattr(sys, '_MEIPASS'):
        return
    old = os.path.normpath(sys._MEIPASS)
    fixes = {'install_dir': os.path.dirname(sys.executable), 'internal_dir': old, 'internal_dir_length': len(old)}
    roots = [_norm(old)]
    if len(old) > REDIRECT_ABOVE and os.environ.get('FIELDCAPTURE_NO_PATH_REDIRECT') != '1':
        local = os.environ.get('LOCALAPPDATA')
        drive = os.environ.get('SYSTEMDRIVE', 'C:')
        candidates = [os.path.join(local, 'FCRT') if local else None, drive + os.sep + 'FCRT',
                      os.path.join(os.environ.get('TEMP', ''), 'FCRT') if os.environ.get('TEMP') else None]
        try:
            junction = _make_junction(old, candidates)
        except Exception as e:  # noqa: BLE001 -- recorded and shown by the self-test; never blocks start-up
            junction, fixes['redirect_error'] = None, f'{type(e).__name__}: {e}'
        if junction:
            _redirect(old, junction, fixes)
            roots.append(_norm(junction))
        else:
            fixes.setdefault('redirect_error', 'could not create a short junction to the install folder')
    try:
        if os.environ.get('FIELDCAPTURE_NO_UNBLOCK') != '1':     # CI only: proves FieldCapture.exe.config alone works
            _unblock_dotnet(old, fixes)
    except Exception as e:  # noqa: BLE001 -- FieldCapture.exe.config still lets .NET load them
        fixes['unblock_failed'] = [f'{type(e).__name__}: {e}']
    _clean_environment(roots, fixes)
    os.environ['FIELDCAPTURE_STARTUP_FIXES'] = json.dumps(fixes)


try:
    main()
except Exception as _e:  # noqa: BLE001 -- a start-up aid must never stop the app from starting
    os.environ['FIELDCAPTURE_STARTUP_FIXES'] = json.dumps({'error': f'{type(_e).__name__}: {_e}'})
