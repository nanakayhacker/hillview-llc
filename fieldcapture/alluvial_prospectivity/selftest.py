"""Installation self-test: imports every library the engine needs and fits every algorithm on a small random
problem. Used by the /alluvial-prospectivity/selftest.json page and by the frozen-build test, so a packaged
executable that is missing a library (or one of its native DLLs) fails loudly instead of mid-run."""
from __future__ import annotations

import importlib
import tempfile
import time
import traceback
from pathlib import Path

LIBRARIES = ['numpy', 'scipy.stats', 'scipy.spatial', 'scipy.ndimage', 'scipy.interpolate', 'sklearn.ensemble',
             'sklearn.tree', 'sklearn.svm', 'sklearn.neighbors', 'sklearn.naive_bayes', 'sklearn.neural_network',
             'sklearn.linear_model', 'sklearn.model_selection', 'sklearn.metrics', 'rasterio', 'rasterio.warp',
             'rasterio.fill', 'pyogrio', 'geopandas', 'shapely', 'pyproj', 'matplotlib', 'PIL', 'reportlab',
             'docx']
OPTIONAL = ['xgboost']


def _check(fn):
    t = time.time()
    try:
        detail = fn()
        return dict(ok=True, detail=detail or '', seconds=round(time.time() - t, 3))
    except Exception as e:  # noqa: BLE001 -- every failure is reported, none is fatal here
        return dict(ok=False, detail=f'{type(e).__name__}: {e}', trace=traceback.format_exc(limit=3),
                    seconds=round(time.time() - t, 3))


def _version(name):
    mod = importlib.import_module(name)
    return getattr(mod, '__version__', '') or getattr(importlib.import_module(name.split('.')[0]), '__version__', '')


def _gis_roundtrip():
    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import Point
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        with rasterio.open(p / 't.tif', 'w', driver='GTiff', width=4, height=4, count=1, dtype='float32',
                           crs='EPSG:32621', transform=from_origin(300000, 700000, 20, 20), nodata=9999) as ds:
            ds.write(np.arange(16, dtype='float32').reshape(1, 4, 4))
        with rasterio.open(p / 't.tif') as ds:
            assert ds.read(1)[3, 3] == 15 and ds.crs.to_epsg() == 32621
        g = gpd.GeoDataFrame({'v': [1]}, geometry=[Point(300010, 699990)], crs=32621)
        g.to_file(p / 't.gpkg', layer='a', driver='GPKG')
        g.to_file(p / 't.shp')
        back = gpd.read_file(p / 't.gpkg')
        assert len(back) == 1 and back.crs.to_epsg() == 32621
        assert len(gpd.read_file(p / 't.shp')) == 1
        assert abs(g.to_crs(4326).geometry.iloc[0].y - 6.33) < 0.1
    return 'GeoTIFF, GeoPackage and shapefile written and read back; EPSG:32621 -> WGS84 reprojection'


def _reports():
    import docx
    from reportlab.platypus import Paragraph, SimpleDocTemplate
    from reportlab.lib.styles import getSampleStyleSheet
    with tempfile.TemporaryDirectory() as d:
        SimpleDocTemplate(str(Path(d) / 'r.pdf')).build([Paragraph('ok', getSampleStyleSheet()['Normal'])])
        doc = docx.Document(); doc.add_paragraph('ok'); doc.save(str(Path(d) / 'r.docx'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(); plt.plot([0, 1]); plt.close(fig)
    return 'PDF, DOCX and PNG writers work'


def _algorithms():
    import numpy as np
    from .catalog import ALGORITHMS
    from .engine import models as M
    from .engine.cnn import CNNClassifier
    rng = np.random.default_rng(0)
    X = rng.standard_normal((160, 5)); y = (X[:, 0] + rng.normal(0, .5, 160) > .6).astype(int)
    out = {}
    for algo in ALGORITHMS:
        t = time.time()
        if algo == 'CNN':
            Xi = rng.standard_normal((80, 2, 5, 5)).astype(np.float32); yi = (Xi[:, 0, 2, 2] > 0).astype(int)
            s = CNNClassifier(epochs=2).fit(Xi, yi).predict_proba(Xi)[:, 1]
        else:
            s = M.score(M.fit(dict(algo=algo, h=M.DEFAULT_H[algo]), X, y, seed=0), X)
        assert np.all(np.isfinite(s)), algo
        out[algo] = round(time.time() - t, 3)
    try:
        import xgboost  # noqa: F401
        out['XGBoost backend'] = 'xgboost ' + xgboost.__version__
    except Exception:
        out['XGBoost backend'] = 'scikit-learn HistGradientBoosting (xgboost not installed)'
    return out


def _optimisers():
    import numpy as np
    from .engine import optimizers as O
    t = np.linspace(.1, .9, 6)
    return {name: round(float(O.optimise(name, lambda g: -np.sum((g - t) ** 2), 6, 60, seed=0, pop=8).best), 4)
            for name in O.OPTIMISERS}


LONG_PATH_HINT = ('Windows could not load one of the geospatial libraries because a file path is longer than 260 '
                  'characters. Move the FieldCapture folder to a short location such as C:\\FieldCapture and start it '
                  'again.')
FOREIGN_GIS_HINT = ('Another GDAL/PROJ installation (QGIS, OSGeo4W, ArcGIS or conda) is interfering. Start FieldCapture '
                    'from its own folder, not from a QGIS/OSGeo4W shell, and close any console that sets GDAL_DATA, '
                    'PROJ_LIB or PROJ_DATA.')


def explain(message: str) -> str:
    """Adds the practical fix to the error messages users actually see on Windows."""
    low = message.lower()
    if 'filename or extension is too long' in low or 'winerror 206' in low:
        return f'{message} -- {LONG_PATH_HINT}'
    if 'another proj installation' in low or 'proj.db' in low or 'gdal dll' in low:
        return f'{message} -- {FOREIGN_GIS_HINT}'
    if 'permissionerror' in low or 'winerror 32' in low or 'winerror 5]' in low or 'access is denied' in low:
        return (f'{message} -- Windows (usually an anti-virus scan or a cloud-sync folder such as OneDrive) briefly '
                'locked a file FieldCapture was writing. Try again; if it keeps happening, exclude the FieldCapture '
                'data folder (in your user folder, .fieldcapture) from the scan or keep it out of synced folders.')
    if 'dll load failed' in low:
        return (f'{message} -- A native library of the installation could not be loaded. Re-extract the '
                'FieldCapture zip into a short folder such as C:\\FieldCapture and open Prospectivity > Guide > '
                '"Check installation" to see which component is affected.')
    return message


def startup_info() -> dict:
    """Install-folder facts and what desktop/rthook_windows_paths.py changed at start-up (frozen Windows app)."""
    import json
    import os
    import sys
    info = dict(frozen=bool(getattr(sys, 'frozen', False)), platform=sys.platform,
                bundle_dir=getattr(sys, '_MEIPASS', None))
    try:
        info.update(json.loads(os.environ.get('FIELDCAPTURE_STARTUP_FIXES') or '{}'))
    except ValueError:
        pass
    return info


_PREFLIGHT_OK = False


def _preflight_gis():
    import numpy as np
    import pyogrio  # noqa: F401
    import rasterio
    import rasterio.warp  # noqa: F401
    from pyproj import CRS, Transformer
    CRS.from_epsg(32621)
    x, y = Transformer.from_crs(32621, 4326, always_xy=True).transform(300000, 700000)
    if not np.isfinite([x, y]).all():
        raise RuntimeError('PROJ returned no coordinates for a test reprojection')
    with rasterio.Env():
        pass


def preflight() -> list[str]:
    """Fast check, made before a run is queued, that the native geospatial and machine-learning libraries load.
    Returns readable problems (empty when ready); the first successful check is remembered for the session."""
    global _PREFLIGHT_OK
    if _PREFLIGHT_OK:
        return []
    problems = []
    for label, fn in (('Geospatial libraries (GDAL, PROJ, rasterio, pyogrio)', _preflight_gis),
                      ('Machine-learning libraries (scikit-learn, SciPy)',
                       lambda: [importlib.import_module(m) for m in ('scipy.ndimage', 'sklearn.ensemble',
                                                                       'sklearn.neural_network')])):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 -- each failure is reported with its fix
            problems.append(f'{label}: ' + explain(f'{type(e).__name__}: {e}'))
    _PREFLIGHT_OK = not problems
    return problems


def run() -> dict:
    checks = {}
    for lib in LIBRARIES:
        checks['import ' + lib] = _check(lambda lib=lib: _version(lib))
    for lib in OPTIONAL:
        r = _check(lambda lib=lib: _version(lib))
        r['optional'] = True
        checks['import ' + lib] = r
    checks['GIS read/write'] = _check(_gis_roundtrip)
    checks['Report writers'] = _check(_reports)
    checks['All algorithms fit'] = _check(_algorithms)
    checks['All optimisers run'] = _check(_optimisers)
    for c in checks.values():
        if not c['ok']:
            c['detail'] = explain(c['detail'])
    ok = all(c['ok'] for c in checks.values() if not c.get('optional'))
    return dict(ok=ok, checks=checks, startup=startup_info())
