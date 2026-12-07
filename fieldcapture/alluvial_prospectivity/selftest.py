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
    ok = all(c['ok'] for c in checks.values() if not c.get('optional'))
    return dict(ok=ok, checks=checks)
