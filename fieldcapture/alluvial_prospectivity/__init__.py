"""Alluvial Prospectivity Mapping: a standalone FieldCapture module.

Integration (one line in webapp/app.py, at the end of create_app, before `return app`):

    from alluvial_prospectivity import init_app; init_app(app)

The module then
  * mounts its pages at /alluvial-prospectivity (Flask blueprint 'ap');
  * adds a "Prospectivity" menu to the FieldCapture top bar by wrapping the template loader (the host's
    base.html file is not edited; if its </nav> marker is not found the menu is simply not added);
  * keeps its own data under <FieldCapture data dir>/alluvial_prospectivity (projects, layers, runs);
  * runs models in a background thread, one at a time, and marks runs interrupted by an app restart.
"""
from __future__ import annotations

import os
from pathlib import Path

from jinja2 import BaseLoader

from .catalog import MODULE_NAME, MODULE_SLUG  # noqa: F401

__version__ = '1.0.0'
URL_PREFIX = '/alluvial-prospectivity'

NAV_SNIPPET = """
      <details class="nav-group" name="nav-group">
        <summary>{{ icon('target') if icon is defined else '' }} Prospectivity</summary>
        <div class="dropdown">
          <a href="{{ url_for('ap.index') }}">{{ icon('target') if icon is defined else '' }} Alluvial Prospectivity Mapping</a>
          <a href="{{ url_for('ap.guide') }}">{{ icon('layers') if icon is defined else '' }} Layers, models &amp; guide</a>
        </div>
      </details>
"""


def _default_data_dir(app) -> Path:
    env = os.environ.get('FIELDCAPTURE_AP_DIR')
    if env:
        return Path(env)
    for key in ('AP_DATA_DIR', 'ALLUVIAL_PROSPECTIVITY_DIR'):
        if app.config.get(key):
            return Path(app.config[key])
    for key in ('LAYERS_DIR', 'GIS_LAYERS_DIR', 'EXPORTS_DIR'):           # sibling of the host's own folders
        if app.config.get(key):
            return Path(app.config[key]).parent / 'alluvial_prospectivity'
    return Path.home() / '.fieldcapture' / 'alluvial_prospectivity'


class _NavInjectingLoader(BaseLoader):
    """Wraps the app's Jinja loader and serves base.html with the Prospectivity menu added before </nav>."""

    def __init__(self, inner):
        self.inner = inner

    def get_source(self, environment, template):
        src, filename, uptodate = self.inner.get_source(environment, template)
        if template == 'base.html' and "url_for('ap.index')" not in src and '</nav>' in src:
            i = src.rfind('</nav>')
            src = src[:i] + NAV_SNIPPET + '    ' + src[i:]
        return src, filename, uptodate

    def list_templates(self):
        return self.inner.list_templates()


ENGINE_LIBRARIES = ('numpy', 'scipy', 'sklearn', 'rasterio', 'geopandas', 'shapely', 'pyproj', 'matplotlib')


def require_engine():
    """Raise ImportError naming every engine library that is not installed. Checked with find_spec, so nothing is
    imported (and app start-up is not slowed); the engine itself imports them lazily, run by run."""
    import importlib.util
    missing = []
    for name in ENGINE_LIBRARIES:
        try:
            if importlib.util.find_spec(name) is None:
                missing.append(name)
        except (ImportError, ValueError):            # ValueError: a module set to None in sys.modules
            missing.append(name)
    if missing:
        raise ImportError('Alluvial Prospectivity Mapping needs: ' + ', '.join(missing))


def init_app(app, data_dir: str | Path | None = None, inject_nav: bool = True, max_parallel_runs: int = 1):
    """Mount the module. Raises ImportError, before registering anything, if an engine library is missing."""
    require_engine()
    from markupsafe import Markup

    from .blueprint import bp
    from .jobs import JobManager
    from .storage import Store

    root = Path(data_dir) if data_dir else _default_data_dir(app)
    root.mkdir(parents=True, exist_ok=True)
    store = Store(root)
    store.mark_interrupted()
    app.extensions['alluvial_prospectivity'] = dict(store=store, jobs=JobManager(store, max_parallel_runs), root=root)
    app.register_blueprint(bp, url_prefix=URL_PREFIX)

    host_has_base = False
    try:
        app.jinja_env.loader.get_source(app.jinja_env, 'base.html')
        host_has_base = 'dashboard' in app.view_functions
    except Exception:
        pass
    if 'icon' not in app.jinja_env.globals:                     # standalone use: a harmless stand-in
        app.jinja_env.globals['icon'] = lambda name, size=18, **k: Markup('')
    if inject_nav and host_has_base:
        app.jinja_env.loader = _NavInjectingLoader(app.jinja_env.loader)

    def vendor(path):
        """Leaflet / Plotly from the host's vendored static files, else from this module's static folder."""
        from flask import url_for
        if app.static_folder and (Path(app.static_folder) / 'vendor' / path).exists():
            return url_for('static', filename=f'vendor/{path}')
        return url_for('ap.static', filename=f'vendor/{path}')

    @app.context_processor
    def _ap_ctx():
        return dict(ap_base='base.html' if host_has_base else 'ap/standalone_base.html', ap_vendor=vendor,
                    ap_module=MODULE_NAME, ap_version=__version__)

    from jinja2 import Undefined

    # A run that is queued, running, failed, cancelled or interrupted (the app was closed mid-run) has no summary
    # yet, so its PR-AUC, ROC-AUC... are Jinja "Undefined". float(Undefined) raises UndefinedError, which made the
    # whole runs page a server error as soon as one such run was listed. Missing values show as "-" instead.
    def _missing(v):
        return v is None or isinstance(v, Undefined)

    @app.template_filter('ap_size')
    def _size(n):
        try:
            n = 0.0 if _missing(n) else float(n)
        except (TypeError, ValueError):
            return '-'
        for u in ('B', 'KB', 'MB', 'GB'):
            if n < 1024 or u == 'GB':
                return f'{n:.0f} {u}' if u == 'B' else f'{n:.1f} {u}'
            n /= 1024

    @app.template_filter('ap_num')
    def _num(v, nd=3):
        if _missing(v):
            return '-'
        try:
            x = float(v)
        except (TypeError, ValueError):
            return str(v)
        return '-' if x != x else f'{x:.{nd}f}'  # NaN (e.g. a metric with one class in a fold) reads as "-"
    return app


def create_standalone_app(data_dir=None, host_static=None):
    """A minimal Flask app that serves only this module (development, testing, or use without FieldCapture)."""
    from flask import Flask, redirect
    app = Flask(__name__, static_folder=host_static, static_url_path='/static' if host_static else None)
    app.secret_key = os.environ.get('AP_SECRET_KEY', os.urandom(16).hex())
    init_app(app, data_dir)

    @app.route('/')
    def _root():
        return redirect(URL_PREFIX + '/')
    return app
