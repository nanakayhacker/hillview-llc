"""Alluvial and Hard Rock Gold Prospectivity Mapping and Source-Pathway-Trap Gold Tracing: a standalone
FieldCapture module.

Integration (one line in webapp/app.py, at the end of create_app, before `return app`):

    from alluvial_prospectivity import init_app; init_app(app)

The module then
  * mounts its pages at /alluvial-prospectivity (Flask blueprint 'ap') and, from the same blueprint with the
    hard-rock heuristics and a medium/high-terrain domain, at /hardrock-prospectivity (blueprint 'hr'), and with the
    sink-to-source tracing engine (sourcetrap/) at /source-pathway-trap (blueprint 'st');
  * adds a "Prospectivity" menu to the FieldCapture top bar by wrapping the template loader (the host's
    base.html file is not edited; if its </nav> marker is not found the menu is simply not added);
  * keeps its own data under <FieldCapture data dir>/alluvial_prospectivity, .../hardrock_prospectivity and
    .../source_pathway_trap;
  * runs models in a background thread, one at a time, and marks runs interrupted by an app restart.
"""
from __future__ import annotations

import os
from pathlib import Path

from jinja2 import BaseLoader

from .catalog import MODULE_NAME, MODULE_SLUG  # noqa: F401

__version__ = '1.3.0'  # bumped with every static-file change: the pages load ?v=<version>
URL_PREFIX = '/alluvial-prospectivity'
HR_URL_PREFIX = '/hardrock-prospectivity'
ST_URL_PREFIX = '/source-pathway-trap'

NAV_SNIPPET = """
      <details class="nav-group" name="nav-group">
        <summary>{{ icon('target') if icon is defined else '' }} Prospectivity</summary>
        <div class="dropdown">
          <a href="{{ url_for('ap.index') }}">{{ icon('target') if icon is defined else '' }} Alluvial Prospectivity Mapping</a>
          <a href="{{ url_for('hr.index') }}">{{ icon('target') if icon is defined else '' }} Hard Rock Prospectivity Mapping</a>
          <a href="{{ url_for('st.index') }}">{{ icon('compass') if icon is defined else '' }} Source-Pathway-Trap Gold Tracing</a>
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
        raise ImportError('Alluvial / Hard Rock Prospectivity Mapping needs: ' + ', '.join(missing))


def _hardrock_dir(root: Path) -> Path:
    env = os.environ.get('FIELDCAPTURE_HR_DIR')
    if env:
        return Path(env)
    # next to the alluvial folder when that has its usual name, otherwise inside it (never shared with it)
    return root.parent / 'hardrock_prospectivity' if root.name == 'alluvial_prospectivity' else root / 'hardrock_prospectivity'


def _sourcetrap_dir(root: Path) -> Path:
    env = os.environ.get('FIELDCAPTURE_ST_DIR')
    if env:
        return Path(env)
    return root.parent / 'source_pathway_trap' if root.name == 'alluvial_prospectivity' else root / 'source_pathway_trap'


def init_app(app, data_dir: str | Path | None = None, inject_nav: bool = True, max_parallel_runs: int = 1,
             hardrock_dir: str | Path | None = None, sourcetrap_dir: str | Path | None = None):
    """Mount the module (alluvial and hard rock). Raises ImportError, before registering anything, if an engine
    library is missing."""
    require_engine()
    from markupsafe import Markup

    from .blueprint import bp
    from .jobs import JobManager
    from .storage import Store

    root = Path(data_dir) if data_dir else _default_data_dir(app)
    hr_root = Path(hardrock_dir) if hardrock_dir else _hardrock_dir(root)
    st_root = Path(sourcetrap_dir) if sourcetrap_dir else _sourcetrap_dir(root)
    # one store and one job queue per module: separate projects and runs, and every safeguard (Windows-safe JSON
    # writes, interrupted-run marking, error explanations) applies to both
    for key, folder, mode in (('alluvial_prospectivity', root, 'alluvial'), ('hardrock_prospectivity', hr_root, 'hardrock'),
                              ('source_pathway_trap', st_root, 'sourcetrap')):
        folder.mkdir(parents=True, exist_ok=True)
        store = Store(folder, mode)
        store.mark_interrupted()
        app.extensions[key] = dict(store=store, jobs=JobManager(store, max_parallel_runs), root=folder, mode=mode)
        app.extensions[key]['jobs'].registry = app.extensions
    app.register_blueprint(bp, url_prefix=URL_PREFIX)
    app.register_blueprint(bp, name='hr', url_prefix=HR_URL_PREFIX)
    app.register_blueprint(bp, name='st', url_prefix=ST_URL_PREFIX)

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

    from .catalog import HR_MODULE_NAME, ST_MODULE_NAME
    names = {'ap': (MODULE_NAME, 'alluvial'), 'hr': (HR_MODULE_NAME, 'hardrock'), 'st': (ST_MODULE_NAME, 'sourcetrap')}

    @app.context_processor
    def _ap_ctx():
        from flask import has_request_context, request
        name, mode = names.get(request.blueprint if has_request_context() else 'ap', names['ap'])
        return dict(ap_base='base.html' if host_has_base else 'ap/standalone_base.html', ap_vendor=vendor,
                    ap_module=name, ap_mode=mode, ap_version=__version__)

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
