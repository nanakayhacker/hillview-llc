"""Flask blueprint: the module's pages and JSON endpoints.

The same blueprint is mounted twice: as 'ap' at /alluvial-prospectivity (alluvial gold) and as 'hr' at
/hardrock-prospectivity (hard-rock gold, medium and high terrain only). Every link is relative ('.index'), and the
store, job manager and catalogue are picked from the blueprint that serves the request, so the two modules share
every page, fix and safeguard while keeping separate projects and runs."""
from __future__ import annotations

import json
import mimetypes
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import (Blueprint, abort, current_app, flash, jsonify, redirect, render_template, request, send_file,
                   url_for)
from werkzeug.utils import safe_join

from . import catalog, ingest
from .storage import read_json

bp = Blueprint('ap', __name__, template_folder='templates', static_folder='static',
               static_url_path='/ap-static')


BLUEPRINT_MODE = {'ap': catalog.ALLUVIAL, 'hr': catalog.HARDROCK}
EXTENSION_KEY = {catalog.ALLUVIAL: 'alluvial_prospectivity', catalog.HARDROCK: 'hardrock_prospectivity'}


def mode():
    return BLUEPRINT_MODE.get(request.blueprint, catalog.ALLUVIAL)


def C():
    return catalog.view(mode())


def _ext():
    return current_app.extensions[EXTENSION_KEY[mode()]]


def S():
    return _ext()['store']


def J():
    return _ext()['jobs']


def _proj(pid):
    try:
        return S().get(pid)
    except KeyError:
        abort(404)


def _run(pid, rid):
    try:
        return S().get_run(pid, rid)
    except KeyError:
        abort(404)


def _layers_by_slot(proj):
    out = {}
    for l in proj['layers']:
        out.setdefault((l['role'], l['slot']), []).append(l)
    return out


# ------------------------------------------------------------------------------------------ projects
@bp.route('/')
def index():
    projects = S().list_projects()
    return render_template('ap/index.html', projects=projects, catalog=C(), page='projects')


@bp.route('/projects', methods=['POST'])
def project_create():
    name = (request.form.get('name') or '').strip()
    if not name:
        flash('Give the project a name.', 'error'); return redirect(url_for('.index'))
    p = S().create_project(name, request.form.get('description', ''), request.form.get('host_project', ''))
    flash(f'Project "{p["name"]}" created. Upload its input and target layers.', 'success')
    return redirect(url_for('.data', pid=p['id']))


@bp.route('/p/<pid>/delete', methods=['POST'])
def project_delete(pid):
    p = _proj(pid)
    if any(J().is_active(r['id']) for r in S().runs(pid)):
        flash('Stop the running model first.', 'error'); return redirect(url_for('.data', pid=pid))
    S().delete_project(pid); flash(f'Project "{p["name"]}" deleted.', 'success')
    return redirect(url_for('.index'))


@bp.route('/p/<pid>')
def project(pid):
    return redirect(url_for('.data', pid=pid))


# ------------------------------------------------------------------------------------------ data containers
@bp.route('/p/<pid>/data')
def data(pid):
    p = _proj(pid)
    return render_template('ap/data.html', p=p, catalog=C(), by_slot=_layers_by_slot(p), check=ingest.check_project(p),
                           runs=S().runs(pid), page='data')


@bp.route('/p/<pid>/upload/<role>/<slot>', methods=['POST'])
def upload(pid, role, slot):
    p = _proj(pid)
    if role not in ('input', 'target'):
        abort(404)
    try:
        ingest.slot_spec(role, slot, mode())
    except KeyError:
        abort(404)
    files = [f for f in request.files.getlist('file') if f and f.filename]
    if not files:
        flash('Choose a file to upload.', 'error')
    for f in files:
        try:
            l = ingest.receive(S(), p, role, slot, f, request.form.get('name') or None)
            p = S().get(pid)
            flash(f'{l["name"]}: {l["info"]["kind"]} {l["info"]["geometry"]}, '
                  f'{"EPSG:%s" % l["info"]["epsg"] if l["info"].get("epsg") else "no EPSG code"} - added to '
                  f'{ingest.slot_spec(role, slot, mode())["label"]}.', 'success')
        except ingest.IngestError as e:
            flash(str(e), 'error')
        except Exception as e:                                         # unreadable file
            flash(f'{f.filename}: could not be read ({type(e).__name__}: {e}).', 'error')
    return redirect(url_for('.data', pid=pid) + f'#{role}-{slot}')


@bp.route('/p/<pid>/layer/<lid>/settings', methods=['POST'])
def layer_settings(pid, lid):
    p = _proj(pid)
    try:
        l = S().layer(p, lid)
    except KeyError:
        abort(404)
    spec = ingest.slot_spec(l['role'], l['slot'], mode())
    for a in spec.get('attributes', []):
        k = a['key']
        if a['type'] == 'bool':
            l['settings'][k] = request.form.get(k) == 'on'
        elif k in request.form:
            v = request.form.get(k, '').strip()
            if a['type'] == 'number':
                try:
                    l['settings'][k] = float(v)
                except ValueError:
                    flash(f'{a["label"]}: {v!r} is not a number.', 'error'); continue
            else:
                l['settings'][k] = v
    if request.form.get('name'):
        l['name'] = request.form['name'].strip()[:80]
    S().save(p)
    flash(f'{l["name"]}: settings saved.', 'success')
    return redirect(url_for('.data', pid=pid) + f'#{l["role"]}-{l["slot"]}')


@bp.route('/p/<pid>/layer/<lid>/delete', methods=['POST'])
def layer_delete(pid, lid):
    p = _proj(pid)
    try:
        l = S().layer(p, lid)
    except KeyError:
        abort(404)
    S().remove_layer(p, lid); flash(f'{l["name"]} removed.', 'success')
    return redirect(url_for('.data', pid=pid) + f'#{l["role"]}-{l["slot"]}')


@bp.route('/p/<pid>/layer/<lid>/preview/<kind>')
def layer_preview(pid, lid, kind):
    p = _proj(pid)
    try:
        S().layer(p, lid)
    except KeyError:
        abort(404)
    d = S().pdir(pid) / 'layers' / lid
    fn = {'geojson': 'preview.geojson', 'png': 'preview.png', 'bounds': 'preview.json'}.get(kind)
    if not fn or not (d / fn).exists():
        abort(404)
    return send_file(d / fn, mimetype={'geojson': 'application/geo+json', 'png': 'image/png', 'bounds': 'application/json'}[kind])


@bp.route('/p/<pid>/check.json')
def check_json(pid):
    return jsonify(ingest.check_project(_proj(pid)))


# ------------------------------------------------------------------------------------------ parameters
@bp.route('/p/<pid>/params', methods=['GET', 'POST'])
def params(pid):
    p = _proj(pid)
    if request.method == 'POST':
        if request.form.get('preset') and request.form.get('apply_preset'):
            pr = C().PRESETS.get(request.form['preset'])
            if pr:
                p['params'].update({k: v for k, v in pr.items() if k != 'help'}); p['preset'] = request.form['preset']
                S().save(p); flash(f'{request.form["preset"]} preset applied.', 'success')
            return redirect(url_for('.params', pid=pid))
        if request.form.get('reset'):
            p['params'] = C().default_params(); p['preset'] = 'Standard'; S().save(p)
            flash('Parameters reset to the defaults.', 'success'); return redirect(url_for('.params', pid=pid))
        raw = {}
        for spec in C().PARAMETERS:
            k = spec['key']
            if spec['type'] == 'multi':
                raw[k] = request.form.getlist(k)
            elif spec['type'] == 'bool':
                raw[k] = request.form.get(k) == 'on'
            elif k in request.form:
                raw[k] = request.form.get(k)
        try:
            p['params'] = C().coerce_params(raw, p['params']); p['preset'] = 'Custom'
            if not p['params']['algorithms']:
                raise ValueError('Choose at least one base algorithm.')
            S().save(p); flash('Parameters saved.', 'success')
        except ValueError as e:
            flash(str(e), 'error')
        return redirect(url_for('.params', pid=pid))
    groups = {}
    for spec in C().PARAMETERS:
        groups.setdefault(spec['group'], []).append(spec)
    return render_template('ap/params.html', p=p, groups=groups, catalog=C(), page='params')


# ------------------------------------------------------------------------------------------ runs
@bp.route('/p/<pid>/run', methods=['POST'])
def run_start(pid):
    p = _proj(pid)
    try:
        run = J().submit(p)
    except ValueError as e:
        flash(f'Cannot start: {e}', 'error'); return redirect(url_for('.data', pid=pid))
    except Exception as e:  # noqa: BLE001 -- shown with its fix and logged, never a bare server error
        import traceback
        current_app.logger.error('Starting a run failed:\n%s', traceback.format_exc())
        from .selftest import explain
        flash(f'Cannot start the run: {explain(f"{type(e).__name__}: {e}")}', 'error')
        return redirect(url_for('.data', pid=pid))
    flash('Model run queued.', 'success')
    return redirect(url_for('.run_page', pid=pid, rid=run['id']))


@bp.route('/p/<pid>/runs')
def runs(pid):
    p = _proj(pid)
    return render_template('ap/runs.html', p=p, runs=S().runs(pid), page='runs')


@bp.route('/p/<pid>/runs/<rid>')
def run_page(pid, rid):
    p = _proj(pid); r = _run(pid, rid)
    from .engine.pipeline import STAGES
    return render_template('ap/run.html', p=p, r=r, stages=STAGES, page='runs')


@bp.route('/p/<pid>/runs/<rid>/status')
def run_status(pid, rid):
    r = _run(pid, rid)
    logf = S().rdir(pid, rid) / 'log.txt'
    lines = logf.read_text(encoding='utf-8', errors='replace').splitlines()[-int(request.args.get('lines', 60)):] if logf.exists() else []
    return jsonify(dict(status=r['status'], progress=r.get('progress', 0), stage=r.get('stage'), detail=r.get('detail', ''),
                        error=r.get('error'), summary=r.get('summary'), log=lines, active=J().is_active(rid)))


@bp.route('/p/<pid>/runs/<rid>/cancel', methods=['POST'])
def run_cancel(pid, rid):
    _run(pid, rid)
    if J().cancel(pid, rid):
        flash('Cancelling: the run stops at the next checkpoint.', 'success')
    else:
        flash('That run is not active.', 'error')
    return redirect(url_for('.run_page', pid=pid, rid=rid))


@bp.route('/p/<pid>/runs/<rid>/delete', methods=['POST'])
def run_delete(pid, rid):
    _run(pid, rid)
    if J().is_active(rid):
        flash('Cancel the run before deleting it.', 'error'); return redirect(url_for('.run_page', pid=pid, rid=rid))
    S().delete_run(pid, rid); flash('Run deleted.', 'success')
    return redirect(url_for('.runs', pid=pid))


def _results(pid, rid):
    rj = S().rdir(pid, rid) / 'work' / 'results.json'
    if not rj.exists():
        abort(404)
    return _load_json(str(rj), rj.stat().st_mtime)


@lru_cache(maxsize=8)
def _load_json(path, mtime):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@bp.route('/p/<pid>/runs/<rid>/results.json')
def results_json(pid, rid):
    return jsonify(_results(pid, rid))


@bp.route('/p/<pid>/runs/<rid>/map')
def results_map(pid, rid):
    p = _proj(pid); r = _run(pid, rid)
    if r['status'] != 'done':
        flash('The map is available when the run has finished.', 'error'); return redirect(url_for('.run_page', pid=pid, rid=rid))
    res = _results(pid, rid)
    return render_template('ap/map.html', p=p, r=r, res=res, page='map')


@bp.route('/p/<pid>/runs/<rid>/web/<path:fn>')
def web_file(pid, rid, fn):
    _run(pid, rid)
    base = S().rdir(pid, rid) / 'web'
    full = safe_join(str(base), fn)
    if not full or not Path(full).is_file():
        abort(404)
    return send_file(full, mimetype=mimetypes.guess_type(full)[0] or 'application/octet-stream', max_age=0)


@lru_cache(maxsize=4)
def _query_arrays(path, mtime):
    w = Path(path)
    maps = dict(np.load(w / 'final_maps.npz'))
    idx = np.load(w / 'grid_index.npz')
    cand = dict(np.load(w / 'candidate_maps.npz')) if (w / 'candidate_maps.npz').exists() else {}
    meta = json.loads((w / 'stack_meta.json').read_text(encoding='utf-8'))
    pos = -np.ones(meta['grid']['H'] * meta['grid']['W'], np.int64); pos[idx['cells']] = np.arange(len(idx['cells']))
    return maps, cand, meta, pos


@bp.route('/p/<pid>/runs/<rid>/query')
def query(pid, rid):
    """Click query: every output and input value at a WGS84 location."""
    import rasterio
    from pyproj import Transformer
    w = S().rdir(pid, rid) / 'work'
    if not (w / 'grid_index.npz').exists():
        abort(404)
    maps, cand, meta, pos = _query_arrays(str(w), (w / 'final_maps.npz').stat().st_mtime)
    try:
        lat, lon = float(request.args['lat']), float(request.args['lon'])
    except (KeyError, ValueError):
        abort(400)
    g = meta['grid']
    x, y = Transformer.from_crs(4326, g['epsg'], always_xy=True).transform(lon, lat)
    col, row = int((x - g['x0']) // g['cell']), int((g['y1'] - y) // g['cell'])
    out = dict(x=round(x, 1), y=round(y, 1), row=row, col=col, inside=False)
    if 0 <= row < g['H'] and 0 <= col < g['W'] and pos[row * g['W'] + col] >= 0:
        i = pos[row * g['W'] + col]
        names = {1: 'Low', 2: 'Moderate', 3: 'High', 4: 'Very High'}
        out.update(inside=True, cell_id=int(row * g['W'] + col),
                   outputs={k: float(v[i]) for k, v in maps.items()},
                   prospect_class=names.get(int(maps['prospect_class'][i]), '-'),
                   candidates={k: float(v[i]) for k, v in cand.items()})
        with rasterio.open(w / 'input_stack.tif') as s:
            vals = s.read(window=((row, row + 1), (col, col + 1)))[:, 0, 0]
            out['inputs'] = {n: float(v) for n, v in zip(s.descriptions, vals)}
    return jsonify(out)


@bp.route('/p/<pid>/runs/<rid>/validation')
def validation(pid, rid):
    p = _proj(pid); r = _run(pid, rid)
    if r['status'] != 'done':
        flash('Validation is available when the run has finished.', 'error'); return redirect(url_for('.run_page', pid=pid, rid=rid))
    res = _results(pid, rid)
    return render_template('ap/validation.html', p=p, r=r, res=res, catalog=C(), page='validation')


@bp.route('/p/<pid>/runs/<rid>/xai')
def xai_page(pid, rid):
    p = _proj(pid); r = _run(pid, rid)
    if r['status'] != 'done':
        flash('Explanations are available when the run has finished.', 'error'); return redirect(url_for('.run_page', pid=pid, rid=rid))
    res = _results(pid, rid)
    md = S().rdir(pid, rid) / 'outputs' / 'maps'
    figs = {f.name for f in md.glob('xai_*.png')} if md.exists() else set()
    rep = next(iter(sorted((md.parent / 'report').glob('*_xai_explanation.docx'))), None) if md.exists() else None
    return render_template('ap/xai.html', p=p, r=r, res=res, X=res.get('xai') or {}, figs=figs, page='xai',
                           docx='report/' + rep.name if rep else None)


@bp.route('/p/<pid>/runs/<rid>/downloads')
def downloads(pid, rid):
    p = _proj(pid); r = _run(pid, rid)
    rd = S().rdir(pid, rid); od = rd / 'outputs'
    groups = {}
    if od.exists():
        for f in sorted(od.rglob('*')):
            if f.is_file():
                groups.setdefault(f.parent.relative_to(od).as_posix(), []).append(
                    dict(name=f.name, rel=f.relative_to(od).as_posix(), size=f.stat().st_size))
    bundles = [dict(name=z.name, size=z.stat().st_size) for z in rd.glob('*.zip')]
    return render_template('ap/downloads.html', p=p, r=r, groups=groups, bundles=bundles, page='downloads',
                           descriptions=_file_doc())


@bp.route('/p/<pid>/runs/<rid>/file/<path:rel>')
def output_file(pid, rid, rel):
    _run(pid, rid)
    full = safe_join(str(S().rdir(pid, rid) / 'outputs'), rel)
    if not full or not Path(full).is_file():
        abort(404)
    inline = request.args.get('inline') == '1' and full.lower().endswith(('.png', '.pdf', '.csv', '.json'))
    return send_file(full, as_attachment=not inline)


@bp.route('/p/<pid>/runs/<rid>/bundle/<name>')
def bundle_file(pid, rid, name):
    _run(pid, rid)
    full = safe_join(str(S().rdir(pid, rid)), name)
    if not full or not full.endswith('.zip') or not Path(full).is_file():
        abort(404)
    return send_file(full, as_attachment=True)


@bp.route('/p/<pid>/runs/<rid>/log.txt')
def run_log(pid, rid):
    _run(pid, rid)
    f = S().rdir(pid, rid) / 'log.txt'
    if not f.exists():
        abort(404)
    return send_file(f, mimetype='text/plain')


# ------------------------------------------------------------------------------------------ guide
@bp.route('/guide')
def guide():
    groups = {}
    for spec in C().PARAMETERS:
        groups.setdefault(spec['group'], []).append(spec)
    from .engine.cv import METRICS
    from .engine.stack import feature_doc
    return render_template('ap/guide.html', catalog=C(), groups=groups, metrics=METRICS, page='guide',
                           FEATURE_DOC=feature_doc(mode()))


@bp.route('/selftest')
def selftest_page():
    from . import selftest
    return render_template('ap/selftest.html', res=selftest.run(), page='guide')


@bp.route('/selftest.json')
def selftest_json():
    from . import selftest
    return jsonify(selftest.run())


@bp.route('/catalog.json')
def catalog_json():
    c = C()
    return jsonify(dict(module=c.MODULE_NAME, mode=c.mode, inputs=c.INPUT_SLOTS, targets=c.TARGET_SLOTS,
                        vector_formats=c.VECTOR_FORMATS, raster_formats=c.RASTER_FORMATS,
                        parameters=c.PARAMETERS, presets=c.PRESETS, algorithms=c.ALGORITHMS,
                        optimisers=c.OPTIMISERS))


_FILE_DOC = {
    'prospectivity_stack.tif': 'All result bands: prospectivity percentile, class, raw score, uncertainty, novelty, extrapolation, WofE posterior',
    'prospectivity.tif': 'Prospectivity percentile (0-1) of the selected model',
    'prospect_class.tif': 'Classes 1 Low, 2 Moderate, 3 High, 4 Very High (with colour table)',
    'uncertainty_agreement.tif': 'Disagreement (SD of percentile) between the top candidates',
    'uncertainty_cv.tif': 'Spread (SD) of the selected model across the outer-fold models',
    'novelty.tif': 'Autoencoder reconstruction-error percentile: unusual terrain/geology combinations',
    'extrapolation.tif': 'Distance in feature space to the nearest training cell',
    'wofe_posterior.tif': 'Weights-of-evidence posterior probability',
    'candidate_maps.tif': 'Final percentile map of every candidate (one band each)',
    'input_stack.tif': 'Model input layers on the common grid (fill value marks blanks)',
    'target_layer.tif': 'Target (1 positive, 0 negative), target source, maximum value per cell',
    'base_stack.tif': 'Base terrain, geology code and contact layers on the grid',
    'alluvial_prospectivity.gpkg': 'Every vector layer in one GeoPackage',
    'prospectivity_grid.shp': 'One polygon per cell with all results and input values',
    'prospect_classes.shp': 'Dissolved class polygons with areas',
    'priority_targets.shp': 'High/Very High target polygons, ranked',
    'training_cells.shp': 'Positive, negative and pseudo-absence cells with fold and out-of-fold score',
    'cv_blocks.shp': 'Spatial cross-validation blocks and their fold',
    'contacts.shp': 'Lithological contacts derived from the geology',
    'leaderboard.csv': 'Every candidate with its cross-validated metrics',
    'cv_outer_folds.csv': 'Metrics of every candidate on every outer fold',
    'priority_targets.csv': 'Target table with coordinates (projected and WGS84)',
    'importance.csv': 'Permutation importance', 'wofe_weights.csv': 'W+, W-, contrast per evidence class',
    'contact_buffers.csv': 'WofE contrast against contact buffer distance',
    'contact_influence_zone.tif': 'Evidence-tested contact influence zone (1 core, 2 halo, 3 outside), its membership, and the hard-rock score without and with the zone',
    'contact_influence_zone.shp': 'Contact influence zone core and halo polygons (adopted or only tested)',
    'contact_zone_scan.csv': 'WofE contrast of every candidate contact-zone width (the evidence scan)',
    'contact_zone_folds.csv': 'Out-of-fold test of the contact zone: width chosen per fold, held-out positives inside vs expected',
    'contact_zone_impact.csv': 'Out-of-fold impact of the contact zone on the heuristic score, WofE and a reference model',
    'contact_zone_classes.csv': 'Contact zone classes: area, positives, W+ and membership',
    'contact_zone.json': 'The whole contact-zone test, impact and decision',
    'val_contact_zone.png': 'Contact influence zone: evidence, out-of-fold test, impact and maps',
    'model_configs.json': 'Final configuration and hyper-parameters of every candidate',
    'statistics.json': 'Friedman and Wilcoxon-Holm tests',
    'alluvial_prospectivity_report.pdf': 'Run report (PDF)', 'alluvial_prospectivity_report.docx': 'Run report (Word)',
    'hardrock_prospectivity.gpkg': 'Every vector layer in one GeoPackage',
    'hardrock_prospectivity_report.pdf': 'Run report (PDF)', 'hardrock_prospectivity_report.docx': 'Run report (Word)',
    'terrain_domain.tif': 'Terrain classes 1 Low (excluded), 2 Medium, 3 High; and the modelled hard-rock domain',
    'terrain_domain.shp': 'Low, medium and high terrain polygons; the modelled ones are flagged',
    'structure_intersections.shp': 'Structure-structure and structure-contact intersection points',
    'projected_targets.csv': 'Low-terrain target results and the upslope cell each was re-assigned to',
    'conformal_set.tif': 'Conformal prediction set per cell: 0 empty, 1 background only, 2 uncertain (both), 3 prospective only',
    'conformal_p_prospective.tif': 'Conformal p-value of the prospective class (how the cell scores against known positives)',
    'conformal_p_background.tif': 'Conformal p-value of the background class',
    'grade_predicted.tif': 'Grade predicted by the regression model (target units)',
    'grade_interval.tif': 'Conformal grade interval: lower, predicted, upper',
    'grade_exceedance.tif': 'Conformal probability that the grade reaches the cutoff',
    'xai_shap_points.shp': 'Explained cells: strongest SHAP driver and SHAP value of every unit (S01.. as in xai_players.csv)',
    'xai_players.csv': 'Explanation units and the input layers each one holds (S01, S02 ... in the SHAP point layer)',
    'xai_shap_importance.csv': 'Global SHAP importance and direction of every unit (classification)',
    'xai_shap_values.csv': 'SHAP value of every unit for every explained cell (classification)',
    'xai_cases_shap.csv': 'SHAP values of the cells explained one by one (classification)',
    'xai_lime.csv': 'LIME conditions and weights of the explained cells (classification)',
    'xai_counterfactuals.csv': 'Fewest-change counterfactuals and their analogue cells (classification)',
    'xai_conformal_coverage.csv': 'Conformal coverage and set size by confidence level, checked on held-out folds',
    'xai_grade_shap_importance.csv': 'Global SHAP importance of every unit (grade regression)',
    'xai_grade_shap_values.csv': 'SHAP value of every unit for every explained cell (grade regression)',
    'xai_grade_cases_shap.csv': 'SHAP values of the cells explained one by one (grade regression)',
    'xai_grade_lime.csv': 'LIME conditions and weights (grade regression)',
    'xai_grade_counterfactuals.csv': 'Counterfactuals across the grade cutoff (grade regression)',
    'grade_model_leaderboard.csv': 'Grade regressors compared by spatial cross-validation',
    'grade_conformal_coverage.csv': 'Conformal grade-interval coverage on held-out folds',
    'xai_summary.json': 'Every explanation result in one file',
    'xai_effects.csv': 'How each layer moves the prospectivity along its range (mean SHAP per value bin or class)',
    'xai_grade_effects.csv': 'How each layer moves the predicted grade along its range (mean SHAP per value bin or class)',
    'hardrock_prospectivity_xai_explanation.docx': 'Explainable-AI report (Word): how each layer drives the prediction',
    'alluvial_prospectivity_xai_explanation.docx': 'Explainable-AI report (Word): how each layer drives the prediction',
}


def _file_doc():
    return _FILE_DOC
