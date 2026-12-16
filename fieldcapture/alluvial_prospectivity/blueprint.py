"""Flask blueprint: the module's pages and JSON endpoints.

The same blueprint is mounted three times: as 'ap' at /alluvial-prospectivity (alluvial gold), as 'hr' at
/hardrock-prospectivity (hard-rock gold, medium and high terrain only) and as 'st' at /source-pathway-trap
(sink-to-source tracing of gold from samples back to source zones, sourcetrap/). Every link is relative ('.index'), and the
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


BLUEPRINT_MODE = {'ap': catalog.ALLUVIAL, 'hr': catalog.HARDROCK, 'st': catalog.SOURCETRAP}
EXTENSION_KEY = {catalog.ALLUVIAL: 'alluvial_prospectivity', catalog.HARDROCK: 'hardrock_prospectivity',
                 catalog.SOURCETRAP: 'source_pathway_trap'}


def is_st():
    return mode() == catalog.SOURCETRAP


def _tpl(name):
    """Source-Pathway-Trap has its own map, validation and guide pages; every other page is shared."""
    return f'st/{name}' if is_st() else f'ap/{name}'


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
    _backfill_field_types(p)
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
            if 'algorithms' in p['params'] and not p['params']['algorithms']:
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
    if is_st():
        from .sourcetrap.pipeline import STAGES
    else:
        from .engine.pipeline import STAGES
    st_plan = None
    if mode() == catalog.HARDROCK and r.get('status') == 'done' and _st_ext():
        from . import transfer
        try:
            st_plan = transfer.plan(S(), pid, rid)
            st_plan['linked'] = transfer.find_linked(_st_ext()['store'], pid)
            st_plan['data_types'] = list(catalog.DATA_TYPES)
            st_plan['presets'] = list(catalog.ST_PRESETS)
        except Exception as e:  # noqa: BLE001 -- the card is optional
            st_plan = dict(error=f'{type(e).__name__}: {e}')
    locs, linked = [], []
    if r.get('status') == 'done':
        from . import localize
        locs = localize.list_local(S().rdir(pid, rid))
        linked = [s['label'] for s in _local_sources(pid, rid)[1:]]
    return render_template('ap/run.html', p=p, r=r, stages=STAGES, page='runs', st_plan=st_plan, locals=locs,
                           local_linked=linked)


def _st_ext():
    return current_app.extensions.get(EXTENSION_KEY[catalog.SOURCETRAP])


@bp.route('/p/<pid>/runs/<rid>/to-st', methods=['POST'])
def to_sourcetrap(pid, rid):
    """Send a finished hard-rock run's inputs, targets and map to a linked Source-Pathway-Trap project; optionally
    start the tracing run (with the Boolean aggregator) at once."""
    if mode() != catalog.HARDROCK or not _st_ext():
        abort(404)
    _proj(pid); r = _run(pid, rid)
    if r.get('status') != 'done':
        flash('The run has not finished.', 'error'); return redirect(url_for('.run_page', pid=pid, rid=rid))
    from . import transfer
    roles = {k[5:]: v for k, v in request.form.items() if k.startswith('role_')}
    dts = {k[3:]: v for k, v in request.form.items() if k.startswith('dt_')}
    ext = _st_ext()
    try:
        st, rep = transfer.hr_to_st(S(), pid, rid, ext['store'], use_prior=request.form.get('use_prior') == 'on',
                                    data_types=dts, roles=roles)
    except Exception as e:  # noqa: BLE001
        flash(f'Could not send the run: {type(e).__name__}: {e}', 'error')
        return redirect(url_for('.run_page', pid=pid, rid=rid))
    flash(f'Source-Pathway-Trap project "{st["name"]}" {"created" if rep["created"] else "refreshed"}: '
          + '; '.join(rep['done']) + '.', 'success')
    if rep['skipped']:
        flash('Not carried: ' + '; '.join(rep['skipped']) + '.', 'error')
    if request.form.get('run_now') == 'on':
        if not rep['ready']:
            flash('The tracing run was not started: ' + '; '.join(rep['errors']), 'error')
        else:
            preset = request.form.get('preset') or 'Standard'
            if preset in catalog.ST_PRESETS:
                st['preset'] = preset
                st['params'].update({k: v for k, v in catalog.ST_PRESETS[preset].items() if k != 'help'})
                ext['store'].save(st)
            try:
                run = ext['jobs'].submit(st)
                return redirect(url_for('st.run_page', pid=st['id'], rid=run['id']))
            except ValueError as e:
                flash(f'The tracing run was not started: {e}', 'error')
    return redirect(url_for('st.data', pid=st['id']))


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
    return render_template(_tpl('map.html'), p=p, r=r, res=res, page='map', local_areas=_local_areas(pid, rid),
                           local_focus=request.args.get('local', ''))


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
    if is_st():
        return _st_query(w)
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
    if is_st():
        md = S().rdir(pid, rid) / 'outputs' / 'maps'
        figs = sorted(f.name for f in md.glob('st_*.png')) if md.exists() else []
        return render_template('st/validation.html', p=p, r=r, res=res, catalog=C(), page='validation', figs=figs)
    return render_template('ap/validation.html', p=p, r=r, res=res, catalog=C(), page='validation')


@bp.route('/p/<pid>/runs/<rid>/xai')
def xai_page(pid, rid):
    if is_st():
        abort(404)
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
                           descriptions=_file_doc(), st_doc=_st_doc if is_st() else None)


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
    if is_st():
        from .sourcetrap.report import REFERENCES
        return render_template('st/guide.html', catalog=C(), groups=groups, page='guide', references=REFERENCES)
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
                        parameters=c.PARAMETERS, presets=c.PRESETS,
                        algorithms=[] if is_st() else c.ALGORITHMS, optimisers=[] if is_st() else c.OPTIMISERS,
                        data_types=getattr(c, 'DATA_TYPES', {})))


# ------------------------------------------------------------------------------------------ Source-Pathway-Trap
@lru_cache(maxsize=4)
def _st_arrays(path, mtime):
    w = Path(path)
    maps = dict(np.load(w / 'st_maps.npz'))
    meta = json.loads((w / 'results.json').read_text(encoding='utf-8'))
    labels = dict(ST_QUERY_LABELS)
    for i, L in enumerate(meta.get('layers', []), 1):
        n = L['name']
        labels.update({f'L{i}_concentration': f'{n}: unmixed source concentration', f'L{i}_p_above': f'{n}: P(above threshold)',
                       f'L{i}_p95': f'{n}: 95th percentile of the source concentration',
                       f'L{i}_resolution': f'{n}: resolution', f'L{i}_recovery': f'{n}: recovery test'})
    return maps, meta['grid'], labels


ST_QUERY_LABELS = {'source_likelihood': 'Source likelihood', 'source_probability': 'P(source unit above threshold)',
                   'prior': 'Geological plausibility prior', 'placer_potential': 'Placer potential',
                   'trap_efficiency': 'Trap efficiency', 'placer_supply': 'Routed gold supply (relative)',
                   'zones': 'Source zone', 'dispersion': 'Predicted dispersion train',
                   'hybrid_score': 'Hybrid score (percentile)', 'hybrid_class': 'Hybrid class (5 very high ... 1 background)',
                   'wofe_posterior': 'Weights-of-evidence posterior', 'ebf_belief': 'Belief (Bel)',
                   'ebf_disbelief': 'Disbelief (Dis)', 'ebf_uncertainty': 'Uncertainty (Unc)', 'ebf_plausibility': 'Plausibility (Pls)',
                   'hybrid_data_p': 'Unmixing soft label P', 'hybrid_block': 'Hybrid block id',
                   'agg_hr_pct': 'Aggregator: hard-rock percentile (common ground)',
                   'agg_st_pct': 'Aggregator: tracing percentile (common ground)',
                   'agg_class': 'Aggregator class (5 concordant high, 4 concordant medium-high, 3 hard-rock only, 2 tracing only, 1 neither)',
                   'agg_confidence': 'Aggregator confidence ranking (percentile of the ground, 0-1)',
                   'agg_probability': 'Aggregator calibrated probability of an occurrence per cell',
                   'agg_conf_class': 'Aggregator confidence class', 'agg_posterior': 'Aggregator WofE posterior',
                   'agg_belief': 'Aggregator belief (Bel)', 'agg_disbelief': 'Aggregator disbelief (Dis)',
                   'agg_uncertainty': 'Aggregator uncertainty (Unc)', 'agg_plausibility': 'Aggregator plausibility (Pls)',
                   'agg_dist_contact': 'Distance to the nearest lithological contact (m)',
                   'agg_contact_mult': 'Contact types within the halo buffer', 'agg_halo': 'Inferred primary halo (1 halo, 2 contact junction)'}


def _st_query(w):
    """Click query of a Source-Pathway-Trap run: every map value at a WGS84 location."""
    from pyproj import Transformer
    if not (w / 'st_maps.npz').exists():
        abort(404)
    maps, g, labels = _st_arrays(str(w), (w / 'st_maps.npz').stat().st_mtime)
    try:
        lat, lon = float(request.args['lat']), float(request.args['lon'])
    except (KeyError, ValueError):
        abort(400)
    x, y = Transformer.from_crs(4326, g['epsg'], always_xy=True).transform(lon, lat)
    col, row = int((x - g['x0']) // g['cell']), int((g['y1'] - y) // g['cell'])
    out = dict(x=round(x, 1), y=round(y, 1), row=row, col=col, inside=False)
    if 0 <= row < g['H'] and 0 <= col < g['W']:
        i = row * g['W'] + col
        vals = {}
        for k, v in maps.items():
            v = np.asarray(v).ravel()
            if v.size == g['H'] * g['W'] and np.isfinite(v[i]):
                vals[k] = float(v[i])
        out.update(inside=bool(vals), cell_id=int(i), outputs=vals, labels={k: labels.get(k, k) for k in labels if k in vals})
    return jsonify(out)


def _backfill_field_types(p):
    """Layers uploaded before the attribute-type detection get their field profiles once."""
    changed = False
    for l in p['layers']:
        if l['info'].get('kind') == 'vector' and 'field_types' not in l['info'] and l['role'] == 'target':
            try:
                l['info']['field_types'] = ingest.field_types(S().pdir(p['id']) / l['path'], l['info'].get('layer'),
                                                              l['info'].get('fields'))
            except Exception:  # noqa: BLE001 -- a profile is a convenience
                l['info']['field_types'] = {}
            changed = True
    if changed:
        S().save(p)


# data types a geochemistry layer of an alluvial / hard-rock project can be, and what pit results are
IMPORT_SLOT = {'input': {}, 'target': {'geochem': 'samples', 'pits': 'samples', 'zones': 'zones'}}
PIT_TYPE = 'Alluvial placer grade (pits, auger, drill)'


def _import_sources():
    """Projects of the alluvial and hard-rock modules whose layers can be copied into this one."""
    out = []
    for m, label in ((catalog.ALLUVIAL, 'Alluvial Prospectivity Mapping'), (catalog.HARDROCK, 'Hard Rock Prospectivity Mapping')):
        ext = current_app.extensions.get(EXTENSION_KEY[m])
        if not ext:
            continue
        st = ext['store']
        for pr in st.list_projects():
            try:
                full = st.get(pr['id'])
            except KeyError:
                continue
            runs = []
            if m == catalog.HARDROCK:
                for r in st.runs(pr['id']):
                    f = st.rdir(pr['id'], r['id']) / 'outputs' / 'rasters' / 'prospectivity.tif'
                    if r.get('status') == 'done' and f.exists():
                        runs.append(dict(id=r['id'], created=r.get('created'), summary=r.get('summary') or {}))
            out.append(dict(mode=m, module=label, id=pr['id'], name=full['name'], layers=full['layers'], runs=runs))
    return out


def _copy_layer(src_store, src_pid, layer, dst_proj, role, slot, settings):
    import copy
    import shutil
    lid, d = S().new_layer_dir(dst_proj['id'])
    shutil.rmtree(d)
    shutil.copytree(src_store.pdir(src_pid) / 'layers' / layer['id'], d)
    new = copy.deepcopy(layer)
    old_prefix = Path('layers') / layer['id']
    rel = Path(layer['path'])
    try:
        rel = Path('layers') / lid / rel.relative_to(old_prefix)
    except ValueError:
        rel = Path('layers') / lid / rel.name
    new.update(id=lid, role=role, slot=slot, path=rel.as_posix(), settings=settings,
               imported_from=f'{src_store.mode}:{src_pid}:{layer["id"]}')
    dst_proj['layers'].append(new)
    return new


@bp.route('/p/<pid>/import', methods=['GET', 'POST'])
def import_layers(pid):
    """Copy the layers of an alluvial or hard-rock project (the data are the same) into a Source-Pathway-Trap
    project; geochemistry becomes sample layers of the type the user picks, pit results become placer-grade samples,
    and the prospectivity raster of a finished hard-rock run can become the plausibility prior."""
    if not is_st():
        abort(404)
    p = _proj(pid)
    sources = _import_sources()
    if request.method == 'GET':
        return render_template('st/import.html', p=p, sources=sources, catalog=C(), page='data', pit_type=PIT_TYPE)
    key = request.form.get('source', '')
    src = next((x for x in sources if f'{x["mode"]}:{x["id"]}' == key), None)
    if not src:
        flash('Choose a project to import from.', 'error'); return redirect(url_for('.import_layers', pid=pid))
    src_store = current_app.extensions[EXTENSION_KEY[src['mode']]]['store']
    picked = set(request.form.getlist('lid'))
    st_inputs = {s['key']: s for s in C().INPUT_SLOTS}
    have_single = {(l['role'], l['slot']) for l in p['layers']}
    done, skipped = [], []
    for l in src['layers']:
        if l['id'] not in picked:
            continue
        if l['role'] == 'input':
            slot = l['slot'] if l['slot'] in st_inputs else None
            if slot is None:
                skipped.append(f'{l["name"]} (no matching container)'); continue
            if not st_inputs[slot].get('multi') and ('input', slot) in have_single:
                skipped.append(f'{l["name"]} ({st_inputs[slot]["label"]} already has a layer)'); continue
            spec = st_inputs[slot]
            sett = {a['key']: l['settings'].get(a['key'], a.get('default', '')) for a in spec.get('attributes', [])}
            _copy_layer(src_store, src['id'], l, p, 'input', slot, sett); have_single.add(('input', slot))
            done.append(l['name'])
        else:
            slot = IMPORT_SLOT['target'].get(l['slot'])
            if slot is None:
                skipped.append(f'{l["name"]} (a target raster has no sample values to trace)'); continue
            if slot == 'samples':
                from . import transfer
                kind, ft = transfer.target_kind(l, src_store.pdir(src['id']))
                if kind == 'occurrences':          # a label column (Au; Au, Cu ...): known occurrences, not samples
                    s_ = l['settings']
                    sett = dict(value_attr=s_.get('value_attr', ''), positive_classes=s_.get('positive_classes', ''),
                                value_type=s_.get('value_type') or 'auto', cutoff=0.0)
                    _copy_layer(src_store, src['id'], l, p, 'target', 'occurrences', sett)
                    done.append(f'{l["name"]} -> known occurrences (labels: {(ft or {}).get("text", "")})'); continue
            if slot == 'samples':
                dt = PIT_TYPE if l['slot'] == 'pits' else request.form.get(f'dt_{l["id"]}', 'Stream sediment')
                if dt not in C().DATA_TYPES:
                    dt = 'Stream sediment'
                sett = dict(value_attr=l['settings'].get('value_attr', ''), data_type=dt, detection_limit=0.0,
                            cutoff=float(l['settings'].get('cutoff') or 0) if request.form.get('keep_cutoff') else 0.0,
                            flatness_attr='')
            else:
                sett = dict(value_attr=l['settings'].get('value_attr', ''), filter_value=l['settings'].get('filter_value', ''))
            _copy_layer(src_store, src['id'], l, p, 'target', slot, sett)
            done.append(f'{l["name"]} -> {"samples (" + sett["data_type"] + ")" if slot == "samples" else "known zones"}')
    rid = request.form.get('prior_run')
    if rid and src['mode'] == catalog.HARDROCK and any(r['id'] == rid for r in src['runs']):
        if ('input', 'prior') in have_single:
            skipped.append('hard-rock prospectivity (the favourability raster container already has a layer)')
        else:
            import shutil
            f = src_store.rdir(src['id'], rid) / 'outputs' / 'rasters' / 'prospectivity.tif'
            lid, d = S().new_layer_dir(pid)
            (d / 'upload').mkdir()
            dst = d / 'upload' / 'prospectivity.tif'
            shutil.copy2(f, dst)
            info = ingest.inspect_raster(dst)
            lay = dict(id=lid, role='input', slot='prior', name=f'Hard-rock prospectivity ({src["name"]}, run {rid})',
                       filename='prospectivity.tif', path=dst.relative_to(S().pdir(pid)).as_posix(), info=info, settings={},
                       imported_from=f'hardrock:{src["id"]}:run:{rid}')
            try:
                ingest.write_preview(lay, dst, d)
            except Exception as e:  # noqa: BLE001 -- a preview is a convenience
                lay['preview_error'] = str(e)
            p['layers'].append(lay); done.append(lay['name'] + ' -> plausibility prior')
    S().save(p)
    if done:
        flash('Imported: ' + '; '.join(done) + '.', 'success')
    if skipped:
        flash('Not imported: ' + '; '.join(skipped) + '.', 'error')
    if not done and not skipped:
        flash('Nothing was selected.', 'error')
    return redirect(url_for('.data', pid=pid))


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
    # Source-Pathway-Trap Gold Tracing
    'source_tracing.tif': 'All tracing bands: source likelihood, P(source above threshold), plausibility prior, zones, placer potential, trap efficiency, routed supply, dispersion train',
    'source_likelihood.tif': 'Source likelihood (0-1): P(source unit above threshold) x plausibility prior',
    'placer_potential.tif': 'Placer potential (0-1): routed gold supply from the source zones x trap efficiency, on valley floors',
    'geomorphology.tif': 'Geomorphic indices of the pathway: slope, SPI, STI, TWI, stream power, ksn, chi, slope break, energy loss, height above drainage, valley width, contributing area',
    'source_pathway_trap.gpkg': 'Every vector layer in one GeoPackage',
    'source_zones.shp': 'Source zones: connected cells of highest source likelihood, with area, probability and prior',
    'source_to_trap_paths.shp': 'Flow path from each source zone downstream, with the predicted concentration and the best trap on it',
    'followup_sites.shp': 'Where to sample next and why (drainage: sites that halve the search area; soil: least-resolved blocks)',
    'structure_intersections.shp': 'Structure-structure and structure-contact intersection points',
    'source_zones.csv': 'Source zones table with coordinates', 'source_to_trap_paths.csv': 'Source-to-trap paths: length, anomalous length, concentration at 0/1/2/5 km, best trap',
    'followup_sites.csv': 'Follow-up sample sites with their reason', 'model_variants.csv': 'Every transport / erosion variant and the two baselines: held-out error, paired test, decision',
    'smoothing_curves.csv': 'Held-out error against the smoothing strength of every variant (how the smoothing was chosen)',
    'validation_known_occurrences.csv': 'Known occurrences against the prior, the samples-only probability and the combined likelihood (AUC, capture)',
    'placer_consistency.csv': 'Placer potential against the concentrate / placer-grade values (a consistency check, not independent)',
    'source_pathway_trap.json': 'The whole run result in one file',
    'source_pathway_trap_report.pdf': 'Run report (PDF)', 'source_pathway_trap_report.docx': 'Run report (Word)',
    'st_map_prior.png': 'Plausibility prior map: classes by share of the ground, with source zones and samples (projected CRS)',
    'st_map_source_probability.png': 'Map of the probability that the source unit is above the threshold, in fixed probability classes',
    'st_map_source_likelihood.png': 'Source likelihood map: classes by share of the ground, with the source zones outlined',
    'st_map_placer.png': 'Placer potential map: classes by share of the valley floor, with the source-to-trap flow paths',
    'st_cv.png': 'Held-out predictions and model variants against inverse-distance and median baselines',
    'st_hawkes.png': 'Conformity with the Hawkes (1976) productivity increments',
    'st_geo_ksn.png': 'Channel steepness (ksn) map in classes by share of the channel cells',
    'st_geo_chi.png': 'Chi map in classes by share of the channel cells',
    'st_geo_slope_break.png': 'Slope-break map (positive: the gradient falls, a trap) in classes by share of the channel cells',
    'st_geo_twi.png': 'Topographic wetness index map in classes by share of the ground',
    'hybrid_prospectivity.tif': 'Hybrid model, 9 bands with the run CRS: score (percentile), class 1-5, WofE posterior, Bel, Dis, Unc, Pls, unmixing soft label, block id',
    'hybrid_score.tif': 'Hybrid source prospectivity score (percentile 0-1) with the run CRS',
    'hybrid_class.tif': 'Hybrid classes by area: 5 top 2%, 4 top 2-5%, 3 top 5-10%, 2 top 10-25%, 1 rest (colour table, run CRS)',
    'hybrid_tiles.shp': 'Hybrid map as square polygon tiles (with .shx .dbf .prj .cpg): mean / max score, class, WofE, Bel, Dis, Unc, Pls, prior, unmixing P',
    'hybrid_blocks.shp': 'Analysis blocks: held-out correlation, strength, associative factor and a one-line interpretation',
    'hybrid_subzones.shp': 'Subzones of the final hybrid model (uniform blocks or adaptive quadtree leaves): depth, size, samples, mean / max score, share of high classes',
    'hybrid_subzones.csv': 'Subzones of the final hybrid model as a table',
    'aggregator.tif': 'Boolean aggregator, 14 bands with the run CRS: hard-rock and tracing percentiles, class, confidence ranking, confidence class, WofE posterior, Bel, Dis, Unc, Pls, distance to contact, contact multiplicity, halo, calibrated probability',
    'agg_class.tif': 'Aggregator classes: 5 concordant high, 4 concordant medium-high, 3 hard-rock only, 2 tracing only, 1 neither (colour table, run CRS)',
    'agg_confidence_rank.tif': 'Confidence ranking per cell: percentile of the ground (0-1, run CRS); use it to order ground',
    'agg_probability.tif': 'Calibrated probability that a cell holds a known-type occurrence (run CRS); written only with 3 or more occurrences',
    'agg_probability_calibration.csv': 'Probability reliability per area band: area, probability range, expected and observed occurrences',
    'agg_tiles.shp': 'Aggregator per square tile: percentiles, class, confidence ranking, probability (mean, max), WofE, Bel/Dis/Unc/Pls, contact distance, multiplicity, halo, lithology',
    'agg_zones.shp': 'Concordant zones (class 4-5) ranked by confidence: area, occurrences, probability (mean, max, any), halo share, lithology, centre',
    'agg_haloes.shp': 'Inferred primary haloes: concordant ground within the supported contact buffer (junctions flagged)',
    'agg_zones.csv': 'Concordant zones as a table', 'agg_limits_search.csv': 'Aggregator limit search: share of occurrences and area, Youden J and contrast per limit pair',
    'agg_folds.csv': 'Aggregator held-out check per spatial group', 'agg_evidence.csv': 'Weights of evidence and belief of every aggregator evidence class',
    'agg_halo_buffers.csv': 'Contact buffer widths tested for the halo: contrast and studentised contrast',
    'agg_lithology.csv': 'Per lithology: area, occurrences, concordant share, mean confidence, halo area',
    'agg_prediction_area.csv': 'Prediction-area curve of the aggregator confidence',
    'st_agg_map.png': 'Aggregator classes and inferred haloes in projected coordinates',
    'st_agg_confidence.png': 'Confidence ranking map: classes by share of the ground with their area and occurrences (projected CRS)',
    'st_agg_probability.png': 'Calibrated probability map: classes by share of the ground with their probability range',
    'st_agg_belief.png': 'Evidential belief (Bel) map in classes by share of the ground',
    'st_agg_uncertainty.png': 'Evidential uncertainty (Unc) map in classes by share of the ground (dark: most decisive evidence)',
    'st_agg_probability_calibration.png': 'Probability reliability chart: expected against observed occurrences per area band',
    'st_agg_analytics.png': 'Aggregator analytics: limit search, prediction-area, concentration-area fractal, lithology',
    'hybrid_cv.csv': 'Every method scored on the same spatial-block folds (objective, Spearman, rank-biserial, per fold)',
    'hybrid_folds.csv': 'Outer folds: optimiser chosen, block count, inner and outer scores',
    'hybrid_evidence_weights.csv': 'Weights of evidence, belief and disbelief of every evidence class, and each layer reliability',
    'hybrid_blocks.csv': 'Per-block held-out correlation and interpretation',
    'hybrid_block_factors.csv': 'Per-block correlations, partial correlations, eigenvalues and loadings, drop-one tests',
    'hybrid_convergence.csv': 'Best cross-validated score against evaluations for every optimiser (final model)',
    'st_hybrid_map.png': 'Hybrid prospectivity classes in projected coordinates (CRS, north arrow, scale bar, legend)',
    'st_hybrid_wofe.png': 'Weights-of-evidence posterior map of the hybrid, in classes by share of the ground',
    'st_hybrid_belief.png': 'Belief (Bel) map of the hybrid, in classes by share of the ground',
    'st_hybrid_uncertainty.png': 'Uncertainty (Unc) map of the hybrid, in classes by share of the ground (dark: most decisive evidence)',
    'st_hybrid_cv.png': 'Cross-validated comparison of methods and optimiser convergence',
    'st_hybrid_blocks.png': 'Held-out correlation per block and eigenvalues of the factor analysis',
    'st_hybrid_weights.png': 'Weights of evidence of every evidence class',
}


def _file_doc():
    return _FILE_DOC


def _st_doc(name):
    """Per-layer Source-Pathway-Trap files are named after the sample layer."""
    for pre, text in (('units_', 'Source units of one sample layer: unmixed concentration, P5/P50/P95, P(above threshold), resolution, recovery'),
                      ('samples_', 'Samples of one layer: observed, fitted, held-out prediction and error, inverse-distance prediction, unit'),
                      ('source_units_', 'Source units (sub-catchments or soil blocks) of one sample layer with their unmixed values')):
        if name.startswith(pre):
            return text
    if name.startswith('st_resolution_L'):
        return 'Model resolution map of one sample layer, in fixed classes (white: no sample sees the unit)'
    if name.startswith('st_recovery_L'):
        return 'Point-spread recovery map of one sample layer: recovered in its unit, in a neighbour, or missed'
    if name.endswith('_unmixing.tif'):
        return 'Unmixing of one sample layer: source concentration, P(above threshold), 95th percentile, resolution, recovery'
    return None


# ------------------------------------------------------------------------------------------ localisation
# A finished regional run (and the run linked to it: hard-rock <-> Source-Pathway-Trap), clipped to a local polygon
# and interpreted there (localize.py). The regional outputs are only read; each localisation is runs/<rid>/local/<lid>/.
def _ext_of(m):
    return current_app.extensions.get(EXTENSION_KEY[m])


def _local_sources(pid, rid, include_linked=True):
    """The runs a localisation reads: this run, and (when finished) the hard-rock run it came from or the tracing run it
    was sent to. Hard-rock first."""
    from . import localize
    p = _proj(pid); r = _run(pid, rid); m = mode()
    me = dict(label=localize.SHORT[m], mode=m, rdir=str(S().rdir(pid, rid)), pid=pid, rid=rid, project=p['name'])
    out = [me]
    if not include_linked:
        return out
    try:
        if m == catalog.HARDROCK and _ext_of(catalog.SOURCETRAP):
            st_store = _ext_of(catalog.SOURCETRAP)['store']
            cand = None
            link = r.get('st_link') or {}
            if link.get('pid') and link.get('rid'):
                try:
                    j = st_store.get_run(link['pid'], link['rid'])
                    if j.get('status') == 'done':
                        cand = (link['pid'], j)
                except KeyError:
                    cand = None
            if cand is None:
                from . import transfer
                stp = transfer.find_linked(st_store, pid)
                if stp:
                    done = [j for j in st_store.runs(stp['id']) if j.get('status') == 'done']
                    if done:
                        cand = (stp['id'], done[0])
            if cand:
                spid, j = cand
                out.append(dict(label=localize.SHORT[catalog.SOURCETRAP], mode=catalog.SOURCETRAP,
                                rdir=str(st_store.rdir(spid, j['id'])), pid=spid, rid=j['id'], project=st_store.get(spid)['name']))
        elif m == catalog.SOURCETRAP and _ext_of(catalog.HARDROCK):
            lk = p.get('linked_hr') or {}
            if lk.get('pid') and lk.get('rid'):
                hs = _ext_of(catalog.HARDROCK)['store']
                try:
                    j = hs.get_run(lk['pid'], lk['rid'])
                    if j.get('status') == 'done':
                        out.insert(0, dict(label=localize.SHORT[catalog.HARDROCK], mode=catalog.HARDROCK,
                                           rdir=str(hs.rdir(lk['pid'], lk['rid'])), pid=lk['pid'], rid=lk['rid'],
                                           project=hs.get(lk['pid'])['name']))
                except KeyError:
                    pass
    except Exception:  # noqa: BLE001 -- a linked run is a bonus; this run is always localised
        pass
    if out[0] is not me:                     # this run first in the list shown, hard-rock first in the work
        return [me] + [x for x in out if x is not me]
    return out


def _local_areas(pid, rid):
    """Finished localisations to draw on this run's map: its own, and (a tracing run) those made from its hard-rock run."""
    from . import localize
    out = []
    for j in localize.list_local(S().rdir(pid, rid)):
        if j.get('status') == 'done':
            out.append(dict(id=j['id'], name=j['name'],
                            url=url_for('.local_file', pid=pid, rid=rid, lid=j['id'], rel='web/aoi.geojson'),
                            page=url_for('.local_page', pid=pid, rid=rid, lid=j['id'])))
    if mode() == catalog.SOURCETRAP and _ext_of(catalog.HARDROCK):
        lk = _proj(pid).get('linked_hr') or {}
        hs = _ext_of(catalog.HARDROCK)['store']
        if lk.get('pid') and lk.get('rid'):
            try:
                for j in localize.list_local(hs.rdir(lk['pid'], lk['rid'])):
                    if j.get('status') == 'done' and any(s.get('rid') == rid for s in j.get('sources', [])):
                        out.append(dict(id=j['id'], name=j['name'],
                                        url=url_for('hr.local_file', pid=lk['pid'], rid=lk['rid'], lid=j['id'], rel='web/aoi.geojson'),
                                        page=url_for('hr.local_page', pid=lk['pid'], rid=lk['rid'], lid=j['id'])))
            except KeyError:
                pass
    return out


def _local(pid, rid, lid):
    from . import localize
    try:
        d = localize.ldir(S().rdir(pid, rid), lid)
    except KeyError:
        abort(404)
    j = read_json(d / 'local.json')
    if j is None:
        abort(404)
    return d, j


@bp.route('/p/<pid>/runs/<rid>/local', methods=['POST'])
def local_start(pid, rid):
    """Upload the polygon of a local area of interest and start its localisation."""
    from . import localize
    p = _proj(pid); r = _run(pid, rid)
    if r.get('status') != 'done':
        flash('Localisation is available when the run has finished.', 'error')
        return redirect(url_for('.run_page', pid=pid, rid=rid))
    lid = localize.new_id()
    out = localize.ldir(S().rdir(pid, rid), lid)
    try:
        path = localize.save_upload(request.files.getlist('file'), out / 'upload')
    except localize.LocalError as e:
        import shutil
        shutil.rmtree(out, ignore_errors=True)
        flash(str(e), 'error'); return redirect(url_for('.run_page', pid=pid, rid=rid) + '#local')
    name = (request.form.get('name') or '').strip() or path.stem
    srcs = _local_sources(pid, rid, include_linked=request.form.get('linked', 'on') == 'on')
    order = {catalog.HARDROCK: 0, catalog.ALLUVIAL: 0, catalog.SOURCETRAP: 1}
    job = dict(id=lid, name=name[:80], aoi_name=path.name, aoi_path=str(path),
               sources=sorted(srcs, key=lambda s: order.get(s['mode'], 2)))
    localize.start(job, out)
    flash(f'Localisation "{job["name"]}" started for {", ".join(s["label"] for s in job["sources"])} '
          f'({p["name"]}).', 'success')
    return redirect(url_for('.local_page', pid=pid, rid=rid, lid=lid))


@bp.route('/p/<pid>/runs/<rid>/local/<lid>')
def local_page(pid, rid, lid):
    p = _proj(pid); r = _run(pid, rid)
    d, j = _local(pid, rid, lid)
    summ = read_json(d / 'tables' / 'local_summary.json') if j.get('status') == 'done' else None
    bundle = next(iter(sorted(d.glob('local_*.zip'))), None)
    maps = {}
    for s in (summ or {}).get('sections', []):
        if s.get('error'):
            continue
        figs = s.get('figures') or []
        s['fig_order'] = [f for f in figs if f['file'].endswith('_locator.png')] + [f for f in figs if not f['file'].endswith('_locator.png')]
        bp_name = {catalog.HARDROCK: 'hr', catalog.ALLUVIAL: 'ap', catalog.SOURCETRAP: 'st'}[s['mode']]
        try:
            maps[s['rid']] = url_for(f'{bp_name}.results_map', pid=s['pid'], rid=s['rid'], local=lid)
        except Exception:  # noqa: BLE001
            pass
    return render_template('ap/local.html', p=p, r=r, L=j, S=summ, page='runs', lid=lid,
                           bundle=bundle.name if bundle else None, maps=maps,
                           has_docx=(d / 'report' / 'local_interpretation.docx').exists(),
                           has_pdf=(d / 'report' / 'local_interpretation.pdf').exists())


@bp.route('/p/<pid>/runs/<rid>/local/<lid>/status')
def local_status(pid, rid, lid):
    d, j = _local(pid, rid, lid)
    logf = d / 'log.txt'
    lines = logf.read_text(encoding='utf-8', errors='replace').splitlines()[-30:] if logf.exists() else []
    return jsonify(dict(status=j.get('status'), progress=j.get('progress'), stage=j.get('stage'), error=j.get('error'), log=lines))


@bp.route('/p/<pid>/runs/<rid>/local/<lid>/file/<path:rel>')
def local_file(pid, rid, lid, rel):
    d, _ = _local(pid, rid, lid)
    full = safe_join(str(d), rel)
    if not full or not Path(full).is_file() or Path(full).relative_to(d).parts[0] == 'upload':
        abort(404)
    inline = request.args.get('inline') == '1' or full.endswith('.geojson')
    # explicit: Windows reads types from its registry, which often has no entry for .geojson
    mt = 'application/geo+json' if full.endswith('.geojson') else None
    return send_file(full, as_attachment=not inline, max_age=0, mimetype=mt)


@bp.route('/p/<pid>/runs/<rid>/local/<lid>/delete', methods=['POST'])
def local_delete(pid, rid, lid):
    import shutil
    from . import localize
    d, j = _local(pid, rid, lid)
    if j.get('status') in ('queued', 'running') and lid in localize._ACTIVE:
        flash('Wait for the localisation to finish before deleting it.', 'error')
        return redirect(url_for('.local_page', pid=pid, rid=rid, lid=lid))
    shutil.rmtree(d, ignore_errors=True)
    flash(f'Localisation "{j.get("name")}" deleted (the regional results are unchanged).', 'success')
    return redirect(url_for('.run_page', pid=pid, rid=rid) + '#local')
