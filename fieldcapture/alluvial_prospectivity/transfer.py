"""Hard-rock prospectivity -> Source-Pathway-Trap: carry a finished hard-rock run's data into a tracing project.

What is carried (copied, the hard-rock project is never changed):
  inputs        boundary, geology (with its lithology attribute), contours / DEM, streams, structures, SPI / STI;
  targets       point layers with measured values (numeric / integer) become gold-evidence SAMPLES (their data type is
                guessed from the layer name: soil, stream sediment, concentrate, rock chip, pit; change it on the Data
                page); point layers with labels (categorical, multi-categorical, ordinal; e.g. Label = Au; Au, Cu) become
                KNOWN OCCURRENCES filtered on the same positive classes; polygons become known zones;
  the run       its prospectivity map (and its training cells with out-of-fold percentiles) become the "Hard-rock
                result" layer that the Boolean aggregator overlays with the tracing result; optionally the map is
                also the plausibility prior (off by default: the aggregator then combines two independent lines of
                evidence instead of counting the hard-rock map twice).
The tracing project remembers the run it came from (linked_hr); sending the same hard-rock project again refreshes
the layers it carried before and keeps anything uploaded by hand.
"""
from __future__ import annotations

import copy
import shutil
import time
from pathlib import Path

from . import catalog, ingest

GUESS_TYPE = [(('soil', 'b-horizon', 'b horizon', 'loam'), 'Soil'),
              (('stream', 'sediment', 'bleg', 'drainage', 'creek'), 'Stream sediment'),
              (('concentrate', 'pan', 'hmc', 'heavy'), 'Heavy-mineral / pan concentrate'),
              (('rock', 'chip', 'outcrop', 'grab', 'channel', 'trench', 'reef', 'vein'), 'Rock chip / outcrop'),
              (('pit', 'auger', 'placer', 'alluvial', 'shaft'), 'Alluvial placer grade (pits, auger, drill)')]


def guess_data_type(name, slot):
    low = (name or '').lower()
    for words, dt in GUESS_TYPE:
        if any(w in low for w in words):
            return dt
    return 'Rock chip / outcrop' if slot == 'pits' else 'Soil'


def target_kind(layer, pdir):
    """'samples' (measured values), 'occurrences' (labels) or 'zones' / None, with the detected profile."""
    s = layer.get('settings') or {}
    if layer['slot'] == 'zones':
        return 'zones', None
    if layer['slot'] not in ('pits', 'geochem'):
        return None, None
    att = s.get('value_attr')
    ft = ((layer.get('info') or {}).get('field_types') or {}).get(att)
    if ft is None and att:
        try:
            ft = ingest.field_types(Path(pdir) / layer['path'], (layer.get('info') or {}).get('layer'), [att]).get(att)
        except Exception:  # noqa: BLE001
            ft = None
    kind = s.get('value_type') or 'auto'
    if kind == 'auto':
        kind = (ft or {}).get('kind', 'numeric')
    return ('samples' if kind in ('numeric', 'integer') else 'occurrences'), ft


def plan(hr_store, hr_pid, rid):
    """What would be carried, for the form on the hard-rock run page."""
    proj = hr_store.get(hr_pid)
    run = hr_store.get_run(hr_pid, rid)
    layers = run.get('layers') or proj['layers']
    st_in = {s['key'] for s in catalog.view(catalog.SOURCETRAP).INPUT_SLOTS}
    rows = []
    for l in layers:
        if l['role'] == 'input':
            rows.append(dict(id=l['id'], name=l['name'], role='input', slot=l['slot'],
                             to=l['slot'] if l['slot'] in st_in and l['slot'] != 'extra' else None))
        else:
            to, ft = target_kind(l, hr_store.pdir(hr_pid))
            rows.append(dict(id=l['id'], name=l['name'], role='target', slot=l['slot'], to=to,
                             kind=(ft or {}).get('kind'), detected=(ft or {}).get('text'),
                             data_type=guess_data_type(l['name'], l['slot']) if to == 'samples' else None))
    has_map = (hr_store.rdir(hr_pid, rid) / 'outputs' / 'rasters' / 'prospectivity.tif').exists()
    return dict(project=proj, run=run, rows=rows, has_map=has_map,
                samples=sum(r['to'] == 'samples' for r in rows), occurrences=sum(r['to'] == 'occurrences' for r in rows))


def _copy_layer(src_dir, layer, st_store, st_proj, role, slot, settings, tag):
    lid, d = st_store.new_layer_dir(st_proj['id'])
    shutil.rmtree(d)
    shutil.copytree(Path(src_dir) / 'layers' / layer['id'], d)
    new = copy.deepcopy(layer)
    rel = Path(layer['path'])
    try:
        rel = Path('layers') / lid / rel.relative_to(Path('layers') / layer['id'])
    except ValueError:
        rel = Path('layers') / lid / rel.name
    new.update(id=lid, role=role, slot=slot, path=rel.as_posix(), settings=settings, imported_from=tag)
    st_proj['layers'].append(new)
    return new


def _raster_layer(st_store, st_proj, src, slot, name, tag, extra_files=()):
    lid, d = st_store.new_layer_dir(st_proj['id'])
    (d / 'upload').mkdir()
    dst = d / 'upload' / Path(src).name
    shutil.copy2(src, dst)
    for f in extra_files:
        if Path(f).exists():
            shutil.copy2(f, d / 'upload' / Path(f).name)
    info = ingest.inspect_raster(dst)
    lay = dict(id=lid, role='input', slot=slot, name=name, filename=dst.name,
               path=dst.relative_to(st_store.pdir(st_proj['id'])).as_posix(), info=info, settings={}, imported_from=tag)
    try:
        ingest.write_preview(lay, dst, d)
    except Exception as e:  # noqa: BLE001 -- a preview is a convenience
        lay['preview_error'] = str(e)
    st_proj['layers'].append(lay)
    return lay


def find_linked(st_store, hr_pid):
    for pr in st_store.list_projects():
        try:
            full = st_store.get(pr['id'])
        except KeyError:
            continue
        if (full.get('linked_hr') or {}).get('pid') == hr_pid:
            return full
    return None


def hr_to_st(hr_store, hr_pid, rid, st_store, *, use_prior=False, data_types=None, roles=None, log=print):
    """Copy a finished hard-rock run's inputs, targets and map into a (new or linked) tracing project.

    data_types: {hr layer id: ST data type} for sample layers; roles: {hr layer id: 'samples'|'occurrences'|'skip'}.
    Returns (st_project, report dict)."""
    p = plan(hr_store, hr_pid, rid)
    proj, run = p['project'], p['run']
    if run.get('status') != 'done':
        raise ValueError('the hard-rock run has not finished')
    src_dir = hr_store.pdir(hr_pid)
    st = find_linked(st_store, hr_pid)
    created = st is None
    if created:
        st = st_store.create_project(f'{proj["name"]} (from hard-rock)',
                                     f'Carried from the hard-rock project "{proj["name"]}", run {rid}.')
    else:                                     # refresh what was carried before; keep layers uploaded by hand
        keep = []
        for l in st['layers']:
            if str(l.get('imported_from', '')).startswith(f'hardrock:{hr_pid}:'):
                shutil.rmtree(st_store.pdir(st['id']) / 'layers' / l['id'], ignore_errors=True)
            else:
                keep.append(l)
        st['layers'] = keep
    tag = f'hardrock:{hr_pid}:{rid}'
    st_inputs = {s['key']: s for s in catalog.view(catalog.SOURCETRAP).INPUT_SLOTS}
    have = {(l['role'], l['slot']) for l in st['layers']}
    layers = {l['id']: l for l in (run.get('layers') or proj['layers'])}
    done, skipped = [], []
    for r in p['rows']:
        l = layers[r['id']]
        role = (roles or {}).get(r['id']) or r['to']
        if role in (None, 'skip'):
            skipped.append(f'{l["name"]} ({"not used by the tracing" if r["to"] is None else "skipped"})'); continue
        if r['role'] == 'input':
            spec = st_inputs[r['to']]
            if not spec.get('multi') and ('input', r['to']) in have:
                skipped.append(f'{l["name"]} ({spec["label"]} already has a layer)'); continue
            sett = {a['key']: l['settings'].get(a['key'], a.get('default', '')) for a in spec.get('attributes', [])}
            _copy_layer(src_dir, l, st_store, st, 'input', r['to'], sett, f'{tag}:{l["id"]}')
            have.add(('input', r['to'])); done.append(f'{l["name"]} -> {spec["label"]}')
            continue
        s = l['settings']
        if role == 'samples':
            dt = (data_types or {}).get(r['id']) or r.get('data_type') or guess_data_type(l['name'], l['slot'])
            if dt not in catalog.DATA_TYPES:
                dt = 'Soil'
            sett = dict(value_attr=s.get('value_attr', ''), data_type=dt, detection_limit=0.0, cutoff=0.0, flatness_attr='')
            _copy_layer(src_dir, l, st_store, st, 'target', 'samples', sett, f'{tag}:{l["id"]}')
            done.append(f'{l["name"]} -> gold evidence samples ({dt})')
        elif role == 'occurrences':
            if l['slot'] == 'zones':
                sett = dict(value_attr=s.get('value_attr', ''), filter_value=s.get('filter_value', ''))
                _copy_layer(src_dir, l, st_store, st, 'target', 'zones', sett, f'{tag}:{l["id"]}')
                done.append(f'{l["name"]} -> known mineralised zones'); continue
            sett = dict(value_attr=s.get('value_attr', ''), positive_classes=s.get('positive_classes', ''),
                        value_type=s.get('value_type') or 'auto',
                        cutoff=float(s.get('cutoff') or 0) if r.get('kind') in ('numeric', 'integer') else 0.0)
            _copy_layer(src_dir, l, st_store, st, 'target', 'occurrences', sett, f'{tag}:{l["id"]}')
            done.append(f'{l["name"]} -> known occurrences'
                        + (f' (labels {sett["positive_classes"] or "detected gold labels"})' if r.get('kind') not in ('numeric', 'integer') else ''))
        elif role == 'zones':
            sett = dict(value_attr=s.get('value_attr', ''), filter_value=s.get('filter_value', ''))
            _copy_layer(src_dir, l, st_store, st, 'target', 'zones', sett, f'{tag}:{l["id"]}')
            done.append(f'{l["name"]} -> known mineralised zones')
    out = hr_store.rdir(hr_pid, rid) / 'outputs'
    f = out / 'rasters' / 'prospectivity.tif'
    if f.exists():
        tc = out / 'vectors' / 'training_cells'
        extra = [tc.with_suffix(x) for x in ('.shp', '.shx', '.dbf', '.prj', '.cpg')] + [out / 'rasters' / 'prospect_class.tif']
        lay = _raster_layer(st_store, st, f, 'hr_result', f'Hard-rock prospectivity ({proj["name"]}, run {rid})',
                            f'{tag}:run', extra)
        lay['hr_link'] = dict(pid=hr_pid, rid=rid, project=proj['name'], oof='training_cells.shp',
                              summary=run.get('summary') or {})
        done.append('hard-rock prospectivity map -> hard-rock result (for the Boolean aggregator)')
        if use_prior:
            if ('input', 'prior') in have:
                skipped.append('prior (the favourability raster container already has a layer)')
            else:
                _raster_layer(st_store, st, f, 'prior', f'Hard-rock prospectivity as prior (run {rid})', f'{tag}:prior')
                done.append('hard-rock prospectivity map -> plausibility prior')
    # the grid and CRS of the hard-rock run, so both maps share cells
    hp = run.get('params') or {}
    if hp.get('epsg') or (run.get('summary') or {}).get('epsg'):
        st['params']['epsg'] = int(hp.get('epsg') or run['summary']['epsg'])
    if hp.get('cell'):
        st['params']['cell'] = float(hp['cell'])
    st['linked_hr'] = dict(pid=hr_pid, rid=rid, project=proj['name'], transferred=time.strftime('%Y-%m-%d %H:%M:%S'))
    st_store.save(st)
    chk = ingest.check_project(st)
    rep = dict(created=created, done=done, skipped=skipped, ready=chk['ready'], errors=chk['errors'],
               warnings=chk['warnings'])
    log(f'Source-Pathway-Trap project "{st["name"]}" {"created" if created else "refreshed"}: ' + '; '.join(done)
        + (f'. Not carried: {"; ".join(skipped)}' if skipped else '') + '.')
    return st, rep
