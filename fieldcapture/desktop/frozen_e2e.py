"""End-to-end check of the BUILT Windows app, run by .github/workflows/windows-build.yml after the build.

It reproduces the two conditions that stopped the Alluvial Prospectivity module on users' computers, then runs a
complete modelling job through the app's own web interface:

* the app folder is moved into a deep folder, so its _internal folder path is longer than 200 characters (before
  desktop/rthook_windows_paths.py this failed with "DLL load failed while importing _base: The filename or
  extension is too long");
* GDAL_DATA, PROJ_LIB and PROJ_DATA point at a foreign, broken PROJ installation, as QGIS/OSGeo4W consoles do.

Then it uploads a synthetic property (tests/ap_synthetic.py), starts a run with every algorithm family, waits for
it to finish and checks the results, pages and download bundle. It also opens the MRE and drillhole pages. The app
folder is moved back afterwards so the workflow can upload it.

Usage: python desktop/frozen_e2e.py <path to dist\\FieldCapture>
"""
from __future__ import annotations

import http.cookiejar
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEEP_INTERNAL_LENGTH = 205


def _deep_dir(base: Path) -> Path:
    d = base
    i = 0
    while len(str(d / 'FieldCapture' / '_internal')) < DEEP_INTERNAL_LENGTH:
        d = d / f'Extracted FieldCapture Windows package copy {i}'
        i += 1
    return d


class Client:
    def __init__(self, port):
        self.base = f'http://127.0.0.1:{port}'
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
                                                  _NoRedirect())

    def req(self, path, data=None, files=None, timeout=120):
        headers = {}
        body = None
        if files:
            boundary = uuid.uuid4().hex
            parts = []
            for k, v in (data or {}).items():
                for item in (v if isinstance(v, list) else [v]):
                    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{item}\r\n'.encode())
            for k, p in files.items():
                parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{Path(p).name}"\r\n'
                             'Content-Type: application/octet-stream\r\n\r\n'.encode() + Path(p).read_bytes() + b'\r\n')
            body = b''.join(parts) + f'--{boundary}--\r\n'.encode()
            headers['Content-Type'] = f'multipart/form-data; boundary={boundary}'
        elif data is not None:
            body = urllib.parse.urlencode(data, doseq=True).encode()
            headers['Content-Type'] = 'application/x-www-form-urlencoded'
        r = urllib.request.Request(self.base + path, data=body, headers=headers, method='POST' if body is not None else 'GET')
        try:
            resp = self.opener.open(r, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303):
                return e.code, e.headers.get('Location', ''), b''
            raise
        return resp.status, resp.headers.get('Location', ''), resp.read()

    def json(self, path, timeout=120):
        return json.loads(self.req(path, timeout=timeout)[2])


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def _foreign_proj(base: Path) -> dict:
    """A fake QGIS-style PROJ/GDAL data folder holding a proj.db that is not a database."""
    share = base / 'OSGeo4W' / 'share'
    (share / 'proj').mkdir(parents=True, exist_ok=True)
    (share / 'gdal').mkdir(parents=True, exist_ok=True)
    (share / 'proj' / 'proj.db').write_bytes(b'not a PROJ database' * 100)
    # A foreign GDAL bin folder first on PATH, with a fake gdal DLL: the app must take it off PATH.
    bin_dir = base / 'OSGeo4W' / 'bin'
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / 'gdal309.dll').write_bytes(b'MZ not a real library')
    path = str(bin_dir) + os.pathsep + os.environ.get('PATH', '')
    return dict(PROJ_LIB=str(share / 'proj'), PROJ_DATA=str(share / 'proj'), GDAL_DATA=str(share / 'gdal'),
                PATH=path)


def _start(exe: Path, home: Path, extra_env: dict):
    env = dict(os.environ)
    env.update(extra_env)
    env['FIELDCAPTURE_SKIP_NATIVE_WINDOW'] = '1'
    env['USERPROFILE'] = env['HOME'] = str(home)
    proc = subprocess.Popen([str(exe)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env=env, cwd=str(home))
    lines = []
    threading.Thread(target=lambda: [lines.append(x) for x in proc.stdout], daemon=True).start()
    deadline = time.time() + 120
    while time.time() < deadline:
        for line in list(lines):
            m = re.search(r'Running on http://127\.0\.0\.1:(\d+)', line)
            if m:
                return proc, int(m.group(1)), lines
        if proc.poll() is not None:
            break
        time.sleep(0.3)
    raise SystemExit('the app never reported its port:\n' + ''.join(lines))


def check(c: Client, synthetic: Path):
    st = c.json('/alluvial-prospectivity/selftest.json', timeout=600)
    print('startup:', json.dumps(st['startup']))
    failed = {k: v['detail'] for k, v in st['checks'].items() if not v['ok'] and not v.get('optional')}
    assert st['ok'] and not failed, f'self-test failed: {failed}'
    assert st['startup'].get('redirected_to'), 'the deep install folder was not redirected'
    assert st['startup'].get('removed_env', {}).get('PROJ_LIB'), 'the foreign PROJ_LIB was not ignored'
    removed = [p.lower() for p in st['startup'].get('removed_from_path', [])]
    assert any(p.endswith(os.path.join('osgeo4w', 'bin')) for p in removed), f'foreign GDAL bin kept: {removed}'
    windir = os.environ.get('SystemRoot', 'C:\\Windows').lower()
    assert not any(p.startswith(windir) for p in removed), f'a Windows system folder was taken off PATH: {removed}'
    assert c.req('/alluvial-prospectivity/selftest')[0] == 200

    code, loc, _ = c.req('/alluvial-prospectivity/projects', data=dict(name='Deep folder check'))
    pid = loc.split('/p/')[1].split('/')[0]
    for role, slot, f in [('input', 'boundary', 'boundary.geojson'), ('input', 'geology', 'geology.gpkg'),
                          ('input', 'dem', 'dem.tif'), ('input', 'structures', 'faults.gpkg'),
                          ('target', 'geochem', 'soil_geochem.gpkg')]:
        code, _, _ = c.req(f'/alluvial-prospectivity/p/{pid}/upload/{role}/{slot}', files={'file': synthetic / f})
        assert code in (200, 302), (slot, code)
    chk = c.json(f'/alluvial-prospectivity/p/{pid}/check.json')
    assert chk['ready'], chk
    code, _, _ = c.req(f'/alluvial-prospectivity/p/{pid}/params', data=dict(
        budget=8, population=6, inner_folds=2, n_autoencoders=2, workers=2, repeats=1,
        algorithms=['RandomForest', 'XGBoost', 'DecisionTree', 'LogReg', 'DNN', 'GMDH', 'CNN'],
        optimisers=['DE', 'DogMating'], baselines='on', use_autoencoders='on', use_wofe_features='on',
        ensembles='on', write_report='on', selection_metric='PR-AUC', xai='on', xai_minutes=2, xai_samples=60))
    assert code == 302, code
    code, loc, _ = c.req(f'/alluvial-prospectivity/p/{pid}/run', data={})
    assert '/runs/' in loc, f'run was not started: {loc}'
    rid = loc.rstrip('/').split('/runs/')[1]
    t0 = time.time()
    s = {}
    while time.time() - t0 < 2400:
        s = c.json(f'/alluvial-prospectivity/p/{pid}/runs/{rid}/status')
        if s['status'] not in ('queued', 'running'):
            break
        time.sleep(5)
    print(f'run {rid}: {s["status"]} after {time.time() - t0:.0f} s')
    print('\n'.join(s.get('log', [])[-25:]))
    assert s['status'] == 'done', s.get('error')
    res = c.json(f'/alluvial-prospectivity/p/{pid}/runs/{rid}/results.json')
    assert res['diagnostics']['sentinel']['passed']
    for page in ('map', 'validation', 'xai', 'downloads'):
        assert c.req(f'/alluvial-prospectivity/p/{pid}/runs/{rid}/{page}')[0] == 200, page
    assert res['xai']['tasks'] == ['classification', 'regression'], res.get('xai')
    dl = c.req(f'/alluvial-prospectivity/p/{pid}/runs/{rid}/downloads')[2].decode('utf-8', 'replace')
    bundle = re.search(r'/bundle/([^"\']+\.zip)', dl)
    assert bundle, 'no bundle link on the downloads page'
    z = c.req(f'/alluvial-prospectivity/p/{pid}/runs/{rid}/bundle/{bundle.group(1)}', timeout=300)[2]
    names = zipfile.ZipFile(__import__('io').BytesIO(z)).namelist()
    for need in ('rasters/prospectivity_stack.tif', 'vectors/priority_targets.shp', 'report/alluvial_prospectivity_report.pdf',
                 'rasters/conformal_set.tif', 'maps/xai_shap_beeswarm.png', 'maps/xai_grade_model.png',
                 'tables/xai_counterfactuals.csv', 'report/alluvial_prospectivity_xai_explanation.docx'):
        assert need in names, need
    print('prospectivity run OK:', res['winner'], 'bundle files:', len(names))

    # Re-running: a second run beside the finished one (its summary still empty) must not break the runs list --
    # this used to fail with "UndefinedError: 'dict object' has no attribute 'pr_auc'".
    code, loc2, _ = c.req(f'/alluvial-prospectivity/p/{pid}/run', data={})
    assert '/runs/' in loc2, f'second run was not started: {loc2}'
    rid2 = loc2.rstrip('/').split('/runs/')[1]
    code, _, body = c.req(f'/alluvial-prospectivity/p/{pid}/runs')
    assert code == 200 and rid in body.decode('utf-8', 'replace') and rid2 in body.decode('utf-8', 'replace'), code
    c.req(f'/alluvial-prospectivity/p/{pid}/runs/{rid2}/cancel', data={})
    t0 = time.time()
    while time.time() - t0 < 300:
        if c.json(f'/alluvial-prospectivity/p/{pid}/runs/{rid2}/status')['status'] not in ('queued', 'running'):
            break
        time.sleep(3)
    assert c.req(f'/alluvial-prospectivity/p/{pid}/runs')[0] == 200
    print('second run started, listed and cancelled; runs page OK')

    for path in ('/', '/mre-targets', '/drillhole-3d', '/drillhole-sections', '/analytics', '/gis', '/gis/viewer'):
        code = c.req(path)[0]
        assert code in (200, 302), (path, code)


def check_hardrock(c: Client, synthetic: Path):
    """Hard Rock Gold Prospectivity Mapping: same engine, hard-rock heuristics, medium/high terrain only."""
    HR = '/hardrock-prospectivity'
    home = c.req('/')[2].decode('utf-8', 'replace')
    assert HR + '/' in home, 'Hard Rock Prospectivity menu entry missing'
    for page in ('/', '/guide', '/selftest'):
        code, _, body = c.req(HR + page)
        assert code == 200 and b'Hard Rock Gold Prospectivity Mapping' in body, page
    code, loc, _ = c.req(HR + '/projects', data=dict(name='Hard rock check'))
    pid = loc.split('/p/')[1].split('/')[0]
    for role, slot, f in [('input', 'boundary', 'boundary.geojson'), ('input', 'geology', 'geology.gpkg'),
                          ('input', 'dem', 'dem.tif'), ('input', 'structures', 'faults.gpkg'),
                          ('target', 'geochem', 'soil_geochem.gpkg')]:
        code, _, _ = c.req(f'{HR}/p/{pid}/upload/{role}/{slot}', files={'file': synthetic / f})
        assert code in (200, 302), (slot, code)
    assert c.json(f'{HR}/p/{pid}/check.json')['ready']
    code, _, _ = c.req(f'{HR}/p/{pid}/params', data=dict(
        budget=8, population=6, inner_folds=2, n_autoencoders=2, workers=2, repeats=1,
        algorithms=['RandomForest', 'XGBoost', 'LogReg', 'GMDH', 'CNN'], optimisers=['DE', 'Wildcat'],
        tuning='race', race_trials=5, race_finalists=2, refine_budget=6,
        baselines='on', use_autoencoders='on', use_wofe_features='on', ensembles='on', write_report='on',
        selection_metric='PR-AUC', xai='on', xai_minutes=2, xai_samples=60))
    assert code == 302, code
    code, loc, _ = c.req(f'{HR}/p/{pid}/run', data={})
    assert '/runs/' in loc, f'hard-rock run was not started: {loc}'
    rid = loc.rstrip('/').split('/runs/')[1]
    t0 = time.time(); s = {}
    while time.time() - t0 < 2400:
        s = c.json(f'{HR}/p/{pid}/runs/{rid}/status')
        if s['status'] not in ('queued', 'running'):
            break
        time.sleep(5)
    print(f'hard-rock run {rid}: {s["status"]} after {time.time() - t0:.0f} s')
    print('\n'.join(s.get('log', [])[-25:]))
    assert s['status'] == 'done', s.get('error')
    res = c.json(f'{HR}/p/{pid}/runs/{rid}/results.json')
    assert res['diagnostics']['sentinel']['passed']
    assert res['stack']['terrain']['modelled_ha'] < res['stack']['terrain']['property_ha']
    assert 'hardrock_score' in res['stack']['features'] and 'trap_score' not in res['stack']['features']
    for page in ('map', 'validation', 'xai', 'downloads'):
        assert c.req(f'{HR}/p/{pid}/runs/{rid}/{page}')[0] == 200, page
    assert 'classification' in res['xai']['tasks'], res.get('xai')
    race = res['diagnostics'].get('race') or {}
    assert race.get('sampler', '').startswith('TPE'), f'fair race did not run with Optuna in the built app: {race.get("sampler")}'
    assert {q['algo'] for q in race['rows']} == {'RandomForest', 'XGBoost', 'LogReg', 'GMDH', 'CNN'}, race['rows']
    print('fair race OK: ' + ', '.join(f'{q["algo"]} {q["outer"]:.3f}' for q in race['rows']))
    dl = c.req(f'{HR}/p/{pid}/runs/{rid}/downloads')[2].decode('utf-8', 'replace')
    bundle = re.search(r'/bundle/([^"\']+\.zip)', dl)
    assert bundle, 'no bundle link on the hard-rock downloads page'
    z = c.req(f'{HR}/p/{pid}/runs/{rid}/bundle/{bundle.group(1)}', timeout=300)[2]
    names = zipfile.ZipFile(__import__('io').BytesIO(z)).namelist()
    for need in ('rasters/terrain_domain.tif', 'vectors/terrain_domain.shp', 'vectors/priority_targets.shp',
                 'report/hardrock_prospectivity_report.pdf', 'rasters/conformal_set.tif', 'maps/xai_shap_waterfalls.png',
                 'report/hardrock_prospectivity_xai_explanation.docx', 'rasters/contact_influence_zone.tif',
                 'tables/contact_zone_impact.csv', 'maps/val_contact_zone.png'):
        assert need in names, need
    assert res['contact_zone']['tested'] and res['contact_zone']['decision'], res.get('contact_zone')
    check_localisation(c, HR, pid, rid, synthetic)
    code, loc2, _ = c.req(f'{HR}/p/{pid}/run', data={})
    rid2 = loc2.rstrip('/').split('/runs/')[1]
    assert c.req(f'{HR}/p/{pid}/runs')[0] == 200
    c.req(f'{HR}/p/{pid}/runs/{rid2}/cancel', data={})
    t0 = time.time()
    while time.time() - t0 < 300:
        if c.json(f'{HR}/p/{pid}/runs/{rid2}/status')['status'] not in ('queued', 'running'):
            break
        time.sleep(3)
    assert c.req(f'{HR}/p/{pid}/runs')[0] == 200
    print('hard-rock run OK:', res['winner'], 'terrain:', json.dumps({k: v for k, v in res['stack']['terrain'].items()
                                                                     if k != 'targets'}))


def check_localisation(c: Client, base: str, pid: str, rid: str, folder: Path):
    """Localisation in the built app: a polygon over the middle of a finished regional run is uploaded on the run
    page; every output is clipped and interpreted, with maps and the Word report (rasterio.mask, python-docx and
    reportlab inside the exe)."""
    g = c.json(f'{base}/p/{pid}/runs/{rid}/web/layers.json')['grid']
    w, h, x0, y1 = g['W'] * g['cell'], g['H'] * g['cell'], g['x0'], g['y1']
    ring = [[x0 + .3 * w, y1 - .7 * h], [x0 + .7 * w, y1 - .7 * h], [x0 + .7 * w, y1 - .3 * h], [x0 + .3 * w, y1 - .3 * h],
            [x0 + .3 * w, y1 - .7 * h]]
    aoi = folder / 'local_area.geojson'
    aoi.write_text(json.dumps(dict(type='FeatureCollection', crs=dict(type='name', properties=dict(name=f'urn:ogc:def:crs:EPSG::{g["epsg"]}')),
                                   features=[dict(type='Feature', properties=dict(NAME='Concession'),
                                                  geometry=dict(type='Polygon', coordinates=[ring]))])), encoding='utf-8')
    code, loc, _ = c.req(f'{base}/p/{pid}/runs/{rid}/local', data=dict(name='Frozen check'), files={'file': aoi})
    assert code == 302 and '/local/' in loc, (code, loc)
    lid = loc.rstrip('/').split('/local/')[1]
    t0 = time.time(); s = {}
    while time.time() - t0 < 900:
        s = c.json(f'{base}/p/{pid}/runs/{rid}/local/{lid}/status')
        if s['status'] not in ('queued', 'running'):
            break
        time.sleep(3)
    assert s['status'] == 'done', (s.get('error'), s.get('log'))
    page = c.req(f'{base}/p/{pid}/runs/{rid}/local/{lid}')[2].decode('utf-8', 'replace')
    assert 'Result layers: local against regional' in page and 'Interpretation' in page, 'localisation page incomplete'
    assert c.req(f'{base}/p/{pid}/runs/{rid}/local/{lid}/file/report/local_interpretation.docx')[0] == 200
    assert lid in c.req(f'{base}/p/{pid}/runs/{rid}/map?local={lid}')[2].decode('utf-8', 'replace')
    print(f'localisation OK after {time.time() - t0:.0f} s: ' + ' | '.join(s.get('log', [])[-4:]))


def check_sourcetrap(c: Client, synthetic: Path):
    """Source-Pathway-Trap Gold Tracing in the frozen app: stream sediments (drainage unmixing) and soils (downslope
    model) on a catchment with a planted source; the run, its pages, the click query and the bundle."""
    ST = '/source-pathway-trap'
    home = c.req('/')[2].decode('utf-8', 'replace')
    assert ST + '/' in home, 'Source-Pathway-Trap menu entry missing'
    for page in ('/', '/guide'):
        code, _, body = c.req(ST + page)
        assert code == 200 and b'Source-Pathway-Trap' in body, page
    code, loc, _ = c.req(ST + '/projects', data=dict(name='Tracing check'))
    pid = loc.split('/p/')[1].split('/')[0]
    for role, slot, f in [('input', 'boundary', 'boundary.geojson'), ('input', 'geology', 'geology.gpkg'),
                          ('input', 'dem', 'dem.tif'), ('input', 'structures', 'faults.gpkg'),
                          ('target', 'samples', 'stream_sediments.gpkg'), ('target', 'samples', 'soils.gpkg'),
                          ('target', 'occurrences', 'occurrences.gpkg'), ('input', 'hr_result', 'hr_prospectivity.tif')]:
        code, _, _ = c.req(f'{ST}/p/{pid}/upload/{role}/{slot}', files={'file': synthetic / f})
        assert code in (200, 302), (f, code)
    data = c.req(f'{ST}/p/{pid}/data')[2].decode('utf-8', 'replace')
    # every sample layer's data type is chosen on the data page; find each layer's settings form by its name
    # (other slots, such as known occurrences, have settings forms too)
    lids = []
    for name in ('stream_sediments', 'soils'):
        m = re.search(re.escape(name) + r'(?:(?!/layer/).)*?/p/' + pid + r'/layer/([0-9a-f]+)/settings', data, re.S)
        assert m, f'no settings form for {name}'
        lids.append(m.group(1))
    for lid, dt in zip(lids, ('Stream sediment', 'Soil')):
        c.req(f'{ST}/p/{pid}/layer/{lid}/settings', data=dict(value_attr='Au_ppb', data_type=dt, detection_limit='0',
                                                               cutoff='0', flatness_attr=''))
    assert c.json(f'{ST}/p/{pid}/check.json')['ready']
    c.req(f'{ST}/p/{pid}/params', data=dict(preset='Quick', apply_preset='1'))
    code, loc, _ = c.req(f'{ST}/p/{pid}/run', data={})
    assert '/runs/' in loc, f'source-trap run was not started: {loc}'
    rid = loc.rstrip('/').split('/runs/')[1]
    t0 = time.time(); s = {}
    while time.time() - t0 < 1800:
        s = c.json(f'{ST}/p/{pid}/runs/{rid}/status')
        if s['status'] not in ('queued', 'running'):
            break
        time.sleep(5)
    print(f'source-trap run {rid}: {s["status"]} after {time.time() - t0:.0f} s')
    print('\n'.join(s.get('log', [])[-25:]))
    assert s['status'] == 'done', s.get('error')
    res = c.json(f'{ST}/p/{pid}/runs/{rid}/results.json')
    assert res['module'] == 'sourcetrap' and res['zones'] and len(res['layers']) == 2
    assert {L['transport'] for L in res['layers']} == {'drainage', 'slope'}
    for page in ('map', 'validation', 'downloads'):
        assert c.req(f'{ST}/p/{pid}/runs/{rid}/{page}')[0] == 200, page
    dl = c.req(f'{ST}/p/{pid}/runs/{rid}/downloads')[2].decode('utf-8', 'replace')
    bundle = re.search(r'/bundle/([^"\']+\.zip)', dl)
    assert bundle, 'no bundle link on the source-trap downloads page'
    z = c.req(f'{ST}/p/{pid}/runs/{rid}/bundle/{bundle.group(1)}', timeout=300)[2]
    names = zipfile.ZipFile(__import__('io').BytesIO(z)).namelist()
    for need in ('rasters/source_tracing.tif', 'vectors/source_zones.shp', 'vectors/source_to_trap_paths.shp',
                 'vectors/followup_sites.shp', 'tables/model_variants.csv', 'maps/st_cv.png',
                 'report/source_pathway_trap_report.pdf', 'report/source_pathway_trap_report.docx',
                 'rasters/hybrid_prospectivity.tif', 'rasters/hybrid_class.tif', 'maps/st_hybrid_map.png',
                 'vectors/hybrid_tiles.shp', 'vectors/hybrid_tiles.shx', 'vectors/hybrid_tiles.dbf',
                 'vectors/hybrid_tiles.prj', 'vectors/hybrid_tiles.cpg', 'vectors/hybrid_blocks.shp', 'tables/hybrid_cv.csv',
                 'vectors/hybrid_subzones.shp', 'rasters/aggregator.tif', 'rasters/agg_class.tif', 'rasters/agg_confidence_rank.tif',
                 'vectors/agg_tiles.shp', 'vectors/agg_tiles.prj', 'vectors/agg_zones.shp', 'maps/st_agg_map.png',
                 'maps/st_agg_analytics.png', 'tables/agg_zones.csv'):
        assert need in names, need
    zf = zipfile.ZipFile(__import__('io').BytesIO(z))
    prj = zf.read([n for n in names if n.endswith('hybrid_tiles.prj')][0]).decode('ascii', 'replace')
    assert 'UTM' in prj and '20N' in prj, prj[:120]
    h = res.get('hybrid') or {}
    assert h.get('cv'), f'hybrid model missing: {h.get("skipped")}'
    print('hybrid OK:', json.dumps(dict(score=h['cv']['hybrid']['pooled'], unmixing=h['cv']['data']['pooled'],
                                        idw=h['cv']['idw']['pooled'], verdict=h['verdict'], optimiser=h['final']['optimiser'],
                                        blocks=h['final']['blocks'])))
    a = res.get('aggregator') or {}
    assert a.get('class_area'), f'aggregator missing: {a.get("skipped")}'
    print('aggregator OK:', json.dumps(dict(limits=a['limits']['medium'], class_area=a['class_area'],
                                            occurrences=a['occurrences'], concordant=a['occ_concordant'],
                                            halo_m=a['halo'].get('width'))))
    print('source-trap run OK:', json.dumps([dict(layer=L['name'], model=L['chosen'], rmse=round(L['cv']['rmse_log10'], 3),
                                                   idw=round(L['idw']['rmse_log10'], 3)) for L in res['layers']]))


def _hr_standin(folder: Path):
    """A hard-rock percentile map for the Boolean aggregator check: elevation turned into percentiles (a stand-in;
    the check is that the aggregator runs and writes its files in the frozen app, not its accuracy)."""
    import numpy as np
    import rasterio
    from scipy.stats import rankdata
    with rasterio.open(folder / 'dem.tif') as d:
        prof = d.profile; z = d.read(1).astype(float)
    pct = ((rankdata(z.ravel()) - 0.5) / z.size).reshape(z.shape).astype('float32')
    prof.update(dtype='float32', nodata=-9999)
    with rasterio.open(folder / 'hr_prospectivity.tif', 'w', **prof) as o:
        o.write(pct, 1)


def main():
    app_dir = Path(sys.argv[1]).resolve()
    from tests.ap_synthetic import make, make_hardrock
    work = Path(tempfile.mkdtemp(prefix='fc-e2e-'))
    synthetic = make(work / 'synthetic')
    synthetic_hr = make_hardrock(work / 'synthetic_hardrock')
    from tests.st_synthetic import make as make_st
    synthetic_st = make_st(work / 'synthetic_sourcetrap')['folder']
    _hr_standin(synthetic_st)
    deep_parent = _deep_dir(Path(os.environ.get('RUNNER_TEMP', work)) / 'deep')
    deep_parent.mkdir(parents=True, exist_ok=True)
    deep = deep_parent / 'FieldCapture'
    print(f'moving the app to a folder whose _internal path is {len(str(deep / "_internal"))} characters long')
    shutil.move(str(app_dir), str(deep))
    proc = None
    try:
        home = work / 'home'
        home.mkdir()
        proc, port, lines = _start(deep / 'FieldCapture.exe', home, _foreign_proj(work))
        try:
            check(Client(port), synthetic)
            check_hardrock(Client(port), synthetic_hr)
            check_sourcetrap(Client(port), synthetic_st)
        except BaseException:
            print('--- app output ---\n' + ''.join(lines[-200:]))
            raise
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        time.sleep(2)
        shutil.move(str(deep), str(app_dir))
    print('frozen end-to-end check passed')


if __name__ == '__main__':
    main()
