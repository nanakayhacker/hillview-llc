"""Source-Pathway-Trap Gold Tracing (alluvial_prospectivity/sourcetrap): the sink-to-source module.

Checks, on a synthetic catchment whose gold source is known (tests/st_synthetic.py):
  * the drainage forward model is exactly conservative mixing, so a single anomaly obeys the Hawkes (1976) dilution
    relation;
  * the inversion recovers noise-free source values where the samples resolve them;
  * a full run puts a source zone on the planted source, keeps the residual model for residual soils, and reports
    its held-out accuracy against the inverse-distance and median baselines without overstating it;
  * the module is mounted as a third Prospectivity entry with its own data, pages and outputs, and an alluvial
    project's layers can be imported into it in one step.
"""
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from flask import Flask

pytest.importorskip("sklearn")

from alluvial_prospectivity import catalog, init_app  # noqa: E402
from alluvial_prospectivity.sourcetrap import geomorph, inverse, network, pipeline, samples  # noqa: E402

from tests.st_synthetic import make  # noqa: E402

ST = '/source-pathway-trap'
AP = '/alluvial-prospectivity'


def _layer(slot, fn, role='input', lid=None, **settings):
    return dict(id=lid or slot, role=role, slot=slot, name=fn, path=f'data/{fn}', info={}, settings=settings)


@pytest.fixture(scope='module')
def syn(tmp_path_factory):
    root = tmp_path_factory.mktemp('st')
    return root, make(root / 'data')


def _base_layers():
    return [_layer('dem', 'dem.tif'), _layer('geology', 'geology.gpkg', lith_attr='UNIT'), _layer('boundary', 'boundary.geojson'),
            _layer('structures', 'faults.gpkg'), _layer('occurrences', 'occurrences.gpkg', role='target')]


def _stream():
    return _layer('samples', 'stream_sediments.gpkg', role='target', value_attr='Au_ppb', data_type='Stream sediment',
                  detection_limit=0, cutoff=0)


# ------------------------------------------------------------------------------------------ catalogue
def test_catalogue_offers_data_types_and_its_own_parameters():
    v = catalog.view('sourcetrap')
    assert 'sourcetrap' in catalog.MODES
    assert v.MODULE_NAME == 'Source-Pathway-Trap Gold Tracing'
    pathways = {d['transport'] for d in v.DATA_TYPES.values()}
    assert pathways == {'drainage', 'slope', 'insitu'}
    for k in ('Stream sediment', 'Soil', 'Heavy-mineral / pan concentrate', 'Rock chip / outcrop'):
        assert k in v.DATA_TYPES
    s = next(t for t in v.TARGET_SLOTS if t['key'] == 'samples')
    dt = next(a for a in s['attributes'] if a['key'] == 'data_type')
    assert dt['type'] == 'choice' and set(dt['choices']) == set(v.DATA_TYPES)
    keys = {p['key'] for p in v.PARAMETERS}
    assert {'transport_km', 'soil_transport_m', 'adopt_alpha', 'bootstrap', 'recovery_tests', 'theta_ref'} <= keys
    assert 'algorithms' not in keys
    assert not next(i for i in v.INPUT_SLOTS if i['key'] == 'geology').get('required')
    assert any(i['key'] == 'prior' for i in v.INPUT_SLOTS)


def test_eda_threshold_is_the_upper_boxplot_fence_of_log_values():
    o = 10 ** np.array([0., 0.5, 1., 1.5, 2.])
    q1, q3 = 0.5, 1.5
    assert inverse.eda_threshold(o) == pytest.approx(10 ** (q3 + 1.5 * (q3 - q1)))


# ------------------------------------------------------------------------------------------ forward model and inversion
@pytest.fixture(scope='module')
def terrain(syn):
    root, info = syn
    layers = _base_layers() + [_stream()]
    params = catalog.default_params('sourcetrap')
    raw = samples.read_points(layers, root, 32620)
    xy = np.concatenate([np.column_stack([r['x'], r['y']]) for r in raw])
    work = root / 'work_t'; work.mkdir(exist_ok=True)
    T = geomorph.build(layers, params, 32620, root, work, xy, log=lambda *a: None)
    S = samples.prepare(raw[0], T, params, log=lambda *a: None)
    return T, S, network.drainage_units(T, S)


def test_conservative_mixing_is_the_hawkes_dilution_relation(terrain):
    """One anomalous sub-catchment k (value c_s) in background b: every sample downstream must read
    b + (c_s - b) A_k / A_up (uniform erosion), i.e. M A = A_s (M_s - M_bg) + A M_bg (Hawkes 1976)."""
    T, S, U = terrain
    G, Wk = network.drainage_operator(T, S, U)
    assert np.allclose(G.sum(1), 1.0)                         # concentrations of a constant field are unchanged
    K = G.shape[1]
    k = int(np.argmax([U['M'][:, j].sum() for j in range(K)]))  # the unit with the most samples downstream of it
    b, cs = 4.0, 400.0
    c = np.full(K, b); c[k] = cs
    o = G @ c
    A_up = U['M'].astype(float) @ U['area_m2']
    down = np.flatnonzero(U['M'][:, k])
    assert len(down) >= 2
    hawkes = b + (cs - b) * U['area_m2'][k] / A_up[down]
    assert np.allclose(o[down], hawkes, rtol=1e-9)
    assert np.allclose(o[~U['M'][:, k]], b)                   # samples not downstream see only background


def test_inversion_recovers_noise_free_sources_where_resolved(terrain):
    """Noise-free samples: every well-resolved unit is recovered. The solver keeps source values at or above half
    the lowest sample (so a held-out prediction cannot collapse to zero); a unit whose true value is below that
    floor is held at it, and only such units are."""
    T, S, U = terrain
    G, _ = network.drainage_operator(T, S, U)
    K = G.shape[1]
    for sd, inside in ((0.4, True), (0.6, False)):
        c = np.exp(np.random.default_rng(0).normal(np.log(5), sd, K))
        o = G @ c
        floor = 0.5 * o.min()
        assert (c.min() > floor) == inside
        m = float(np.exp(np.median(np.log(o))))
        x = inverse.solve(G, o, m, U['edges'], 1e-4)
        res = inverse.resolution(G, o, m, U['edges'], 1e-4)
        at_floor = np.isclose(m * x, floor, rtol=1e-6)
        assert set(np.flatnonzero(at_floor)) <= set(np.flatnonzero(c < floor * 1.01))
        good = (res > 0.9) & ~at_floor
        assert good.sum() >= K // 2
        if inside:
            assert np.allclose(m * x[good], c[good], rtol=0.06)
            assert np.allclose(G @ (m * x), o, rtol=0.01)


# ------------------------------------------------------------------------------------------ engine run
@pytest.fixture(scope='module')
def stream_run(syn, tmp_path_factory):
    root, info = syn
    params = catalog.default_params('sourcetrap'); params.update(bootstrap=30, recovery_tests=40)
    rdir = tmp_path_factory.mktemp('st_run') / 'run'
    res = pipeline.run(rdir, _base_layers() + [_stream()], params, 32620, root, 'synthetic', log=lambda *a: None)
    return res, rdir, info


def test_a_source_zone_sits_on_the_planted_source(stream_run):
    res, rdir, info = stream_run
    maps = np.load(rdir / 'work' / 'st_maps.npz')
    zones = maps['zones'].reshape(info['n'], info['n'])
    src = info['source_mask']
    assert res['zones'], 'no source zone'
    # the planted source and the zones overlap or touch (within two cells)
    from scipy import ndimage
    near = ndimage.binary_dilation(zones > 0, iterations=2)
    assert (near & src).any()
    # the zone holding the known occurrence is reported as such
    assert any(z['OCC_IN'] for z in res['zones'])
    # the likelihood is higher on the source than on average
    sl = maps['source_likelihood'].reshape(info['n'], info['n'])
    assert np.nanmean(sl[src]) > np.nanmean(sl) + 0.2


def test_accuracy_is_reported_against_baselines_without_overstating(stream_run):
    res, rdir, info = stream_run
    L = res['layers'][0]
    assert L['transport'] == 'drainage' and L['data_type'] == 'Stream sediment'
    assert L['chosen'] in [v['key'] for v in L['variants']]
    assert sum(v['selected'] for v in L['variants']) == 1
    # the summary flags agree with the numbers
    assert L['beats_idw'] == (L['cv']['rmse_log10'] < L['idw']['rmse_log10'])
    assert L['beats_median'] == (L['cv']['rmse_log10'] < L['median']['rmse_log10'])
    assert 0 <= L['idw']['p_vs_model'] <= 1
    # on this synthetic set the unmixing predicts held-out samples better than the median and within 15% of IDW
    assert L['cv']['rmse_log10'] < L['median']['rmse_log10']
    assert L['cv']['rmse_log10'] < 1.15 * L['idw']['rmse_log10']
    assert L['hawkes']['spearman'] > 0.2
    assert L['recovery']['tested'] > 0 and 0 <= L['recovery']['hit'] <= L['recovery']['hit_or_neighbour'] <= 1
    # one occurrence is too few for an independent check: none is claimed
    assert res['validation'] == {'prior': None, 'data': None, 'combined': None}
    assert 'fewer than 3' in res['prior']['why']


def test_outputs_report_and_web_layers(stream_run):
    res, rdir, info = stream_run
    out = rdir / 'outputs'
    for f in ('rasters/source_tracing.tif', 'rasters/source_likelihood.tif', 'rasters/placer_potential.tif',
              'rasters/geomorphology.tif', 'vectors/source_pathway_trap.gpkg', 'vectors/source_zones.shp',
              'vectors/source_to_trap_paths.shp', 'vectors/followup_sites.shp', 'tables/model_variants.csv',
              'tables/source_zones.csv', 'tables/followup_sites.csv', 'maps/st_map_prior.png', 'maps/st_map_source_likelihood.png', 'maps/st_map_placer.png', 'maps/st_cv.png',
              'maps/st_hawkes.png', 'maps/st_resolution_L1.png', 'maps/st_recovery_L1.png', 'maps/st_geo_ksn.png', 'maps/st_geo_twi.png', 'report/source_pathway_trap_report.pdf',
              'report/source_pathway_trap_report.docx'):
        assert (out / f).exists(), f
    assert not (out / 'tables' / 'validation_known_occurrences.csv').exists()   # nothing to report, so no empty table
    import rasterio
    with rasterio.open(out / 'rasters' / 'source_tracing.tif') as s:
        assert 'source_likelihood' in s.descriptions and s.crs.to_epsg() == 32620
    man = json.loads((rdir / 'web' / 'layers.json').read_text(encoding='utf-8'))
    assert man['mode'] == 'sourcetrap'
    assert {'source_zones', 'followup_sites', 'source_to_trap_paths'} <= {v['key'] for v in man['vectors']}
    for r in man['rasters']:
        assert (rdir / 'web' / r['url']).exists()
    assert (out / 'report' / 'source_pathway_trap_report.pdf').read_bytes()[:5] == b'%PDF-'
    import docx
    d = docx.Document(str(out / 'report' / 'source_pathway_trap_report.docx'))
    text = '\n'.join(p.text for p in d.paragraphs) + '\n'.join(c.text for t in d.tables for row in t.rows for c in row.cells)
    assert 'Hawkes' in text and 'inverse-distance' in text and 'Limitations' in text
    assert res['followup'] and all(s['WHY'] for s in res['followup'])
    assert zipfile.ZipFile(next(rdir.glob('*.zip'))).namelist()


# ------------------------------------------------------------------------------------------ pages
@pytest.fixture(scope='module')
def client(syn):
    root, info = syn
    app = Flask('host'); app.secret_key = 't'
    init_app(app, data_dir=root / 'apps' / 'alluvial_prospectivity')
    return app.test_client(), app, root, info


def _pid(r):
    return r.headers['Location'].split('/p/')[1].split('/')[0]


def _upload(c, prefix, pid, role, slot, path):
    with open(path, 'rb') as fh:
        r = c.post(f'{prefix}/p/{pid}/upload/{role}/{slot}', data={'file': (fh, Path(path).name)},
                   content_type='multipart/form-data', follow_redirects=True)
    assert r.status_code == 200


def test_mounted_as_a_third_module_with_its_own_data(client):
    c, app, root, _ = client
    ext = app.extensions['source_pathway_trap']
    assert ext['store'].mode == 'sourcetrap' and ext['root'] == root / 'apps' / 'source_pathway_trap'
    for page in ('/', '/guide', '/catalog.json'):
        r = c.get(ST + page)
        assert r.status_code == 200, page
    body = c.get(ST + '/').get_data(as_text=True)
    assert 'Source-Pathway-Trap Gold Tracing' in body and 'stream sediment' in body.lower()
    assert '/alluvial-prospectivity/p/' not in body
    g = c.get(ST + '/guide').get_data(as_text=True)
    assert 'Hawkes' in g and 'Barnes' in g and 'Wobus' in g
    j = c.get(ST + '/catalog.json').json
    assert j['mode'] == 'sourcetrap' and j['algorithms'] == [] and 'Soil' in j['data_types']
    pid = _pid(c.post(ST + '/projects', data=dict(name='Tracing')))
    assert c.get(f'{AP}/p/{pid}/data').status_code == 404
    d = c.get(f'{ST}/p/{pid}/data').get_data(as_text=True)
    assert 'Gold evidence container' in d and 'Import layers' in d
    chk = c.get(f'{ST}/p/{pid}/check.json').json
    assert not chk['ready'] and any('sample layer' in e for e in chk['errors'])
    p = c.get(f'{ST}/p/{pid}/params').get_data(as_text=True)
    assert 'bootstrap' in p and 'Base supervised algorithms' not in p
    # saving parameters does not ask for machine-learning algorithms
    r = c.post(f'{ST}/p/{pid}/params', data=dict(cell='25', bootstrap='30'), follow_redirects=True)
    assert 'Parameters saved' in r.get_data(as_text=True)


def test_menu_links_the_module(tmp_path):
    from webapp.app import create_app
    app = create_app(':memory:', exports_dir=str(tmp_path / 'e'), layers_dir=str(tmp_path / 'gis_layers'))
    app.testing = True
    home = app.test_client().get('/').get_data(as_text=True)
    assert '/source-pathway-trap/' in home and 'Source-Pathway-Trap Gold Tracing' in home
    assert app.extensions['source_pathway_trap']['root'] == tmp_path / 'source_pathway_trap'


def test_import_from_an_alluvial_project_and_run(client):
    c, app, root, info = client
    data = info['folder']
    # an alluvial project with the usual layers; its geochemistry is the stream-sediment survey
    apid = _pid(c.post(AP + '/projects', data=dict(name='Same ground')))
    for role, slot, f in [('input', 'boundary', 'boundary.geojson'), ('input', 'geology', 'geology.gpkg'),
                          ('input', 'dem', 'dem.tif'), ('input', 'structures', 'faults.gpkg'),
                          ('target', 'geochem', 'stream_sediments.gpkg'), ('target', 'zones', 'boundary.geojson')]:
        _upload(c, AP, apid, role, slot, data / f)
    ap_store = app.extensions['alluvial_prospectivity']['store']
    ap_layers = ap_store.get(apid)['layers']
    geo = next(l for l in ap_layers if l['slot'] == 'geochem')
    assert geo['settings']['value_attr'] == 'Au_ppb'

    pid = _pid(c.post(ST + '/projects', data=dict(name='Traced')))
    page = c.get(f'{ST}/p/{pid}/import').get_data(as_text=True)
    assert 'Same ground' in page and f'dt_{geo["id"]}' in page
    r = c.post(f'{ST}/p/{pid}/import', data={'source': f'alluvial:{apid}', 'lid': [l['id'] for l in ap_layers],
                                             f'dt_{geo["id"]}': 'Stream sediment'}, follow_redirects=True)
    assert r.status_code == 200 and 'Imported' in r.get_data(as_text=True)
    st_store = app.extensions['source_pathway_trap']['store']
    p = st_store.get(pid)
    by = {(l['role'], l['slot']): l for l in p['layers']}
    s = by[('target', 'samples')]
    assert s['settings']['data_type'] == 'Stream sediment' and s['settings']['value_attr'] == 'Au_ppb'
    assert s['settings']['cutoff'] == 0.0                      # the threshold comes from the data unless asked
    assert ('target', 'zones') in by and ('input', 'dem') in by
    assert (st_store.pdir(pid) / s['path']).exists()
    assert s['path'].startswith(f'layers/{s["id"]}/')
    assert ap_store.get(apid)['layers'] == ap_layers           # the alluvial project is untouched
    # the soil survey is added directly, and its data type chosen on the data page
    _upload(c, ST, pid, 'target', 'samples', data / 'soils.gpkg')
    soil = [l for l in st_store.get(pid)['layers'] if l['name'] == 'soils'][0]
    c.post(f'{ST}/p/{pid}/layer/{soil["id"]}/settings', data=dict(value_attr='Au_ppb', data_type='Soil',
                                                                  detection_limit='0', cutoff='0', flatness_attr=''))
    _upload(c, ST, pid, 'target', 'occurrences', data / 'occurrences.gpkg')
    chk = c.get(f'{ST}/p/{pid}/check.json').json
    assert chk['ready'], chk
    c.post(f'{ST}/p/{pid}/params', data=dict(preset='Quick', apply_preset='1'))
    r = c.post(f'{ST}/p/{pid}/run')
    rid = r.headers['Location'].rstrip('/').split('/runs/')[1]
    assert 'Unmixing' in c.get(f'{ST}/p/{pid}/runs/{rid}').get_data(as_text=True)
    for _ in range(600):
        s = c.get(f'{ST}/p/{pid}/runs/{rid}/status').json
        if s['status'] not in ('queued', 'running'):
            break
        time.sleep(1)
    assert s['status'] == 'done', s.get('error')
    sm = s['summary']
    assert sm['zones'] >= 1 and len(sm['layers']) == 2 and sm['rmse_idw'] is not None
    res = c.get(f'{ST}/p/{pid}/runs/{rid}/results.json').json
    soil_l = next(L for L in res['layers'] if L['data_type'] == 'Soil')
    assert soil_l['transport'] == 'slope'
    # the synthetic soils are residual: no downslope transport length may be adopted unless the data prove it
    chosen = next(v for v in soil_l['variants'] if v['selected'])
    assert chosen['key'] == 'insitu' or (chosen['p_value'] is not None and chosen['p_value'] < 0.05)
    for page in ('map', 'validation', 'downloads'):
        r = c.get(f'{ST}/p/{pid}/runs/{rid}/{page}')
        assert r.status_code == 200, page
    v = c.get(f'{ST}/p/{pid}/runs/{rid}/validation').get_data(as_text=True)
    assert 'Inverse distance' in v and 'st_cv.png' in v and 'Plausibility prior' in v
    m = c.get(f'{ST}/p/{pid}/runs/{rid}/map').get_data(as_text=True)
    assert 'st-zones' in m and 'Where to sample next' in m
    assert c.get(f'{ST}/p/{pid}/runs/{rid}/xai').status_code == 404
    runs = c.get(f'{ST}/p/{pid}/runs').get_data(as_text=True)
    assert 'Source zones' in runs and 'Winner' not in runs
    dl = c.get(f'{ST}/p/{pid}/runs/{rid}/downloads').get_data(as_text=True)
    assert 'Source likelihood (0-1)' in dl and 'Source units of one sample layer' in dl
    # click query on the planted source
    from pyproj import Transformer
    r0, c0 = info['source_rc']
    x, y = info['x0'] + (c0 + .5) * info['cell'], info['y1'] - (r0 + .5) * info['cell']
    lon, lat = Transformer.from_crs(32620, 4326, always_xy=True).transform(x, y)
    q = c.get(f'{ST}/p/{pid}/runs/{rid}/query?lat={lat}&lon={lon}').json
    assert q['inside'] and 'source_likelihood' in q['outputs'] and q['labels']['source_likelihood'] == 'Source likelihood'
    assert any(k.endswith('_concentration') for k in q['outputs'])
    assert c.get(f'{ST}/p/{pid}/runs/{rid}/query?lat=0&lon=0').json['inside'] is False
    # a second run compares itself with the first
    r = c.post(f'{ST}/p/{pid}/run')
    rid2 = r.headers['Location'].rstrip('/').split('/runs/')[1]
    for _ in range(600):
        s = c.get(f'{ST}/p/{pid}/runs/{rid2}/status').json
        if s['status'] not in ('queued', 'running'):
            break
        time.sleep(1)
    assert s['status'] == 'done', s.get('error')
    it = c.get(f'{ST}/p/{pid}/runs/{rid2}/results.json').json['iteration']
    assert it and it['previous_run'] == rid
    assert 'Against the previous run' in c.get(f'{ST}/p/{pid}/runs/{rid2}/validation').get_data(as_text=True)


def test_import_rejects_other_modules_and_unknown_sources(client):
    c, app, root, _ = client
    apid = _pid(c.post(AP + '/projects', data=dict(name='X')))
    assert c.get(f'{AP}/p/{apid}/import').status_code == 404
    pid = _pid(c.post(ST + '/projects', data=dict(name='Y')))
    r = c.post(f'{ST}/p/{pid}/import', data={'source': 'alluvial:nope'}, follow_redirects=True)
    assert 'Choose a project' in r.get_data(as_text=True)
