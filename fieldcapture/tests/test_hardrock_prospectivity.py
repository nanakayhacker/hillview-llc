"""Hard Rock Gold Prospectivity Mapping: the alluvial module's engine and pages mounted again with hard-rock
heuristics and a medium/high-terrain domain. Checks the mounting (separate projects, relative links, menu), the
catalogue, the terrain domain, the upslope projection of low-terrain targets, and a full run through the pages."""
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from flask import Flask

pytest.importorskip("sklearn")

from alluvial_prospectivity import catalog, init_app  # noqa: E402
from alluvial_prospectivity.engine.stack import Grid, feature_doc, project_targets, terrain_classes  # noqa: E402

from tests.ap_synthetic import make_hardrock  # noqa: E402

HR = '/hardrock-prospectivity'


# ------------------------------------------------------------------------------------------ catalogue
def test_catalogue_modes():
    a, h = catalog.view('alluvial'), catalog.view('hardrock')
    assert a.MODULE_NAME == 'Alluvial Prospectivity Mapping' and h.MODULE_NAME == 'Hard Rock Gold Prospectivity Mapping'
    # same input and target containers, different heuristics text
    assert [s['key'] for s in a.INPUT_SLOTS] == [s['key'] for s in h.INPUT_SLOTS]
    assert [s['key'] for s in a.TARGET_SLOTS] == [s['key'] for s in h.TARGET_SLOTS]
    assert 'trap' in next(s for s in a.INPUT_SLOTS if s['key'] == 'sti')['derives']
    assert 'trap' not in next(s for s in h.INPUT_SLOTS if s['key'] == 'sti')['derives']
    assert 'medium and high terrain is modelled' in next(s for s in h.INPUT_SLOTS if s['key'] == 'contours')['derives']
    # the alluvial parameters are unchanged; hard rock adds the terrain domain and its heuristics
    hk = {p['key'] for p in h.PARAMETERS}
    assert {p['key'] for p in a.PARAMETERS} < hk
    assert {'terrain_low_pct', 'terrain_high_pct', 'terrain_domain', 'valley_hand_m', 'low_target_projection_m'} <= hk
    assert 'terrain_low_pct' not in catalog.default_params()
    assert catalog.default_params('hardrock')['terrain_domain'] == 'Medium and high'
    with pytest.raises(ValueError):
        catalog.coerce_params(dict(terrain_low_pct='70', terrain_high_pct='60'), mode='hardrock')
    assert 'trap_score' not in feature_doc('hardrock') and 'hardrock_score' in feature_doc('hardrock')
    assert 'trap_score' in feature_doc('alluvial')


# ------------------------------------------------------------------------------------------ terrain domain
def _valley_dem(n=60):
    yy, xx = np.mgrid[0:n, 0:n]
    return 200 + 40 * np.abs(np.sin(xx / 10.0)) + 0.2 * yy        # ridges at |sin| = 1, valleys at 0


def test_terrain_classes_split_low_medium_high_and_valley_floors_are_low():
    from alluvial_prospectivity.engine.hydro import FlowNet, priority_flood
    dem = _valley_dem(); prop = np.ones(dem.shape, bool)
    fn = FlowNet(priority_flood(dem), 20.0)
    facc = fn.accumulate(np.ones(dem.shape))
    stream = facc * 400 / 1e4 >= 2.0
    hand = fn.height_above(dem, stream)
    params = catalog.default_params('hardrock')
    tcl, ti = terrain_classes(dem, hand, stream, prop, params)
    assert set(np.unique(tcl)) == {1, 2, 3}
    assert (tcl[stream] == 1).all()                                # streams are always low terrain
    assert (tcl[hand < params['valley_hand_m']] == 1).all()        # so are valley floors
    share = {k: float((tcl == k).mean()) for k in (1, 2, 3)}
    assert 0.2 < share[1] < 0.6 and share[3] > 0.15, share
    assert dem[tcl == 3].mean() > dem[tcl == 2].mean() > dem[tcl == 1].mean()
    assert 0 <= ti.min() and ti.max() <= 100


def test_low_terrain_targets_move_upslope_or_are_dropped():
    H = W = 20; g = Grid(0.0, 400.0, W, H, 20.0, 32620)
    dem = np.tile(np.arange(W, dtype=float), (H, 1))               # rises to the east
    prop = np.ones((H, W), bool); domain = prop.copy(); domain[:, :10] = False   # west half is low terrain
    t = np.full((H, W), 9999.0, np.float32)
    t[5, 8] = 1        # 2 cells (40 m) from the domain: moved
    t[6, 1] = 1        # 9 cells (180 m) away: dropped at 100 m
    t[7, 9] = 0        # low-terrain negative: dropped
    t[8, 15] = 1       # already in the domain: kept
    grade = np.full((H, W), np.nan); grade[5, 8] = 120.0
    src = np.where(t == 1, 1.0, 0.0).astype(np.float32)
    t2, src2, grade2, info = project_targets(t, src, grade, domain, prop, dem, g, 100.0, 9999.0)
    assert t2[5, 10] == 1 and grade2[5, 10] == 120.0             # nearest domain cell, upslope
    assert t2[8, 15] == 1
    assert (t2[:, :10] == 9999.0).all()                           # nothing left on low terrain
    assert info['low_positive_cells'] == 2 and info['projected'] == 1 and info['dropped'] == 1
    assert info['low_negative_cells'] == 1
    assert {r['status'] for r in info['rows']} == {'moved upslope', 'too far'}
    _, _, _, info0 = project_targets(t, src, grade, domain, prop, dem, g, 0.0, 9999.0)
    assert info0['projected'] == 0 and info0['dropped'] == 2


# ------------------------------------------------------------------------------------------ mounting
@pytest.fixture(scope='module')
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp('hr')
    app = Flask('host'); app.secret_key = 't'
    init_app(app, data_dir=root / 'alluvial_prospectivity')
    return app.test_client(), make_hardrock(root / 'synthetic'), app, root


def test_both_modules_are_mounted_with_separate_data(client):
    c, _, app, root = client
    assert app.extensions['hardrock_prospectivity']['root'] == root / 'hardrock_prospectivity'
    assert app.extensions['hardrock_prospectivity']['store'].mode == 'hardrock'
    assert app.extensions['alluvial_prospectivity']['store'].mode == 'alluvial'
    for page in ('/', '/guide', '/selftest'):
        r = c.get(HR + page)
        assert r.status_code == 200, page
        body = r.get_data(as_text=True)
        assert 'Hard Rock Gold Prospectivity Mapping' in body
        assert '/alluvial-prospectivity/' not in body.replace('/alluvial-prospectivity/ap-static', ''), page
    assert 'medium and high terrain' in c.get(HR + '/').get_data(as_text=True)
    assert 'Alluvial Prospectivity Mapping' in c.get('/alluvial-prospectivity/').get_data(as_text=True)
    j = c.get(HR + '/catalog.json').json
    assert j['mode'] == 'hardrock' and any(p['key'] == 'terrain_low_pct' for p in j['parameters'])
    # a project made in one module is not visible in the other
    pid = c.post(HR + '/projects', data=dict(name='Ridge Lode')).headers['Location'].split('/p/')[1].split('/')[0]
    assert app.extensions['hardrock_prospectivity']['store'].get(pid)['mode'] == 'hardrock'
    assert c.get(f'/alluvial-prospectivity/p/{pid}/data').status_code == 404
    data = c.get(f'{HR}/p/{pid}/data').get_data(as_text=True)
    assert f'{HR}/p/{pid}/params' in data and 'Pits / trenches / prospecting results' in data
    params = c.get(f'{HR}/p/{pid}/params').get_data(as_text=True)
    assert 'Hard-rock terrain domain' in params and 'terrain_low_pct' in params
    # an invalid terrain split is refused with a message, not a server error
    r = c.post(f'{HR}/p/{pid}/params', data=dict(terrain_low_pct='80', terrain_high_pct='50'), follow_redirects=True)
    assert r.status_code == 200 and 'high-terrain percentile' in r.get_data(as_text=True)
    assert c.get(f'{HR}/ap-static/ap.css').status_code == 200


def test_menu_links_both_modules(tmp_path):
    from webapp.app import create_app
    app = create_app(':memory:', exports_dir=str(tmp_path / 'e'), layers_dir=str(tmp_path / 'gis_layers'))
    app.testing = True
    home = app.test_client().get('/').get_data(as_text=True)
    assert '/alluvial-prospectivity/' in home and '/hardrock-prospectivity/' in home
    assert app.extensions['hardrock_prospectivity']['root'] == tmp_path / 'hardrock_prospectivity'


# ------------------------------------------------------------------------------------------ full run
def _upload(c, pid, role, slot, path):
    with open(path, 'rb') as fh:
        r = c.post(f'{HR}/p/{pid}/upload/{role}/{slot}', data={'file': (fh, Path(path).name)},
                   content_type='multipart/form-data', follow_redirects=True)
    assert r.status_code == 200


def test_full_hardrock_run(client):
    c, syn, app, _ = client
    r = c.post(f'{HR}/projects', data=dict(name='Synthetic Ridge'))
    pid = r.headers['Location'].split('/p/')[1].split('/')[0]
    for role, slot, f in [('input', 'boundary', 'boundary.geojson'), ('input', 'geology', 'geology.gpkg'),
                          ('input', 'dem', 'dem.tif'), ('input', 'structures', 'faults.gpkg'),
                          ('target', 'geochem', 'soil_geochem.gpkg')]:
        _upload(c, pid, role, slot, syn / f)
    store = app.extensions['hardrock_prospectivity']['store']
    p = store.get(pid)
    for l in p['layers']:
        if l['slot'] == 'geochem':
            l['settings'].update(cutoff=10.0, below_is_negative=True)
    store.save(p)
    chk = c.get(f'{HR}/p/{pid}/check.json').json
    assert chk['ready'], chk
    r = c.post(f'{HR}/p/{pid}/params', data=dict(
        budget=10, population=6, inner_folds=2, n_autoencoders=2, workers=2, repeats=1,
        algorithms=['RandomForest', 'XGBoost', 'LogReg', 'GMDH'], optimisers=['DE', 'Wildcat'],
        race_trials=5, race_finalists=2, refine_budget=6,
        baselines='on', use_autoencoders='on', use_wofe_features='on', ensembles='on', write_report='on',
        selection_metric='PR-AUC', terrain_low_pct='33', terrain_high_pct='67', low_target_projection_m='250',
        xai='on', xai_minutes=2, xai_samples=60))
    assert r.status_code == 302
    r = c.post(f'{HR}/p/{pid}/run')
    rid = r.headers['Location'].rstrip('/').split('/runs/')[1]
    for _ in range(900):
        s = c.get(f'{HR}/p/{pid}/runs/{rid}/status').json
        if s['status'] not in ('queued', 'running'):
            break
        time.sleep(1)
    assert s['status'] == 'done', s.get('error')
    res = c.get(f'{HR}/p/{pid}/runs/{rid}/results.json').json
    st = res['stack']
    assert st['mode'] == 'hardrock' and res['params']['mode'] == 'hardrock'
    for f in ('hardrock_score', 'dist_structure', 'dist_struct_intersection', 'dist_struct_contact', 'tpi_regional',
              'rel_relief', 'lith_diversity'):
        assert f in st['features'], f
    for f in ('trap_score', 'sti_dep', 'spi_drop', 'source_load', 'flowdist_contact'):
        assert f not in st['features'], f
    tr = st['terrain']
    assert tr['modelled_ha'] < tr['property_ha'] and tr['low_ha'] > 0
    assert tr['targets']['low_positive_cells'] >= 1 and tr['targets']['projected'] >= 1
    assert res['diagnostics']['sentinel']['passed']
    # only medium and high terrain is modelled: every modelled cell is terrain class 2 or 3
    aux = np.load(store.rdir(pid, rid) / 'work' / 'stack_aux.npz')
    cells = np.load(store.rdir(pid, rid) / 'work' / 'grid_index.npz')['cells']
    assert set(np.unique(aux['terrain_class'].ravel()[cells])) <= {2, 3}
    assert aux['prop'].sum() == len(cells) < aux['prop_full'].sum()
    base = res['data']['positives'] / (res['data']['positives'] + res['data']['negatives'] + res['data']['pseudo_absences'])
    assert res['leaderboard'][0]['PR-AUC'] > base
    for page in ('map', 'validation', 'xai', 'downloads'):
        assert c.get(f'{HR}/p/{pid}/runs/{rid}/{page}').status_code == 200, page
    assert res['xai']['classification']['fidelity_max_diff'] < 1e-3
    # the fair race (hard-rock default): every algorithm tuned with the same trials, a leaderboard row each, fit flags
    assert res['params']['tuning'] == 'race'
    race = res['diagnostics']['race']
    assert {q['algo'] for q in race['rows']} == {'RandomForest', 'XGBoost', 'LogReg', 'GMDH'}
    assert all(q['trials'] == 5 for q in race['rows'])
    cands = {b['cand'] for b in res['leaderboard']}
    assert {'tuned:RandomForest', 'tuned:XGBoost', 'tuned:LogReg', 'tuned:GMDH', 'opt:DE', 'opt:Wildcat'} <= cands
    assert all(b.get('fit') in ('sound', 'overfit', 'underfit', 'n/a') for b in res['leaderboard'])
    assert res['xai']['tasks'][0] == 'classification'
    # the lithological-contact influence zone is tested against the evidence and decided, with its impact measured
    cz = res['contact_zone']
    assert cz['tested'] and cz['decision'] and cz['adopted'] == (cz['supported'] and not cz['negative'] and not cz['exaggerated'])
    assert {r_['lens'] for r_ in cz['impact']} >= {'Hard-rock heuristic score', 'Weights of evidence'} and cz['final']
    assert ('contact_zone' in res['stack']['evidence']) == cz['adopted']
    assert 'Lithological-contact influence zone' in c.get(f'{HR}/p/{pid}/runs/{rid}/validation').get_data(as_text=True)
    assert 'Explanation report (Word)' in c.get(f'{HR}/p/{pid}/runs/{rid}/xai').get_data(as_text=True)
    assert c.get(f'{HR}/p/{pid}/runs').status_code == 200
    man = json.loads((store.rdir(pid, rid) / 'web' / 'layers.json').read_text(encoding='utf-8'))
    assert any(r_['key'] == 'terrain_domain' for r_ in man['rasters'])
    z = next(store.rdir(pid, rid).glob('*.zip'))
    assert z.name.startswith('hardrock_prospectivity_')
    names = zipfile.ZipFile(z).namelist()
    for need in ('rasters/prospectivity_stack.tif', 'rasters/terrain_domain.tif', 'vectors/priority_targets.shp',
                 'vectors/terrain_domain.shp', 'vectors/structure_intersections.shp', 'vectors/hardrock_prospectivity.gpkg',
                 'tables/projected_targets.csv', 'report/hardrock_prospectivity_report.pdf', 'rasters/conformal_set.tif',
                 'maps/xai_shap_beeswarm.png', 'tables/xai_cases_shap.csv', 'tables/xai_effects.csv',
                 'report/hardrock_prospectivity_report.docx', 'report/hardrock_prospectivity_xai_explanation.docx',
                 'rasters/contact_influence_zone.tif', 'tables/contact_zone_impact.csv', 'tables/contact_zone_folds.csv',
                 'maps/val_contact_zone.png'):
        assert need in names, need
    import io
    from docx import Document
    txt = '\n'.join(q.text for q in Document(io.BytesIO(zipfile.ZipFile(z).read(
        'report/hardrock_prospectivity_xai_explanation.docx'))).paragraphs)
    assert 'At a glance' in txt and 'Cells explained one by one' in txt and 'lithological-contact influence zone' in txt
    # a second run can be started and the runs page still opens while it is queued or running (round-3 fix)
    r = c.post(f'{HR}/p/{pid}/run')
    rid2 = r.headers['Location'].rstrip('/').split('/runs/')[1]
    assert c.get(f'{HR}/p/{pid}/runs').status_code == 200
    c.post(f'{HR}/p/{pid}/runs/{rid2}/cancel')
    for _ in range(300):
        if c.get(f'{HR}/p/{pid}/runs/{rid2}/status').json['status'] not in ('queued', 'running'):
            break
        time.sleep(1)
    assert c.get(f'{HR}/p/{pid}/runs').status_code == 200
