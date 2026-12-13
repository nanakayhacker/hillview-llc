"""End to end through the web module on a synthetic property that differs from Puruni in every input choice:
DEM raster (no contours), derived streams, derived SPI/STI, faults, boundary, UTM 20N, geochemistry target only."""
import io
import json
import time
import zipfile
from pathlib import Path

import pytest
from flask import Flask

from alluvial_prospectivity import init_app

from tests.ap_synthetic import make


@pytest.fixture(scope='module')
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp('ap')
    app = Flask('host'); app.secret_key = 't'
    init_app(app, data_dir=root / 'data')
    return app.test_client(), make(root / 'synthetic'), app


def _upload(c, pid, role, slot, path):
    with open(path, 'rb') as fh:
        r = c.post(f'/alluvial-prospectivity/p/{pid}/upload/{role}/{slot}', data={'file': (fh, Path(path).name)},
                   content_type='multipart/form-data', follow_redirects=True)
    assert r.status_code == 200


def test_full_run(client):
    c, syn, app = client
    r = c.post('/alluvial-prospectivity/projects', data=dict(name='Synthetic Creek'))
    pid = r.headers['Location'].split('/p/')[1].split('/')[0]
    for role, slot, f in [('input', 'boundary', 'boundary.geojson'), ('input', 'geology', 'geology.gpkg'),
                          ('input', 'dem', 'dem.tif'), ('input', 'structures', 'faults.gpkg'),
                          ('target', 'geochem', 'soil_geochem.gpkg')]:
        _upload(c, pid, role, slot, syn / f)
    store = app.extensions['alluvial_prospectivity']['store']
    p = store.get(pid)
    for l in p['layers']:
        if l['slot'] == 'geochem':
            assert l['settings']['value_attr'] == 'Au_ppb'
            l['settings'].update(cutoff=10.0, below_is_negative=True)
        if l['slot'] == 'geology':
            assert l['settings']['lith_attr'] == 'UNIT'
    store.save(p)
    assert c.get(f'/alluvial-prospectivity/p/{pid}/check.json').json['ready']
    r = c.post(f'/alluvial-prospectivity/p/{pid}/params', data=dict(
        budget=10, population=6, inner_folds=2, n_autoencoders=2, workers=2, repeats=1,
        algorithms=['RandomForest', 'XGBoost', 'DecisionTree', 'LogReg', 'DNN', 'GMDH', 'CNN'],
        optimisers=['DE', 'DogMating'], baselines='on', use_autoencoders='on', use_wofe_features='on', ensembles='on',
        write_report='on', selection_metric='PR-AUC', xai='on', xai_minutes=2, xai_samples=60))
    assert r.status_code == 302
    r = c.post(f'/alluvial-prospectivity/p/{pid}/run')
    rid = r.headers['Location'].rstrip('/').split('/runs/')[1]
    for _ in range(900):
        s = c.get(f'/alluvial-prospectivity/p/{pid}/runs/{rid}/status').json
        if s['status'] not in ('queued', 'running'):
            break
        time.sleep(1)
    assert s['status'] == 'done', s.get('error')
    res = c.get(f'/alluvial-prospectivity/p/{pid}/runs/{rid}/results.json').json
    assert res['stack']['sources']['streams'].startswith('derived') or 'derived' in json.dumps(res['stack']['sources'])
    assert res['diagnostics']['sentinel']['passed']
    assert res['leaderboard'][0]['PR-AUC'] > res['data']['positives'] / (res['data']['positives'] + res['data']['negatives']
                                                                       + res['data']['pseudo_absences'])
    for page in ('map', 'validation', 'xai', 'downloads'):
        assert c.get(f'/alluvial-prospectivity/p/{pid}/runs/{rid}/{page}').status_code == 200, page
    # explainable AI: geochemistry targets carry grades, so both prediction types are explained
    X = res['xai']
    assert X['tasks'] == ['classification', 'regression'], X
    C = X['classification']
    assert C['fidelity_max_diff'] < 1e-3 and C['global_cells'] >= 20 and len(C['cases']) >= 4
    assert all(abs(sum(c['shap']) - (c['f'] - C['base_value'])) < 1e-6 for c in C['cases'])      # SHAP adds up
    assert all(c['lime']['rows'] and 'counterfactual' in c for c in C['cases'])
    assert X['regression']['model'] and X['regression']['coverage']
    page = c.get(f'/alluvial-prospectivity/p/{pid}/runs/{rid}/xai').get_data(as_text=True)
    assert 'Conformal prediction' in page and 'xai_shap_beeswarm.png' in page and 'Regression: predicted' in page
    q = c.get(f'/alluvial-prospectivity/p/{pid}/runs/{rid}/query?lat=7.2&lon=-61.9').json
    assert 'inside' in q
    rd = store.rdir(pid, rid)
    z = next(rd.glob('*.zip'))
    names = zipfile.ZipFile(z).namelist()
    for need in ('rasters/prospectivity_stack.tif', 'vectors/priority_targets.shp', 'vectors/alluvial_prospectivity.gpkg',
                 'tables/leaderboard.csv', 'report/alluvial_prospectivity_report.pdf', 'maps/val_curves.png',
                 'rasters/conformal_set.tif', 'rasters/conformal_p_prospective.tif', 'rasters/grade_interval.tif',
                 'vectors/xai_shap_points.shp', 'tables/xai_shap_importance.csv', 'tables/xai_counterfactuals.csv',
                 'tables/xai_lime.csv', 'tables/grade_model_leaderboard.csv', 'maps/xai_shap_beeswarm.png',
                 'maps/xai_shap_waterfalls.png', 'maps/xai_lime.png', 'maps/xai_counterfactuals.png',
                 'maps/xai_conformal.png', 'maps/xai_grade_model.png', 'tables/xai_effects.csv',
                 'report/alluvial_prospectivity_xai_explanation.docx'):
        assert need in names, need
    from docx import Document
    doc = Document(io.BytesIO(zipfile.ZipFile(z).read('report/alluvial_prospectivity_xai_explanation.docx')))
    txt = '\n'.join(q.text for q in doc.paragraphs)
    assert 'At a glance' in txt and 'What drives the prospectivity map' in txt and 'What drives the grade' in txt
    assert len(doc.inline_shapes) >= 5                                                 # the figures are embedded
    assert res.get('contact_zone') is None                                             # alluvial runs have no contact zone
