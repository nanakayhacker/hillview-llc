"""Localisation: a finished regional run clipped to a local polygon and interpreted there (alluvial_prospectivity.localize)."""
from __future__ import annotations

import io
import json
import time
import zipfile

import numpy as np
import pytest

from alluvial_prospectivity import localize

EPSG = 32620
X0, Y1, CELL, N = 500000.0, 800000.0, 20.0, 100


def _fake_run(root):
    """A regional run folder with what a finished run writes: rasters (a score rising to the east, classes, an uncertainty
    layer, an input stack), the web-map manifest, priority targets, training cells and a SHAP table."""
    import geopandas as gpd
    import rasterio
    import shapely
    from rasterio.transform import from_origin
    rd = root / 'run'
    for sub in ('outputs/rasters', 'outputs/vectors', 'outputs/tables', 'web'):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:N, 0:N]
    score = (xx + 0.01 * yy) / N                       # higher to the east
    score[:, :5] = np.nan                              # a strip outside the modelled ground
    cls = np.where(np.isnan(score), 0, 1 + (score > .5) + (score > .8) + (score > .95)).astype('uint8')
    unc = (1 - score) * .2
    T = from_origin(X0, Y1, CELL, CELL)
    prof = dict(driver='GTiff', height=N, width=N, count=1, crs=f'EPSG:{EPSG}', transform=T)

    def tif(name, bands, names, dtype='float32', nodata=-9999):
        with rasterio.open(rd / 'outputs' / 'rasters' / name, 'w', **{**prof, 'count': len(bands)}, dtype=dtype, nodata=nodata) as o:
            for i, (b, n) in enumerate(zip(bands, names), 1):
                o.write(np.where(np.isnan(b), nodata, b).astype(dtype), i); o.set_band_description(i, n)
    tif('prospectivity.tif', [score], ['prospectivity'])
    tif('prospect_class.tif', [cls.astype(float)], ['prospect_class'], 'uint8', 0)
    tif('prospectivity_stack.tif', [score, cls.astype(float), unc], ['prospectivity', 'prospect_class', 'agreement_sd'])
    tif('uncertainty_agreement.tif', [unc], ['agreement_sd'])
    tif('input_stack.tif', [xx * 10.0, yy * 1.0, np.full((N, N), 3.0)], ['dist_structure', 'dem', 'flat'], nodata=9999)
    man = dict(rasters=[
        dict(key='prospect_class', title='Prospectivity classes', group='Result', unit='class', vmin=1, vmax=4,
             legend=[dict(label='Low', color='#4575b4'), dict(label='Moderate', color='#fee090'),
                     dict(label='High', color='#f46d43'), dict(label='Very High', color='#a50026')]),
        dict(key='prospectivity', title='Prospectivity (percentile)', group='Result', unit='percentile', legend=dict(cmap='turbo', stops=[])),
        dict(key='agreement_sd', title='Uncertainty: model disagreement (SD)', group='Uncertainty', unit='SD', legend=dict(cmap='magma', stops=[])),
        dict(key='in_dem', title='dem', group='Input layers', unit='dem', legend=dict(cmap='viridis', stops=[]))], vectors=[])
    (rd / 'web' / 'layers.json').write_text(json.dumps(man), encoding='utf-8')
    cx = lambda c: X0 + (c + .5) * CELL
    cy = lambda r: Y1 - (r + .5) * CELL
    tg = [shapely.box(cx(85), cy(30), cx(95), cy(20)), shapely.box(cx(10), cy(90), cx(20), cy(80))]
    gpd.GeoDataFrame(dict(TGT_ID=['T001', 'T002'], RANK=[1, 2], AREA_HA=[g.area / 1e4 for g in tg],
                          CENT_X=[g.centroid.x for g in tg], CENT_Y=[g.centroid.y for g in tg]),
                     geometry=tg, crs=EPSG).to_file(rd / 'outputs' / 'vectors' / 'priority_targets.shp')
    pts = [(cx(c), cy(r)) for r, c in ((25, 90), (40, 70), (60, 88), (70, 20), (10, 50))]
    gpd.GeoDataFrame(dict(KIND=['positive'] * 4 + ['negative']), geometry=[shapely.box(x - 10, y - 10, x + 10, y + 10) for x, y in pts],
                     crs=EPSG).to_file(rd / 'outputs' / 'vectors' / 'training_cells.shp')
    with open(rd / 'outputs' / 'tables' / 'priority_targets.csv', 'w', encoding='utf-8') as f:
        f.write('TGT_ID,RANK,CENT_X,CENT_Y\n')
        for i, g in enumerate(tg):
            f.write(f'T00{i + 1},{i + 1},{g.centroid.x},{g.centroid.y}\n')
    with open(rd / 'outputs' / 'tables' / 'xai_shap_values.csv', 'w', encoding='utf-8') as f:
        f.write('x,y,prediction,base,dist_structure,dem\n')
        for x, y in pts:
            f.write(f'{x},{y},0.8,0.5,{0.2 if x > X0 + 1000 else -0.1},0.01\n')
    return rd


def _east_polygon(path, crs=EPSG, shift=None):
    """The north-east quarter (cols 60-100, rows 0-40) of the regional grid, written as a polygon layer."""
    import geopandas as gpd
    import shapely
    g = gpd.GeoDataFrame(dict(NAME=['Concession A']), geometry=[shapely.box(X0 + 60 * CELL, Y1 - 40 * CELL, X0 + 100 * CELL, Y1)],
                         crs=EPSG)
    if crs != EPSG:
        g = g.to_crs(crs)
    if shift == 'wrong zone':
        g = g.set_crs(32621, allow_override=True)
    g.to_file(path)
    return path


def test_layer_stats_read_the_local_ground_against_the_region():
    a = np.tile(np.linspace(0, 1, 100), (100, 1))
    m = np.zeros((100, 100), bool); m[:, 80:] = True            # the top 20% of the region
    s = localize.layer_stats('prospectivity', 'Prospectivity', a, m, 'score')
    assert s['kind'] == 'continuous' and abs(s['pct_mean'] - .9) < .02
    assert abs(s['top10_local'] - .5) < .02 and abs(s['top10_enrichment'] - 5) < .3
    assert 'markedly more prospective' in localize.verdict(s)
    # ground tied at a background value sits in the middle of its tie, not at its top
    b = np.zeros((100, 100)); b[:, 95:] = np.linspace(.1, 1, 5)
    s2 = localize.layer_stats('source_likelihood', 'Source likelihood', b, ~m, 'score')
    assert s2['pct_mean'] < .55 and s2['top10_local'] == 0
    assert 'background value' in localize.verdict(s2)
    # uncertainty reads the other way round
    s3 = localize.layer_stats('agreement_sd', 'Uncertainty', a, m, 'uncertainty')
    assert 'less certain' in localize.verdict(s3)
    # classes: local share against the regional share of the best classes
    c = np.where(a > .9, 4, np.where(a > .5, 3, 1)).astype(float)
    s4 = localize.layer_stats('prospect_class', 'Classes', c, m, 'class')
    assert s4['kind'] == 'class' and s4['best_local'] == 1.0 and abs(s4['best_regional'] - .49) < .02


def test_localisation_clips_every_output_and_interprets_it(tmp_path):
    import geopandas as gpd
    import rasterio
    rd = _fake_run(tmp_path)
    aoi = _east_polygon(tmp_path / 'aoi.geojson', crs=4326)        # another CRS: reprojected
    before = {f: f.stat().st_mtime for f in rd.rglob('*') if f.is_file()}
    out = tmp_path / 'local'
    job = dict(id='l20261216-000000-abcd', name='Concession A', aoi_name='aoi.geojson', aoi_path=aoi,
               sources=[dict(label='Hard-rock prospectivity', mode='hardrock', rdir=rd, pid='p', rid='r1', project='Region')])
    s = localize.run(job, out, log=lambda *a: None)
    assert not s['errors'] and abs(s['polygon_km2'] - 40 * 40 * CELL ** 2 / 1e6) < 1e-3
    # the regional run is untouched
    assert {f: f.stat().st_mtime for f in rd.rglob('*') if f.is_file()} == before
    # rasters: every band, clipped to the polygon, CRS kept
    with rasterio.open(out / 'rasters' / 'hr_prospectivity_stack.tif') as r:
        assert r.count == 3 and r.descriptions[0] == 'prospectivity' and r.crs.to_epsg() == EPSG
        assert r.width in (40, 41) and r.height in (40, 41)          # the polygon came in degrees: an edge may lean
    # vectors: the target inside is kept, the one outside is not; training cells and hotspots
    tg = gpd.read_file(out / 'vectors' / 'hr_priority_targets.shp')
    assert list(tg['TGT_ID']) == ['T001'] and 'LOC_PCT' in tg.columns
    assert len(gpd.read_file(out / 'vectors' / 'hr_training_cells.shp')) == 1     # one more only touches the boundary
    hot = gpd.read_file(out / 'vectors' / 'hr_local_hotspots.shp')
    assert len(hot) >= 1 and hot.crs.to_epsg() == EPSG
    # tables with coordinates: rows inside only
    assert (out / 'tables' / 'hr_priority_targets.csv').read_text(encoding='utf-8').count('\n') == 2
    summ = json.loads((out / 'tables' / 'local_summary.json').read_text(encoding='utf-8'))
    sec = summ['sections'][0]
    L = {x['key']: x for x in sec['layers']}
    assert L['prospectivity']['pct_mean'] > .75 and L['prospectivity']['top10_enrichment'] > 2
    assert L['agreement_sd']['role'] == 'uncertainty' and L['agreement_sd']['pct_mean'] < .3
    assert 'in_dem' not in L                                       # inputs are read in the contrast, not as results
    zc = {r['name']: r['z'] for r in sec['contrast']}
    assert zc['dist_structure'] > .9 and zc['dem'] < -.9 and 'flat' not in zc      # a constant layer has no contrast
    assert sec['hotspots'][0]['top1'] and sec['hotspots'][0]['dist_data_m'] is not None
    assert sec['xai']['prospectivity']['n'] == 1 and sec['xai']['prospectivity']['players'][0]['player'] == 'dist_structure'
    sup = {x['what']: x for x in sec['support']}
    assert sup['training positives']['inside'] == 1 and sup['training positives']['regional'] == 4
    text = ' '.join(sec['text'])
    assert 'markedly more prospective' in text and 'priority target' in text and 'H1' in text
    for f in ('hr_local_prospectivity.png', 'hr_local_prospect_class.png', 'hr_local_locator.png', 'hr_local_position.png',
              'hr_local_inputs.png'):
        assert (out / 'maps' / f).exists(), f
    from docx import Document
    doc = '\n'.join(p.text for p in Document(out / 'report' / 'local_interpretation.docx').paragraphs)
    assert 'Local interpretation: Concession A' in doc and 'Local hotspots' in doc
    assert (out / 'report' / 'local_interpretation.pdf').exists()
    z = next(out.glob('local_*.zip'))
    names = zipfile.ZipFile(z).namelist()
    assert 'rasters/hr_prospectivity.tif' in names and 'report/local_interpretation.docx' in names
    assert json.loads((out / 'web' / 'aoi.geojson').read_text(encoding='utf-8'))['features']


def test_localisation_realigns_a_polygon_with_a_wrong_crs_and_refuses_one_elsewhere(tmp_path):
    rd = _fake_run(tmp_path)
    G = localize._ref_grid(rd)
    msgs = []
    geom, parts, info = localize.read_aoi(_east_polygon(tmp_path / 'a.geojson', shift='wrong zone'), G, msgs.append)
    assert info['status'] == 'realigned' and abs(geom.area - (40 * CELL) ** 2) < 1 and 'realigned' in msgs[0]
    assert parts[0]['name'] == 'Concession A'
    import geopandas as gpd
    import shapely
    gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 10, 10)], crs=EPSG).to_file(tmp_path / 'far.geojson')
    with pytest.raises(localize.LocalError, match='does not overlap'):
        localize.read_aoi(tmp_path / 'far.geojson', G, msgs.append)
    gpd.GeoDataFrame(geometry=[shapely.Point(X0 + 100, Y1 - 100)], crs=EPSG).to_file(tmp_path / 'pt.geojson')
    with pytest.raises(localize.LocalError, match='polygon'):
        localize.read_aoi(tmp_path / 'pt.geojson', G, msgs.append)


def test_hotspots_fall_back_to_relative_highs_when_nothing_is_regionally_strong(tmp_path):
    rd = _fake_run(tmp_path)
    import geopandas as gpd
    import shapely
    gpd.GeoDataFrame(geometry=[shapely.box(X0 + 10 * CELL, Y1 - 60 * CELL, X0 + 30 * CELL, Y1 - 40 * CELL)], crs=EPSG) \
        .to_file(tmp_path / 'west.geojson')
    job = dict(id='l20261216-000000-abce', name='West', aoi_name='west.geojson', aoi_path=tmp_path / 'west.geojson',
               sources=[dict(label='Hard-rock prospectivity', mode='hardrock', rdir=rd, pid='p', rid='r1', project='Region')])
    localize.run(job, tmp_path / 'lw', log=lambda *a: None)
    sec = json.loads((tmp_path / 'lw' / 'tables' / 'local_summary.json').read_text(encoding='utf-8'))['sections'][0]
    assert sec['hotspots'] and sec['hotspots'][0]['relative']
    text = ' '.join(sec['text'])
    assert 'relative high only' in text and 'not among the regionally strongest' in text
    assert 'No priority target of the regional run lies inside; the nearest (T002)' in text


# ------------------------------------------------------------------------------------------ through the app
HR, ST = '/hardrock-prospectivity', '/source-pathway-trap'


def _zip_shapefile(tmp_path, gdf):
    d = tmp_path / 'shp'; d.mkdir(exist_ok=True)
    gdf.to_file(d / 'concession.shp')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for f in d.iterdir():
            z.write(f, f.name)
    buf.seek(0)
    return buf


def test_localise_a_hard_rock_run_and_its_tracing_run_from_the_run_page(tmp_path):
    """End to end: a real hard-rock run, sent to Source-Pathway-Trap and traced there (hybrid and aggregator), then a
    local polygon uploaded on the hard-rock run page: both runs are clipped and interpreted, the maps show the local
    area, and deleting the localisation leaves the regional runs as they were."""
    import geopandas as gpd
    import shapely
    from flask import Flask
    from alluvial_prospectivity import init_app
    from tests.test_hardrock_prospectivity import _upload, make_hardrock
    app = Flask('host'); app.secret_key = 't'
    init_app(app, data_dir=tmp_path / 'ap')
    c = app.test_client()
    syn = make_hardrock(tmp_path / 'syn')
    pid = c.post(f'{HR}/projects', data=dict(name='Regional ridge')).headers['Location'].split('/p/')[1].split('/')[0]
    for role, slot, f in [('input', 'boundary', 'boundary.geojson'), ('input', 'geology', 'geology.gpkg'),
                          ('input', 'dem', 'dem.tif'), ('input', 'structures', 'faults.gpkg'),
                          ('target', 'geochem', 'soil_geochem.gpkg')]:
        _upload(c, pid, role, slot, syn / f)
    hs = app.extensions['hardrock_prospectivity']['store']
    p = hs.get(pid)
    for l in p['layers']:
        if l['slot'] == 'geochem':
            l['settings'].update(cutoff=10.0, below_is_negative=True)
    hs.save(p)
    c.post(f'{HR}/p/{pid}/params', data=dict(
        budget=6, population=4, inner_folds=2, n_autoencoders=1, workers=2, repeats=1, algorithms=['RandomForest', 'LogReg'],
        optimisers=['DE'], race_trials=3, race_finalists=1, refine_budget=4, baselines='on', ensembles='on',
        write_report='on', selection_metric='PR-AUC', terrain_low_pct='33', terrain_high_pct='67',
        low_target_projection_m='250', xai='on', xai_minutes=1, xai_samples=30, st_transfer='transfer'))
    rid = c.post(f'{HR}/p/{pid}/run').headers['Location'].rstrip('/').split('/runs/')[1]
    for _ in range(1200):
        r = hs.get_run(pid, rid)
        if r['status'] not in ('queued', 'running') and (r['status'] != 'done' or r.get('st_link')):
            break
        time.sleep(1)
    assert r['status'] == 'done', r.get('error')
    st_link = r['st_link']
    assert st_link.get('pid') and not st_link.get('rid'), st_link            # sent, not run: the run is started below
    # the tracing run, with quick settings (the localisation finds it through the linked project)
    ext = app.extensions['source_pathway_trap']; ss = ext['store']
    stp = ss.get(st_link['pid'])
    stp['params'].update(bootstrap=10, recovery_tests=0, test_variants=False, hybrid_budget=12, hybrid_minutes=1)
    ss.save(stp)
    srid = ext['jobs'].submit(stp)['id']
    for _ in range(1200):
        st_run = ss.get_run(st_link['pid'], srid)
        if st_run['status'] not in ('queued', 'running'):
            break
        time.sleep(1)
    assert st_run['status'] == 'done', st_run.get('error')
    st_link = dict(pid=st_link['pid'], rid=srid)
    page = c.get(f'{HR}/p/{pid}/runs/{rid}').get_data(as_text=True)
    assert 'Local area of interest' in page and 'Source-Pathway-Trap tracing' in page
    # the concession: the middle of the regional grid
    with __import__('rasterio').open(hs.rdir(pid, rid) / 'outputs' / 'rasters' / 'prospectivity.tif') as s_:
        b = s_.bounds
    w, h = b.right - b.left, b.top - b.bottom
    poly = gpd.GeoDataFrame(dict(NAME=['Concession']), geometry=[shapely.box(b.left + .3 * w, b.bottom + .3 * h,
                                                                             b.left + .7 * w, b.bottom + .7 * h)], crs=32620)
    before = sorted(str(f.relative_to(hs.rdir(pid, rid))) for f in hs.rdir(pid, rid).rglob('*') if f.is_file())
    r = c.post(f'{HR}/p/{pid}/runs/{rid}/local', data={'file': (_zip_shapefile(tmp_path, poly), 'concession.zip'),
                                                       'name': 'Concession', 'linked': 'on'},
               content_type='multipart/form-data')
    assert r.status_code == 302 and '/local/' in r.headers['Location']
    lid = r.headers['Location'].rstrip('/').split('/local/')[1]
    for _ in range(600):
        j = c.get(f'{HR}/p/{pid}/runs/{rid}/local/{lid}/status').json
        if j['status'] not in ('queued', 'running'):
            break
        time.sleep(1)
    assert j['status'] == 'done', (j.get('error'), j.get('log'))
    html = c.get(f'{HR}/p/{pid}/runs/{rid}/local/{lid}').get_data(as_text=True)
    assert 'Hard-rock prospectivity' in html and 'Source-Pathway-Trap tracing' in html and 'Local hotspots' in html
    summ = json.loads((hs.rdir(pid, rid) / 'local' / lid / 'tables' / 'local_summary.json').read_text(encoding='utf-8'))
    secs = {s_['mode']: s_ for s_ in summ['sections']}
    assert set(secs) == {'hardrock', 'sourcetrap'} and not any(s_.get('error') for s_ in summ['sections'])
    assert secs['sourcetrap']['main'] in ('agg_confidence', 'hybrid_score', 'source_likelihood')
    assert any(x['key'] == 'hybrid_score' for x in secs['sourcetrap']['layers'])
    d = hs.rdir(pid, rid) / 'local' / lid
    assert (d / 'rasters' / 'hr_prospectivity.tif').exists() and (d / 'rasters' / 'st_hybrid_prospectivity.tif').exists()
    assert c.get(f'{HR}/p/{pid}/runs/{rid}/local/{lid}/file/report/local_interpretation.docx').status_code == 200
    assert c.get(f'{HR}/p/{pid}/runs/{rid}/local/{lid}/file/upload/concession.zip').status_code == 404
    # both regional maps draw the local area and zoom to it
    assert f'"id": "{lid}"' in c.get(f'{HR}/p/{pid}/runs/{rid}/map?local={lid}').get_data(as_text=True)
    assert lid in c.get(f'{ST}/p/{st_link["pid"]}/runs/{st_link["rid"]}/map?local={lid}').get_data(as_text=True)
    gj = c.get(f'{HR}/p/{pid}/runs/{rid}/local/{lid}/file/web/aoi.geojson').json
    assert gj['features'][0]['properties']['NAME'] == 'Concession'
    # the regional run is unchanged apart from its local/ folder, and deleting the localisation removes only that
    after = sorted(str(f.relative_to(hs.rdir(pid, rid))) for f in hs.rdir(pid, rid).rglob('*') if f.is_file()
                   and 'local' not in f.relative_to(hs.rdir(pid, rid)).parts)
    assert after == [x for x in before if not x.startswith('local')]
    r = c.post(f'{HR}/p/{pid}/runs/{rid}/local/{lid}/delete')
    assert r.status_code == 302 and not d.exists()
    assert c.get(f'{HR}/p/{pid}/runs/{rid}/map').status_code == 200
