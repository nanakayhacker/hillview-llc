"""Boolean aggregator of the Source-Pathway-Trap module (hard-rock prospectivity x source tracing), adaptive
subzones of the hybrid model, and the hard-rock -> Source-Pathway-Trap transfer.

Formula tests check the arithmetic by hand; the run test overlays a stand-in hard-rock map on a tracing run with
labelled occurrences ('Au', 'Au, Cu', 'Cu', ...) and checks the classes, confidence, haloes and the GIS files;
the transfer test sends a finished hard-rock run through the web route and deletes the projects."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("geopandas")

from alluvial_prospectivity import catalog  # noqa: E402
from alluvial_prospectivity.sourcetrap import aggregator as agg, hybrid, pipeline  # noqa: E402

from tests.st_synthetic import make_settings  # noqa: E402


# ------------------------------------------------------------------------------------------ formulas
def test_contrast_matches_the_weights_of_evidence_formula():
    C, Cs, wp, wm = agg._contrast(N_A=100, N=1000, d_in=8, D=10)
    a, b, c, d = 8.5, 2.5, 92.5, 898.5           # 0.5 added to every count
    assert wp == pytest.approx(np.log((a / (a + b)) / (c / (c + d))))
    assert wm == pytest.approx(np.log((b / (a + b)) / (d / (c + d))))
    assert C == pytest.approx(wp - wm) and C > 0
    assert Cs == pytest.approx(C / np.sqrt(1 / a + 1 / b + 1 / c + 1 / d))
    # a pattern holding its area share of deposits has no contrast
    C0, *_ = agg._contrast(N_A=500, N=1000, d_in=5, D=10)
    assert abs(C0) < 1e-9


def test_empty_classes_never_get_a_positive_weight():
    area = np.array([5.0, 900.0, 95.0])            # class 0 tiny and empty, class 2 holds all deposits
    out = agg._ebf_layer(np.array([2] * 9), area, D=9)
    assert out['W'][0] <= 0 and out['W'][1] < 0 and out['W'][2] > 0
    assert out['Bel'].sum() == pytest.approx(1) and out['Dis'].sum() == pytest.approx(1)
    assert (out['Unc'] >= -1e-12).all() and out['Bel'].argmax() == 2


def test_dempster_rule_keeps_the_masses_summing_to_one():
    B, D, U = agg._dempster(np.array(.6), np.array(.1), np.array(.3), np.array(.5), np.array(.2), np.array(.3))
    beta = 1 - .6 * .2 - .1 * .5
    assert float(B) == pytest.approx((.3 + .18 + .15) / beta) and float(U) == pytest.approx(.09 / beta)
    assert float(B + D + U) == pytest.approx(1)


def test_youden_pick_takes_the_largest_occurrence_minus_area_share():
    rows = [dict(h=50, s=50, area_pct=40, occ_in=10, occ_pct=100, C=1, Cs=3),
            dict(h=75, s=75, area_pct=10, occ_in=9, occ_pct=90, C=2, Cs=4),
            dict(h=95, s=95, area_pct=1, occ_in=2, occ_pct=20, C=3, Cs=5)]
    assert agg._pick(rows, how='J')['h'] == 75                 # J = 80 beats 60 and 19
    assert agg._pick(rows, how='Cs')['h'] == 95


def test_prediction_area_crossing():
    score = np.linspace(0, 1, 1001)
    pa = agg.pa_curve(score, np.array([.95, .97, .99, .5]))
    x = pa['cross']
    assert abs(x['occ_pct'] - (100 - x['area_pct'])) <= 26     # the curves cross (25% steps with 4 occurrences)
    assert x['Nd'] == pytest.approx(x['occ_pct'] / x['area_pct'])


def test_quadtree_splits_only_where_the_samples_justify_it():
    rng = np.random.default_rng(0)
    H_ = W_ = 64
    # dense samples in the north-west quarter, a few scattered elsewhere
    r = np.concatenate([rng.integers(0, 32, 300), rng.integers(0, 64, 20)])
    c = np.concatenate([rng.integers(0, 32, 300), rng.integers(0, 64, 20)])
    q = hybrid._quadtree(H_, W_, r, c, min_s=12, dmax=4)
    cover = np.zeros((H_, W_), int)
    for l in q['leaves']:
        cover[l['r0']:l['r0'] + l['size'], l['c0']:l['c0'] + l['size']] += 1
    assert (cover == 1).all()                                  # the subzones tile the grid exactly once
    sizes = {l['size'] for l in q['leaves']}
    assert len(sizes) >= 2                                     # mixed sizes: decentralised where the data are dense
    nw = [l for l in q['leaves'] if l['r0'] < 32 and l['c0'] < 32]
    se = [l for l in q['leaves'] if l['r0'] >= 32 and l['c0'] >= 32]
    assert min(l['size'] for l in nw) < min(l['size'] for l in se)
    assert all(l['depth'] <= 4 for l in q['leaves'])
    # every leaf's ancestors lead to the root
    par = q['parent']
    for node in q['leaf_node']:
        k = 0
        while par[node] >= 0:
            node = par[node]; k += 1
        assert node == 0 and k <= 4
    # no sample anywhere: one zone
    q0 = hybrid._quadtree(H_, W_, np.array([], int), np.array([], int), 12, 4)
    assert len(q0['leaves']) == 1 and q0['leaves'][0]['label'] == 'whole area'


def test_quadtree_subzones_are_nested_squares_on_an_oblong_grid():
    rng = np.random.default_rng(1)
    H_, W_ = 70, 100
    r = rng.integers(0, H_, 400); c = rng.integers(0, W_, 400)
    q = hybrid._quadtree(H_, W_, r, c, min_s=10, dmax=3)
    cover = np.zeros((H_, W_), int)
    for l in q['leaves']:
        cover[l['r0']:l['r0'] + l['size'], l['c0']:l['c0'] + l['size']] += 1
    assert (cover == 1).all()                                  # every grid cell in exactly one square subzone
    root = 8 * int(np.ceil(100 / 8))                           # 2**dmax divides the root side
    for l in q['leaves']:
        assert root % l['size'] == 0 and root // l['size'] == 2 ** l['depth']   # halves exactly at every depth
        assert l['r0'] % l['size'] == 0 and l['c0'] % l['size'] == 0            # aligned inside its parent square


def test_probability_calibration_matches_the_occurrences_and_keeps_the_order():
    post = np.array([.001, .01, .05, .2, .6])
    area = np.array([5000., 2000., 500., 100., 20.])
    occ = np.repeat(np.arange(5), [2, 3, 4, 5, 3])             # occurrence cells per combination class
    P, a, b = agg.calibrate(post, area, occ)
    assert (P * area).sum() == pytest.approx(len(occ), rel=1e-3)          # expected = observed
    assert np.all(np.diff(P) > 0) and 0 <= b <= 10                         # monotone in the posterior
    pc = np.clip(post, 1e-12, 1 - 1e-12)
    assert P == pytest.approx(1 / (1 + np.exp(-(a + b * np.log(pc / (1 - pc))))), rel=1e-9)
    rows = agg.reliability(P, area, np.bincount(occ, minlength=5).astype(float), 0.0025)
    assert sum(r['observed'] for r in rows) == len(occ)
    assert sum(r['expected'] for r in rows) == pytest.approx(len(occ), abs=0.05)


def test_hierarchical_shrinkage_pulls_an_empty_subzone_to_its_parent_not_the_region():
    from types import SimpleNamespace
    H = SimpleNamespace(nL=1, K=np.array([2]))
    # tree: root 0 -> nodes 1, 2; node 1 -> leaves 3, 4; node 2 is a leaf
    parent = np.array([-1, 0, 0, 1, 1])
    C = dict(nblk=3, ncombo=6, cblock=np.array([0, 0, 1, 1, 2, 2]), ccls=np.array([[0], [1], [0], [1], [0], [1]]),
             tree=dict(parent=parent, order=np.array([0, 1, 2, 3, 4]), leaf_node=np.array([3, 4, 2])))
    Nc = np.array([200.0, 200.0, 0.0, 0.0, 200.0, 200.0])
    Dc = np.array([2.0, 60.0, 0.0, 0.0, 60.0, 2.0])     # leaf 0 (under node 1) favours class 1; leaf 2 favours class 0
    t = hybrid.State._tables(H, C, Nc, Dc)
    W = t['W_block'][0]['W']
    # leaf 1 has no data: it follows its parent (node 1, i.e. leaf 0's relation), not the flat regional one
    assert W[1][1] > W[1][0]
    assert W[1][1] - W[1][0] > t['W_global'][0][1] - t['W_global'][0][0]
    assert W[2][0] > W[2][1]                             # leaf 2 keeps its own relation


# ------------------------------------------------------------------------------------------ a run with a hard-rock map
def _L(slot, fn, role='input', **s):
    return dict(id=slot + fn.replace('/', '_'), role=role, slot=slot, name=fn, path=f'data/{fn}', info={}, settings=s)


def _hr_standin(root, info, rng):
    """An imperfect hard-rock percentile map: right near four of the five planted sources, plus false positives,
    noise, and an unassessed strip (the low terrain a hard-rock run leaves out)."""
    import rasterio
    from scipy import ndimage
    from scipy.stats import rankdata
    src, n = info['source_mask'], info['n']
    with rasterio.open(root / 'data' / 'dem.tif') as d:
        prof = d.profile
    s = ndimage.gaussian_filter(src.astype(float), 6)
    lab, _ = ndimage.label(src)
    s[lab == 5] *= 0.15
    fp = ndimage.gaussian_filter((rng.random((n, n)) > 0.9995).astype(float), 8) * 30
    hr = s / s.max() + fp + 0.25 * ndimage.gaussian_filter(rng.normal(size=(n, n)), 3)
    pct = ((rankdata(hr.ravel()) - 0.5) / hr.size).reshape(n, n).astype('float32')
    pct[:, :int(n * 0.07)] = -9999
    prof.update(dtype='float32', nodata=-9999)
    (root / 'data' / 'hr').mkdir(exist_ok=True)
    with rasterio.open(root / 'data' / 'hr' / 'prospectivity.tif', 'w', **prof) as o:
        o.write(pct, 1)


@pytest.fixture(scope='module')
def agg_run(tmp_path_factory):
    import geopandas as gpd
    root = tmp_path_factory.mktemp('agg')
    info = make_settings(root / 'data')
    rng = np.random.default_rng(5)
    _hr_standin(root, info, rng)
    src = info['source_mask']
    rr, cc = np.nonzero(src)
    pick = rng.choice(len(rr), 30, replace=False)
    xs = info['x0'] + (cc[pick] + .5) * info['cell']; ys = info['y1'] - (rr[pick] + .5) * info['cell']
    lbl = rng.choice(['Au', 'Au, Cu', 'Au, Cu Zn', 'Cu'], 30, p=[.5, .25, .15, .1])
    gpd.GeoDataFrame(dict(Label=lbl), geometry=gpd.points_from_xy(xs, ys), crs=32620).to_file(root / 'data' / 'known.gpkg')
    layers = [_L('dem', 'dem.tif'), _L('geology', 'geology.gpkg', lith_attr='UNIT'), _L('boundary', 'boundary.geojson'),
              _L('structures', 'faults.gpkg'), _L('occurrences', 'known.gpkg', role='target', value_attr='Label'),
              _L('samples', 'stream_sediments.gpkg', role='target', value_attr='Au_ppb', data_type='Stream sediment',
                 detection_limit=0, cutoff=0),
              _L('samples', 'soils.gpkg', role='target', value_attr='Au_ppb', data_type='Soil', detection_limit=0, cutoff=0),
              _L('hr_result', 'hr/prospectivity.tif')]
    params = catalog.default_params('sourcetrap')
    params.update(bootstrap=10, recovery_tests=0, hybrid_budget=20, test_variants=False, write_report=True)
    rdir = root / 'run'
    res = pipeline.run(rdir, layers, params, 32620, root, 'aggregator', log=lambda *a: None)
    return res, rdir, info, lbl


def test_aggregator_classes_follow_the_limits_and_hold_the_occurrences(agg_run):
    res, rdir, info, lbl = agg_run
    A = res['aggregator']
    assert A and A.get('class_area'), A
    # only labels with gold count: 'Cu' alone is not a gold occurrence
    n_gold = int(sum('Au' in x for x in lbl))
    assert 0 < A['occurrences'] <= n_gold
    z = np.load(rdir / 'work' / 'st_maps.npz')
    H, S, cls = z['agg_hr_pct'], z['agg_st_pct'], z['agg_class']
    ok = np.isfinite(cls) & (cls > 0)
    m, h = A['limits']['medium'], A['limits']['high']
    hp, sp = 100 * H[ok], 100 * S[ok]
    c = cls[ok]
    assert ((c == 5) == ((hp >= h['h']) & (sp >= h['s']))).all()
    assert ((c >= 4) == ((hp >= m['h']) & (sp >= m['s']))).all()
    assert ((c == 3) == ((hp >= m['h']) & (sp < m['s']))).all()
    # the concordant zone is small and holds most of the occurrences
    conc = A['class_area']['Concordant high'] + A['class_area']['Concordant medium-high']
    assert conc / A['common_km2'] < 0.2
    assert A['occ_concordant'] >= 0.7 * A['occurrences']
    assert A['heldout']['ratio'] > 2
    conf = A['confidence']
    assert conf['heldout']['auc'] > 0.8
    # the hard-rock map does not cover the excluded strip: those cells are not assessed
    assert np.isnan(z['agg_class'].reshape(info['n'], info['n'])[:, :3]).all()


def test_aggregator_confidence_ranks_the_planted_sources(agg_run):
    from sklearn.metrics import roc_auc_score
    res, rdir, info, _ = agg_run
    z = np.load(rdir / 'work' / 'st_maps.npz')
    conf = z['agg_confidence']; ok = np.isfinite(conf)
    src = info['source_mask'].ravel()[ok]
    assert roc_auc_score(src, conf[ok]) > 0.9                  # sources no model saw
    halo = res['aggregator']['halo']
    assert halo['width'] in [float(x) for x in catalog.default_params('sourcetrap')['agg_halo_buffers'].split(',')]
    assert np.nanmax(z['agg_halo']) >= 1


def test_aggregator_gis_files_carry_the_crs_and_the_confidence(agg_run):
    import geopandas as gpd
    import rasterio
    res, rdir, _, _ = agg_run
    out = rdir / 'outputs'
    with rasterio.open(out / 'rasters' / 'aggregator.tif') as s:
        assert s.crs.to_epsg() == 32620 and s.count == 14
        assert {'agg_confidence', 'agg_class', 'agg_probability'} <= set(s.descriptions)
    # ranking and probability: two separate maps
    with rasterio.open(out / 'rasters' / 'agg_confidence_rank.tif') as s:
        rk = s.read(1, masked=True)
        assert s.crs.to_epsg() == 32620 and 0 <= rk.min() and rk.max() <= 1
    with rasterio.open(out / 'rasters' / 'agg_probability.tif') as s:
        pr = s.read(1, masked=True)
        assert s.crs.to_epsg() == 32620 and 0 < pr.min() and pr.max() < 1
    PB = res['aggregator']['probability']
    assert PB['method'] and PB['expected'] == pytest.approx(PB['observed'], rel=0.02)
    assert PB['heldout']['n'] > 0 and PB['heldout']['median_lift'] > 1        # left-out occurrences above the base rate
    assert (out / 'tables' / 'agg_probability_calibration.csv').exists()
    assert (out / 'maps' / 'st_agg_probability.png').stat().st_size > 20_000
    with rasterio.open(out / 'rasters' / 'agg_class.tif') as s:
        assert s.crs.to_epsg() == 32620 and s.colormap(1)[5][:3] == (0x7f, 0x00, 0x00)
    for name in ('agg_tiles', 'agg_zones', 'agg_haloes', 'hybrid_subzones'):
        for ext in ('.shp', '.shx', '.dbf', '.prj', '.cpg'):
            assert (out / 'vectors' / f'{name}{ext}').exists(), name + ext
        g = gpd.read_file(out / 'vectors' / f'{name}.shp')
        assert g.crs.to_epsg() == 32620 and len(g), name
    t = gpd.read_file(out / 'vectors' / 'agg_tiles.shp')
    assert {'HR_PCT', 'ST_PCT', 'AGG_CLS', 'CONF', 'CONF_CLS', 'POST', 'BEL', 'DIS', 'UNC', 'PLS', 'D_CONT', 'MULT',
            'HALO', 'LITH', 'PROB', 'PROB_MAX'} <= set(t.columns)
    assert (t['PROB_MAX'] >= t['PROB'] - 1e-12).all()
    assert t['CONF'].between(0, 1).all()
    zs = gpd.read_file(out / 'vectors' / 'agg_zones.shp')
    assert (zs['CLS_MAX'] >= 4).all() and zs['RANK'].is_monotonic_increasing
    sz = gpd.read_file(out / 'vectors' / 'hybrid_subzones.shp')
    assert {'SUBZONE', 'DEPTH', 'SAMPLES', 'SCORE_MEAN', 'ROLE'} <= set(sz.columns)
    assert sz.area.sum() == pytest.approx(sz.union_all().area, rel=1e-6)        # subzones do not overlap
    assert {'PROB_MEAN', 'PROB_MAX', 'PROB_ANY'} <= set(zs.columns)
    # every block, subzone and tile is a square
    for name in ('hybrid_subzones', 'hybrid_blocks', 'agg_tiles', 'hybrid_tiles'):
        g = gpd.read_file(out / 'vectors' / f'{name}.shp')
        b = g.bounds
        w, h = b.maxx - b.minx, b.maxy - b.miny
        assert np.allclose(w, h, rtol=1e-9, atol=1e-6), name
        assert np.allclose(g.area, w * h, rtol=1e-9), name           # axis-aligned squares, not clipped polygons
    for f in ('st_agg_map.png', 'st_agg_confidence.png', 'st_agg_probability.png', 'st_agg_belief.png', 'st_agg_uncertainty.png',
              'st_agg_probability_calibration.png', 'st_agg_analytics.png'):
        assert (out / 'maps' / f).stat().st_size > 20_000, f
    for f in ('agg_limits_search.csv', 'agg_evidence.csv', 'agg_halo_buffers.csv', 'agg_zones.csv', 'hybrid_subzones.csv'):
        assert (out / 'tables' / f).exists(), f
    from docx import Document
    text = '\n'.join(p.text for p in Document(out / 'report' / 'source_pathway_trap_report.docx').paragraphs)
    assert 'Boolean aggregator: hard-rock prospectivity x source tracing' in text
    # hybrid candidates include adaptive subzones when the samples allow
    kinds = {c['kind'] for c in res['hybrid']['final']['candidates']}
    assert 'uniform' in kinds


def test_aggregator_is_skipped_without_a_hard_rock_result(tmp_path):
    from tests.st_synthetic import make
    make(tmp_path / 'data')
    layers = [_L('dem', 'dem.tif'), _L('geology', 'geology.gpkg', lith_attr='UNIT'),
              _L('samples', 'stream_sediments.gpkg', role='target', value_attr='Au_ppb', data_type='Stream sediment',
                 detection_limit=0, cutoff=0)]
    params = catalog.default_params('sourcetrap')
    params.update(bootstrap=10, recovery_tests=0, test_variants=False, write_report=False, hybrid=False)
    res = pipeline.run(tmp_path / 'run', layers, params, 32620, tmp_path, 'no hr', log=lambda *a: None)
    assert 'hard-rock' in res['aggregator']['skipped'].lower()
    assert not (tmp_path / 'run' / 'outputs' / 'rasters' / 'aggregator.tif').exists()


# ------------------------------------------------------------------------------------------ hard-rock -> tracing transfer
HR, ST = '/hardrock-prospectivity', '/source-pathway-trap'


def _hr_app_with_run(tmp_path):
    """A hard-rock project with inputs, a soil layer (numbers) and a labelled occurrence layer, and a finished run
    whose prospectivity map stands in for a full hard-rock run."""
    import geopandas as gpd
    import rasterio
    from flask import Flask
    from alluvial_prospectivity import init_app
    info = make_settings(tmp_path / 'syn')
    syn = tmp_path / 'syn'
    rng = np.random.default_rng(2)
    rr, cc = np.nonzero(info['source_mask'])
    pick = rng.choice(len(rr), 12, replace=False)
    gpd.GeoDataFrame(dict(Label=['Au', 'Au, Cu', 'Au, Cu Zn', 'Cu'] * 3),
                     geometry=gpd.points_from_xy(info['x0'] + (cc[pick] + .5) * info['cell'],
                                                 info['y1'] - (rr[pick] + .5) * info['cell']), crs=32620) \
        .to_file(syn / 'occurrence_labels.gpkg')
    app = Flask('host'); app.secret_key = 't'
    init_app(app, data_dir=tmp_path / 'ap')
    c = app.test_client()
    pid = c.post(HR + '/projects', data=dict(name='Ridge')).headers['Location'].split('/p/')[1].split('/')[0]
    for role, slot, f in [('input', 'boundary', 'boundary.geojson'), ('input', 'geology', 'geology.gpkg'),
                          ('input', 'dem', 'dem.tif'), ('input', 'structures', 'faults.gpkg'),
                          ('target', 'geochem', 'soils.gpkg'), ('target', 'geochem', 'occurrence_labels.gpkg')]:
        with open(syn / f, 'rb') as fh:
            r = c.post(f'{HR}/p/{pid}/upload/{role}/{slot}', data={'file': (fh, f)}, content_type='multipart/form-data',
                       follow_redirects=True)
        assert r.status_code == 200
    hs = app.extensions['hardrock_prospectivity']['store']
    p = hs.get(pid)
    for l in p['layers']:
        if l['slot'] == 'geochem':
            l['settings']['value_attr'] = 'Label' if 'occurrence' in l['name'] else 'Au_ppb'
    hs.save(p)
    # the labelled layer is recognised as categorical on the Data page
    assert 'categorical' in c.get(f'{HR}/p/{pid}/data').get_data(as_text=True).lower()
    # a finished run: its prospectivity map stands in for a full hard-rock run
    run = hs.new_run(hs.get(pid))
    rid = run['id']
    od = hs.rdir(pid, rid) / 'outputs' / 'rasters'; od.mkdir(parents=True)
    with rasterio.open(syn / 'dem.tif') as d:
        prof = d.profile; z = d.read(1).astype('float32')
    prof.update(dtype='float32', nodata=-9999)
    with rasterio.open(od / 'prospectivity.tif', 'w', **prof) as o:
        o.write(((z - z.min()) / np.ptp(z)).astype('float32'), 1)
    hs.update_run(pid, rid, status='done', summary=dict(epsg=32620))
    return app, c, pid, rid


def test_hard_rock_run_is_sent_to_a_linked_tracing_project_and_projects_can_be_deleted(tmp_path):
    app, c, pid, rid = _hr_app_with_run(tmp_path)
    hs = app.extensions['hardrock_prospectivity']['store']
    page = c.get(f'{HR}/p/{pid}/runs/{rid}').get_data(as_text=True)
    assert 'Send to Source-Pathway-Trap' in page
    r = c.post(f'{HR}/p/{pid}/runs/{rid}/to-st', data={})
    assert r.status_code == 302 and ST in r.headers['Location']
    ss = app.extensions['source_pathway_trap']['store']
    st = [ss.get(x['id']) for x in ss.list_projects()]
    assert len(st) == 1 and st[0]['linked_hr']['pid'] == pid and st[0]['params']['epsg'] == 32620
    slots = sorted((l['role'], l['slot']) for l in st[0]['layers'])
    assert ('target', 'samples') in slots and ('target', 'occurrences') in slots and ('input', 'hr_result') in slots
    occ = [l for l in st[0]['layers'] if l['slot'] == 'occurrences'][0]
    assert occ['settings']['value_attr'] == 'Label'
    assert all(str(l.get('imported_from', '')).startswith(f'hardrock:{pid}:') for l in st[0]['layers'])
    assert c.get(f'{ST}/p/{st[0]["id"]}/data').status_code == 200
    # sending again refreshes the same project, it does not pile up copies
    n = len(st[0]['layers'])
    c.post(f'{HR}/p/{pid}/runs/{rid}/to-st', data={})
    st2 = [ss.get(x['id']) for x in ss.list_projects()]
    assert len(st2) == 1 and len(st2[0]['layers']) == n
    # projects can be deleted from both modules
    assert 'Delete' in c.get(f'{ST}/').get_data(as_text=True)
    r = c.post(f'{ST}/p/{st2[0]["id"]}/delete')
    assert r.status_code == 302 and not ss.list_projects()
    r = c.post(f'{HR}/p/{pid}/delete')
    assert r.status_code == 302 and not hs.list_projects()
    assert c.get(f'{HR}/p/{pid}/data').status_code == 404


def test_a_finished_hard_rock_run_can_send_itself_to_the_tracing_module(tmp_path):
    app, c, pid, rid = _hr_app_with_run(tmp_path)
    hs = app.extensions['hardrock_prospectivity']['store']
    lines = []
    app.extensions['hardrock_prospectivity']['jobs']._send_to_st(pid, rid, False, lines.append)
    link = hs.get_run(pid, rid)['st_link']
    ss = app.extensions['source_pathway_trap']['store']
    st = ss.get(link['pid'])
    assert st['linked_hr']['rid'] == rid and link['ready'] == (not link['errors'])
    assert any('created' in x for x in lines)
    # the run page shows where the data went
    assert st['name'] in c.get(f'{HR}/p/{pid}/runs/{rid}').get_data(as_text=True)
    # an unknown module is reported in the log, never raised
    jobs = app.extensions['hardrock_prospectivity']['jobs']
    reg, jobs.registry = jobs.registry, {}
    jobs._send_to_st(pid, rid, False, lines.append)
    jobs.registry = reg
    assert 'not mounted' in lines[-1]
