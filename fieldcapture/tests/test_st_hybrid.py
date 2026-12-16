"""Hybrid model of the Source-Pathway-Trap module: weights of evidence, evidential belief functions, metaheuristic
optimisation on spatial blocks, per-block factor analysis, and its CRS-tagged raster and shapefile outputs.

The formula tests check the arithmetic against hand calculations; the run tests check that the hybrid finds planted
sources that no model saw, that its comparisons are stated as measured, and that every GIS file carries the CRS."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("geopandas")

from alluvial_prospectivity import catalog  # noqa: E402
from alluvial_prospectivity.sourcetrap import hybrid, pipeline  # noqa: E402

from tests.st_synthetic import make_settings  # noqa: E402


# ------------------------------------------------------------------------------------------ formulas
def test_weighted_rank_is_the_mid_rank_share_of_cells():
    v = np.array([3.0, 1.0, 2.0, 2.0]); w = np.array([1.0, 2.0, 1.0, 4.0])
    r = hybrid._wrank(v, w)
    # cells sorted: value 1 (2 cells), value 2 (5 cells, tied), value 3 (1 cell); total 8
    assert r[1] == pytest.approx(1 / 8)            # (0 + 2) / 2 / 8
    assert r[2] == r[3] == pytest.approx(4.5 / 8)  # 2 below + half of 5
    assert r[0] == pytest.approx(7.5 / 8)


def test_dempster_combination_and_discounting_match_hand_calculation():
    tab = dict(lz=np.zeros(1), Wc=np.zeros((1, 2)), Bc=np.array([[0.6, 0.5]]), Dc=np.array([[0.1, 0.2]]))
    _, B, D, U = hybrid.combo_scores(tab, np.array([1.0, 1.0]))
    b1, d1, u1, b2, d2, u2 = 0.6, 0.1, 0.3, 0.5, 0.2, 0.3
    beta = 1 - b1 * d2 - d1 * b2
    assert B[0] == pytest.approx((b1 * b2 + b1 * u2 + b2 * u1) / beta)
    assert D[0] == pytest.approx((d1 * d2 + d1 * u2 + d2 * u1) / beta)
    assert U[0] == pytest.approx(u1 * u2 / beta)
    assert B[0] + D[0] + U[0] == pytest.approx(1.0)
    # reliability 0 removes a layer: the result is the other layer alone
    _, B0, D0, U0 = hybrid.combo_scores(tab, np.array([1.0, 0.0]))
    assert (B0[0], D0[0], U0[0]) == pytest.approx((b1, d1, u1))


def test_rank_biserial_is_twice_the_auc_minus_one():
    o = np.array([1, 2, 3, 4, 50, 60.0]); thr = 40
    assert hybrid._metric(np.arange(6.0), o, thr, 'anomaly') == pytest.approx(1.0)
    assert hybrid._metric(-np.arange(6.0), o, thr, 'anomaly') == pytest.approx(-1.0)
    p = np.array([5, 1, 2, 3, 4, 6.0])         # one background sample ranked above one anomalous one
    # anomalous: idx 4, 5 (p 4, 6); background p 5, 1, 2, 3 -> pairs won: 3 + 4 = 7 of 8 -> AUC 7/8
    assert hybrid._metric(p, o, 5.5, 'anomaly') == pytest.approx(2 * 7 / 8 - 1)


def test_block_weights_are_pulled_to_the_regional_ones_where_a_block_has_no_samples():
    from types import SimpleNamespace
    H = SimpleNamespace(nL=1, K=np.array([2]))
    C = dict(nblk=2, ncombo=4, cblock=np.array([0, 0, 1, 1]), ccls=np.array([[0], [1], [0], [1]]))
    Nc = np.array([100.0, 100.0, 0.0, 0.0])          # block 1 holds no training ground
    Dc = np.array([2.0, 30.0, 0.0, 0.0])             # in block 0, class 1 holds most of the source ground
    t = hybrid.State._tables(H, C, Nc, Dc)
    Wb = t['W_block'][0]['W']
    assert np.allclose(Wb[1], t['W_global'][0])     # no data: exactly the regional weights
    pD = np.array([2, 30.0]) / 32; pN = np.array([98, 70.0]) / 168
    assert Wb[0][1] > 0 > Wb[0][0]
    assert abs(Wb[0][1] - np.log(pD[1] / pN[1])) < 0.25          # many data: close to the block's own ratio
    B, D = t['W_block'][0]['Bel'], t['W_block'][0]['Dis']
    assert np.allclose(B.sum(1), 1) and np.allclose(D.sum(1), 1) and (1 - B - D >= -1e-12).all()
    # class 0 declared missing (unmapped): weight 0, no belief or disbelief, the rest still normalised
    H.missing = [0]
    t = hybrid.State._tables(H, C, Nc, Dc)
    assert (t['W_block'][0]['W'][:, 0] == 0).all() and t['W_global'][0][0] == 0
    assert (t['W_block'][0]['Bel'][:, 0] == 0).all() and (t['W_block'][0]['Dis'][:, 0] == 0).all()
    assert (t['W_block'][0]['Bel'].sum(1) <= 1 + 1e-9).all() and (t['W_block'][0]['Bel'][:, 1] > 0).all()


def test_factor_analysis_finds_the_variable_that_goes_with_gold():
    from scipy.stats import t as tdist
    rng = np.random.default_rng(1)
    n = 60
    f1 = rng.normal(size=n); noise = rng.normal(size=n)
    gold = np.exp(1.5 * f1 + 0.5 * rng.normal(size=n))
    out = hybrid._factor_analysis(gold, {'Structures (favourability)': f1 + 0.1 * rng.normal(size=n),
                                         'Terrain (favourability)': noise}, tdist)
    ev = [e['eigenvalue'] for e in out['eigen']]
    assert all(e >= 0 for e in ev) and sum(ev) == pytest.approx(3, abs=1e-6)     # trace of a 3 x 3 correlation matrix
    assert out['associative_factor']['with_gold'] == ['Structures (favourability)']
    part = {d['factor']: d for d in out['partial']}
    assert part['Structures (favourability)']['partial'] > 0.6 and part['Structures (favourability)']['p'] < 0.001
    assert abs(part['Terrain (favourability)']['partial']) < 0.3


# ------------------------------------------------------------------------------------------ a run with two settings
def _L(slot, fn, role='input', **s):
    return dict(id=slot + fn, role=role, slot=slot, name=fn, path=f'data/{fn}', info={}, settings=s)


@pytest.fixture(scope='module')
def settings_run(tmp_path_factory):
    root = tmp_path_factory.mktemp('hyb')
    info = make_settings(root / 'data')
    layers = [_L('dem', 'dem.tif'), _L('geology', 'geology.gpkg', lith_attr='UNIT'), _L('boundary', 'boundary.geojson'),
              _L('structures', 'faults.gpkg'), _L('occurrences', 'occurrences.gpkg', role='target'),
              _L('samples', 'stream_sediments.gpkg', role='target', value_attr='Au_ppb', data_type='Stream sediment',
                 detection_limit=0, cutoff=0),
              _L('samples', 'soils.gpkg', role='target', value_attr='Au_ppb', data_type='Soil', detection_limit=0, cutoff=0)]
    params = catalog.default_params('sourcetrap')
    params.update(bootstrap=20, recovery_tests=20, hybrid_budget=40, test_variants=False, write_report=True)
    rdir = root / 'run'
    res = pipeline.run(rdir, layers, params, 32620, root, 'two settings', log=lambda *a: None)
    return res, rdir, info


def test_hybrid_finds_planted_sources_better_than_its_parts(settings_run):
    from sklearn.metrics import roc_auc_score
    res, rdir, info = settings_run
    z = np.load(rdir / 'work' / 'st_maps.npz')
    src = info['source_mask'].ravel()
    auc = {k: roc_auc_score(src, z[k].ravel()) for k in ('hybrid_score', 'prior', 'hybrid_data_p')}
    # the planted sources were never seen by any model: they are an independent check
    assert auc['hybrid_score'] > 0.93
    assert auc['hybrid_score'] > auc['hybrid_data_p'] and auc['hybrid_score'] > auc['prior'] - 0.01
    h = res['hybrid']
    assert h['occurrences']['n'] == 5


def test_hybrid_comparisons_are_stated_as_measured(settings_run):
    h = settings_run[0]['hybrid']
    c = h['compare']['data']
    expect = ('better than the unmixing alone' if c['lo'] > 0 else 'worse than the unmixing alone' if c['hi'] < 0
              else 'not distinguishable from the unmixing alone')
    assert h['verdict'] == expect
    for k in ('hybrid', 'data', 'idw', 'prior', 'wofe', 'ebf', 'equal'):
        assert k in h['cv'] and len(h['cv'][k]['folds']) == h['n_folds']
    # the optimiser of every outer fold is the one with the best inner score
    for r in h['outer']:
        assert r['inner'][r['optimiser']] == max(r['inner'].values())
    assert h['final']['inner'][h['final']['optimiser']] == max(h['final']['inner'].values())
    # block analysis: strength follows rho; deeper analysis only for moderate and high
    for r in h['blocks_analysis']['rows']:
        if r.get('rho') is not None:
            assert r['strength'] == hybrid._strength(r['rho'])
            assert ('factors' in r) == (r['strength'] in ('high', 'moderate'))
    assert any(t.startswith('Cross-validated on') for t in h['interpretation'])


def test_hybrid_rasters_and_shapefiles_carry_the_crs(settings_run):
    import geopandas as gpd
    import rasterio
    res, rdir, _ = settings_run
    out = rdir / 'outputs'
    with rasterio.open(out / 'rasters' / 'hybrid_prospectivity.tif') as s:
        assert s.crs.to_epsg() == 32620 and s.count == 9
        assert s.descriptions[0] == 'hybrid_score' and s.descriptions[1] == 'hybrid_class'
        a = s.read(1, masked=True)
        assert 0 <= a.min() and a.max() <= 1
    with rasterio.open(out / 'rasters' / 'hybrid_class.tif') as s:
        assert s.crs.to_epsg() == 32620 and s.colormap(1)[5][:3] == (0xb1, 0x00, 0x26)
        c = s.read(1)
        share = (c == 5).sum() / (c > 0).sum()
        assert 0.01 < share < 0.04                               # the top 2% of the area, give or take ties
    for name in ('hybrid_tiles', 'hybrid_blocks'):
        for ext in ('.shp', '.shx', '.dbf', '.prj', '.cpg'):
            assert (out / 'vectors' / f'{name}{ext}').exists(), name + ext
        g = gpd.read_file(out / 'vectors' / f'{name}.shp')
        assert g.crs.to_epsg() == 32620 and len(g)
    t = gpd.read_file(out / 'vectors' / 'hybrid_tiles.shp')
    assert {'HYB_MEAN', 'HYB_MAX', 'CLS_MAX', 'WOFE', 'BEL', 'DIS', 'UNC', 'PLS', 'BLOCK'} <= set(t.columns)
    w = t.geometry.bounds
    side = res['hybrid']['tiles']['size_m']
    assert np.allclose((w.maxx - w.minx).median(), side) and np.allclose((w.maxy - w.miny).median(), side)   # square tiles
    for f in ('st_hybrid_map.png', 'st_hybrid_wofe.png', 'st_hybrid_belief.png', 'st_hybrid_uncertainty.png', 'st_hybrid_cv.png', 'st_hybrid_blocks.png', 'st_hybrid_weights.png'):
        assert (out / 'maps' / f).stat().st_size > 20_000, f
    for f in ('hybrid_cv.csv', 'hybrid_folds.csv', 'hybrid_evidence_weights.csv', 'hybrid_blocks.csv', 'hybrid_convergence.csv'):
        assert (out / 'tables' / f).exists(), f
    man = json.loads((rdir / 'web' / 'layers.json').read_text())
    assert {'hybrid_class', 'hybrid_score', 'ebf_belief'} <= {r['key'] for r in man['rasters']}
    assert 'hybrid_blocks' in {v['key'] for v in man['vectors']}
    from docx import Document
    text = '\n'.join(p.text for p in Document(out / 'report' / 'source_pathway_trap_report.docx').paragraphs)
    assert 'Hybrid model: weights of evidence, belief functions and metaheuristics' in text
    assert 'not causation' in text


def test_hybrid_can_be_switched_off(tmp_path):
    from tests.st_synthetic import make
    info = make(tmp_path / 'data')
    layers = [_L('dem', 'dem.tif'), _L('geology', 'geology.gpkg', lith_attr='UNIT'),
              _L('samples', 'stream_sediments.gpkg', role='target', value_attr='Au_ppb', data_type='Stream sediment',
                 detection_limit=0, cutoff=0)]
    params = catalog.default_params('sourcetrap')
    params.update(bootstrap=10, recovery_tests=0, test_variants=False, write_report=False, hybrid=False)
    res = pipeline.run(tmp_path / 'run', layers, params, 32620, tmp_path, 'off', log=lambda *a: None)
    assert res['hybrid'] is None and 'hybrid_score' not in np.load(tmp_path / 'run' / 'work' / 'st_maps.npz')
    assert not (tmp_path / 'run' / 'outputs' / 'rasters' / 'hybrid_prospectivity.tif').exists()


# ------------------------------------------------------------------------------------------ geology off the grid
def test_classed_evidence_keeps_only_the_units_on_the_grid():
    from alluvial_prospectivity.sourcetrap.geomorph import classed_evidence
    dom = np.ones((20, 20), bool)
    gcode = {'granite': 1, 'basalt': 2, 'shale': 3}
    none = classed_evidence({}, {}, {}, np.zeros((20, 20), np.int32), gcode, dom, {})       # regional map off the grid
    assert not [e for e in none if e['key'] == 'lithology']
    part = np.zeros((20, 20), np.int32); part[:, :8] = 2; part[:, 8:12] = 3               # unit 1 (largest) absent
    ev = [e for e in classed_evidence({}, {}, {}, part, gcode, dom, {}) if e['key'] == 'lithology'][0]
    assert ev['labels'] == ['unmapped', 'basalt', 'shale']
    assert set(np.unique(ev['codes'])) == {0, 1, 2}


@pytest.mark.parametrize('where', ['off the grid', 'part of the grid'])
def test_run_survives_geology_that_misses_the_grid(tmp_path, where):
    """A regional geology map carried from a hard-rock run may not reach the tracing grid (or only part of it): the
    run must go on with the structures and the terrain, and say so, instead of failing in the evidence classes."""
    import geopandas as gpd
    from shapely import affinity
    from tests.st_synthetic import make
    make(tmp_path / 'data')
    g = gpd.read_file(tmp_path / 'data' / 'geology.gpkg')
    if where == 'off the grid':
        g['geometry'] = g.geometry.apply(lambda x: affinity.translate(x, 200_000, 0))
    else:
        g = g.iloc[1:]                                         # the largest unit is not mapped
    g.to_file(tmp_path / 'data' / 'geology.gpkg')
    layers = [_L('dem', 'dem.tif'), _L('geology', 'geology.gpkg', lith_attr='UNIT'),
              _L('boundary', 'boundary.geojson'), _L('structures', 'faults.gpkg'),
              _L('samples', 'stream_sediments.gpkg', role='target', value_attr='Au_ppb', data_type='Stream sediment',
                 detection_limit=0, cutoff=0)]
    params = catalog.default_params('sourcetrap')
    params.update(bootstrap=10, recovery_tests=0, test_variants=False, write_report=False, hybrid_budget=12)
    msgs = []
    res = pipeline.run(tmp_path / 'run', layers, params, 32620, tmp_path, 'geology', log=lambda *a: msgs.append(' '.join(map(str, a))))
    assert res['hybrid'] is not None
    text = ' '.join(msgs)
    if where == 'off the grid':
        assert 'covers no cell of the grid' in text
        prior = [m for m in msgs if m.startswith('Plausibility prior')][0]
        assert 'contacts' not in prior and 'structures' in prior
    else:
        assert 'covers no cell' not in text


@pytest.mark.parametrize('case', ['as declared', 'wrong zone', 'wrong hemisphere', 'degrees tagged as metres',
                                  'swapped axes', 'no prj', 'another area'])
def test_crsfit_realigns_a_layer_with_a_wrong_or_missing_crs(tmp_path, case):
    """engine.crsfit: the coordinates of a layer with a wrong or missing CRS are tried in the usual alternatives and
    put back on the grid; a layer that is really somewhere else is not forced onto it."""
    import geopandas as gpd
    import shapely
    from alluvial_prospectivity.engine import crsfit
    ref = (500000.0, 796250.0, 503750.0, 800000.0)
    g = gpd.GeoDataFrame(dict(UNIT=['a', 'b']), geometry=[shapely.box(500100, 796400, 501800, 799800),
                                                           shapely.box(501800, 796400, 503600, 799800)], crs=32620)
    truth = g.copy()
    path = tmp_path / 'geo.shp'
    if case == 'wrong zone':
        g = g.set_crs(32621, allow_override=True)
    elif case == 'wrong hemisphere':
        g = g.set_crs(32720, allow_override=True)
    elif case == 'degrees tagged as metres':
        g = g.to_crs(4326).set_crs(32620, allow_override=True)
    elif case == 'swapped axes':
        g['geometry'] = shapely.transform(g.geometry.values, lambda c: c[:, ::-1])
    elif case == 'another area':
        g['geometry'] = g.geometry.translate(300_000, 0)
    g.to_file(path)
    if case == 'no prj':
        path.with_suffix('.prj').unlink()
    out, info = crsfit.fit(path, 32620, ref)
    if case == 'another area':
        assert info['status'] == 'no fit'
        return
    assert info['status'] == ('as declared' if case == 'as declared' else 'realigned'), info
    assert out.crs.to_epsg() == 32620
    assert out.geometry.union_all().symmetric_difference(truth.geometry.union_all()).area < 0.01 * truth.area.sum()


def test_run_realigns_geology_with_a_wrong_utm_zone(tmp_path):
    """The geology of a hard-rock run carried to the tracing module with a .prj naming the wrong UTM zone misses the
    grid; the run realigns it to the run CRS, says so, and the prior uses the contacts again."""
    import geopandas as gpd
    from tests.st_synthetic import make
    make(tmp_path / 'data')
    g = gpd.read_file(tmp_path / 'data' / 'geology.gpkg').set_crs(32621, allow_override=True)
    g.to_file(tmp_path / 'data' / 'geology.gpkg')
    layers = [_L('dem', 'dem.tif'), _L('geology', 'geology.gpkg', lith_attr='UNIT'),
              _L('boundary', 'boundary.geojson'), _L('structures', 'faults.gpkg'),
              _L('samples', 'stream_sediments.gpkg', role='target', value_attr='Au_ppb', data_type='Stream sediment',
                 detection_limit=0, cutoff=0)]
    params = catalog.default_params('sourcetrap')
    params.update(bootstrap=10, recovery_tests=0, test_variants=False, write_report=False, hybrid_budget=12)
    msgs = []
    pipeline.run(tmp_path / 'run', layers, params, 32620, tmp_path, 'geology', log=lambda *a: msgs.append(' '.join(map(str, a))))
    text = ' '.join(msgs)
    assert 'realigned' in text and 'covers no cell' not in text
    prior = [m for m in msgs if m.startswith('Plausibility prior')][0]
    assert 'contacts' in prior
    assert (tmp_path / 'run' / 'work' / 'geology_realigned.gpkg').exists()
