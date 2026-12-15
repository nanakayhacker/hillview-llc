"""The evidence-tested lithological-contact influence zone of the hard-rock module, and the explainable-AI Word
report: width chosen by the evidence, the out-of-fold test, the decision rules, what adopting the zone changes
in the model data and the stack files, and the report text."""
import copy
import json
import shutil

import numpy as np
import pytest

pytest.importorskip("sklearn")

from alluvial_prospectivity import catalog  # noqa: E402
from alluvial_prospectivity.engine import contacts as CZ  # noqa: E402
from alluvial_prospectivity.engine import data as DATA  # noqa: E402

Q = lambda *a, **k: None


@pytest.fixture(scope='module')
def stack(tmp_path_factory):
    from alluvial_prospectivity.engine.stack import build_stack
    from tests.ap_synthetic import make_hardrock
    tmp = tmp_path_factory.mktemp('cz')
    syn = make_hardrock(tmp / 'syn')
    L = lambda role, slot, fn, **st: dict(role=role, slot=slot, path=str(syn / fn), settings=st, name=fn,
                                         info=dict(kind='raster' if fn.endswith('.tif') else 'vector'))
    layers = [L('input', 'boundary', 'boundary.geojson'), L('input', 'geology', 'geology.gpkg', lith_attr='UNIT'),
              L('input', 'dem', 'dem.tif'), L('input', 'structures', 'faults.gpkg'),
              L('target', 'geochem', 'soil_geochem.gpkg', value_attr='Au_ppb', cutoff=10.0, below_is_negative=True)]
    p = dict(catalog.default_params(catalog.HARDROCK), cell=25.0, mode=catalog.HARDROCK)
    build_stack(layers, p, 32620, tmp, tmp / 'work', log=Q)
    return tmp / 'work', p


def _load(stack, tmp_path):
    work, p = stack
    w = tmp_path / 'work'; shutil.copytree(work, w)                 # apply() rewrites the stack files
    return DATA.load(w, p, log=Q), p, w


def _relabel(d, p, pos, neg):
    """Replace the labels (the zone test only needs labels, blocks and folds)."""
    d = copy.copy(d)
    d.lab = np.r_[pos, neg]; d.y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    d.kind = np.array(['positive'] * len(pos) + ['pseudo'] * len(neg))
    DATA.choose_blocks(d, p, log=Q)
    return d, DATA.spatial_folds(d, np.arange(len(d.lab)), d.outer_k, 1000)


def test_the_hardrock_score_records_its_contact_component(stack, tmp_path):
    d, p, _ = _load(stack, tmp_path)
    hr = d.meta['hardrock']
    assert hr['contact_component'] and hr['score_components'] >= 3
    assert 'contact_band' in d.ev and 'dist_contact' in d.names


def test_scan_membership_and_heuristic_are_well_behaved():
    rng = np.random.default_rng(0)
    dist = rng.uniform(0, 2000, 20000)
    pos = np.r_[np.flatnonzero(dist < 150)[:80], np.flatnonzero(dist > 150)[:20]]
    widths = CZ.candidate_widths(dist, 25.0)
    assert widths and all(CZ.MIN_AREA <= np.mean(dist <= w) <= CZ.MAX_AREA for w in widths)
    b = CZ.best(CZ.scan(dist, pos, widths))
    assert 100 <= b['width_m'] <= 200 and b['C'] > 0 and b['studC'] > 5
    m, m_cls, wp = CZ.membership(CZ.zone_classes(dist, b['width_m']), pos)
    assert m_cls[0] == 1.0 and m_cls[2] < .5 and m.min() >= CZ.MEMBER_FLOOR        # the evidence sets the strength
    S0 = rng.uniform(.01, 1, 20000)
    from scipy.stats import spearmanr
    assert spearmanr(S0, CZ.heuristic(S0, np.ones_like(S0), 4)).correlation > .9999  # a flat membership keeps the ranks
    S1 = CZ.heuristic(S0, m, 4)
    assert np.all(S1[m == 1] >= S0[m == 1] - 1e-12) and np.all(S1 <= 1)             # the zone only lifts its own cells


def test_a_strong_contact_signal_is_supported_and_adopted(stack, tmp_path):
    d, p, _ = _load(stack, tmp_path)
    dist = d.Xraw[:, d.names.index('dist_contact')]
    rng = np.random.default_rng(3)
    near, far = np.flatnonzero(dist <= 60), np.flatnonzero(dist > 300)
    d2, folds = _relabel(d, p, rng.choice(near, 70, replace=False), rng.choice(far, 140, replace=False))
    S, st = CZ.assess(d2, dict(p, contact_zone='auto'), folds, 0, log=Q)
    assert S['supported'], S['reasons']
    assert S['oof']['p'] < .05 and S['oof']['folds_with_lift'] * 2 >= S['oof']['folds_total']
    assert S['width_m'] <= 150 and S['classes'][0]['membership'] == 1.0 and S['classes'][2]['membership'] < .5
    assert S['adopted'] == (not S['negative'] and not S['exaggerated'])
    assert S['adopted'], S['decision']
    lenses = {r['lens'] for r in S['impact']}
    assert lenses == {l for _, l in CZ.LENSES}                                       # all three lenses measured
    assert st is not None and len(st['S1']) == len(d.cells)


def test_no_contact_signal_keeps_the_default_heuristics(stack, tmp_path):
    d, p, _ = _load(stack, tmp_path)
    dist = d.Xraw[:, d.names.index('dist_contact')]
    rng = np.random.default_rng(4)
    far = np.flatnonzero(dist > np.quantile(dist, .7)); near = np.flatnonzero(dist <= np.quantile(dist, .7))
    d2, folds = _relabel(d, p, rng.choice(far, 60, replace=False), rng.choice(near, 120, replace=False))
    S, st = CZ.assess(d2, dict(p, contact_zone='auto'), folds, 0, log=Q)
    assert not S['supported'] and not S['adopted']
    assert 'default hard-rock heuristics' in S['decision']
    S, _ = CZ.assess(d2, dict(p, contact_zone='off'), folds, 0, log=Q)
    assert not S['tested'] and not S['adopted'] and 'Switched off' in S['decision']


def test_always_adopts_whatever_the_test_says_and_reports_why(stack, tmp_path):
    d, p, _ = _load(stack, tmp_path)
    folds = DATA.spatial_folds(d, np.arange(len(d.lab)), d.outer_k, 1000)
    S, st = CZ.assess(d, dict(p, contact_zone='always'), folds, 0, log=Q)
    assert S['tested'] and S['adopted'] and st is not None
    assert S['reasons'] == [] or 'checks found' in S['decision']


def test_very_negative_or_exaggerated_impact_keeps_the_default(stack, tmp_path):
    d, p, _ = _load(stack, tmp_path)
    dist = d.Xraw[:, d.names.index('dist_contact')]
    rng = np.random.default_rng(3)
    d2, folds = _relabel(d, p, rng.choice(np.flatnonzero(dist <= 60), 70, replace=False),
                         rng.choice(np.flatnonzero(dist > 300), 140, replace=False))
    # a negative tolerance makes any change count as a loss; a negative margin makes any concentration exaggerated
    S, _ = CZ.assess(d2, dict(p, contact_zone='auto', contact_zone_tolerance=-1.0), folds, 0, log=Q)
    assert S['supported'] and S['negative'] and not S['adopted'] and 'very negative' in S['decision']
    S, _ = CZ.assess(d2, dict(p, contact_zone='auto', contact_zone_exaggeration=-1.0), folds, 0, log=Q)
    assert S['supported'] and not S['adopted'] and (S['exaggerated'] or S['negative'])


def test_adopting_the_zone_rewrites_model_data_and_stack_consistently(stack, tmp_path):
    import rasterio
    d, p, w = _load(stack, tmp_path)
    folds = DATA.spatial_folds(d, np.arange(len(d.lab)), d.outer_k, 1000)
    S, st = CZ.assess(d, dict(p, contact_zone='always'), folds, 0, log=Q)
    CZ.apply(d, st, w, True)
    j = d.names.index('hardrock_score')
    assert np.allclose(d.Xraw[:, j], st['S1']) and abs(d.Xs[:, j].mean()) < 1e-9 and abs(d.Xs[:, j].std() - 1) < 1e-9
    assert np.allclose(d.cube[d.rc[:, 0] + d.R, d.rc[:, 1] + d.R, j], d.Xs[:, j], atol=1e-6)
    assert 'contact_zone' in d.ev and 'contact_band' not in d.ev and len(d.ev_labels['contact_zone']) == 3
    with rasterio.open(w / 'input_stack.tif') as s:
        assert np.allclose(s.read(j + 1).ravel()[d.cells], st['S1'], atol=1e-6)
    aux = np.load(w / 'stack_aux.npz')
    assert 'ev_contact_zone' in aux.files and 'ev_contact_band' not in aux.files
    assert np.array_equal(aux['ev_contact_zone'].ravel()[d.cells], d.ev['contact_zone'])
    meta = json.loads((w / 'stack_meta.json').read_text())
    assert 'contact_zone' in meta['evidence'] and 'contact_band' not in meta['evidence']
    d2 = DATA.load(w, p, log=Q)                                     # a reload sees exactly the adopted data
    assert np.allclose(d2.Xraw[:, j], st['S1'], atol=1e-6) and np.array_equal(d2.ev['contact_zone'], d.ev['contact_zone'])
    Z = np.load(w / 'contact_zone.npz')
    assert bool(Z['adopted']) and set(np.unique(Z['zone'][Z['zone'] >= 0])) <= {0, 1, 2}


def test_not_adopted_leaves_the_stack_untouched(stack, tmp_path):
    d, p, w = _load(stack, tmp_path)
    before = (w / 'input_stack.tif').read_bytes(), dict(np.load(w / 'stack_aux.npz'))
    folds = DATA.spatial_folds(d, np.arange(len(d.lab)), d.outer_k, 1000)
    S, st = CZ.assess(d, dict(p, contact_zone='always'), folds, 0, log=Q)
    CZ.apply(d, st, w, False)
    assert (w / 'input_stack.tif').read_bytes() == before[0] and 'contact_band' in d.ev
    assert (w / 'contact_zone.npz').exists() and not bool(np.load(w / 'contact_zone.npz')['adopted'])


# ------------------------------------------------------------------------------------------ reports
def test_report_text_keeps_layer_conditions():
    from alluvial_prospectivity import report
    assert report._markup('d <= 108 & e > 2 <b>x</b><br/>') == 'd &lt;= 108 &amp; e &gt; 2 <b>x</b><br/>'
    assert report._plain('<b>d <= 108; e > 1.7</b>') == 'd <= 108; e > 1.7'


def test_xai_word_narrative():
    from alluvial_prospectivity import xai_report as XR
    row = dict(player='dist_contact', direction=-.9, effect=dict(kind='continuous', crossovers=[600.0], bins=[
        dict(lo=0, hi=150, n=20, mean_shap=.12), dict(lo=150, hi=600, n=20, mean_shap=.01),
        dict(lo=600, hi=2000, n=20, mean_shap=-.08)]))
    t = XR.effect_text(row, 'percentile')
    assert t.startswith('Lower dist_contact raises') and '0 to 150' in t and '600 to 2,000' in t and 'near 600' in t
    cat = dict(player='Lithology', direction=float('nan'), effect=dict(kind='categorical', categories=[
        dict(label='Greenstone', n=5, mean_shap=.05), dict(label='Granite', n=5, mean_shap=-.04)]))
    assert 'Greenstone' in XR.effect_text(cat, 'Au_ppb') and 'lowers it most where it is Granite' in XR.effect_text(cat, 'Au_ppb')
    assert XR._change(dict(player='dem', before='dem = 219', after='dem = 232', before_value=219.0, after_value=232.0)) == 'dem from 219 to 232'
    assert XR._change(dict(player='Lithology', before='Lithology = Granite', after='Lithology = Greenstone')) == \
        'Lithology from Granite to Greenstone'
    assert XR._num(-1.39e-15) == '0' and XR._xy(502190.4, 797610.6) == '502190, 797611'


def test_report_handles_a_tested_zone_with_no_supported_width(tmp_path):
    """Regression: 'KeyError: width_m' at the end of a hard-rock run when no contact buffer held more positives
    than its area share (the zone is tested, but there is no width)."""
    from alluvial_prospectivity import report
    cz = dict(mode='auto', tested=True, supported=False, adopted=False,
              decision='No contact buffer holds more positives than its area share.',
              reasons=['no buffer width with a positive contrast'],
              scan=[dict(width_m=50.0, area_pct=8.0, positives_in=0, positives=12, Wplus=-1.0, Wminus=.1, C=-1.1, studC=-.9)])
    B = report.contact_zone_blocks(dict(contact_zone=cz), tmp_path)
    tables = [b for b in B if b[0] == 'table']
    assert tables and tables[0][1][0] == 'Buffer width (m)' and tables[0][2][0][2] == '0 of 12'
    assert any(b[0] == 'bullets' for b in B)
