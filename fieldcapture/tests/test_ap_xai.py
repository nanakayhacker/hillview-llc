"""Explainable AI for the prospectivity modules: Kernel SHAP against brute-force Shapley values, the rebuilt predictor
against the map for every algorithm and input set, LIME, counterfactuals, Mondrian conformal coverage, the grade
regression and its conformal intervals."""
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")

from alluvial_prospectivity import catalog  # noqa: E402
from alluvial_prospectivity.engine import cv as CV  # noqa: E402
from alluvial_prospectivity.engine import xai  # noqa: E402


# ------------------------------------------------------------------------------------------ Kernel SHAP core
def _brute(v, P):
    phi = np.zeros(P)
    for i in range(P):
        others = [j for j in range(P) if j != i]
        for r in range(P):
            for S in itertools.combinations(others, r):
                z = np.zeros(P, bool); z[list(S)] = True; zi = z.copy(); zi[i] = True
                phi[i] += math.factorial(r) * math.factorial(P - r - 1) / math.factorial(P) * (v(zi) - v(z))
    return phi


@pytest.mark.parametrize('P,n', [(1, 10), (2, 10), (4, 100), (7, 2048), (12, 900)])
def test_kernel_shap_matches_brute_force_shapley_values(P, n):
    rng = np.random.default_rng(P)
    a = rng.normal(size=P); B = rng.normal(size=(P, P)) * .3
    f = lambda X: X @ a + np.einsum('ni,ij,nj->n', X, B, X)
    x = rng.normal(size=P); bg = rng.normal(size=(6, P)); bw = rng.random(6); bw /= bw.sum()
    v = lambda z: float(np.sum(bw * f(np.where(z, x, bg))))
    Z, w, exact = xai.coalitions(P, n, 3)
    if P == 1:
        phi = xai.solve_shap(np.zeros((0, 1), bool), np.zeros(0), np.zeros((1, 0, 1)), np.array([[v(np.ones(1, bool))]]),
                             np.array([v(np.zeros(1, bool))]))[0, 0]
    else:
        assert abs(w.sum() - 1) < 1e-9 and not (Z.all(1) | ~Z.any(1)).any()
        vals = np.array([v(z) for z in Z])[None, :, None]
        phi = xai.solve_shap(Z, w, vals, np.array([[v(np.ones(P, bool))]]), np.array([v(np.zeros(P, bool))]))[0, 0]
    ref = _brute(v, P)
    assert np.allclose(phi, ref, atol=1e-6), (phi, ref)
    assert abs(phi.sum() - (v(np.ones(P, bool)) - v(np.zeros(P, bool)))) < 1e-9        # efficiency, exactly


def test_coalition_sampling_is_paired_and_bounded():
    Z, w, exact = xai.coalitions(25, 400, 0)
    assert not exact and len(Z) <= 420 and abs(w.sum() - 1) < 1e-9
    keys = {z.tobytes() for z in Z}
    assert all((~z).tobytes() in keys for z in Z)                                         # every coalition has its complement


# ------------------------------------------------------------------------------------------ conformal
def test_mondrian_conformal_has_its_nominal_coverage():
    rng = np.random.default_rng(0)
    n = 4000; y = (rng.random(n) < .3).astype(int)
    s = np.clip(np.where(y == 1, rng.normal(.75, .15, n), rng.normal(.4, .2, n)), 0, 1)
    cal, te = np.arange(n) < 2000, np.arange(n) >= 2000
    for c in (.8, .9, .95):
        p1, p0, sets = xai.conformal_classification(y[cal], s[cal], s[te], c)
        assert abs(np.mean(p1[y[te] == 1] > 1 - c) - c) < .04                             # positives covered at c
        assert abs(np.mean(p0[y[te] == 0] > 1 - c) - c) < .04                             # background covered at c
        assert set(np.unique(sets)) <= {0, 1, 2, 3}
    fold = rng.integers(0, 5, n)
    rows = xai.conformal_class_coverage(y, s, fold)
    for r in rows:
        assert abs(r['coverage_positive'] - r['confidence']) < .05 and abs(r['coverage_background'] - r['confidence']) < .05


def test_percentile_mapper_reproduces_the_map_ranks():
    rng = np.random.default_rng(1)
    s = np.round(rng.normal(size=500), 2)                                                 # with ties
    assert np.allclose(xai.Pct(s)(s), CV.pct_rank(s))


# ------------------------------------------------------------------------------------------ on a real stack
@pytest.fixture(scope='module')
def data(tmp_path_factory):
    from alluvial_prospectivity.engine import data as DATA
    from alluvial_prospectivity.engine import features as F
    from alluvial_prospectivity.engine.stack import build_stack
    from tests.ap_synthetic import make
    tmp = tmp_path_factory.mktemp('xai')
    syn = make(tmp / 'syn', n=80, cell=30.0)
    L = lambda role, slot, fn, **st: dict(role=role, slot=slot, path=str(syn / fn), settings=st, name=fn,
                                         info=dict(kind='raster' if fn.endswith('.tif') else 'vector'))
    layers = [L('input', 'boundary', 'boundary.geojson'), L('input', 'geology', 'geology.gpkg', lith_attr='UNIT'),
              L('input', 'dem', 'dem.tif'), L('input', 'structures', 'faults.gpkg'),
              L('target', 'geochem', 'soil_geochem.gpkg', value_attr='Au_ppb', cutoff=10.0, below_is_negative=True)]
    p = dict(catalog.default_params(), cell=30.0)
    build_stack(layers, p, 32620, tmp, tmp / 'work', log=lambda *a: None)
    d = DATA.load(tmp / 'work', p, log=lambda *a: None)
    F.train_autoencoders(d, 2, 0, log=lambda *a: None)
    return d, p


def _final(d, cfg, seed=7):
    from alluvial_prospectivity.engine import models as M
    rows = np.arange(len(d.lab))
    model, tabs = M.fit_model(d, cfg, rows, seed)
    s = M.predict_cells(d, cfg, model, tabs, np.arange(len(d.cells)))
    return dict(cfg=cfg, model=model, tabs=tabs, scores=s, pct=CV.pct_rank(s).astype(np.float32))


@pytest.mark.parametrize('algo', list(catalog.ALGORITHMS))
def test_rebuilt_predictor_reproduces_every_algorithm(data, algo):
    """The explainer re-scores cells through raw layers, re-encoded autoencoder features and WofE lookups: with no
    perturbation it must give back the map exactly, for every algorithm and input set."""
    from alluvial_prospectivity.engine import models as M
    d, _ = data
    space = M.Space(d, [algo], True, True)
    rng = np.random.default_rng(0)
    g = rng.random(space.D); g[5] = .9 if algo != 'CNN' else .1; g[7] = .9               # raw + latent + WofE
    cfg = space.decode(g)
    fin = _final(d, cfg)
    pl = xai.Players(d, 0.9, 0, d.meta.get('feature_doc'))
    ev = xai.Evaluator(d, pl, [xai.Member(d, 'opt:X', fin)])
    cells = rng.choice(len(d.cells), 300, replace=False)
    assert np.max(np.abs(ev.same(cells)[:, 0] - fin['pct'][cells])) <= 1.0 / len(d.cells), cfg     # within one rank


def test_knowledge_candidates_and_nested_ensembles_are_rebuilt(data):
    from alluvial_prospectivity.engine import features as F
    from alluvial_prospectivity.engine import models as M
    d, _ = data
    pos = d.lab[d.y == 1]
    tabs = F.wofe_fit(d, pos); s_w = F.wofe_posterior(d, tabs)
    s_a, m = F.oneclass_ae(d, pos, 3, return_model=True)
    final = {'WofE': dict(tabs=tabs, scores=s_w, pct=CV.pct_rank(s_w).astype(np.float32)),
             'AE_oneclass': dict(model=m, scores=s_a, pct=CV.pct_rank(s_a).astype(np.float32)),
             'base:LogReg': _final(d, M.Space(d, ['LogReg']).baseline('LogReg'))}
    S1 = np.mean([final[c]['pct'] for c in ('WofE', 'AE_oneclass')], 0)
    final['ens:top3_inner'] = dict(scores=S1, pct=CV.pct_rank(S1).astype(np.float32), members=['WofE', 'AE_oneclass'])
    S2 = np.mean([final[c]['pct'] for c in list(final)], 0)
    final['ens:all'] = dict(scores=S2, pct=CV.pct_rank(S2).astype(np.float32), members=list(final))
    pl = xai.Players(d, 0.9, 0, d.meta.get('feature_doc'))
    ev = xai.Evaluator(d, pl, [xai.make_member(d, c, final) for c in final['ens:all']['members']], xai.Pct(S2))
    cells = np.arange(0, len(d.cells), 7)
    # at most one rank apart; the stored percentiles are float32, so allow its rounding on top (Windows hit 1/n + 1e-8)
    assert np.max(np.abs(ev.same(cells)[:, 0] - final['ens:all']['pct'][cells])) <= 1.0 / len(d.cells) + 1e-6
    assert ev.Q == 1 + 4                                                                  # every member reported


def test_players_group_lithology_and_near_duplicates(data):
    d, _ = data
    pl = xai.Players(d, 0.9, 0, d.meta.get('feature_doc'))
    assert xai.LITHOLOGY in pl.names
    lith = pl.names.index(xai.LITHOLOGY)
    assert all(n.startswith('geol_') for n in pl.members[lith])
    assert sorted(j for g in pl.layers for j in g) == list(range(d.nfeat))                # every layer in one unit
    for a, b, r in pl.correlations:
        assert abs(r) >= .9 and pl.layer_player[d.names.index(a)] == pl.layer_player[d.names.index(b)]
    # evidence classes follow the layer they were made from
    if 'contact_band' in d.ev and 'dist_contact' in d.names:
        assert pl.ev_player['contact_band'] == pl.layer_player[d.names.index('dist_contact')]
    assert pl.ev_player.get('geology', lith) == lith
    # LIME conditions read like the layer values
    c = int(np.argmax(d.Xraw[:, d.names.index('dist_contact')]))
    assert pl.condition(int(pl.layer_player[d.names.index('dist_contact')]), c).startswith('dist_contact >')
    assert pl.condition(lith, 0).startswith('Lithology = ')
    assert pl.lith_labels[1:] and all(l in ('Granite', 'Greenstone', 'Sediments') for l in pl.lith_labels[1:])
    off = xai.Players(d, 0, 0, d.meta.get('feature_doc'))
    assert not off.correlations and off.P >= pl.P


def test_shap_lime_and_counterfactuals_on_a_real_model(data):
    from alluvial_prospectivity.engine import models as M
    d, _ = data
    fin = _final(d, M.Space(d, ['RandomForest']).baseline('RandomForest'))
    pl = xai.Players(d, 0.9, 0, d.meta.get('feature_doc'))
    ev = xai.Evaluator(d, pl, [xai.Member(d, 'base:RandomForest', fin)])
    bg, bgw = xai.background(d, 8, 0)
    assert abs(bgw.sum() - 1) < 1e-9 and len(set(bg.tolist())) == len(bg)
    Z, w, _ = xai.coalitions(pl.P, 200, 0)
    cells = np.flatnonzero(fin['pct'] > .97)[:3]
    phi, fx, phi0, n = xai.shap_values(ev, cells, bg, bgw, Z, w)
    assert n == 3 and np.allclose(phi[:, 0].sum(1), fx[:, 0] - phi0[0], atol=1e-9)        # additive, exactly
    assert np.allclose(fx[:, 0], fin['pct'][cells])
    # the high cells sit near the contact in the valleys: being close to the contact must push them up
    dc = int(pl.layer_player[d.names.index('dist_contact')])
    assert phi[:, 0, dc].mean() > 0
    L = xai.lime(ev, int(cells[0]), np.arange(len(d.cells)), 600, 0)
    assert L['rows'] and abs(L['model_pred'] - fin['pct'][cells[0]]) < 1e-9 and np.isfinite(L['r2'])
    # counterfactual: a low cell raised to High by copying layers from a real analogue cell
    low = int(np.flatnonzero(fin['pct'] < .3)[0])
    cf = xai.counterfactuals(ev, low, .85, True, np.flatnonzero(fin['pct'] >= .86))
    best = (cf['found'] or [cf['closest']])[0]
    assert best['n_changes'] >= 1 and best['changes']
    if cf['found']:
        assert best['f_after'] >= .85 and best['n_changes'] <= 5
        src = np.full(pl.P, low)
        ch = [pl.names.index(c['player']) for c in best['changes']]
        dn = int(np.argmin(np.hypot(*(d.xy - [best['analogue_x'], best['analogue_y']]).T)))
        src[ch] = dn
        assert abs(ev(src[None])[0, 0] - best['f_after']) < 1e-9                         # reproducible


def test_grade_regression_selects_a_model_and_its_intervals_cover(data):
    d, _ = data
    cells = xai.grade_data(d)
    assert cells is not None and len(cells) >= 30
    gm = xai.fit_grade_model(d, cells, 0, .9, cutoff=10.0, log=lambda *a: None)
    S, A = gm['summary'], gm['_']
    assert S['model'] in xai.REGRESSORS and S['leaderboard'][0]['model'] != 'Mean (null model)'
    best = S['leaderboard'][0]; null = next(r for r in S['leaderboard'] if r['model'].startswith('Mean'))
    assert best['rmse'] < null['rmse']                                                    # better than the mean
    assert len(A['pred']) == len(d.cells) and np.all(A['lower'] <= A['pred'] + 1e-9) and np.all(A['pred'] <= A['upper'] + 1e-9)
    assert np.all((A['exceed'] > 0) & (A['exceed'] <= 1))
    c90 = next(r for r in S['coverage'] if r['confidence'] == .9)
    assert c90['coverage'] > .75


def test_binary_targets_have_no_regression(data):
    d, _ = data

    class D:                                                                              # zones: no measured values
        grade = np.full(len(d.cells), np.nan)
    assert xai.grade_data(D) is None


def test_parameters_exist_in_both_modules():
    for mode in ('alluvial', 'hardrock'):
        p = catalog.default_params(mode)
        assert p['xai'] is True and p['xai_task'] == 'auto' and p['xai_minutes'] == 10
        assert catalog.coerce_params(dict(xai_task='regression', xai_confidence='95'), mode=mode)['xai_confidence'] == 95
        assert catalog.coerce_params(dict(xai_task='nonsense'), mode=mode)['xai_task'] == 'auto'


def test_module_templates_only_use_icons_the_real_app_defines():
    # the module's own tests run on a bare Flask host whose icon() accepts any name; the FieldCapture app does not
    import re
    from webapp.icons import ICON_NAMES
    root = Path(__file__).resolve().parents[1] / 'alluvial_prospectivity' / 'templates'
    used = {m for p in root.rglob('*.html') for m in re.findall(r"icon\(\s*['\"]([\w-]+)['\"]", p.read_text('utf-8'))}
    assert used and not used - ICON_NAMES, sorted(used - ICON_NAMES)
