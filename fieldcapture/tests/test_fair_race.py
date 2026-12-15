"""The fair race: every algorithm tuned with the same effort (Optuna TPE per algorithm), then the evolutionary
optimisers refine the finalists from their tuned settings; the one-standard-error rule guards against tuning to noise."""
import numpy as np
import pytest

pytest.importorskip("sklearn")

from alluvial_prospectivity import catalog  # noqa: E402
from alluvial_prospectivity.engine import models as M  # noqa: E402
from alluvial_prospectivity.engine import race  # noqa: E402
from alluvial_prospectivity.engine.optimizers import OPTIMISERS, optimise  # noqa: E402


def _cfg(algo, h, n=10):
    c = dict(algo=algo, h=list(h), inp='raw', ae=0, wofe=False, mask=[True] * n)
    c['ncomp'] = n
    return c


def test_one_se_rule_keeps_the_least_flexible_setting_that_the_data_cannot_tell_apart():
    deep = _cfg('RandomForest', [.5, 1.0, 0.0, .5])          # deep trees, leaf 1
    shallow = _cfg('RandomForest', [.5, 0.2, 0.8, .5])       # shallow trees, big leaves
    worse = _cfg('RandomForest', [.5, 0.0, 1.0, .0])
    pick = race.one_se_pick([(0.80, 0.03, deep), (0.78, 0.04, shallow), (0.60, 0.02, worse)])
    assert pick[2] is shallow and pick[3] == 2                 # 0.78 >= 0.80 - 0.03
    pick = race.one_se_pick([(0.80, 0.005, deep), (0.78, 0.04, shallow)])
    assert pick[2] is deep                                     # outside one SE: the better one stays
    assert M.capacity(deep) > M.capacity(shallow)
    assert M.capacity(_cfg('SVM', [.9, .9, 0, 0])) > M.capacity(_cfg('SVM', [.1, .1, 0, 0]))
    assert M.capacity(_cfg('kNN', [.1, 0, 0, 0])) > M.capacity(_cfg('kNN', [.9, 0, 0, 0]))   # small k = flexible


def test_one_se_rule_never_falls_below_the_starting_configuration():
    deep = _cfg('RandomForest', [.5, 1.0, 0.0, .5])
    mid = _cfg('RandomForest', [.5, 0.6, 0.4, .5])
    stump = _cfg('RandomForest', [.5, 0.0, 1.0, .0])
    E = [(0.80, 0.05, deep), (0.78, 0.05, mid), (0.76, 0.05, stump)]
    assert race.one_se_pick(E)[2] is stump                     # within one SE: the simplest
    pick = race.one_se_pick(E, floor=0.77)                     # the defaults scored 0.77: nothing worse is kept
    assert pick[2] is mid and pick[3] == 2
    assert race.one_se_pick(E, floor=0.95)[2] is deep          # a floor above the best keeps the best


def test_every_algorithm_reads_only_its_active_genes():
    for algo, active in M.ACTIVE_GENES.items():
        assert algo in catalog.ALGORITHMS and algo in M.CAPACITY
        base = M.DEFAULT_H[algo]
        for i in set(range(4)) - set(active):                  # an inert gene does not change the model
            h = list(base); h[i] = 1 - h[i]
            assert M.describe_hyper(algo, h) == M.describe_hyper(algo, base), (algo, i)


@pytest.mark.parametrize('name', list(OPTIMISERS))
def test_warm_start_puts_the_tuned_settings_in_the_first_population(name):
    target = np.full(6, .3)
    f = lambda g: -float(((g - target) ** 2).sum())
    cold = optimise(name, f, 6, 60, 1)
    warm = optimise(name, f, 6, 60, 1, init=[target])
    assert warm.trace[0] == pytest.approx(0.0) and warm.best >= cold.best


@pytest.fixture(scope='module')
def small_data(tmp_path_factory):
    from alluvial_prospectivity.engine import data as DATA
    from alluvial_prospectivity.engine.stack import build_stack
    from tests.ap_synthetic import make_hardrock
    root = tmp_path_factory.mktemp('race')
    syn = make_hardrock(root / 'syn')
    L = lambda role, slot, fn, **st: dict(role=role, slot=slot, path=str(syn / fn), settings=st, name=fn,
                                         info=dict(kind='raster' if fn.endswith('.tif') else 'vector'))
    layers = [L('input', 'boundary', 'boundary.geojson'), L('input', 'geology', 'geology.gpkg', lith_attr='UNIT'),
              L('input', 'dem', 'dem.tif'), L('input', 'structures', 'faults.gpkg'),
              L('target', 'geochem', 'soil_geochem.gpkg', value_attr='Au_ppb', cutoff=10.0, below_is_negative=True)]
    p = dict(catalog.default_params('hardrock'), mode='hardrock', cell=25.0, inner_folds=2, race_trials=6,
             use_autoencoders=False)
    build_stack(layers, p, 32620, root, root / 'work', log=lambda *a: None)
    d = DATA.load(root / 'work', p, log=lambda *a: None)
    return d, p


def test_encode_decodes_back_to_the_same_configuration(small_data):
    d, p = small_data
    sp = M.Space(d, ['ExtraTrees', 'SVM', 'XGBoost'], False, True)
    mask = [bool(i % 3) for i in range(d.nfeat)]
    c = dict(algo='SVM', h=[.31, .72, .5, .5], inp='raw', ae=0, wofe=True, mask=mask)
    back = sp.decode(sp.encode(c))
    assert back['algo'] == 'SVM' and back['wofe'] and back['mask'] == mask
    assert np.allclose(back['h'], c['h'], atol=1e-3)


def test_each_algorithm_gets_its_own_study_with_the_same_trials(small_data):
    d, p = small_data
    sp = M.Space(d, ['LogReg', 'DecisionTree'], False, True)
    rows = np.arange(len(d.lab))
    infos = {}
    for a in ('LogReg', 'DecisionTree'):
        cfg, info, hist, trace = race.study_algorithm(d, sp, a, rows, p, seed=3)
        assert cfg['algo'] == a and info['trials'] == 6 and info['completed'] + info['pruned'] == 6
        assert info['chosen_inner'] >= info['best_inner'] - info['chosen_se'] - 1e-9     # within one SE of the best
        assert len(hist) == info['completed'] and hist == sorted(hist)
        assert info['sampler'].startswith('TPE') == race.HAVE_OPTUNA
        infos[a] = info
    assert race.finalists(infos, 1) == [max(infos, key=lambda a: infos[a]['lower_bound'])]


def test_the_race_is_the_hard_rock_default_and_joint_stays_for_alluvial():
    assert catalog.default_params('hardrock')['tuning'] == 'race'
    assert catalog.default_params('alluvial')['tuning'] == 'joint'
    from alluvial_prospectivity.engine import cv as CV
    p = dict(catalog.default_params('hardrock'), algorithms=['SVM', 'GMDH'], optimisers=['DE'])

    class D:
        ev = {}
    assert CV.candidate_list(p, D())[:3] == ['tuned:SVM', 'tuned:GMDH', 'opt:DE']
    assert CV.label('tuned:SVM') == 'SVM (tuned)'


def test_fit_flags():
    from alluvial_prospectivity.engine.pipeline import fit_diagnosis
    good = {'train PR-AUC': .99, 'PR-AUC': .80, 'PR-AUC sd': .05, 'inner': .82}
    assert fit_diagnosis(good, .80, .3)['fit'] == 'sound'
    under = {'train PR-AUC': .62, 'PR-AUC': .60, 'PR-AUC sd': .05, 'inner': .61}
    assert fit_diagnosis(under, .80, .3)['fit'] == 'underfit'
    over = {'train PR-AUC': 1.0, 'PR-AUC': .55, 'PR-AUC sd': .05, 'inner': .60}
    assert fit_diagnosis(over, .80, .3)['fit'] == 'overfit'
    optimistic = {'train PR-AUC': .95, 'PR-AUC': .78, 'PR-AUC sd': .05, 'inner': .93}
    assert fit_diagnosis(optimistic, .80, .3)['fit'] == 'overfit'
