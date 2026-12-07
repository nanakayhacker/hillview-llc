"""Unit tests: optimisers, CNN back-propagation, GMDH, model zoo, metrics and catalogue consistency."""
import numpy as np
import pytest

from alluvial_prospectivity import catalog
from alluvial_prospectivity.engine import cv as CV
from alluvial_prospectivity.engine import models as M
from alluvial_prospectivity.engine import optimizers as O
from alluvial_prospectivity.engine.cnn import CNNClassifier
from alluvial_prospectivity.engine.gmdh import GMDHClassifier


def _f(D):
    t = np.linspace(.1, .9, D)
    return lambda g: -np.sum((g - t) ** 2)


@pytest.mark.parametrize('name', list(O.OPTIMISERS))
def test_optimiser_respects_budget_and_beats_random(name):
    D = 12; f = _f(D)
    o = O.optimise(name, f, D, 300, seed=0, pop=10)
    assert o.n == 300 and len(o.hist) == 300
    assert np.all(np.diff(o.hist) >= 0)                        # best-so-far is monotone
    rnd = max(f(np.random.default_rng(s).random(D)) for s in range(300))
    assert o.best > rnd


def test_optimiser_cancel():
    calls = []
    o = O.Objective(lambda g: 0.0, 100, cancel=lambda: len(calls) > 0)
    o(np.zeros(3)); calls.append(1)
    with pytest.raises(O.Cancelled):
        o(np.zeros(3))


def test_dogmating_keeps_kennel_diverse():
    D = 8; seen = []
    def f(g):
        seen.append(g.copy()); return -np.sum((g - .5) ** 2)
    O.optimise('DogMating', f, D, 400, seed=3, pop=12)
    late = np.array(seen[-60:])
    assert late.std(0).mean() > 1e-3                          # outcrossing prevents total collapse


def test_cnn_gradients():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 2, 5, 5)); y = np.array([1., 0, 1, 0]); w = np.ones(4)
    m = CNNClassifier(filters=3, hidden=4, l2=1e-3); m._init(2, rng)
    m.P = {k: v.astype(np.float64) for k, v in m.P.items()}
    _, G = m.loss_and_grads(x, y, w)
    for k in m.P:
        i = np.unravel_index(rng.integers(m.P[k].size), m.P[k].shape); e = 1e-6
        m.P[k][i] += e; lp, _ = m.loss_and_grads(x, y, w); m.P[k][i] -= 2 * e; lm, _ = m.loss_and_grads(x, y, w); m.P[k][i] += e
        assert abs((lp - lm) / (2 * e) - G[k][i]) < 1e-5 * max(1, abs(G[k][i]))


def test_cnn_and_gmdh_learn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 5)); y = ((X[:, 0] * X[:, 1] + X[:, 2]) > .7).astype(int)
    g = GMDHClassifier().fit(X[:200], y[:200])
    assert roc_auc_score(y[200:], g.predict_proba(X[200:])[:, 1]) > .8
    Xi = rng.standard_normal((300, 2, 5, 5)).astype(np.float32); yi = (Xi[:, 0, 1:4, 1:4].mean((1, 2)) > .2).astype(int)
    c = CNNClassifier(epochs=30).fit(Xi[:200], yi[:200])
    assert roc_auc_score(yi[200:], c.predict_proba(Xi[200:])[:, 1]) > .8


@pytest.mark.parametrize('algo', [a for a in catalog.ALGORITHMS if a != 'CNN'])
def test_every_algorithm_fits_with_random_genes(algo):
    rng = np.random.default_rng(2)
    X = rng.standard_normal((120, 6)); y = (X[:, 0] + rng.normal(0, .5, 120) > .8).astype(int)
    for h in ([0, 0, 0, 0], [1, 1, 1, 1], list(rng.random(4)), M.DEFAULT_H[algo]):
        cfg = dict(algo=algo, h=h)
        m = M.fit(cfg, X, y, seed=0)
        s = M.score(m, X)
        assert s.shape == (120,) and np.all(np.isfinite(s))
        assert M.describe_hyper(algo, h, y)


def test_catalog_consistency():
    assert set(M.DEFAULT_H) == set(catalog.ALGORITHMS)
    assert set(O.OPTIMISERS) == set(catalog.OPTIMISERS)
    p = catalog.default_params()
    assert set(p['optimisers']) == set(catalog.OPTIMISERS)
    q = catalog.coerce_params({'cell': '-5', 'budget': 'abc', 'algorithms': ['XGBoost', 'Nope'], 'baselines': 'off'})
    assert q['cell'] == 2 and q['budget'] == p['budget'] and q['algorithms'] == ['XGBoost'] and q['baselines'] is False


def test_metrics_and_holm():
    y = np.array([1, 1, 0, 0, 0, 0]); s = np.array([.9, .8, .7, .1, .2, .3])
    m = CV.metrics(y, s, s)
    assert m['ROC-AUC'] == 1.0 and m['PR-AUC'] == 1.0
    adj = CV.holm([.01, .04, .03])
    assert np.allclose(adj, [.03, .06, .06])
    c = CV.confusion(y, np.array([.99, .5, .98, .1, .2, .3]), .34)
    assert c['TP'] == 1 and c['FP'] == 1 and c['FN'] == 1
