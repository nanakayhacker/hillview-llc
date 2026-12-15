"""The base-algorithm zoo and the dynamic genome that the metaheuristics search.

Genome (all genes in [0, 1]):
  g0          which base algorithm (from the algorithms the user enabled)
  g1..g4      four hyper-parameter genes, mapped per algorithm (see `make_model`)
  g5          input set: raw layers / autoencoder latent / raw + latent
  g6          which autoencoder variant
  g7          add weights-of-evidence features (W+ per evidence layer + WofE posterior logit)
  g8..        one mask gene per input layer (layer used when > 0.5)

The algorithm itself is therefore a searched variable: for a new area with different inputs and targets the
optimisers can converge on a different algorithm, a different input subset and different features, instead of
one fixed modelling mechanism winning every time.
"""
from __future__ import annotations

import warnings

import numpy as np

from . import features as F
from .cnn import CNNClassifier, PatchSource
from .gmdh import GMDHClassifier

N_HEAD = 8
INPUT_SETS = ['raw', 'latent', 'raw+latent']

try:                                     # optional dependency: falls back to histogram gradient boosting
    import xgboost as _xgb               # noqa: F401
    HAVE_XGB = True
except Exception:                        # pragma: no cover
    HAVE_XGB = False

# untuned baseline genes (h1..h4) for each algorithm: sensible library-style defaults
DEFAULT_H = {
    'RandomForest': [.6, 1, 0, .2], 'ExtraTrees': [.6, 1, 0, .3], 'GradBoost': [.2, .33, .5, 1], 'XGBoost': [.4, .47, .33, .6],
    'DecisionTree': [.4, .2, 0, 0], 'AdaBoost': [.25, .75, 0, 0], 'SVM': [.6, .5, 0, 0], 'LogReg': [.6, 0, 0, 0],
    'kNN': [.2, 1, 1, 0], 'NaiveBayes': [.67, 0, 0, 0], 'MLP': [.4, .4, 0, .5], 'DNN': [.4, .4, .2, .5],
    'GMDH': [.34, .3, .33, .5], 'CNN': [.34, .5, .66, .33],
}


# The genes each algorithm actually reads (`make_model`): the per-algorithm tuning searches only these, so a model
# with two real hyper-parameters (SVM: C, gamma) is not tuned in a four-dimensional space of which two are inert.
ACTIVE_GENES = {
    'RandomForest': (0, 1, 2, 3), 'ExtraTrees': (0, 1, 2, 3), 'GradBoost': (0, 1, 2, 3), 'XGBoost': (0, 1, 2, 3),
    'DecisionTree': (0, 1, 2, 3), 'AdaBoost': (0, 1, 2), 'SVM': (0, 1), 'LogReg': (0, 1), 'kNN': (0, 1, 2),
    'NaiveBayes': (0,), 'MLP': (0, 1, 3), 'DNN': (0, 1, 2, 3), 'GMDH': (0, 1, 2, 3), 'CNN': (0, 1, 2, 3),
}
# How each gene moves the model's capacity (+1 more flexible, -1 more regularised, 0 neutral). Used by the
# one-standard-error rule: among configurations whose inner score is within one standard error of the best, the
# least flexible one is kept (Breiman et al. 1984; Hastie, Tibshirani & Friedman 2009, section 7.10).
CAPACITY = {
    'RandomForest': (0, 1, -1, .5), 'ExtraTrees': (0, 1, -1, .5), 'GradBoost': (1, 1, 1, 0), 'XGBoost': (1, 1, 1, 0),
    'DecisionTree': (1, -1, 0, -1), 'AdaBoost': (1, 1, 1, 0), 'SVM': (1, 1, 0, 0), 'LogReg': (1, 0, 0, 0),
    'kNN': (-1, 0, 0, 0), 'NaiveBayes': (-1, 0, 0, 0), 'MLP': (1, -1, 0, 0), 'DNN': (1, -1, 1, 0),
    'GMDH': (1, 1, -1, 1), 'CNN': (1, 1, 0, -1),
}


def capacity(cfg):
    """A monotone index of how flexible a configuration is (higher = more capacity to overfit): the signed sum of its
    capacity genes plus a small term for the number of inputs."""
    w = CAPACITY.get(cfg['algo'], (0, 0, 0, 0))
    return float(sum(s * float(h) for s, h in zip(w, cfg['h']))) + 0.01 * float(cfg.get('ncomp', 0))


def _balanced_weights(y):
    y = np.asarray(y); p = max(y.mean(), 1e-9)
    return np.where(y == 1, .5 / p, .5 / max(1 - p, 1e-9))


def make_model(name, h, seed=0, y=None):
    """Instantiate an algorithm from its four hyper-parameter genes."""
    a, b, c, e = [float(np.clip(v, 0, 1)) for v in h]
    if name == 'RandomForest':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=int(50 + a * 250), max_depth=int(2 + b * 10), min_samples_leaf=int(1 + c * 9),
                                      max_features=.2 + .8 * e, class_weight='balanced', n_jobs=1, random_state=seed)
    if name == 'ExtraTrees':
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(n_estimators=int(50 + a * 250), max_depth=int(2 + b * 10), min_samples_leaf=int(1 + c * 9),
                                    max_features=.2 + .8 * e, class_weight='balanced', n_jobs=1, random_state=seed)
    if name == 'GradBoost':
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(n_estimators=int(50 + a * 250), learning_rate=10 ** (-2 + 1.5 * b),
                                          max_depth=int(1 + c * 4), subsample=.5 + .5 * e, random_state=seed)
    if name == 'XGBoost':
        if HAVE_XGB:
            from xgboost import XGBClassifier
            spw = 1.0 if y is None else float((1 - np.mean(y)) / max(np.mean(y), 1e-9))
            return XGBClassifier(n_estimators=int(50 + a * 350), learning_rate=10 ** (-2 + 1.5 * b), max_depth=int(1 + c * 6),
                                 subsample=.5 + .5 * e, colsample_bytree=.5 + .5 * e, min_child_weight=1.0,
                                 reg_lambda=1.0, scale_pos_weight=spw, tree_method='hist', n_jobs=1, verbosity=0,
                                 random_state=seed, eval_metric='logloss')
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=int(50 + a * 350), learning_rate=10 ** (-2 + 1.5 * b),
                                              max_depth=int(1 + c * 6), class_weight='balanced', random_state=seed)
    if name == 'DecisionTree':
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=int(2 + a * 10), min_samples_leaf=int(1 + b * 14),
                                      criterion='entropy' if c > .5 else 'gini', ccp_alpha=e * .02,
                                      class_weight='balanced', random_state=seed)
    if name == 'AdaBoost':
        from sklearn.ensemble import AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1 + int(c * 3), class_weight='balanced'),
                                  n_estimators=int(30 + a * 270), learning_rate=10 ** (-2 + 2 * b), random_state=seed)
    if name == 'SVM':
        from sklearn.svm import SVC
        return SVC(C=10 ** (-2 + 5 * a), gamma=10 ** (-3 + 4 * b), class_weight='balanced')
    if name == 'LogReg':
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=10 ** (-3 + 5 * a), l1_ratio=1.0 if b > .5 else 0.0, solver='saga',
                                  class_weight='balanced', max_iter=3000)
    if name == 'kNN':
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(n_neighbors=3 + int(a * 27), weights='distance' if b > .5 else 'uniform', p=2 if c > .5 else 1)
    if name == 'NaiveBayes':
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB(var_smoothing=10 ** (-12 + 9 * a))
    if name == 'MLP':
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(int(4 + a * 60),), alpha=10 ** (-5 + 5 * b),
                             learning_rate_init=10 ** (-3.5 + 2 * e), max_iter=600, random_state=seed)
    if name == 'DNN':
        from sklearn.neural_network import MLPClassifier
        depth = 3 + min(2, int(c * 3)); w0 = int(16 + a * 112)
        layers = tuple(max(4, int(w0 * (.6 ** i))) for i in range(depth))         # tapering deep network
        return MLPClassifier(hidden_layer_sizes=layers, activation='relu', solver='adam', alpha=10 ** (-5 + 5 * b),
                             learning_rate_init=10 ** (-3.5 + 2 * e), max_iter=800, random_state=seed)
    if name == 'GMDH':
        return GMDHClassifier(max_layers=1 + min(2, int(a * 3)), n_keep=4 + int(b * 12), alpha=10 ** (-4 + 3 * c),
                              max_inputs=int(8 + e * 24), random_state=seed)
    if name == 'CNN':
        return CNNClassifier(filters=4 + int(a * 12), lr=10 ** (-3.5 + 1.5 * c), l2=10 ** (-6 + 3 * e), random_state=seed)
    raise KeyError(name)


def cnn_patch(h):
    return [3, 5, 7][min(2, int(float(h[1]) * 3))]


def describe_hyper(name, h, y=None):
    """Human-readable hyper-parameters of a configuration."""
    m = make_model(name, h, 0, y)
    if name == 'CNN':
        return dict(filters=m.filters, patch=f'{cnn_patch(h)}x{cnn_patch(h)}', lr=round(m.lr, 5), l2=float(f'{m.l2:.2g}'))
    if name == 'GMDH':
        return m.get_params()
    keep = ('n_estimators', 'max_depth', 'min_samples_leaf', 'max_features', 'learning_rate', 'subsample', 'C', 'gamma',
            'hidden_layer_sizes', 'alpha', 'learning_rate_init', 'n_neighbors', 'weights', 'p', 'var_smoothing',
            'criterion', 'ccp_alpha', 'l1_ratio', 'colsample_bytree', 'max_iter')
    out = {}
    for k, v in m.get_params(deep=False).items():
        if k in keep and v is not None:
            out[k] = round(v, 5) if isinstance(v, float) else (list(v) if isinstance(v, tuple) else v)
    return out


# ------------------------------------------------------------------------------------------ genome
class Space:
    """The search space for one run: which algorithms and feature families are on offer."""

    def __init__(self, d, algorithms, use_ae=True, use_wofe=True):
        self.d, self.algos = d, list(algorithms)
        self.use_ae = bool(use_ae and d.Z)
        self.use_wofe = bool(use_wofe and d.ev)
        self.D = N_HEAD + d.nfeat

    def decode(self, g):
        d = self.d; g = np.clip(np.asarray(g, float), 0, 1 - 1e-9)
        algo = self.algos[int(g[0] * len(self.algos))]
        inp = INPUT_SETS[int(g[5] * 3)] if self.use_ae and algo != 'CNN' else 'raw'
        ae = int(g[6] * len(d.Z)) if self.use_ae else 0
        wofe = bool(g[7] > .5) and self.use_wofe and algo != 'CNN'
        mg = g[N_HEAD:]; mask = mg > .5
        if inp == 'latent':
            mask[:] = False
        elif mask.sum() < 2:
            mask[np.argsort(-mg)[:2]] = True
        cfg = dict(algo=algo, h=[round(float(v), 3) for v in g[1:5]], inp=inp, ae=ae, wofe=wofe, mask=mask.tolist())
        cfg['ncomp'] = ncomp(d, cfg)
        return cfg

    def baseline(self, algo):
        return dict(algo=algo, h=DEFAULT_H[algo], inp='raw', ae=0, wofe=False, mask=[True] * self.d.nfeat,
                    ncomp=self.d.nfeat)

    def encode(self, cfg):
        """The genome that decodes to `cfg` (the configuration's algorithm must be on offer): lets the evolutionary
        optimisers start from configurations tuned elsewhere (warm start)."""
        K = len(self.algos); g = np.full(self.D, .5)
        g[0] = (self.algos.index(cfg['algo']) + .5) / K
        g[1:5] = np.clip(np.asarray(cfg['h'], float), 0, 1 - 1e-6)
        g[5] = (INPUT_SETS.index(cfg.get('inp', 'raw')) + .5) / 3
        g[6] = (int(cfg.get('ae', 0)) + .5) / max(len(self.d.Z or []), 1)
        g[7] = .75 if cfg.get('wofe') else .25
        g[N_HEAD:] = np.where(np.asarray(cfg['mask'], bool), .75, .25)
        return g


def ncomp(d, cfg):
    n = int(np.sum(cfg['mask']))
    if 'latent' in cfg['inp']:
        n += d.Z[cfg['ae']].shape[1] + 1
    if cfg['wofe']:
        n += len(d.ev) + 1
    return n


def cfg_key(cfg):
    return (cfg['algo'], tuple(np.round(cfg['h'], 2)), cfg['inp'], cfg['ae'] if 'latent' in cfg['inp'] else -1,
            cfg['wofe'], tuple(cfg['mask']))


def column_names(d, cfg):
    names = []
    if cfg['inp'] in ('raw', 'raw+latent'):
        names += [n for n, m in zip(d.names, cfg['mask']) if m]
    if 'latent' in cfg['inp']:
        k = d.Z[cfg['ae']].shape[1]
        names += [f'AE{cfg["ae"] + 1} latent {i + 1}' for i in range(k)] + [f'AE{cfg["ae"] + 1} recon. error']
    if cfg['wofe']:
        names += [f'W+ {k}' for k in d.ev] + ['WofE posterior logit']
    return names


def build(d, cfg, cells, tabs):
    """Model matrix (or lazy patch source for the CNN) for property-cell indices `cells`."""
    if cfg['algo'] == 'CNN':
        ch = np.flatnonzero(cfg['mask'])
        return PatchSource(d.cube, d.rc[cells, 0], d.rc[cells, 1], ch, cnn_patch(cfg['h']), d.R)
    parts = []
    if cfg['inp'] in ('raw', 'raw+latent'):
        parts.append(d.Xs[cells][:, np.asarray(cfg['mask'], bool)])
    if 'latent' in cfg['inp']:
        parts += [d.Z[cfg['ae']][cells], d.E[cfg['ae']][cells][:, None]]
    if cfg['wofe']:
        parts.append(F.wofe_features(d, tabs, cells))
    return np.column_stack(parts)


def score(m, X, swap=None):
    if isinstance(m, CNNClassifier):
        return m.predict_proba(X, swap=swap)[:, 1]
    if hasattr(m, 'predict_proba') and not m.__class__.__name__ == 'SVC':
        return m.predict_proba(X)[:, 1]
    return m.decision_function(X)


def fit(cfg, X, y, seed=0):
    m = make_model(cfg['algo'], cfg['h'], seed, y)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if cfg['algo'] in ('GradBoost', 'AdaBoost', 'MLP', 'DNN'):
            try:
                return m.fit(X, y, sample_weight=_balanced_weights(y))
            except TypeError:            # older scikit-learn: MLP without sample weights
                return m.fit(X, y)
        return m.fit(X, y)


# Algorithms whose training time grows much faster than the number of rows are fitted on a class-balanced random
# subset of at most this many labelled rows (the others use every row). Without it an RBF SVM on a large target
# set (hundreds of thousands of cells) could run for days inside a single tuning step.
MAX_FIT_ROWS = {'SVM': 4000, 'kNN': 20000, 'CNN': 6000, 'GMDH': 20000, 'MLP': 20000, 'DNN': 20000,
                'GradBoost': 40000, 'AdaBoost': 40000}

_fits = [0]
_fits_lock = __import__('threading').Lock()


def fits_done():
    """Number of model fits made since the process started (read by the progress heartbeat)."""
    return _fits[0]


def _cap_rows(tr_rows, y, cap, seed):
    if len(tr_rows) <= cap:
        return tr_rows
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_pos = min(len(pos), max(cap // 2, cap - len(neg)))
    keep = np.r_[rng.choice(pos, n_pos, replace=False), rng.choice(neg, min(len(neg), cap - n_pos), replace=False)]
    return tr_rows[np.sort(keep)]


def fit_model(d, cfg, tr_rows, seed=0):
    """Fit on labelled rows `tr_rows`; returns (model, wofe tables)."""
    tr_rows = np.asarray(tr_rows)
    cap = MAX_FIT_ROWS.get(cfg['algo'])
    if cap:
        tr_rows = _cap_rows(tr_rows, d.y[tr_rows], cap, seed)
    with _fits_lock:
        _fits[0] += 1
    y = d.y[tr_rows]; cells = d.lab[tr_rows]
    tabs = F.wofe_fit(d, cells[y == 1]) if cfg['wofe'] else None
    return fit(cfg, build(d, cfg, cells, tabs), y, seed), tabs


def predict_cells(d, cfg, model, tabs, cells, chunk=20000):
    out = []
    for s in range(0, len(cells), chunk):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out.append(score(model, build(d, cfg, cells[s:s + chunk], tabs)))
    return np.concatenate(out) if out else np.zeros(0)


def fit_predict(d, cfg, tr_rows, pred_cells, seed=0):
    m, tabs = fit_model(d, cfg, tr_rows, seed)
    return predict_cells(d, cfg, m, tabs, pred_cells)
