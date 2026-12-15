"""Explainable AI: how each input layer drives the selected model, cell by cell and over the whole property.

Two prediction tasks, chosen from the target data:

* classification  every run.  The targets are positive / background cells and the explained output is the
                  selected model's prospectivity percentile (0-1), i.e. exactly the value on the map.  When the
                  winner is an ensemble, every member model is explained from the same perturbed cells.
* regression      when the target layers carry measured values (pit / geochemistry grades, target rasters).  A grade
                  model is chosen by spatial cross-validation among several regressors and its predicted grade (in
                  the target's own units) is explained the same way.

Methods (all model-agnostic, so they work for any winner: tuned search, untuned baseline, CNN, GMDH, weights of
evidence, one-class autoencoder or an ensemble of them):

SHAP             Kernel SHAP (Lundberg & Lee 2017) with exact enumeration of the coalitions when there are few
                 players and paired kernel-weighted sampling otherwise, solved with the efficiency constraint so the
                 contributions add up exactly to (prediction - base value).  Interventional: an absent player takes
                 its values from a weighted background of real cells (k-means medoids of the property).
LIME             Local surrogate (Ribeiro et al. 2016) as in LIME tabular: each player is sampled from its own
                 distribution over the property, discretised into quartiles (lithology by unit), and a kernel-weighted
                 ridge regression on "same quartile as this cell" explains the cell with readable conditions.
Counterfactuals  The fewest layer changes that move a cell across a class edge (Low/Moderate -> High, High -> Low,
                 or a grade across the cutoff).  Changed values are copied from a real analogue cell that already lies
                 on the other side, so every counterfactual is a combination the property actually contains.
Conformal        Classification: Mondrian (class-conditional) cross-conformal prediction calibrated on the outer-fold
                 percentiles of the labelled cells -> p-values for "prospective" and "background" and a prediction
                 set for every cell at the chosen confidence, with coverage checked fold by fold.
                 Regression: cross-validation conformal intervals on the grade (lower / upper) and the probability of
                 exceeding the cutoff, with coverage checked fold by fold.

Players.  Explanations are given in terms of the input layers the user knows, never of hidden model columns:
* the autoencoder features are re-encoded from the perturbed layers and the weights-of-evidence features are looked
  up from the evidence class of the layer they were made from, so their effect is credited to those layers;
* the lithology one-hot layers form one player ("Lithology") so a cell never gets two rock units;
* layers that are near-copies of each other (|Spearman| >= the grouping threshold, e.g. a distance and its
  exponential proximity) form one player, so credit is not split arbitrarily between them and no impossible
  combination (near the fault but far from it) is created.
"""
from __future__ import annotations

import math
import time
import warnings

import numpy as np

from . import features as F
from . import models as M

# weights-of-evidence evidence class -> the input layer it was discretised from
EV_SOURCE = {'contact_band': 'dist_contact', 'contact_zone': 'dist_contact', 'spi_class': 'log_spi', 'sti_class': 'log_sti', 'trap_class': 'trap_score',
             'rugged_class': 'ruggedness', 'hardrock_class': 'hardrock_score', 'structure_band': 'dist_structure'}
LITHOLOGY = 'Lithology'
CLASS_NAMES = {1: 'Low', 2: 'Moderate', 3: 'High', 4: 'Very High'}
SET_NAMES = {0: 'Empty (unlike both)', 1: 'Background only', 2: 'Uncertain (both)', 3: 'Prospective only'}


class Budget(Exception):
    pass


# ============================================================================================ players
class Players:
    """The explanation units: input layers, merged into lithology and near-duplicate groups, plus evidence classes."""

    def __init__(self, d, corr=0.9, seed=0, doc=None):
        from scipy.stats import rankdata
        self.d = d; names = list(d.names); doc = doc or {}
        geol = [j for j, n in enumerate(names) if n.startswith('geol_')]
        rest = [j for j in range(len(names)) if j not in geol]
        parent = {j: j for j in rest}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        self.correlations = []
        if corr and 0 < float(corr) < 1 and len(rest) > 1:
            rng = np.random.default_rng(seed)
            sub = rng.choice(len(d.cells), min(20000, len(d.cells)), replace=False)
            Rk = np.column_stack([rankdata(d.Xraw[sub, j]) for j in rest])
            with np.errstate(invalid='ignore', divide='ignore'):
                C = np.nan_to_num(np.corrcoef(Rk, rowvar=False), nan=0.0)
            for a in range(len(rest)):
                for b in range(a + 1, len(rest)):
                    if abs(C[a, b]) >= float(corr):
                        self.correlations.append((names[rest[a]], names[rest[b]], float(C[a, b])))
                        parent[find(rest[a])] = find(rest[b])
        groups = {}
        for j in rest:
            groups.setdefault(find(j), []).append(j)
        units = sorted(groups.values(), key=lambda g: g[0])
        self.layers, self.names, self.kind = [], [], []
        for g in units:
            self.layers.append(g); self.kind.append('layer' if len(g) == 1 else 'group')
            nm = [names[j] for j in g]
            self.names.append(nm[0] if len(nm) == 1 else (' + '.join(nm) if len(nm) <= 3 else f'{nm[0]} + {len(nm) - 1} related'))
        if geol:
            self.layers.append(geol); self.kind.append('lith'); self.names.append(LITHOLOGY)
        self.layer_player = np.zeros(len(names), int)
        for p, g in enumerate(self.layers):
            self.layer_player[g] = p
        self.ev_player = {}
        for k in d.ev:
            src = EV_SOURCE.get(k)
            if k == 'geology' and geol:
                self.ev_player[k] = self.layer_player[geol[0]]
            elif src in names:
                self.ev_player[k] = int(self.layer_player[names.index(src)])
            else:                                         # an evidence layer with no input layer of its own
                self.layers.append([]); self.kind.append('ev'); self.names.append(f'{k} (evidence class)')
                self.ev_player[k] = len(self.names) - 1
        self.ev_only = {p: k for k, p in self.ev_player.items() if self.kind[p] == 'ev'}
        self.P = len(self.names)
        self.members = [[names[j] for j in g] if g else [self.ev_only[p]] for p, g in enumerate(self.layers)]
        # lithology labels from the feature documentation ("1 = Granite")
        self.lith_labels = ['other']
        for j in geol:
            m = (doc.get(names[j]) or ['', ''])[1]
            self.lith_labels.append(m.split('=', 1)[1].strip() if '=' in m else names[j])
        # quartile edges for the LIME conditions
        self.edges = {}
        for p in range(self.P):
            if self.kind[p] in ('layer', 'group'):
                v = d.Xraw[:, self.layers[p][0]]
                e = np.unique(np.quantile(v, [.25, .5, .75]))
                self.edges[p] = e

    # ---------------------------------------------------------------- representative values
    def rep_name(self, p):
        return self.d.names[self.layers[p][0]] if self.kind[p] in ('layer', 'group') else self.names[p]

    def is_cat(self, p):
        return self.kind[p] in ('lith', 'ev')

    def value(self, p, cells):
        d = self.d; cells = np.asarray(cells)
        if self.kind[p] in ('layer', 'group'):
            return d.Xraw[cells, self.layers[p][0]]
        if self.kind[p] == 'lith':
            oh = d.Xraw[np.ix_(cells, self.layers[p])]
            return np.where(oh.max(1) > .5, oh.argmax(1) + 1, 0).astype(float)
        return d.ev[self.ev_only[p]][cells].astype(float)

    def label(self, p, v):
        if self.kind[p] == 'lith':
            i = int(v); return self.lith_labels[i] if 0 <= i < len(self.lith_labels) else str(i)
        if self.kind[p] == 'ev':
            k = self.ev_only[p]; lab = self.d.ev_labels.get(k, [])
            return lab[int(v)] if 0 <= int(v) < len(lab) else str(int(v))
        return _fmt(v)

    def describe(self, p, cell):
        return f'{self.rep_name(p)} = {self.label(p, self.value(p, [cell])[0])}'

    def bins(self, p, cells):
        v = self.value(p, cells)
        if self.is_cat(p):
            return v.astype(int)
        return np.searchsorted(self.edges[p], v, side='left')

    def condition(self, p, cell):
        """The LIME condition of a cell: its quartile of the player's representative layer, or its category."""
        n = self.rep_name(p)
        if self.is_cat(p):
            return f'{self.names[p] if self.kind[p] == "lith" else n} = {self.label(p, self.value(p, [cell])[0])}'
        e = self.edges[p]; b = int(self.bins(p, [cell])[0])
        if len(e) == 0:
            return f'{n} (constant)'
        if b == 0:
            return f'{n} <= {_fmt(e[0])}'
        if b >= len(e):
            return f'{n} > {_fmt(e[-1])}'
        return f'{_fmt(e[b - 1])} < {n} <= {_fmt(e[b])}'

    def table(self):
        return [dict(player=self.names[p], kind=self.kind[p], layers=', '.join(self.members[p])) for p in range(self.P)]


def _fmt(v):
    v = float(v)
    if v == 0 or not np.isfinite(v):
        return f'{v:g}'
    a = abs(v)
    return f'{v:.0f}' if a >= 100 else (f'{v:.1f}' if a >= 10 else (f'{v:.2f}' if a >= 1 else f'{v:.3g}'))


# ============================================================================================ composite cells
class _Ctx:
    """The perturbed inputs of R evaluation rows.  SRC[r, p] is the property cell whose values player p takes in row r."""

    def __init__(self, d, pl, SRC):
        self.d, self.pl, self.SRC = d, pl, SRC
        self._xs = None; self._ae = {}; self._ev = {}; self.memo = {}

    @property
    def Xs(self):
        if self._xs is None:
            self._xs = self.d.Xs[self.SRC[:, self.pl.layer_player], np.arange(self.d.nfeat)]
        return self._xs

    def ev(self, k):
        if k not in self._ev:
            self._ev[k] = self.d.ev[k][self.SRC[:, self.pl.ev_player[k]]]
        return self._ev[k]

    def ae(self, i):
        if i not in self._ae:
            m = self.d.ae_models[i]; mu, sd = self.d.ae_err_stats[i]; X = self.Xs
            err = np.log1p(((m.predict(X) - X) ** 2).mean(1))
            self._ae[i] = (F._encode(m, X, 2), (err - mu) / sd)
        return self._ae[i]

    def patches(self, cfg):
        d = self.d; ch = np.flatnonzero(cfg['mask']); p = M.cnn_patch(cfg['h']); h = p // 2
        off = np.arange(-h, h + 1); out = np.empty((len(self.SRC), len(ch), p, p), np.float32)
        for i, f in enumerate(ch):
            src = self.SRC[:, self.pl.layer_player[f]]
            rr = d.rc[src, 0] + d.R; cc = d.rc[src, 1] + d.R
            out[:, i] = d.cube[rr[:, None, None] + off[None, :, None], cc[:, None, None] + off[None, None, :], f]
        return out


def _wofe_cols(d, ctx, tabs):
    Wm = np.column_stack([tabs[k]['Wplus'][ctx.ev(k)] for k in d.ev])
    return np.column_stack([Wm, tabs['prior_logit'] + Wm.sum(1)])


class Pct:
    """Maps a score to its percentile in a full-map score distribution (the same ranks as cv.pct_rank)."""

    def __init__(self, scores):
        self.s = np.sort(np.asarray(scores, float)); self.n = len(self.s)

    def __call__(self, v):
        v = np.asarray(v, float)
        a = np.searchsorted(self.s, v, 'left'); b = np.searchsorted(self.s, v, 'right')
        return (a + b + 1) / (2.0 * self.n)


class Member:
    """One fitted final candidate, scored on composite rows, output as its map percentile."""

    def __init__(self, d, cand, fin):
        self.d, self.cand = d, cand
        self.cfg, self.model, self.tabs = fin.get('cfg'), fin.get('model'), fin.get('tabs')
        self.kind = 'ml' if cand.startswith(('opt:', 'base:', 'tuned:')) else cand
        if self.kind not in ('ml', 'WofE', 'AE_oneclass'):
            raise ValueError(f'{cand}: no explainable predictor')
        if (self.tabs if self.kind == 'WofE' else self.model) is None:
            raise ValueError(f'{cand}: the fitted model was not kept')
        self.pct = Pct(fin['scores'])
        self.slow = self.kind == 'ml' and self.cfg['algo'] in ('CNN', 'SVM', 'kNN')

    def raw(self, ctx):
        d = self.d
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if self.kind == 'WofE':
                return 1 / (1 + np.exp(-_wofe_cols(d, ctx, self.tabs)[:, -1]))
            if self.kind == 'AE_oneclass':
                X = ctx.Xs; return -((self.model.predict(X) - X) ** 2).mean(1)
            cfg = self.cfg
            if cfg['algo'] == 'CNN':
                return M.score(self.model, ctx.patches(cfg))
            parts = []
            if cfg['inp'] in ('raw', 'raw+latent'):
                parts.append(ctx.Xs[:, np.asarray(cfg['mask'], bool)])
            if 'latent' in cfg['inp']:
                Z, E = ctx.ae(cfg['ae']); parts += [Z, E[:, None]]
            if cfg['wofe']:
                parts.append(_wofe_cols(d, ctx, self.tabs))
            return M.score(self.model, np.column_stack(parts))

    def __call__(self, ctx):
        if self.cand not in ctx.memo:
            ctx.memo[self.cand] = self.pct(self.raw(ctx)).astype(np.float32)   # stored map percentiles are float32
        return ctx.memo[self.cand]


class EnsembleMember:
    """An ensemble inside an ensemble ('all candidates' averages the other ensembles too)."""

    def __init__(self, d, cand, final):
        self.cand = cand; self.kind = 'ensemble'
        self.parts = [make_member(d, c, final) for c in final[cand]['members']]
        self.pct = Pct(final[cand]['scores']); self.slow = any(getattr(q, 'slow', False) for q in self.parts)

    def __call__(self, ctx):
        if self.cand not in ctx.memo:
            ctx.memo[self.cand] = self.pct(np.mean([q(ctx) for q in self.parts], 0)).astype(np.float32)
        return ctx.memo[self.cand]


def make_member(d, cand, final):
    return EnsembleMember(d, cand, final) if cand.startswith('ens:') else Member(d, cand, final[cand])


class Evaluator:
    """f(SRC) for the explained model: column 0 is the explained output, the next columns each member's output."""

    def __init__(self, d, pl, members, combine=None, chunk=20000):
        self.d, self.pl, self.members, self.combine = d, pl, members, combine
        self.chunk = 4000 if any(getattr(m, 'slow', False) for m in members) else chunk
        self.rows = 0

    @property
    def Q(self):
        return 1 + (len(self.members) if self.combine is not None else 0)

    def __call__(self, SRC):
        SRC = np.asarray(SRC, np.int64); out = np.empty((len(SRC), self.Q))
        for s in range(0, len(SRC), self.chunk):
            ctx = _Ctx(self.d, self.pl, SRC[s:s + self.chunk])
            vals = [m(ctx) for m in self.members]
            if self.combine is None:
                out[s:s + self.chunk, 0] = vals[0]
            else:
                out[s:s + self.chunk, 0] = self.combine(np.mean(vals, 0))
                out[s:s + self.chunk, 1:] = np.column_stack(vals)
        self.rows += len(SRC)
        return out

    def same(self, cells):
        cells = np.asarray(cells, np.int64)
        return self(np.repeat(cells[:, None], self.pl.P, 1))


# ============================================================================================ background
def background(d, m=16, seed=0):
    """m real property cells (k-means medoids in standardised layer space) and their weights."""
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(d.cells), min(20000, len(d.cells)), replace=False)
    m = int(min(m, len(sub)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        km = KMeans(m, n_init=3, random_state=seed).fit(d.Xs[sub])
    cells, w = [], []
    for k in range(m):
        idx = sub[km.labels_ == k]
        if not len(idx):
            continue
        cells.append(int(idx[np.argmin(((d.Xs[idx] - km.cluster_centers_[k]) ** 2).sum(1))])); w.append(len(idx))
    w = np.asarray(w, float)
    return np.asarray(cells, np.int64), w / w.sum()


# ============================================================================================ Kernel SHAP
def coalitions(P, nsamples, seed=0):
    """Coalition masks and weights for Kernel SHAP: exact enumeration of the subset sizes the budget covers (small
    sizes and their complements first), kernel-proportional paired sampling for the rest.  Weights sum to 1."""
    rng = np.random.default_rng(seed)
    if P <= 1:
        return np.zeros((0, P), bool), np.zeros(0), True
    if 2 ** P - 2 <= nsamples:                           # every coalition: exact Shapley values
        Z = ((np.arange(1, 2 ** P - 1)[:, None] >> np.arange(P)[None, :]) & 1).astype(bool)
        s = Z.sum(1); w = (P - 1) / (np.array([math.comb(P, int(k)) for k in s]) * s * (P - s))
        return Z, w / w.sum(), True
    from itertools import combinations
    n_sizes = int(math.ceil((P - 1) / 2)); n_paired = int(math.floor((P - 1) / 2))
    wv = np.array([(P - 1) / (i * (P - i)) for i in range(1, n_sizes + 1)])
    wv[:n_paired] *= 2; wv /= wv.sum()
    Zs, ws = [], []; left = int(nsamples); full = 0; rem = wv.copy()
    for i in range(1, n_sizes + 1):
        nsub = math.comb(P, i) * (2 if i <= n_paired else 1)
        if left * rem[i - 1] / rem[i - 1:].sum() / nsub >= 1 - 1e-8 and nsub <= left:
            full += 1; left -= nsub
            each = wv[i - 1] / math.comb(P, i) / (2 if i <= n_paired else 1)
            for c in combinations(range(P), i):
                z = np.zeros(P, bool); z[list(c)] = True
                Zs.append(z); ws.append(each)
                if i <= n_paired:
                    Zs.append(~z); ws.append(each)
        else:
            break
    rest_w = wv[full:]
    if left > 0 and len(rest_w) and rest_w.sum() > 0:
        pr = rest_w / rest_w.sum(); total = rest_w.sum(); seen = {}
        n_draw = max(1, left // 2)
        for _ in range(n_draw):
            size = full + 1 + int(rng.choice(len(pr), p=pr))
            z = np.zeros(P, bool); z[rng.choice(P, size, replace=False)] = True
            for zz in (z, ~z):
                key = zz.tobytes(); seen[key] = seen.get(key, 0) + 1
        k = sum(seen.values())
        for key, c in seen.items():
            Zs.append(np.frombuffer(key, bool).copy()); ws.append(total * c / k)
    Z = np.array(Zs, bool); w = np.asarray(ws, float)
    keep = (Z.sum(1) > 0) & (Z.sum(1) < P)
    return Z[keep], w[keep] / w[keep].sum(), False


def solve_shap(Z, w, v, fx, phi0):
    """Weighted least squares with the efficiency constraint sum(phi) = fx - phi0.
    v: (n, K, Q) coalition values, fx: (n, Q), phi0: (Q,)  ->  phi (n, Q, P)."""
    n, K, Q = v.shape; P = Z.shape[1]
    if P == 1:
        return (fx - phi0)[:, :, None]
    Zf = Z.astype(float); last = Zf[:, -1]
    A = Zf[:, :-1] - last[:, None]                                    # (K, P-1)
    Y = v - phi0[None, None, :] - last[None, :, None] * (fx - phi0)[:, None, :]   # (n, K, Q)
    AtW = A.T * w[None, :]
    G = AtW @ A + 1e-10 * np.eye(P - 1)
    coef = np.linalg.solve(G, AtW @ Y.transpose(1, 0, 2).reshape(K, n * Q))      # (P-1, n*Q)
    coef = coef.reshape(P - 1, n, Q).transpose(1, 2, 0)
    lastphi = (fx - phi0) - coef.sum(2)
    return np.concatenate([coef, lastphi[:, :, None]], 2)


def shap_values(ev, inst, bg, bgw, Z, w, deadline=None, cancel=None, batch_rows=60000, phi0=None):
    """Kernel SHAP for every instance cell.  Returns (phi (n, Q, P), fx (n, Q), phi0 (Q,), n done).
    Stops between instance batches at the deadline (the instances done so far are kept)."""
    P = ev.pl.P; m = len(bg)
    if phi0 is None:
        phi0 = (ev(np.repeat(bg[:, None], P, 1)) * bgw[:, None]).sum(0)
    K = len(Z); nb = max(1, int(batch_rows // max(1, K * m)))
    phis, fxs = [], []
    for s in range(0, len(inst), nb):
        if cancel and cancel():
            break
        if deadline and time.time() > deadline and phis:
            break
        I = np.asarray(inst[s:s + nb], np.int64)
        SRC = np.where(Z[None, :, None, :], I[:, None, None, None], bg[None, None, :, None])   # (nb, K, m, P)
        out = ev(SRC.reshape(-1, P)).reshape(len(I), K, m, -1)
        v = np.einsum('nkmq,m->nkq', out, bgw)
        fx = ev.same(I)
        phis.append(solve_shap(Z, w, v, fx, phi0)); fxs.append(fx)
    if not phis:
        return np.zeros((0, ev.Q, P)), np.zeros((0, ev.Q)), phi0, 0
    phi = np.concatenate(phis); fx = np.concatenate(fxs)
    return phi, fx, phi0, len(phi)


def interaction_partner(phi_p, vals, p):
    """The player whose values best explain the spread of player p's SHAP values (for colouring dependence plots)."""
    best, bq = -1.0, None
    for q in range(vals.shape[1]):
        if q == p or np.std(vals[:, q]) == 0 or np.std(phi_p) == 0:
            continue
        r = abs(np.corrcoef(phi_p, vals[:, q])[0, 1])
        if np.isfinite(r) and r > best:
            best, bq = r, q
    return bq


# ============================================================================================ LIME
def lime(ev, inst, pool, n_samples=1000, seed=0, ridge=1.0):
    """LIME-tabular explanation of one cell.  Returns rows sorted by |weight|, the local fit R2 and prediction."""
    rng = np.random.default_rng(seed); pl = ev.pl; P = pl.P
    SRC = pool[rng.integers(0, len(pool), (n_samples, P))]
    SRC[0] = inst
    Zb = np.column_stack([pl.bins(p, SRC[:, p]) == pl.bins(p, [inst])[0] for p in range(P)]).astype(float)
    y = ev(SRC)[:, 0]
    dist = np.sqrt(((1 - Zb) ** 2).sum(1)); kw = 0.75 * np.sqrt(P)
    sw = np.sqrt(np.exp(-dist ** 2 / kw ** 2))
    from sklearn.linear_model import Ridge
    r = Ridge(alpha=ridge).fit(Zb, y, sample_weight=sw)
    pred = r.predict(Zb)
    ss_res = np.sum(sw * (y - pred) ** 2); ss_tot = np.sum(sw * (y - np.average(y, weights=sw)) ** 2)
    rows = [dict(player=pl.names[p], condition=pl.condition(p, inst), weight=float(r.coef_[p])) for p in range(P)]
    rows.sort(key=lambda t: -abs(t['weight']))
    return dict(rows=rows, intercept=float(r.intercept_), local_pred=float(r.intercept_ + r.coef_.sum()),
                model_pred=float(y[0]), r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan'))


# ============================================================================================ counterfactuals
def counterfactuals(ev, inst, target, above, donors_pool, n_donors=20, max_changes=5, n_keep=3):
    """Fewest-change counterfactuals: copy whole players from real analogue cells (on the desired side of `target`)
    into the cell until its prediction crosses `target` (above=True: reach >= target; False: fall below)."""
    d, pl = ev.d, ev.pl; P = pl.P
    from scipy.spatial import cKDTree
    if not len(donors_pool):
        return dict(found=[], best=None)
    kd = cKDTree(d.Xs[donors_pool])
    _, ii = kd.query(d.Xs[inst], k=min(n_donors, len(donors_pool)))
    donors = donors_pool[np.atleast_1d(ii)]
    f0 = float(ev.same([inst])[0, 0])
    ok = (lambda f: f >= target) if above else (lambda f: f < target)
    better = (lambda a, b: a > b) if above else (lambda a, b: a < b)
    xs0 = d.Xs[inst]
    def cost(p, dn):
        if pl.is_cat(p) or not pl.layers[p]:
            return 1.0
        return float(np.mean(np.abs(d.Xs[dn, pl.layers[p]] - xs0[pl.layers[p]])))
    states = []
    for dn in donors:
        diff = [p for p in range(P) if (pl.value(p, [dn])[0] != pl.value(p, [inst])[0]) or
                (pl.layers[p] and np.any(d.Xs[dn, pl.layers[p]] != xs0[pl.layers[p]]))]
        states.append(dict(donor=int(dn), chosen=[], cand=diff, f=f0))
    for step in range(max_changes):
        live = [s for s in states if not ok(s['f']) and s['cand']]
        if not live:
            break
        rows, owner = [], []
        for si, s in enumerate(live):
            for p in s['cand']:
                src = np.full(P, inst, np.int64); src[s['chosen'] + [p]] = s['donor']
                rows.append(src); owner.append((si, p))
        out = ev(np.array(rows))[:, 0]
        best = {}
        for (si, p), f in zip(owner, out):
            if si not in best or better(f, best[si][1]):
                best[si] = (p, float(f))
        for si, (p, f) in best.items():
            s = live[si]; s['chosen'].append(p); s['cand'].remove(p); s['f'] = f
    sols = []
    for s in states:
        if not ok(s['f']):
            continue
        ch = list(s['chosen'])
        for p in list(ch):                                 # prune changes that are not needed
            if len(ch) == 1:
                break
            src = np.full(P, inst, np.int64); src[[q for q in ch if q != p]] = s['donor']
            f = float(ev(src[None])[0, 0])
            if ok(f):
                ch.remove(p); s['f'] = f
        src = np.full(P, inst, np.int64); src[ch] = s['donor']; s['f'] = float(ev(src[None])[0, 0])
        sols.append(dict(donor=s['donor'], changes=sorted(ch), f=s['f'], cost=sum(cost(p, s['donor']) for p in ch)))
    sols.sort(key=lambda t: (len(t['changes']), t['cost']))
    keep, seen = [], set()
    for s in sols:
        k = tuple(s['changes'])
        if k in seen:
            continue
        seen.add(k); keep.append(s)
        if len(keep) >= n_keep:
            break
    best = None
    if not keep:
        st = max(states, key=lambda s: s['f'] if above else -s['f'])
        best = dict(donor=st['donor'], changes=sorted(st['chosen']), f=st['f'])
    def render(s):
        return dict(analogue_x=float(d.xy[s['donor'], 0]), analogue_y=float(d.xy[s['donor'], 1]), f_after=s['f'],
                    n_changes=len(s['changes']), distance=round(float(s.get('cost', 0.0)), 3),
                    changes=[dict(player=pl.names[p], before=pl.describe(p, inst), after=pl.describe(p, s['donor']),
                                  before_value=float(pl.value(p, [inst])[0]), after_value=float(pl.value(p, [s['donor']])[0]))
                             for p in s['changes']])
    return dict(f_before=f0, target=float(target), direction='raise' if above else 'lower',
                found=[render(s) for s in keep], closest=render(best) if best else None)


# ============================================================================================ conformal: classification
def conformal_classification(y_cal, s_cal, s_all, confidence=0.9):
    """Mondrian (class-conditional) conformal p-values for every cell from calibration scores (percentiles).
    Nonconformity: positive class 1 - s, background class s."""
    a1 = np.sort(1 - s_cal[y_cal == 1]); a0 = np.sort(s_cal[y_cal == 0])
    n1, n0 = len(a1), len(a0)
    p1 = (n1 - np.searchsorted(a1, 1 - s_all, 'left') + 1) / (n1 + 1)
    p0 = (n0 - np.searchsorted(a0, s_all, 'left') + 1) / (n0 + 1)
    eps = 1 - confidence
    in1, in0 = p1 > eps, p0 > eps
    sets = np.where(in1 & in0, 2, np.where(in1, 3, np.where(in0, 1, 0)))
    return p1, p0, sets


def conformal_class_coverage(y, s, fold, levels=(.5, .6, .7, .8, .9, .95)):
    """Fold-by-fold check: calibrate on the other folds, measure on the held-out fold."""
    rows = []
    for c in levels:
        cov1, cov0, size, single = [], [], [], []
        for f in np.unique(fold[fold >= 0]):
            te, ca = fold == f, (fold != f) & (fold >= 0)
            if (y[ca] == 1).sum() < 2 or (y[ca] == 0).sum() < 2:
                continue
            p1, p0, st = conformal_classification(y[ca], s[ca], s[te], c)
            inc1, inc0 = p1 > 1 - c, p0 > 1 - c
            if (y[te] == 1).any(): cov1.append(np.mean(inc1[y[te] == 1]))
            if (y[te] == 0).any(): cov0.append(np.mean(inc0[y[te] == 0]))
            size.append(np.mean(inc1.astype(int) + inc0)); single.append(np.mean(inc1 ^ inc0))
        rows.append(dict(confidence=c, coverage_positive=_m(cov1), coverage_background=_m(cov0),
                         mean_set_size=_m(size), singleton_share=_m(single)))
    return rows


def _m(v):
    return float(np.mean(v)) if len(v) else float('nan')


# ============================================================================================ regression: grade model
REGRESSORS = ['RandomForest', 'ExtraTrees', 'GradBoost', 'Ridge', 'kNN', 'SVR']


def make_regressor(name, seed=0):
    if name == 'RandomForest':
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=.5, n_jobs=1, random_state=seed)
    if name == 'ExtraTrees':
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=.6, n_jobs=1, random_state=seed)
    if name == 'GradBoost':
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, max_depth=4, l2_regularization=1.0,
                                             random_state=seed)
    if name == 'Ridge':
        from sklearn.linear_model import RidgeCV
        return RidgeCV(alphas=np.logspace(-3, 3, 13))
    if name == 'kNN':
        from sklearn.neighbors import KNeighborsRegressor
        return KNeighborsRegressor(n_neighbors=15, weights='distance')
    if name == 'SVR':
        from sklearn.svm import SVR
        return SVR(C=3.0, epsilon=.05, gamma='scale')
    raise KeyError(name)


class GradeMember:
    """The grade model on composite rows: output in the target's own units."""
    kind = 'grade'; slow = False

    def __init__(self, model, inv):
        self.model, self.inv = model, inv

    def __call__(self, ctx):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return self.inv(self.model.predict(ctx.Xs))


def grade_data(d, cap=5000, seed=0):
    """Cells with a measured value, declustered to at most `cap`.  None when there are too few to model."""
    from .data import decluster
    g = getattr(d, 'grade', None)
    if g is None:
        return None
    cells = np.flatnonzero(np.isfinite(g))
    if len(cells) < 30 or len(np.unique(g[cells])) < 10:
        return None
    keep, _ = decluster(d.rc[cells], int(cap), np.random.default_rng(seed))
    return cells[keep]


def fit_grade_model(d, cells, seed=0, confidence=0.9, cutoff=None, cancel=None, log=print):
    """Choose a grade regressor by spatial cross-validation, fit it on every grade cell and map it with conformal
    intervals.  Returns a dict (JSON-friendly summary plus arrays under '_')."""
    from scipy.stats import skew, spearmanr
    from sklearn.model_selection import GroupKFold
    g = d.grade[cells]
    use_log = bool(g.min() >= 0 and skew(g) > 1)
    fwd = (lambda v: np.log1p(np.clip(v, 0, None))) if use_log else (lambda v: np.asarray(v, float))
    inv = (lambda v: np.expm1(v)) if use_log else (lambda v: np.asarray(v, float))
    y = fwd(g); X = d.Xs[cells]
    bc = max(1, int(d.block_cells)); grp = (d.rc[cells, 0] // bc) * 100000 + d.rc[cells, 1] // bc
    k = int(min(5, len(np.unique(grp))))
    if k < 3:
        raise ValueError('the graded cells fall in fewer than 3 spatial blocks')
    folds = list(GroupKFold(n_splits=k).split(X, y, grp))
    fold_of = -np.ones(len(cells), int)
    for i, (_, te) in enumerate(folds):
        fold_of[te] = i
    algos = [a for a in REGRESSORS if a != 'SVR' or len(cells) <= 3000]
    board, oofs = [], {}
    for a in algos + ['Mean (null model)']:
        if cancel and cancel():
            break
        oof = np.empty(len(cells))
        try:
            for tr, te in folds:
                if a.startswith('Mean'):
                    oof[te] = y[tr].mean(); continue
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    oof[te] = make_regressor(a, seed).fit(X[tr], y[tr]).predict(X[te])
        except Exception as e:
            log(f'  grade model {a} failed: {e}'); continue
        oofs[a] = oof
        res = y - oof; go = inv(oof)
        board.append(dict(model=a, rmse=float(np.sqrt(np.mean(res ** 2))), mae=float(np.mean(np.abs(res))),
                          r2=float(1 - np.sum(res ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)),
                          spearman=float(spearmanr(g, go).correlation) if np.std(go) > 0 else float('nan'),
                          rmse_units=float(np.sqrt(np.mean((g - go) ** 2)))))
    board.sort(key=lambda r: r['rmse'])
    best = next(r['model'] for r in board if not r['model'].startswith('Mean'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = make_regressor(best, seed).fit(X, y)
    pred = np.concatenate([model.predict(d.Xs[s:s + 50000]) for s in range(0, len(d.cells), 50000)])
    res = y - oofs[best]; ares = np.sort(np.abs(res)); n = len(ares)
    q = ares[min(n - 1, int(np.ceil((n + 1) * confidence)) - 1)]
    lo, hi = inv(pred - q), inv(pred + q)
    if use_log:
        lo = np.clip(lo, 0, None)
    exceed = None
    if cutoff is not None and np.isfinite(cutoff):
        rs = np.sort(res); yc = fwd(cutoff)
        exceed = (n - np.searchsorted(rs, yc - pred, 'left') + 1) / (n + 1)
    # fold-by-fold coverage of the intervals
    cov = []
    for c in (.5, .6, .7, .8, .9, .95):
        cv_ = []; wid = []
        for f in range(k):
            ca, te = fold_of != f, fold_of == f
            a_ = np.sort(np.abs(res[ca])); qq = a_[min(len(a_) - 1, int(np.ceil((len(a_) + 1) * c)) - 1)]
            cv_.append(np.mean(np.abs(res[te]) <= qq)); wid.append(2 * qq)
        cov.append(dict(confidence=c, coverage=float(np.mean(cv_)), width_model_units=float(np.mean(wid))))
    summary = dict(task='regression', model=best, transform='log1p' if use_log else 'none', cells=int(len(cells)),
                   folds=k, leaderboard=board, confidence=confidence, half_width_model_units=float(q), coverage=cov,
                   cutoff=None if cutoff is None else float(cutoff),
                   measured=dict(min=float(g.min()), median=float(np.median(g)), max=float(g.max()), mean=float(g.mean())))
    return dict(summary=summary, _=dict(model=model, inv=inv, fwd=fwd, pred=inv(pred), lower=lo, upper=hi,
                                        exceed=exceed, cells=cells, oof=inv(oofs[best]), y=g, fold=fold_of))


# ============================================================================================ the stage
class Explainer:
    """Runs every explanation for one task and keeps what the outputs stage needs (target drivers)."""

    def __init__(self, d, pl, ev, task, unit, bg, bgw, Z, w, phi0, exact):
        self.d, self.pl, self.ev, self.task, self.unit = d, pl, ev, task, unit
        self.bg, self.bgw, self.Z, self.w, self.phi0, self.exact = bg, bgw, Z, w, phi0, exact

    def local_shap(self, cells):
        phi, fx, _, n = shap_values(self.ev, np.asarray(cells, np.int64), self.bg, self.bgw, self.Z, self.w,
                                    phi0=self.phi0)
        return phi[:, 0, :], fx[:, 0]


def _plan(ev, P, m, seconds, n_local, n_global_max, log):
    """Pick the number of coalitions and global cells that fit the time budget from a measured cost per row."""
    rng = np.random.default_rng(0)
    pilot = rng.integers(0, len(ev.d.cells), (min(2000, 200 * P), P))
    t0 = time.time(); ev(pilot); per_row = max((time.time() - t0) / len(pilot), 1e-7)
    for K in (min(2 ** P - 2, max(256, 12 * P + 64)), min(2 ** P - 2, max(128, 6 * P + 32)), min(2 ** P - 2, max(64, 2 * P + 16))):
        per_inst = per_row * (K * m + 1)
        n_glob = int(seconds / per_inst) - n_local
        if n_glob >= min(30, n_global_max):
            return K, int(min(n_glob, n_global_max)), per_row
    K = min(2 ** P - 2, max(64, 2 * P + 16))
    return K, max(10, int(seconds / (per_row * (K * m + 1))) - n_local), per_row


def explain_classification(d, pl, members, combine, win_pct, oof, params, edges, seed=0, cancel=None, log=print,
                           deadline=None):
    """Every classification explanation of the selected model.  Returns (summary, arrays, Explainer)."""
    rng = np.random.default_rng(seed)
    ev = Evaluator(d, pl, members, combine)
    # fidelity: the rebuilt predictor must reproduce the map
    chk = rng.choice(len(d.cells), min(400, len(d.cells)), replace=False)
    fid = float(np.max(np.abs(ev.same(chk)[:, 0] - win_pct[chk])))
    log(f'  Explained model reproduces the map: max difference {fid:.2e} percentile over {len(chk)} cells.')
    m = 16 if len(d.cells) > 2000 else 8
    bg, bgw = background(d, m, seed)
    secs = max(30.0, (deadline - time.time()) * .55) if deadline else 300.0
    n_cases = int(params.get('xai_cases', 6))
    K, n_glob, per_row = _plan(ev, pl.P, len(bg), secs, n_cases, int(params.get('xai_samples', 200)), log)
    Z, w, exact = coalitions(pl.P, K, seed)
    log(f'  SHAP: {pl.P} players, {len(Z)} coalitions ({"exact Shapley values" if exact else "kernel-weighted sample"}), '
        f'{len(bg)} background cells, up to {n_glob} cells for the global picture ({per_row * 1e6:.0f} us per evaluation).')
    # ---- the cells explained one by one
    cases = pick_cases_classification(d, win_pct, edges, params, n_cases)
    phi0 = (ev(np.repeat(bg[:, None], pl.P, 1)) * bgw[:, None]).sum(0)
    case_cells = np.array([c['cell'] for c in cases], np.int64)
    phi_c, fx_c, _, _ = shap_values(ev, case_cells, bg, bgw, Z, w, phi0=phi0, cancel=cancel)
    # ---- the global sample
    glob = global_sample(d, win_pct, n_glob, rng)
    shap_deadline = time.time() + secs
    phi_g, fx_g, _, ng = shap_values(ev, glob, bg, bgw, Z, w, deadline=shap_deadline, cancel=cancel, phi0=phi0)
    glob = glob[:ng]
    log(f'  SHAP done for {len(case_cells)} case cells and {ng} sample cells (additivity error '
        f'{float(np.max(np.abs(phi_g[:, 0].sum(1) - (fx_g[:, 0] - phi0[0])))) if ng else 0:.1e}).')
    vals = np.column_stack([pl.value(p, glob) for p in range(pl.P)]) if ng else np.zeros((0, pl.P))
    imp = np.abs(phi_g[:, 0]).mean(0) if ng else np.zeros(pl.P)
    order = list(np.argsort(-imp))
    direction = []
    for p in range(pl.P):
        if ng < 5 or pl.is_cat(p) or np.std(vals[:, p]) == 0 or np.std(phi_g[:, 0, p]) == 0:
            direction.append(float('nan')); continue
        from scipy.stats import spearmanr
        direction.append(float(spearmanr(vals[:, p], phi_g[:, 0, p]).correlation))
    member_names = [mb.cand for mb in members] if combine is not None else []
    member_imp = {mn: (np.abs(phi_g[:, 1 + i]).mean(0).tolist() if ng else []) for i, mn in enumerate(member_names)}
    # ---- LIME and counterfactuals on the cases
    pool = rng.choice(len(d.cells), min(5000, len(d.cells)), replace=False)
    high_edge, low_edge = edges[1], edges[0]
    above_pool = np.flatnonzero(win_pct >= high_edge + .01); below_pool = np.flatnonzero(win_pct < low_edge - .01)
    for i, c in enumerate(cases):
        if cancel and cancel():
            break
        c['shap'] = phi_c[i, 0].tolist(); c['f'] = float(fx_c[i, 0])
        c['lime'] = lime(ev, c['cell'], pool, int(params.get('xai_lime_samples', 1000)), seed + i)
        if c['f'] < high_edge:
            c['counterfactual'] = counterfactuals(ev, c['cell'], high_edge, True, above_pool)
        else:
            c['counterfactual'] = counterfactuals(ev, c['cell'], low_edge, False, below_pool)
        c['class'] = CLASS_NAMES[int(1 + np.searchsorted(np.array(edges), c['f'], side='right'))]
        cf = c['counterfactual']
        for s in cf['found'] + ([cf['closest']] if cf.get('closest') else []):
            s['class_after'] = CLASS_NAMES[int(1 + np.searchsorted(np.array(edges), s['f_after'], side='right'))]
    # ---- conformal prediction
    conf = float(params.get('xai_confidence', 90)) / 100
    ok = np.isfinite(oof['pct'])
    p1, p0, sets = conformal_classification(oof['y'][ok], oof['pct'][ok], win_pct, conf)
    cov = conformal_class_coverage(oof['y'][ok], oof['pct'][ok], oof['fold'][ok])
    set_share = {SET_NAMES[k]: float(np.mean(sets == k) * 100) for k in (3, 2, 1, 0)}
    by_class = {}
    cls = 1 + np.searchsorted(np.array(edges), win_pct, side='right')
    for k_, nm in CLASS_NAMES.items():
        s_ = sets[cls == k_]
        by_class[nm] = {SET_NAMES[j]: float(np.mean(s_ == j) * 100) if len(s_) else 0.0 for j in (3, 2, 1, 0)}
    summary = dict(task='classification', output='prospectivity percentile (0-1)', unit='percentile',
                   fidelity_max_diff=fid, players=pl.table(), player_names=pl.names, correlated_pairs=pl.correlations,
                   background_cells=len(bg), coalitions=int(len(Z)), exact=bool(exact), base_value=float(phi0[0]),
                   global_cells=int(ng), importance=[dict(player=pl.names[p], mean_abs_shap=float(imp[p]),
                                                          direction=direction[p], layers=', '.join(pl.members[p]),
                                                          effect=effect_profile(pl, p, vals[:, p], phi_g[:, 0, p]) if ng else None)
                                                     for p in order],
                   members=member_names, member_importance=member_imp,
                   cases=[{k: v for k, v in c.items() if k != 'cell'} | dict(cell=int(c['cell'])) for c in cases],
                   conformal=dict(confidence=conf, calibration_positive=int((oof['y'][ok] == 1).sum()),
                                  calibration_background=int((oof['y'][ok] == 0).sum()), coverage=cov,
                                  set_area_pct=set_share, sets_by_class=by_class))
    arrays = dict(glob=glob, phi=phi_g[:, 0] if ng else np.zeros((0, pl.P)), fx=fx_g[:, 0] if ng else np.zeros(0),
                  vals=vals, phi_members=phi_g[:, 1:] if ng else None, p1=p1, p0=p0, sets=sets)
    return summary, arrays, Explainer(d, pl, ev, 'classification', 'percentile', bg, bgw, Z, w, phi0, exact)


def explain_regression(d, pl, gm, params, seed=0, cancel=None, log=print, deadline=None, cutoff=None):
    """SHAP / LIME / counterfactuals of the grade model (the conformal part is in fit_grade_model)."""
    rng = np.random.default_rng(seed + 11)
    A = gm['_']; S = gm['summary']
    ev = Evaluator(d, pl, [GradeMember(A['model'], A['inv'])])
    m = 16 if len(d.cells) > 2000 else 8
    bg, bgw = background(d, m, seed + 1)
    secs = max(20.0, (deadline - time.time()) * .6) if deadline else 200.0
    n_cases = int(params.get('xai_cases', 6))
    K, n_glob, _ = _plan(ev, pl.P, len(bg), secs, n_cases, int(params.get('xai_samples', 200)), log)
    Z, w, exact = coalitions(pl.P, K, seed + 1)
    phi0 = (ev(np.repeat(bg[:, None], pl.P, 1)) * bgw[:, None]).sum(0)
    pred = A['pred']; cells = A['cells']
    cases = pick_cases_regression(d, A, n_cases)
    cc = np.array([c['cell'] for c in cases], np.int64)
    phi_c, fx_c, _, _ = shap_values(ev, cc, bg, bgw, Z, w, phi0=phi0, cancel=cancel)
    n_s = int(min(n_glob, len(d.cells)))
    glob = np.unique(np.r_[rng.choice(cells, min(len(cells), n_s // 2), replace=False),
                           rng.choice(len(d.cells), n_s - min(len(cells), n_s // 2), replace=False)])
    rng.shuffle(glob)
    phi_g, fx_g, _, ng = shap_values(ev, glob, bg, bgw, Z, w, deadline=time.time() + secs, cancel=cancel, phi0=phi0)
    glob = glob[:ng]
    vals = np.column_stack([pl.value(p, glob) for p in range(pl.P)]) if ng else np.zeros((0, pl.P))
    imp = np.abs(phi_g[:, 0]).mean(0) if ng else np.zeros(pl.P); order = list(np.argsort(-imp))
    from scipy.stats import spearmanr
    direction = [float(spearmanr(vals[:, p], phi_g[:, 0, p]).correlation) if ng >= 5 and not pl.is_cat(p) and np.std(vals[:, p]) > 0
                 and np.std(phi_g[:, 0, p]) > 0 else float('nan') for p in range(pl.P)]
    pool = rng.choice(len(d.cells), min(5000, len(d.cells)), replace=False)
    thr = cutoff if cutoff is not None and np.isfinite(cutoff) else float(np.quantile(pred, .9))
    hi_pool = np.flatnonzero(pred >= thr * 1.02 if thr > 0 else pred >= thr); lo_pool = np.flatnonzero(pred < thr * .98)
    for i, c in enumerate(cases):
        if cancel and cancel():
            break
        c['shap'] = phi_c[i, 0].tolist(); c['f'] = float(fx_c[i, 0])
        c['lime'] = lime(ev, c['cell'], pool, int(params.get('xai_lime_samples', 1000)), seed + 50 + i)
        c['counterfactual'] = (counterfactuals(ev, c['cell'], thr, True, hi_pool) if c['f'] < thr else
                               counterfactuals(ev, c['cell'], thr, False, lo_pool))
    log(f'  Grade SHAP done for {len(cc)} case cells and {ng} sample cells.')
    S.update(output=f'predicted {S.get("attribute") or "grade"}', unit=S.get('attribute') or 'grade',
             base_value=float(phi0[0]), global_cells=int(ng), coalitions=int(len(Z)), exact=bool(exact),
             counterfactual_threshold=float(thr), player_names=pl.names,
             importance=[dict(player=pl.names[p], mean_abs_shap=float(imp[p]), direction=direction[p],
                              layers=', '.join(pl.members[p]),
                              effect=effect_profile(pl, p, vals[:, p], phi_g[:, 0, p]) if ng else None) for p in order],
             cases=[{k: v for k, v in c.items() if k != 'cell'} | dict(cell=int(c['cell'])) for c in cases])
    arrays = dict(glob=glob, phi=phi_g[:, 0] if ng else np.zeros((0, pl.P)), fx=fx_g[:, 0] if ng else np.zeros(0), vals=vals)
    return S, arrays, Explainer(d, pl, ev, 'regression', S['unit'], bg, bgw, Z, w, phi0, exact)


def effect_profile(pl, p, v, phi, n_bins=5):
    """How unit p moves the prediction along its range: mean SHAP per value bin (per class for categorical units),
    and the value where the push changes sign.  Feeds the plain-language narrative of the reports."""
    v, phi = np.asarray(v, float), np.asarray(phi, float)
    if len(v) < 5:
        return None
    if pl.is_cat(p):
        cats = []
        for c in np.unique(v):
            m = v == c
            cats.append(dict(label=pl.label(p, c), n=int(m.sum()), mean_shap=float(phi[m].mean())))
        return dict(kind='categorical', categories=sorted(cats, key=lambda r: -r['mean_shap']))
    e = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))
    if len(e) < 3:
        return None
    k = np.clip(np.searchsorted(e, v, side='right') - 1, 0, len(e) - 2)
    bins = [dict(lo=float(e[i]), hi=float(e[i + 1]), n=int((k == i).sum()), mean_shap=float(phi[k == i].mean()))
            for i in range(len(e) - 1) if (k == i).any()]
    cross = [float(a['hi']) for a, b in zip(bins[:-1], bins[1:]) if np.sign(a['mean_shap']) != np.sign(b['mean_shap'])
             and abs(a['mean_shap'] - b['mean_shap']) > 1e-9]
    return dict(kind='continuous', bins=bins, crossovers=cross)


# ============================================================================================ case selection
def pick_cases_classification(d, pct, edges, params, n):
    from scipy.spatial import cKDTree
    out, used = [], set()

    def add(cell, why):
        if cell is None or int(cell) in used or len(out) >= n:
            return
        used.add(int(cell)); out.append(dict(cell=int(cell), case=why, x=float(d.xy[cell, 0]), y=float(d.xy[cell, 1]),
                                             known=str(d.kind[list(d.lab).index(cell)]) if cell in set(d.lab.tolist()) else ''))
    add(int(np.argmax(pct)), 'Highest-ranked cell of the map')
    sampled = d.lab[d.kind != 'pseudo']
    if len(sampled):
        dist, _ = cKDTree(d.xy[sampled]).query(d.xy)
        far = np.flatnonzero(dist > float(params.get('pseudo_min_m', 300)))
        if len(far):
            add(int(far[np.argmax(pct[far])]), 'Best untested cell (away from every sample)')
    pos = d.lab[d.y == 1]
    if len(pos):
        add(int(pos[np.argmax(pct[pos])]), 'Known positive scored highest')
        lo_ = int(pos[np.argmin(pct[pos])])
        add(lo_, 'Known positive scored lowest' + (' (missed: below High)' if pct[lo_] < edges[1] else ''))
    near = np.flatnonzero((pct < edges[1]) & (pct >= edges[1] - .05))
    if len(near):
        add(int(near[np.argmax(pct[near])]), 'Just below the High class')
    low = np.flatnonzero(pct < edges[0])
    if len(low):
        add(int(low[np.argsort(pct[low])[len(low) // 2]]), 'Typical Low-class cell')
    return out


def pick_cases_regression(d, A, n):
    cells, pred_all, y, oof = A['cells'], A['pred'], A['y'], A['oof']
    out, used = [], set()

    def add(cell, why, measured=None):
        if int(cell) in used or len(out) >= n:
            return
        used.add(int(cell)); out.append(dict(cell=int(cell), case=why, x=float(d.xy[cell, 0]), y=float(d.xy[cell, 1]),
                                             measured=None if measured is None else float(measured)))
    add(int(np.argmax(pred_all)), 'Highest predicted grade')
    i = int(np.argmax(y)); add(cells[i], 'Highest measured grade', y[i])
    r = y - oof
    i = int(np.argmax(r)); add(cells[i], 'Most under-predicted sample', y[i])
    i = int(np.argmin(r)); add(cells[i], 'Most over-predicted sample', y[i])
    i = int(np.argsort(y)[len(y) // 2]); add(cells[i], 'Median measured sample', y[i])
    add(int(np.argsort(pred_all)[len(pred_all) // 2]), 'Typical cell (median prediction)')
    return out


def global_sample(d, pct, n, rng):
    """Cells for the global SHAP picture: 60% random property cells, 20% positives, 20% from the top 10% of the map."""
    n = int(max(1, n))
    a = rng.choice(len(d.cells), min(len(d.cells), int(n * .6) + 1), replace=False)
    pos = d.lab[d.y == 1]
    b = rng.choice(pos, min(len(pos), int(n * .2) + 1), replace=False) if len(pos) else np.zeros(0, int)
    top = np.flatnonzero(pct >= .9)
    c = rng.choice(top, min(len(top), int(n * .2) + 1), replace=False) if len(top) else np.zeros(0, int)
    s = np.unique(np.r_[a, b, c]).astype(np.int64)
    rng.shuffle(s)
    return s[:n]


# ============================================================================================ entry point
def run(d, final, winner, win_pct, res, folds, params, edges, seed=0, cancel=None, log=print):
    """The XAI stage.  Returns (summary dict for results.json, map arrays, figure data, explainers)."""
    t_end = time.time() + 60 * max(1.0, float(params.get('xai_minutes', 10) or 10))
    doc = (d.meta or {}).get('feature_doc', {})
    pl = Players(d, float(params.get('xai_group_corr', 0.9) or 0), seed, doc)
    log(f'Explainable AI: {pl.P} explanation players from {d.nfeat} input layers'
        + (f' ({len(pl.correlations)} near-duplicate layer pairs grouped)' if pl.correlations else '') + '.')
    want = str(params.get('xai_task', 'auto'))
    summary, maps, figdata, explainers = dict(tasks=[]), {}, {}, {}
    # ---------------- classification
    if want in ('auto', 'classification', 'both') or want == 'regression':
        W = final[winner]
        mem_c = W.get('members') or [winner]
        try:
            members = [make_member(d, c, final) for c in mem_c]
            combine = Pct(W['scores']) if winner.startswith('ens:') else None
            oof = dict(y=np.zeros(len(d.lab), int), pct=np.full(len(d.lab), np.nan), fold=-np.ones(len(d.lab), int))
            for x in res:
                if x['cand'] == winner and x['rep'] == 0:
                    oof['pct'][x['te']] = x['te_pct']; oof['fold'][x['te']] = x['fold']
            oof['y'] = d.y.copy()
            share = .55 if want != 'regression' else .2
            s, a, ex = explain_classification(d, pl, members, combine, win_pct, oof, params, edges, seed, cancel, log,
                                              deadline=time.time() + (t_end - time.time()) * share)
            summary['classification'] = s; summary['tasks'].append('classification')
            figdata['classification'] = a; explainers['classification'] = ex
            maps.update(conformal_p_prospective=a['p1'], conformal_p_background=a['p0'],
                        conformal_set=a['sets'].astype(float))
        except Exception as e:
            log(f'  Classification explanations failed: {type(e).__name__}: {e}')
            summary['classification_error'] = f'{type(e).__name__}: {e}'
    # ---------------- regression
    cells = grade_data(d, int(params.get('max_positive_cells', 3000) or 3000) + int(params.get('max_negative_cells', 3000) or 3000), seed)
    targets = (d.meta or {}).get('targets', [])
    # the grade comes from targets with measured values; label columns (categorical) carry none
    graded = [t for t in targets if t.get('value_type', 'numeric') in ('numeric', 'integer', 'ordinal')]
    attr = next((t.get('attribute') for t in graded if t.get('attribute')), None)
    cuts = [t['cutoff'] for t in graded if t.get('cutoff') is not None]
    cutoff = float(min(cuts)) if cuts else None
    if want in ('auto', 'regression', 'both'):
        if cells is None:
            msg = ('The targets carry no measured values (or fewer than 30 cells / 10 distinct values): the target data '
                   'is binary, so only the classification explanations apply.')
            log('  ' + msg); summary['regression_note'] = msg
        else:
            try:
                log(f'  Grade regression: {len(cells):,} cells with measured {attr or "values"}; choosing a regressor by '
                    f'spatial cross-validation.')
                gm = fit_grade_model(d, cells, seed, float(params.get('xai_confidence', 90)) / 100, cutoff, cancel, log)
                gm['summary']['attribute'] = attr
                b = gm['summary']['leaderboard'][0]
                log(f'  Grade model: {gm["summary"]["model"]} (spatial-CV R2 {b["r2"]:.3f}, RMSE {b["rmse"]:.3f}'
                    f'{" log units" if gm["summary"]["transform"] != "none" else ""}).')
                s, a, ex = explain_regression(d, pl, gm, params, seed, cancel, log, deadline=t_end, cutoff=cutoff)
                summary['regression'] = s; summary['tasks'].append('regression')
                A = gm['_']
                a.update(oof=A['oof'], y=A['y'], cells=A['cells'], fold=A['fold'])
                figdata['regression'] = a; explainers['regression'] = ex
                maps.update(grade_pred=A['pred'], grade_lower=A['lower'], grade_upper=A['upper'])
                if A['exceed'] is not None:
                    maps['grade_exceed'] = A['exceed']
            except Exception as e:
                log(f'  Grade regression explanations failed: {type(e).__name__}: {e}')
                summary['regression_error'] = f'{type(e).__name__}: {e}'
    summary['players'] = pl.table()
    cl = {}
    for p in range(pl.P):
        if pl.is_cat(p):
            codes = np.unique(pl.value(p, np.arange(len(d.cells))))
            cl[pl.names[p]] = {str(int(c)): pl.label(p, c) for c in codes}
    summary['category_labels'] = cl
    return summary, maps, figdata, explainers, pl


def target_drivers(explainer, cells, k=3):
    """Top k SHAP drivers of each cell (for the priority-target table)."""
    phi, fx = explainer.local_shap(cells)
    out = []
    for i in range(len(cells)):
        o = np.argsort(-np.abs(phi[i]))[:k]
        out.append([(explainer.pl.names[p], float(phi[i, p])) for p in o])
    return out, fx
