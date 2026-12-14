"""Unmixing: from the sample values back to the source units, with honest checks of how well it works.

Problem (convex, solved to the global optimum, as in Barnes & Lipp 2024): find x >= x_min (source concentration of
each unit divided by a scale m, the geometric median of the samples; x_min = half the lowest sample value / m, so no
unit can fall below the censored background, which would let a sub-catchment without its own sample collapse to
zero) minimising

    sum_j ((m (G x)_j - o_j) / o_j)^2                relative misfit at the samples
  + lam * (N/E) * sum_(a,b adjacent) (x_a - x_b)^2   smoothness between neighbouring units (E edges)
  + mu * (N/K) * sum_k (x_k - 1)^2                   a weak pull to the scale where the data say nothing

Relative misfit treats a 2x error the same at 5 ppb and at 500 ppb, the natural scale for gold. The smoothing weight
lam is chosen by cross-validation (leave-one-out up to 60 samples, else 10 folds; spatial blocks for slope and
in-place data): each held-out sample is predicted from a model fitted without it, the error is
|log10(predicted / observed)|, and lam minimises its root mean square (the median would be blind to the few
anomalous samples that matter; of the lambdas within 2% of the best, the smoothest is kept). The same folds score two baselines that use no drainage or slope physics: the
geometric median, and inverse-distance weighting of the neighbouring samples.
"""
from __future__ import annotations

import numpy as np

LAMBDAS = np.logspace(-3, 1.5, 10)
MU = 1e-3


def _is_sparse(G):
    return hasattr(G, 'tocsr')


def solve(G, o, m, edges, lam, rows=None, x0=None, lb=None):
    from scipy import sparse
    from scipy.optimize import lsq_linear
    N = G.shape[0] if rows is None else len(rows)
    K = G.shape[1]
    Gr = G if rows is None else G[rows]
    orr = o if rows is None else o[rows]
    E = max(len(edges), 1)
    w = m / orr
    lo = float(0.5 * np.min(o) / m) if lb is None else float(lb)
    if _is_sparse(Gr) or K > 400:
        Gs = sparse.csr_matrix(Gr)
        Ad = sparse.diags(w) @ Gs
        parts = [Ad]
        if len(edges):
            ne = len(edges); ii = np.repeat(np.arange(ne), 2); jj = edges.ravel(); vv = np.tile([1.0, -1.0], ne)
            parts.append(np.sqrt(lam * N / E) * sparse.csr_matrix((vv, (ii, jj)), shape=(ne, K)))
        parts.append(np.sqrt(MU * N / K) * sparse.identity(K, format='csr'))
        A = sparse.vstack(parts).tocsr()
        b = np.concatenate([np.ones(N), np.zeros(len(edges)), np.full(K, np.sqrt(MU * N / K))])
        res = lsq_linear(A, b, bounds=(lo, np.inf), lsmr_tol='auto', max_iter=2000, method='trf')
    else:
        Ad = w[:, None] * np.asarray(Gr)
        parts = [Ad]
        if len(edges):
            R = np.zeros((len(edges), K)); R[np.arange(len(edges)), edges[:, 0]] = 1; R[np.arange(len(edges)), edges[:, 1]] = -1
            parts.append(np.sqrt(lam * N / E) * R)
        parts.append(np.sqrt(MU * N / K) * np.eye(K))
        A = np.vstack(parts)
        b = np.concatenate([np.ones(N), np.zeros(len(edges)), np.full(K, np.sqrt(MU * N / K))])
        res = lsq_linear(A, b, bounds=(lo, np.inf), method='bvls' if K <= 150 else 'trf')
    return np.maximum(res.x, lo)


def predict(G, x, m, rows=None):
    Gr = G if rows is None else G[rows]
    p = np.asarray(Gr @ x).ravel() * m
    return np.maximum(p, 1e-12)


def folds_for(S, kind, n_folds, seed):
    N = len(S['obs'])
    rng = np.random.default_rng(seed)
    if n_folds <= 0:
        n_folds = N if N <= 60 else 10
    n_folds = min(n_folds, N)
    if n_folds == N:
        return np.arange(N), 'leave-one-out'
    if kind == 'drainage':
        f = rng.permutation(np.arange(N) % n_folds)
        return f, f'{n_folds} random folds'
    # spatial blocks for slope / in-place data (nearby samples share ground, so random folds would be optimistic)
    x, y = S['x'], S['y']
    nb = int(np.ceil(np.sqrt(n_folds * 4)))
    bx = np.minimum(((x - x.min()) / (np.ptp(x) + 1e-9) * nb).astype(int), nb - 1)
    by = np.minimum(((y - y.min()) / (np.ptp(y) + 1e-9) * nb).astype(int), nb - 1)
    tiles = bx * nb + by
    ut = np.unique(tiles)
    tf = rng.permutation(np.arange(len(ut)) % n_folds)
    return tf[np.searchsorted(ut, tiles)], f'{n_folds} spatial-block folds ({nb} x {nb} tiles)'


def cv_errors(G, o, m, edges, lam, folds):
    p = np.zeros(len(o))
    for f in np.unique(folds):
        te = np.flatnonzero(folds == f); tr = np.flatnonzero(folds != f)
        x = solve(G, o, m, edges, lam, rows=tr, lb=0.5 * np.min(o) / m)
        p[te] = predict(G, x, m, rows=te)
    return np.abs(np.log10(p / o)), p


def baselines(S, folds):
    """Held-out error of the geometric median and of inverse-distance weighting (power 2, 8 neighbours, log values)."""
    from scipy.spatial import cKDTree
    o = S['obs']; lo = np.log(o); xy = np.column_stack([S['x'], S['y']])
    pm = np.zeros(len(o)); pi = np.zeros(len(o))
    for f in np.unique(folds):
        te = np.flatnonzero(folds == f); tr = np.flatnonzero(folds != f)
        pm[te] = np.exp(np.median(lo[tr]))
        k = min(8, len(tr))
        d, i = cKDTree(xy[tr]).query(xy[te], k=k)
        d = np.atleast_2d(d).reshape(len(te), k); i = np.atleast_2d(i).reshape(len(te), k)
        w = 1.0 / np.maximum(d, 1.0) ** 2
        pi[te] = np.exp((w * lo[tr][i]).sum(1) / w.sum(1))
    return dict(median=np.abs(np.log10(pm / o)), idw=np.abs(np.log10(pi / o)), p_idw=pi)


def choose_lambda(G, o, m, edges, folds, log=None, cancel=None):
    rows = []
    best = None
    for lam in LAMBDAS:
        if cancel and cancel():
            from ..engine.optimizers import Cancelled
            raise Cancelled()
        e, p = cv_errors(G, o, m, edges, lam, folds)
        rmse = float(np.sqrt(np.mean(e ** 2)))
        rows.append(dict(lam=float(lam), rmse=rmse, median=float(np.median(e))))
        if best is None or rmse < best[1]:
            best = (lam, rmse, e, p)
    # the smoothest lambda within 2% of the best error (do not over-fit the noise)
    tol = best[1] * 1.02 + 1e-9
    lam_sel = max(r['lam'] for r in rows if r['rmse'] <= tol)
    if lam_sel != best[0]:
        e, p = cv_errors(G, o, m, edges, lam_sel, folds)
    else:
        e, p = best[2], best[3]
    return float(lam_sel), e, p, rows


def summarise(e, p, o):
    lo, lp = np.log10(o), np.log10(p)
    from scipy.stats import spearmanr
    ss = float(((lo - lo.mean()) ** 2).sum())
    return dict(median_err=float(np.median(e)), mean_err=float(np.mean(e)), rmse_log10=float(np.sqrt(np.mean((lp - lo) ** 2))),
                r2_log=float(1 - ((lp - lo) ** 2).sum() / ss) if ss > 0 else float('nan'),
                spearman=float(spearmanr(lo, lp)[0]) if len(o) > 2 else float('nan'),
                within_2x=float(np.mean(e <= np.log10(2))))


def adopt(e_def, e_var, alpha, gain):
    """A variant replaces the default only if its held-out errors are significantly and materially smaller."""
    from scipy.stats import wilcoxon
    d = e_def ** 2 - e_var ** 2
    md, mv = float(np.sqrt(np.mean(e_def ** 2))), float(np.sqrt(np.mean(e_var ** 2)))
    if np.allclose(d, 0):
        return False, 1.0, 0.0
    try:
        pval = float(wilcoxon(d, alternative='greater', zero_method='zsplit').pvalue)
    except ValueError:
        pval = 1.0
    rel = (md - mv) / md if md > 0 else 0.0
    return bool(pval < alpha and rel >= gain), pval, rel


def bootstrap(G, o, m, edges, lam, sigma, B, seed, cancel=None):
    rng = np.random.default_rng(seed)
    X = np.zeros((B, G.shape[1]))
    for b in range(B):
        if cancel and cancel():
            from ..engine.optimizers import Cancelled
            raise Cancelled()
        ob = o * np.exp(sigma * rng.standard_normal(len(o)))
        X[b] = solve(G, ob, m, edges, lam, lb=0.5 * np.min(o) / m)
    return X


def resolution(G, o, m, edges, lam, max_k=2500):
    """Diagonal of the (linearised) model resolution matrix R = H^-1 Gw'Gw: 1 = the unit is fully resolved by the
    samples, 0 = its estimate comes only from smoothing and the prior scale."""
    K = G.shape[1]
    if K > max_k:
        return None
    N = G.shape[0]; E = max(len(edges), 1)
    Gd = G.toarray() if _is_sparse(G) else np.asarray(G)
    Gw = (m / o)[:, None] * Gd
    GtG = Gw.T @ Gw
    R = np.zeros((len(edges), K))
    if len(edges):
        R[np.arange(len(edges)), edges[:, 0]] = 1; R[np.arange(len(edges)), edges[:, 1]] = -1
    Hm = GtG + lam * N / E * (R.T @ R) + MU * N / K * np.eye(K)
    try:
        return np.clip(np.diag(np.linalg.solve(Hm, GtG)), 0, 1)
    except np.linalg.LinAlgError:
        return None


def recovery(G, m, edges, lam, sigma, W, n_tests, seed, contrast=10.0, cancel=None):
    """Point-spread test: put one source (contrast x background) in a unit, make the samples it would give with the
    measured noise, invert, and see whether the largest inferred excess productivity W_k (x_k - 1) is that unit
    (hit) or one of its neighbours (near)."""
    K = G.shape[1]
    rng = np.random.default_rng(seed + 7)
    nb = [set() for _ in range(K)]
    for a, b in edges:
        nb[a].add(b); nb[b].add(a)
    Gd = G
    seen = np.flatnonzero(np.asarray(abs(G).sum(0)).ravel() > 0)          # units some sample sees
    test = rng.choice(seen, min(n_tests, len(seen)), replace=False) if len(seen) else np.array([], int)
    out = np.full(K, np.nan)
    for k in test:
        if cancel and cancel():
            from ..engine.optimizers import Cancelled
            raise Cancelled()
        x = np.ones(K); x[k] = contrast
        o = predict(Gd, x, m) * np.exp(sigma * rng.standard_normal(G.shape[0]))
        xh = solve(Gd, o, m, edges, lam, lb=0.5 * np.min(o) / m)
        j = int(np.argmax(W * (xh - 1)))
        out[k] = 1.0 if j == k else (0.5 if j in nb[k] else 0.0)
    return out, test


def eda_threshold(o):
    """Upper inner fence of the exploratory boxplot of log10 values (Tukey: Q3 + 1.5 IQR): the exploratory-data-
    analysis threshold used in catchment-basin modelling of stream sediment anomalies (Carranza, "Catchment basin
    modelling of stream sediment anomalies revisited: incorporation of EDA and fractal analysis")."""
    lo = np.log10(o)
    q1, q3 = np.percentile(lo, [25, 75])
    return float(10 ** (q3 + 1.5 * (q3 - q1)))
