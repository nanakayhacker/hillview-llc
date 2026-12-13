"""Learned and knowledge-driven features offered to the search: autoencoders and weights of evidence."""
from __future__ import annotations

import warnings

import numpy as np

AE_VARIANTS = [(2, 12), (3, 12), (3, 24), (4, 24), (6, 24), (2, 24), (4, 12), (6, 12), (8, 32), (5, 16), (3, 8), (4, 32)]


def ae_grid(n):
    return AE_VARIANTS[:max(1, int(n))]


def _encode(m, X, nlayers):
    a = X
    for Wt, b in zip(m.coefs_[:nlayers], m.intercepts_[:nlayers]):
        a = np.tanh(a @ Wt + b)
    return a


def train_autoencoders(d, n_variants, seed=0, cancel=None, log=print):
    """Unsupervised bottleneck autoencoders on the whole property (no labels involved, so no leakage)."""
    from sklearn.neural_network import MLPRegressor
    rng = np.random.default_rng(seed)
    sub = d.Xs[rng.choice(len(d.Xs), min(20000, len(d.Xs)), replace=False)]
    d.Z, d.E, d.ae_info = [], [], []
    d.ae_models, d.ae_err_stats = [], []                  # kept so the explainers can re-encode perturbed cells
    for i, (k, h) in enumerate(ae_grid(n_variants)):
        if cancel and cancel(): break
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = MLPRegressor(hidden_layer_sizes=(h, k, h), activation='tanh', max_iter=300, early_stopping=True,
                             random_state=seed + i).fit(sub, sub)
        err = np.log1p(((m.predict(d.Xs) - d.Xs) ** 2).mean(1))
        d.Z.append(_encode(m, d.Xs, 2)); d.E.append((err - err.mean()) / (err.std() + 1e-12))
        d.ae_models.append(m); d.ae_err_stats.append((float(err.mean()), float(err.std() + 1e-12)))
        d.ae_info.append(dict(variant=i, latent=k, hidden=h, recon_mse=float(np.expm1(err).mean())))
        log(f'Autoencoder {i + 1}: {d.Xs.shape[1]}-{h}-{k}-{h}-{d.Xs.shape[1]}, reconstruction MSE {d.ae_info[-1]["recon_mse"]:.3f}')
    return d.ae_info


def novelty(d, seed=0):
    """Novelty layer: reconstruction error of a wider autoencoder trained on the whole property, as a percentile."""
    from sklearn.neural_network import MLPRegressor
    from scipy.stats import rankdata
    rng = np.random.default_rng(seed)
    sub = d.Xs[rng.choice(len(d.Xs), min(20000, len(d.Xs)), replace=False)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = MLPRegressor(hidden_layer_sizes=(24, 6, 24), activation='tanh', max_iter=300, early_stopping=True,
                         random_state=seed).fit(sub, sub)
    err = ((m.predict(d.Xs) - d.Xs) ** 2).mean(1)
    return rankdata(err) / len(err), err


def extrapolation_distance(d, rows=None):
    """Distance in standardised feature space from each cell to its nearest labelled training cell (z units)."""
    from scipy.spatial import cKDTree
    lab = d.lab if rows is None else d.lab[rows]
    dist, _ = cKDTree(d.Xs[lab]).query(d.Xs, k=1)
    return dist


def oneclass_ae(d, pos_cells, seed=0, return_model=False):
    """Presence-only baseline: an autoencoder trained on the positives; score = minus reconstruction error."""
    from sklearn.neural_network import MLPRegressor
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = MLPRegressor(hidden_layer_sizes=(8, 3, 8), activation='tanh', max_iter=2000, random_state=seed,
                         alpha=1e-3).fit(d.Xs[pos_cells], d.Xs[pos_cells])
    s = -((m.predict(d.Xs) - d.Xs) ** 2).mean(1)
    return (s, m) if return_model else s


# ------------------------------------------------------------------------------------------ WofE
def weights(nk, Nk, Nd, N):
    """Bonham-Carter weights with a 0.5 continuity correction; returns W+, W-, s(C)."""
    wp = np.log((nk + .5) / (Nd + 1)) - np.log((Nk - nk + .5) / (N - Nd + 1))
    wm = np.log((Nd - nk + .5) / (Nd + 1)) - np.log((N - Nk - (Nd - nk) + .5) / (N - Nd + 1))
    sC = np.sqrt(1 / (nk + .5) + 1 / (Nk - nk + .5) + 1 / (Nd - nk + .5) + 1 / (N - Nk - Nd + nk + .5))
    return wp, wm, sC


def wofe_fit(d, pos_cells):
    N, Nd = len(d.cells), len(pos_cells); tabs = {}
    for k, cls in d.ev.items():
        K = int(cls.max()) + 1
        Nk = np.bincount(cls, minlength=K).astype(float); nk = np.bincount(cls[pos_cells], minlength=K).astype(float)
        wp, wm, sC = weights(nk, Nk, Nd, N); wp[Nk == 0] = 0
        tabs[k] = dict(Wplus=wp, Wminus=wm, C=wp - wm, studC=(wp - wm) / sC, Nk=Nk, nk=nk)
    tabs['prior_logit'] = float(np.log(Nd / max(N - Nd, 1)))
    return tabs


def wofe_features(d, tabs, idx):
    keys = list(d.ev)
    Wm = np.column_stack([tabs[k]['Wplus'][d.ev[k][idx]] for k in keys])
    return np.column_stack([Wm, tabs['prior_logit'] + Wm.sum(1)])


def wofe_posterior(d, tabs):
    return 1 / (1 + np.exp(-wofe_features(d, tabs, np.arange(len(d.cells)))[:, -1]))


def wofe_tables(d, tabs):
    rows = []
    for k in d.ev:
        labels = d.ev_labels.get(k, [])
        t = tabs[k]
        for i in range(len(t['Nk'])):
            rows.append(dict(evidence=k, cls=labels[i] if i < len(labels) else str(i), area_cells=int(t['Nk'][i]),
                             positives=int(t['nk'][i]), Wplus=float(t['Wplus'][i]), Wminus=float(t['Wminus'][i]),
                             C=float(t['C'][i]), studC=float(t['studC'][i])))
    return rows


def contact_buffer_contrast(d, pos_cells, steps=(25, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1500)):
    if 'dist_contact' not in d.names:
        return []
    dist = d.Xraw[:, d.names.index('dist_contact')]; N, Nd = len(d.cells), len(pos_cells); rows = []
    for x in steps:
        inb = dist <= x; Nk = inb.sum(); nk = inb[pos_cells].sum(); wp, wm, sC = weights(nk, Nk, Nd, N)
        rows.append(dict(buffer_m=x, area_pct=float(100 * Nk / N), pos_in=int(nk), Wplus=float(wp), Wminus=float(wm),
                         C=float(wp - wm), studC=float((wp - wm) / sC)))
    return rows
