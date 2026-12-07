"""A small convolutional neural network trained on multi-layer image patches centred on each grid cell.

Each training sample is a p x p window (p = 3, 5 or 7 cells) of the selected input layers around the
cell, so the network sees the spatial context (the shape of the valley, the contact a few cells away)
and not just the cell's own values.

Architecture: conv 3x3 (F1, ReLU) -> conv 3x3 (F2, ReLU) -> [global average pool ++ centre pixel]
-> dense (16, ReLU) -> dense (1, sigmoid).  Trained by back-propagation with Adam, class-balanced binary
cross-entropy, L2 weight decay, random rotation/flip augmentation and early stopping.  Pure NumPy.
"""
from __future__ import annotations

import numpy as np


class PatchSource:
    """Lazy patches: cube is (H+2r, W+2r, C) zero-padded standardised stack; rows/cols index the unpadded grid."""

    def __init__(self, cube_pad, rows, cols, channels, p, radius):
        self.cube, self.rows, self.cols = cube_pad, np.asarray(rows), np.asarray(cols)
        self.ch, self.p, self.R = np.asarray(channels), int(p), int(radius)

    def __len__(self):
        return len(self.rows)

    @property
    def shape(self):
        return (len(self.rows), len(self.ch), self.p, self.p)

    def get(self, sel=None, swap=None):
        r = self.rows if sel is None else self.rows[sel]
        c = self.cols if sel is None else self.cols[sel]
        h = self.p // 2; off = np.arange(-h, h + 1)
        rr = (r[:, None, None] + self.R + off[None, :, None])
        cc = (c[:, None, None] + self.R + off[None, None, :])
        x = self.cube[rr, cc][..., self.ch]                       # (n, p, p, C)
        if swap is not None:                       # permutation importance: channel j taken from other samples
            j, src = swap                          # src: indices into this source, one per selected sample
            src_r, src_c = self.rows[src], self.cols[src]
            x[..., j] = self.cube[src_r[:, None, None] + self.R + off[None, :, None],
                                  src_c[:, None, None] + self.R + off[None, None, :]][..., self.ch[j]]
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype=np.float32)

    def subset(self, sel):
        return PatchSource(self.cube, self.rows[sel], self.cols[sel], self.ch, self.p, self.R)


# ---------------------------------------------------------------------------- layers
def _im2col(x):
    """x (n, C, p, p) -> cols (n, p, p, C*9) for a 3x3 'same' convolution."""
    n, C, p, _ = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.empty((n, p, p, C, 9), x.dtype)
    k = 0
    for dy in range(3):
        for dx in range(3):
            cols[..., k] = xp[:, :, dy:dy + p, dx:dx + p].transpose(0, 2, 3, 1); k += 1
    return cols.reshape(n, p, p, C * 9)


def _col2im(dcols, C, p):
    n = dcols.shape[0]
    d = dcols.reshape(n, p, p, C, 9)
    dxp = np.zeros((n, C, p + 2, p + 2), dcols.dtype)
    k = 0
    for dy in range(3):
        for dx in range(3):
            dxp[:, :, dy:dy + p, dx:dx + p] += d[..., k].transpose(0, 3, 1, 2); k += 1
    return dxp[:, :, 1:-1, 1:-1]


class CNNClassifier:
    def __init__(self, filters=8, hidden=16, l2=1e-4, lr=3e-3, epochs=60, batch=32, patience=12,
                 augment=True, random_state=0):
        self.filters, self.hidden, self.l2, self.lr = int(filters), int(hidden), float(l2), float(lr)
        self.epochs, self.batch, self.patience, self.augment = int(epochs), int(batch), int(patience), augment
        self.random_state = random_state

    def get_params(self, deep=True):
        return dict(filters=self.filters, hidden=self.hidden, l2=self.l2, lr=self.lr, epochs=self.epochs)

    # -------------------------------------------------------------- parameters
    def _init(self, C, rng):
        F = self.filters
        he = lambda fan: np.sqrt(2.0 / fan)
        self.P = dict(W1=(rng.standard_normal((C * 9, F)) * he(C * 9)).astype(np.float32), b1=np.zeros(F, np.float32),
                      W2=(rng.standard_normal((F * 9, F)) * he(F * 9)).astype(np.float32), b2=np.zeros(F, np.float32),
                      W3=(rng.standard_normal((2 * F, self.hidden)) * he(2 * F)).astype(np.float32),
                      b3=np.zeros(self.hidden, np.float32),
                      W4=(rng.standard_normal((self.hidden, 1)) * he(self.hidden)).astype(np.float32),
                      b4=np.zeros(1, np.float32))

    def _forward(self, x, keep=False):
        P = self.P; n, C, p, _ = x.shape; F = self.filters; c = p // 2
        c1 = _im2col(x); z1 = c1 @ P['W1'] + P['b1']; a1 = np.maximum(z1, 0)          # (n,p,p,F)
        a1t = a1.transpose(0, 3, 1, 2)
        c2 = _im2col(a1t); z2 = c2 @ P['W2'] + P['b2']; a2 = np.maximum(z2, 0)       # (n,p,p,F)
        g = np.concatenate([a2.mean((1, 2)), a2[:, c, c, :]], 1)                     # (n, 2F)
        z3 = g @ P['W3'] + P['b3']; a3 = np.maximum(z3, 0)
        z4 = (a3 @ P['W4'] + P['b4'])[:, 0]
        if keep:
            self._cache = (x, c1, z1, c2, z2, a2, g, z3, a3)
        return z4

    def _backward(self, dz4):
        P = self.P; x, c1, z1, c2, z2, a2, g, z3, a3 = self._cache
        n, C, p, _ = x.shape; F = self.filters; c = p // 2
        G = {}
        G['W4'] = a3.T @ dz4[:, None]; G['b4'] = dz4.sum(keepdims=True)
        da3 = dz4[:, None] @ P['W4'].T; dz3 = da3 * (z3 > 0)
        G['W3'] = g.T @ dz3; G['b3'] = dz3.sum(0)
        dg = dz3 @ P['W3'].T
        da2 = np.repeat(np.repeat((dg[:, :F] / (p * p))[:, None, None, :], p, 1), p, 2)
        da2[:, c, c, :] += dg[:, F:]
        dz2 = da2 * (z2 > 0)
        G['W2'] = c2.reshape(-1, F * 9).T @ dz2.reshape(-1, F); G['b2'] = dz2.sum((0, 1, 2))
        da1t = _col2im(dz2 @ P['W2'].T, F, p)                                          # (n,F,p,p)
        dz1 = da1t.transpose(0, 2, 3, 1) * (z1 > 0)
        G['W1'] = c1.reshape(-1, C * 9).T @ dz1.reshape(-1, F); G['b1'] = dz1.sum((0, 1, 2))
        return G

    def loss_and_grads(self, x, y, w):
        z = self._forward(x, keep=True)
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        loss = -np.sum(w * (y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))) / w.sum()
        loss += 0.5 * self.l2 * sum(float((v ** 2).sum()) for k, v in self.P.items() if k.startswith('W'))
        G = self._backward(((p - y) * w / w.sum()).astype(np.float32))
        for k in G:
            if k.startswith('W'):
                G[k] = G[k] + self.l2 * self.P[k]
        return loss, G

    # -------------------------------------------------------------- training
    def fit(self, X, y):
        src = X if isinstance(X, PatchSource) else None
        get = (lambda s: src.get(s)) if src is not None else (lambda s: np.asarray(X, np.float32)[s])
        n = len(y); y = np.asarray(y, np.float32)
        rng = np.random.default_rng(self.random_state)
        C = (src.shape if src is not None else np.asarray(X).shape)[1]
        self._init(C, rng)
        wpos, wneg = 0.5 / max(y.mean(), 1e-6), 0.5 / max(1 - y.mean(), 1e-6)
        w_all = np.where(y == 1, wpos, wneg).astype(np.float32)
        idx = np.arange(n)
        if n >= 60:                                                  # early-stopping split, stratified
            vp = rng.choice(np.flatnonzero(y == 1), max(1, int(.15 * (y == 1).sum())), replace=False)
            vn = rng.choice(np.flatnonzero(y == 0), max(1, int(.15 * (y == 0).sum())), replace=False)
            val = np.r_[vp, vn]; tr = np.setdiff1d(idx, val)
        else:
            val, tr = None, idx
        m = {k: np.zeros_like(v) for k, v in self.P.items()}; v2 = {k: np.zeros_like(v) for k, v in self.P.items()}
        b1, b2, t = 0.9, 0.999, 0
        best, best_P, bad = np.inf, None, 0
        Xv = get(val) if val is not None else None
        for ep in range(self.epochs):
            rng.shuffle(tr)
            for s in range(0, len(tr), self.batch):
                b = tr[s:s + self.batch]
                xb = get(b)
                if self.augment:
                    k = rng.integers(4); xb = np.rot90(xb, k, axes=(2, 3))
                    if rng.random() < .5: xb = xb[:, :, :, ::-1]
                    xb = np.ascontiguousarray(xb)
                _, G = self.loss_and_grads(xb, y[b], w_all[b])
                t += 1
                for k in self.P:
                    m[k] = b1 * m[k] + (1 - b1) * G[k]; v2[k] = b2 * v2[k] + (1 - b2) * G[k] ** 2
                    self.P[k] -= (self.lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v2[k] / (1 - b2 ** t)) + 1e-8)).astype(np.float32)
            if val is not None:
                z = self._forward(Xv); p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
                vl = -np.mean(w_all[val] * (y[val] * np.log(p + 1e-9) + (1 - y[val]) * np.log(1 - p + 1e-9)))
                if vl < best - 1e-4:
                    best, best_P, bad = vl, {k: v.copy() for k, v in self.P.items()}, 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_P is not None:
            self.P = best_P
        self.classes_ = np.array([0, 1]); self.epochs_run_ = ep + 1
        return self

    def predict_proba(self, X, swap=None):
        """swap = (channel, perm) with perm a permutation of range(len(X)) for permutation importance."""
        out = []
        n = len(X)
        for s in range(0, n, 2048):
            sel = np.arange(s, min(n, s + 2048))
            if isinstance(X, PatchSource):
                xb = X.get(sel, swap=None if swap is None else (swap[0], swap[1][sel]))
            else:
                xb = np.asarray(X, np.float32)[sel]
            z = self._forward(xb); out.append(1 / (1 + np.exp(-np.clip(z, -30, 30))))
        p = np.concatenate(out) if out else np.zeros(0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
