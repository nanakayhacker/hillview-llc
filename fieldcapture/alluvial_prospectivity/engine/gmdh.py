"""Group Method of Data Handling (Ivakhnenko) as a scikit-learn style classifier.

A multilayer polynomial network grown by self-organisation:
  * every neuron combines two inputs with the Kolmogorov-Gabor quadratic
        y = a0 + a1*xi + a2*xj + a3*xi*xj + a4*xi^2 + a5*xj^2
  * coefficients are fitted by ridge least squares on the training part (A);
  * neurons are ranked by the external regularity criterion (mean squared error on the selection part B);
  * the best `n_keep` neurons feed the next layer; growth stops when the criterion stops improving;
  * the selected structure is refitted on all data and its output is calibrated with a logistic link.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def _design(a, b):
    return np.column_stack([np.ones_like(a), a, b, a * b, a * a, b * b])


def _ridge(D, y, w, alpha):
    Dw = D * w[:, None]
    A = D.T @ Dw + alpha * np.eye(D.shape[1]); A[0, 0] -= alpha          # intercept not penalised
    return np.linalg.solve(A, Dw.T @ y)


class GMDHClassifier:
    def __init__(self, max_layers=3, n_keep=8, alpha=1e-3, select_frac=0.33, max_inputs=24, random_state=0):
        self.max_layers, self.n_keep, self.alpha = int(max_layers), int(n_keep), float(alpha)
        self.select_frac, self.max_inputs, self.random_state = float(select_frac), int(max_inputs), random_state

    def get_params(self, deep=True):
        return dict(max_layers=self.max_layers, n_keep=self.n_keep, alpha=self.alpha, select_frac=self.select_frac,
                    max_inputs=self.max_inputs, random_state=self.random_state)

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        # input preselection by absolute correlation with the target (caps the number of pairs)
        r = np.nan_to_num(np.abs([np.corrcoef(Z[:, j], y)[0, 1] if Z[:, j].std() > 0 else 0 for j in range(Z.shape[1])]))
        self.inputs_ = np.argsort(-r)[:self.max_inputs]
        Z = Z[:, self.inputs_]
        rng = np.random.default_rng(self.random_state)
        idx_pos, idx_neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        B = np.r_[rng.choice(idx_pos, max(1, int(len(idx_pos) * self.select_frac)), replace=False),
                  rng.choice(idx_neg, max(1, int(len(idx_neg) * self.select_frac)), replace=False)]
        A = np.setdiff1d(np.arange(len(y)), B)
        w = np.where(y == 1, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))   # class balance
        self.layers_ = []; best_crit = np.inf; cur = Z
        for layer in range(self.max_layers):
            cands = []
            for i, j in combinations(range(cur.shape[1]), 2):
                D = _design(cur[:, i], cur[:, j])
                coef = _ridge(D[A], y[A], w[A], self.alpha)
                crit = float(np.average((D[B] @ coef - y[B]) ** 2, weights=w[B]))
                cands.append((crit, i, j))
            if not cands:
                break
            cands.sort()
            kept = cands[:self.n_keep]
            if kept[0][0] >= best_crit * (1 - 1e-4):
                break
            best_crit = kept[0][0]
            neurons = []
            for crit, i, j in kept:                                         # refit the chosen structure on all data
                coef = _ridge(_design(cur[:, i], cur[:, j]), y, w, self.alpha)
                neurons.append((i, j, coef, crit))
            self.layers_.append(neurons)
            cur = np.column_stack([_design(cur[:, i], cur[:, j]) @ c for i, j, c, _ in neurons])
        if not self.layers_:                                               # degenerate: one linear neuron
            coef = _ridge(_design(Z[:, 0], Z[:, min(1, Z.shape[1] - 1)]), y, w, self.alpha)
            self.layers_ = [[(0, min(1, Z.shape[1] - 1), coef, np.inf)]]
        self.criterion_ = best_crit
        out = self._raw(X)
        # logistic calibration of the network output
        s = out.std() + 1e-9; self.a_, self.b_ = 1.0 / s, -out.mean() / s
        for _ in range(200):
            p = 1 / (1 + np.exp(-(self.a_ * out + self.b_)))
            g = (p - y) * w
            ga, gb = (g * out).mean(), g.mean()
            self.a_ -= 0.5 * ga * s * s; self.b_ -= 0.5 * gb
        self.classes_ = np.array([0, 1])
        return self

    def _raw(self, X):
        cur = ((np.asarray(X, float) - self.mu_) / self.sd_)[:, self.inputs_]
        for neurons in self.layers_:
            cur = np.column_stack([_design(cur[:, i], cur[:, j]) @ c for i, j, c, _ in neurons])
        return cur[:, 0]

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-(self.a_ * self._raw(X) + self.b_)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def describe(self):
        return dict(layers=len(self.layers_), neurons=[len(n) for n in self.layers_], criterion=float(self.criterion_))
