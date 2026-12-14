"""The forward model: how the gold in the ground (source units) becomes the values measured at the samples.

Drainage data (stream sediment, concentrates, placer):
  Every sample delimits a sub-catchment: the cells that drain to it without passing another sample first (the
  sample-site sub-basins of Lipp et al. 2021 and Barnes & Lipp 2024). Sub-catchment k has an erosion-weighted
  area W_k = sum of e_i over its cells (e_i = 1: uniform erosion). Under conservative mixing (Hawkes 1976; Lipp et
  al. 2021) the concentration at sample j is the area-weighted mean of the source concentrations c_k of every
  sub-catchment upstream of it, itself included:

      o_j = sum_{k in up(j)} W_k c_k / sum_{k in up(j)} W_k

  Hawkes' (1976) productivity relation A_sample (M_sample - M_bg) = A_source (M_source - M_bg) is the case of one
  anomalous sub-catchment in a uniform background.

  Variants (adopted only if the data support them, see inverse.select):
    slope erosion     e_i proportional to sin(slope): steeper ground supplies more sediment (the reason
                      Shahrestani & Mokhtari 2017 add slope and relief to Hawkes' equation)
    grain loss        particulate gold is lost to the bed along the way: the gold from cell i reaching j is
                      attenuated by exp(-(D_i - D_j) / L), D = flow distance to the outlet, while the bulk
                      sediment is not:  o_j = sum_k c_k S_k(L) exp(D_j / L) / sum_k W_k,
                      S_k(L) = sum_{i in k} e_i exp(-D_i / L)  (separable, so it costs one pass per L)
    trap efficiency   placer and concentrate values are also scaled by the local trap at the sample, t_j^beta
    flatness          with grain flatness measured, each sample's loss length is scaled by its flatness relative
                      to the median (flatter grains travelled further; Townley et al. 2003), in steps of 2x

Soil, rock-chip and other slope / in-place data:
  The value at sample j mixes the ground at the site and upslope of it along the flow path within the transport
  length L (weights exp(-(D_i - D_j)/L), stopping at channels, which carry the material away). L = 0 is a residual
  (in-place) soil. Sources are square blocks of cells.
"""
from __future__ import annotations

import numpy as np

LOG_FLOOR = -700.0


def donors_csr(recv):
    n = len(recv)
    has = recv >= 0
    src = np.flatnonzero(has); dst = recv[has]
    order = np.argsort(dst, kind='stable')
    src, dst = src[order], dst[order]
    ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, dst + 1, 1)
    return np.cumsum(ptr), src


def label_upstream(T, cells, labels):
    """Each cell gets the label of the first labelled cell it drains to (-1: drains to none)."""
    lab = -np.ones(T.n, np.int64); lab[cells] = labels
    for lv in reversed(T.fn.levels):
        r = T.recv[lv]; ok = r >= 0
        lv2, r2 = lv[ok], r[ok]
        sel = lab[lv2] < 0
        lab[lv2[sel]] = lab[r2[sel]]
    return lab


class Operator:
    """G (samples x units, rows sum to <= 1), units on the grid, adjacency and bookkeeping."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def rows(self, idx):
        return self.G[idx]


# ------------------------------------------------------------------------------------------------ drainage
def drainage_units(T, S):
    N = len(S['cell'])
    lab = label_upstream(T, S['cell'], np.arange(N))
    r = T.recv[S['cell']]
    dn = np.where(r >= 0, lab[np.maximum(r, 0)], -1)
    dn[r < 0] = -1
    # up(j) as a boolean matrix M[j, k] = k is j or upstream of j
    M = np.eye(N, dtype=bool)
    for k in range(N):
        j = dn[k]; seen = 0
        while j >= 0 and seen <= N:
            M[j, k] = True; j = dn[j]; seen += 1
    inunit = lab >= 0
    cells_per = np.bincount(lab[inunit], minlength=N)
    trunc = np.bincount(lab[inunit & T.edge], minlength=N) > 0
    edges = _label_edges(lab.reshape(T.H, T.W))
    cx = np.bincount(lab[inunit], (np.flatnonzero(inunit) % T.W + .5) * T.cell + T.grid.x0, minlength=N) / np.maximum(cells_per, 1)
    cy = np.bincount(lab[inunit], T.grid.y1 - (np.flatnonzero(inunit) // T.W + .5) * T.cell, minlength=N) / np.maximum(cells_per, 1)
    return dict(lab=lab, dn=dn, M=M, cells=cells_per, area_m2=cells_per * T.cell ** 2, truncated=trunc, edges=edges,
                cx=cx, cy=cy)


def _label_edges(L2):
    a = []
    for x, y in ((L2[:, :-1], L2[:, 1:]), (L2[:-1, :], L2[1:, :])):
        m = (x != y) & (x >= 0) & (y >= 0)
        if m.any():
            p = np.stack([np.minimum(x[m], y[m]), np.maximum(x[m], y[m])], 1)
            a.append(p)
    if not a:
        return np.zeros((0, 2), np.int64)
    return np.unique(np.concatenate(a), axis=0)


def erosion_weight(T, kind):
    if kind == 'slope':
        e = T.sinb.copy()
        m = T.domain
        return e / max(float(e[m].mean()), 1e-9)
    return np.ones(T.n)


def drainage_operator(T, S, U, erosion='uniform', loss_m=None, trap=None, beta=0.0, flat_scale=None):
    """G[j, k] for the drainage model (see the module docstring)."""
    N = len(S['cell'])
    lab = U['lab']; inunit = lab >= 0
    e = erosion_weight(T, erosion)
    Wk = np.bincount(lab[inunit], e[inunit], minlength=N)
    denom = U['M'].astype(float) @ Wk                                  # bulk sediment upstream of each sample
    if loss_m is None:
        G = U['M'] * Wk[None, :] / np.maximum(denom[:, None], 1e-12)
    else:
        Ls = np.full(N, float(loss_m))
        if flat_scale is not None:
            Ls = Ls * flat_scale
        G = np.zeros((N, N))
        Dj = T.D[S['cell']]
        for L in np.unique(Ls):
            rows = np.flatnonzero(Ls == L)
            logS = _log_sum_by_unit(lab, inunit, e, T.D, L, N)
            # exp(D_j/L + logS_k) for k upstream of j; D_i >= D_j for every cell upstream of j, so the exponent <= log W_k
            ex = Dj[rows, None] / L + logS[None, :]
            G[rows] = np.where(U['M'][rows], np.exp(np.minimum(ex, 50.0)), 0.0) / np.maximum(denom[rows, None], 1e-12)
    if trap is not None and beta:
        t = np.maximum(trap[S['cell']], 1e-3)
        G = G * (t / np.median(t))[:, None] ** beta
    return G, Wk


def _log_sum_by_unit(lab, inunit, e, D, L, N):
    """log sum_{i in k} e_i exp(-D_i/L), computed stably per unit."""
    l = lab[inunit]; d = D[inunit]; w = e[inunit]
    dmin = np.full(N, np.inf); np.minimum.at(dmin, l, d)
    s = np.bincount(l, w * np.exp(-(d - dmin[l]) / L), minlength=N)
    out = np.full(N, LOG_FLOOR)
    ok = s > 0
    out[ok] = np.log(s[ok]) - dmin[ok] / L
    return out


# ------------------------------------------------------------------------------------------------ slope / in place
def block_units(T, S, max_units, reach_m):
    """Square blocks of cells covering the ground the samples can see (their footprints plus a margin)."""
    xs, ys = S['x'], S['y']
    if len(xs) > 1:
        from scipy.spatial import cKDTree
        dnn = cKDTree(np.column_stack([xs, ys])).query(np.column_stack([xs, ys]), k=2)[0][:, 1]
        spacing = float(np.median(dnn))
    else:
        spacing = 10 * T.cell
    margin = max(2.0 * spacing, reach_m, 3 * T.cell)
    g = T.grid
    r, c = g.rowcol(xs, ys)
    rad = int(np.ceil(margin / T.cell))
    near = np.zeros((T.H, T.W), bool)
    for rr, cc in zip(r, c):
        near[max(0, rr - rad):rr + rad + 1, max(0, cc - rad):cc + rad + 1] = True
    near &= T.domain.reshape(T.H, T.W)
    ncell = int(near.sum())
    b = max(1, int(np.ceil(np.sqrt(ncell / max_units))))           # the finest blocks that keep K <= max_units
    br, bc = np.divmod(np.arange(T.n), T.W)
    bid_full = (br // b) * ((T.W + b - 1) // b) + (bc // b)
    used = np.unique(bid_full[near.ravel()])
    remap = -np.ones(int(bid_full.max()) + 1, np.int64); remap[used] = np.arange(len(used))
    unit = np.where(near.ravel(), remap[bid_full], -1)
    K = len(used)
    edges = _label_edges(unit.reshape(T.H, T.W))
    inunit = unit >= 0
    cells = np.bincount(unit[inunit], minlength=K)
    cx = np.bincount(unit[inunit], (np.flatnonzero(inunit) % T.W + .5) * T.cell + g.x0, minlength=K) / np.maximum(cells, 1)
    cy = np.bincount(unit[inunit], g.y1 - (np.flatnonzero(inunit) // T.W + .5) * T.cell, minlength=K) / np.maximum(cells, 1)
    return dict(lab=unit, block=b, block_m=float(b * T.cell), cells=cells, area_m2=cells * T.cell ** 2, edges=edges, cx=cx, cy=cy,
                truncated=np.zeros(K, bool), spacing_m=spacing)


def slope_operator(T, S, U, L_m, ptr=None, src=None):
    """G[j, B] for soil-type data with downslope transport length L_m (0 = in place)."""
    from scipy import sparse
    N = len(S['cell']); K = len(U['cells']); lab = U['lab']
    rows = [np.arange(N)]; cols = [lab[S['cell']]]; vals = [np.ones(N)]
    if L_m and L_m > 0:
        if ptr is None:
            ptr, src = donors_csr(T.recv)
        reach = 3.0 * L_m
        sid = np.arange(N); cur = S['cell'].copy(); base = T.D[S['cell']]
        for _ in range(int(np.ceil(reach / T.cell * 1.5)) + 2):
            cnt = ptr[cur + 1] - ptr[cur]
            if cnt.sum() == 0:
                break
            rep = np.repeat(np.arange(len(cur)), cnt)
            off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            dcell = src[np.repeat(ptr[cur], cnt) + off]
            s2 = sid[rep]
            d = T.D[dcell] - base[s2]
            keep = (d <= reach) & ~T.stream[dcell] & (lab[dcell] >= 0)
            sid, cur = s2[keep], dcell[keep]
            rows.append(sid); cols.append(lab[cur]); vals.append(np.exp(-d[keep] / L_m))
    r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals)
    ok = c >= 0
    G = sparse.csr_matrix((v[ok], (r[ok], c[ok])), shape=(N, K))
    G.sum_duplicates()
    rs = np.asarray(G.sum(1)).ravel()
    G = sparse.diags(1.0 / np.maximum(rs, 1e-12)) @ G
    return G.tocsr()
