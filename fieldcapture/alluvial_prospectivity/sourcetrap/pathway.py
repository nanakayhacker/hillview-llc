"""Pathway and trap: Hawkes productivity, dispersion trains, source-to-trap flow paths, placer trap and potential."""
from __future__ import annotations

import numpy as np

from ..engine.stack import _rank


def channel_base(T):
    """For every cell, the channel cell it drains into (-1 if it leaves the grid first)."""
    base = np.where(T.stream, np.arange(T.n), -1)
    for lv in reversed(T.fn.levels):
        r = T.recv[lv]; ok = (r >= 0) & (base[lv] < 0)
        base[lv[ok]] = base[r[ok]]
    return base


def trap_efficiency(T):
    """Placer trap efficiency on valley floors (0-1): the geometric mean of the percentiles, over the channel cells, of
    the loss of unit stream power from the main upstream donor, the fall of the channel gradient (slope break) and the
    valley-floor width. Heavy grains settle where the flow loses energy, the gradient eases and the valley widens
    (e.g. Day & Fletcher: a fall of channel slope enriches heavy minerals at the reach scale)."""
    ch = T.stream & T.domain
    comps = []
    for k in ('energy_loss', 'slope_break', 'valley_width'):
        a = np.nan_to_num(T.idx[k], nan=0.0)
        comps.append(np.clip(_rank(a, ch), 0.01, 1.0))
    t = np.where(ch, np.exp(np.mean(np.log(comps), axis=0)), 0.0)
    base = channel_base(T)
    out = np.where(T.valley & (base >= 0), t[np.maximum(base, 0)], 0.0)
    return out, base


def accumulate_decay(T, w, L_m=None):
    """Route w downstream: sum of w over the cells upstream, each attenuated by exp(-flow distance / L)."""
    a = np.asarray(w, float).copy()
    f = None if not L_m else np.exp(-T.step / float(L_m))
    for lv in T.fn.levels:
        r = T.recv[lv]; ok = r >= 0
        if f is None:
            np.add.at(a, r[ok], a[lv[ok]])
        else:
            np.add.at(a, r[ok], a[lv[ok]] * f[lv[ok]])
    return a


def hawkes(S, U, Wk, b, chat):
    """Hawkes (1976) productivity at each drainage sample, P_j = A_j (o_j - b) with A_j the (erosion-weighted) area
    upstream, its increment over the samples immediately upstream (the productivity the sample's own sub-catchment
    adds), and the productivity the unmixing gives each sub-catchment, W_k (c_k - b)."""
    o = S['obs']
    Atot = U['M'].astype(float) @ Wk
    P = Atot * (o - b)
    inc = P.copy()
    for k, j in enumerate(U['dn']):
        if j >= 0:
            inc[j] -= P[k]
    Pm = Wk * (chat - b)
    from scipy.stats import spearmanr
    rho = float(spearmanr(inc, Pm)[0]) if len(o) > 2 else float('nan')
    top = max(1, int(round(0.1 * len(o))))
    a, bb = set(np.argsort(-inc)[:top]), set(np.argsort(-Pm)[:top])
    return dict(P=P, inc=inc, Pmodel=Pm, A_up=Atot, spearman=rho, top10_overlap=len(a & bb) / top, background=float(b))


def dispersion(T, lab, chat, b, e=None, L_m=None):
    """Predicted drainage concentration everywhere from the inferred sources (b outside the sampled catchments):
    the dispersion train of every source. Conservative mixing unless a grain-loss length was adopted."""
    c = np.where(lab >= 0, chat[np.maximum(lab, 0)], b)
    e = np.ones(T.n) if e is None else e
    num = accumulate_decay(T, e * c, L_m)            # gold: attenuated when grain loss was adopted
    den = accumulate_decay(T, e)                     # bulk sediment: never attenuated
    return num / np.maximum(den, 1e-12)


def trace(T, start, max_m=30000.0):
    path = [int(start)]; d = 0.0
    while True:
        r = T.recv[path[-1]]
        if r < 0 or d > max_m:
            break
        d += T.step[path[-1]]; path.append(int(r))
    return np.array(path)


def source_paths(T, zones_lab, nz, disp, thr, placer, max_m=30000.0):
    """From each source zone, the flow path from its outlet (the zone cell with the largest contributing area)
    downstream: predicted concentration along it, how far it stays above the anomaly threshold, and the best
    placer trap on it."""
    import shapely
    rows, geoms = [], []
    g = T.grid
    for z in range(1, nz + 1):
        cells = np.flatnonzero(zones_lab == z)
        if not len(cells):
            continue
        start = cells[np.argmax(T.A[cells])]
        p = trace(T, start, max_m)
        dist = np.r_[0, np.cumsum(T.step[p[:-1]])]
        xs = g.x0 + (p % g.W + .5) * g.cell; ys = g.y1 - (p // g.W + .5) * g.cell
        if len(p) < 2:
            continue
        geoms.append(shapely.LineString(np.column_stack([xs, ys])))
        c = disp[p] if disp is not None else np.full(len(p), np.nan)
        above = np.flatnonzero(np.isfinite(c) & (c >= thr)) if disp is not None and thr else np.array([], int)
        run = 0.0
        if len(above) and above[0] == 0:
            brk = np.flatnonzero(np.diff(above) > 1)
            last = above[brk[0]] if len(brk) else above[-1]
            run = float(dist[last])
        pt = placer[p]; bi = int(np.argmax(pt))
        at = lambda km: float(c[min(np.searchsorted(dist, km * 1000), len(c) - 1)]) if disp is not None else None
        rows.append(dict(ZONE=z, LEN_M=round(float(dist[-1]), 0), ANOM_M=round(run, 0), C_0=float(c[0]) if disp is not None else None,
                         C_1KM=at(1), C_2KM=at(2), C_5KM=at(5), TRAP_MAX=round(float(pt[bi]), 3),
                         TRAP_M=round(float(dist[bi]), 0), TRAP_X=round(float(xs[bi]), 1), TRAP_Y=round(float(ys[bi]), 1)))
    return rows, geoms
