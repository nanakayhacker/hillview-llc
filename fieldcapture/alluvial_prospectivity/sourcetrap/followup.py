"""Iterative tracing: where the next samples narrow each source zone the most.

Drainage data: the classic follow-up of a stream anomaly samples the tributaries above it until the anomaly cuts
off. Here, within the sub-catchment that holds a zone, the channel site is chosen that splits the posterior source
mass of the sub-catchment (plausibility-weighted area) most evenly: a binary search, so one new sample halves the
ground left to search whichever way it comes back. The second site splits the half not drained by the first.

Soil / in-place data: infill sites at the blocks that hold most of the zone's source probability but are least
resolved by the existing samples."""
from __future__ import annotations

import numpy as np

from .network import label_upstream


def drainage_sites(T, lab, unit, weight, n_sites, accumulate):
    """Channel sites inside `unit` that bisect its posterior mass. Returns [(cell, share_upstream)]."""
    inu = lab == unit
    total = float(weight[inu].sum())
    if total <= 0:
        return []
    out = []
    excluded = np.zeros(T.n, bool)
    remaining = total
    for _ in range(n_sites):
        w = np.where(inu & ~excluded, weight, 0.0)
        acc = accumulate(w)
        cand = np.flatnonzero(inu & T.stream & ~excluded)
        if not len(cand):
            break
        target = 0.5 * remaining
        j = int(cand[np.argmin(np.abs(acc[cand] - target))])
        share = float(acc[j] / total)
        if share < 0.10:                    # a site that splits off under a tenth of the mass is not worth a sample
            break
        out.append((j, share))
        up = label_upstream(T, np.array([j]), np.array([0])) == 0
        excluded |= up
        remaining = float(np.where(inu & ~excluded, weight, 0.0).sum())
        if remaining <= 0.05 * total:
            break
    return out


def block_sites(zone_cells, lab, P, res, cx, cy, sampled_units, n_sites):
    units = np.unique(lab[zone_cells]); units = units[units >= 0]
    units = np.array([u for u in units if u not in sampled_units])
    if not len(units):
        return []
    score = P[units] * (1 - np.nan_to_num(res[units], nan=0.0))
    order = units[np.argsort(-score)][:n_sites]
    return [(int(u), float(cx[u]), float(cy[u]), float(P[u]), float(res[u]) if np.isfinite(res[u]) else None) for u in order]
