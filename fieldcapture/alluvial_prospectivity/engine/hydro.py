"""Hydrology on the model grid: depression filling, D8 flow (high to low), accumulation and flow-path tools.

The flow network is processed in topological levels (Kahn's algorithm), so accumulation, flow distance and
height-above-drainage are vectorised and scale to large grids.
"""
from __future__ import annotations

import heapq

import numpy as np

N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def priority_flood(z: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Fill depressions so that every cell drains to the grid edge (priority flood with an epsilon gradient)."""
    H, W = z.shape
    f = z.astype(float).copy()
    closed = np.zeros((H, W), bool)
    pq = []
    edge = np.zeros((H, W), bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    for r, c in zip(*np.nonzero(edge)):
        pq.append((f[r, c], int(r), int(c))); closed[r, c] = True
    heapq.heapify(pq)
    push, pop = heapq.heappush, heapq.heappop
    while pq:
        e, r, c = pop(pq)
        for dr, dc in N8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and not closed[rr, cc]:
                closed[rr, cc] = True
                v = f[rr, cc]
                if v <= e:
                    v = e + eps; f[rr, cc] = v
                push(pq, (v, rr, cc))
    return f


def d8_receivers(filled: np.ndarray, cell: float) -> np.ndarray:
    H, W = filled.shape
    pad = np.pad(filled, 1, constant_values=np.inf)
    best = np.zeros((H, W)); recv = -np.ones((H, W), np.int64); idx = np.arange(H * W).reshape(H, W)
    for dr, dc in N8:
        dist = cell * (np.sqrt(2) if dr and dc else 1.0)
        drop = (filled - pad[1 + dr:1 + dr + H, 1 + dc:1 + dc + W]) / dist
        rr = np.clip(np.arange(H)[:, None] + dr, 0, H - 1); cc = np.clip(np.arange(W)[None, :] + dc, 0, W - 1)
        upd = drop > best
        best[upd] = drop[upd]; recv[upd] = idx[rr, cc][upd]
    return recv.ravel()


class FlowNet:
    """D8 flow network over a filled DEM."""

    def __init__(self, filled: np.ndarray, cell: float):
        self.H, self.W = filled.shape
        n = self.H * self.W
        self.recv = d8_receivers(filled, cell)
        r1, c1 = np.divmod(np.arange(n), self.W); r2, c2 = np.divmod(np.maximum(self.recv, 0), self.W)
        self.step = np.where(self.recv >= 0, cell * np.hypot(r1 - r2, c1 - c2), 0.0)
        # topological levels: level k cells have all their donors in levels < k
        has = self.recv >= 0
        indeg = np.bincount(self.recv[has], minlength=n)
        frontier = np.flatnonzero(indeg == 0)
        levels = []
        while frontier.size:
            levels.append(frontier)
            rc = self.recv[frontier]; rc = rc[rc >= 0]
            np.subtract.at(indeg, rc, 1)
            cand = np.unique(rc)
            frontier = cand[indeg[cand] == 0]
        self.levels = levels

    def accumulate(self, w: np.ndarray) -> np.ndarray:
        a = w.ravel().astype(float).copy()
        for lv in self.levels:
            r = self.recv[lv]; ok = r >= 0
            np.add.at(a, r[ok], a[lv[ok]])
        return a.reshape(self.H, self.W)

    def flow_distance_from(self, source_mask: np.ndarray) -> np.ndarray:
        """Distance along the flow path downslope from the nearest source cell (inf where no source is upslope)."""
        d = np.where(source_mask.ravel(), 0.0, np.inf)
        for lv in self.levels:
            r = self.recv[lv]; ok = r >= 0
            np.minimum.at(d, r[ok], d[lv[ok]] + self.step[lv[ok]])
        return d.reshape(self.H, self.W)

    def height_above(self, dem: np.ndarray, drain_mask: np.ndarray) -> np.ndarray:
        """Height above the drainage cell each cell flows to (HAND)."""
        base = dem.ravel().astype(float).copy(); dm = drain_mask.ravel()
        for lv in reversed(self.levels):
            r = self.recv[lv]; ok = (r >= 0) & ~dm[lv]
            base[lv[ok]] = base[r[ok]]
        return np.clip(dem - base.reshape(self.H, self.W), 0, None)

    def main_donor(self, facc: np.ndarray) -> np.ndarray:
        """For every cell, the upstream neighbour with the largest contributing area (-1 for ridge cells)."""
        n = self.H * self.W; fa = facc.ravel()
        src = np.flatnonzero(self.recv >= 0); dst = self.recv[src]
        order = np.lexsort((fa[src], dst))
        src, dst = src[order], dst[order]
        last = np.r_[dst[1:] != dst[:-1], True]
        md = -np.ones(n, np.int64); md[dst[last]] = src[last]
        return md
