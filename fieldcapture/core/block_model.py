"""
Module 4B -- regular 3D block model estimated by block ordinary kriging with an anisotropic 3D variogram
(core/variography.py). Every block has the same size: there is no sub-blocking.

Geometry
--------
* Columns: the target's XY grid (block_size_m, centres inside the boundary polygon, core/mre_geospatial.py).
* Levels: regular slices of block_height_m in the flattened vertical coordinate -- depth below the ground
  surface by default (flatten="surface"), or RL (flatten="none"). The ground surface under a column is the
  inverse-distance-weighted RL of the nearest pit collars.
* Mineralised domain: under each column the top and base of the significant intercepts of the pits within the
  search radius are inverse-distance weighted; a block belongs to the domain when its CENTRE lies between them.
  Blocks are whole: a domain 1.5 m thick in 1 m blocks gets one or two blocks depending on where it falls, never
  partial blocks. Samples come only from inside the intercepts (core/mre_geospatial.samples_from_pits), so the
  estimate never mixes overburden or bedrock with gravel.

Estimation
----------
Block ordinary kriging in covariance form, the block discretised into nx x ny x nz points. The search is an
ellipsoid aligned with the variogram: max_search_radius_m along the major axis, scaled by the semi-major and
minor ranges of the main structure on the other two axes (the semi-major axis never shorter than 1.5 x the mean
pit spacing, the vertical axis never shorter than one block). At most max_samples composites, at most max_per_hole
from one pit. Blocks with fewer than min_samples (or fewer than min_holes pits) in the first search are tried
again with the search multiplied by pass2_factor; those are flagged pass 2 and never classed above Inferred.

Per block: kriged grade, kriging variance, number of composites and pits used, mean anisotropic distance, slope
of regression (Cov(Z_V, Z*)/Var(Z*), 1 = conditionally unbiased) and kriging efficiency ((BV - KV)/BV).

Classification (INDICATIVE, pending Competent Person review): Measured when pass 1, at least 3 pits, slope of
regression >= 0.8 and kriging efficiency >= 0.5; Indicated when pass 1, at least 2 pits and slope >= 0.5;
otherwise Inferred.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from core.variography import CompositeSet, Variogram3D


@dataclass
class EstimationSettings:
    block_height_m: float = 1.0
    flatten: str = "surface"
    discretisation: tuple[int, int, int] = (3, 3, 1)
    min_samples: int = 2
    max_samples: int = 16
    max_per_hole: int = 4
    min_holes: int = 1
    pass2_factor: float = 2.0
    measured_min_holes: int = 3
    measured_min_slope: float = 0.8
    measured_min_efficiency: float = 0.5
    indicated_min_holes: int = 2
    indicated_min_slope: float = 0.5

    def to_dict(self) -> dict:
        d = asdict(self)
        d["discretisation"] = list(self.discretisation)
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "EstimationSettings":
        d = dict(d or {})
        out = cls()
        for k, v in d.items():
            if not hasattr(out, k) or v is None or v == "":
                continue
            cur = getattr(out, k)
            if k == "discretisation":
                v = tuple(int(max(1, min(6, int(x)))) for x in (list(v) + [1, 1, 1])[:3])
            elif isinstance(cur, bool):
                v = bool(v)
            elif isinstance(cur, int):
                v = int(float(v))
            elif isinstance(cur, float):
                v = float(v)
            setattr(out, k, v)
        return out

    def validate(self) -> list[str]:
        errs = []
        if not (0.1 <= self.block_height_m <= 10):
            errs.append("block height must be 0.1-10 m")
        if self.flatten not in ("surface", "none"):
            errs.append("flattening must be 'surface' or 'none'")
        if not (1 <= self.min_samples <= self.max_samples <= 64):
            errs.append("need 1 <= minimum samples <= maximum samples <= 64")
        if not (1 <= self.max_per_hole <= 64):
            errs.append("maximum samples per pit must be 1-64")
        if not (1.0 <= self.pass2_factor <= 5.0):
            errs.append("second-pass search factor must be 1-5")
        return errs


@dataclass
class BlockResult:
    x: float
    y: float
    w: float                   # flattened vertical coordinate of the block centre
    z: float                   # RL of the block centre
    depth: float               # depth of the block centre below the ground surface
    surface_rl: float
    grade: float
    variance: float
    n_samples: int
    n_holes: int
    avg_distance: float
    slope: float
    efficiency: float
    estimation_pass: int
    classification: str


def idw(points: np.ndarray, values: np.ndarray, x: float, y: float, radius: float | None = None,
        k: int | None = None, power: float = 2.0) -> float | None:
    if len(points) == 0:
        return None
    d = np.hypot(points[:, 0] - x, points[:, 1] - y)
    order = np.argsort(d)
    if radius is not None:
        order = order[d[order] <= radius]
    if k is not None:
        order = order[:k]
    if len(order) == 0:
        return None
    dd = d[order]
    if dd[0] < 1e-6:
        return float(values[order[0]])
    wts = 1.0 / dd ** power
    return float(np.sum(wts * values[order]) / wts.sum())


class _Search:
    """Neighbour search in the variogram's anisotropy space (major, semi-major, vertical axes scaled by the
    search radii), so a unit sphere there is the search ellipsoid. Uses SciPy's cKDTree when available."""

    def __init__(self, coords: np.ndarray, model: Variogram3D, radius_major: float, min_vertical: float,
                 min_semi: float = 0.0):
        s = model.main
        ue, un = math.sin(math.radians(model.azimuth)), math.cos(math.radians(model.azimuth))
        self.rot = np.array([[ue, un, 0.0], [un, -ue, 0.0], [0.0, 0.0, 1.0]])
        r_semi = max(radius_major * (s.semi / s.major if s.major > 0 else 1.0), min(radius_major, min_semi))
        r_vert = max(radius_major * (s.minor / s.major if s.major > 0 else 1.0), min_vertical)
        self.radii = np.array([radius_major, max(r_semi, 1e-6), r_vert])
        self.t = (coords @ self.rot.T) / self.radii
        try:
            from scipy.spatial import cKDTree
            self.tree = cKDTree(self.t)
        except Exception:  # noqa: BLE001 -- SciPy missing: brute force, still exact
            self.tree = None

    def query(self, point: np.ndarray, factor: float = 1.0):
        q = (point @ self.rot.T) / self.radii
        if self.tree is not None:
            idx = np.array(self.tree.query_ball_point(q, r=factor), dtype=int)
            d = np.linalg.norm(self.t[idx] - q, axis=1) if len(idx) else np.array([])
        else:
            dall = np.linalg.norm(self.t - q, axis=1)
            idx = np.nonzero(dall <= factor)[0]
            d = dall[idx]
        order = np.argsort(d)
        return idx[order], d[order]


def _select(idx, dist, holes, max_samples, max_per_hole):
    keep, per = [], {}
    for i, d in zip(idx, dist):
        h = holes[i]
        if per.get(h, 0) >= max_per_hole:
            continue
        per[h] = per.get(h, 0) + 1
        keep.append((i, d))
        if len(keep) >= max_samples:
            break
    return keep


def _disc_offsets(size_xy: float, height: float, disc: tuple[int, int, int]) -> np.ndarray:
    nx, ny, nz = disc
    ox = (np.arange(nx) + 0.5) / nx * size_xy - size_xy / 2
    oy = (np.arange(ny) + 0.5) / ny * size_xy - size_xy / 2
    oz = (np.arange(nz) + 0.5) / nz * height - height / 2
    g = np.array(np.meshgrid(ox, oy, oz, indexing="ij")).reshape(3, -1).T
    return g


def block_covariance(model: Variogram3D, offsets: np.ndarray) -> float:
    d = offsets[:, None, :] - offsets[None, :, :]
    return float(model.cov(d[..., 0], d[..., 1], d[..., 2]).mean())


def krige_blocks(comps: CompositeSet, model: Variogram3D, centres: np.ndarray, size_xy: float, height: float,
                 radius_major: float, settings: EstimationSettings, progress=None) -> list[tuple[int, dict]]:
    """centres: (m, 3) array of block centres in (x, y, w). Returns (index, result dict) for estimated blocks."""
    coords = comps.coords()
    holes = comps.pit_id
    grades = comps.grade
    offsets = _disc_offsets(size_xy, height, tuple(settings.discretisation))
    bv = block_covariance(model, offsets)
    from core.variography import mean_nearest_pit_spacing
    spacing = mean_nearest_pit_spacing(comps) or 0.0
    # The semi-major axis of the search always reaches the neighbouring pits (1.5 x the mean pit spacing, never
    # more than the major radius), however strong the anisotropy; the vertical axis at least one block.
    search = _Search(coords, model, radius_major, min_vertical=max(height, float(np.median(comps.length))),
                     min_semi=1.5 * spacing)
    out = []
    m = len(centres)
    for bi in range(m):
        c = centres[bi]
        res = None
        for pass_no, factor in ((1, 1.0), (2, settings.pass2_factor)):
            if pass_no == 2 and settings.pass2_factor <= 1.0:
                break
            idx, dist = search.query(c, factor)
            chosen = _select(idx, dist, holes, settings.max_samples, settings.max_per_hole)
            n_holes = len({holes[i] for i, _ in chosen})
            if len(chosen) < settings.min_samples or n_holes < settings.min_holes:
                continue
            ii = np.array([i for i, _ in chosen])
            P = coords[ii]
            k = len(ii)
            d = P[:, None, :] - P[None, :, :]
            C = model.cov(d[..., 0], d[..., 1], d[..., 2])
            pts = c + offsets
            dv = P[:, None, :] - pts[None, :, :]
            cv = model.cov(dv[..., 0], dv[..., 1], dv[..., 2]).mean(axis=1)
            A = np.ones((k + 1, k + 1))
            A[:k, :k] = C
            A[k, k] = 0.0
            b = np.append(cv, 1.0)
            try:
                sol = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                sol = np.linalg.lstsq(A, b, rcond=None)[0]
            wts, mu = sol[:k], sol[k]
            est = float(wts @ grades[ii])
            kv = float(bv - wts @ cv - mu)
            cov_vz = float(wts @ cv)
            var_z = float(wts @ C @ wts)
            slope = cov_vz / var_z if var_z > 1e-12 else 1.0
            eff = (bv - kv) / bv if bv > 0 else 0.0
            res = dict(grade=max(est, 0.0), variance=max(kv, 0.0), n_samples=k, n_holes=n_holes,
                       avg_distance=float(np.mean([dd for _, dd in chosen]) * radius_major),
                       slope=float(slope), efficiency=float(eff), estimation_pass=pass_no)
            break
        if res is not None:
            out.append((bi, res))
        if progress and bi % 200 == 0:
            progress(bi / max(m, 1))
    return out


def classify(res: dict, s: EstimationSettings) -> str:
    if res["estimation_pass"] == 1:
        if (res["n_holes"] >= s.measured_min_holes and res["slope"] >= s.measured_min_slope
                and res["efficiency"] >= s.measured_min_efficiency):
            return "Measured"
        if res["n_holes"] >= s.indicated_min_holes and res["slope"] >= s.indicated_min_slope:
            return "Indicated"
    return "Inferred"


@dataclass
class PitDomain:
    x: float
    y: float
    collar_rl: float
    top_depth: float           # top of the shallowest significant intercept, below collar
    base_depth: float          # base of the deepest significant intercept, below collar


def build_block_model(comps: CompositeSet, model: Variogram3D, columns: list[tuple[float, float]],
                      pits: list[PitDomain], size_xy: float, radius_major: float,
                      settings: EstimationSettings, progress=None) -> list[BlockResult]:
    """Columns x levels inside the domain, kriged. See the module docstring."""
    h = settings.block_height_m
    if not pits:
        return []
    collars = np.array([[p.x, p.y] for p in pits])
    rl = np.array([p.collar_rl for p in pits])
    tops = np.array([p.top_depth for p in pits])
    bases = np.array([p.base_depth for p in pits])
    centres, meta = [], []
    for cx, cy in columns:
        top_d = idw(collars, tops, cx, cy, radius=radius_major)
        base_d = idw(collars, bases, cx, cy, radius=radius_major)
        if top_d is None or base_d is None or base_d <= top_d:
            continue
        surf = idw(collars, rl, cx, cy, k=4)
        if settings.flatten == "surface":
            w_top, w_base = -top_d, -base_d
        else:
            w_top, w_base = surf - top_d, surf - base_d
        k_hi = math.floor(w_top / h - 0.5)            # highest level whose centre is <= w_top
        k_lo = math.ceil(w_base / h - 0.5)            # lowest level whose centre is >= w_base
        for kk in range(k_lo, k_hi + 1):
            wc = (kk + 0.5) * h
            centres.append((cx, cy, wc))
            meta.append(surf)
    if not centres:
        return []
    C = np.array(centres)
    est = krige_blocks(comps, model, C, size_xy, h, radius_major, settings, progress)
    out = []
    for bi, r in est:
        cx, cy, wc = C[bi]
        surf = meta[bi]
        z = surf + wc if settings.flatten == "surface" else wc
        out.append(BlockResult(x=float(cx), y=float(cy), w=float(wc), z=float(z), depth=float(surf - z),
                               surface_rl=float(surf), classification=classify(r, settings), **r))
    return out
