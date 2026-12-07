"""
Module 4B -- live variography: the six-step workflow a resource geologist follows before kriging, and the
anisotropic 3D variogram model that the block-model estimate (core/block_model.py) then uses.

  1. Statistics -> sill. The (declustered) variance of the composites is the total sill the model should reach.
  2. Down-hole variogram -> nugget. Pairs within one pit at the composite spacing show the short-scale
     variability; extrapolated to zero separation it is the nugget.
  3. Variogram map and radial ranges -> major direction. The horizontal direction with the longest range is the
     major axis of continuity (in an alluvial channel usually along the palaeochannel).
  4. Directional variograms: major, semi-major (perpendicular, horizontal) and minor (vertical = down-hole).
  5. Model: nugget plus one or two nested structures (spherical, exponential or Gaussian), each with its own
     ranges along the three axes. The model can be fitted automatically and then adjusted live on the page.
  6. The saved model drives block kriging, the kriging variance and the classification.

Coordinates are "flattened" by default: the vertical coordinate of a composite is its depth below its own pit
collar (negative upwards distance), not its RL. Alluvial gravels follow the ground surface and the bedrock
surface, so two samples at the same depth below surface in neighbouring pits belong to the same horizon even when
the ground falls by several metres between them; using RL would pair samples from different horizons and inflate
the horizontal variogram. flatten="none" uses RL instead.

Pure numpy (no SciPy), so it runs everywhere FieldCapture runs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MODEL_TYPES = ("spherical", "exponential", "gaussian")


# ----------------------------------------------------------------------------------------------- data
@dataclass
class CompositeSet:
    """Composites ready for variography and kriging. `w` is the vertical coordinate actually used: minus the depth
    below the pit collar (flatten="surface") or the RL (flatten="none")."""

    pit_id: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray            # RL of the composite midpoint
    depth: np.ndarray        # vertical depth of the midpoint below its pit collar
    w: np.ndarray
    grade: np.ndarray
    length: np.ndarray
    flatten: str = "surface"

    @property
    def n(self) -> int:
        return int(len(self.grade))

    def coords(self) -> np.ndarray:
        return np.column_stack([self.x, self.y, self.w])


def composites_from_samples(samples, collar_rl_by_pit: dict[str, float], flatten: str = "surface") -> CompositeSet:
    """`samples` are core.geostatistics.Sample3D composites (core/mre_geospatial.samples_from_pits)."""
    pit = np.array([s.pit_id for s in samples], dtype=object)
    x = np.array([s.x for s in samples], float)
    y = np.array([s.y for s in samples], float)
    z = np.array([s.z for s in samples], float)
    collar = np.array([collar_rl_by_pit.get(s.pit_id, s.z) for s in samples], float)
    depth = collar - z
    w = -depth if flatten == "surface" else z
    return CompositeSet(pit_id=pit, x=x, y=y, z=z, depth=depth, w=w,
                        grade=np.array([s.grade_g_m3 for s in samples], float),
                        length=np.array([s.thickness_m for s in samples], float), flatten=flatten)


# ------------------------------------------------------------------------------------- 1 statistics
def cell_declustering_weights(x: np.ndarray, y: np.ndarray, cell_m: float) -> np.ndarray:
    """Cell declustering (Journel 1983): each composite's weight is inversely proportional to the number of
    composites in its cell, averaged over 4 grid origins to remove the dependence on where the grid starts.
    Weights sum to 1."""
    n = len(x)
    if n == 0:
        return np.array([])
    if cell_m <= 0:
        return np.full(n, 1.0 / n)
    acc = np.zeros(n)
    for ox, oy in ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)):
        ix = np.floor((x - x.min()) / cell_m + ox).astype(np.int64)
        iy = np.floor((y - y.min()) / cell_m + oy).astype(np.int64)
        key = ix * 1_000_003 + iy
        _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
        acc += 1.0 / counts[inv]
    return acc / acc.sum()


def statistics(comps: CompositeSet, decluster_cell_m: float = 0.0, n_bins: int = 20) -> dict:
    g = comps.grade
    if comps.n == 0:
        return dict(n=0)
    wts = cell_declustering_weights(comps.x, comps.y, decluster_cell_m)
    dmean = float(np.sum(wts * g))
    dvar = float(np.sum(wts * (g - dmean) ** 2))
    var = float(np.var(g))
    hist, edges = np.histogram(g, bins=min(n_bins, max(3, comps.n // 2)))
    q = np.quantile(g, [0.1, 0.25, 0.5, 0.75, 0.9]) if comps.n else [np.nan] * 5
    return dict(
        n=comps.n, n_pits=int(len(set(comps.pit_id))), mean=float(g.mean()), variance=var, std=float(np.sqrt(var)),
        cv=float(np.sqrt(var) / g.mean()) if g.mean() > 0 else None, min=float(g.min()), max=float(g.max()),
        p10=float(q[0]), q1=float(q[1]), median=float(q[2]), q3=float(q[3]), p90=float(q[4]),
        declustered_mean=dmean, declustered_variance=dvar, decluster_cell_m=decluster_cell_m,
        mean_length=float(comps.length.mean()), depth_min=float(comps.depth.min()), depth_max=float(comps.depth.max()),
        hist_counts=hist.tolist(), hist_edges=edges.tolist(),
        mean_pit_spacing_m=mean_nearest_pit_spacing(comps),
    )


def mean_nearest_pit_spacing(comps: CompositeSet) -> float | None:
    """Mean distance from each pit collar to its nearest neighbour: the natural first lag for the horizontal
    variograms and the scale against which the ranges should be read."""
    pits = {}
    for p, x, y in zip(comps.pit_id, comps.x, comps.y):
        pits.setdefault(p, (x, y))
    if len(pits) < 2:
        return None
    xy = np.array(list(pits.values()))
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    np.fill_diagonal(d, np.inf)
    return float(d.min(axis=1).mean())


# ------------------------------------------------------------------------------------- pair engine
def _pair_arrays(comps: CompositeSet, max_h: float):
    """(dx, dy, dw, sqdiff, same_pit) for every pair i<j with horizontal separation <= max_h. Cached on the
    composite set, so the dozen variograms of one page refresh walk the pairs once."""
    cache = getattr(comps, "_pair_cache", None)
    if cache is not None and cache[0] >= max_h:
        dx, dy, dw, sq, same = cache[1]
        m = np.hypot(dx, dy) <= max_h
        return dx[m], dy[m], dw[m], sq[m], same[m]
    c = comps.coords()
    g = comps.grade
    pit = comps.pit_id
    parts = []
    for i in range(comps.n - 1):
        dx = c[i + 1:, 0] - c[i, 0]
        dy = c[i + 1:, 1] - c[i, 1]
        m = np.hypot(dx, dy) <= max_h
        if m.any():
            parts.append((dx[m], dy[m], c[i + 1:, 2][m] - c[i, 2], (g[i + 1:][m] - g[i]) ** 2, pit[i + 1:][m] == pit[i]))
    if parts:
        arrays = tuple(np.concatenate([p[k] for p in parts]) for k in range(5))
    else:
        arrays = (np.array([]), np.array([]), np.array([]), np.array([]), np.array([], dtype=bool))
    arrays = arrays[:4] + (arrays[4].astype(bool),)
    comps._pair_cache = (max_h, arrays)
    return arrays


def _pairs(comps: CompositeSet, max_h: float):
    yield _pair_arrays(comps, max_h)


def _bin(lags: np.ndarray, sq: np.ndarray, lag: float, n_lags: int, start_at_zero: bool = False):
    if start_at_zero:
        k = np.floor(lags / lag).astype(int)
        centres = (np.arange(n_lags) + 0.5) * lag
    else:
        k = np.floor(lags / lag + 0.5).astype(int) - 1      # lag k+1 covers [(k+0.5)L, (k+1.5)L)
        centres = (np.arange(n_lags) + 1.0) * lag
    ok = (k >= 0) & (k < n_lags)
    cnt = np.bincount(k[ok], minlength=n_lags)
    s = np.bincount(k[ok], weights=sq[ok], minlength=n_lags)
    hs = np.bincount(k[ok], weights=lags[ok], minlength=n_lags)
    out = []
    for i in range(n_lags):
        if cnt[i]:
            out.append(dict(h=float(hs[i] / cnt[i]), lag=float(centres[i]), gamma=float(0.5 * s[i] / cnt[i]),
                            pairs=int(cnt[i])))
    return out


# ---------------------------------------------------------------------------------- 2 down-hole
def downhole_variogram(comps: CompositeSet, lag_m: float | None = None, n_lags: int = 10) -> list[dict]:
    """Pairs within the same pit only, by vertical separation. Lag defaults to the mean composite length."""
    lag = lag_m or (float(np.median(comps.length)) if comps.n else 1.0)
    lags, sq = [], []
    for dx, dy, dw, s, same in _pairs(comps, max_h=1e-6 + 0.5):
        if same.any():
            lags.append(np.abs(dw[same]))
            sq.append(s[same])
    if not lags:
        return []
    return _bin(np.concatenate(lags), np.concatenate(sq), lag, n_lags)


# ----------------------------------------------------------------------------- 3 map and radial
def _bearing_unit(azimuth_deg: float) -> tuple[float, float]:
    t = math.radians(azimuth_deg)
    return math.sin(t), math.cos(t)          # (east, north) components of a bearing clockwise from north


def directional_variogram(comps: CompositeSet, azimuth_deg: float, lag_m: float, n_lags: int = 10,
                          angle_tol_deg: float = 22.5, bandwidth_m: float | None = None,
                          vertical_tol_m: float = 1.0, exclude_same_pit: bool = True) -> list[dict]:
    """Horizontal directional variogram along a bearing (degrees clockwise from north). A pair counts when the
    angle between its horizontal separation and the bearing (either way) is within `angle_tol_deg`, its distance
    off the direction line is within `bandwidth_m`, and its vertical separation (in the flattened coordinate) is
    within `vertical_tol_m`, so only samples from the same horizon are compared."""
    ue, un = _bearing_unit(azimuth_deg)
    cos_tol = math.cos(math.radians(angle_tol_deg))
    bw = bandwidth_m if bandwidth_m is not None else 1e12
    lags, sq = [], []
    for dx, dy, dw, s, same in _pairs(comps, max_h=lag_m * (n_lags + 0.5)):
        hh = np.hypot(dx, dy)
        along = np.abs(dx * ue + dy * un)
        across = np.abs(dx * un - dy * ue)
        with np.errstate(invalid="ignore", divide="ignore"):
            cosang = np.where(hh > 0, along / hh, 0.0)
        m = (hh > 0) & (cosang >= cos_tol) & (across <= bw) & (np.abs(dw) <= vertical_tol_m)
        if exclude_same_pit:
            m &= ~same
        if m.any():
            lags.append(hh[m])
            sq.append(s[m])
    if not lags:
        return []
    return _bin(np.concatenate(lags), np.concatenate(sq), lag_m, n_lags)


def omni_horizontal_variogram(comps: CompositeSet, lag_m: float, n_lags: int = 10, vertical_tol_m: float = 1.0):
    return directional_variogram(comps, 0.0, lag_m, n_lags, angle_tol_deg=90.0, vertical_tol_m=vertical_tol_m)


def variogram_map(comps: CompositeSet, lag_m: float, n_lags: int = 8, vertical_tol_m: float = 1.0) -> dict:
    """Semivariance on a grid of horizontal separation vectors (dx, dy), each pair counted in both (dx, dy) and
    (-dx, -dy). Cells with fewer than 3 pairs are left empty. Elongation of the low-variance zone shows the major
    direction."""
    size = 2 * n_lags + 1
    s = np.zeros((size, size))
    c = np.zeros((size, size), dtype=np.int64)
    for dx, dy, dw, sqd, same in _pairs(comps, max_h=lag_m * (n_lags + 0.5) * 1.4143):
        m = (np.abs(dw) <= vertical_tol_m) & ~same
        if not m.any():
            continue
        ix = np.rint(dx[m] / lag_m).astype(int)
        iy = np.rint(dy[m] / lag_m).astype(int)
        ok = (np.abs(ix) <= n_lags) & (np.abs(iy) <= n_lags)
        for sign in (1, -1):
            np.add.at(s, (sign * iy[ok] + n_lags, sign * ix[ok] + n_lags), sqd[m][ok])
            np.add.at(c, (sign * iy[ok] + n_lags, sign * ix[ok] + n_lags), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(c >= 3, 0.5 * s / np.maximum(c, 1), np.nan)
    axis = (np.arange(size) - n_lags) * lag_m
    return dict(dx=axis.tolist(), dy=axis.tolist(),
                gamma=[[None if not np.isfinite(v) else float(v) for v in row] for row in g],
                pairs=c.tolist(), lag=lag_m)


def practical_range(points: list[dict], sill: float, fraction: float = 0.95) -> tuple[float | None, bool]:
    """Separation at which the experimental variogram (pair-weighted 3-point smoothing) first reaches `fraction`
    of the sill, interpolated between lags. Returns (range, reached); when never reached the last lag is
    returned with reached=False (the true range is longer)."""
    pts = [p for p in points if p["pairs"] > 0]
    if not pts or sill <= 0:
        return None, False
    h = np.array([p["h"] for p in pts])
    g = np.array([p["gamma"] for p in pts])
    n = np.array([p["pairs"] for p in pts], float)
    sm = g.copy()
    for i in range(len(g)):
        lo, hi = max(0, i - 1), min(len(g), i + 2)
        sm[i] = np.sum(g[lo:hi] * n[lo:hi]) / np.sum(n[lo:hi])
    target = fraction * sill
    prev_h, prev_g = 0.0, 0.0
    for hi_, gi in zip(h, sm):
        if gi >= target:
            if gi == prev_g:
                return float(hi_), True
            return float(prev_h + (target - prev_g) * (hi_ - prev_h) / (gi - prev_g)), True
        prev_h, prev_g = hi_, gi
    return float(h[-1]), False


def radial_ranges(comps: CompositeSet, lag_m: float, n_lags: int, sill: float, step_deg: float = 15.0,
                  angle_tol_deg: float = 22.5, vertical_tol_m: float = 1.0, bandwidth_m: float | None = None) -> dict:
    """Range in each horizontal direction 0-165 degrees; the longest is the suggested major direction."""
    rows = []
    for az in np.arange(0.0, 180.0, step_deg):
        pts = directional_variogram(comps, float(az), lag_m, n_lags, angle_tol_deg, bandwidth_m, vertical_tol_m)
        r, reached = practical_range(pts, sill)
        rows.append(dict(azimuth=float(az), range=r, reached=reached, pairs=int(sum(p["pairs"] for p in pts))))
    valid = [r for r in rows if r["range"] is not None and r["pairs"] >= 10]
    major = None
    if valid:
        best = max(r["range"] for r in valid)
        tops = [r["azimuth"] for r in valid if r["range"] >= best * 0.98]
        # circular mean of the (axial) azimuths at the maximum
        ang = np.radians(np.array(tops) * 2)
        major = float((math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180)
    return dict(rows=rows, suggested_major_azimuth=major)


# -------------------------------------------------------------------------------------- 5 model
@dataclass
class Structure:
    type: str = "spherical"
    sill: float = 1.0           # partial sill (contribution) of this structure
    major: float = 50.0         # range along the major axis (m)
    semi: float = 50.0          # range along the semi-major axis (m), horizontal, perpendicular to the major
    minor: float = 2.0          # range along the vertical axis (m, flattened)


@dataclass
class Variogram3D:
    nugget: float = 0.0
    azimuth: float = 0.0        # bearing of the major axis, degrees clockwise from north
    structures: list[Structure] = field(default_factory=lambda: [Structure()])
    source: str = "auto"        # "auto" (fitted when the estimate ran) or "live" (saved from the variography page)
    flatten: str = "surface"

    @property
    def total_sill(self) -> float:
        return self.nugget + sum(s.sill for s in self.structures)

    @property
    def main(self) -> Structure:
        return max(self.structures, key=lambda s: s.sill) if self.structures else Structure(sill=0.0)

    def to_dict(self) -> dict:
        return dict(nugget=self.nugget, azimuth=self.azimuth, source=self.source, flatten=self.flatten,
                    structures=[dict(type=s.type, sill=s.sill, major=s.major, semi=s.semi, minor=s.minor)
                                for s in self.structures])

    @classmethod
    def from_dict(cls, d: dict) -> "Variogram3D":
        sts = [Structure(type=str(s.get("type", "spherical")), sill=float(s.get("sill", 0.0)),
                         major=float(s.get("major", 1.0)), semi=float(s.get("semi", s.get("major", 1.0))),
                         minor=float(s.get("minor", 1.0))) for s in d.get("structures", [])]
        sts = [s for s in sts if s.sill > 0] or sts[:1]
        return cls(nugget=float(d.get("nugget", 0.0)), azimuth=float(d.get("azimuth", 0.0)) % 180.0,
                   structures=sts, source=str(d.get("source", "live")), flatten=str(d.get("flatten", "surface")))

    def validate(self) -> list[str]:
        errs = []
        if self.nugget < 0:
            errs.append("nugget must not be negative")
        if not self.structures:
            errs.append("at least one structure is needed")
        for i, s in enumerate(self.structures, 1):
            if s.type not in MODEL_TYPES:
                errs.append(f"structure {i}: type must be one of {MODEL_TYPES}")
            if s.sill < 0:
                errs.append(f"structure {i}: sill must not be negative")
            if min(s.major, s.semi, s.minor) <= 0:
                errs.append(f"structure {i}: every range must be positive")
        if self.total_sill <= 0:
            errs.append("total sill must be positive")
        return errs

    # -- evaluation (vectorised)
    def _scaled_h(self, s: Structure, dx, dy, dw):
        ue, un = _bearing_unit(self.azimuth)
        a = dx * ue + dy * un            # along the major axis
        b = dx * un - dy * ue            # along the semi-major axis
        return np.sqrt((a / s.major) ** 2 + (b / s.semi) ** 2 + (dw / s.minor) ** 2)

    def gamma(self, dx, dy, dw):
        dx, dy, dw = np.asarray(dx, float), np.asarray(dy, float), np.asarray(dw, float)
        zero = (dx == 0) & (dy == 0) & (dw == 0)
        out = np.where(zero, 0.0, self.nugget)
        for s in self.structures:
            out = out + s.sill * _unit_model(s.type, self._scaled_h(s, dx, dy, dw))
        return np.where(zero, 0.0, out)

    def cov(self, dx, dy, dw):
        return self.total_sill - self.gamma(dx, dy, dw)

    def gamma_along(self, h, axis: str):
        """Model along one of the three axes, for plotting against the directional variograms."""
        h = np.asarray(h, float)
        ue, un = _bearing_unit(self.azimuth)
        if axis == "major":
            return self.gamma(h * ue, h * un, 0 * h)
        if axis == "semi":
            return self.gamma(h * un, -h * ue, 0 * h)
        return self.gamma(0 * h, 0 * h, h)


def _unit_model(kind: str, h):
    if kind == "spherical":
        return np.where(h >= 1.0, 1.0, 1.5 * h - 0.5 * h ** 3)
    if kind == "exponential":
        return 1.0 - np.exp(-3.0 * h)
    if kind == "gaussian":
        return 1.0 - np.exp(-3.0 * h ** 2)
    raise ValueError(f"unknown variogram model {kind!r}")


def _fit_range(points: list[dict], kind: str, nugget: float, csill: float, lo: float, hi: float) -> float:
    """Pair-weighted least squares for one range with nugget and partial sill fixed."""
    if not points or csill <= 0:
        return hi
    h = np.array([p["h"] for p in points])
    g = np.array([p["gamma"] for p in points])
    n = np.array([p["pairs"] for p in points], float)
    cand = np.geomspace(max(lo, 1e-3), max(hi, lo * 1.01), 160)
    best, err_best = cand[-1], np.inf
    for a in cand:
        pred = nugget + csill * _unit_model(kind, h / a)
        err = float(np.sum(n * (g - pred) ** 2))
        if err < err_best:
            best, err_best = a, err
    return float(best)


def fit_downhole(points: list[dict], sill: float, kind: str, lag: float) -> tuple[float, float]:
    """Nugget and vertical range from the down-hole variogram (joint grid search, nugget 0-90% of the sill)."""
    if not points or sill <= 0:
        return 0.0, max(lag, 1.0)
    h = np.array([p["h"] for p in points])
    g = np.array([p["gamma"] for p in points])
    n = np.array([p["pairs"] for p in points], float)
    best = (0.0, max(lag, 1.0), np.inf)
    for frac in np.linspace(0.0, 0.9, 19):
        c0 = frac * sill
        for a in np.geomspace(max(lag * 0.5, 0.05), max(h.max() * 3, lag * 2), 80):
            pred = c0 + (sill - c0) * _unit_model(kind, h / a)
            err = float(np.sum(n * (g - pred) ** 2))
            if err < best[2]:
                best = (c0, float(a), err)
    return best[0], best[1]


def auto_fit(comps: CompositeSet, kind: str = "spherical", lag_m: float | None = None, n_lags: int = 10,
             vertical_tol_m: float | None = None, decluster_cell_m: float = 0.0, azimuth: float | None = None,
             angle_tol_deg: float = 22.5, bandwidth_m: float | None = None) -> tuple[Variogram3D, dict]:
    """The assisted fit: sill from the (declustered) variance, nugget and vertical range from the down-hole
    variogram, major direction from the radial ranges (unless given), horizontal ranges by least squares on the
    major and semi-major variograms. Returns the model and every experimental result used, for display."""
    stats = statistics(comps, decluster_cell_m)
    sill = stats.get("declustered_variance") if decluster_cell_m > 0 else stats.get("variance")
    floor = 1e-6 * max(1.0, (stats.get("mean") or 0.0) ** 2)
    if not sill or sill < floor:        # constant grades: keep the kriging system well conditioned
        sill = max(stats.get("variance") or 0.0, floor)
    spacing = stats.get("mean_pit_spacing_m") or 20.0
    lag = lag_m or max(round(spacing, 1), 1.0)
    vtol = vertical_tol_m if vertical_tol_m is not None else max(float(np.median(comps.length)) if comps.n else 1.0, 0.5)
    dh_lag = float(np.median(comps.length)) if comps.n else 1.0
    dh = downhole_variogram(comps, dh_lag, 10)
    nugget, minor = fit_downhole(dh, sill, kind, dh_lag)
    radial = radial_ranges(comps, lag, n_lags, sill, angle_tol_deg=angle_tol_deg, vertical_tol_m=vtol,
                           bandwidth_m=bandwidth_m)
    if azimuth is None:
        azimuth = radial["suggested_major_azimuth"] if radial["suggested_major_azimuth"] is not None else 0.0
    major_pts = directional_variogram(comps, azimuth, lag, n_lags, angle_tol_deg, bandwidth_m, vtol)
    semi_pts = directional_variogram(comps, (azimuth + 90) % 180, lag, n_lags, angle_tol_deg, bandwidth_m, vtol)
    hmax = lag * (n_lags + 0.5)
    csill = sill - nugget
    a_major = _fit_range(major_pts, kind, nugget, csill, lag * 0.5, hmax * 2)
    a_semi = _fit_range(semi_pts, kind, nugget, csill, lag * 0.5, hmax * 2) if semi_pts else a_major
    if not major_pts:
        omni = omni_horizontal_variogram(comps, lag, n_lags, vtol)
        a_major = a_semi = _fit_range(omni, kind, nugget, csill, lag * 0.5, hmax * 2) if omni else 2 * lag
    if a_semi > a_major:                     # keep the major axis the longest
        a_major, a_semi = a_semi, a_major
        azimuth = (azimuth + 90) % 180
        major_pts, semi_pts = semi_pts, major_pts
    model = Variogram3D(nugget=float(nugget), azimuth=float(azimuth),
                        structures=[Structure(type=kind, sill=float(csill), major=a_major, semi=a_semi,
                                              minor=max(minor, 0.1))],
                        source="auto", flatten=comps.flatten)
    return model, dict(stats=stats, downhole=dh, radial=radial, major=major_pts, semi=semi_pts, lag=lag,
                       vertical_tol=vtol, downhole_lag=dh_lag)


def experimental_set(comps: CompositeSet, azimuth: float, lag_m: float, n_lags: int, angle_tol_deg: float,
                     bandwidth_m: float | None, vertical_tol_m: float, downhole_lag_m: float,
                     decluster_cell_m: float, map_lags: int = 8) -> dict:
    """Everything the live page plots, for the current settings."""
    stats = statistics(comps, decluster_cell_m)
    sill_ref = stats.get("declustered_variance") if decluster_cell_m > 0 else stats.get("variance")
    return dict(
        stats=stats,
        downhole=downhole_variogram(comps, downhole_lag_m, 12),
        map=variogram_map(comps, lag_m, map_lags, vertical_tol_m),
        radial=radial_ranges(comps, lag_m, n_lags, sill_ref or 0.0, angle_tol_deg=angle_tol_deg,
                             vertical_tol_m=vertical_tol_m, bandwidth_m=bandwidth_m),
        major=directional_variogram(comps, azimuth, lag_m, n_lags, angle_tol_deg, bandwidth_m, vertical_tol_m),
        semi=directional_variogram(comps, (azimuth + 90) % 180, lag_m, n_lags, angle_tol_deg, bandwidth_m,
                                   vertical_tol_m),
        omni=omni_horizontal_variogram(comps, lag_m, n_lags, vertical_tol_m),
        settings=dict(azimuth=azimuth, lag=lag_m, n_lags=n_lags, angle_tol=angle_tol_deg, bandwidth=bandwidth_m,
                      vertical_tol=vertical_tol_m, downhole_lag=downhole_lag_m, decluster_cell=decluster_cell_m,
                      flatten=comps.flatten),
    )


def model_curves(model: Variogram3D, h_max: float, h_max_vertical: float, n: int = 60) -> dict:
    h = np.linspace(0, h_max, n)
    hv = np.linspace(0, h_max_vertical, n)
    return dict(h=h.tolist(), hv=hv.tolist(), major=model.gamma_along(h, "major").tolist(),
                semi=model.gamma_along(h, "semi").tolist(), minor=model.gamma_along(hv, "minor").tolist())
