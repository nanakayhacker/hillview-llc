"""Realign a vector layer whose coordinates do not land where they should because its CRS is wrong or missing.

A layer that misses the grid by kilometres is almost never a datum problem (datum shifts are tens to hundreds of
metres): the usual causes are a .prj that names the wrong UTM zone or hemisphere, a layer in latitude/longitude
tagged as projected (or the reverse), easting and northing swapped, or no .prj at all. Each of these is a
reinterpretation of the same numbers in another CRS, so the test is: read the raw coordinates, interpret them in
each candidate CRS, transform to the run CRS and keep the candidate that puts the layer on the reference extent.

Candidates (all tried, the best kept):
  * the declared CRS (as read), and the run CRS itself (coordinates already in it, .prj wrong or missing);
  * geographic WGS84, with longitude/latitude in either order (when the numbers fit degrees);
  * WGS84 / UTM in the run's zone and the two neighbouring zones, north and south;
  * the run CRS with easting and northing swapped.
A candidate fits when the layer's transformed vertices fall inside the reference extent: the score is the share of
the smaller of the two boxes (layer, reference) that they share, and the best candidate is kept if it reaches
`min_overlap`. The layer is then transformed to the run CRS exactly as any other layer is."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _box_overlap(b, ref):
    """Overlap of box b with box ref, as a share of the smaller box (0-1)."""
    ix = max(0.0, min(b[2], ref[2]) - max(b[0], ref[0]))
    iy = max(0.0, min(b[3], ref[3]) - max(b[1], ref[1]))
    a = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    r = max((ref[2] - ref[0]) * (ref[3] - ref[1]), 1e-9)
    return float(ix * iy / min(a, r))


def _sample_xy(g, n=4000, seed=0):
    import shapely
    xy = shapely.get_coordinates(g.geometry.values)
    xy = xy[np.isfinite(xy).all(1)]
    if len(xy) > n:
        xy = xy[np.random.default_rng(seed).choice(len(xy), n, replace=False)]
    return xy


def _utm_zone(epsg):
    """(zone, south) of the run CRS's centre of use, or None."""
    from pyproj import CRS
    try:
        c = CRS.from_epsg(int(epsg))
        ai = c.area_of_use
        lon, lat = (ai.west + ai.east) / 2, (ai.south + ai.north) / 2
        if c.utm_zone:
            return int(c.utm_zone[:-1]), c.utm_zone[-1].upper() == 'S'
        return int((lon + 180) // 6) + 1, lat < 0
    except Exception:  # noqa: BLE001
        return None


def candidates(declared, epsg, xy):
    """(label, CRS, swap) to try, the declared CRS first."""
    from pyproj import CRS
    out, seen = [], set()

    def add(label, crs, swap=False):
        try:
            c = CRS.from_user_input(crs)
        except Exception:  # noqa: BLE001
            return
        key = (c.to_wkt(), swap)
        if key not in seen:
            seen.add(key); out.append((label, c, swap))
    if declared is not None:
        add('the declared CRS', declared)
    add(f'the run CRS (EPSG:{epsg})', int(epsg))
    if len(xy):
        lo, hi = xy.min(0), xy.max(0)
        if lo[0] >= -180 and hi[0] <= 180 and lo[1] >= -90 and hi[1] <= 90:
            add('geographic WGS84 longitude/latitude (EPSG:4326)', 4326)
        if lo[1] >= -180 and hi[1] <= 180 and lo[0] >= -90 and hi[0] <= 90:
            add('geographic WGS84 with latitude and longitude swapped', 4326, True)
    z = _utm_zone(epsg)
    if z:
        zone = z[0]
        for dz in (0, -1, 1):
            zz = (zone + dz - 1) % 60 + 1
            for south in (z[1], not z[1]):
                code = (32700 if south else 32600) + zz
                add(f'WGS84 / UTM zone {zz}{"S" if south else "N"} (EPSG:{code})', code)
    add(f'the run CRS with easting and northing swapped (EPSG:{epsg})', int(epsg), True)
    return out


def fit(path, epsg, ref_bounds, min_overlap=0.05, layer=None):
    """Read a vector layer and return (GeoDataFrame in EPSG:epsg, info).

    info: dict(status='as declared' | 'realigned' | 'no fit', declared=str, used=str, overlap=float, tried=[...]).
    When the declared CRS already overlaps the reference the layer is returned as read. When no candidate reaches
    `min_overlap` the layer is returned as declared (or with the run CRS when it has none) and status is 'no fit'."""
    import geopandas as gpd
    import shapely
    from pyproj import Transformer
    g = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    g['geometry'] = shapely.force_2d(g.geometry.values)
    declared = g.crs
    xy = _sample_xy(g)
    tried = []
    best = None
    for label, crs, swap in candidates(declared, epsg, xy):
        try:
            pts = xy[:, ::-1] if swap else xy
            tx, ty = Transformer.from_crs(crs, f'EPSG:{epsg}', always_xy=True).transform(pts[:, 0], pts[:, 1])
            ok = np.isfinite(tx) & np.isfinite(ty)
            if ok.sum() < max(3, 0.5 * len(pts)):
                continue
            b = (float(tx[ok].min()), float(ty[ok].min()), float(tx[ok].max()), float(ty[ok].max()))
            inside = float(((tx[ok] >= ref_bounds[0]) & (tx[ok] <= ref_bounds[2]) & (ty[ok] >= ref_bounds[1])
                            & (ty[ok] <= ref_bounds[3])).mean())
            ov = _box_overlap(b, ref_bounds) if inside > 0 else 0.0
        except Exception:  # noqa: BLE001 -- a CRS that cannot take these numbers is simply not a fit
            continue
        tried.append(dict(crs=label, overlap=round(ov, 3), inside=round(inside, 3)))
        if label == 'the declared CRS' and ov >= min_overlap:
            return g.to_crs(epsg), dict(status='as declared', declared=_name(declared), used=_name(declared),
                                        overlap=ov, tried=tried)
        if best is None or ov > best[0] + 1e-9:
            best = (ov, label, crs, swap)
    if best is not None and best[0] >= min_overlap:
        ov, label, crs, swap = best
        if swap:
            g['geometry'] = shapely.transform(g.geometry.values, lambda c: c[:, ::-1])
        g = g.set_crs(crs, allow_override=True).to_crs(epsg)
        return g, dict(status='realigned', declared=_name(declared), used=label, overlap=ov, tried=tried)
    if declared is None:
        g = g.set_crs(epsg)
    return g.to_crs(epsg), dict(status='no fit', declared=_name(declared), used=None,
                                overlap=best[0] if best else 0.0, tried=tried)


def _name(crs):
    if crs is None:
        return 'none (no .prj)'
    e = crs.to_epsg()
    return f'{crs.name} (EPSG:{e})' if e else crs.name


def save(g, path):
    """Write the realigned layer next to the run's work files, so it can be checked in a GIS."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    g.to_file(path)
