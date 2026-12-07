"""Interactive 2D plan and 3D terrain scene for the GIS & Geology page.

`build_scene` turns a project's uploaded layers and pits into plain JSON that the browser draws with Plotly:

* a terrain surface interpolated from the contour layer (elevation attribute) -- or from the pits' collar RLs when
  there are no contours -- coloured by the geology layer's lithology underneath it;
* streams, structures, boundaries and index contours draped onto that surface;
* pits at their collar, coloured by Pit Block Grade, with their depth drawn as a stick;
* the same layers flat, for the 2D plan.

Everything is in the project CRS (metres). Heavy imports stay inside the functions so the web app still imports on
Android, where geopandas is not available.
"""
from __future__ import annotations

from pathlib import Path

from core.gis import GisError
from core.mapping import (
    DEFAULT_GRADE_BREAKS_G_M3,
    _contour_interval,
    _elevation_column,
    _is_line_family,
    _is_point_family,
    _load_layer_gdf,
    classify_grades,
    effective_purpose,
    pick_layer_symbology,
)

_LINE_STYLE = {
    "streams": ("#1f78b4", 3.0, "Streams"),
    "structures": ("#c0392b", 3.5, "Faults / structures"),
    "boundary": ("#111111", 4.0, "Boundary"),
    "block": ("#6a3d9a", 3.5, "Block outline"),
    "other": ("#555555", 2.0, None),
}
MAX_GRID = 140
MAX_TERRAIN_POINTS = 60000


def _r(v, nd=1):
    return None if v is None else round(float(v), nd)


def _frame(loaded, pits):
    """The area to show: the boundary/block polygons if any, else the pits, else every layer -- padded."""
    def union(a, b):
        return b if a is None else (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))

    frame = None
    for purpose, _layer, gdf in loaded:
        if purpose in ("boundary", "block") and not gdf.empty:
            frame = union(frame, tuple(gdf.total_bounds))
    if frame is None and pits:
        frame = (min(p.easting for p in pits), min(p.northing for p in pits),
                 max(p.easting for p in pits), max(p.northing for p in pits))
    if frame is None:
        for _purpose, _layer, gdf in loaded:
            if not gdf.empty:
                frame = union(frame, tuple(gdf.total_bounds))
    if frame is None:
        return None
    w, h = frame[2] - frame[0], frame[3] - frame[1]
    pad = max(0.12 * max(w, h), 150.0)
    return frame[0] - pad, frame[1] - pad, frame[2] + pad, frame[3] + pad


def _line_parts(geom):
    """Every line in a (multi)line or the rings of a (multi)polygon, as coordinate arrays."""
    gt = geom.geom_type
    if gt in ("LineString", "LinearRing"):
        return [geom.coords]
    if gt == "Polygon":
        return [geom.exterior.coords] + [r.coords for r in geom.interiors]
    if gt.startswith("Multi") or gt == "GeometryCollection":
        out = []
        for g in geom.geoms:
            out.extend(_line_parts(g))
        return out
    return []


def _xy_with_breaks(gdf, tol):
    xs, ys = [], []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        g = geom.simplify(tol, preserve_topology=False) if tol > 0 else geom
        for coords in _line_parts(g):
            for c in coords:
                xs.append(round(c[0], 1))
                ys.append(round(c[1], 1))
            xs.append(None)
            ys.append(None)
    return xs, ys


def _terrain(loaded, pits, frame, nx, ny):
    """Returns (gx, gy, Z, source) -- Z interpolated on the grid, or None when nothing carries elevation."""
    import numpy as np
    from scipy.interpolate import griddata

    gx = np.linspace(frame[0], frame[2], nx)
    gy = np.linspace(frame[1], frame[3], ny)
    pts, vals, source = [], [], None
    for purpose, layer, gdf in loaded:
        if purpose != "contour":
            continue
        col = _elevation_column(gdf)
        if col is None:
            continue
        for geom, z in zip(gdf.geometry, gdf[col]):
            if geom is None or geom.is_empty or z is None or not np.isfinite(z):
                continue
            g = geom.simplify((frame[2] - frame[0]) / nx / 3, preserve_topology=False)
            for coords in _line_parts(g):
                for c in coords:
                    pts.append((c[0], c[1]))
                    vals.append(float(z))
        source = f"contours ({layer.display_name}, field {col})"
    if len(pts) < 4:
        rl = [(p.easting, p.northing, p.rl) for p in pits if p.rl is not None and np.isfinite(p.rl)]
        if len(rl) >= 4 and np.ptp([r[2] for r in rl]) > 0:
            pts = [(r[0], r[1]) for r in rl]
            vals = [r[2] for r in rl]
            source = "pit collar RLs"
        else:
            return gx, gy, None, None
    pts = np.asarray(pts)
    vals = np.asarray(vals)
    if len(pts) > MAX_TERRAIN_POINTS:
        idx = np.random.default_rng(0).choice(len(pts), MAX_TERRAIN_POINTS, replace=False)
        pts, vals = pts[idx], vals[idx]
    GX, GY = np.meshgrid(gx, gy)
    Z = griddata(pts, vals, (GX, GY), method="linear")
    hole = ~np.isfinite(Z)
    if hole.any():
        Z[hole] = griddata(pts, vals, (GX[hole], GY[hole]), method="nearest")
    return gx, gy, Z, source


def _geology_grid(loaded, frame, nx, ny):
    """Class index per terrain cell from the geology layer's lithology, plus the class legend."""
    import numpy as np
    from rasterio import features
    from rasterio.transform import from_bounds

    for purpose, layer, gdf in loaded:
        if purpose != "geology" or gdf.empty or _is_line_family(gdf.geometry.geom_type.iloc[0]) \
                or _is_point_family(gdf.geometry.geom_type.iloc[0]):
            continue
        plan = pick_layer_symbology(gdf)
        if plan.kind == "fallback" or not plan.entries:
            continue
        dx = (frame[2] - frame[0]) / (nx - 1)
        dy = (frame[3] - frame[1]) / (ny - 1)
        transform = from_bounds(frame[0] - dx / 2, frame[1] - dy / 2, frame[2] + dx / 2, frame[3] + dy / 2, nx, ny)
        shapes = [(g, ci) for g, ci in zip(gdf.geometry, plan.class_index) if g is not None and ci >= 0]
        if not shapes:
            continue
        grid = features.rasterize(shapes, out_shape=(ny, nx), transform=transform, fill=-1, dtype="int32")
        grid = grid[::-1]  # rasterize writes north-up; the terrain grid runs south to north
        return grid, [{"label": e.label.split(": ", 1)[-1], "color": e.color} for e in plan.entries], \
            layer.display_name, plan.field
    return None, [], None, None


def _drape(gx, gy, Z, xs, ys, lift):
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator

    if Z is None:
        return [None if x is None else 0.0 for x in xs]
    f = RegularGridInterpolator((gy, gx), Z, bounds_error=False, fill_value=None)
    out = []
    for x, y in zip(xs, ys):
        if x is None:
            out.append(None)
        else:
            out.append(round(float(f((y, x))) + lift, 1))
    return out


def build_scene(repo, project: str, layers_dir) -> dict:
    import numpy as np
    from shapely.geometry import box

    epsg = repo.get_project_epsg_code(project)
    if epsg is None:
        raise GisError(f"project {project!r} has no coordinate reference system set yet")
    layers_dir = Path(layers_dir)
    loaded, skipped = [], []
    for layer in repo.list_gis_layers(project):
        if layer.kind == "raster":
            continue
        try:
            gdf = _load_layer_gdf(layer, layers_dir, epsg)
        except GisError as e:
            skipped.append(str(e))
            continue
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
        loaded.append((effective_purpose(layer, gdf), layer, gdf))

    pits = [p for p in repo.list_pits() if p.project == project]
    frame = _frame(loaded, pits)
    if frame is None:
        raise GisError("nothing to show yet: upload a layer or add pits with coordinates")
    clip_box = box(*frame)
    clipped = []
    for purpose, layer, gdf in loaded:
        try:
            g = gdf.clip(clip_box)
        except Exception:  # noqa: BLE001 - invalid geometries: keep the unclipped layer rather than fail
            g = gdf
        clipped.append((purpose, layer, g[g.geometry.notna() & ~g.geometry.is_empty]))
    # Terrain uses contours a little beyond the frame so the surface edges are interpolated, not extrapolated.
    w, h = frame[2] - frame[0], frame[3] - frame[1]
    scale = MAX_GRID / max(w, h)
    nx, ny = max(20, int(round(w * scale))), max(20, int(round(h * scale)))
    gx, gy, Z, terrain_source = _terrain(clipped, pits, frame, nx, ny)
    geo_grid, geo_classes, geo_layer, geo_field = _geology_grid(clipped, frame, nx, ny)
    cell = max(w / nx, h / ny)
    lift = 0.0 if Z is None else max(0.3, float(np.nanmax(Z) - np.nanmin(Z)) * 0.004)

    scene = {
        "project": project, "epsg": epsg, "frame": [_r(v) for v in frame], "skipped": skipped,
        "terrain": None, "geology": None, "lines": [], "polygons": [], "contours": None, "pits": None,
    }
    if Z is not None:
        scene["terrain"] = {
            "x": [_r(v) for v in gx], "y": [_r(v) for v in gy],
            "z": [[_r(v) for v in row] for row in Z], "source": terrain_source,
            "zmin": _r(np.nanmin(Z)), "zmax": _r(np.nanmax(Z)),
        }
    if geo_grid is not None:
        scene["geology"] = {"layer": geo_layer, "field": geo_field, "classes": geo_classes,
                            "grid": geo_grid.tolist()}

    for purpose, layer, gdf in clipped:
        if gdf.empty:
            continue
        gt = gdf.geometry.geom_type.iloc[0]
        if purpose == "contour":
            col = _elevation_column(gdf)
            if col is None:
                xs, ys = _xy_with_breaks(gdf, cell / 3)
                scene["lines"].append({"name": layer.display_name, "purpose": "contour", "color": "#8b5a2b",
                                       "width": 1, "x": xs, "y": ys, "z": _drape(gx, gy, Z, xs, ys, lift)})
                continue
            z_all = gdf[col].astype(float)
            base = _contour_interval(z_all.dropna()) or 1.0
            relief = float(z_all.max() - z_all.min()) if len(z_all) else 0.0
            interval = base
            for step in (1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500):
                if step >= base and step >= relief / 40.0 and abs(step / base - round(step / base)) < 1e-6:
                    interval = float(step)
                    break
            index_step = interval * 5
            m = np.isclose(np.mod(z_all, interval), 0) | np.isclose(np.mod(z_all, interval), interval)
            sub = gdf[m]
            zs = z_all[m]
            is_index = np.isclose(np.mod(zs, index_step), 0) | np.isclose(np.mod(zs, index_step), index_step)
            minor_x, minor_y = _xy_with_breaks(sub[~is_index], cell / 3)
            major_x, major_y = _xy_with_breaks(sub[is_index], cell / 3)
            major_z = []
            for geom, z in zip(sub[is_index].geometry, zs[is_index]):
                g = geom.simplify(cell / 3, preserve_topology=False)
                for coords in _line_parts(g):
                    major_z.extend([_r(z + lift)] * len(coords))
                    major_z.append(None)
            scene["contours"] = {"name": layer.display_name, "interval": interval, "index_step": index_step,
                                 "minor": {"x": minor_x, "y": minor_y}, "major": {"x": major_x, "y": major_y,
                                                                                  "z": major_z}}
        elif _is_point_family(gt):
            plan = pick_layer_symbology(gdf)
            scene["polygons"].append({"name": layer.display_name, "purpose": purpose, "kind": "points",
                                      "x": [_r(g.x) for g in gdf.geometry], "y": [_r(g.y) for g in gdf.geometry],
                                      "text": [", ".join(f"{c}={gdf.iloc[i][c]}" for c in list(gdf.columns)[:4]
                                                         if c != gdf.geometry.name) for i in range(len(gdf))],
                                      "color": "#ff7f00", "field": plan.field})
        elif _is_line_family(gt) or purpose in ("boundary", "block", "streams", "structures"):
            color, width, label = _LINE_STYLE.get(purpose, _LINE_STYLE["other"])
            xs, ys = _xy_with_breaks(gdf if _is_line_family(gt) else gdf.boundary, cell / 4)
            scene["lines"].append({"name": label or layer.display_name, "layer": layer.display_name,
                                   "purpose": purpose, "color": color, "width": width,
                                   "x": xs, "y": ys, "z": _drape(gx, gy, Z, xs, ys, lift * 2)})
        else:
            plan = pick_layer_symbology(gdf)
            groups = {}
            for i, geom in enumerate(gdf.geometry):
                ci = plan.class_index[i] if plan.kind != "fallback" else -1
                groups.setdefault(ci, []).append(geom)
            for ci, geoms in groups.items():
                import geopandas as gpd
                sub = gpd.GeoDataFrame(geometry=geoms, crs=gdf.crs)
                xs, ys = _xy_with_breaks(sub, cell / 4)
                if ci >= 0:
                    entry = plan.entries[ci]
                    name, color = entry.label.split(": ", 1)[-1], entry.color
                else:
                    name, color = layer.display_name, "#bdbdbd"
                scene["polygons"].append({"name": name, "layer": layer.display_name, "purpose": purpose,
                                          "kind": "polygon", "color": color, "x": xs, "y": ys})

    if pits:
        grades, depth = [], []
        for p in pits:
            _, g, _ = repo.get_pit_aggregates(p.pit_id)
            grades.append(g)
        known = [g for g in grades if g is not None]
        cls_idx, classes = classify_grades(known, DEFAULT_GRADE_BREAKS_G_M3) if known else ([], [])
        it = iter(cls_idx)
        colors = [classes[next(it)].color if g is not None else "#9e9e9e" for g in grades]
        zsurf = _drape(gx, gy, Z, [p.easting for p in pits], [p.northing for p in pits], 0.0)
        zc = []
        for p, zs in zip(pits, zsurf):
            # Use the surveyed RL when it agrees with the terrain; otherwise the terrain is the better collar.
            if Z is None:
                zc.append(_r(p.rl if p.rl is not None else 0.0))
            elif p.rl is not None and np.isfinite(p.rl) and abs(p.rl - zs) < 30:
                zc.append(_r(p.rl))
            else:
                zc.append(_r(zs))
        scene["pits"] = {
            "id": [p.pit_id for p in pits], "x": [_r(p.easting) for p in pits], "y": [_r(p.northing) for p in pits],
            "z": zc, "depth": [_r(p.max_depth_m, 2) for p in pits],
            "grade": [None if g is None else round(float(g), 3) for g in grades], "color": colors,
            "classes": [{"label": c.label, "color": c.color} for c in classes],
        }
    return scene
