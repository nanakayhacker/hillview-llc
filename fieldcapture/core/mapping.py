"""
Module 6 -- static cartographic map generation, Desktop-only (see
core/gis.py's own docstring on why: geopandas/rasterio/shapely/fiona/
pyproj have no confirmed Chaquopy/Android path).

Two map products, matching the two real reference products the user
supplied as design examples (flattened PDF exports, not machine-
readable GIS files themselves -- see docs/GIS_MAPPING.md for exactly
what was and wasn't usable from them):

- `generate_pit_grade_map`: drapes a project's own logged pit
  coordinates, styled by graduated `Pit Block Grade (g/m³)` classes
  (the same "value range (feature count)" legend style as the real
  reference maps), over whatever vector/raster layers the geologist
  uploaded (property boundary, regional geology, imagery).
- `generate_resource_map`: drapes a block's alluvial resource estimate
  (Module 4's own `BlockEstimate.average_grade_g_m3`) onto the
  geologist-supplied block-polygon shapefile, with a contour-line
  layer and the block's own member pits, for a prospecting/resource
  map in the same style.
- `generate_target_resource_map`: Module 4B's own georeferenced map --
  the uploaded target boundary polygon, every kriged 20x20m block
  coloured by its own diluted grade class, and the member pits used as
  samples. Part of the "Geospatially georeferenced maps in jpeg and
  pdf" deliverable the geospatially-constrained MRE request asks for.

Every map gets a north arrow, a scale bar (computed from the map's own
real CRS units, not a guessed length), a legend, and a title -- the
same cartographic furniture every real reference map had. Nothing here
invents geometry: a map with no uploaded boundary/geology layer still
renders, just with only the pit points on a plain grid -- never a
silently fabricated basemap.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from core.gis import GisError
from core.models import GisLayer
from db.repository import Repository

# Matches this system's own established significant-intersection cutoff
# (core/intercepts.py's DEFAULT_CUTOFF_G_M3) as the first real break,
# then two further breaks roughly matching the spread seen in the real
# reference maps' own legends -- a named, documented default, not a
# buried literal, and overridable per call.
DEFAULT_GRADE_BREAKS_G_M3: tuple[float, ...] = (0.0, 0.09, 0.3, 0.8)
GRADE_CLASS_COLORS: tuple[str, ...] = ("#7fc97f", "#8c2d04", "#fee391", "#7f0000")

_PURPOSE_STYLE: dict[str, dict] = {
    "boundary": {"edgecolor": "magenta", "facecolor": "none", "linewidth": 1.6, "zorder": 5},
    "geology": {"edgecolor": "black", "linewidth": 0.3, "alpha": 0.55, "zorder": 1},
    "contour": {"edgecolor": "#8b5a2b", "facecolor": "none", "linewidth": 0.4, "zorder": 2},
    "streams": {"edgecolor": "#1f78b4", "facecolor": "none", "linewidth": 1.1, "zorder": 4},
    "structures": {"edgecolor": "#c0392b", "facecolor": "none", "linewidth": 1.2, "zorder": 4},
    "block": {"edgecolor": "black", "linewidth": 0.8, "zorder": 3},
    "other": {"edgecolor": "gray", "facecolor": "none", "linewidth": 0.5, "zorder": 1},
}

# The same outline colours as `_PURPOSE_STYLE`, re-exposed as a plain,
# JSON-serialisable mapping -- the live (Leaflet) map's own JS cannot
# import a Python dict directly, so `webapp/app.py` passes this to the
# template for the "no attribute looked stylable" fallback case,
# keeping the live map and the static maps using the SAME colour per
# purpose rather than two independently-maintained palettes.
PURPOSE_OUTLINE_COLORS: dict[str, str] = {p: s["edgecolor"] for p, s in _PURPOSE_STYLE.items()}


@dataclass(frozen=True)
class GradeClass:
    label: str
    low: float
    high: float | None  # None = open-ended top class
    color: str
    count: int


def classify_grades(
    values: list[float], breaks: tuple[float, ...] = DEFAULT_GRADE_BREAKS_G_M3
) -> tuple[list[int], list[GradeClass]]:
    """Returns (class index per value, the class legend entries with
    their real counts) -- the same "range (count)" legend style as the
    real reference maps, computed from the real data, not invented."""
    edges = list(breaks) + [None]
    class_indices = []
    for v in values:
        idx = len(edges) - 2
        for i in range(len(edges) - 1):
            hi = edges[i + 1]
            if hi is None or v < hi:
                idx = i
                break
        class_indices.append(idx)
    counts = [class_indices.count(i) for i in range(len(edges) - 1)]
    classes = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        label = f"{lo:.2f} - {hi:.2f}" if hi is not None else f">= {lo:.2f}"
        color = GRADE_CLASS_COLORS[i % len(GRADE_CLASS_COLORS)]
        classes.append(GradeClass(label=f"{label} ({counts[i]})", low=lo, high=hi, color=color, count=counts[i]))
    return class_indices, classes


# A small, visually distinct categorical palette, used whenever an
# uploaded layer's own attribute column is identified as categorical
# (a handful of distinct string values) -- kept separate from
# GRADE_CLASS_COLORS, which is reserved for the grade-specific
# green->red convention used everywhere grade itself is shown.
CATEGORICAL_LAYER_COLORS: tuple[str, ...] = (
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666",
)

# A bare feature-ID column (whatever the uploading software called it)
# is unique per feature and categorises nothing -- skipped when
# looking for a stylable attribute, never offered as "12 categories of
# the same thing repeated once each".
_ID_LIKE_FIELD_NAMES = {"fid", "id", "objectid", "gid", "shape_id", "index"}
# Feature-ID columns under other names (Geo_id, PIT_ID, OBJECTID_1, Shape_Leng...) say nothing about the geology and
# must not be what a layer is coloured by.
_ID_LIKE_PATTERN = r"(^|_)(id|fid|gid|oid|objectid)(_\d+)?$|^shape_(leng|length|area)$|^(fid|gid|objectid)\d*$"
# Columns a geologist expects a layer to be coloured by, in order of preference.
_PREFERRED_FIELD_KEYWORDS = ("lith", "rock", "unit", "formation", "geol", "name", "label", "code", "group", "class",
                             "type", "elev", "height", "contour", "grade", "au", "value", "val")


def _is_id_like(col: str) -> bool:
    import re

    c = col.strip().lower()
    return c in _ID_LIKE_FIELD_NAMES or re.search(_ID_LIKE_PATTERN, c) is not None


def _candidate_columns(gdf) -> list[str]:
    cols = [c for c in gdf.columns if c != gdf.geometry.name and not _is_id_like(str(c))]

    def rank(c):
        low = str(c).lower()
        for i, k in enumerate(_PREFERRED_FIELD_KEYWORDS):
            if k in low:
                return i
        return len(_PREFERRED_FIELD_KEYWORDS)

    return sorted(cols, key=lambda c: (rank(c), cols.index(c)))


@dataclass(frozen=True)
class SymbologyEntry:
    label: str
    color: str


@dataclass(frozen=True)
class SymbologyPlan:
    """What `pick_layer_symbology` decided for one layer: a real
    attribute-driven scheme (`kind` "categorical" or "graduated"), or
    `kind="fallback"` (no attribute column looked stylable -- the
    caller uses the existing purpose-based `_PURPOSE_STYLE` colour
    instead, never nothing). `class_index` has one entry per row of
    the GeoDataFrame it was computed from, in the SAME row order,
    indexing into `entries` (-1 for a row whose own value was null) --
    the same "class index aligned to the data" shape `classify_grades`
    already returns for pit grades, generalised to an arbitrary
    attribute column."""

    kind: str  # "categorical" | "graduated" | "fallback"
    field: str | None
    entries: list[SymbologyEntry]
    class_index: list[int]


def pick_layer_symbology(gdf) -> SymbologyPlan:
    """Picks ONE attribute column to symbolise an uploaded layer by --
    the same idea `classify_grades` already applies to pit grade,
    generalised to an arbitrary uploaded shapefile/MapInfo file whose
    attribute schema is not known in advance.

    Heuristic, documented here rather than buried: scans the layer's
    own attribute columns in their own file order (skipping the
    geometry column and any bare feature-ID field -- see
    `_ID_LIKE_FIELD_NAMES`) for the FIRST one that is either:

    - numeric (int/float, not bool) with at least two distinct real
      values -> GRADUATED, 4 equal-interval classes over its own real
      min/max. Equal-interval, not `classify_grades`'s own fixed
      domain-meaningful breaks (0.09 g/m³ etc.), since an arbitrary
      uploaded attribute's own meaningful breakpoints cannot be known
      in advance the way grade's can.
    - text with between 2 and 12 distinct non-null values ->
      CATEGORICAL, one colour per distinct value, in first-seen order.
      12 is a practical ceiling: a column with more distinct values
      than that reads as closer to a free-text/ID field than a real
      category, and produces an unreadable legend -- skipped in favour
      of the next candidate column, or the fallback if none qualify.

    Returns `kind="fallback"` (empty entries) if nothing qualifies --
    the caller is expected to fall back to the existing purpose-based
    style, never silently render nothing."""
    import pandas as pd

    if gdf is None or gdf.empty:
        return SymbologyPlan(kind="fallback", field=None, entries=[], class_index=[])

    for col in _candidate_columns(gdf):
        series = gdf[col]
        non_null = series.dropna()
        if non_null.empty:
            continue

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = non_null.astype(float)
            lo, hi = float(values.min()), float(values.max())
            if hi <= lo:
                continue  # every real value identical -- nothing to grade by, try the next column
            n_classes = 4
            edges = [lo + (hi - lo) * i / n_classes for i in range(n_classes + 1)]
            class_index = []
            for v in series:
                if pd.isna(v):
                    class_index.append(-1)
                    continue
                v = float(v)
                idx = n_classes - 1
                for i in range(n_classes):
                    if v <= edges[i + 1] or i == n_classes - 1:
                        idx = i
                        break
                class_index.append(idx)
            entries = [
                SymbologyEntry(
                    label=f"{col}: {edges[i]:.2f} - {edges[i + 1]:.2f}",
                    color=GRADE_CLASS_COLORS[i % len(GRADE_CLASS_COLORS)],
                )
                for i in range(n_classes)
            ]
            return SymbologyPlan(kind="graduated", field=col, entries=entries, class_index=class_index)

        distinct = list(dict.fromkeys(str(v) for v in non_null))
        if 2 <= len(distinct) <= 12:
            color_by_value = {v: CATEGORICAL_LAYER_COLORS[i % len(CATEGORICAL_LAYER_COLORS)] for i, v in enumerate(distinct)}
            class_index = [distinct.index(str(v)) if pd.notna(v) else -1 for v in series]
            entries = [SymbologyEntry(label=f"{col}: {v}", color=color_by_value[v]) for v in distinct]
            return SymbologyPlan(kind="categorical", field=col, entries=entries, class_index=class_index)

    return SymbologyPlan(kind="fallback", field=None, entries=[], class_index=[])


def _base_geometry_type(geometry_type: str | None) -> str | None:
    """'LineString Z', '3D MultiPolygon', 'Measured 3D Point' and the like -> the plain 2D type name."""
    if not geometry_type:
        return geometry_type
    words = [w for w in str(geometry_type).replace("3D", " ").split() if w not in ("Z", "M", "ZM", "Measured")]
    return words[0] if words else geometry_type


def _is_point_family(geometry_type: str | None) -> bool:
    return _base_geometry_type(geometry_type) in ("Point", "MultiPoint")


def _is_line_family(geometry_type: str | None) -> bool:
    return _base_geometry_type(geometry_type) in ("LineString", "MultiLineString", "LinearRing")


def _plot_outline_with_halo(gdf, ax, geometry_type: str | None, color: str, linewidth: float = 1.6, zorder: float = 5.0) -> None:
    """Draws gdf's own outline with a wide, light 'halo' stroke
    underneath a narrower, saturated stroke of `color` on top -- keeps
    a vector layer's outline readable against a visually busy or
    similarly-coloured satellite basemap/raster/other layer, instead of
    a single thin line that can disappear against it. Polygon layers
    get their boundary outlined this way (any fill is a separate plot
    call by the caller, underneath this one); line layers get the line
    itself outlined. Point layers are skipped here -- a point marker's
    own dark edgecolor already gives it enough contrast (verified by
    looking at the rendered output), and a halo around a small marker
    reads as visual noise rather than help."""
    if _is_point_family(geometry_type):
        return
    if _is_line_family(geometry_type):
        gdf.plot(ax=ax, color="white", linewidth=linewidth + 2.2, zorder=zorder - 0.1, capstyle="round")
        gdf.plot(ax=ax, color=color, linewidth=linewidth, zorder=zorder, capstyle="round")
    else:  # polygon family (and the "other"/unknown fallback -- treated as area-like)
        gdf.plot(ax=ax, facecolor="none", edgecolor="white", linewidth=linewidth + 2.2, zorder=zorder - 0.1)
        gdf.plot(ax=ax, facecolor="none", edgecolor=color, linewidth=linewidth, zorder=zorder)


_NAME_PURPOSE_HINTS = (("contour", "contour"), ("topo", "contour"), ("stream", "streams"), ("river", "streams"),
                       ("drain", "streams"), ("creek", "streams"), ("fault", "structures"), ("lineament", "structures"),
                       ("shear", "structures"), ("boundary", "boundary"), ("licen", "boundary"), ("geol", "geology"),
                       ("lith", "geology"))


def effective_purpose(layer: GisLayer, gdf=None) -> str:
    """The purpose a layer is drawn as. Layers uploaded as "other" before the streams/structures purposes existed
    are recognised by name (Stream.shp, Faults.shp...), and a line layer with an elevation column is a contour."""
    purpose = layer.purpose or "other"
    if purpose not in ("other", "imagery"):
        return purpose
    name = (layer.display_name or "").lower()
    for key, p in _NAME_PURPOSE_HINTS:
        if key in name:
            return p
    if gdf is not None and not gdf.empty and _is_line_family(gdf.geometry.geom_type.mode().iloc[0]):
        if _elevation_column(gdf):
            return "contour"
    return purpose


def _elevation_column(gdf) -> str | None:
    import pandas as pd

    for col in gdf.columns:
        low = str(col).lower()
        if col != gdf.geometry.name and any(k in low for k in ("elev", "contour", "height", "altitude")) \
                or low in ("z", "zz", "rl", "level"):
            if pd.api.types.is_numeric_dtype(gdf[col]):
                return col
    return None


def _contour_interval(values) -> float | None:
    import numpy as np

    u = np.unique(np.round(np.asarray(values, float), 3))
    if len(u) < 2:
        return None
    d = np.diff(u)
    d = d[d > 0]
    return float(np.median(d)) if len(d) else None


def _plot_contours(gdf, ax, label_prefix: str = "Contours") -> None:
    """Thin contour lines with every fifth (index) contour heavier and labelled -- how a topographic base is read,
    instead of colour classes that swamp the map."""
    import numpy as np

    col = _elevation_column(gdf)
    color = _PURPOSE_STYLE["contour"]["edgecolor"]
    if col is None:
        gdf.plot(ax=ax, color=color, linewidth=0.35, alpha=0.6, zorder=2, label=label_prefix)
        return
    base = _contour_interval(gdf[col].dropna()) or 1.0
    z_all = gdf[col].astype(float)
    # A dense survey (1 m contours over hundreds of metres of relief) turns into a solid brown band at map scale:
    # show a multiple of the surveyed interval so that about 80 levels span the layer's relief.
    relief = float(z_all.max() - z_all.min()) if len(z_all) else 0.0
    interval = base
    for step in (1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500):
        if step >= base and step >= relief / 80.0 and abs(step / base - round(step / base)) < 1e-6:
            interval = float(step)
            break
    shown = np.isclose(np.mod(z_all, interval), 0) | np.isclose(np.mod(z_all, interval), interval)
    gdf = gdf[shown]
    index_step = interval * 5
    z = gdf[col].astype(float)
    is_index = np.isclose(np.mod(z, index_step), 0) | np.isclose(np.mod(z, index_step), index_step)
    minor, major = gdf[~is_index], gdf[is_index]
    if not minor.empty:
        minor.plot(ax=ax, color=color, linewidth=0.3, alpha=0.45, zorder=2,
                   label=f"{label_prefix} ({interval:g} m interval)")
    if not major.empty:
        major.plot(ax=ax, color=color, linewidth=0.8, alpha=0.75, zorder=2.1, label=f"Index contours ({index_step:g} m)")
        # Label the longest piece of each index elevation, inside the current view.
        for zval, grp in major.groupby(z[is_index]):
            geom = max(grp.geometry, key=lambda g: g.length)
            try:
                pt = geom.interpolate(0.5, normalized=True)
            except Exception:  # noqa: BLE001
                continue
            ax.text(pt.x, pt.y, f"{zval:g}", fontsize=5.5, color="#6b3e12", ha="center", va="center", zorder=2.2,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7), clip_on=True)


def _plot_streams(gdf, ax, label: str = "Streams") -> None:
    """Blue drainage, wider for higher stream order when the layer carries one."""
    import pandas as pd

    color = _PURPOSE_STYLE["streams"]["edgecolor"]
    order_col = next((c for c in gdf.columns if c != gdf.geometry.name and pd.api.types.is_numeric_dtype(gdf[c])
                      and any(k in str(c).lower() for k in ("order", "strahler", "strm", "rank", "class"))), None)
    if order_col is not None and gdf[order_col].nunique() > 1:
        o = gdf[order_col].astype(float)
        lo, hi = float(o.min()), float(o.max())
        widths = 0.6 + 1.6 * (o - lo) / (hi - lo)
        for w in sorted(widths.round(1).unique()):
            gdf[widths.round(1) == w].plot(ax=ax, color=color, linewidth=float(w), zorder=4)
        ax.plot([], [], color=color, linewidth=1.4, label=f"{label} (width by {order_col})")
    else:
        gdf.plot(ax=ax, color=color, linewidth=1.0, zorder=4, label=label)


def plot_layer_with_symbology(gdf, ax, layer: GisLayer) -> SymbologyPlan:
    """Draws one uploaded layer the way a geologist reads it: contours as thin lines with labelled index contours,
    streams in blue, faults in red, the boundary as a strong outline, polygons (geology) filled by their most
    meaningful attribute (lithology, unit, name... never a feature ID) with thin edges, points by attribute. Returns
    the `SymbologyPlan` used for attribute styling ("fallback" when the purpose style was used)."""
    fallback = SymbologyPlan(kind="fallback", field=None, entries=[], class_index=[])
    purpose = effective_purpose(layer, gdf)
    style = _PURPOSE_STYLE.get(purpose, _PURPOSE_STYLE["other"])
    outline_color = style.get("edgecolor", "black")
    # The geometry actually in the file decides how it is drawn (a stored type can be missing or carry Z/M).
    try:
        geometry_type = gdf.geometry.geom_type.mode().iloc[0] if not gdf.empty else layer.geometry_type
    except Exception:  # noqa: BLE001
        geometry_type = layer.geometry_type
    is_point = _is_point_family(geometry_type)
    is_line = _is_line_family(geometry_type)
    base_linewidth = style.get("linewidth", 1.0)
    base_zorder = style.get("zorder", 1)
    name = layer.display_name

    if is_line and purpose == "contour":
        _plot_contours(gdf, ax, label_prefix=f"{name} contours" if name.lower() not in ("contour", "contours") else "Contours")
        return fallback
    if is_line and purpose == "streams":
        _plot_streams(gdf, ax, label=name if name.lower() not in ("stream", "streams") else "Streams")
        return fallback
    if is_line and purpose == "structures":
        gdf.plot(ax=ax, color=outline_color, linewidth=1.2, linestyle="--", zorder=4, label=name)
        return fallback
    if purpose in ("boundary", "block") and not is_point:
        _plot_outline_with_halo(gdf, ax, geometry_type, outline_color, linewidth=max(base_linewidth, 1.4),
                                zorder=base_zorder + 6)
        ax.plot([], [], color=outline_color, linewidth=1.6, label=name)
        return fallback

    plan = pick_layer_symbology(gdf)

    if plan.kind == "fallback":
        if is_line:
            gdf.plot(ax=ax, color=outline_color, linewidth=max(base_linewidth, 0.7), zorder=base_zorder + 1, label=name)
        elif is_point:
            gdf.plot(ax=ax, color=outline_color, markersize=18, edgecolor="black", linewidth=0.4,
                     zorder=base_zorder + 1, label=name)
        else:
            gdf.plot(ax=ax, facecolor="#d9d9d9", edgecolor="#555555", linewidth=0.4, alpha=0.5, zorder=base_zorder,
                     label=name)
        return plan

    for i, entry in enumerate(plan.entries):
        idx = [j for j, c in enumerate(plan.class_index) if c == i]
        if not idx:
            continue
        subset = gdf.iloc[idx]
        if is_point:
            subset.plot(
                ax=ax, color=entry.color, markersize=style.get("markersize", 24),
                edgecolor="black", linewidth=0.6, zorder=base_zorder + 1, label=entry.label,
            )
        elif is_line:
            # Lines carry their class colour on the stroke itself: a "facecolor" with no edge drew nothing,
            # and the empty legend entry it produced crashed the map (IndexError in matplotlib's legend).
            subset.plot(ax=ax, color=entry.color, linewidth=max(base_linewidth, 0.9), zorder=base_zorder + 0.5,
                        label=entry.label)
        else:
            subset.plot(ax=ax, facecolor=entry.color, edgecolor="#444444", linewidth=0.35,
                        alpha=style.get("alpha", 0.5), zorder=base_zorder, label=entry.label)
    return plan


def _load_layer_gdf(layer: GisLayer, layers_dir: Path, target_epsg: int):
    """Reads one catalogued layer for a map/report. Raises `GisError`
    on ANY read failure, not just a missing CRS -- confirmed as a real
    bug, not hypothetical: a layer that failed to read for any reason
    (moved/deleted file, a transient Windows file-sharing lock on a
    just-extracted shapefile, a corrupt re-save) used to raise the raw
    pyogrio/fiona driver exception straight out of this function,
    uncaught by every caller's own `except (GisError, ImportError)`
    block -- the exact "report/map is not downloadable" symptom a user
    hit in practice (a plain 500, not a clean error message). The
    matching fix for the live-map/portfolio/geological-repository
    `.geojson` endpoints (`webapp/app.py`'s `_read_layer_as_wgs84`)
    never reached this module's own separate map-generation path."""
    import geopandas as gpd

    try:
        gdf = gpd.read_file(layers_dir / layer.file_path)
    except GisError:
        raise
    except Exception as exc:
        raise GisError(f"layer {layer.display_name!r} could not be read ({exc})") from exc
    if gdf.crs is None:
        raise GisError(f"layer {layer.display_name!r} has no CRS")
    return gdf.to_crs(epsg=target_epsg)


def _draw_scale_bar(ax, utm_units: bool = True) -> None:
    """A real scale bar sized from the axes' own current extent in the
    map's CRS units (metres, for every CRS this app works with -- all
    WGS84 UTM), not a fixed guessed length."""
    import matplotlib.ticker as mticker

    xlim = ax.get_xlim()
    width_m = abs(xlim[1] - xlim[0])
    # A "nice" round length: about a fifth of the map width, rounded to 1/2/5 x 10^n.
    raw = width_m / 5
    magnitude = 10 ** (len(str(int(raw))) - 1) if raw >= 1 else 1
    for nice in (1, 2, 5, 10):
        length = nice * magnitude
        if length >= raw:
            break
    x0 = xlim[0] + width_m * 0.03
    y0 = ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.04
    ax.plot([x0, x0 + length], [y0, y0], color="black", linewidth=3, solid_capstyle="butt", zorder=30)
    label = f"{length/1000:g} km" if length >= 1000 else f"{length:g} m"
    ax.text(x0 + length / 2, y0 + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.008, label, ha="center", va="bottom",
            fontsize=8, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=30)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))


def _draw_north_arrow(ax) -> None:
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    x = xlim[1] - (xlim[1] - xlim[0]) * 0.06
    y0 = ylim[0] + (ylim[1] - ylim[0]) * 0.80
    y1 = ylim[0] + (ylim[1] - ylim[0]) * 0.92
    ax.annotate(
        "N", xy=(x, y1), xytext=(x, y0), ha="center",
        arrowprops=dict(facecolor="black", width=4, headwidth=12), fontsize=11, fontweight="bold",
    )


def generate_pit_grade_map(
    repo: Repository,
    project: str,
    layers_dir: str | Path,
    out_path: str | Path,
    grade_breaks: tuple[float, ...] = DEFAULT_GRADE_BREAKS_G_M3,
    title: str | None = None,
) -> Path:
    """Drapes every fully-logged pit in `project` (one with a non-NULL
    `Pit Block Grade (g/m³)`) onto that project's own uploaded vector/
    raster layers, classed by grade. Raises GisError if the project has
    no `epsg_code` set (core/gis.py's own rule: never guessed)."""
    import geopandas as gpd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    import rasterio.plot
    from shapely.geometry import Point

    target_epsg = repo.get_project_epsg_code(project)
    if target_epsg is None:
        raise GisError(f"project {project!r} has no epsg_code set -- cannot place its pits on a map")

    layers_dir = Path(layers_dir)
    layers = repo.list_gis_layers(project)

    pit_grades: list[tuple] = []
    for p in repo.list_pits():
        if p.project != project:
            continue
        _, block_grade, _ = repo.get_pit_aggregates(p.pit_id)
        if block_grade is not None:
            pit_grades.append((p, block_grade))

    fig, ax = plt.subplots(figsize=(13, 9.5))
    loaded = []
    for layer in layers:
        if layer.kind == "raster":
            with rasterio.open(layers_dir / layer.file_path) as src:
                rasterio.plot.show(src, ax=ax, zorder=0)
        else:
            gdf = _load_layer_gdf(layer, layers_dir, target_epsg)
            loaded.append((layer, gdf))
    # geology underneath, then contours, streams/structures, boundaries on top
    order = {"geology": 0, "other": 1, "contour": 2, "streams": 3, "structures": 4, "block": 5, "boundary": 6}
    for layer, gdf in sorted(loaded, key=lambda lg: order.get(effective_purpose(lg[0], lg[1]), 1)):
        plot_layer_with_symbology(gdf, ax, layer)

    pits = [pg[0] for pg in pit_grades]
    if pits:
        geometry = [Point(p.easting, p.northing) for p in pits]
        grades = [pg[1] for pg in pit_grades]
        class_idx, classes = classify_grades(grades, grade_breaks)
        gdf_pits = gpd.GeoDataFrame(
            {"pit_id": [p.pit_id for p in pits], "grade": grades, "class": class_idx},
            geometry=geometry, crs=f"EPSG:{target_epsg}",
        )
        for i, cls in enumerate(classes):
            subset = gdf_pits[gdf_pits["class"] == i]
            if not subset.empty:
                subset.plot(ax=ax, color=cls.color, markersize=26 + 14 * i, edgecolor="black", linewidth=0.7,
                            zorder=20, label=f"Pits {cls.label}")

    # Frame the map on the property: the boundary if there is one, else the pits with a margin, else the layers.
    frame = None
    for layer, gdf in loaded:
        if effective_purpose(layer, gdf) in ("boundary", "block") and not gdf.empty:
            b = gdf.total_bounds
            frame = b if frame is None else (min(frame[0], b[0]), min(frame[1], b[1]), max(frame[2], b[2]), max(frame[3], b[3]))
    if frame is None and pits:
        xs = [p.easting for p in pits]
        ys = [p.northing for p in pits]
        frame = (min(xs), min(ys), max(xs), max(ys))
    if frame is not None:
        w, h = frame[2] - frame[0], frame[3] - frame[1]
        pad = max(0.12 * max(w, h), 150.0)
        ax.set_xlim(frame[0] - pad, frame[2] + pad)
        ax.set_ylim(frame[1] - pad, frame[3] + pad)

    ax.set_title(title or f"{project} -- Pit Block Grade (g/m³)", fontsize=13, fontweight="bold")
    ax.set_aspect("equal")
    if pits:
        _label_top_pits(ax, gdf_pits)
    ax.grid(color="#999999", linewidth=0.3, alpha=0.4)
    ax.set_xlabel(f"Easting (m), EPSG:{target_epsg}")
    ax.set_ylabel("Northing (m)")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        seen = {}
        for hd, lb in zip(handles, labels):
            seen.setdefault(lb, hd)
        ax.legend(list(seen.values()), list(seen.keys()), loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5,
                  framealpha=0.95, title="Legend", title_fontsize=9, borderaxespad=0)
    _draw_scale_bar(ax)
    _draw_north_arrow(ax)
    if pits:
        ax.text(0.0, -0.1, f"{len(pits)} logged pits; labels show the highest grades (g/m³).", transform=ax.transAxes,
                fontsize=7.5, color="#444444")

    out_path = Path(out_path)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _label_top_pits(ax, gdf_pits, max_labels: int = 12) -> None:
    """Names the highest-grade pits, moving each label to the first nearby spot that does not cover an earlier one."""
    top = gdf_pits.sort_values("grade", ascending=False).head(min(max_labels, max(3, len(gdf_pits) // 6)))
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed = []
    offsets = [(5, 5), (5, -12), (-5, 5), (-5, -12), (8, 14), (8, -20), (-8, 14), (-8, -20)]
    for _, r in top.iterrows():
        for dx, dy in offsets:
            t = ax.annotate(f"{r.pit_id} ({r.grade:.2f})", (r.geometry.x, r.geometry.y), xytext=(dx, dy),
                            textcoords="offset points", fontsize=6.5, zorder=21, ha="left" if dx > 0 else "right",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#888888", lw=0.4, alpha=0.88),
                            arrowprops=dict(arrowstyle="-", lw=0.4, color="#555555") if abs(dy) > 10 else None)
            bb = t.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(bb.overlaps(o) for o in placed):
                placed.append(bb)
                break
            t.remove()


def generate_target_resource_map(
    repo: Repository,
    target,
    boundary_layer: GisLayer,
    layers_dir: str | Path,
    out_path: str | Path,
    title: str | None = None,
) -> Path:
    """Module 4B's own georeferenced map: the target's uploaded
    boundary polygon, its kriged 20x20m block model (`repo.
    get_mre_target_blocks`) coloured by diluted-grade class, and the
    pits whose enriched intervals fed the estimate. Raises GisError if
    the target has not been estimated yet (never draws an empty/
    fabricated block layer)."""
    import geopandas as gpd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.geometry import Point, box

    blocks = repo.get_mre_target_blocks(target.target_id)
    if not blocks:
        raise GisError(f"target {target.target_id!r} has not been estimated yet -- nothing to map")

    target_epsg = repo.get_project_epsg_code(target.project)
    layers_dir = Path(layers_dir)

    fig, ax = plt.subplots(figsize=(10, 10))

    boundary_gdf = _load_layer_gdf(boundary_layer, layers_dir, target_epsg)
    boundary_gdf.plot(ax=ax, facecolor="none", edgecolor="magenta", linewidth=1.8, zorder=5, label="Target boundary")
    _plot_outline_with_halo(boundary_gdf, ax, boundary_layer.geometry_type, "magenta", linewidth=1.8, zorder=5.5)

    # Each block's own `block_size_m` (usually 20m, finer where
    # core/mre_geospatial.py sub-blocked near a gempy wireframe's own
    # high-relief unconformity) -- never a single fixed half-size, now
    # that not every block on a target is necessarily the same size.
    grades = [b.diluted_grade_g_m3 for b in blocks]
    class_idx, classes = classify_grades(grades, DEFAULT_GRADE_BREAKS_G_M3)
    squares = [
        box(b.block_x - b.block_size_m / 2, b.block_y - b.block_size_m / 2,
            b.block_x + b.block_size_m / 2, b.block_y + b.block_size_m / 2)
        for b in blocks
    ]
    gdf_blocks = gpd.GeoDataFrame(
        {"classification": [b.classification for b in blocks], "class": class_idx},
        geometry=squares, crs=f"EPSG:{target_epsg}",
    )
    for i, cls in enumerate(classes):
        subset = gdf_blocks[gdf_blocks["class"] == i]
        if not subset.empty:
            subset.plot(ax=ax, facecolor=cls.color, edgecolor="black", linewidth=0.2, alpha=0.75, label=cls.label)

    pits = [p for p in repo.list_pits() if p.project == target.project]
    if pits:
        gdf_pits = gpd.GeoDataFrame(
            {"pit_id": [p.pit_id for p in pits]},
            geometry=[Point(p.easting, p.northing) for p in pits], crs=f"EPSG:{target_epsg}",
        )
        gdf_pits.plot(ax=ax, color="black", marker="+", markersize=40, zorder=10, label="Pits")

    ax.set_title(title or f"{target.project} -- Target {target.target_id} alluvial resource (indicative)",
                 fontsize=12, fontweight="bold")
    ax.set_aspect("equal")
    ax.grid(color="#999999", linewidth=0.3, alpha=0.4)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, framealpha=0.95, borderaxespad=0)
    _draw_scale_bar(ax)
    _draw_north_arrow(ax)

    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_resource_map(
    repo: Repository,
    project: str,
    block_id: str,
    layers_dir: str | Path,
    out_path: str | Path,
    title: str | None = None,
) -> Path:
    """Drapes one block's member pits and Module 4's own computed
    `average_grade_g_m3` onto the geologist-supplied block-polygon and
    contour-line layers -- the alluvial ore resource demarcation map.
    The block polygon's own geometry is read from whichever `purpose
    == "block"` layer the geologist uploaded for this project; this
    function does not draw a polygon of its own invention."""
    import geopandas as gpd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.geometry import Point

    target_epsg = repo.get_project_epsg_code(project)
    if target_epsg is None:
        raise GisError(f"project {project!r} has no epsg_code set")

    block = repo.get_block(block_id)
    if block is None:
        raise GisError(f"no such block: {block_id!r}")
    estimate = repo.get_block_estimate(block_id)

    layers_dir = Path(layers_dir)
    layers = repo.list_gis_layers(project)
    block_layers = [l for l in layers if l.purpose == "block"]
    contour_layers = [l for l in layers if l.purpose == "contour"]
    if not block_layers:
        raise GisError(f"project {project!r} has no uploaded block-polygon layer (purpose='block')")

    fig, ax = plt.subplots(figsize=(10, 10))

    for layer in contour_layers:
        _plot_contours(_load_layer_gdf(layer, layers_dir, target_epsg), ax)
    frame = None
    for layer in block_layers:
        gdf = _load_layer_gdf(layer, layers_dir, target_epsg)
        label = f"{block_id}: {estimate.average_grade_g_m3:.3f} g/m³" if estimate else block_id
        gdf.plot(ax=ax, facecolor="#fdd49e", edgecolor="black", linewidth=1.0, alpha=0.6, zorder=3)
        _plot_outline_with_halo(gdf, ax, layer.geometry_type, "black", linewidth=1.0, zorder=3.5)
        ax.fill([], [], facecolor="#fdd49e", edgecolor="black", alpha=0.6, label=label)
        if not gdf.empty:
            b = gdf.total_bounds
            frame = b if frame is None else (min(frame[0], b[0]), min(frame[1], b[1]),
                                             max(frame[2], b[2]), max(frame[3], b[3]))

    member_pits = [repo.get_pit(pid) for pid in block.pit_ids]
    member_pits = [p for p in member_pits if p is not None]
    if member_pits:
        gdf_pits = gpd.GeoDataFrame(
            {"pit_id": [p.pit_id for p in member_pits]},
            geometry=[Point(p.easting, p.northing) for p in member_pits],
            crs=f"EPSG:{target_epsg}",
        )
        gdf_pits.plot(ax=ax, color="#e31a1c", edgecolor="black", linewidth=0.6, markersize=40, zorder=10,
                      label="Member pits")
        xs = [p.easting for p in member_pits]
        ys = [p.northing for p in member_pits]
        fb = (min(xs), min(ys), max(xs), max(ys))
        frame = fb if frame is None else (min(frame[0], fb[0]), min(frame[1], fb[1]), max(frame[2], fb[2]),
                                          max(frame[3], fb[3]))
    if frame is not None:
        pad = max(0.15 * max(frame[2] - frame[0], frame[3] - frame[1]), 100.0)
        ax.set_xlim(frame[0] - pad, frame[2] + pad)
        ax.set_ylim(frame[1] - pad, frame[3] + pad)

    ax.set_title(title or f"{project} -- Block {block_id} resource map", fontsize=12, fontweight="bold")
    ax.set_aspect("equal")
    ax.grid(color="#999999", linewidth=0.3, alpha=0.4)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, framealpha=0.95, borderaxespad=0)
    _draw_scale_bar(ax)
    _draw_north_arrow(ax)

    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
