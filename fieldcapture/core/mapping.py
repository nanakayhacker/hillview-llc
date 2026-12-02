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
    "contour": {"edgecolor": "#b8860b", "facecolor": "none", "linewidth": 0.4, "zorder": 2},
    "block": {"edgecolor": "black", "linewidth": 0.8, "zorder": 3},
    "other": {"edgecolor": "gray", "facecolor": "none", "linewidth": 0.5, "zorder": 1},
}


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
    ax.plot([x0, x0 + length], [y0, y0], color="black", linewidth=3, solid_capstyle="butt")
    label = f"{length/1000:g} km" if length >= 1000 else f"{length:g} m"
    ax.text(x0 + length / 2, y0, label, ha="center", va="bottom", fontsize=8)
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

    fig, ax = plt.subplots(figsize=(10, 10))

    for layer in layers:
        style = _PURPOSE_STYLE.get(layer.purpose, _PURPOSE_STYLE["other"])
        if layer.kind == "raster":
            with rasterio.open(layers_dir / layer.file_path) as src:
                rasterio.plot.show(src, ax=ax)
        else:
            gdf = _load_layer_gdf(layer, layers_dir, target_epsg)
            gdf.plot(ax=ax, **style, label=layer.display_name)

    pit_grades: list[tuple] = []
    for p in repo.list_pits():
        if p.project != project:
            continue
        _, block_grade, _ = repo.get_pit_aggregates(p.pit_id)
        if block_grade is not None:
            pit_grades.append((p, block_grade))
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
                subset.plot(ax=ax, color=cls.color, markersize=30, zorder=10, label=cls.label)

    ax.set_title(title or f"{project} -- Pit Block Grade (g/m³)")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
    _draw_scale_bar(ax)
    _draw_north_arrow(ax)

    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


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

    half = 10.0  # BLOCK_SIZE_M / 2, kept a local literal to avoid a core/mapping<->core/mre_geospatial import
    grades = [b.diluted_grade_g_m3 for b in blocks]
    class_idx, classes = classify_grades(grades, DEFAULT_GRADE_BREAKS_G_M3)
    squares = [box(b.block_x - half, b.block_y - half, b.block_x + half, b.block_y + half) for b in blocks]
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

    ax.set_title(title or f"{target.project} -- Target {target.target_id} alluvial resource (indicative)")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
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
        _load_layer_gdf(layer, layers_dir, target_epsg).plot(ax=ax, **_PURPOSE_STYLE["contour"])
    for layer in block_layers:
        gdf = _load_layer_gdf(layer, layers_dir, target_epsg)
        label = f"{block_id}: {estimate.average_grade_g_m3:.3f} g/m³" if estimate else block_id
        gdf.plot(ax=ax, facecolor="#fdd49e", edgecolor="black", linewidth=1.0, alpha=0.6, label=label)

    member_pits = [repo.get_pit(pid) for pid in block.pit_ids]
    member_pits = [p for p in member_pits if p is not None]
    if member_pits:
        gdf_pits = gpd.GeoDataFrame(
            {"pit_id": [p.pit_id for p in member_pits]},
            geometry=[Point(p.easting, p.northing) for p in member_pits],
            crs=f"EPSG:{target_epsg}",
        )
        gdf_pits.plot(ax=ax, color="black", markersize=25, zorder=10, label="Member pits")

    ax.set_title(title or f"{project} -- Block {block_id} resource map")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    _draw_scale_bar(ax)
    _draw_north_arrow(ax)

    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
