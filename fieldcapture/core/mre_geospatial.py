"""
Module 4B -- geospatially-constrained alluvial MRE orchestration layer.

Desktop-only: the boundary-polygon point-in-polygon filtering and block-
grid generation steps need geopandas/shapely (same reasoning as
core/gis.py and core/mapping.py). The pure estimation math this module
calls into (core/geostatistics.py) is not itself platform-locked -- see
that module's own docstring.

Ties together, per the user's explicit geospatially-constrained MRE
request:

  1. the uploaded target boundary polygon -- an existing Module 6
     `gis_layers` row, purpose='block' (reusing that catalogue rather
     than building a second, near-duplicate upload mechanism, per
     db/schema.sql's own comment on `mre_targets`).
  2. point-in-polygon filtering of the target's own PROJECT's pits only
     -- "the estimation simulation should be only bounded to the
     project alluvial block target boundary shapefile(s)".
  3. the "enriched pit interval haloes": every logged interval of a
     qualifying pit that falls ENTIRELY within that pit's OWN Module-3
     significant intercept range becomes its own 3D sample point,
     never collapsed to one point per pit. An interval outside every
     one of its own pit's intercepts is overburden (above) or waste
     (below) and is never sampled -- the user's explicit depth
     constraint, satisfied by construction since that is exactly what
     Module 3 (core/intercepts.py) already computes per pit.
  4. a genetic-algorithm-fitted variogram (core/geostatistics.py) from
     those samples.
  5. a 20 m x 20 m block grid, generated only inside the boundary
     polygon.
  6. ordinary kriging of each block (25 m max search radius).
  7. the user's explicit dilution (8-12%) and specific-gravity
     (1.2-1.5 t/m3) conventions, applied per block with metal content
     conserved under dilution (diluted volume x diluted grade == raw
     volume x raw grade -- dilution redistributes grade over more
     apparent mass, it does not invent or destroy gold).
  8. an INDICATIVE JORC-style Measured/Indicated/Inferred classification
     per block, from sample density and kriging variance -- see
     `classify_block`'s own docstring on why this can never be more
     than indicative.

Honesty note on anisotropy: core/geostatistics.py's `fit_variogram_ga`
fits an ISOTROPIC model only (its own docstring says directional
anisotropy fitting needs directional experimental-variogram bins this
module does not build). Every target stored by this module therefore
carries `anisotropy_ratio=1.0, azimuth_deg=0.0` -- a real, documented
simplification, not a silently invented anisotropy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from core.computations import compute_interval
from core.gis import GisError
from core.models import GisLayer, MreTargetBlock, PitHeader

if TYPE_CHECKING:
    # core.geostatistics itself eagerly `import numpy as np` (a real,
    # substantial dependency there, used throughout its own kriging
    # math) -- NOT in requirements-android.txt, confirmed by a real
    # crash: with this import at module level, merely IMPORTING
    # webapp.app (which imports this module, even just for its pure-
    # Python dilution/specific-gravity validators) crashed the whole
    # Android app at launch with "ModuleNotFoundError: No module named
    # 'numpy'", before a single request was ever served. Deferred to
    # inside `samples_from_pits`/`estimate_target` below -- the only
    # two functions that actually touch these names at runtime -- the
    # same lazy-import pattern core/gis.py and core/mapping.py already
    # use for geopandas/rasterio/shapely, for exactly this reason. Only
    # imported here, under TYPE_CHECKING, for type hints -- never
    # executed (this module's own `from __future__ import annotations`
    # keeps every annotation a plain string at runtime regardless).
    from core.geostatistics import GAFitConfig, Sample3D, VariogramModel

# The user's own explicit ranges, both validated at target creation and
# relied upon (never re-checked) here.
DILUTION_PCT_RANGE: tuple[float, float] = (8.0, 12.0)
SPECIFIC_GRAVITY_RANGE: tuple[float, float] = (1.2, 1.5)

BLOCK_SIZE_M = 20.0  # "titling 20m X 20m square block building system"
MAX_SEARCH_RADIUS_M = 25.0  # "maximum radial distance for estimation ... should be maximum 25 meters"

# The correct gram-per-troy-ounce constant -- core/mre.py's own
# corrected value (see docs/DATA_ISSUES.md), reused verbatim rather
# than re-declared with a risk of drifting from it.
GRAMS_PER_TROY_OZ = 31.1034768


def validate_dilution_pct(value: float) -> None:
    lo, hi = DILUTION_PCT_RANGE
    if not (lo <= value <= hi):
        raise ValueError(
            f"dilution must be {lo:g}-{hi:g}% (the specified bulk-sampling/pitting intermix range), got {value:g}%"
        )


def validate_specific_gravity(value: float) -> None:
    lo, hi = SPECIFIC_GRAVITY_RANGE
    if not (lo <= value <= hi):
        raise ValueError(
            f"specific gravity must be {lo:g}-{hi:g} t/m3 (auriferous gravel), got {value:g} t/m3"
        )


def _boundary_geometry(boundary_layer: GisLayer, layers_dir, target_epsg: int):
    import geopandas as gpd

    gdf = gpd.read_file(layers_dir / boundary_layer.file_path)
    if gdf.crs is None:
        raise GisError(f"boundary layer {boundary_layer.display_name!r} has no CRS")
    gdf = gdf.to_crs(epsg=target_epsg)
    return gdf.union_all() if hasattr(gdf, "union_all") else gdf.unary_union


def pits_in_boundary(repo, project: str, boundary_layer: GisLayer, layers_dir) -> list[PitHeader]:
    """Point-in-polygon filter, scoped to this target's own project
    only. The boundary polygon is reprojected into the project's own
    survey CRS (core/gis.py's own rule: never guessed) so the pits' raw
    easting/northing can be tested against it directly, with no
    reprojection of the pit coordinates themselves."""
    from shapely.geometry import Point

    target_epsg = repo.get_project_epsg_code(project)
    if target_epsg is None:
        raise GisError(f"project {project!r} has no epsg_code set -- cannot test its pits against a boundary polygon")

    boundary = _boundary_geometry(boundary_layer, layers_dir, target_epsg)
    pits = [p for p in repo.list_pits() if p.project == project]
    return [p for p in pits if boundary.contains(Point(p.easting, p.northing))]


def samples_from_pits(repo, pits: list[PitHeader]) -> list[Sample3D]:
    """Builds the 'enriched pit interval haloes'. For each qualifying
    pit: every logged interval whose own [from_m, to_m] falls entirely
    within one of THAT PIT's OWN Module-3 significant intercepts
    becomes its own 3D sample, draped at (easting, northing, RL - mid-
    depth) with its own row-level grade (the same `washed_sect_grade_
    g_m3` convention Module 3 itself uses for row grade, kept
    consistent with it)."""
    from core.geostatistics import Sample3D

    samples: list[Sample3D] = []
    for pit in pits:
        intercepts = repo.get_intercepts(pit.pit_id)
        if not intercepts:
            continue
        for iv in repo.get_intervals(pit.pit_id):
            computed = compute_interval(iv)
            if computed.washed_sect_grade_g_m3 is None:
                continue
            in_any_intercept = any(ic.from_m <= iv.from_m and iv.to_m <= ic.to_m for ic in intercepts)
            if not in_any_intercept:
                continue
            mid_depth = (iv.from_m + iv.to_m) / 2.0
            samples.append(
                Sample3D(
                    pit_id=pit.pit_id, x=pit.easting, y=pit.northing, z=pit.rl - mid_depth,
                    grade_g_m3=computed.washed_sect_grade_g_m3, thickness_m=computed.thickness_m,
                )
            )
    return samples


def pit_intercept_thicknesses(repo, pits: list[PitHeader]) -> list[tuple[float, float, float]]:
    """(easting, northing, total significant-intercept thickness) per
    qualifying pit -- feeds a block's own IDW-averaged thickness
    (db/schema.sql's own comment on `mre_target_blocks.thickness_m`).
    Deliberately separate from `samples_from_pits`'s per-INTERVAL
    samples: a pit's total intercept thickness is the sum across its
    own composited intercepts, not any one interval's thickness."""
    out: list[tuple[float, float, float]] = []
    for pit in pits:
        intercepts = repo.get_intercepts(pit.pit_id)
        total = sum(ic.total_thickness_m for ic in intercepts)
        if total > 0:
            out.append((pit.easting, pit.northing, total))
    return out


def _idw_thickness(thickness_points: list[tuple[float, float, float]], x: float, y: float, max_radius_m: float, power: float = 2.0) -> float | None:
    weighted, weight_sum = 0.0, 0.0
    for px, py, thickness in thickness_points:
        d = math.hypot(px - x, py - y)
        if d > max_radius_m:
            continue
        w = 1e12 if d <= 1e-6 else 1.0 / (d ** power)
        weighted += w * thickness
        weight_sum += w
    return weighted / weight_sum if weight_sum > 0 else None


def generate_block_grid(boundary_layer: GisLayer, layers_dir, target_epsg: int, block_size_m: float = BLOCK_SIZE_M) -> list[tuple[float, float]]:
    """20m x 20m block centres, on a fixed grid anchored at the
    boundary polygon's own bounding-box origin, kept only where the
    block CENTRE itself falls inside the polygon -- the estimation
    stays bounded to the uploaded target boundary, never beyond it."""
    from shapely.geometry import Point

    boundary = _boundary_geometry(boundary_layer, layers_dir, target_epsg)
    minx, miny, maxx, maxy = boundary.bounds
    centers: list[tuple[float, float]] = []
    x = minx + block_size_m / 2
    while x <= maxx:
        y = miny + block_size_m / 2
        while y <= maxy:
            if boundary.contains(Point(x, y)):
                centers.append((x, y))
            y += block_size_m
        x += block_size_m
    return centers


@dataclass(frozen=True)
class ClassificationThresholds:
    """INDICATIVE JORC-style thresholds only -- the JORC Code itself
    requires sign-off by a qualified human Competent Person; nothing
    this module (or this app) produces is a JORC-compliant
    classification on its own (see docs/MODULE_4B_GEOSPATIAL_MRE.md).
    Named, documented constants -- not buried literals -- built from
    the two factors the request itself names as what drives alluvial
    resource-classification confidence: point-cloud density (sample
    count used) and estimation confidence (kriging variance relative
    to the fitted model's own sill)."""

    measured_min_samples: int = 8
    measured_max_variance_ratio: float = 0.3
    indicated_min_samples: int = 4
    indicated_max_variance_ratio: float = 0.6


def classify_block(n_samples_used: int, kriging_variance: float, sill: float, thresholds: ClassificationThresholds | None = None) -> str:
    t = thresholds or ClassificationThresholds()
    ratio = (kriging_variance / sill) if sill > 0 else 1.0
    if n_samples_used >= t.measured_min_samples and ratio <= t.measured_max_variance_ratio:
        return "Measured"
    if n_samples_used >= t.indicated_min_samples and ratio <= t.indicated_max_variance_ratio:
        return "Indicated"
    return "Inferred"


@dataclass(frozen=True)
class TargetEstimationResult:
    variogram: VariogramModel
    blocks: list[MreTargetBlock]
    n_samples: int
    n_pits: int


def estimate_target(
    repo, target, boundary_layer: GisLayer, layers_dir, ga_config: GAFitConfig | None = None
) -> TargetEstimationResult:
    """Runs the full geospatially-constrained estimation for one
    target: point-in-polygon pit filtering -> enriched interval samples
    -> GA variogram fit -> 20x20 m block grid -> ordinary kriging ->
    dilution/specific-gravity -> indicative classification. Raises
    GisError (never silently returns an empty/fabricated result) if
    there is not enough real data to estimate from."""
    from core.geostatistics import experimental_variogram, fit_variogram_ga, ordinary_krige_point

    pits = pits_in_boundary(repo, target.project, boundary_layer, layers_dir)
    samples = samples_from_pits(repo, pits)
    if len(samples) < 2:
        raise GisError(
            f"target {target.target_id!r}: only {len(samples)} enriched interval sample(s) fall inside its boundary "
            "polygon and within their own pit's significant intercept -- at least 2 are needed to fit a variogram "
            "and krige a block model"
        )

    bins = experimental_variogram(samples, max_lag_m=MAX_SEARCH_RADIUS_M, n_bins=10)
    if not bins:
        raise GisError(
            f"target {target.target_id!r}: no sample pairs fall within the {MAX_SEARCH_RADIUS_M:g} m search radius "
            "-- too sparse to fit a variogram for this target"
        )
    variogram = fit_variogram_ga(bins, max_range_m=MAX_SEARCH_RADIUS_M, config=ga_config)

    target_epsg = repo.get_project_epsg_code(target.project)
    centers = generate_block_grid(boundary_layer, layers_dir, target_epsg)
    thickness_points = pit_intercept_thicknesses(repo, pits)

    dilution_fraction = target.dilution_pct / 100.0
    blocks: list[MreTargetBlock] = []
    for bx, by in centers:
        kriged = ordinary_krige_point(samples, bx, by, 0.0, variogram, max_radius_m=MAX_SEARCH_RADIUS_M, min_samples=2)
        if kriged is None:
            continue
        thickness_m = _idw_thickness(thickness_points, bx, by, MAX_SEARCH_RADIUS_M)
        if thickness_m is None or thickness_m <= 0:
            continue

        raw_volume_m3 = BLOCK_SIZE_M * BLOCK_SIZE_M * thickness_m
        # Dilution: grade is reduced and apparent (diluted) volume/mass
        # is increased by the same factor, so total metal content is
        # conserved -- raw_volume * raw_grade == diluted_volume *
        # diluted_grade -- rather than inventing or losing gold.
        diluted_grade_g_m3 = kriged.estimate_g_m3 / (1.0 + dilution_fraction)
        diluted_volume_m3 = raw_volume_m3 * (1.0 + dilution_fraction)
        tonnage_t = diluted_volume_m3 * target.specific_gravity
        resource_oz = (diluted_volume_m3 * diluted_grade_g_m3) / GRAMS_PER_TROY_OZ

        classification = classify_block(kriged.n_samples_used, kriged.variance, variogram.sill)
        blocks.append(
            MreTargetBlock(
                target_id=target.target_id, block_x=bx, block_y=by,
                grade_g_m3=kriged.estimate_g_m3, diluted_grade_g_m3=diluted_grade_g_m3,
                kriging_variance=kriged.variance, n_samples_used=kriged.n_samples_used,
                thickness_m=thickness_m, volume_m3=diluted_volume_m3, tonnage_t=tonnage_t,
                resource_oz=resource_oz, classification=classification,
            )
        )

    return TargetEstimationResult(variogram=variogram, blocks=blocks, n_samples=len(samples), n_pits=len(pits))
