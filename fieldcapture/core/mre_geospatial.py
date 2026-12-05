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
     (1.2-1.5 t/m³) conventions, applied per block with metal content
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
from core.metal_equivalent import MetalEquivalentFactor, compute_au_eq_grade
from core.models import GisLayer, MreTargetBlock, MreTargetShell, PitHeader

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
    from core.geomodel_3d import OreZoneWireframe
    from shapely.geometry.base import BaseGeometry

# The user's own explicit ranges, both validated at target creation and
# relied upon (never re-checked) here.
DILUTION_PCT_RANGE: tuple[float, float] = (8.0, 12.0)
SPECIFIC_GRAVITY_RANGE: tuple[float, float] = (1.2, 1.5)

BLOCK_SIZE_M = 20.0  # "titling 20m X 20m square block building system" -- the default, now editable per target
MAX_SEARCH_RADIUS_M = 25.0  # "maximum radial distance for estimation ... should be maximum 25 meters" -- default, editable

VARIOGRAM_MODEL_CHOICES: tuple[str, ...] = ("spherical", "exponential", "gaussian")
# Sane bounds on the GA's own tunables -- wide enough for a real fit,
# narrow enough that a typo (e.g. an extra zero) can't make a single
# estimation run hang for minutes on a field laptop.
BLOCK_SIZE_M_RANGE: tuple[float, float] = (5.0, 100.0)
MAX_SEARCH_RADIUS_M_RANGE: tuple[float, float] = (5.0, 200.0)
GA_POPULATION_SIZE_RANGE: tuple[int, int] = (10, 500)
GA_GENERATIONS_RANGE: tuple[int, int] = (10, 500)

# Item 6 of the gempy-based 3D drillhole overhaul: sub-blocking. Real
# implicit-modelling-driven sub-celling (Leapfrog/Datamine's own real
# feature, under those names) refines a block model's own fixed grid
# wherever the modelled geological surface has enough real LOCAL
# RELIEF under one parent block that a single flat 20x20m block would
# poorly represent the real 3D shape of the unconformity there -- e.g.
# a channel margin or a locally incised bedrock low. `SUB_BLOCK_SIZE_M`
# must evenly divide `BLOCK_SIZE_M` (checked at import time below) so
# every parent block's own footprint is covered exactly by a whole
# number of sub-blocks, with no gap and no overlap.
SUB_BLOCK_SIZE_M = 5.0
assert BLOCK_SIZE_M % SUB_BLOCK_SIZE_M == 0, "SUB_BLOCK_SIZE_M must evenly divide BLOCK_SIZE_M"
# A real, named threshold: the gempy top-of-ore wireframe's own z-range
# across one parent block's footprint must exceed this many metres
# before that block is judged "straddled" by real relief worth sub-
# blocking for -- a round number clearly smaller than this project's
# own real ore-zone thicknesses (typically several metres, see
# core/mre_geospatial.py's own compositing/intercept logic), so routine
# kriging noise in a near-flat wireframe never triggers sub-blocking.
SUB_BLOCK_RELIEF_THRESHOLD_M = 1.0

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
            f"specific gravity must be {lo:g}-{hi:g} t/m³ (auriferous gravel), got {value:g} t/m³"
        )


def validate_variogram_model_choice(value: str) -> None:
    if value not in VARIOGRAM_MODEL_CHOICES:
        raise ValueError(f"variogram model must be one of {VARIOGRAM_MODEL_CHOICES}, got {value!r}")


def validate_block_size_m(value: float) -> None:
    lo, hi = BLOCK_SIZE_M_RANGE
    if not (lo <= value <= hi):
        raise ValueError(f"block size must be {lo:g}-{hi:g} m, got {value:g} m")


def validate_max_search_radius_m(value: float) -> None:
    lo, hi = MAX_SEARCH_RADIUS_M_RANGE
    if not (lo <= value <= hi):
        raise ValueError(f"max search radius must be {lo:g}-{hi:g} m, got {value:g} m")


def validate_ga_config(population_size: int, generations: int) -> None:
    pop_lo, pop_hi = GA_POPULATION_SIZE_RANGE
    gen_lo, gen_hi = GA_GENERATIONS_RANGE
    if not (pop_lo <= population_size <= pop_hi):
        raise ValueError(f"GA population size must be {pop_lo}-{pop_hi}, got {population_size}")
    if not (gen_lo <= generations <= gen_hi):
        raise ValueError(f"GA generations must be {gen_lo}-{gen_hi}, got {generations}")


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


# The industry-standard down-hole compositing length applied within
# each pit's own significant intercept ("the mineralised halo") before
# intervals become kriging samples -- a named, documented, overridable
# default (matching this codebase's own convention, e.g.
# `AU_WEIGHT_PLACEHOLDER_G` in core/bulk_import.py), not a buried
# literal. Compositing happens ONLY here, at the point raw logged
# intervals become 3D grade samples -- Module 3's own significant-
# intercept computation (core/intercepts.py) is upstream of this and is
# never touched by it.
COMPOSITE_LENGTH_M = 1.0


@dataclass(frozen=True)
class _RawGradeInterval:
    from_m: float
    to_m: float
    grade_g_m3: float


def _composite_run(run: list[_RawGradeInterval], composite_length_m: float) -> list[_RawGradeInterval]:
    """Length-weighted compositing of one CONTIGUOUS run of raw,
    already depth-qualified intervals (one pit's own single
    significant intercept -- never merged across a gap into a
    different intercept) into fixed-length composites, the standard
    formula `sum(grade_i * length_i) / sum(length_i)` over the raw
    intervals making up each composite.

    Hand-verified example (see `tests/test_mre_geospatial.py`): three
    0.5 m intervals of grade 0.10, 0.20, 0.30 g/m3 composited at a 1.0m
    length -- the first two (0.5+0.5=1.0m, hitting the target length
    exactly) combine to (0.10*0.5 + 0.20*0.5) / 1.0 = 0.15 g/m3; the
    third (0.5m, the run's own leftover) stands alone at 0.30 g/m3."""
    if not run:
        return []
    composites: list[_RawGradeInterval] = []
    bucket: list[_RawGradeInterval] = []
    bucket_start = run[0].from_m
    for iv in run:
        bucket.append(iv)
        if (iv.to_m - bucket_start) >= composite_length_m - 1e-9:
            composites.append(_combine_bucket(bucket, bucket_start, iv.to_m))
            bucket = []
            bucket_start = iv.to_m
    if bucket:
        composites.append(_combine_bucket(bucket, bucket_start, bucket[-1].to_m))
    return composites


def _combine_bucket(bucket: list[_RawGradeInterval], from_m: float, to_m: float) -> _RawGradeInterval:
    total_length = sum(iv.to_m - iv.from_m for iv in bucket)
    if total_length <= 0:
        grade = bucket[-1].grade_g_m3
    else:
        grade = sum(iv.grade_g_m3 * (iv.to_m - iv.from_m) for iv in bucket) / total_length
    return _RawGradeInterval(from_m=from_m, to_m=to_m, grade_g_m3=grade)


def samples_from_pits(repo, pits: list[PitHeader], composite_length_m: float = COMPOSITE_LENGTH_M) -> list[Sample3D]:
    """Builds the 'enriched pit interval haloes'. For each qualifying
    pit: every logged interval whose own [from_m, to_m] falls entirely
    within one of THAT PIT's OWN Module-3 significant intercepts (the
    "mineralised halo") is gathered, grouped by WHICH intercept it
    belongs to (an intercept's own run of qualifying intervals is
    never merged with a different, disjoint intercept's own run), and
    length-weighted COMPOSITED to `composite_length_m` -- the real,
    industry-standard gold-assay compositing step (see
    `_composite_run`) -- before becoming a 3D kriging sample. Each
    composite is draped at its own real 3D position along the pit's
    own desurveyed trace (`core/drillhole_desurvey.py` -- an exact
    no-op for the vertical case every real pit on file today actually
    is), not assumed vertical."""
    from core.drillhole_desurvey import Point3D, position_along_straight_hole
    from core.geostatistics import Sample3D

    samples: list[Sample3D] = []
    for pit in pits:
        intercepts = repo.get_intercepts(pit.pit_id)
        if not intercepts:
            continue
        collar = Point3D(easting=pit.easting, northing=pit.northing, rl=pit.rl)

        for ic in intercepts:
            run: list[_RawGradeInterval] = []
            for iv in repo.get_intervals(pit.pit_id):
                if not (ic.from_m <= iv.from_m and iv.to_m <= ic.to_m):
                    continue
                computed = compute_interval(iv)
                if computed.washed_sect_grade_g_m3 is None:
                    continue
                run.append(_RawGradeInterval(from_m=iv.from_m, to_m=iv.to_m, grade_g_m3=computed.washed_sect_grade_g_m3))
            run.sort(key=lambda r: r.from_m)

            for composite in _composite_run(run, composite_length_m):
                mid_depth = (composite.from_m + composite.to_m) / 2.0
                pos = position_along_straight_hole(collar, pit.dip_deg, pit.azimuth_deg, mid_depth)
                samples.append(
                    Sample3D(
                        pit_id=pit.pit_id, x=pos.easting, y=pos.northing, z=pos.rl,
                        grade_g_m3=composite.grade_g_m3, thickness_m=composite.to_m - composite.from_m,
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


def pit_intercept_secondary_grades(repo, pits: list[PitHeader], analyte: str) -> list[tuple[float, float, float]]:
    """(easting, northing, length-weighted secondary-analyte grade) per
    qualifying pit -- the Feature 1 counterpart to
    `pit_intercept_thicknesses` above, feeding a block's own IDW-
    averaged secondary grade (see `estimate_target`'s own docstring on
    why this is a documented simplification, not an independent
    kriging run per analyte). A pit with no logged value for this
    analyte in any of its own significant intercepts contributes no
    point at all, rather than a fabricated zero."""
    out: list[tuple[float, float, float]] = []
    for pit in pits:
        intercepts = repo.get_intercepts(pit.pit_id)
        secondary = repo.get_secondary_intercepts(pit.pit_id).get(analyte, [])
        pairs: list[tuple[float, float]] = []
        for i, ic in enumerate(intercepts):
            grade = secondary[i] if i < len(secondary) else None
            if grade is None:
                continue
            pairs.append((ic.total_thickness_m, grade))
        total_len = sum(l for l, _ in pairs)
        if pairs and total_len:
            out.append((pit.easting, pit.northing, sum(l * g for l, g in pairs) / total_len))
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


def pit_collar_points(pits: list[PitHeader]) -> list[tuple[float, float, float]]:
    """Each qualifying pit's own real (easting, northing, RL) collar
    position -- the honest fallback source for a block's own top RL
    (`MreTargetBlock.block_top_rl`, see `estimate_target`'s own
    docstring) whenever no gempy wireframe covers that block's own
    footprint. Every real pit on file already has a real logged RL
    (`PitHeader.rl`), so this never needs to guess one."""
    return [(p.easting, p.northing, p.rl) for p in pits]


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


def _top_ore_relief_m(wireframe: OreZoneWireframe, bx: float, by: float, half: float) -> float | None:
    """The gempy top-of-ore wireframe's own real z-range (max - min)
    across one block's own footprint (`bx`/`by` +/- `half`), from
    whichever of the wireframe's own real vertices fall inside it --
    `None` if too few of the wireframe's own vertices land in this
    footprint to judge real relief from (never guessed)."""
    zs = [v[2] for v in wireframe.top_ore_vertices if (bx - half) <= v[0] <= (bx + half) and (by - half) <= v[1] <= (by + half)]
    if len(zs) < 3:
        return None
    return max(zs) - min(zs)


def _expand_block_centers_with_subblocking(
    centers: list[tuple[float, float]],
    wireframe: OreZoneWireframe | None,
    block_size_m: float = BLOCK_SIZE_M,
    sub_block_size_m: float = SUB_BLOCK_SIZE_M,
    relief_threshold_m: float = SUB_BLOCK_RELIEF_THRESHOLD_M,
) -> list[tuple[float, float, float]]:
    """Each parent block centre becomes one `(x, y, block_size_m)`
    triple -- UNLESS a real gempy wireframe is available and that
    parent block's own footprint shows real top-of-ore relief past
    `relief_threshold_m` (see `_top_ore_relief_m`), in which case it is
    replaced by an `n x n` grid of `(x, y, sub_block_size_m)` triples
    covering the exact same footprint, `n = block_size_m /
    sub_block_size_m`. With `wireframe=None` (gempy unavailable, or not
    enough real data to fit one -- see `core/geomodel_3d.py`), this is
    a pure no-op: every block stays its plain `block_size_m`, exactly
    today's existing behaviour, by construction rather than by a
    separate code path that could silently drift from it."""
    half = block_size_m / 2.0
    n_per_axis = int(round(block_size_m / sub_block_size_m))
    out: list[tuple[float, float, float]] = []
    for bx, by in centers:
        relief = _top_ore_relief_m(wireframe, bx, by, half) if wireframe is not None else None
        if relief is None or relief <= relief_threshold_m:
            out.append((bx, by, block_size_m))
            continue
        origin_x, origin_y = bx - half, by - half
        for ix in range(n_per_axis):
            for iy in range(n_per_axis):
                sx = origin_x + sub_block_size_m * (ix + 0.5)
                sy = origin_y + sub_block_size_m * (iy + 0.5)
                out.append((sx, sy, sub_block_size_m))
    return out


@dataclass(frozen=True)
class TargetEstimationResult:
    variogram: VariogramModel
    blocks: list[MreTargetBlock]
    n_samples: int
    n_pits: int


def estimate_target(
    repo, target, boundary_layer: GisLayer, layers_dir,
    model_name: str | None = None,
    block_size_m: float | None = None,
    max_radius_m: float | None = None,
    ga_config: GAFitConfig | None = None,
    secondary_analytes: list[str] | None = None,
    factors: list[MetalEquivalentFactor] | None = None,
) -> TargetEstimationResult:
    """Runs the full geospatially-constrained estimation for one
    target: point-in-polygon pit filtering -> enriched interval samples
    -> GA variogram fit -> block grid -> ordinary kriging ->
    dilution/specific-gravity -> indicative classification. Raises
    GisError (never silently returns an empty/fabricated result) if
    there is not enough real data to estimate from.

    `model_name`/`block_size_m`/`max_radius_m`/`ga_config` default to
    the TARGET's OWN stored input settings (`variogram_model_choice`,
    `block_size_m`, `max_search_radius_m`, `ga_population_size`/
    `ga_generations`) -- the geologist's own editable parameters, per
    the user's explicit request to edit these before each build -- so a
    caller that passes nothing gets exactly what the target's own
    "Edit parameters" form last set (or the documented defaults, for a
    target created before this was editable).

    Each block also gets a real `block_top_rl` (see `MreTargetBlock`'s
    own docstring), for the real 3D block-model "buildup" view
    (`core.geomodel_3d.build_block_model_figure`): sampled from the
    real gempy top-of-ore wireframe (`core.geomodel_3d.
    sample_wireframe_top_rl`) wherever that wireframe's own real
    triangulated surface covers this block's footprint; otherwise
    falling back to this block's own nearby pit COLLARS' real logged
    RL (ground level), inverse-distance weighted the same way
    `thickness_m` already is, just below. That fallback is a real,
    named simplification, not a silent one: it places a
    wireframe-uncovered block at real ground level rather than
    attempting to also guess how much overburden sits above its ore
    there, since this project's own field logs show that overburden
    depth varies pit to pit too much for one assumed figure to be
    honest, whereas a pit's own collar RL is never invented. A block
    with neither a wireframe sample nor any pit collar within
    `max_radius_m` gets no honest elevation at all and is skipped, the
    same as a block with no kriging estimate or no IDW thickness just
    below.

    `secondary_analytes`/`factors` (Feature 1, additive/optional): each
    named analyte's secondary grade is distance-weighted (IDW, same
    `max_radius_m`/power as the thickness/collar-RL IDW just above)
    from the SAME samples used for Au's own kriging here -- not
    independently kriged per analyte, a real, documented simplification
    (an independent GA-fit + kriging run per analyte would multiply
    this already-slow estimation's runtime and failure modes). With
    neither supplied (every existing call site), every block's own
    `secondary_grades_g_m3` is `{}` and `au_eq_grade_g_m3` is `None`,
    exactly as before these fields existed."""
    from core.geostatistics import GAFitConfig, experimental_variogram, fit_variogram_ga, ordinary_krige_point

    model_name = model_name or target.variogram_model_choice
    block_size_m = block_size_m or target.block_size_m
    max_radius_m = max_radius_m or target.max_search_radius_m
    if ga_config is None:
        ga_config = GAFitConfig(population_size=target.ga_population_size, generations=target.ga_generations)

    pits = pits_in_boundary(repo, target.project, boundary_layer, layers_dir)
    samples = samples_from_pits(repo, pits)
    if len(samples) < 2:
        raise GisError(
            f"target {target.target_id!r}: only {len(samples)} enriched interval sample(s) fall inside its boundary "
            "polygon and within their own pit's significant intercept -- at least 2 are needed to fit a variogram "
            "and krige a block model"
        )

    bins = experimental_variogram(samples, max_lag_m=max_radius_m, n_bins=10)
    if not bins:
        raise GisError(
            f"target {target.target_id!r}: no sample pairs fall within the {max_radius_m:g} m search radius "
            "-- too sparse to fit a variogram for this target"
        )
    variogram = fit_variogram_ga(bins, max_range_m=max_radius_m, model_name=model_name, config=ga_config)

    target_epsg = repo.get_project_epsg_code(target.project)
    centers = generate_block_grid(boundary_layer, layers_dir, target_epsg, block_size_m=block_size_m)
    thickness_points = pit_intercept_thicknesses(repo, pits)

    # Item 6 of the gempy-based 3D drillhole overhaul: sub-blocking.
    # Gracefully falls back to today's plain uniform-block behaviour
    # whenever gempy itself is unavailable (Android, or a Desktop
    # packaging gap) or there is not yet enough real pit data to fit a
    # wireframe from (see core/geomodel_3d.py's own `None`-returning
    # contract) -- never an error, since the wireframe overlay is an
    # enhancement to this estimate, not a precondition for it.
    wireframe = None
    sample_wireframe_top_rl = None
    try:
        from core.geomodel_3d import build_ore_zone_wireframe, sample_wireframe_top_rl

        wireframe = build_ore_zone_wireframe(repo, [p.pit_id for p in pits])
    except ImportError:
        wireframe = None
        sample_wireframe_top_rl = None
    block_centers = _expand_block_centers_with_subblocking(centers, wireframe)
    collar_points = pit_collar_points(pits)
    secondary_points_by_analyte = {
        analyte: pit_intercept_secondary_grades(repo, pits, analyte) for analyte in (secondary_analytes or [])
    }

    dilution_fraction = target.dilution_pct / 100.0
    blocks: list[MreTargetBlock] = []
    for bx, by, block_size_m in block_centers:
        kriged = ordinary_krige_point(samples, bx, by, 0.0, variogram, max_radius_m=max_radius_m, min_samples=2)
        if kriged is None:
            continue
        thickness_m = _idw_thickness(thickness_points, bx, by, max_radius_m)
        if thickness_m is None or thickness_m <= 0:
            continue

        # block_top_rl: the real gempy wireframe's own top-of-ore
        # surface where it covers this block's footprint, else this
        # block's own nearby pit collars' real RL (see this function's
        # own docstring for why that, specifically, is the honest
        # fallback). `None` (covered by neither) means this block has
        # no honest elevation to render in 3D, so it is skipped here --
        # same treatment as a block with no real kriging estimate or
        # thickness, never a fabricated RL of 0.0 or similar.
        block_top_rl = sample_wireframe_top_rl(wireframe, bx, by) if wireframe is not None else None
        if block_top_rl is None:
            block_top_rl = _idw_thickness(collar_points, bx, by, max_radius_m)
        if block_top_rl is None:
            continue

        raw_volume_m3 = block_size_m * block_size_m * thickness_m
        # Dilution: grade is reduced and apparent (diluted) volume/mass
        # is increased by the same factor, so total metal content is
        # conserved -- raw_volume * raw_grade == diluted_volume *
        # diluted_grade -- rather than inventing or losing gold.
        diluted_grade_g_m3 = kriged.estimate_g_m3 / (1.0 + dilution_fraction)
        diluted_volume_m3 = raw_volume_m3 * (1.0 + dilution_fraction)
        tonnage_t = diluted_volume_m3 * target.specific_gravity
        resource_oz = (diluted_volume_m3 * diluted_grade_g_m3) / GRAMS_PER_TROY_OZ

        classification = classify_block(kriged.n_samples_used, kriged.variance, variogram.sill)

        secondary_grades_g_m3: dict[str, float] = {}
        for analyte, points in secondary_points_by_analyte.items():
            if not points:
                continue
            grade = _idw_thickness(points, bx, by, max_radius_m)
            if grade is not None:
                secondary_grades_g_m3[analyte] = grade
        au_eq_grade_g_m3 = compute_au_eq_grade(diluted_grade_g_m3, secondary_grades_g_m3, factors or [])

        blocks.append(
            MreTargetBlock(
                target_id=target.target_id, block_x=bx, block_y=by,
                grade_g_m3=kriged.estimate_g_m3, diluted_grade_g_m3=diluted_grade_g_m3,
                kriging_variance=kriged.variance, n_samples_used=kriged.n_samples_used,
                thickness_m=thickness_m, volume_m3=diluted_volume_m3, tonnage_t=tonnage_t,
                resource_oz=resource_oz, classification=classification, block_size_m=block_size_m,
                block_top_rl=block_top_rl,
                secondary_grades_g_m3=secondary_grades_g_m3, au_eq_grade_g_m3=au_eq_grade_g_m3,
            )
        )

    return TargetEstimationResult(variogram=variogram, blocks=blocks, n_samples=len(samples), n_pits=len(pits))


def export_target_blocks_shapefile(repo, target, layers_dir, out_dir) -> "Path":
    """The "2D surface output map ... transformed into downloadable
    ESRI shapefile with all its associated working files" deliverable:
    every one of this target's own stored 20x20m (or whatever
    `target.block_size_m` was at estimation time) blocks becomes one
    real square Polygon feature, with every `MreTargetBlock` field as
    an attribute, in the target's own project CRS (the same CRS the
    kriging itself ran in -- block_x/block_y are already in it, so no
    reprojection). Zipped into one `.zip` containing the real
    `.shp`/`.shx`/`.dbf`/`.prj` set a GIS tool expects, the same way a
    geologist already uploads a boundary polygon to this app. Raises
    GisError if the target has not been estimated yet (never writes an
    empty/fabricated shapefile)."""
    import zipfile
    from pathlib import Path

    import geopandas as gpd
    from shapely.geometry import box

    blocks = repo.get_mre_target_blocks(target.target_id)
    if not blocks:
        raise GisError(f"target {target.target_id!r} has not been estimated yet -- no blocks to export")

    target_epsg = repo.get_project_epsg_code(target.project)
    if target_epsg is None:
        raise GisError(f"project {target.project!r} has no epsg_code set -- cannot export a georeferenced shapefile")

    half = target.block_size_m / 2
    gdf = gpd.GeoDataFrame(
        {
            "target_id": [b.target_id for b in blocks],
            "grade_gm3": [b.grade_g_m3 for b in blocks],
            "dil_grade": [b.diluted_grade_g_m3 for b in blocks],
            "krig_var": [b.kriging_variance for b in blocks],
            "n_samples": [b.n_samples_used for b in blocks],
            "thick_m": [b.thickness_m for b in blocks],
            "volume_m3": [b.volume_m3 for b in blocks],
            "tonnage_t": [b.tonnage_t for b in blocks],
            "resrc_oz": [b.resource_oz for b in blocks],
            "class": [b.classification for b in blocks],
        },
        geometry=[box(b.block_x - half, b.block_y - half, b.block_x + half, b.block_y + half) for b in blocks],
        crs=f"EPSG:{target_epsg}",
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shp_dir = out_dir / f"{target.target_id}_blocks_shp"
    shp_dir.mkdir(exist_ok=True)
    shp_path = shp_dir / f"{target.target_id}_blocks.shp"
    gdf.to_file(shp_path, driver="ESRI Shapefile")

    zip_path = out_dir / f"{target.target_id}_blocks.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in shp_dir.iterdir():
            zf.write(f, f.name)
    return zip_path


@dataclass(frozen=True)
class ShellResult:
    """Feature 2 -- one nested-floor "pit shell": every stored block at
    or above this cutoff's own diluted grade, dissolved into one
    (possibly multi-part) polygon. A LIVE view, computed fresh by
    `build_target_shells` every time -- never stored, so it can never
    go stale relative to the target's current block model."""

    cutoff_g_m3: float
    label: str
    colour_hex: str
    geometry: "BaseGeometry"
    floor_rl: float
    n_blocks: int
    tonnage_t: float
    avg_grade_g_m3: float


def build_target_shells(repo, target, shells_config: list[MreTargetShell]) -> list[ShellResult]:
    """One `ShellResult` per configured cutoff, smallest cutoff (the
    outermost, most inclusive shell) first. For each cutoff, every
    stored `MreTargetBlock` whose own `diluted_grade_g_m3` clears it is
    reconstructed as its own real square (using THAT block's own
    `block_size_m` -- correct even where sub-blocking, see
    `estimate_target`, has given different blocks different sizes) and
    dissolved into one polygon via `unary_union`, the same box
    reconstruction `export_target_blocks_shapefile` already uses.

    `floor_rl` is the DEEPEST qualifying block's own bottom face
    (`block_top_rl - thickness_m`), not an average -- a documented,
    conservative "dig down to at least this depth" number: an average
    could understate how much deeper the real floor goes in its
    deepest corner, which is the one place a "shallower than reality"
    number would actually matter underground.

    A cutoff with zero qualifying blocks is omitted entirely from the
    result -- never a fabricated empty polygon standing in for "no
    material at this grade"."""
    from shapely.geometry import box
    from shapely.ops import unary_union

    blocks = repo.get_mre_target_blocks(target.target_id)
    results: list[ShellResult] = []
    for shell in sorted(shells_config, key=lambda s: s.cutoff_g_m3):
        qualifying = [b for b in blocks if b.diluted_grade_g_m3 >= shell.cutoff_g_m3]
        if not qualifying:
            continue

        half_sizes = [b.block_size_m / 2 for b in qualifying]
        boxes = [
            box(b.block_x - h, b.block_y - h, b.block_x + h, b.block_y + h)
            for b, h in zip(qualifying, half_sizes)
        ]
        geometry = unary_union(boxes)

        floor_rl = min(b.block_top_rl - b.thickness_m for b in qualifying)
        tonnage_t = sum(b.tonnage_t for b in qualifying)
        total_volume_m3 = sum(b.volume_m3 for b in qualifying)
        avg_grade_g_m3 = (
            sum(b.diluted_grade_g_m3 * b.volume_m3 for b in qualifying) / total_volume_m3
            if total_volume_m3
            else qualifying[0].diluted_grade_g_m3
        )
        results.append(
            ShellResult(
                cutoff_g_m3=shell.cutoff_g_m3, label=shell.label, colour_hex=shell.colour_hex,
                geometry=geometry, floor_rl=floor_rl, n_blocks=len(qualifying),
                tonnage_t=tonnage_t, avg_grade_g_m3=avg_grade_g_m3,
            )
        )
    return results


def export_target_shells_shapefile(repo, target, shells: list[ShellResult], layers_dir, out_dir) -> "Path":
    """One polygon feature per shell (already-built `ShellResult`s, so
    this never recomputes them with different inputs than what the
    caller rendered) -- same zip-the-`.shp`-set pattern as
    `export_target_blocks_shapefile`. Raises GisError if `shells` is
    empty (never writes an empty/fabricated shapefile)."""
    import zipfile
    from pathlib import Path

    import geopandas as gpd

    if not shells:
        raise GisError(f"target {target.target_id!r} has no shells to export -- configure at least one cutoff first")

    target_epsg = repo.get_project_epsg_code(target.project)
    if target_epsg is None:
        raise GisError(f"project {target.project!r} has no epsg_code set -- cannot export a georeferenced shapefile")

    gdf = gpd.GeoDataFrame(
        {
            "target_id": [target.target_id for _ in shells],
            "cutoff_gm3": [s.cutoff_g_m3 for s in shells],
            "label": [s.label for s in shells],
            "colour": [s.colour_hex for s in shells],
            "floor_rl": [s.floor_rl for s in shells],
            "n_blocks": [s.n_blocks for s in shells],
            "tonnage_t": [s.tonnage_t for s in shells],
            "avg_grade": [s.avg_grade_g_m3 for s in shells],
        },
        geometry=[s.geometry for s in shells],
        crs=f"EPSG:{target_epsg}",
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shp_dir = out_dir / f"{target.target_id}_shells_shp"
    shp_dir.mkdir(exist_ok=True)
    shp_path = shp_dir / f"{target.target_id}_shells.shp"
    gdf.to_file(shp_path, driver="ESRI Shapefile")

    zip_path = out_dir / f"{target.target_id}_shells.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in shp_dir.iterdir():
            zf.write(f, f.name)
    return zip_path
