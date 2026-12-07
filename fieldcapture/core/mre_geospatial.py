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

# The block model is regular: every block is BLOCK_SIZE_M (or the target's own block_size_m) square in plan and
# EstimationSettings.block_height_m high. There is no sub-blocking (see core/block_model.py).
DEFAULT_BLOCK_HEIGHT_M = 1.0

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


@dataclass(frozen=True)
class TargetEstimationResult:
    variogram: VariogramModel          # summary of the 3D model, stored in mre_targets' variogram columns
    blocks: list[MreTargetBlock]
    n_samples: int
    n_pits: int
    model3d: dict | None = None        # core.variography.Variogram3D.to_dict()
    run_info: dict | None = None       # settings, statistics and validation of this run


def target_composites(repo, target, boundary_layer: GisLayer, layers_dir, flatten: str = "surface"):
    """(pits, Sample3D composites, core.variography.CompositeSet) of a target -- the data the live variography
    page and the estimate both use."""
    from core.variography import composites_from_samples

    pits = pits_in_boundary(repo, target.project, boundary_layer, layers_dir)
    samples = samples_from_pits(repo, pits)
    comps = composites_from_samples(samples, {p.pit_id: p.rl for p in pits}, flatten)
    return pits, samples, comps


def pit_domains(repo, pits: list[PitHeader]):
    """Top and base (vertical depth below collar) of each pit's significant intercepts -- the mineralised domain
    the block model is built in (core/block_model.py)."""
    from core.block_model import PitDomain

    out = []
    for p in pits:
        ics = repo.get_intercepts(p.pit_id)
        if not ics:
            continue
        f = abs(math.sin(math.radians(p.dip_deg))) or 1.0
        out.append(PitDomain(x=p.easting, y=p.northing, collar_rl=p.rl,
                             top_depth=min(ic.from_m for ic in ics) * f, base_depth=max(ic.to_m for ic in ics) * f))
    return out


def _summary_variogram(model) -> VariogramModel:
    from core.geostatistics import VariogramModel

    s = model.main
    return VariogramModel(model=s.type, nugget=model.nugget, sill=model.total_sill, range_m=s.major,
                          anisotropy_ratio=(s.semi / s.major) if s.major else 1.0, azimuth_deg=model.azimuth)


def estimate_target(
    repo, target, boundary_layer: GisLayer, layers_dir,
    model_name: str | None = None,
    block_size_m: float | None = None,
    max_radius_m: float | None = None,
    ga_config: GAFitConfig | None = None,
    secondary_analytes: list[str] | None = None,
    factors: list[MetalEquivalentFactor] | None = None,
    settings=None,
    variogram=None,
    progress=None,
) -> TargetEstimationResult:
    """Builds the target's regular 3D block model: pits inside the boundary -> composites of their significant
    intercepts -> variogram -> mineralised domain -> block ordinary kriging -> dilution, specific gravity and
    indicative classification. No sub-blocking. Raises GisError (never returns a fabricated result) when there
    is not enough data.

    Variogram: `variogram` if given (a core.variography.Variogram3D), else the model saved on the live
    variography page (settings "variogram", unless switched off there), else an automatic fit
    (core.variography.auto_fit) with the target's own model type. `ga_config` is accepted for backward
    compatibility only; the automatic fit is a deterministic least-squares fit.

    Estimation settings (block height, flattening, search and classification): `settings` if given, else those
    saved on the target (settings "estimation"), else core.block_model.EstimationSettings defaults.

    Secondary analytes are inverse-distance weighted from the pits' intercept grades onto each block column (a
    documented simplification: they are not kriged)."""
    from core.block_model import EstimationSettings, build_block_model
    from core.variography import Variogram3D, auto_fit, statistics

    model_name = model_name or target.variogram_model_choice
    block_size_m = block_size_m or target.block_size_m
    max_radius_m = max_radius_m or target.max_search_radius_m
    stored = repo.get_mre_target_settings(target.target_id) if hasattr(repo, "get_mre_target_settings") else {}
    if settings is None:
        settings = EstimationSettings.from_dict(stored.get("estimation"))
    errs = settings.validate()
    if errs:
        raise GisError(f"target {target.target_id!r}: " + "; ".join(errs))

    pits, samples, comps = target_composites(repo, target, boundary_layer, layers_dir, settings.flatten)
    if len(samples) < 2:
        raise GisError(
            f"target {target.target_id!r}: only {len(samples)} enriched interval sample(s) fall inside its boundary "
            "polygon and within their own pit's significant intercept -- at least 2 are needed to fit a variogram "
            "and krige a block model"
        )

    saved_vario = stored.get("variogram") or {}
    fit_info = None
    if variogram is not None:
        model = variogram
    elif saved_vario.get("model") and saved_vario.get("use", True):
        model = Variogram3D.from_dict(saved_vario["model"])
        model.source = "live"
        if model.flatten != settings.flatten:
            raise GisError(
                f"target {target.target_id!r}: the saved variogram was modelled with flattening "
                f"'{model.flatten}' but the estimate is set to '{settings.flatten}' -- re-save the variogram on the "
                "Variography page or change the estimation setting")
    else:
        model, fit_info = auto_fit(comps, kind=model_name, decluster_cell_m=block_size_m)
    errs = model.validate()
    if errs:
        raise GisError(f"target {target.target_id!r}: variogram model: " + "; ".join(errs))

    target_epsg = repo.get_project_epsg_code(target.project)
    columns = generate_block_grid(boundary_layer, layers_dir, target_epsg, block_size_m=block_size_m)
    domains = pit_domains(repo, pits)
    results = build_block_model(comps, model, columns, domains, block_size_m, max_radius_m, settings,
                                progress=progress)
    if not results:
        raise GisError(
            f"target {target.target_id!r}: no block could be estimated -- no block centre of the {block_size_m:g} m "
            f"grid lies within {max_radius_m:g} m of a pit with a significant intercept and inside the mineralised "
            "domain; increase the search radius or check the boundary")

    secondary_points_by_analyte = {
        analyte: pit_intercept_secondary_grades(repo, pits, analyte) for analyte in (secondary_analytes or [])
    }
    dilution_fraction = target.dilution_pct / 100.0
    h = settings.block_height_m
    blocks: list[MreTargetBlock] = []
    for r in results:
        raw_volume_m3 = block_size_m * block_size_m * h
        # Dilution reduces grade and increases volume by the same factor, so contained metal is conserved.
        diluted_grade_g_m3 = r.grade / (1.0 + dilution_fraction)
        diluted_volume_m3 = raw_volume_m3 * (1.0 + dilution_fraction)
        secondary_grades_g_m3: dict[str, float] = {}
        for analyte, points in secondary_points_by_analyte.items():
            if points:
                grade = _idw_thickness(points, r.x, r.y, max_radius_m)
                if grade is not None:
                    secondary_grades_g_m3[analyte] = grade
        blocks.append(MreTargetBlock(
            target_id=target.target_id, block_x=r.x, block_y=r.y,
            grade_g_m3=r.grade, diluted_grade_g_m3=diluted_grade_g_m3,
            kriging_variance=r.variance, n_samples_used=r.n_samples,
            thickness_m=h, volume_m3=diluted_volume_m3, tonnage_t=diluted_volume_m3 * target.specific_gravity,
            resource_oz=(diluted_volume_m3 * diluted_grade_g_m3) / GRAMS_PER_TROY_OZ,
            classification=r.classification, block_size_m=block_size_m, block_top_rl=r.z + h / 2.0,
            secondary_grades_g_m3=secondary_grades_g_m3,
            au_eq_grade_g_m3=compute_au_eq_grade(diluted_grade_g_m3, secondary_grades_g_m3, factors or []),
            depth_m=r.depth, n_holes=r.n_holes, slope_of_regression=r.slope, kriging_efficiency=r.efficiency,
            avg_distance_m=r.avg_distance, estimation_pass=r.estimation_pass,
        ))

    stats = statistics(comps, decluster_cell_m=block_size_m)
    vol = sum(b.volume_m3 for b in blocks)
    block_mean = sum(b.grade_g_m3 * b.volume_m3 for b in blocks) / vol if vol else None
    run_info = dict(
        settings=settings.to_dict(), block_size_m=block_size_m, search_radius_m=max_radius_m,
        variogram=model.to_dict(), variogram_source=model.source,
        n_columns=len(columns), n_domain_pits=len(domains), n_blocks=len(blocks),
        n_pass2=sum(1 for b in blocks if b.estimation_pass == 2),
        composites=dict(n=stats["n"], mean=stats["mean"], variance=stats["variance"],
                        declustered_mean=stats["declustered_mean"], cv=stats["cv"]),
        block_mean_grade=block_mean,
        mean_difference_pct=(100.0 * (block_mean - stats["declustered_mean"]) / stats["declustered_mean"]
                             if block_mean is not None and stats["declustered_mean"] else None),
        auto_fit=bool(fit_info),
    )
    return TargetEstimationResult(variogram=_summary_variogram(model), blocks=blocks, n_samples=len(samples),
                                  n_pits=len(pits), model3d=model.to_dict(), run_info=run_info)


@dataclass(frozen=True)
class BlockColumn:
    """All blocks of one plan position of the regular block model, flattened to 2D: the unit of the plan maps
    and of the shapefile export."""

    x: float
    y: float
    size_m: float
    n_blocks: int
    ore_thickness_m: float
    top_rl: float
    base_rl: float
    top_depth_m: float | None
    grade_g_m3: float              # volume-weighted kriged grade
    diluted_grade_g_m3: float
    accumulation_g_m2: float       # grade x thickness (g/m3 x m)
    tonnage_t: float
    resource_oz: float
    classification: str            # classification holding most of the column's tonnage
    kriging_variance: float        # volume-weighted


def aggregate_columns(blocks: list[MreTargetBlock], cutoff_g_m3: float = 0.0) -> list[BlockColumn]:
    """Sums each plan position's blocks at or above `cutoff_g_m3` (diluted grade) into one column."""
    groups: dict[tuple[float, float], list[MreTargetBlock]] = {}
    for b in blocks:
        if b.diluted_grade_g_m3 >= cutoff_g_m3:
            groups.setdefault((round(b.block_x, 3), round(b.block_y, 3)), []).append(b)
    out = []
    for (x, y), bs in groups.items():
        vol = sum(b.volume_m3 for b in bs) or 1.0
        thick = sum(b.thickness_m for b in bs)
        g = sum(b.grade_g_m3 * b.volume_m3 for b in bs) / vol
        dg = sum(b.diluted_grade_g_m3 * b.volume_m3 for b in bs) / vol
        by_class: dict[str, float] = {}
        for b in bs:
            by_class[b.classification] = by_class.get(b.classification, 0.0) + b.tonnage_t
        depths = [b.depth_m - b.thickness_m / 2 for b in bs if b.depth_m is not None]
        out.append(BlockColumn(
            x=bs[0].block_x, y=bs[0].block_y, size_m=bs[0].block_size_m, n_blocks=len(bs), ore_thickness_m=thick,
            top_rl=max(b.block_top_rl for b in bs), base_rl=min(b.block_top_rl - b.thickness_m for b in bs),
            top_depth_m=min(depths) if depths else None, grade_g_m3=g, diluted_grade_g_m3=dg,
            accumulation_g_m2=g * thick, tonnage_t=sum(b.tonnage_t for b in bs),
            resource_oz=sum(b.resource_oz for b in bs), classification=max(by_class, key=by_class.get),
            kriging_variance=sum(b.kriging_variance * b.volume_m3 for b in bs) / vol))
    return out


def export_target_blocks_shapefile(repo, target, layers_dir, out_dir) -> "Path":
    """The 2D (flattened) block model as an ESRI shapefile, plus the full 3D block model as CSV, zipped.

    The shapefile has one square polygon per block COLUMN (core/mre_geospatial.aggregate_columns) in the
    project CRS, with ore thickness, accumulation, volume-weighted grades, tonnage, ounces, top/base RL and the
    dominant classification as attributes. blocks_3d.csv lists every block (centre X/Y/Z, size, grade, kriging
    variance, slope of regression...) for import into mining software. Raises GisError when the target has no
    block model yet."""
    import csv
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

    cols = aggregate_columns(blocks)
    gdf = gpd.GeoDataFrame(
        {
            "target_id": [target.target_id for _ in cols],
            "n_blocks": [c.n_blocks for c in cols],
            "thick_m": [round(c.ore_thickness_m, 3) for c in cols],
            "top_rl": [round(c.top_rl, 3) for c in cols],
            "base_rl": [round(c.base_rl, 3) for c in cols],
            "grade_gm3": [c.grade_g_m3 for c in cols],
            "dil_grade": [c.diluted_grade_g_m3 for c in cols],
            "accum_gm2": [c.accumulation_g_m2 for c in cols],
            "krig_var": [c.kriging_variance for c in cols],
            "tonnage_t": [c.tonnage_t for c in cols],
            "resrc_oz": [c.resource_oz for c in cols],
            "class": [c.classification for c in cols],
        },
        geometry=[box(c.x - c.size_m / 2, c.y - c.size_m / 2, c.x + c.size_m / 2, c.y + c.size_m / 2) for c in cols],
        crs=f"EPSG:{target_epsg}",
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shp_dir = out_dir / f"{target.target_id}_blocks_shp"
    shp_dir.mkdir(exist_ok=True)
    shp_path = shp_dir / f"{target.target_id}_blocks.shp"
    gdf.to_file(shp_path, driver="ESRI Shapefile")
    csv_path = shp_dir / f"{target.target_id}_blocks_3d.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["XC", "YC", "ZC", "XINC", "YINC", "ZINC", "DEPTH_M", "GRADE_GM3", "DIL_GRADE_GM3", "KRIG_VAR",
                    "N_SAMPLES", "N_PITS", "SLOPE_REG", "KRIG_EFF", "AVG_DIST_M", "PASS", "VOLUME_M3", "TONNES",
                    "OZ", "CLASS"])
        for b in blocks:
            w.writerow([round(b.block_x, 3), round(b.block_y, 3), round(b.block_z_rl, 3), b.block_size_m,
                        b.block_size_m, b.thickness_m, None if b.depth_m is None else round(b.depth_m, 3),
                        round(b.grade_g_m3, 5), round(b.diluted_grade_g_m3, 5), round(b.kriging_variance, 6),
                        b.n_samples_used, b.n_holes, None if b.slope_of_regression is None else round(b.slope_of_regression, 4),
                        None if b.kriging_efficiency is None else round(b.kriging_efficiency, 4),
                        None if b.avg_distance_m is None else round(b.avg_distance_m, 2), b.estimation_pass,
                        round(b.volume_m3, 2), round(b.tonnage_t, 2), round(b.resource_oz, 5), b.classification])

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
    reconstructed as its own real square (its own `block_size_m`) and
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
