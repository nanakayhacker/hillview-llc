"""
Dataclasses shared by every module (`computations`, `validation`,
`pit_summary`, `intercepts`, `mre`). Mirrors the SQLite schema in
`db/schema.sql` field-for-field so the DB layer can pass rows straight into
these without a mapping layer.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Literal

Zone = Literal["OVERBURDEN", "ORE", "CLAY", "SAPROLITE", "SAPROCK"]


@dataclass
class IntervalInput:
    """What the geologist actually enters for one interval. Everything else
    in `IntervalComputed` is derived -- never typed."""

    pit_id: str
    seq: int  # 1-based position within the pit, in depth order
    from_m: float
    to_m: float
    lithology: str
    color: str
    zone: Zone
    description: str | None = None
    headpan_count: int | None = None  # None = not yet washed/counted
    au_weight_g: float | None = None  # None = not yet assayed (distinct from 0.0000 = assayed, nil)
    recovery_remarks: str | None = None  # canonical phrase id from remarks_classifier


@dataclass(frozen=True)
class IntervalComputed:
    """Every derived column, verified against `LOGGING_DATA_PURUNI_29NOV_
    Project.xlsx!PITS DATA`'s real formulas. `None` propagates the same way
    Excel's blank cells did in the source (e.g. no headpan count -> no Box
    Volume -> no Bank Volume -> no Block Au/Grade for that row)."""

    thickness_m: float
    sample_type: str  # = lithology, mirrored, never independently entered
    horizon_m: float  # = thickness_m
    box_volume_m3: float | None
    calc_bank_vol_m3: float | None
    theoretical_bank_vol_m3: float
    block_au_calc_g: float | None
    washed_sect_grade_g_m3: float | None
    section_grade_adj_g_m3: float | None


@dataclass
class PitHeader:
    """The collar/header record -- one row per unique Pit ID. `pit_id` is
    typed verbatim (prefix + the geologist's own numeric suffix, leading
    zeros and all) rather than assembled from a padding rule."""

    pit_id: str
    project: str
    prospect: str
    max_depth_m: float
    planned_intervals: int  # n, positive integer, set once at initialisation
    easting: float
    northing: float
    rl: float
    logger: str
    date: _dt.date  # date the pit was initialised for washing
    landform: str  # fixed enum, see validation.LANDFORM_OPTIONS
    comments: str  # fixed enum, see validation.COMMENTS_OPTIONS
    pit_condition: str | None = None  # flagged gap vs 3D_DATA_FORMAT!COLLAR
    pit_type: str | None = None  # flagged gap vs 3D_DATA_FORMAT!COLLAR
    status: Literal["open", "complete", "locked"] = "open"
    # Survey reading at the collar -- defaults match the real, universal
    # convention every pit on file today actually uses (100% vertical,
    # confirmed directly against every real SURVEY row -- see
    # core/export_excel.py's own docstring), so a pit created without
    # ever setting these keeps today's exact straight-down behaviour.
    # See core/drillhole_desurvey.py for the geometry this feeds.
    dip_deg: float = -90.0
    azimuth_deg: float = 0.0

    @property
    def week(self) -> int:
        return self.date.isocalendar()[1]

    @property
    def year(self) -> int:
        return self.date.year


@dataclass(frozen=True)
class PitAggregates:
    """Pit-level values -- one per pit, never duplicated onto every
    interval row, matching the source workbook's own placement."""

    pit_washed_grade_g_m3: float | None
    pit_block_grade_g_m3: float | None
    bulk_block_grade_g_t: float | None


@dataclass(frozen=True)
class SignificantIntercept:
    """Module 3's output: one composited significant intersection for a
    pit (a pit could in principle yield more than one disjoint intercept,
    hence a list of these per pit rather than a single record)."""

    pit_id: str
    from_m: float
    to_m: float
    total_thickness_m: float
    average_grade_g_m3: float  # volume-weighted, the primary convention

    @property
    def display_text(self) -> str:
        return f"{self.total_thickness_m:.1f} m @ {self.average_grade_g_m3:.2f} g/m³ from {self.from_m:g} m"


@dataclass
class Block:
    """Module 4's manually-curated grouping -- the geologist's own
    placeholder data, never computed."""

    block_id: str
    target_name: str | None
    area_sqm: float  # manual placeholder
    density_t_m3: float  # manual placeholder
    pit_ids: list[str]  # manual placeholder: which pits belong to this block


@dataclass(frozen=True)
class BlockEstimate:
    """Module 4's automatic output for one block -- recomputed every time
    any member pit's significant intercept changes."""

    block_id: str
    average_grade_g_m3: float  # length-weighted over member pits' intercepts
    average_thickness_m: float  # plain average of member pits' intercept lengths
    volume_m3: float
    tonnage_t: float
    resource_oz: float
    recoverable_90pct_oz: float
    # Feature 1 -- multi-grade blocks + metal equivalents. Additive,
    # default-valued: a block with no secondary analytes logged, or a
    # project with no metal-equivalent config, keeps exactly today's
    # single-analyte (Au) behaviour. Keyed by analyte name (e.g. "Ag"),
    # length-weighted over the SAME Au-qualified intercept windows
    # (core/intercepts.py) -- never a second, independently-cut window.
    secondary_grades_g_m3: dict[str, float] = field(default_factory=dict)
    # None when the project has no metal-equivalent factors configured
    # (core/metal_equivalent.py's own "never fabricate" rule) -- never a
    # value that silently equals average_grade_g_m3.
    au_eq_grade_g_m3: float | None = None


GisPurpose = Literal["boundary", "geology", "contour", "streams", "structures", "block", "imagery", "other"]
GisKind = Literal["vector", "raster"]


@dataclass(frozen=True)
class GisLayer:
    """Module 6's catalogue entry for one geologist-uploaded vector or
    raster file -- the file itself is stored as-is on disk (never
    reprojected or rewritten); this is only core/mapping.py's index of
    what's available to drape a map with."""

    id: int | None  # None before insertion, set by Repository.add_gis_layer
    project: str
    purpose: GisPurpose
    kind: GisKind
    file_path: str  # relative to the layers directory
    display_name: str
    epsg_code: int  # read from the file's own CRS metadata at upload time
    geometry_type: str | None  # Point / LineString / Polygon / MultiPoint / ...; None for raster
    uploaded_at: _dt.datetime


@dataclass(frozen=True)
class CountryGeologyLayer:
    """The geological repository module's own catalogue entry: a
    country-level base geology layer (manually uploaded -- see
    db/schema.sql's own comment on why this is never auto-fetched from
    an external archive), scoped to a country rather than any one
    project, so every project any company has in that country can
    overlay its own tenement boundary on the same base layer."""

    id: int | None
    country: str
    kind: GisKind
    file_path: str
    display_name: str
    epsg_code: int
    geometry_type: str | None
    uploaded_at: _dt.datetime


MreClassification = Literal["Measured", "Indicated", "Inferred"]


@dataclass
class MreTarget:
    """Module 4B's own target definition -- a project scoped to one
    uploaded boundary polygon, with the dilution/specific-gravity
    choices the geologist is responsible for picking within the
    validated ranges (core/mre_geospatial.py), and the fitted
    variogram once an estimation run has completed. `variogram_model`
    and friends stay `None` until `estimated_at` is set -- a target
    can exist, referenced and re-run, long before it has a result.

    `variogram_model_choice`/`block_size_m`/`max_search_radius_m`/
    `ga_population_size`/`ga_generations` are the geologist's own INPUT
    settings for the next estimation run -- editable any time before
    (or between) runs via the Geospatial MRE "Edit parameters" form,
    per the user's own explicit request. Kept distinct from
    `variogram_model`/`nugget`/`sill`/`range_m` above, which are the
    fitted OUTPUT of the most recent run and are never hand-edited.
    Defaults match `core/mre_geospatial.py`'s own
    `BLOCK_SIZE_M`/`MAX_SEARCH_RADIUS_M` and `core/geostatistics.py`'s
    own `GAFitConfig` defaults (duplicated here as literals, not
    imported, to avoid a core.models -> core.mre_geospatial import in
    the wrong direction -- core/mre_geospatial.py already imports FROM
    this module)."""

    target_id: str
    project: str
    boundary_layer_id: int
    dilution_pct: float
    specific_gravity: float
    created_at: _dt.datetime
    variogram_model: str | None = None
    nugget: float | None = None
    sill: float | None = None
    range_m: float | None = None
    anisotropy_ratio: float | None = None
    azimuth_deg: float | None = None
    estimated_at: _dt.datetime | None = None
    variogram_model_choice: str = "spherical"
    block_size_m: float = 20.0
    max_search_radius_m: float = 25.0
    ga_population_size: int = 40
    ga_generations: int = 60


@dataclass(frozen=True)
class MreTargetBlock:
    """One 20m x 20m block of a target's own kriged block model -- the
    real, inspectable unit every map/report this module produces is
    built from."""

    target_id: str
    block_x: float
    block_y: float
    grade_g_m3: float
    diluted_grade_g_m3: float
    kriging_variance: float
    n_samples_used: int
    thickness_m: float
    volume_m3: float
    tonnage_t: float
    resource_oz: float
    classification: MreClassification
    block_size_m: float = 20.0  # plan size of every block (no sub-blocking), see core/block_model.py
    # Real vertical reference level (metres) of the block's own TOP face
    # -- see core/mre_geospatial.py's own `estimate_target` docstring for
    # how this is honestly derived (the gempy top-of-ore wireframe where
    # one covers this block's footprint, else the block's own nearby pit
    # collars' real RL by inverse-distance weighting). The block's
    # bottom face is `block_top_rl - thickness_m`, computed at render
    # time rather than stored a second time. Default 0.0 is a migration
    # placeholder only, for rows stored before this field existed (see
    # db/repository.py's `_migrate_existing_tables`) -- never a real
    # elevation; such rows should be re-estimated.
    block_top_rl: float = 0.0
    # Feature 1 -- see BlockEstimate's own fields above for the exact
    # same rule: additive, default-valued, never fabricated. Here the
    # secondary grade is a distance-weighted average over the SAME
    # samples used for this block's own Au kriging run, NOT an
    # independent krige per analyte -- a documented simplification, see
    # core/mre_geospatial.py's own docstring on why.
    secondary_grades_g_m3: dict[str, float] = field(default_factory=dict)
    au_eq_grade_g_m3: float | None = None
    # Regular 3D block model (core/block_model.py): every block is block_size_m x block_size_m in plan and
    # thickness_m high, block_top_rl is the RL of its top face, depth_m the depth of its centre below the ground
    # surface. The kriging-quality fields are None for rows stored by the earlier 2D estimator.
    depth_m: float | None = None
    n_holes: int | None = None
    slope_of_regression: float | None = None
    kriging_efficiency: float | None = None
    avg_distance_m: float | None = None
    estimation_pass: int | None = None

    @property
    def block_z_rl(self) -> float:
        """RL of the block centre."""
        return self.block_top_rl - self.thickness_m / 2.0


@dataclass(frozen=True)
class MreTargetShell:
    """Feature 2 -- the geologist's own config for one nested-floor pit
    shell (a GeoChem-Explorer-inspired "dig down to this grade cutoff"
    boundary): a grade cutoff plus its display label/colour. The shell's
    own geometry/floor/tonnage are never stored here or anywhere else --
    see core/mre_geospatial.py's `build_target_shells`, a live view
    recomputed from the target's CURRENT block model every time it is
    rendered or exported, the same "no stale cache" principle already
    governing `BlockEstimate`/`MreTargetBlock`."""

    id: int | None
    target_id: str
    cutoff_g_m3: float
    colour_hex: str
    label: str
