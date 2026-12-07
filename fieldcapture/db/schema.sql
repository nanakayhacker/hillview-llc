-- fieldcapture SQLite schema -- one file per device, offline-first.
-- Every computed column named in core/computations.py, core/intercepts.py
-- and core/mre.py is a VIEW-TIME value written by db/repository.py's
-- recompute cascade, never a trigger or a stored formula: the arithmetic
-- lives in one place (core/), the DB just persists its output.

PRAGMA foreign_keys = ON;

-- A company can hold multiple projects (mineral titles/tenements) across
-- multiple countries -- this table has no country of its own; each of
-- its projects carries its own.
CREATE TABLE IF NOT EXISTS companies (
    name TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS projects (
    name       TEXT PRIMARY KEY,
    -- Every project is tokenized from its own name into a short
    -- alphanumeric code, suggested automatically (core/project_setup.py's
    -- suggest_project_code) and then typed/validated by the user --
    -- never silently auto-assigned -- and it is this code, not the
    -- project name, that prefixes every pit ID the project ever
    -- generates (e.g. "PRN" for Puruni, "AS" for Asunafu). Kept as
    -- `pit_prefix` (its original name here) rather than renamed, since
    -- every other table's pit-ID-generation logic already reads it as
    -- exactly that.
    pit_prefix TEXT NOT NULL,
    -- The company this project (tenement) belongs to, if the company/
    -- tenement-portfolio module (core/project_setup.py) was used to set
    -- one up. NULL for a project created before that module existed, or
    -- never assigned to a company.
    company    TEXT REFERENCES companies(name),
    -- Every project is confined to one country; a company may hold
    -- several projects in the same country, or in several different
    -- countries. NULL only for a project pre-dating this column.
    country    TEXT,
    -- Where this tenement stands in its own lifecycle -- see
    -- core/project_setup.py's TENEMENT_STAGES for the fixed list and
    -- DATA_CAPTURE_ELIGIBLE_STAGES for which of them allow a project to
    -- be initialised for pit data capture at all.
    tenement_stage TEXT,
    -- The EPSG code of the CRS the project's own EASTING/NORTHING/RL were
    -- surveyed in (e.g. 32621 for WGS 84 / UTM zone 21N). NULL until the
    -- geologist sets it explicitly, or until core/gis.py's
    -- detect_epsg_for_project auto-detects it from the project's own
    -- country + coordinates -- Module 6 (core/gis.py, core/mapping.py)
    -- refuses to reproject or drape a pit's coordinates without one
    -- rather than guessing a zone blindly, since two real projects on
    -- file already use two different zones (Guyana vs. Ghana).
    epsg_code  INTEGER
);

CREATE TABLE IF NOT EXISTS prospects (
    name         TEXT PRIMARY KEY,
    project_name TEXT NOT NULL REFERENCES projects(name)
);

CREATE TABLE IF NOT EXISTS pits (
    pit_id            TEXT PRIMARY KEY,  -- typed verbatim: prefix + geologist's own numeric suffix
    project           TEXT NOT NULL,
    prospect          TEXT NOT NULL,
    max_depth_m       REAL NOT NULL,
    planned_intervals INTEGER NOT NULL,
    easting           REAL NOT NULL,
    northing          REAL NOT NULL,
    rl                REAL NOT NULL,
    logger            TEXT NOT NULL,
    date              TEXT NOT NULL,      -- ISO date; week/year are derived, never stored
    landform          TEXT NOT NULL,
    comments          TEXT NOT NULL,
    pit_condition     TEXT,
    pit_type          TEXT,
    status            TEXT NOT NULL DEFAULT 'open',  -- open / complete / locked
    dip_deg           REAL NOT NULL DEFAULT -90.0,  -- from horizontal, -90 = straight down (every real pit on file)
    azimuth_deg       REAL NOT NULL DEFAULT 0.0,    -- compass bearing from north, clockwise; see core/drillhole_desurvey.py
    pit_washed_grade_g_m3 REAL,   -- cached Module-1 aggregate, rewritten by the recompute cascade
    pit_block_grade_g_m3  REAL,
    bulk_block_grade_g_t  REAL
);

CREATE TABLE IF NOT EXISTS intervals (
    pit_id              TEXT NOT NULL REFERENCES pits(pit_id),
    seq                 INTEGER NOT NULL,
    from_m              REAL NOT NULL,
    to_m                REAL NOT NULL,
    lithology           TEXT NOT NULL,
    color               TEXT NOT NULL,
    zone                TEXT NOT NULL,
    description         TEXT,
    headpan_count       INTEGER,
    au_weight_g         REAL,          -- NULL = not yet assayed; 0.0 = assayed, nil
    recovery_remarks    TEXT,          -- canonical phrase id from lookup_recovery_remarks
    PRIMARY KEY (pit_id, seq)
);

CREATE TABLE IF NOT EXISTS lookup_lithology (value TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS lookup_color (value TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS lookup_zone (value TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS lookup_recovery_remarks (
    canonical_id TEXT PRIMARY KEY,
    significance TEXT NOT NULL,
    size_classes TEXT NOT NULL,  -- "-"-joined indices, e.g. "3-4", or "none"
    display_text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS blocks (
    block_id    TEXT PRIMARY KEY,
    target_name TEXT,
    area_sqm    REAL NOT NULL,   -- geologist's own placeholder, never computed
    density_t_m3 REAL NOT NULL   -- geologist's own placeholder, never computed
);

CREATE TABLE IF NOT EXISTS block_pits (
    block_id TEXT NOT NULL REFERENCES blocks(block_id),
    pit_id   TEXT NOT NULL REFERENCES pits(pit_id),
    PRIMARY KEY (block_id, pit_id)
);

-- Module 3 output. Replaced wholesale for a pit every time the recompute
-- cascade fires for it -- never hand-edited.
CREATE TABLE IF NOT EXISTS significant_intercepts (
    pit_id              TEXT NOT NULL REFERENCES pits(pit_id),
    idx                 INTEGER NOT NULL,  -- a pit can yield more than one disjoint intercept
    from_m              REAL NOT NULL,
    to_m                REAL NOT NULL,
    total_thickness_m   REAL NOT NULL,
    average_grade_g_m3  REAL NOT NULL,
    PRIMARY KEY (pit_id, idx)
);

-- Module 4 output. One row per block, overwritten in place -- this IS the
-- "dynamic, not a one-shot batch" requirement: there is no separate
-- "last generated report" table to go stale.
CREATE TABLE IF NOT EXISTS block_estimates (
    block_id              TEXT PRIMARY KEY REFERENCES blocks(block_id),
    average_grade_g_m3    REAL NOT NULL,
    average_thickness_m   REAL NOT NULL,
    volume_m3             REAL NOT NULL,
    tonnage_t             REAL NOT NULL,
    resource_oz           REAL NOT NULL,
    recoverable_90pct_oz  REAL NOT NULL,
    updated_at            TEXT NOT NULL,
    -- Feature 1: length-weighted secondary-analyte grades (JSON object,
    -- e.g. {"Ag": 12.4}) and the resulting Au-equivalent grade. NULL/'{}'
    -- for a block with no secondary analytes logged or no factors
    -- configured -- never a fabricated AuEq.
    secondary_grades_json TEXT,
    au_eq_grade_g_m3      REAL
);

-- Module 6 (GIS mapping): a geologist-uploaded vector or raster layer --
-- regional geology, property boundary, contour lines, alluvial block
-- polygons, imagery -- stored as-is (the on-disk file, not reprojected or
-- otherwise rewritten) so the original survey data is never silently
-- altered; core/mapping.py reprojects a working COPY in memory per map,
-- on demand, and never overwrites what was uploaded.
CREATE TABLE IF NOT EXISTS gis_layers (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    project      TEXT NOT NULL REFERENCES projects(name),
    purpose      TEXT NOT NULL,  -- boundary / geology / contour / block / imagery / other
    kind         TEXT NOT NULL,  -- vector / raster
    file_path    TEXT NOT NULL,  -- relative to the layers directory
    display_name TEXT NOT NULL,
    epsg_code    INTEGER NOT NULL,  -- read from the file's own .prj/CRS metadata at upload time
    geometry_type TEXT,  -- Point / LineString / Polygon / MultiPoint / ... ; NULL for raster
    uploaded_at  TEXT NOT NULL
);

-- Geological repository module: a country-level base geology shapefile
-- (scoped to a COUNTRY, not any one project -- several companies'
-- projects in the same country all overlay the same base layer),
-- uploaded manually per country. "else, the user must provide this" is
-- the honest, built design here: this app has no live, verified access
-- to a global archive of every country's real geological survey data
-- (see docs/COMPANY_TENEMENT_AND_ANALYTICS.md) -- a company supplies
-- its own country's base layer, if it has one, the same way a project's
-- own boundary/geology/contour layers are supplied in gis_layers above.
CREATE TABLE IF NOT EXISTS country_geology_layers (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    country      TEXT NOT NULL,
    kind         TEXT NOT NULL,  -- vector / raster
    file_path    TEXT NOT NULL,  -- relative to the layers directory
    display_name TEXT NOT NULL,
    epsg_code    INTEGER NOT NULL,
    geometry_type TEXT,
    uploaded_at  TEXT NOT NULL
);

-- Module 4B: geospatially-constrained alluvial resource estimation.
-- A "target" is a geologist-uploaded boundary polygon (gis_layers,
-- purpose='block' -- reusing Module 6's existing "Alluvial block
-- polygon" purpose rather than adding a new, near-duplicate one)
-- scoping one 3D kriging estimation run to one project. Deliberately
-- separate from the simple, manually-scoped
-- `blocks`/`block_estimates` tables above (Module 4) -- that simpler,
-- Area/Density-placeholder path keeps working exactly as it always
-- has; this is a second, more sophisticated path alongside it, not a
-- replacement.
CREATE TABLE IF NOT EXISTS mre_targets (
    target_id         TEXT PRIMARY KEY,
    project           TEXT NOT NULL REFERENCES projects(name),
    boundary_layer_id INTEGER NOT NULL REFERENCES gis_layers(id),
    dilution_pct      REAL NOT NULL,   -- 8-12, validated in core/mre_geospatial.py
    specific_gravity  REAL NOT NULL,   -- 1.2-1.5 t/m3, validated in core/mre_geospatial.py
    variogram_model   TEXT,            -- set once estimated: spherical/exponential/gaussian
    nugget            REAL,
    sill              REAL,
    range_m           REAL,
    anisotropy_ratio  REAL,
    azimuth_deg       REAL,
    created_at        TEXT NOT NULL,
    estimated_at       TEXT,          -- NULL until the kriging run has completed at least once
    -- The geologist's own INPUT settings for the next (re-)estimation
    -- run -- editable any time via the "Edit parameters" form, distinct
    -- from the FITTED output columns above. Defaults match
    -- core/mre_geospatial.py's own BLOCK_SIZE_M/MAX_SEARCH_RADIUS_M and
    -- core/geostatistics.py's own GAFitConfig defaults.
    variogram_model_choice TEXT NOT NULL DEFAULT 'spherical',
    block_size_m           REAL NOT NULL DEFAULT 20.0,
    max_search_radius_m    REAL NOT NULL DEFAULT 25.0,
    ga_population_size     INTEGER NOT NULL DEFAULT 40,
    ga_generations          INTEGER NOT NULL DEFAULT 60
);

-- One row per 20m x 20m block in a target's own block model -- the
-- real, inspectable output of the kriging run (every map/report this
-- module produces is generated straight from these rows, never from a
-- single rolled-up number).
CREATE TABLE IF NOT EXISTS mre_target_blocks (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    target_id        TEXT NOT NULL REFERENCES mre_targets(target_id),
    block_x          REAL NOT NULL,  -- block centre easting
    block_y          REAL NOT NULL,  -- block centre northing
    block_size_m     REAL NOT NULL DEFAULT 20.0,  -- plan size of every block (regular model, no sub-blocking)
    grade_g_m3       REAL NOT NULL,  -- kriged, un-diluted
    diluted_grade_g_m3 REAL NOT NULL,
    kriging_variance REAL NOT NULL,
    n_samples_used   INTEGER NOT NULL,
    thickness_m      REAL NOT NULL,  -- IDW-averaged from nearby significant-intercept thicknesses
    volume_m3        REAL NOT NULL,
    tonnage_t        REAL NOT NULL,  -- after dilution + specific gravity
    resource_oz      REAL NOT NULL,
    classification   TEXT NOT NULL,  -- Measured / Indicated / Inferred -- indicative, see docs
    -- Real RL (metres) of the block's own top face -- from the gempy
    -- top-of-ore wireframe where one covers this block's footprint,
    -- else IDW from nearby pit collars' own real RL. See
    -- core/mre_geospatial.py's `estimate_target` and core/models.py's
    -- MreTargetBlock docstring. Default 0.0 is a migration placeholder
    -- for rows from before this column existed, never a real elevation.
    block_top_rl     REAL NOT NULL DEFAULT 0.0,
    -- Feature 1: same meaning as block_estimates' own pair above.
    secondary_grades_json TEXT,
    au_eq_grade_g_m3      REAL,
    -- Regular 3D block model (core/block_model.py): thickness_m is the block height, depth_m the depth of the
    -- block centre below the ground surface; the rest describe the kriging of the block.
    depth_m             REAL,
    n_holes             INTEGER,
    slope_of_regression REAL,
    kriging_efficiency  REAL,
    avg_distance_m      REAL,
    estimation_pass     INTEGER
);

-- Live variography model, estimation settings and the summary of the last run of one target, as JSON
-- (keys "variogram", "estimation", "run"; see core/variography.py and core/block_model.py).
CREATE TABLE IF NOT EXISTS mre_target_settings (
    target_id     TEXT PRIMARY KEY REFERENCES mre_targets(target_id),
    settings_json TEXT NOT NULL
);

-- Feature 1 (multi-grade blocks + metal equivalents): a secondary analyte
-- (e.g. Ag, or a base metal) logged alongside Au on the same interval.
-- Additive -- Au's own `intervals.au_weight_g` column and every Au-only
-- computation downstream of it are untouched.
CREATE TABLE IF NOT EXISTS interval_secondary_grades (
    pit_id    TEXT NOT NULL,
    seq       INTEGER NOT NULL,
    analyte   TEXT NOT NULL,
    weight_g  REAL NOT NULL,
    PRIMARY KEY (pit_id, seq, analyte),
    FOREIGN KEY (pit_id, seq) REFERENCES intervals(pit_id, seq)
);

-- One row per secondary analyte per significant intercept -- the
-- secondary-analyte counterpart to `significant_intercepts.average_grade_g_m3`,
-- volume-weighted over that same intercept's own Au-qualified window (see
-- core/intercepts.py's `compute_secondary_intercept_grades`). Replaced
-- wholesale alongside `significant_intercepts` on every recompute.
CREATE TABLE IF NOT EXISTS significant_intercepts_secondary (
    pit_id              TEXT NOT NULL,
    idx                 INTEGER NOT NULL,
    analyte             TEXT NOT NULL,
    average_grade_g_m3  REAL NOT NULL,
    PRIMARY KEY (pit_id, idx, analyte),
    FOREIGN KEY (pit_id, idx) REFERENCES significant_intercepts(pit_id, idx)
);

-- A project's own price/recovery ratios for converting a secondary
-- analyte's grade onto Au's scale (see core/metal_equivalent.py). No row
-- for an analyte = not configured -- AuEq is never computed for it.
CREATE TABLE IF NOT EXISTS project_metal_equivalent_config (
    project               TEXT NOT NULL REFERENCES projects(name),
    analyte               TEXT NOT NULL,
    price_ratio_to_au     REAL NOT NULL,
    recovery_ratio_to_au  REAL NOT NULL,
    PRIMARY KEY (project, analyte)
);

-- Feature 2: one row per configured nested-floor "pit shell" for a
-- Module 4B target -- a grade cutoff plus its display label/colour. The
-- shell's own geometry/floor/tonnage are a LIVE view, never stored here
-- (see core/mre_geospatial.py's `build_target_shells`).
CREATE TABLE IF NOT EXISTS mre_target_shells (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    target_id    TEXT NOT NULL REFERENCES mre_targets(target_id),
    cutoff_g_m3  REAL NOT NULL,
    colour_hex   TEXT NOT NULL,
    label        TEXT NOT NULL,
    UNIQUE(target_id, cutoff_g_m3)
);

-- Feature 4: AI assistant, inert by default (see core/ai_assistant.py).
-- One row per project; NULL anthropic_api_key/enabled_at (the default --
-- no row at all also counts as disabled) means the assistant makes zero
-- outbound calls for that project. Kept in its own table, never a column
-- on `projects`, so a secret-shaped value never appears in a table every
-- other feature already reads/dumps.
CREATE TABLE IF NOT EXISTS project_ai_settings (
    project            TEXT PRIMARY KEY REFERENCES projects(name),
    anthropic_api_key  TEXT,
    model              TEXT NOT NULL,
    enabled_at         TEXT
);

-- One chat thread per row; `ai_messages` below holds its turns.
CREATE TABLE IF NOT EXISTS ai_conversations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project     TEXT NOT NULL REFERENCES projects(name),
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_messages (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id  INTEGER NOT NULL REFERENCES ai_conversations(id),
    role             TEXT NOT NULL,
    content          TEXT NOT NULL,
    created_at       TEXT NOT NULL
);

-- A note the assistant proposed and the user explicitly approved --
-- never written on the assistant's own say-so.
CREATE TABLE IF NOT EXISTS ai_project_notes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project     TEXT NOT NULL REFERENCES projects(name),
    note        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

-- A mutating tool call the assistant has proposed but not yet run --
-- queued here until the user clicks "Run" (status: pending/approved/
-- changed/cancelled/executed); never executed against the real
-- Repository on the assistant's own say-so.
CREATE TABLE IF NOT EXISTS ai_pending_plans (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id  INTEGER NOT NULL REFERENCES ai_conversations(id),
    plan_json        TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'pending',
    created_at       TEXT NOT NULL
);

-- Feature 8: a named, reusable Analytics shape/grade/date filter
-- (core.filtering.AnalyticsFilter) -- saved once, reapplied on the
-- Analytics page (and its CSV export, which already takes the same
-- query-string shape) instead of rebuilding a one-off filter every
-- visit. GeoChem Explorer calls the same idea "Saved Filters"/"Subset
-- Data"; this stores the filter itself, not a frozen list of pit IDs,
-- so a saved subset still reflects newly-logged pits that now match
-- its own conditions.
CREATE TABLE IF NOT EXISTS analytics_saved_filters (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project     TEXT NOT NULL REFERENCES projects(name),
    name        TEXT NOT NULL,
    date_from   TEXT,
    date_to     TEXT,
    shape_kind  TEXT NOT NULL DEFAULT 'none',
    shape_id    TEXT,
    grade_min   REAL,
    grade_max   REAL,
    created_at  TEXT NOT NULL,
    UNIQUE(project, name)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    pit_id     TEXT NOT NULL,
    field      TEXT NOT NULL,
    old_value  TEXT,
    new_value  TEXT,
    user       TEXT,
    at         TEXT NOT NULL
);
