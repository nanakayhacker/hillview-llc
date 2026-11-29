-- fieldcapture SQLite schema -- one file per device, offline-first.
-- Every computed column named in core/computations.py, core/intercepts.py
-- and core/mre.py is a VIEW-TIME value written by db/repository.py's
-- recompute cascade, never a trigger or a stored formula: the arithmetic
-- lives in one place (core/), the DB just persists its output.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    name       TEXT PRIMARY KEY,
    pit_prefix TEXT NOT NULL  -- e.g. "PRN" for Puruni, "AS" for Asunafu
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
    updated_at            TEXT NOT NULL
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
