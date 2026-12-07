"""
sqlite3 access layer -- no ORM. The one place the "reactive, not a
one-shot batch" requirement actually lives: every write that could affect
a downstream module runs the full recompute cascade before returning,
scoped to the one pit/block actually touched.

    interval written/edited
      -> recompute that pit's Module-1 aggregates
      -> if the pit is now fully logged AND assayed:
           -> re-run Module 3 for that pit only
           -> for every block that pit is assigned to:
                -> recompute that block's Module-4 estimate
                   (Area/Density stay the geologist's own placeholders,
                   read, never recomputed)

There is no cached "last generated report": `block_estimates` is
overwritten in place every time, and the Flask UI (Phase 2) always reads
straight from these tables.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import sys
import threading
from functools import wraps
from pathlib import Path

from core.computations import compute_interval, compute_pit_aggregates, is_fully_assayed
from core.intercepts import _pit_windows, compute_pit_intercepts, compute_secondary_intercept_grades
from core.metal_equivalent import MetalEquivalentFactor
from core.mre import compute_block_estimate
from core.models import (
    Block,
    BlockEstimate,
    CountryGeologyLayer,
    GisLayer,
    IntervalInput,
    MreTarget,
    MreTargetBlock,
    MreTargetShell,
    PitHeader,
    SignificantIntercept,
)
from core.pit_summary import PitSummary, compute_pit_summary
from core.validation import (
    ValidationError,
    check_total_depth_consistency,
    duplicate_pit_id_error,
    validate_au_weight,
    validate_interval_chain,
    would_exceed_max_depth,
)


def _schema_path() -> Path:
    """`schema.sql` is a data file, not a `.py` module -- PyInstaller's
    --onedir build (desktop/launcher.spec) loads this module straight out
    of a compressed archive, so a `__file__`-relative sibling lookup
    would not find a real `schema.sql` next to it there even though the
    spec DOES bundle the file -- it lands under `sys._MEIPASS`, not next
    to this archived module. Mirrors the same frozen-vs-source check used
    in webapp/app.py (templates/static) and core/remarks_classifier.py
    (the amop import)."""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "db" / "schema.sql"  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent / "schema.sql"


SCHEMA_PATH = _schema_path()


def _locked(method):
    """Serialises every public Repository call behind one RLock.

    sqlite3 connections are created in the thread that called
    `Repository(...)`, but the Flask dev server (and, on Windows/
    Android, the background thread the desktop/APK launcher starts it
    on -- see desktop/launcher.py, android/.../server_boot.py) dispatch
    requests on a *different* thread. `check_same_thread=False` makes
    that legal; this lock makes it safe (one write/recompute cascade
    finishes before the next one starts, so two requests can never
    interleave a half-finished cascade). RLock, not Lock, because
    several public methods call other public methods internally
    (`save_interval` calls `get_pit`, `create_block` calls
    `_recompute_block`, etc.) on the same thread.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class RepositoryError(Exception):
    def __init__(self, errors: list[ValidationError]):
        self.errors = errors
        super().__init__("; ".join(e.message for e in errors))


class Repository:
    def __init__(self, path: str = ":memory:"):
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_PATH.read_text())
        self._migrate_existing_tables()
        self._repair_projects_with_no_prospect()

    def _migrate_existing_tables(self) -> None:
        """`CREATE TABLE IF NOT EXISTS` in schema.sql is a no-op against a
        database file that already has the `projects` table from an
        earlier version of this app (e.g. one already handed to a
        geologist) -- it does not add newly-introduced columns to an
        existing table. This adds any that are missing, so an older
        on-disk database never silently lacks `company`/`country`/
        `tenement_stage` instead of raising a clear error the first time
        something tries to read them."""
        existing = {row["name"] for row in self.conn.execute("PRAGMA table_info(projects)").fetchall()}
        additions = {
            "company": "TEXT",
            "country": "TEXT",
            "tenement_stage": "TEXT",
        }
        for column, sql_type in additions.items():
            if column not in existing:
                self.conn.execute(f"ALTER TABLE projects ADD COLUMN {column} {sql_type}")

        # mre_targets: the geologist's own editable input settings for
        # the next estimation run (see core/models.py's MreTarget docstring
        # and db/schema.sql's own comment) -- added after this table's
        # first release, so an existing on-disk database needs these
        # backfilled with the same defaults schema.sql gives a fresh one.
        existing_mre = {row["name"] for row in self.conn.execute("PRAGMA table_info(mre_targets)").fetchall()}
        mre_additions = {
            "variogram_model_choice": "TEXT NOT NULL DEFAULT 'spherical'",
            "block_size_m": "REAL NOT NULL DEFAULT 20.0",
            "max_search_radius_m": "REAL NOT NULL DEFAULT 25.0",
            "ga_population_size": "INTEGER NOT NULL DEFAULT 40",
            "ga_generations": "INTEGER NOT NULL DEFAULT 60",
        }
        for column, sql_type in mre_additions.items():
            if column not in existing_mre:
                self.conn.execute(f"ALTER TABLE mre_targets ADD COLUMN {column} {sql_type}")

        existing_pit_columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(pits)").fetchall()}
        pit_additions = {
            "dip_deg": "REAL NOT NULL DEFAULT -90.0",
            "azimuth_deg": "REAL NOT NULL DEFAULT 0.0",
        }
        for column, sql_type in pit_additions.items():
            if column not in existing_pit_columns:
                self.conn.execute(f"ALTER TABLE pits ADD COLUMN {column} {sql_type}")

        existing_block_columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(mre_target_blocks)").fetchall()}
        if "block_size_m" not in existing_block_columns:
            self.conn.execute("ALTER TABLE mre_target_blocks ADD COLUMN block_size_m REAL NOT NULL DEFAULT 20.0")
        # block_top_rl: added for the real 3D block-model view (see
        # core/geomodel_3d.py's `build_block_model_figure` and
        # core/models.py's own MreTargetBlock docstring). 0.0 for any
        # pre-existing row is a migration placeholder, not a real
        # elevation -- such a target needs re-estimating to get one.
        if "block_top_rl" not in existing_block_columns:
            self.conn.execute("ALTER TABLE mre_target_blocks ADD COLUMN block_top_rl REAL NOT NULL DEFAULT 0.0")
        # Feature 1 (multi-grade + metal equivalents): additive columns on
        # both block-estimate tables. NULL for every pre-existing row --
        # exactly "not computed yet", not a fabricated zero.
        if "secondary_grades_json" not in existing_block_columns:
            self.conn.execute("ALTER TABLE mre_target_blocks ADD COLUMN secondary_grades_json TEXT")
        if "au_eq_grade_g_m3" not in existing_block_columns:
            self.conn.execute("ALTER TABLE mre_target_blocks ADD COLUMN au_eq_grade_g_m3 REAL")
        # Regular 3D block model (core/block_model.py): NULL for rows of the earlier 2D estimator.
        for column, sql_type in (("depth_m", "REAL"), ("n_holes", "INTEGER"), ("slope_of_regression", "REAL"),
                                 ("kriging_efficiency", "REAL"), ("avg_distance_m", "REAL"),
                                 ("estimation_pass", "INTEGER")):
            if column not in existing_block_columns:
                self.conn.execute(f"ALTER TABLE mre_target_blocks ADD COLUMN {column} {sql_type}")

        existing_block_estimate_columns = {
            row["name"] for row in self.conn.execute("PRAGMA table_info(block_estimates)").fetchall()
        }
        if "secondary_grades_json" not in existing_block_estimate_columns:
            self.conn.execute("ALTER TABLE block_estimates ADD COLUMN secondary_grades_json TEXT")
        if "au_eq_grade_g_m3" not in existing_block_estimate_columns:
            self.conn.execute("ALTER TABLE block_estimates ADD COLUMN au_eq_grade_g_m3 REAL")
        self.conn.commit()

    def _repair_projects_with_no_prospect(self) -> None:
        """Self-heals the real "a project doesn't show up in the Pit
        module" glitch: `/pits/new`'s own selector is keyed by Prospect,
        not Project, so any project already sitting in the database with
        zero prospects -- including one created before `add_project`
        started guaranteeing this itself -- is invisible there no
        matter how correctly it was initialised on the Projects page.
        Runs on every app start, not just once, so it keeps correcting
        itself even if something upstream ever regresses again."""
        orphaned = self.conn.execute(
            """SELECT p.name FROM projects p
               WHERE NOT EXISTS (SELECT 1 FROM prospects pr WHERE pr.project_name = p.name)"""
        ).fetchall()
        for row in orphaned:
            self._ensure_default_prospect(row["name"])

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------
    # Pits
    # ------------------------------------------------------------------

    @_locked
    def create_pit(self, pit: PitHeader) -> None:
        if self.get_pit(pit.pit_id) is not None:
            raise RepositoryError([duplicate_pit_id_error(pit.pit_id)])
        self.conn.execute(
            """INSERT INTO pits (pit_id, project, prospect, max_depth_m, planned_intervals,
                   easting, northing, rl, logger, date, landform, comments, pit_condition, pit_type, status,
                   dip_deg, azimuth_deg)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                pit.pit_id, pit.project, pit.prospect, pit.max_depth_m, pit.planned_intervals,
                pit.easting, pit.northing, pit.rl, pit.logger, pit.date.isoformat(),
                pit.landform, pit.comments, pit.pit_condition, pit.pit_type, pit.status,
                pit.dip_deg, pit.azimuth_deg,
            ),
        )
        self.conn.commit()

    @_locked
    def get_pit(self, pit_id: str) -> PitHeader | None:
        row = self.conn.execute("SELECT * FROM pits WHERE pit_id = ?", (pit_id,)).fetchone()
        if row is None:
            return None
        return PitHeader(
            pit_id=row["pit_id"], project=row["project"], prospect=row["prospect"],
            max_depth_m=row["max_depth_m"], planned_intervals=row["planned_intervals"],
            easting=row["easting"], northing=row["northing"], rl=row["rl"], logger=row["logger"],
            date=dt.date.fromisoformat(row["date"]), landform=row["landform"], comments=row["comments"],
            pit_condition=row["pit_condition"], pit_type=row["pit_type"], status=row["status"],
            dip_deg=row["dip_deg"], azimuth_deg=row["azimuth_deg"],
        )

    @_locked
    def update_pit_header(self, pit_id: str, updates: dict) -> list[ValidationError]:
        """Edits an existing pit's collar/header fields -- easting,
        northing, rl, logger, date, landform, comments, pit_condition,
        pit_type, max_depth_m. Deliberately NOT editable here: `pit_id`
        (the identity every other table's foreign key points at),
        `project`/`prospect` (would silently orphan this pit's own
        pit-ID prefix from its new project) and `planned_intervals`
        (a one-time capture-workflow parameter, not a collar fact).

        Returns a list of ValidationErrors (empty = saved) rather than
        raising, same convention as every other write path here. Every
        changed field is written to `audit_log`, and a `max_depth_m`
        edit is rejected outright if it would drop below this pit's own
        already-logged max(TO) -- the same Total Depth consistency rule
        `core.validation.check_total_depth_consistency` already enforces
        at capture time, now enforced symmetrically on edit."""
        current = self.get_pit(pit_id)
        if current is None:
            return [ValidationError(field="pit_id", pit_id=pit_id, message=f"No such pit {pit_id!r}")]

        editable = {
            "easting", "northing", "rl", "logger", "date", "landform", "comments",
            "pit_condition", "pit_type", "max_depth_m", "dip_deg", "azimuth_deg",
        }
        unknown = set(updates) - editable
        if unknown:
            return [ValidationError(field=f, message=f"{f!r} is not an editable collar field") for f in sorted(unknown)]

        if "max_depth_m" in updates:
            logged_max_to = max(
                (r["to_m"] for r in self.conn.execute("SELECT to_m FROM intervals WHERE pit_id = ?", (pit_id,)).fetchall()),
                default=0.0,
            )
            if updates["max_depth_m"] < logged_max_to:
                return [ValidationError(
                    field="max_depth_m", pit_id=pit_id,
                    message=(
                        f"Max Depth ({updates['max_depth_m']:g}) cannot be set below this pit's own "
                        f"already-logged max(TO) ({logged_max_to:g})."
                    ),
                )]

        changed = {}
        for field, new_value in updates.items():
            old_value = getattr(current, field)
            old_str = old_value.isoformat() if isinstance(old_value, dt.date) else old_value
            new_str = new_value.isoformat() if isinstance(new_value, dt.date) else new_value
            if old_str != new_str:
                changed[field] = (old_str, new_str)
        if not changed:
            return []

        set_clause = ", ".join(f"{f} = ?" for f in changed)
        params = [v[1] for v in changed.values()] + [pit_id]
        self.conn.execute(f"UPDATE pits SET {set_clause} WHERE pit_id = ?", params)
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        for field, (old_value, new_value) in changed.items():
            self.conn.execute(
                "INSERT INTO audit_log (pit_id, field, old_value, new_value, user, at) VALUES (?,?,?,?,?,?)",
                (pit_id, field, str(old_value) if old_value is not None else None,
                 str(new_value) if new_value is not None else None, None, now),
            )
        self.conn.commit()
        return []

    @_locked
    def get_pit_aggregates(self, pit_id: str) -> tuple[float | None, float | None, float | None]:
        row = self.conn.execute(
            "SELECT pit_washed_grade_g_m3, pit_block_grade_g_m3, bulk_block_grade_g_t FROM pits WHERE pit_id=?",
            (pit_id,),
        ).fetchone()
        if row is None:
            return None, None, None
        return row["pit_washed_grade_g_m3"], row["pit_block_grade_g_m3"], row["bulk_block_grade_g_t"]

    @_locked
    def get_intervals(self, pit_id: str) -> list[IntervalInput]:
        rows = self.conn.execute(
            "SELECT * FROM intervals WHERE pit_id = ? ORDER BY seq", (pit_id,)
        ).fetchall()
        return [
            IntervalInput(
                pit_id=r["pit_id"], seq=r["seq"], from_m=r["from_m"], to_m=r["to_m"],
                lithology=r["lithology"], color=r["color"], zone=r["zone"], description=r["description"],
                headpan_count=r["headpan_count"], au_weight_g=r["au_weight_g"],
                recovery_remarks=r["recovery_remarks"],
            )
            for r in rows
        ]

    @_locked
    def save_interval(self, interval: IntervalInput) -> list[ValidationError]:
        """Validates, writes, then fires the recompute cascade for the
        owning pit. On any validation error, nothing is written and the
        full list of problems is returned -- not just the first one."""
        pit = self.get_pit(interval.pit_id)
        if pit is None:
            return [ValidationError(field="pit_id", message=f"no such pit {interval.pit_id!r}")]

        normalised_au, au_error = validate_au_weight(interval.au_weight_g)
        interval.au_weight_g = normalised_au
        errors: list[ValidationError] = [au_error] if au_error else []

        others = [iv for iv in self.get_intervals(interval.pit_id) if iv.seq != interval.seq]
        candidate_chain = sorted(others + [interval], key=lambda iv: iv.seq)
        errors += validate_interval_chain(candidate_chain)

        if would_exceed_max_depth(pit, interval.to_m):
            errors.append(
                ValidationError(
                    field="to_m", pit_id=pit.pit_id, seq=interval.seq,
                    message=f"TO ({interval.to_m:g}) would exceed Max Depth ({pit.max_depth_m:g})",
                )
            )
        if errors:
            return errors

        self.conn.execute(
            """INSERT INTO intervals (pit_id, seq, from_m, to_m, lithology, color, zone, description,
                   headpan_count, au_weight_g, recovery_remarks)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(pit_id, seq) DO UPDATE SET
                   from_m=excluded.from_m, to_m=excluded.to_m, lithology=excluded.lithology,
                   color=excluded.color, zone=excluded.zone, description=excluded.description,
                   headpan_count=excluded.headpan_count, au_weight_g=excluded.au_weight_g,
                   recovery_remarks=excluded.recovery_remarks""",
            (
                interval.pit_id, interval.seq, interval.from_m, interval.to_m, interval.lithology,
                interval.color, interval.zone, interval.description, interval.headpan_count,
                interval.au_weight_g, interval.recovery_remarks,
            ),
        )
        self.conn.commit()
        self._recompute_pit(interval.pit_id)
        return []

    @_locked
    def check_pit_total_depth(self, pit_id: str) -> list[ValidationError]:
        """The Round-2 batch-sweep form of the Total Depth rule -- run on
        demand (e.g. before marking a pit `complete`), not on every save,
        since early intervals legitimately haven't reached Max Depth yet."""
        pit = self.get_pit(pit_id)
        if pit is None:
            return []
        return check_total_depth_consistency(pit, self.get_intervals(pit_id))

    # ------------------------------------------------------------------
    # The reactive recompute cascade
    # ------------------------------------------------------------------

    def _recompute_pit(self, pit_id: str) -> None:
        intervals = self.get_intervals(pit_id)
        computed = [compute_interval(iv) for iv in intervals]
        agg = compute_pit_aggregates(intervals, computed)
        self.conn.execute(
            "UPDATE pits SET pit_washed_grade_g_m3=?, pit_block_grade_g_m3=?, bulk_block_grade_g_t=? WHERE pit_id=?",
            (agg.pit_washed_grade_g_m3, agg.pit_block_grade_g_m3, agg.bulk_block_grade_g_t, pit_id),
        )
        self.conn.commit()

        if is_fully_assayed(intervals):
            self._recompute_intercepts(pit_id, intervals)
        else:
            # Child before parent: significant_intercepts_secondary's own
            # FK references significant_intercepts(pit_id, idx), and
            # sqlite3 checks that constraint immediately, not deferred.
            self.conn.execute("DELETE FROM significant_intercepts_secondary WHERE pit_id = ?", (pit_id,))
            self.conn.execute("DELETE FROM significant_intercepts WHERE pit_id = ?", (pit_id,))
            self.conn.commit()

        for block_id in self._blocks_containing(pit_id):
            self._recompute_block(block_id)

    def _recompute_intercepts(self, pit_id: str, intervals: list[IntervalInput]) -> None:
        intercepts = compute_pit_intercepts(pit_id, intervals)
        # Child before parent -- see the same ordering note in _recompute_pit.
        self.conn.execute("DELETE FROM significant_intercepts_secondary WHERE pit_id = ?", (pit_id,))
        self.conn.execute("DELETE FROM significant_intercepts WHERE pit_id = ?", (pit_id,))
        for i, ic in enumerate(intercepts):
            self.conn.execute(
                """INSERT INTO significant_intercepts
                       (pit_id, idx, from_m, to_m, total_thickness_m, average_grade_g_m3)
                   VALUES (?,?,?,?,?,?)""",
                (pit_id, i, ic.from_m, ic.to_m, ic.total_thickness_m, ic.average_grade_g_m3),
            )

        # Feature 1: secondary-analyte grades ride Au's own qualifying
        # windows exactly (see core.intercepts.compute_secondary_intercept_
        # grades' own docstring) -- never a second, independently-cut
        # window. Skipped entirely (not even an empty pass) when this
        # pit has no secondary data logged at all.
        secondary_weights = self.get_interval_secondary_grades(pit_id)
        if secondary_weights:
            windows = _pit_windows(pit_id, intervals)
            secondary_grades = compute_secondary_intercept_grades(pit_id, intervals, windows, secondary_weights)
            for analyte, values in secondary_grades.items():
                for i, v in enumerate(values):
                    if v is None or i >= len(intercepts):
                        continue
                    self.conn.execute(
                        """INSERT INTO significant_intercepts_secondary
                               (pit_id, idx, analyte, average_grade_g_m3)
                           VALUES (?,?,?,?)""",
                        (pit_id, i, analyte, v),
                    )
        self.conn.commit()

    @_locked
    def get_intercepts(self, pit_id: str) -> list[SignificantIntercept]:
        rows = self.conn.execute(
            "SELECT * FROM significant_intercepts WHERE pit_id = ? ORDER BY idx", (pit_id,)
        ).fetchall()
        return [
            SignificantIntercept(
                pit_id=r["pit_id"], from_m=r["from_m"], to_m=r["to_m"],
                total_thickness_m=r["total_thickness_m"], average_grade_g_m3=r["average_grade_g_m3"],
            )
            for r in rows
        ]

    def _blocks_containing(self, pit_id: str) -> list[str]:
        rows = self.conn.execute("SELECT block_id FROM block_pits WHERE pit_id = ?", (pit_id,)).fetchall()
        return [r["block_id"] for r in rows]

    # ------------------------------------------------------------------
    # Feature 1 -- multi-grade blocks + metal equivalents
    # ------------------------------------------------------------------

    @_locked
    def save_interval_secondary_grades(self, pit_id: str, seq: int, grades: dict[str, float]) -> list[ValidationError]:
        """Replaces every secondary-analyte weight logged against one
        interval row wholesale (delete then insert -- same "whole-row
        replace" convention `save_interval`'s own `ON CONFLICT` upsert
        follows) and re-runs the recompute cascade: a secondary-only
        edit must reach `significant_intercepts_secondary` and every
        affected block's own `secondary_grades_g_m3`/`au_eq_grade_g_m3`,
        exactly like an Au edit already reaches the Au-only columns."""
        if self.get_pit(pit_id) is None:
            return [ValidationError(field="pit_id", message=f"no such pit {pit_id!r}")]
        if not any(iv.seq == seq for iv in self.get_intervals(pit_id)):
            return [ValidationError(
                field="seq", pit_id=pit_id, seq=seq, message=f"no such interval seq {seq} on pit {pit_id!r}"
            )]

        self.conn.execute("DELETE FROM interval_secondary_grades WHERE pit_id = ? AND seq = ?", (pit_id, seq))
        for analyte, weight_g in grades.items():
            if weight_g is None:
                continue
            self.conn.execute(
                "INSERT INTO interval_secondary_grades (pit_id, seq, analyte, weight_g) VALUES (?,?,?,?)",
                (pit_id, seq, analyte, weight_g),
            )
        self.conn.commit()
        self._recompute_pit(pit_id)
        return []

    @_locked
    def get_interval_secondary_grades(self, pit_id: str) -> dict[int, dict[str, float]]:
        """seq -> {analyte: weight_g}, for every secondary grade logged
        anywhere on this pit -- the exact shape
        `core.intercepts.compute_secondary_intercept_grades` wants for
        its own `secondary_weights` parameter."""
        rows = self.conn.execute(
            "SELECT seq, analyte, weight_g FROM interval_secondary_grades WHERE pit_id = ?", (pit_id,)
        ).fetchall()
        out: dict[int, dict[str, float]] = {}
        for r in rows:
            out.setdefault(r["seq"], {})[r["analyte"]] = r["weight_g"]
        return out

    @_locked
    def get_secondary_intercepts(self, pit_id: str) -> dict[str, list[float | None]]:
        """analyte -> list, positionally aligned with `get_intercepts(pit_id)`
        -- the same alignment `compute_secondary_intercept_grades` itself
        produces. An analyte/position this pit never logged a value for
        (dropped by that function as `None`, so never written to
        `significant_intercepts_secondary` in the first place) reads
        back as `None` here too, never a fabricated 0."""
        intercepts = self.get_intercepts(pit_id)
        rows = self.conn.execute(
            "SELECT idx, analyte, average_grade_g_m3 FROM significant_intercepts_secondary WHERE pit_id = ?",
            (pit_id,),
        ).fetchall()
        analytes = {r["analyte"] for r in rows}
        out: dict[str, list[float | None]] = {a: [None] * len(intercepts) for a in analytes}
        for r in rows:
            if 0 <= r["idx"] < len(intercepts):
                out[r["analyte"]][r["idx"]] = r["average_grade_g_m3"]
        return out

    @_locked
    def list_project_analytes(self, project: str) -> list[str]:
        """Every secondary analyte already logged for any pit in this
        project -- drives the assay-entry form's own extra fields,
        independently of whether metal-equivalent factors are
        configured for any of them yet."""
        rows = self.conn.execute(
            """SELECT DISTINCT isg.analyte FROM interval_secondary_grades isg
                   JOIN pits p ON p.pit_id = isg.pit_id
                 WHERE p.project = ?
                 ORDER BY isg.analyte""",
            (project,),
        ).fetchall()
        return [r["analyte"] for r in rows]

    @_locked
    def get_metal_equivalent_config(self, project: str) -> list[MetalEquivalentFactor]:
        rows = self.conn.execute(
            """SELECT analyte, price_ratio_to_au, recovery_ratio_to_au
                   FROM project_metal_equivalent_config WHERE project = ? ORDER BY analyte""",
            (project,),
        ).fetchall()
        return [
            MetalEquivalentFactor(
                analyte=r["analyte"], price_ratio_to_au=r["price_ratio_to_au"],
                recovery_ratio_to_au=r["recovery_ratio_to_au"],
            )
            for r in rows
        ]

    @_locked
    def set_metal_equivalent_config(
        self, project: str, analyte: str, price_ratio_to_au: float, recovery_ratio_to_au: float
    ) -> None:
        self.conn.execute(
            """INSERT INTO project_metal_equivalent_config
                   (project, analyte, price_ratio_to_au, recovery_ratio_to_au)
               VALUES (?,?,?,?)
               ON CONFLICT(project, analyte) DO UPDATE SET
                   price_ratio_to_au=excluded.price_ratio_to_au,
                   recovery_ratio_to_au=excluded.recovery_ratio_to_au""",
            (project, analyte, price_ratio_to_au, recovery_ratio_to_au),
        )
        self.conn.commit()
        self._recompute_project_metal_equivalents(project)

    @_locked
    def delete_metal_equivalent_config(self, project: str, analyte: str) -> None:
        self.conn.execute(
            "DELETE FROM project_metal_equivalent_config WHERE project = ? AND analyte = ?", (project, analyte)
        )
        self.conn.commit()
        self._recompute_project_metal_equivalents(project)

    def _recompute_project_metal_equivalents(self, project: str) -> None:
        """Module 4 blocks are cheap to recompute (no kriging), so a
        factor-config change reaches their own `au_eq_grade_g_m3`
        immediately -- the same reactive promise every other block edit
        already keeps. Module 4B targets are deliberately NOT
        re-estimated here: `estimate_target` is a real kriging run
        (seconds to minutes), never triggered as a side effect of an
        unrelated settings edit; a target picks up the project's
        current factors the next time it is (re-)built, same as every
        other estimation parameter already works."""
        rows = self.conn.execute(
            """SELECT DISTINCT bp.block_id FROM block_pits bp
                   JOIN pits p ON p.pit_id = bp.pit_id
                 WHERE p.project = ?""",
            (project,),
        ).fetchall()
        for r in rows:
            self._recompute_block(r["block_id"])

    def _project_for_block(self, block_id: str) -> str | None:
        """Module 4's `Block` has no `project` field of its own (it is a
        pure pit-grouping placeholder) -- this reads it indirectly via
        any one member pit, which is the same approximation
        `webapp/app.py`'s own `_project_blocks` closure already makes.
        `None` for a block with no pits assigned yet."""
        row = self.conn.execute(
            """SELECT p.project FROM block_pits bp JOIN pits p ON p.pit_id = bp.pit_id
                 WHERE bp.block_id = ? LIMIT 1""",
            (block_id,),
        ).fetchone()
        return row["project"] if row else None

    # ------------------------------------------------------------------
    # Blocks (Module 4) -- block definition, Area and Density are the
    # geologist's own placeholders, set here and never recomputed.
    # ------------------------------------------------------------------

    @_locked
    def create_block(self, block: Block) -> None:
        self.conn.execute(
            "INSERT INTO blocks (block_id, target_name, area_sqm, density_t_m3) VALUES (?,?,?,?)",
            (block.block_id, block.target_name, block.area_sqm, block.density_t_m3),
        )
        for pit_id in block.pit_ids:
            self.conn.execute(
                "INSERT OR IGNORE INTO block_pits (block_id, pit_id) VALUES (?,?)", (block.block_id, pit_id)
            )
        self.conn.commit()
        self._recompute_block(block.block_id)

    @_locked
    def assign_pit_to_block(self, block_id: str, pit_id: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO block_pits (block_id, pit_id) VALUES (?,?)", (block_id, pit_id)
        )
        self.conn.commit()
        self._recompute_block(block_id)

    @_locked
    def get_block(self, block_id: str) -> Block | None:
        row = self.conn.execute("SELECT * FROM blocks WHERE block_id = ?", (block_id,)).fetchone()
        if row is None:
            return None
        pit_ids = [
            r["pit_id"]
            for r in self.conn.execute("SELECT pit_id FROM block_pits WHERE block_id = ?", (block_id,)).fetchall()
        ]
        return Block(
            block_id=row["block_id"], target_name=row["target_name"],
            area_sqm=row["area_sqm"], density_t_m3=row["density_t_m3"], pit_ids=pit_ids,
        )

    @_locked
    def get_block_estimate(self, block_id: str) -> BlockEstimate | None:
        row = self.conn.execute("SELECT * FROM block_estimates WHERE block_id = ?", (block_id,)).fetchone()
        if row is None:
            return None
        return BlockEstimate(
            block_id=row["block_id"], average_grade_g_m3=row["average_grade_g_m3"],
            average_thickness_m=row["average_thickness_m"], volume_m3=row["volume_m3"],
            tonnage_t=row["tonnage_t"], resource_oz=row["resource_oz"],
            recoverable_90pct_oz=row["recoverable_90pct_oz"],
            secondary_grades_g_m3=json.loads(row["secondary_grades_json"]) if row["secondary_grades_json"] else {},
            au_eq_grade_g_m3=row["au_eq_grade_g_m3"],
        )

    def _recompute_block(self, block_id: str) -> None:
        block = self.get_block(block_id)
        if block is None:
            return
        pit_intercepts = {pid: self.get_intercepts(pid) for pid in block.pit_ids}
        pit_secondary_intercepts = {pid: self.get_secondary_intercepts(pid) for pid in block.pit_ids}
        project = self._project_for_block(block_id)
        factors = self.get_metal_equivalent_config(project) if project else []
        estimate = compute_block_estimate(block, pit_intercepts, pit_secondary_intercepts, factors)
        if estimate is None:
            self.conn.execute("DELETE FROM block_estimates WHERE block_id = ?", (block_id,))
        else:
            self.conn.execute(
                """INSERT INTO block_estimates
                       (block_id, average_grade_g_m3, average_thickness_m, volume_m3, tonnage_t,
                        resource_oz, recoverable_90pct_oz, updated_at, secondary_grades_json, au_eq_grade_g_m3)
                   VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(block_id) DO UPDATE SET
                       average_grade_g_m3=excluded.average_grade_g_m3,
                       average_thickness_m=excluded.average_thickness_m,
                       volume_m3=excluded.volume_m3, tonnage_t=excluded.tonnage_t,
                       resource_oz=excluded.resource_oz, recoverable_90pct_oz=excluded.recoverable_90pct_oz,
                       updated_at=excluded.updated_at, secondary_grades_json=excluded.secondary_grades_json,
                       au_eq_grade_g_m3=excluded.au_eq_grade_g_m3""",
                (
                    block_id, estimate.average_grade_g_m3, estimate.average_thickness_m, estimate.volume_m3,
                    estimate.tonnage_t, estimate.resource_oz, estimate.recoverable_90pct_oz,
                    dt.datetime.now(dt.timezone.utc).isoformat(),
                    json.dumps(estimate.secondary_grades_g_m3) if estimate.secondary_grades_g_m3 else None,
                    estimate.au_eq_grade_g_m3,
                ),
            )
        self.conn.commit()

    @_locked
    def update_block_params(self, block_id: str, area_sqm: float, density_t_m3: float) -> None:
        """Area and Density are the geologist's own placeholders -- this
        is the one write path for them, and it still runs the recompute
        cascade afterwards (a corrected Area should update the estimate
        immediately, same as a corrected assay does)."""
        self.conn.execute(
            "UPDATE blocks SET area_sqm = ?, density_t_m3 = ? WHERE block_id = ?",
            (area_sqm, density_t_m3, block_id),
        )
        self.conn.commit()
        self._recompute_block(block_id)

    @_locked
    def list_blocks(self) -> list[Block]:
        rows = self.conn.execute("SELECT block_id FROM blocks ORDER BY block_id").fetchall()
        return [self.get_block(r["block_id"]) for r in rows]

    # ------------------------------------------------------------------
    # Listing / Module 2 (Pit Summary)
    # ------------------------------------------------------------------

    @_locked
    def list_pits(self) -> list[PitHeader]:
        rows = self.conn.execute("SELECT pit_id FROM pits ORDER BY pit_id").fetchall()
        return [self.get_pit(r["pit_id"]) for r in rows]

    @_locked
    def delete_project_pits(self, project_name: str) -> int:
        """Deletes every pit (and its own intervals/significant
        intercepts/block assignment) for one project -- the Bulk Import
        module's own "delete the uploaded data" undo button. Returns
        the number of pits deleted. The project/company/prospect
        records themselves are left alone (a project can genuinely
        exist with zero pits, e.g. freshly initialised); this only ever
        removes PIT-level data, never silently deletes a project a
        geologist might still want on record.

        Deletes in FK-safe order (`PRAGMA foreign_keys = ON`): a pit's
        own intervals/intercepts/block-membership rows first, then the
        pit itself. Any block that loses member pits this way gets its
        own estimate recomputed (or removed, if it has none left) via
        the exact same `_recompute_block` the manual capture write path
        already uses -- never a stale estimate left behind."""
        pit_ids = [r["pit_id"] for r in self.conn.execute(
            "SELECT pit_id FROM pits WHERE project = ?", (project_name,)
        ).fetchall()]
        if not pit_ids:
            return 0

        affected_blocks = {
            r["block_id"] for pit_id in pit_ids
            for r in self.conn.execute("SELECT block_id FROM block_pits WHERE pit_id = ?", (pit_id,)).fetchall()
        }
        for pit_id in pit_ids:
            self.conn.execute("DELETE FROM intervals WHERE pit_id = ?", (pit_id,))
            self.conn.execute("DELETE FROM significant_intercepts WHERE pit_id = ?", (pit_id,))
            self.conn.execute("DELETE FROM block_pits WHERE pit_id = ?", (pit_id,))
            self.conn.execute("DELETE FROM pits WHERE pit_id = ?", (pit_id,))
        self.conn.commit()
        for block_id in affected_blocks:
            self._recompute_block(block_id)
        return len(pit_ids)

    @_locked
    def get_pit_summary(self, pit_id: str) -> PitSummary | None:
        pit = self.get_pit(pit_id)
        if pit is None:
            return None
        intervals = self.get_intervals(pit_id)
        computed = [compute_interval(iv) for iv in intervals]
        _, pit_grade, _ = self.get_pit_aggregates(pit_id)
        return compute_pit_summary(pit, intervals, computed, pit_grade_g_m3=pit_grade)

    # ------------------------------------------------------------------
    # Master/reference data: projects, prospects, dropdown lookups.
    # Editable, seeded from the real SELECTORS sheet + the two real
    # projects on file, but never hard-coded into the UI itself.
    # ------------------------------------------------------------------

    @_locked
    def add_project(
        self,
        name: str,
        pit_prefix: str,
        company: str | None = None,
        country: str | None = None,
        tenement_stage: str | None = None,
        ensure_default_prospect: bool = True,
    ) -> None:
        """`pit_prefix` (the project's own tokenized code -- see
        core/project_setup.py) must be globally unique: `pits.pit_id` is
        one global primary key across every project, so two projects
        sharing a prefix could generate colliding pit IDs. Checked here,
        not left to a UNIQUE constraint, so the error names the clashing
        project rather than surfacing as a bare SQLite IntegrityError.

        `ensure_default_prospect` (default True): the Pit module's own
        `/pits/new` selector is keyed by Prospect, not by Project
        directly -- a project with zero prospects is invisible there no
        matter how correctly it was just initialised here. This is the
        one write path every route that creates/updates a project goes
        through, so leaving the default on guarantees "initialise a
        project -> it's immediately pickable in the Pit module," with
        no separate manual step, for every caller except the one that
        needs it off: `db/seed.py`'s own two-phase seeding (projects,
        then their real named prospects) passes False, since it is
        about to add a real prospect for each seeded project itself and
        a same-named placeholder would just be redundant clutter."""
        clash = self.conn.execute(
            "SELECT name FROM projects WHERE pit_prefix = ? AND name != ?", (pit_prefix, name)
        ).fetchone()
        if clash:
            raise RepositoryError(
                [ValidationError(field="pit_prefix", message=f"Code {pit_prefix!r} is already used by project {clash['name']!r}.")]
            )
        self.conn.execute(
            """INSERT INTO projects (name, pit_prefix, company, country, tenement_stage)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET
                   pit_prefix=excluded.pit_prefix, company=excluded.company,
                   country=excluded.country, tenement_stage=excluded.tenement_stage""",
            (name, pit_prefix, company, country, tenement_stage),
        )
        self.conn.commit()
        if ensure_default_prospect:
            self._ensure_default_prospect(name)

    def _ensure_default_prospect(self, project_name: str) -> None:
        has_one = self.conn.execute(
            "SELECT 1 FROM prospects WHERE project_name = ? LIMIT 1", (project_name,)
        ).fetchone()
        if not has_one:
            self.conn.execute(
                "INSERT OR IGNORE INTO prospects (name, project_name) VALUES (?, ?)", (project_name, project_name)
            )
            self.conn.commit()

    @_locked
    def list_projects(self, company: str | None = None, country: str | None = None) -> list[sqlite3.Row]:
        query = "SELECT * FROM projects"
        clauses, params = [], []
        if company is not None:
            clauses.append("company = ?")
            params.append(company)
        if country is not None:
            clauses.append("country = ?")
            params.append(country)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY name"
        return self.conn.execute(query, params).fetchall()

    @_locked
    def add_company(self, name: str) -> None:
        self.conn.execute("INSERT OR IGNORE INTO companies (name) VALUES (?)", (name,))
        self.conn.commit()

    @_locked
    def list_companies(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM companies ORDER BY name").fetchall()

    @_locked
    def set_project_tenement_stage(self, project_name: str, tenement_stage: str) -> None:
        self.conn.execute(
            "UPDATE projects SET tenement_stage = ? WHERE name = ?", (tenement_stage, project_name)
        )
        self.conn.commit()

    @_locked
    def delete_project(self, project_name: str) -> None:
        """Deletes the project and EVERY piece of data that belongs to
        it -- pits, their intervals and significant intercepts, their
        membership in any block, and any GIS layer catalogued for this
        project -- per the user's own explicit instruction that deleting
        a project renders all of its associated data obsolete with it.
        Blocks themselves are not deleted (a block can in principle span
        more than one project's pits), but are recomputed afterwards so
        a block that loses every one of its member pits does not keep a
        stale estimate around."""
        pit_ids = [r["pit_id"] for r in self.conn.execute(
            "SELECT pit_id FROM pits WHERE project = ?", (project_name,)
        ).fetchall()]
        affected_blocks: set[str] = set()
        for pit_id in pit_ids:
            affected_blocks.update(
                r["block_id"] for r in self.conn.execute(
                    "SELECT block_id FROM block_pits WHERE pit_id = ?", (pit_id,)
                ).fetchall()
            )
            self.conn.execute("DELETE FROM block_pits WHERE pit_id = ?", (pit_id,))
            self.conn.execute("DELETE FROM significant_intercepts WHERE pit_id = ?", (pit_id,))
            self.conn.execute("DELETE FROM intervals WHERE pit_id = ?", (pit_id,))
            self.conn.execute("DELETE FROM audit_log WHERE pit_id = ?", (pit_id,))
        self.conn.execute("DELETE FROM pits WHERE project = ?", (project_name,))
        self.conn.execute("DELETE FROM gis_layers WHERE project = ?", (project_name,))
        self.conn.execute("DELETE FROM prospects WHERE project_name = ?", (project_name,))
        self.conn.execute("DELETE FROM projects WHERE name = ?", (project_name,))
        self.conn.commit()
        for block_id in affected_blocks:
            self._recompute_block(block_id)

    @_locked
    def set_project_epsg_code(self, project_name: str, epsg_code: int) -> None:
        """The CRS the project's own EASTING/NORTHING/RL were surveyed in --
        set once, explicitly, by the geologist (see schema.sql's own
        comment on why this is never guessed from the coordinate
        magnitudes). Required before any Module 6 reprojection/draping."""
        self.conn.execute("UPDATE projects SET epsg_code = ? WHERE name = ?", (epsg_code, project_name))
        self.conn.commit()

    @_locked
    def get_project_epsg_code(self, project_name: str) -> int | None:
        row = self.conn.execute("SELECT epsg_code FROM projects WHERE name = ?", (project_name,)).fetchone()
        return row["epsg_code"] if row else None

    @_locked
    def add_prospect(self, name: str, project_name: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO prospects (name, project_name) VALUES (?, ?)", (name, project_name)
        )
        self.conn.commit()

    @_locked
    def list_prospects(self, project_name: str | None = None) -> list[sqlite3.Row]:
        if project_name:
            return self.conn.execute(
                "SELECT * FROM prospects WHERE project_name = ? ORDER BY name", (project_name,)
            ).fetchall()
        return self.conn.execute("SELECT * FROM prospects ORDER BY name").fetchall()

    @_locked
    def add_lookup_value(self, table: str, value: str) -> None:
        if table not in ("lookup_lithology", "lookup_color", "lookup_zone"):
            raise ValueError(f"not a lookup table: {table!r}")
        self.conn.execute(f"INSERT OR IGNORE INTO {table} (value) VALUES (?)", (value,))
        self.conn.commit()

    @_locked
    def list_lookup_values(self, table: str) -> list[str]:
        if table not in ("lookup_lithology", "lookup_color", "lookup_zone"):
            raise ValueError(f"not a lookup table: {table!r}")
        return [r["value"] for r in self.conn.execute(f"SELECT value FROM {table} ORDER BY value").fetchall()]

    # ------------------------------------------------------------------
    # Module 6: GIS layers -- geologist-uploaded vector/raster files, kept
    # as-is on disk (see schema.sql's own comment); this table is only the
    # catalogue core/mapping.py reads to know what's available to drape.
    # ------------------------------------------------------------------

    @_locked
    def add_gis_layer(self, layer: GisLayer) -> int:
        cur = self.conn.execute(
            """INSERT INTO gis_layers
                   (project, purpose, kind, file_path, display_name, epsg_code, geometry_type, uploaded_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                layer.project, layer.purpose, layer.kind, layer.file_path, layer.display_name,
                layer.epsg_code, layer.geometry_type, layer.uploaded_at.isoformat(),
            ),
        )
        self.conn.commit()
        return cur.lastrowid

    @_locked
    def list_gis_layers(self, project: str, purpose: str | None = None) -> list[GisLayer]:
        if purpose:
            rows = self.conn.execute(
                "SELECT * FROM gis_layers WHERE project = ? AND purpose = ? ORDER BY uploaded_at", (project, purpose)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM gis_layers WHERE project = ? ORDER BY uploaded_at", (project,)
            ).fetchall()
        return [_row_to_gis_layer(r) for r in rows]

    @_locked
    def get_gis_layer(self, layer_id: int) -> GisLayer | None:
        row = self.conn.execute("SELECT * FROM gis_layers WHERE id = ?", (layer_id,)).fetchone()
        return _row_to_gis_layer(row) if row else None

    @_locked
    def delete_gis_layer(self, layer_id: int) -> None:
        self.conn.execute("DELETE FROM gis_layers WHERE id = ?", (layer_id,))
        self.conn.commit()

    # ------------------------------------------------------------------
    # Geological repository module: country-level base geology layers.
    # ------------------------------------------------------------------

    @_locked
    def add_country_geology_layer(self, layer: CountryGeologyLayer) -> int:
        cur = self.conn.execute(
            """INSERT INTO country_geology_layers
                   (country, kind, file_path, display_name, epsg_code, geometry_type, uploaded_at)
               VALUES (?,?,?,?,?,?,?)""",
            (
                layer.country, layer.kind, layer.file_path, layer.display_name,
                layer.epsg_code, layer.geometry_type, layer.uploaded_at.isoformat(),
            ),
        )
        self.conn.commit()
        return cur.lastrowid

    @_locked
    def list_country_geology_layers(self, country: str) -> list[CountryGeologyLayer]:
        rows = self.conn.execute(
            "SELECT * FROM country_geology_layers WHERE country = ? ORDER BY uploaded_at", (country,)
        ).fetchall()
        return [_row_to_country_geology_layer(r) for r in rows]

    @_locked
    def delete_country_geology_layer(self, layer_id: int) -> None:
        self.conn.execute("DELETE FROM country_geology_layers WHERE id = ?", (layer_id,))
        self.conn.commit()

    # ------------------------------------------------------------------
    # Module 4B: geospatially-constrained MRE targets. A target's own
    # variogram fields and `estimated_at` stay NULL until
    # `save_target_estimation` runs at least once (see
    # core/mre_geospatial.py's `estimate_target`) -- a target can exist,
    # be referenced and re-run, long before it has a result.
    # ------------------------------------------------------------------

    @_locked
    def create_mre_target(self, target: MreTarget) -> None:
        self.conn.execute(
            """INSERT INTO mre_targets
                   (target_id, project, boundary_layer_id, dilution_pct, specific_gravity, created_at,
                    variogram_model_choice, block_size_m, max_search_radius_m, ga_population_size, ga_generations)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                target.target_id, target.project, target.boundary_layer_id,
                target.dilution_pct, target.specific_gravity, target.created_at.isoformat(),
                target.variogram_model_choice, target.block_size_m, target.max_search_radius_m,
                target.ga_population_size, target.ga_generations,
            ),
        )
        self.conn.commit()

    @_locked
    def update_mre_target_params(self, target_id: str, updates: dict) -> list[ValidationError]:
        """Edits a target's own INPUT settings for its next estimation
        run (never the fitted-output columns, which only
        `save_target_estimation` ever writes). Same "return a list of
        ValidationErrors, write nothing on any error" convention as
        `update_pit_header`.

        If this target already has a stored block model, changing ANY
        of these inputs invalidates it immediately (the block model on
        file was built from the OLD settings; leaving it in place next
        to new input settings would silently misrepresent which
        parameters actually produced it) -- the fitted-output columns
        and every `mre_target_blocks` row are wiped in the same
        transaction, the same "never leave inconsistent state" rule
        this app applies everywhere else (e.g. a block losing its only
        member pit via `delete_project_pits`). The geologist must
        explicitly re-run estimation to get a new result."""
        from core.mre_geospatial import (
            validate_block_size_m,
            validate_dilution_pct,
            validate_ga_config,
            validate_max_search_radius_m,
            validate_specific_gravity,
            validate_variogram_model_choice,
        )

        current = self.get_mre_target(target_id)
        if current is None:
            return [ValidationError(field="target_id", message=f"No such target {target_id!r}")]

        editable = {
            "dilution_pct", "specific_gravity", "variogram_model_choice",
            "block_size_m", "max_search_radius_m", "ga_population_size", "ga_generations",
        }
        unknown = set(updates) - editable
        if unknown:
            return [ValidationError(field=f, message=f"{f!r} is not an editable target parameter") for f in sorted(unknown)]

        validators = {
            "dilution_pct": validate_dilution_pct,
            "specific_gravity": validate_specific_gravity,
            "variogram_model_choice": validate_variogram_model_choice,
            "block_size_m": validate_block_size_m,
            "max_search_radius_m": validate_max_search_radius_m,
        }
        errors: list[ValidationError] = []
        for field, value in updates.items():
            if field in validators:
                try:
                    validators[field](value)
                except ValueError as exc:
                    errors.append(ValidationError(field=field, message=str(exc)))
        if "ga_population_size" in updates or "ga_generations" in updates:
            try:
                validate_ga_config(
                    updates.get("ga_population_size", current.ga_population_size),
                    updates.get("ga_generations", current.ga_generations),
                )
            except ValueError as exc:
                errors.append(ValidationError(field="ga_population_size", message=str(exc)))
        if errors:
            return errors

        set_clause = ", ".join(f"{f} = ?" for f in updates)
        params = list(updates.values()) + [target_id]
        self.conn.execute(f"UPDATE mre_targets SET {set_clause} WHERE target_id = ?", params)
        if current.estimated_at is not None:
            self.conn.execute("DELETE FROM mre_target_blocks WHERE target_id = ?", (target_id,))
            self.conn.execute(
                """UPDATE mre_targets
                       SET variogram_model = NULL, nugget = NULL, sill = NULL, range_m = NULL,
                           anisotropy_ratio = NULL, azimuth_deg = NULL, estimated_at = NULL
                     WHERE target_id = ?""",
                (target_id,),
            )
        self.conn.commit()
        return []

    @_locked
    def get_mre_target(self, target_id: str) -> MreTarget | None:
        row = self.conn.execute("SELECT * FROM mre_targets WHERE target_id = ?", (target_id,)).fetchone()
        return _row_to_mre_target(row) if row else None

    @_locked
    def list_mre_targets(self, project: str | None = None) -> list[MreTarget]:
        if project:
            rows = self.conn.execute(
                "SELECT * FROM mre_targets WHERE project = ? ORDER BY created_at", (project,)
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM mre_targets ORDER BY created_at").fetchall()
        return [_row_to_mre_target(r) for r in rows]

    @_locked
    def delete_mre_target(self, target_id: str) -> None:
        self.conn.execute("DELETE FROM mre_target_blocks WHERE target_id = ?", (target_id,))
        self.conn.execute("DELETE FROM mre_target_settings WHERE target_id = ?", (target_id,))
        self.conn.execute("DELETE FROM mre_targets WHERE target_id = ?", (target_id,))
        self.conn.commit()

    @_locked
    def save_target_estimation(self, target_id: str, variogram, blocks: list[MreTargetBlock]) -> None:
        """Overwrites this target's own block model wholesale (one row
        per 20x20m block) and records the variogram it was fitted
        against -- the same "recomputed in place, no stale separate
        report table" convention as `block_estimates` (Module 4)."""
        self.conn.execute("DELETE FROM mre_target_blocks WHERE target_id = ?", (target_id,))
        for b in blocks:
            self.conn.execute(
                """INSERT INTO mre_target_blocks
                       (target_id, block_x, block_y, block_size_m, grade_g_m3, diluted_grade_g_m3, kriging_variance,
                        n_samples_used, thickness_m, volume_m3, tonnage_t, resource_oz, classification, block_top_rl,
                        secondary_grades_json, au_eq_grade_g_m3, depth_m, n_holes, slope_of_regression,
                        kriging_efficiency, avg_distance_m, estimation_pass)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    b.target_id, b.block_x, b.block_y, b.block_size_m, b.grade_g_m3, b.diluted_grade_g_m3,
                    b.kriging_variance, b.n_samples_used, b.thickness_m, b.volume_m3, b.tonnage_t, b.resource_oz,
                    b.classification, b.block_top_rl,
                    json.dumps(b.secondary_grades_g_m3) if b.secondary_grades_g_m3 else None, b.au_eq_grade_g_m3,
                    b.depth_m, b.n_holes, b.slope_of_regression, b.kriging_efficiency, b.avg_distance_m,
                    b.estimation_pass,
                ),
            )
        self.conn.execute(
            """UPDATE mre_targets
                   SET variogram_model = ?, nugget = ?, sill = ?, range_m = ?,
                       anisotropy_ratio = ?, azimuth_deg = ?, estimated_at = ?
                 WHERE target_id = ?""",
            (
                variogram.model, variogram.nugget, variogram.sill, variogram.range_m,
                variogram.anisotropy_ratio, variogram.azimuth_deg, dt.datetime.now().isoformat(), target_id,
            ),
        )
        self.conn.commit()

    @_locked
    def get_mre_target_blocks(self, target_id: str) -> list[MreTargetBlock]:
        rows = self.conn.execute(
            "SELECT * FROM mre_target_blocks WHERE target_id = ? ORDER BY block_x, block_y, block_top_rl DESC",
            (target_id,)
        ).fetchall()
        return [_row_to_mre_target_block(r) for r in rows]

    @_locked
    def get_mre_target_settings(self, target_id: str) -> dict:
        """Live variography model, estimation settings and last-run summary of a target ({} when none)."""
        row = self.conn.execute(
            "SELECT settings_json FROM mre_target_settings WHERE target_id = ?", (target_id,)
        ).fetchone()
        return json.loads(row["settings_json"]) if row else {}

    @_locked
    def update_mre_target_settings(self, target_id: str, **sections) -> dict:
        """Replaces the given top-level sections ("variogram", "estimation", "run"); a value of None removes it."""
        current = self.get_mre_target_settings(target_id)
        for key, value in sections.items():
            if value is None:
                current.pop(key, None)
            else:
                current[key] = value
        self.conn.execute(
            "INSERT INTO mre_target_settings (target_id, settings_json) VALUES (?, ?) "
            "ON CONFLICT(target_id) DO UPDATE SET settings_json = excluded.settings_json",
            (target_id, json.dumps(current)),
        )
        self.conn.commit()
        return current

    # ------------------------------------------------------------------
    # Feature 2 -- pit-shell nested-floor config. Plain CRUD, no cascade
    # participation: a shell has no stored output of its own to go
    # stale (core/mre_geospatial.py's `build_target_shells` recomputes
    # it live, every time, from the target's current block model).
    # ------------------------------------------------------------------

    @_locked
    def add_mre_target_shell(self, target_id: str, cutoff_g_m3: float, colour_hex: str, label: str) -> None:
        self.conn.execute(
            "INSERT INTO mre_target_shells (target_id, cutoff_g_m3, colour_hex, label) VALUES (?,?,?,?)",
            (target_id, cutoff_g_m3, colour_hex, label),
        )
        self.conn.commit()

    @_locked
    def get_mre_target_shell(self, shell_id: int) -> MreTargetShell | None:
        row = self.conn.execute("SELECT * FROM mre_target_shells WHERE id = ?", (shell_id,)).fetchone()
        if row is None:
            return None
        return MreTargetShell(
            id=row["id"], target_id=row["target_id"], cutoff_g_m3=row["cutoff_g_m3"],
            colour_hex=row["colour_hex"], label=row["label"],
        )

    @_locked
    def list_mre_target_shells(self, target_id: str) -> list[MreTargetShell]:
        rows = self.conn.execute(
            "SELECT * FROM mre_target_shells WHERE target_id = ? ORDER BY cutoff_g_m3", (target_id,)
        ).fetchall()
        return [
            MreTargetShell(
                id=r["id"], target_id=r["target_id"], cutoff_g_m3=r["cutoff_g_m3"],
                colour_hex=r["colour_hex"], label=r["label"],
            )
            for r in rows
        ]

    @_locked
    def delete_mre_target_shell(self, shell_id: int) -> None:
        self.conn.execute("DELETE FROM mre_target_shells WHERE id = ?", (shell_id,))
        self.conn.commit()

    # ------------------------------------------------------------------
    # Feature 4a: AI assistant settings -- a project's own opt-in. No
    # row at all (the default for every project) is equivalent to a
    # disabled one; see core/ai_assistant.py's own `ai_assistant_enabled`.
    # ------------------------------------------------------------------

    @_locked
    def get_ai_settings(self, project: str) -> dict | None:
        row = self.conn.execute(
            "SELECT anthropic_api_key, model, enabled_at FROM project_ai_settings WHERE project = ?", (project,)
        ).fetchone()
        if row is None:
            return None
        return {"anthropic_api_key": row["anthropic_api_key"], "model": row["model"], "enabled_at": row["enabled_at"]}

    @_locked
    def save_ai_settings(self, project: str, api_key: str, model: str) -> None:
        """Pastes/replaces `project`'s own Anthropic API key and sets
        `enabled_at` to now -- saving a key IS the opt-in, there is no
        separate toggle to also flip. Never echoes the key back out;
        callers read it back only through `get_ai_settings` for the
        settings page's own masked display."""
        self.conn.execute(
            """INSERT INTO project_ai_settings (project, anthropic_api_key, model, enabled_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(project) DO UPDATE SET
                   anthropic_api_key = excluded.anthropic_api_key,
                   model = excluded.model,
                   enabled_at = excluded.enabled_at""",
            (project, api_key, model, dt.datetime.now().isoformat()),
        )
        self.conn.commit()

    @_locked
    def clear_ai_settings(self, project: str) -> None:
        """Removes `project`'s own row entirely -- back to the same
        disabled-by-default state a project that never opened its AI
        settings page is already in."""
        self.conn.execute("DELETE FROM project_ai_settings WHERE project = ?", (project,))
        self.conn.commit()

    # ------------------------------------------------------------------
    # Feature 4b: AI assistant chat -- conversations/messages, the
    # plan-review queue a mutating tool call is held in until the user
    # explicitly runs or cancels it, and the memory notes it may save.
    # See core/ai_assistant.py's own `run_conversation_turn`.
    # ------------------------------------------------------------------

    @_locked
    def create_ai_conversation(self, project: str, title: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO ai_conversations (project, title, created_at) VALUES (?, ?, ?)",
            (project, title, dt.datetime.now().isoformat()),
        )
        self.conn.commit()
        return cur.lastrowid

    @_locked
    def get_ai_conversation(self, conversation_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM ai_conversations WHERE id = ?", (conversation_id,)).fetchone()
        return None if row is None else dict(row)

    @_locked
    def list_ai_conversations(self, project: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM ai_conversations WHERE project = ? ORDER BY created_at DESC", (project,)
        ).fetchall()
        return [dict(r) for r in rows]

    @_locked
    def add_ai_message(self, conversation_id: int, role: str, content: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO ai_messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, dt.datetime.now().isoformat()),
        )
        self.conn.commit()
        return cur.lastrowid

    @_locked
    def list_ai_messages(self, conversation_id: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM ai_messages WHERE conversation_id = ? ORDER BY id", (conversation_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    @_locked
    def create_ai_pending_plan(self, conversation_id: int, plan_json: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO ai_pending_plans (conversation_id, plan_json, status, created_at) VALUES (?, ?, 'pending', ?)",
            (conversation_id, plan_json, dt.datetime.now().isoformat()),
        )
        self.conn.commit()
        return cur.lastrowid

    @_locked
    def get_ai_pending_plan(self, plan_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM ai_pending_plans WHERE id = ?", (plan_id,)).fetchone()
        return None if row is None else dict(row)

    @_locked
    def list_ai_pending_plans(self, conversation_id: int, status: str | None = None) -> list[dict]:
        if status is None:
            rows = self.conn.execute(
                "SELECT * FROM ai_pending_plans WHERE conversation_id = ? ORDER BY created_at", (conversation_id,)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM ai_pending_plans WHERE conversation_id = ? AND status = ? ORDER BY created_at",
                (conversation_id, status),
            ).fetchall()
        return [dict(r) for r in rows]

    @_locked
    def set_ai_pending_plan_status(self, plan_id: int, status: str) -> None:
        self.conn.execute("UPDATE ai_pending_plans SET status = ? WHERE id = ?", (status, plan_id))
        self.conn.commit()

    @_locked
    def create_ai_note(self, project: str, note: str) -> int:
        """Only ever called from a mutating tool's own handler, which
        itself is only ever run after the user has explicitly approved
        the queued plan that proposed it -- never on the assistant's
        own say-so (see `core.ai_assistant._tool_save_note`)."""
        cur = self.conn.execute(
            "INSERT INTO ai_project_notes (project, note, created_at) VALUES (?, ?, ?)",
            (project, note, dt.datetime.now().isoformat()),
        )
        self.conn.commit()
        return cur.lastrowid

    @_locked
    def list_ai_notes(self, project: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM ai_project_notes WHERE project = ? ORDER BY created_at DESC", (project,)
        ).fetchall()
        return [dict(r) for r in rows]

    @_locked
    def search_ai_messages(self, project: str, query: str) -> list[dict]:
        """Plain `LIKE` search over every message in every one of
        `project`'s own conversations -- no FTS5 dependency, consistent
        with this app's own "no extra moving parts for a feature this
        small" convention elsewhere."""
        rows = self.conn.execute(
            """SELECT m.* FROM ai_messages m
               JOIN ai_conversations c ON c.id = m.conversation_id
               WHERE c.project = ? AND m.content LIKE ?
               ORDER BY m.created_at DESC""",
            (project, f"%{query}%"),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Feature 8: named, reusable Analytics shape/grade/date filters
    # ("Subsets"). `f` is a `core.filtering.AnalyticsFilter` -- duck-
    # typed here (never imported) since `core.filtering` itself already
    # imports `Repository`, and importing it back here would be
    # circular. Stores the filter's own conditions, not a frozen pit-ID
    # list, so a saved subset still reflects pits logged after it was
    # saved.
    # ------------------------------------------------------------------

    @_locked
    def save_analytics_filter(self, project: str, name: str, f) -> int:
        self.conn.execute(
            """INSERT INTO analytics_saved_filters
                   (project, name, date_from, date_to, shape_kind, shape_id, grade_min, grade_max, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(project, name) DO UPDATE SET
                   date_from = excluded.date_from, date_to = excluded.date_to,
                   shape_kind = excluded.shape_kind, shape_id = excluded.shape_id,
                   grade_min = excluded.grade_min, grade_max = excluded.grade_max""",
            (
                project, name,
                f.date_from.isoformat() if f.date_from else None,
                f.date_to.isoformat() if f.date_to else None,
                f.shape_kind, f.shape_id, f.grade_min, f.grade_max,
                dt.datetime.now().isoformat(),
            ),
        )
        self.conn.commit()
        row = self.conn.execute(
            "SELECT id FROM analytics_saved_filters WHERE project = ? AND name = ?", (project, name)
        ).fetchone()
        return row["id"]

    @_locked
    def get_analytics_filter(self, filter_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM analytics_saved_filters WHERE id = ?", (filter_id,)).fetchone()
        return None if row is None else dict(row)

    @_locked
    def list_analytics_filters(self, project: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM analytics_saved_filters WHERE project = ? ORDER BY name", (project,)
        ).fetchall()
        return [dict(r) for r in rows]

    @_locked
    def delete_analytics_filter(self, filter_id: int) -> None:
        self.conn.execute("DELETE FROM analytics_saved_filters WHERE id = ?", (filter_id,))
        self.conn.commit()


def _row_to_gis_layer(row: sqlite3.Row) -> GisLayer:
    return GisLayer(
        id=row["id"], project=row["project"], purpose=row["purpose"], kind=row["kind"],
        file_path=row["file_path"], display_name=row["display_name"], epsg_code=row["epsg_code"],
        geometry_type=row["geometry_type"], uploaded_at=dt.datetime.fromisoformat(row["uploaded_at"]),
    )


def _row_to_country_geology_layer(row: sqlite3.Row) -> CountryGeologyLayer:
    return CountryGeologyLayer(
        id=row["id"], country=row["country"], kind=row["kind"], file_path=row["file_path"],
        display_name=row["display_name"], epsg_code=row["epsg_code"], geometry_type=row["geometry_type"],
        uploaded_at=dt.datetime.fromisoformat(row["uploaded_at"]),
    )


def _row_to_mre_target(row: sqlite3.Row) -> MreTarget:
    return MreTarget(
        target_id=row["target_id"], project=row["project"], boundary_layer_id=row["boundary_layer_id"],
        dilution_pct=row["dilution_pct"], specific_gravity=row["specific_gravity"],
        created_at=dt.datetime.fromisoformat(row["created_at"]),
        variogram_model=row["variogram_model"], nugget=row["nugget"], sill=row["sill"], range_m=row["range_m"],
        anisotropy_ratio=row["anisotropy_ratio"], azimuth_deg=row["azimuth_deg"],
        estimated_at=dt.datetime.fromisoformat(row["estimated_at"]) if row["estimated_at"] else None,
        variogram_model_choice=row["variogram_model_choice"], block_size_m=row["block_size_m"],
        max_search_radius_m=row["max_search_radius_m"], ga_population_size=row["ga_population_size"],
        ga_generations=row["ga_generations"],
    )


def _row_to_mre_target_block(row: sqlite3.Row) -> MreTargetBlock:
    return MreTargetBlock(
        target_id=row["target_id"], block_x=row["block_x"], block_y=row["block_y"],
        grade_g_m3=row["grade_g_m3"], diluted_grade_g_m3=row["diluted_grade_g_m3"],
        kriging_variance=row["kriging_variance"], n_samples_used=row["n_samples_used"],
        thickness_m=row["thickness_m"], volume_m3=row["volume_m3"], tonnage_t=row["tonnage_t"],
        resource_oz=row["resource_oz"], classification=row["classification"],
        block_size_m=row["block_size_m"], block_top_rl=row["block_top_rl"],
        secondary_grades_g_m3=json.loads(row["secondary_grades_json"]) if row["secondary_grades_json"] else {},
        au_eq_grade_g_m3=row["au_eq_grade_g_m3"],
        depth_m=_opt(row, "depth_m"), n_holes=_opt(row, "n_holes"),
        slope_of_regression=_opt(row, "slope_of_regression"), kriging_efficiency=_opt(row, "kriging_efficiency"),
        avg_distance_m=_opt(row, "avg_distance_m"), estimation_pass=_opt(row, "estimation_pass"),
    )


def _opt(row: sqlite3.Row, key: str):
    return row[key] if key in row.keys() else None
