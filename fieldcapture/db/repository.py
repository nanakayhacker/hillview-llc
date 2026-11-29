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
from pathlib import Path

from core.computations import compute_interval, compute_pit_aggregates, is_fully_assayed
from core.intercepts import compute_pit_intercepts
from core.mre import compute_block_estimate
from core.models import Block, BlockEstimate, IntervalInput, PitHeader, SignificantIntercept
from core.validation import (
    ValidationError,
    check_total_depth_consistency,
    duplicate_pit_id_error,
    validate_au_weight,
    validate_interval_chain,
    would_exceed_max_depth,
)

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class RepositoryError(Exception):
    def __init__(self, errors: list[ValidationError]):
        self.errors = errors
        super().__init__("; ".join(e.message for e in errors))


class Repository:
    def __init__(self, path: str = ":memory:"):
        import sqlite3

        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_PATH.read_text())

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------
    # Pits
    # ------------------------------------------------------------------

    def create_pit(self, pit: PitHeader) -> None:
        if self.get_pit(pit.pit_id) is not None:
            raise RepositoryError([duplicate_pit_id_error(pit.pit_id)])
        self.conn.execute(
            """INSERT INTO pits (pit_id, project, prospect, max_depth_m, planned_intervals,
                   easting, northing, rl, logger, date, landform, comments, pit_condition, pit_type, status)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                pit.pit_id, pit.project, pit.prospect, pit.max_depth_m, pit.planned_intervals,
                pit.easting, pit.northing, pit.rl, pit.logger, pit.date.isoformat(),
                pit.landform, pit.comments, pit.pit_condition, pit.pit_type, pit.status,
            ),
        )
        self.conn.commit()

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
        )

    def get_pit_aggregates(self, pit_id: str) -> tuple[float | None, float | None, float | None]:
        row = self.conn.execute(
            "SELECT pit_washed_grade_g_m3, pit_block_grade_g_m3, bulk_block_grade_g_t FROM pits WHERE pit_id=?",
            (pit_id,),
        ).fetchone()
        if row is None:
            return None, None, None
        return row["pit_washed_grade_g_m3"], row["pit_block_grade_g_m3"], row["bulk_block_grade_g_t"]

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
            self.conn.execute("DELETE FROM significant_intercepts WHERE pit_id = ?", (pit_id,))
            self.conn.commit()

        for block_id in self._blocks_containing(pit_id):
            self._recompute_block(block_id)

    def _recompute_intercepts(self, pit_id: str, intervals: list[IntervalInput]) -> None:
        intercepts = compute_pit_intercepts(pit_id, intervals)
        self.conn.execute("DELETE FROM significant_intercepts WHERE pit_id = ?", (pit_id,))
        for i, ic in enumerate(intercepts):
            self.conn.execute(
                """INSERT INTO significant_intercepts
                       (pit_id, idx, from_m, to_m, total_thickness_m, average_grade_g_m3)
                   VALUES (?,?,?,?,?,?)""",
                (pit_id, i, ic.from_m, ic.to_m, ic.total_thickness_m, ic.average_grade_g_m3),
            )
        self.conn.commit()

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
    # Blocks (Module 4) -- block definition, Area and Density are the
    # geologist's own placeholders, set here and never recomputed.
    # ------------------------------------------------------------------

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

    def assign_pit_to_block(self, block_id: str, pit_id: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO block_pits (block_id, pit_id) VALUES (?,?)", (block_id, pit_id)
        )
        self.conn.commit()
        self._recompute_block(block_id)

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

    def get_block_estimate(self, block_id: str) -> BlockEstimate | None:
        row = self.conn.execute("SELECT * FROM block_estimates WHERE block_id = ?", (block_id,)).fetchone()
        if row is None:
            return None
        return BlockEstimate(
            block_id=row["block_id"], average_grade_g_m3=row["average_grade_g_m3"],
            average_thickness_m=row["average_thickness_m"], volume_m3=row["volume_m3"],
            tonnage_t=row["tonnage_t"], resource_oz=row["resource_oz"],
            recoverable_90pct_oz=row["recoverable_90pct_oz"],
        )

    def _recompute_block(self, block_id: str) -> None:
        block = self.get_block(block_id)
        if block is None:
            return
        pit_intercepts = {pid: self.get_intercepts(pid) for pid in block.pit_ids}
        estimate = compute_block_estimate(block, pit_intercepts)
        if estimate is None:
            self.conn.execute("DELETE FROM block_estimates WHERE block_id = ?", (block_id,))
        else:
            self.conn.execute(
                """INSERT INTO block_estimates
                       (block_id, average_grade_g_m3, average_thickness_m, volume_m3, tonnage_t,
                        resource_oz, recoverable_90pct_oz, updated_at)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(block_id) DO UPDATE SET
                       average_grade_g_m3=excluded.average_grade_g_m3,
                       average_thickness_m=excluded.average_thickness_m,
                       volume_m3=excluded.volume_m3, tonnage_t=excluded.tonnage_t,
                       resource_oz=excluded.resource_oz, recoverable_90pct_oz=excluded.recoverable_90pct_oz,
                       updated_at=excluded.updated_at""",
                (
                    block_id, estimate.average_grade_g_m3, estimate.average_thickness_m, estimate.volume_m3,
                    estimate.tonnage_t, estimate.resource_oz, estimate.recoverable_90pct_oz,
                    dt.datetime.now(dt.timezone.utc).isoformat(),
                ),
            )
        self.conn.commit()
