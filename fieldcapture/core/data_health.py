"""
Feature 7 -- a per-project Data Health report: a consolidated field-QA
summary over data already in this app's own database.

This is deliberately NOT a duplicate of `core/validation.py`'s own
checks (interval chaining, Total-Depth consistency, negative Au
weights) -- `db.repository.Repository.save_interval` already runs
those at write time, for every write path including the historical
bulk importers (`core/bulk_import.py`), so there is nothing left in
the live database for a batch sweep to find there.

What this surfaces instead is workflow status this app has no other
single place for: pits still mid-logging, intervals still awaiting an
assay result, intervals missing a headpan count, and a pit whose own
declared status (`comments`) disagrees with what its own logged data
actually shows (e.g. marked "washing completed" with no Au weight
recorded on any interval yet).

Inspired (in plain-English concept only -- "a consolidated data-
quality summary for a project") by how GeoChem Explorer's own user
guide describes its "Data Health" window; nothing here ports its own
checks, which are built around multi-element lab detection limits and
censoring that simply do not apply to this app's single-analyte
(plus Feature 1's optional secondary analytes) alluvial workflow.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from db.repository import Repository

# `comments` values (core/validation.py's own COMMENTS_OPTIONS) that
# assert washing/assay is done for the pit.
_WASHED_COMMENTS = {"washing completed", "fully logged washed and rehabed"}
_NOT_WASHED_COMMENT = "logged but not washed"


@dataclass(frozen=True)
class PitDataHealthIssue:
    pit_id: str
    kind: str  # "incomplete" | "pending_assay" | "missing_headpan" | "status_mismatch"
    message: str


@dataclass(frozen=True)
class ProjectDataHealth:
    project: str
    n_pits: int
    n_incomplete_pits: int
    n_pending_assay_intervals: int
    n_pending_assay_pits: int
    n_missing_headpan_intervals: int
    n_status_mismatch_pits: int
    issues: list[PitDataHealthIssue] = field(default_factory=list)


def compute_project_data_health(repo: Repository, project: str) -> ProjectDataHealth:
    """Reads every pit this project already has and its own logged
    intervals -- no new schema, no new write path, purely an
    aggregation over what `save_interval`'s own cascade already keeps
    internally consistent."""
    pits = [p for p in repo.list_pits() if p.project == project]
    issues: list[PitDataHealthIssue] = []
    incomplete_pits: set[str] = set()
    pending_assay_pits: set[str] = set()
    status_mismatch_pits: set[str] = set()
    n_pending_assay_intervals = 0
    n_missing_headpan_intervals = 0

    for pit in pits:
        intervals = repo.get_intervals(pit.pit_id)

        if len(intervals) < pit.planned_intervals:
            incomplete_pits.add(pit.pit_id)
            issues.append(PitDataHealthIssue(
                pit_id=pit.pit_id, kind="incomplete",
                message=f"{len(intervals)} of {pit.planned_intervals} planned intervals logged so far",
            ))

        has_any_assay = False
        for iv in intervals:
            if iv.au_weight_g is None:
                n_pending_assay_intervals += 1
                pending_assay_pits.add(pit.pit_id)
            else:
                has_any_assay = True
            if iv.zone == "ORE" and iv.headpan_count is None:
                n_missing_headpan_intervals += 1
                issues.append(PitDataHealthIssue(
                    pit_id=pit.pit_id, kind="missing_headpan",
                    message=f"interval {iv.seq} ({iv.from_m:g}-{iv.to_m:g} m, zone ORE) has no headpan count recorded",
                ))

        if not intervals:
            continue  # nothing logged yet -- the "incomplete" issue above already says so

        if pit.comments in _WASHED_COMMENTS and not has_any_assay:
            status_mismatch_pits.add(pit.pit_id)
            issues.append(PitDataHealthIssue(
                pit_id=pit.pit_id, kind="status_mismatch",
                message=f"comments say {pit.comments!r} but no interval has an Au weight recorded yet",
            ))
        elif pit.comments == _NOT_WASHED_COMMENT and has_any_assay:
            status_mismatch_pits.add(pit.pit_id)
            issues.append(PitDataHealthIssue(
                pit_id=pit.pit_id, kind="status_mismatch",
                message=f"comments say {pit.comments!r} but an Au weight has already been recorded",
            ))

    return ProjectDataHealth(
        project=project,
        n_pits=len(pits),
        n_incomplete_pits=len(incomplete_pits),
        n_pending_assay_intervals=n_pending_assay_intervals,
        n_pending_assay_pits=len(pending_assay_pits),
        n_missing_headpan_intervals=n_missing_headpan_intervals,
        n_status_mismatch_pits=len(status_mismatch_pits),
        issues=issues,
    )
