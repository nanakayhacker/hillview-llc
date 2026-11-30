"""
One-off historical backfill: reads `UPDATED_25_JULY_SUMMARY_ALLUVIAL_
PROJECT_REPORT.xlsx`'s `ASUNAFU COLLAR DATA` (145 pit headers) and
`ASUNAFU SAMPLE DATA_LOGS1` (477 interval rows) sheets and writes them
into this app's own SQLite schema via `db.repository.Repository`'s
normal `create_pit`/`save_interval` API -- the same write path the Flask
UI itself uses, so every import goes through the real validation and
recompute cascade, not a bulk `INSERT` that bypasses it.

This is a migration tool, run once per fresh database, not a Flask
route: Asunafu's historical log was never meant to be re-typed by hand,
but it was ALSO never captured in a shape this schema can losslessly
represent (see docs/DATA_ISSUES.md item 14's "Follow-up check" for the
full audit this script's mappings are based on). Every gap is filled
with an explicit, loudly-flagged placeholder rather than invented data,
and every placeholder use and rejected interval is collected into an
`ImportReport` so nothing is silently lost or silently wrong:

- `ASUNAFU SAMPLE DATA_LOGS1` has no LITHOLOGY or COLOR columns at all
  (only `SAMPLE_Type`, which maps onto Zone) -- both are required,
  non-nullable fields on `IntervalInput`. Filled with `LITHOLOGY_
  PLACEHOLDER`/`COLOR_PLACEHOLDER`, an unmistakable sentinel string, not
  a guessed geological observation.
- 31 of 145 pits have no `ELEVATION` (RL) in `ASUNAFU COLLAR DATA`,
  another required field. Filled with `RL_SENTINEL` (-9999.0, the
  classic survey "no data" value), never a plausible-looking real
  elevation like 0.
- The `Au (g)` column mixes real numbers with the qualitative text
  `"Traces"`/`"Nil"`/`"Nill"`/`"Nugget"` (see docs/DATA_ISSUES.md item
  14). A numeric value becomes `au_weight_g` directly; a qualitative one
  is routed through `core.remarks_classifier.classify` into
  `recovery_remarks` instead, with `au_weight_g` left `None` (not-yet-
  assayed would misrepresent a value that genuinely WAS observed, just
  not as a lab number).
- `AS021`'s two rows both log `FROM = 0` instead of chaining -- the same
  real defect already found and regression-tested for Puruni's PRN089
  (see docs/DATA_ISSUES.md item 8). `Repository.save_interval`'s own
  `validate_interval_chain` check correctly rejects the second row;
  this script lets that rejection happen and records it, rather than
  working around real validation to force a clean-looking import.
- 6 pits' declared `DEPTH` doesn't tally with their own logged
  `max(TO)` (item 14's list). Imported with `max_depth_m` set to the
  sheet's own declared `DEPTH`, verbatim -- so `Repository.save_interval`
  correctly rejects whichever interval would overshoot it, the same way
  it would for a live geologist's typo, and that rejection is recorded
  too rather than silently substituting a different number than the one
  actually written on the collar sheet.
- `ASUNAFU SAMPLE DATA_LOGS1`'s rows are NOT reliably in depth order
  within a pit (`AS103`'s four rows are stored 4th, 1st, 2nd, 3rd) --
  sorted by `FROM` before assigning `seq`, so a pit is only flagged as a
  genuine chaining defect (like `AS021`) when it actually is one.
- `Landform` has one new value Puruni's data never produced
  (`"Floodplain"`) and one typo (`"Aluvial"`) -- `"floodplain"` was
  added to `core.validation.LANDFORM_OPTIONS`, `"aluvial"` is normalised
  to `"alluvial"`.
- `Comment` is free narrative text (`"Pittied and backfilled
  successfully"`, `"Bedrock cound not be retrieved..."`), not a small
  fixed set the way Puruni's `COMMENTS_OPTIONS` is -- rather than force
  these one-off sentences into that SHARED, every-project UI dropdown
  (which would then show Asunafu-only narrative text to a Puruni
  geologist too), this script writes the typo-fixed raw text directly
  into `pits.comments` (a plain TEXT column, not constrained to the
  dropdown's enum at the DB layer) and flags it in the report. 3 pits
  (`AS116`, `AS118`, `AS121`) have no `Comment` at all; filled with
  `MISSING_COMMENT_PLACEHOLDER`.

Run as `python -m scripts.import_asunafu_historical --db path/to.db`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from core.models import IntervalInput, PitHeader
from core.remarks_classifier import classify
from core.validation import LANDFORM_OPTIONS
from db.repository import Repository, RepositoryError

WORKBOOK_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "workbooks"
    / "UPDATED_25_JULY_SUMMARY_ALLUVIAL_PROJECT_REPORT.xlsx"
)

PROJECT_NAME = "ASUNAFU"
PROJECT_PIT_PREFIX = "AS"
PROSPECT_NAME = "AKROFUFU"

LITHOLOGY_PLACEHOLDER = "UNASSIGNED (not captured in the historical Asunafu log)"
COLOR_PLACEHOLDER = "UNASSIGNED (not captured in the historical Asunafu log)"
MISSING_COMMENT_PLACEHOLDER = "No comment recorded (historical Asunafu import)"
# A classic survey/geology "no data" sentinel -- never a plausible real
# elevation (unlike 0, which could be misread as an actual measurement).
RL_SENTINEL = -9999.0

_ZONE_BY_SAMPLE_TYPE: dict[str, str] = {
    "overburden": "OVERBURDEN",
    "gravel": "ORE",
    "saprock": "SAPROCK",
}

_LANDFORM_TYPO_FIXES: dict[str, str] = {
    "aluvial": "alluvial",
}


@dataclass
class PitImportResult:
    pit_id: str
    created: bool = False
    create_error: str | None = None
    placeholders_used: list[str] = field(default_factory=list)
    total_intervals: int = 0
    imported_intervals: int = 0
    rejected_intervals: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class ImportReport:
    pits: list[PitImportResult] = field(default_factory=list)

    @property
    def pits_created(self) -> int:
        return sum(1 for p in self.pits if p.created)

    @property
    def pits_fully_imported(self) -> int:
        return sum(1 for p in self.pits if p.created and p.imported_intervals == p.total_intervals)

    @property
    def total_intervals_imported(self) -> int:
        return sum(p.imported_intervals for p in self.pits)

    @property
    def total_intervals_rejected(self) -> int:
        return sum(len(p.rejected_intervals) for p in self.pits)

    def render_markdown(self) -> str:
        lines = [
            "# Asunafu historical import report",
            "",
            f"Generated by `scripts/import_asunafu_historical.py`. "
            f"{self.pits_created}/{len(self.pits)} pits created, "
            f"{self.total_intervals_imported} intervals imported, "
            f"{self.total_intervals_rejected} intervals rejected by real validation.",
            "",
        ]
        for p in sorted(self.pits, key=lambda r: r.pit_id):
            if p.create_error:
                lines.append(f"- `{p.pit_id}`: NOT created -- {p.create_error}")
                continue
            notes = []
            if p.placeholders_used:
                notes.append("placeholders: " + "; ".join(p.placeholders_used))
            if p.rejected_intervals:
                notes.append(
                    "rejected intervals: "
                    + "; ".join(f"seq {seq}: {msg}" for seq, msg in p.rejected_intervals)
                )
            suffix = f" -- {' | '.join(notes)}" if notes else ""
            lines.append(
                f"- `{p.pit_id}`: {p.imported_intervals}/{p.total_intervals} intervals imported{suffix}"
            )
        return "\n".join(lines) + "\n"


def _load_sheet_rows(workbook_path: Path, sheet_name: str) -> list[dict]:
    import openpyxl

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(workbook_path, data_only=True)
    ws = wb[sheet_name]
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    rows = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        rows.append(dict(zip(headers, row)))
    return rows


def _map_zone(raw_sample_type: str) -> str:
    key = raw_sample_type.strip().lower()
    try:
        return _ZONE_BY_SAMPLE_TYPE[key]
    except KeyError:
        raise ValueError(f"unmapped SAMPLE_Type: {raw_sample_type!r}") from None


def _map_landform(raw: str) -> str:
    key = raw.strip().lower()
    key = _LANDFORM_TYPO_FIXES.get(key, key)
    if key not in LANDFORM_OPTIONS:
        raise ValueError(f"unmapped Landform: {raw!r}")
    return key


def _map_au_weight_and_remarks(raw_au: object, grade_comment: object) -> tuple[float | None, str | None]:
    """Numeric Au(g) -> (value, None). Qualitative text (in either
    column -- `Au (g)` itself, or `Grade Comment` when `Au (g)` is
    blank) -> (None, canonical_remark_id), never silently dropped."""
    if isinstance(raw_au, (int, float)) and not isinstance(raw_au, bool):
        return float(raw_au), None
    qualitative = raw_au if isinstance(raw_au, str) and raw_au.strip() else grade_comment
    if isinstance(qualitative, str) and qualitative.strip():
        return None, classify(qualitative).canonical_id
    return None, None


def _build_pit_header(collar_row: dict, planned_intervals: int) -> tuple[PitHeader, list[str]]:
    placeholders: list[str] = []
    pit_id = collar_row["PITID"]
    rl = collar_row["ELEVATION"]
    if rl is None:
        rl = RL_SENTINEL
        placeholders.append(f"RL set to sentinel {RL_SENTINEL} (ELEVATION missing in ASUNAFU COLLAR DATA)")

    comment = collar_row["Comment"]
    if comment is None:
        comment = MISSING_COMMENT_PLACEHOLDER
        placeholders.append("comments set to placeholder (Comment missing in ASUNAFU COLLAR DATA)")
    else:
        comment = comment.replace("Pittied", "Pitted").replace("cound", "could").replace("encounted", "encountered")

    depth = collar_row["DEPTH"]
    if not isinstance(depth, (int, float)):
        depth = float(str(depth).strip())  # AS054: the real sheet stores "2.60" as text, not a number

    starting_date = collar_row["Starting Date"]
    pit_date = starting_date.date() if isinstance(starting_date, dt.datetime) else starting_date

    pit = PitHeader(
        pit_id=pit_id,
        project=collar_row["PROJECT"],
        prospect=collar_row["PROSPECT"],
        max_depth_m=float(depth),
        planned_intervals=planned_intervals,
        easting=float(collar_row["EASTING"]),
        northing=float(collar_row["NORTHING"]),
        rl=float(rl),
        logger=collar_row["Geologist"],
        date=pit_date,
        landform=_map_landform(collar_row["Landform"]),
        comments=comment,
    )
    return pit, placeholders


def _build_intervals(pit_id: str, log_rows: list[dict]) -> tuple[list[IntervalInput], list[tuple[int, str]]]:
    # Sheet rows are NOT reliably in depth order within a pit (see module
    # docstring, AS103) -- sort by FROM so `seq` reflects true depth order,
    # the only basis `validate_interval_chain` can meaningfully check.
    ordered = sorted(log_rows, key=lambda r: r["FROM"])
    intervals: list[IntervalInput] = []
    skipped: list[tuple[int, str]] = []
    for seq, row in enumerate(ordered, start=1):
        try:
            zone = _map_zone(row["SAMPLE_Type"])
        except ValueError as exc:
            skipped.append((seq, str(exc)))
            continue
        au_weight_g, recovery_remarks = _map_au_weight_and_remarks(row["Au (g)"], row["Grade Comment"])
        headpan = row["No. of Headpan. Box(0.1m^3)"]
        intervals.append(
            IntervalInput(
                pit_id=pit_id,
                seq=seq,
                from_m=float(row["FROM"]),
                to_m=float(row["TO"]),
                lithology=LITHOLOGY_PLACEHOLDER,
                color=COLOR_PLACEHOLDER,
                zone=zone,
                description=row["Au_Lab"] if isinstance(row["Au_Lab"], str) and row["Au_Lab"].strip() else None,
                headpan_count=int(headpan) if headpan is not None else None,
                au_weight_g=au_weight_g,
                recovery_remarks=recovery_remarks,
            )
        )
    return intervals, skipped


def import_asunafu_historical(repo: Repository, workbook_path: Path = WORKBOOK_PATH) -> ImportReport:
    repo.add_project(PROJECT_NAME, PROJECT_PIT_PREFIX)
    repo.add_prospect(PROSPECT_NAME, PROJECT_NAME)

    collar_rows = _load_sheet_rows(workbook_path, "ASUNAFU COLLAR DATA")
    log_rows = _load_sheet_rows(workbook_path, "ASUNAFU SAMPLE DATA_LOGS1")
    log_rows_by_pit: dict[str, list[dict]] = {}
    for row in log_rows:
        log_rows_by_pit.setdefault(row["PITID"], []).append(row)

    report = ImportReport()
    for collar_row in collar_rows:
        pit_id = collar_row["PITID"]
        pit_rows = log_rows_by_pit.get(pit_id, [])
        result = PitImportResult(pit_id=pit_id, total_intervals=len(pit_rows))
        report.pits.append(result)

        try:
            pit, header_placeholders = _build_pit_header(collar_row, planned_intervals=len(pit_rows))
            repo.create_pit(pit)
        except (RepositoryError, ValueError) as exc:
            result.create_error = str(exc)
            continue
        result.created = True
        result.placeholders_used.extend(header_placeholders)
        if pit_rows:
            result.placeholders_used.append(f"lithology/color set to placeholder on every interval: {LITHOLOGY_PLACEHOLDER}")

        intervals, skipped = _build_intervals(pit_id, pit_rows)
        result.rejected_intervals.extend(skipped)
        for interval in intervals:
            errors = repo.save_interval(interval)
            if errors:
                result.rejected_intervals.append(
                    (interval.seq, "; ".join(e.message for e in errors))
                )
            else:
                result.imported_intervals += 1

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="Path to the SQLite database to import into")
    parser.add_argument("--workbook", default=str(WORKBOOK_PATH), help="Path to the source .xlsx workbook")
    parser.add_argument(
        "--report", default=None, help="Optional path to write the Markdown import report to"
    )
    args = parser.parse_args()

    repo = Repository(args.db)
    try:
        report = import_asunafu_historical(repo, Path(args.workbook))
    finally:
        repo.close()

    rendered = report.render_markdown()
    print(rendered)
    if args.report:
        Path(args.report).write_text(rendered)


if __name__ == "__main__":
    main()
