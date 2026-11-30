"""
One-off historical backfill: reads `LOGGING_DATA_PURUNI_29NOV_Project.
xlsx!PITS DATA` (642 rows / 137 real pits -- the SAME sheet `core/
computations.py`'s formulas are verified against, bit-for-bit) and
writes it into this app's own SQLite schema via `db.repository.
Repository`'s normal `create_pit`/`save_interval` API -- the same write
path and the same real validation the Flask UI itself uses, not a bulk
`INSERT` that bypasses it. Also joins `PURUNI__3D_DATA_FORMAT_29NOV.
xlsx!COLLAR` by Pit ID for the two header fields `PITS DATA` never
captures at all (`Pit Condition`, `Type`).

Unlike the Asunafu import (`import_asunafu_historical.py`), `PITS DATA`
already carries real Lithology/Color/Zone/Au Weight/Recovery Remarks
per interval -- no placeholder needed for any of those; they're read
straight off the sheet, the same columns every other test in this repo
already verifies against. What this script DOES have to handle:

- **Pit-level header fields are not always on a pit's first row.**
  `PRN007` has Easting/Northing/RL/Total Depth/Project/Landform/Comments
  on its first row but Prospect/Logger/Date on its *second*; `PRN101`
  has everything on its first row except Easting, which is on its
  second. Scanning every one of a pit's rows for the first non-null
  value per field (rather than assuming row 1 has it all) recovers both
  completely -- only `PRN074` is left with a genuinely missing field
  (`Landform`, missing from every one of its rows) after that scan.
- **`PURUNI__3D_DATA_FORMAT_29NOV.xlsx!COLLAR`'s own `RL`/`TOTAL DEPTH/m`
  columns are corrupted for 6 real rows** (`PRN081`-`PRN086`): `RL`
  holds what should be `TOTAL DEPTH/m`'s value, and `TOTAL DEPTH/m`
  holds `Prospect`'s value (`"J87-1"`) -- a column-shift in this
  hand-reshaped sheet, confirmed by comparing against `PITS DATA`'s own
  (correct, already-verified) values for the same 6 pits. This is why
  `COLLAR` is used ONLY for `Pit Condition`/`Type`, never for Easting/
  Northing/RL/Total Depth/Prospect/Project -- `PITS DATA` alone already
  covers those completely (see the point above).
- **`COLLAR`'s own `Pit Condition` column holds the Logger's name
  instead of a real condition in 95 of 137 rows** -- the exact defect
  already documented in docs/DATA_ISSUES.md item 4. Any `Pit Condition`
  value that doesn't match `core.validation.PIT_CONDITION_OPTIONS`
  (after trimming) is left `None`, never written as a fabricated
  condition.
- **`Landform` has 11 distinct real values outside `LANDFORM_OPTIONS`**
  (`"Alluvium"`, `"Colluvium"`, `"Marshy Land"` and its spelling/
  whitespace variants, `"Hillside"`, `"Dam"`, two compound values with
  an extra clause after a semicolon, `"Bounding Hill Loop"`). The clear
  synonyms/typos (`Alluvium`->`alluvial`, `Colluvium`->`colluvial`,
  `Masrshy swamp`/`Marshy land`->`marshy land`, now a real
  `LANDFORM_OPTIONS` entry, added for this import) are normalised; a
  compound value's extra clause is appended to `comments` instead of
  silently dropped; anything else genuinely one-off (`Hillside`, `Dam`
  -- `DAM1`'s own landform, `Bounding Hill Loop`) is written verbatim
  rather than forced into the enum or guessed at, and flagged in the
  report.
- **`COMMENTS` has its own typo drift** (`"rehabded"`, `"rehab"` with
  no `"ed"`, `"completedand"`, `"ans pit"`) -- fixed the same
  deterministic way as `core.remarks_classifier._TYPO_FIXES`. A
  genuinely different situation (`"Logging not completed..."`) is left
  as-is, never forced to match the "completed" enum entry.
- `PRN089` has the exact same real defect already found and regression-
  tested for `tests/test_real_data_audit.py`: every one of its 4 rows
  logs `FROM = 0` instead of chaining. `save_interval`'s own
  `validate_interval_chain` check correctly rejects every row after the
  first (not just the second -- once a row is rejected, the chain it
  checks the next candidate against no longer includes it).
- 3 real pits (`PRN006`, `PRN039`, `PRN071`) have a declared `TOTAL
  DEPTH/m` that doesn't tally with their own logged `max(TO)` (item 11)
  -- imported with the sheet's own declared value, verbatim, so
  `would_exceed_max_depth` correctly rejects whichever interval
  overshoots it, same as it would for a live geologist's typo.
- `DAM1` (item 12) isn't `PRN`-prefixed despite being in the same
  `Puruni 3 Blocks` project as every other pit here -- no prefix
  validation happens at the `Repository`/schema layer, so this needs no
  special-casing at all; it imports exactly like any other pit.

Run as `python -m scripts.import_puruni_historical --db path/to.db`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import warnings
from pathlib import Path

from core.models import IntervalInput, PitHeader
from core.remarks_classifier import classify
from core.validation import LANDFORM_OPTIONS, PIT_CONDITION_OPTIONS, PIT_TYPE_OPTIONS
from db.repository import Repository, RepositoryError
from db.seed import seed_defaults
from scripts._import_report import ImportReport, PitImportResult

WORKBOOKS_DIR = Path(__file__).resolve().parent.parent / "data" / "workbooks"
PITS_DATA_WORKBOOK = WORKBOOKS_DIR / "LOGGING_DATA_PURUNI_29NOV_Project.xlsx"
COLLAR_WORKBOOK = WORKBOOKS_DIR / "PURUNI__3D_DATA_FORMAT_29NOV.xlsx"

MISSING_LANDFORM_PLACEHOLDER = "Not recorded (historical Puruni import)"

_HEADER_FIELDS: tuple[str, ...] = (
    "EASTING", "NORTHING", "RL", "TOTAL DEPTH/m", "Prospect", "Project",
    "Logger/Geologist", "Date", "Landform", "COMMENTS",
)

_LANDFORM_TYPO_FIXES: dict[str, str] = {
    "alluvium": "alluvial",
    "colluvium": "colluvial",
    "masrshy swamp": "marshy land",
}

_COMMENTS_TYPO_FIXES: tuple[tuple[str, str], ...] = (
    (r"rehabded", "rehabed"),
    (r"completedand", "completed and"),
    (r"\bans\b", "and"),
    (r"\brehab\b(?!ed)", "rehabed"),
)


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


def _merge_header_fields(pit_rows: list[dict]) -> dict:
    """Pit-level fields aren't always on a pit's first row (PRN007,
    PRN101) -- take the first non-null value for each field across ALL
    of the pit's rows, not just row 0."""
    return {field: next((r[field] for r in pit_rows if r[field] is not None), None) for field in _HEADER_FIELDS}


def _normalize_comments(raw: str) -> str:
    out = raw
    for pattern, fix in _COMMENTS_TYPO_FIXES:
        out = re.sub(pattern, fix, out, flags=re.IGNORECASE)
    return out


def _map_landform(raw: str, comments: str) -> tuple[str, str, bool]:
    """Returns (landform, possibly-annotated comments, matches_enum)."""
    stripped = raw.strip()
    key = stripped.lower()
    if ";" in key:
        base, _, annotation = key.partition(";")
        base = base.strip()
        if base in ("marshy land", "marshy land ".strip()):
            comments = f"{comments}; Landform note: {annotation.strip()}"
            return "marshy land", comments, True
    key = _LANDFORM_TYPO_FIXES.get(key, key)
    if key in LANDFORM_OPTIONS:
        return key, comments, True
    return stripped, comments, False  # genuinely one-off; written verbatim, flagged


def _map_pit_condition(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    return stripped if stripped in PIT_CONDITION_OPTIONS else None


def _map_pit_type(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    return stripped if stripped in PIT_TYPE_OPTIONS else None


def _build_pit_header(
    pit_id: str, pit_rows: list[dict], collar_row: dict | None, placeholders: list[str]
) -> PitHeader:
    merged = _merge_header_fields(pit_rows)

    landform_raw = merged["Landform"]
    comments_raw = merged["COMMENTS"]
    comments = _normalize_comments(comments_raw) if comments_raw else ""
    if landform_raw is None:
        landform = MISSING_LANDFORM_PLACEHOLDER
        placeholders.append(f"landform set to placeholder (missing on every row of {pit_id})")
    else:
        landform, comments, matched = _map_landform(landform_raw, comments)
        if not matched:
            placeholders.append(f"landform {landform!r} is real but outside LANDFORM_OPTIONS")

    pit_condition = _map_pit_condition(collar_row["Pit Condition"]) if collar_row else None
    if collar_row and collar_row["Pit Condition"] is not None and pit_condition is None:
        placeholders.append("pit_condition left unset (COLLAR's value is the logger's name, not a real condition)")
    pit_type = _map_pit_type(collar_row["Type "]) if collar_row else None

    date_val = merged["Date"]
    if isinstance(date_val, dt.datetime):
        pit_date = date_val.date()
    elif isinstance(date_val, int):
        # 5 real rows (PRN015/016/017/018/023) have this cell formatted as a
        # plain number in the source workbook, not a date, so openpyxl
        # returns the raw Excel serial day count instead of a datetime.
        # Excel's epoch is 1899-12-30 (not 1900-01-01), to match its own
        # (incorrect) treatment of 1900 as a leap year.
        pit_date = dt.date(1899, 12, 30) + dt.timedelta(days=date_val)
        placeholders.append(f"date converted from an unformatted Excel serial number ({date_val}) to {pit_date}")
    else:
        pit_date = date_val

    return PitHeader(
        pit_id=pit_id,
        project=merged["Project"],
        prospect=merged["Prospect"],
        max_depth_m=float(merged["TOTAL DEPTH/m"]),
        planned_intervals=len(pit_rows),
        easting=float(merged["EASTING"]),
        northing=float(merged["NORTHING"]),
        rl=float(merged["RL"]),
        logger=merged["Logger/Geologist"],
        date=pit_date,
        landform=landform,
        comments=comments or "Not recorded (historical Puruni import)",
        pit_condition=pit_condition,
        pit_type=pit_type,
    )


def _build_intervals(pit_id: str, pit_rows: list[dict], placeholders: list[str]) -> list[IntervalInput]:
    ordered = sorted(pit_rows, key=lambda r: r["FROM"])
    intervals = []
    for seq, row in enumerate(ordered, start=1):
        remarks = row["Recovery REMARKS"]
        headpan = row["No. of Headpan"]
        color = row["COLOR"]
        if color is None:
            # 4 real rows across the whole dataset (PRN002, PRN093, PRN094,
            # PRN110) have no COLOR recorded at all, unlike every other row.
            color = "Not recorded (historical Puruni import)"
            placeholders.append(f"color set to placeholder on interval seq {seq} ({row['FROM']:g}-{row['TO']:g} m)")
        intervals.append(
            IntervalInput(
                pit_id=pit_id,
                seq=seq,
                from_m=float(row["FROM"]),
                to_m=float(row["TO"]),
                lithology=row["LITHOLOGY"],
                color=color,
                zone=row["ZONE"],
                description=row["DESCRIPTION"],
                headpan_count=int(headpan) if headpan is not None else None,
                au_weight_g=row["Au WEIGHT (g)"],
                recovery_remarks=classify(remarks).canonical_id if remarks else None,
            )
        )
    return intervals


def import_puruni_historical(
    repo: Repository,
    pits_data_workbook: Path = PITS_DATA_WORKBOOK,
    collar_workbook: Path = COLLAR_WORKBOOK,
) -> ImportReport:
    seed_defaults(repo)  # idempotent (INSERT OR IGNORE) -- the real Project/Prospect/lookup rows, prefixes included

    pits_rows = _load_sheet_rows(pits_data_workbook, "PITS DATA")
    collar_rows = _load_sheet_rows(collar_workbook, "COLLAR")
    collar_by_pit = {r["PIT ID"]: r for r in collar_rows}

    pit_rows_by_id: dict[str, list[dict]] = {}
    for row in pits_rows:
        pit_rows_by_id.setdefault(row["PIT ID"], []).append(row)

    report = ImportReport(
        title="Puruni historical import report",
        generated_by="scripts/import_puruni_historical.py",
    )
    for pit_id, pit_rows in pit_rows_by_id.items():
        result = PitImportResult(pit_id=pit_id, total_intervals=len(pit_rows))
        report.pits.append(result)

        try:
            pit = _build_pit_header(pit_id, pit_rows, collar_by_pit.get(pit_id), result.placeholders_used)
            repo.create_pit(pit)
        except (RepositoryError, ValueError, TypeError) as exc:
            result.create_error = str(exc)
            continue
        result.created = True

        for interval in _build_intervals(pit_id, pit_rows, result.placeholders_used):
            errors = repo.save_interval(interval)
            if errors:
                result.rejected_intervals.append((interval.seq, "; ".join(e.message for e in errors)))
            else:
                result.imported_intervals += 1

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="Path to the SQLite database to import into")
    parser.add_argument("--pits-data-workbook", default=str(PITS_DATA_WORKBOOK))
    parser.add_argument("--collar-workbook", default=str(COLLAR_WORKBOOK))
    parser.add_argument("--report", default=None, help="Optional path to write the Markdown import report to")
    args = parser.parse_args()

    repo = Repository(args.db)
    try:
        report = import_puruni_historical(repo, Path(args.pits_data_workbook), Path(args.collar_workbook))
    finally:
        repo.close()

    rendered = report.render_markdown()
    print(rendered)
    if args.report:
        Path(args.report).write_text(rendered)


if __name__ == "__main__":
    main()
