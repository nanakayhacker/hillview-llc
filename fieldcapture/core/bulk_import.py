"""
Bulk pit data upload module -- a reusable, web-UI-driven generalisation
of the two one-off historical import scripts (`scripts/
import_puruni_historical.py`, `scripts/import_asunafu_historical.py`).
Those two stay exactly as they are (zero risk to already-verified,
already-shipped code); this module is a SEPARATE, general-purpose path
for any geologist-supplied workbook shaped like `core/export_excel.py`'s
`PITS_DATA_HEADERS` (the `PITS DATA` sheet shape `core/computations.py`'s
own formulas were verified against cell-by-cell).

Per the user's own explicit request: a geologist uploads a "parent
complete or sufficient project data" workbook and TYPES the company
name and the exact project name themselves (never inferred from the
sheet's own `Project`/`Prospect` columns, which are typo-ridden in real
data -- "Puruni 3 Blocks" appears six different ways in one real file).
Every pit this parses is written through `db.repository.Repository`'s
own normal `create_pit`/`update_pit_header`/`save_interval` API -- the
SAME write path (and the same reactive recompute cascade: Module 3's
significant intercepts, Module 4's block estimates, Module 4B's point-
in-polygon pit filtering) manual single-pit capture already uses. That
is what makes "synchronises with all pertinent modules, callable for
MRE estimation" true for free: nothing here duplicates or bypasses the
cascade with a raw bulk INSERT.

**Idempotent re-upload** ("if subsequent data would be added... as that
project campaign is ongoing"): a Pit ID already in the database is
UPDATED (header fields via `update_pit_header`, intervals via
`save_interval`'s own upsert keyed on `(pit_id, seq)`), never duplicated
or rejected outright. A pit's intervals are only ever added to or
overwritten by seq number here -- an upload with FEWER rows for a pit
than a previous upload does NOT delete that pit's previously-imported
intervals beyond the new row count; this module only grows data, it
never deletes on a geologist's behalf.

**The Au Weight 0.0025 g auto-fill rule**, per the user's own explicit
instruction, verbatim: "where the gold value is blank... automatically
fill it with 0.0025; if the gold assay column is also 0.0000, fill it
with 0.0025 too... to ensure no interval... is left blank or 0.0000, as
this trait would not allow the data to be used for any meaningful
resource estimation works." This is a deliberate, requested exception
to `core.validation.validate_au_weight`'s own general rule elsewhere in
this app (blank = "not yet assayed", 0.0000 = "assayed, nil" -- two
genuinely distinct states, preserved everywhere else): bulk-imported
data that is missing or zero gets a SYNTHETIC PLACEHOLDER value instead,
specifically so Module 3 (`is_fully_assayed`) immediately treats the
pit as ready and computes a real significant intercept, which Module 4/
4B then read. This is NEVER a real assay result -- every substitution
is counted (`PitImportResult.au_weight_autofilled`,
`ImportReport.total_au_weight_autofilled`) and surfaced prominently in
the import results, never buried, and `docs/BULK_PIT_DATA_IMPORT.md`
spells out in plain language that any grade/resource number downstream
of an auto-filled interval needs a qualified Competent Person's review
before being relied on -- the same honesty convention
`core/mre_report.py`'s own `JORC_DISCLAIMER` already uses for a
similar "this number needs human review" situation.

Scope, stated once here rather than silently assumed: this module reads
ONE workbook (the `PITS DATA` shape) with no companion `COLLAR`-sheet
join -- `Pit Condition`/`Type` are therefore never set by this path
(they stay `None`, exactly as they would for a pit with no COLLAR
match in the one-off historical scripts). That COLLAR-join enrichment
stays specific to `scripts/import_puruni_historical.py`, which already
handles it for that one project's own second workbook.
"""
from __future__ import annotations

import datetime as dt
import warnings
from pathlib import Path

from core.import_report import ImportReport, PitImportResult
from core.models import IntervalInput, PitHeader
from core.project_setup import normalize_country, suggest_project_code, validate_country, validate_project_code
from core.remarks_classifier import classify
from core.validation import LANDFORM_OPTIONS
from db.repository import Repository, RepositoryError

# The user's own explicit placeholder value -- see this module's own
# docstring for the full honesty caveat. Never a real assay result.
AU_WEIGHT_PLACEHOLDER_G = 0.0025

PLACEHOLDER_NOTE = "Not recorded (bulk import)"

# Columns this parser cannot proceed without -- if any is missing from
# the uploaded sheet's own header row, the whole import is refused up
# front (naming exactly which), rather than guessing column positions
# or failing confusingly deep inside row processing.
REQUIRED_COLUMNS: tuple[str, ...] = (
    "PIT ID", "FROM", "TO", "LITHOLOGY", "COLOR", "ZONE",
    "No. of Headpan", "Au WEIGHT (g)", "EASTING", "NORTHING",
)
# Present in the real reference workbook (core/export_excel.py's
# PITS_DATA_HEADERS) but handled gracefully (a documented placeholder,
# flagged) if a geologist's own workbook happens to be missing one.
OPTIONAL_COLUMNS: tuple[str, ...] = (
    "DESCRIPTION", "Recovery REMARKS", "Landform", "COMMENTS", "RL",
    "TOTAL DEPTH/m", "Prospect", "Logger/Geologist", "Date",
)

# Same deterministic typo fixes already proven against the real Puruni
# workbook in scripts/import_puruni_historical.py -- harmless, general
# synonyms for any other project's data too, not something that assumes
# a specific project.
_LANDFORM_TYPO_FIXES: dict[str, str] = {
    "alluvium": "alluvial",
    "colluvium": "colluvial",
    "masrshy swamp": "marshy land",
    "marshy land": "marshy land",
}


def _load_sheet_rows(file_path: str | Path, sheet_name: str) -> tuple[list[str], list[dict]]:
    import openpyxl

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(file_path, data_only=True)
    if sheet_name not in wb.sheetnames:
        raise ValueError(f"no sheet named {sheet_name!r} in this workbook -- found: {wb.sheetnames}")
    ws = wb[sheet_name]
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    rows = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        record = dict(zip(headers, row))
        if record.get("PIT ID") is None:
            continue
        rows.append(record)
    return headers, rows


def _merge_header_fields(pit_rows: list[dict], fields: tuple[str, ...]) -> dict:
    """Pit-level header fields are not always on a pit's own first row
    (a real, verified defect in the reference workbook -- see
    scripts/import_puruni_historical.py's own docstring) -- take the
    first non-null value for each field across ALL of a pit's rows."""
    out = {}
    for field_name in fields:
        out[field_name] = next(
            (r[field_name] for r in pit_rows if r.get(field_name) not in (None, "")), None
        )
    return out


def _map_landform(raw: str) -> tuple[str, bool]:
    key = raw.strip().lower()
    key = _LANDFORM_TYPO_FIXES.get(key, key)
    if key in LANDFORM_OPTIONS:
        return key, True
    return raw.strip(), False  # genuinely one-off; written verbatim, flagged -- never forced into the enum


def _as_date(raw: object, placeholders: list[str]) -> dt.date:
    if isinstance(raw, dt.datetime):
        return raw.date()
    if isinstance(raw, dt.date):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        # An unformatted Excel serial day count (confirmed as a real,
        # recurring case in the reference workbook) -- Excel's epoch is
        # 1899-12-30, to match its own (incorrect) 1900-leap-year bug.
        computed = dt.date(1899, 12, 30) + dt.timedelta(days=int(raw))
        placeholders.append(f"date converted from an unformatted Excel serial number ({raw}) to {computed}")
        return computed
    placeholders.append("date missing from every one of this pit's own rows -- set to today's date as a placeholder")
    return dt.date.today()


def _normalize_au_weight(raw: object) -> tuple[float, bool]:
    """Returns (value, was_autofilled). Blank (None) OR exactly 0 (int
    or float, not a real small-but-nonzero assay) is replaced with the
    synthetic placeholder -- see this module's own docstring for why."""
    if raw is None:
        return AU_WEIGHT_PLACEHOLDER_G, True
    if isinstance(raw, bool):
        return AU_WEIGHT_PLACEHOLDER_G, True
    if isinstance(raw, (int, float)) and float(raw) == 0.0:
        return AU_WEIGHT_PLACEHOLDER_G, True
    try:
        return round(float(raw), 4), False
    except (TypeError, ValueError):
        return AU_WEIGHT_PLACEHOLDER_G, True


def _ensure_project(
    repo: Repository, project_name: str, company: str | None, country: str | None, pit_prefix: str | None
) -> str | None:
    """Returns an error message, or None on success. Reuses an existing
    project of this exact name (refusing a real company mismatch rather
    than silently re-filing it under a different owner); creates a new
    one, with `pit_prefix` given or suggested (`core.project_setup.
    suggest_project_code`), if it doesn't exist yet."""
    existing = next((r for r in repo.list_projects() if r["name"] == project_name), None)
    if existing is not None:
        if company and existing["company"] and company != existing["company"]:
            return (
                f"Project {project_name!r} already exists under company {existing['company']!r} -- refusing to "
                f"re-file it under {company!r}. Use the exact existing company name, or a different project name."
            )
        if company and not existing["company"]:
            # Filling in a company this project never had, never overwriting one it already did.
            repo.add_company(company)
            repo.add_project(
                project_name, existing["pit_prefix"], company=company,
                country=existing["country"] or country, tenement_stage=existing["tenement_stage"],
            )
        return None

    prefix = (pit_prefix or suggest_project_code(project_name)).strip().upper()
    code_error = validate_project_code(prefix)
    if code_error:
        return code_error
    normalized_country = None
    if country:
        country_error = validate_country(country)
        if country_error:
            return country_error
        normalized_country = normalize_country(country)
    if company:
        repo.add_company(company)
    try:
        repo.add_project(project_name, prefix, company=company, country=normalized_country)
    except RepositoryError as exc:
        return str(exc)
    return None


def _ensure_prospect(repo: Repository, pit_rows: list[dict], project_name: str, placeholders: list[str]) -> str:
    values = {str(r["Prospect"]).strip() for r in pit_rows if r.get("Prospect") not in (None, "")}
    if not values:
        return project_name  # ensure_default_prospect (Repository.add_project) already created one of this name
    if len(values) > 1:
        placeholders.append(f"multiple distinct Prospect values found ({sorted(values)}) -- used the first")
    prospect = sorted(values)[0] if len(values) > 1 else next(iter(values))
    if prospect != project_name:
        repo.add_prospect(prospect, project_name)
    return prospect


def _build_pit_header(
    pit_id: str, project_name: str, pit_rows: list[dict], placeholders: list[str]
) -> PitHeader | str:
    """Returns a PitHeader, or an error string if a hard-required field
    (a real spatial coordinate) is missing from every one of this pit's
    own rows -- never guessed at (a fabricated Easting/Northing would be
    actively misleading for Module 6/4B's own geospatial work)."""
    merged = _merge_header_fields(
        pit_rows, ("EASTING", "NORTHING", "RL", "TOTAL DEPTH/m", "Logger/Geologist", "Date", "Landform", "COMMENTS")
    )

    for coord in ("EASTING", "NORTHING"):
        if merged[coord] is None:
            return f"{coord} missing from every one of this pit's own rows -- cannot place it, skipped"

    rl = merged["RL"]
    if rl is None:
        rl = 0.0
        placeholders.append("RL missing from every row -- set to 0.0 as a placeholder")

    max_depth = merged["TOTAL DEPTH/m"]
    if max_depth is None:
        max_depth = max((r["TO"] for r in pit_rows if r.get("TO") is not None), default=0.0)
        placeholders.append(f"TOTAL DEPTH/m missing -- derived from this pit's own logged max(TO) = {max_depth:g}")

    logger = merged["Logger/Geologist"] or PLACEHOLDER_NOTE
    if merged["Logger/Geologist"] is None:
        placeholders.append("Logger/Geologist missing from every row -- placeholder used")

    pit_date = _as_date(merged["Date"], placeholders)

    landform_raw = merged["Landform"]
    if landform_raw is None:
        landform = PLACEHOLDER_NOTE
        placeholders.append("Landform missing from every row -- placeholder used")
    else:
        landform, matched = _map_landform(str(landform_raw))
        if not matched:
            placeholders.append(f"Landform {landform!r} is real but outside LANDFORM_OPTIONS -- written verbatim")

    comments = str(merged["COMMENTS"]).strip() if merged["COMMENTS"] else PLACEHOLDER_NOTE
    if merged["COMMENTS"] is None:
        placeholders.append("COMMENTS missing from every row -- placeholder used")

    return PitHeader(
        pit_id=pit_id,
        project=project_name,
        prospect=project_name,  # overwritten by the caller once _ensure_prospect runs
        max_depth_m=float(max_depth),
        planned_intervals=len(pit_rows),
        easting=float(merged["EASTING"]),
        northing=float(merged["NORTHING"]),
        rl=float(rl),
        logger=str(logger),
        date=pit_date,
        landform=landform,
        comments=comments,
    )


def _build_intervals(pit_id: str, pit_rows: list[dict], placeholders: list[str]) -> tuple[list[IntervalInput], int]:
    """Returns (intervals, au_weight_autofill_count). Rows missing their
    own FROM or TO are skipped outright (flagged) -- there is no safe
    way to place an interval in the depth sequence without them."""
    usable_rows = []
    for row in pit_rows:
        if row.get("FROM") is None or row.get("TO") is None:
            placeholders.append("a row with no FROM/TO was skipped -- cannot place it in the depth sequence")
            continue
        usable_rows.append(row)

    ordered = sorted(usable_rows, key=lambda r: r["FROM"])
    intervals: list[IntervalInput] = []
    autofilled = 0
    for seq, row in enumerate(ordered, start=1):
        lithology = row.get("LITHOLOGY") or PLACEHOLDER_NOTE
        if row.get("LITHOLOGY") is None:
            placeholders.append(f"LITHOLOGY missing on interval seq {seq} -- placeholder used")
        color = row.get("COLOR") or PLACEHOLDER_NOTE
        if row.get("COLOR") is None:
            placeholders.append(f"COLOR missing on interval seq {seq} -- placeholder used")
        zone = row.get("ZONE") or PLACEHOLDER_NOTE
        if row.get("ZONE") is None:
            placeholders.append(f"ZONE missing on interval seq {seq} -- placeholder used")

        headpan = row.get("No. of Headpan")
        remarks = row.get("Recovery REMARKS")
        au_weight, was_autofilled = _normalize_au_weight(row.get("Au WEIGHT (g)"))
        if was_autofilled:
            autofilled += 1

        intervals.append(
            IntervalInput(
                pit_id=pit_id, seq=seq, from_m=float(row["FROM"]), to_m=float(row["TO"]),
                lithology=str(lithology), color=str(color), zone=str(zone),
                description=row.get("DESCRIPTION"),
                headpan_count=int(headpan) if isinstance(headpan, (int, float)) and not isinstance(headpan, bool) else None,
                au_weight_g=au_weight,
                recovery_remarks=classify(remarks).canonical_id if remarks else None,
            )
        )
    return intervals, autofilled


def parse_and_import_workbook(
    repo: Repository,
    file_path: str | Path,
    project_name: str,
    company: str | None = None,
    country: str | None = None,
    pit_prefix: str | None = None,
    sheet_name: str = "PITS DATA",
) -> ImportReport:
    """The one public entry point. Writes every pit/interval found
    through the normal Repository API (create_pit/update_pit_header/
    save_interval) -- see this module's own docstring for the full
    design rationale (write-path reuse, idempotent re-upload, the Au
    Weight placeholder rule)."""
    report = ImportReport(
        title=f"Bulk pit data import -- {project_name}",
        generated_by="core.bulk_import.parse_and_import_workbook",
        project=project_name, company=company,
    )

    try:
        headers, rows = _load_sheet_rows(file_path, sheet_name)
    except (ValueError, KeyError) as exc:
        report.project_error = f"could not read this workbook: {exc}"
        return report

    missing = [c for c in REQUIRED_COLUMNS if c not in headers]
    if missing:
        report.project_error = f"this sheet is missing required column(s): {missing}"
        return report

    project_error = _ensure_project(repo, project_name, company, country, pit_prefix)
    if project_error:
        report.project_error = project_error
        return report

    pit_rows_by_id: dict[str, list[dict]] = {}
    for row in rows:
        pit_rows_by_id.setdefault(str(row["PIT ID"]).strip(), []).append(row)

    for pit_id, pit_rows in pit_rows_by_id.items():
        result = PitImportResult(pit_id=pit_id, total_intervals=len(pit_rows))
        report.pits.append(result)

        pit_or_error = _build_pit_header(pit_id, project_name, pit_rows, result.placeholders_used)
        if isinstance(pit_or_error, str):
            result.create_error = pit_or_error
            continue
        pit = pit_or_error
        pit.prospect = _ensure_prospect(repo, pit_rows, project_name, result.placeholders_used)

        existing = repo.get_pit(pit_id)
        if existing is None:
            try:
                repo.create_pit(pit)
            except (RepositoryError, ValueError, TypeError) as exc:
                result.create_error = str(exc)
                continue
            result.created = True
        else:
            if existing.project != project_name:
                result.create_error = (
                    f"Pit ID {pit_id!r} already exists under project {existing.project!r} -- "
                    f"refusing to re-file it under {project_name!r}"
                )
                continue
            errors = repo.update_pit_header(
                pit_id,
                {
                    "easting": pit.easting, "northing": pit.northing, "rl": pit.rl, "logger": pit.logger,
                    "date": pit.date, "landform": pit.landform, "comments": pit.comments,
                },
            )
            if errors:
                # update_pit_header is all-or-nothing: an error here means NONE of the
                # header fields below were written, not a partial update.
                result.placeholders_used.append(
                    "header fields NOT updated: " + "; ".join(e.message for e in errors)
                )
            else:
                result.updated = True

        intervals, autofilled = _build_intervals(pit_id, pit_rows, result.placeholders_used)
        result.au_weight_autofilled = autofilled
        for interval in intervals:
            errors = repo.save_interval(interval)
            if errors:
                result.rejected_intervals.append((interval.seq, "; ".join(e.message for e in errors)))
            else:
                result.imported_intervals += 1

    return report
