# Bulk pit data upload module

A reusable, web-UI-driven generalisation of the two one-off historical
import scripts (`scripts/import_puruni_historical.py`,
`scripts/import_asunafu_historical.py`, both left untouched -- this is
a separate, new code path, not a rewrite of either). Built in direct
response to the explicit request: upload a "parent complete or
sufficient project data" workbook, specify the company and the exact
project name, and have every pit/interval synchronise automatically
with every other module (Significant Intersections, Blocks/MRE,
Geospatial MRE).

## What it is

`core/bulk_import.py`'s `parse_and_import_workbook` reads one uploaded
workbook (the `PITS DATA` sheet shape -- `core/export_excel.py`'s own
`PITS_DATA_HEADERS` is the canonical column list `core/computations.
py`'s formulas were verified against cell-by-cell) and writes every pit
and interval it finds through `db.repository.Repository`'s normal
`create_pit`/`update_pit_header`/`save_interval` API -- the **same**
write path, and the same reactive recompute cascade, manual single-pit
capture through the Flask UI already uses. That is what makes "this
data synchronises with all pertinent modules" true for free: Module 3
(significant intercepts), Module 4 (block estimates, once a geologist
assigns a pit to a block), and Module 4B (point-in-polygon pit
filtering for geospatial MRE) all already read straight off the same
`pits`/`intervals`/`significant_intercepts` tables `save_interval`
keeps correctly computed -- nothing here bypasses that cascade with a
raw bulk `INSERT`.

Reached from the "Bulk Import" page (nav bar), or `/bulk-import` /
`core.bulk_import.parse_and_import_workbook` directly.

## Company and project are specified explicitly, never inferred

Real field workbooks' own `Project`/`Prospect` columns are typo-ridden
-- the real reference workbook alone has "Puruni 3 Blocks" spelled six
different ways across its own rows, and a blank cell in both columns on
some rows. The geologist therefore types the company and the **exact**
project name on the upload form itself; the sheet's own `Project`/
`Prospect` columns are never used to decide which project a row
belongs to (a per-row `Prospect` value, trimmed, is still used to
assign that pit to the right Prospect within the chosen project, with a
flag if a pit's own rows disagree with each other about which).

- If the named project doesn't exist yet, it is created (company,
  country, and a Pit ID prefix -- typed or auto-suggested via
  `core/project_setup.py`'s `suggest_project_code` -- same as the
  Projects page's own flow).
- If it already exists, the upload is filed into it. A company mismatch
  (the project already has a DIFFERENT company on file) is refused
  outright, not silently overwritten -- type the exact existing company
  name, or use a different project name.

## Idempotent re-upload -- the "ongoing campaign" requirement

Uploading a bigger or updated version of the same project's workbook
later does not duplicate or reject existing pits: a Pit ID already in
the database has its header fields updated (`update_pit_header`) and
its intervals re-written by `seq` (`save_interval`'s own upsert), same
as if a geologist had edited that pit by hand. This module only ever
ADDS or UPDATES data; it never deletes a previously-imported interval
that a later, smaller upload simply doesn't mention.

## The Au Weight 0.0025 g placeholder rule

Per the explicit request, verbatim: *"where the gold value is blank...
automatically fill it with 0.0025; if the gold assay column is also
0.0000, fill it with 0.0025 too... to ensure no interval... is left
blank or 0.0000, as this trait would not allow the data to be used for
any meaningful resource estimation works."*

**This is a deliberate exception, scoped to this one import path.**
Everywhere else in this app (`core/validation.py`'s own
`validate_au_weight`), a blank Au Weight ("not yet assayed") and a
literal `0.0000` ("assayed, confirmed nil") are two genuinely different
states, and stay that way for manual single-interval capture. Bulk-
imported data that is missing or exactly zero gets the synthetic
`0.0025 g` placeholder instead, specifically so Module 3's own
`is_fully_assayed` check treats the pit as ready and computes a real
significant intercept immediately -- which Module 4/4B then read.

**`0.0025 g` is never a real assay result.** Every substitution is
counted (`total_au_weight_autofilled`, shown prominently on the import
results page, never buried) and this file exists specifically so no one
mistakes a resource number built from one for a lab-confirmed grade.
Any Significant Intersection, block estimate, or geospatially-kriged
target that includes an auto-filled interval needs a qualified
Competent Person's review before being relied on for a real decision --
the same honesty convention `core/mre_report.py`'s own `JORC_DISCLAIMER`
already follows for a similar "this number needs human review"
situation.

## Scope and honest limitations

- One workbook, one sheet (`PITS DATA` by name, configurable). No
  companion `COLLAR`-sheet join -- `Pit Condition`/`Type` are therefore
  never set by this path (they stay `None`, same as a pit with no
  COLLAR match in the one-off historical scripts). That enrichment
  stays specific to `scripts/import_puruni_historical.py`, which
  already handles it for that one project's own second workbook.
- A row missing its own `FROM`/`TO`, or a pit missing `EASTING`/
  `NORTHING` on every one of its own rows, is skipped (flagged in the
  per-pit report) rather than guessed at -- a fabricated coordinate
  would be actively misleading for Module 6/4B's own geospatial work.
- Every other missing-but-required field (`LITHOLOGY`, `COLOR`, `ZONE`,
  `Logger/Geologist`, `Landform`, `COMMENTS`, `Date`, `RL`, `TOTAL
  DEPTH/m`) gets a clearly-labelled placeholder, flagged per pit/row,
  never silently invented -- the same "surface data issues, never
  silently fix" convention this app follows everywhere
  (`docs/DATA_ISSUES.md`).
- Interval chaining (FROM/TO) and the Total Depth consistency rule are
  enforced exactly as they are for manual capture -- a row that would
  violate either is rejected by the normal `save_interval` validation,
  counted in the per-pit report, never silently coerced into passing.
