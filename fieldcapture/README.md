# FieldCapture -- Alluvial Gold Exploration Data Capture, Curation, Synthesis & Automation

Replaces the field-notebook-then-Excel workflow: a geologist captures pit
logging data once, through validated dropdown-driven forms, with every
derived column computed live instead of by spreadsheet formula. Built as
one Python/Flask application, intended to run identically on Windows
(packaged as a `.exe`) and Android (packaged as an APK) -- see
`docs/` and the project plan for the packaging phases, not yet built.

## Quick start (dev)

```bash
pip install -r requirements.txt
python -m webapp.app
```

Open `http://127.0.0.1:5000`. Data is stored in `fieldcapture.db`
(SQLite, created next to this README on first run) unless you pass a
different path to `create_app()`.

## Run the tests

```bash
pytest -q
```

51 tests, most of them golden tests replaying real rows from the five
workbooks in `data/workbooks/` through the engine and asserting
bit-for-bit agreement with their own cached values, or reproducing the
exact behaviour of a real worked example (the PRN001/Block 1A figures) by
hand before trusting the code.

## What's where

```
core/                 deterministic engines -- no arithmetic anywhere else
  computations.py      Module 1: the PITS DATA formula set
  validation.py        interval chaining, Total Depth check, Au Weight rule,
                        fixed dropdown enumerations
  remarks_classifier.py Recovery Remarks -> canonical taxonomy
  pit_summary.py        Module 2: per-pit rollup
  intercepts.py         Module 3: automatic significant-intersection compositing
  mre.py                Module 4: block resource estimation
  models.py             shared dataclasses
db/
  schema.sql            SQLite schema
  repository.py         the reactive recompute cascade (the one place writes happen)
  seed.py                starting reference data (projects, prospects, lookups)
webapp/
  app.py                the Flask app -- the entire UI, on every platform
  templates/, static/
data/workbooks/         the real source workbooks, committed as test fixtures
docs/
  DATA_ISSUES.md         real defects found in the source workbooks, fixed not reproduced
  RECOVERY_REMARKS_TAXONOMY.md  full audit trail of the text-classification mapping
tests/
```

## Design rules this codebase holds itself to

1. No arithmetic in a route handler or a template -- every number comes
   from a `core/` function.
2. No silent data correction -- a defect found in a source workbook is
   documented in `docs/DATA_ISSUES.md` and fixed in the engine, never
   quietly carried forward (and never claimed to be reproduced when it
   deliberately wasn't -- see `core/intercepts.py`'s own docstring).
3. Reactive, not batch -- Module 3 and Module 4 recompute automatically
   the moment the data they depend on changes; there is no "regenerate
   report" button anywhere in this app.
4. Every claim about a formula is checked against the real workbook's own
   formula text and cached values, not inferred from a column label.
