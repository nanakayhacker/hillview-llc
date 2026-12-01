# Known defects in the source workbooks -- found, fixed, never silently reproduced

Same house rule as `amop/`'s own `docs/AMOP_MCP_SPEC.md` corrections: a
defect found while reverse-engineering a real formula is documented here
and corrected in the new engine, never quietly carried forward.

## 1. `UPDATED_25_JULY_SUMMARY_ALLUVIAL_PROJECT_REPORT.xlsx!UPDATED SUMMARY` -- `Nil in Gravels` always evaluates to 0

The real formula is:

```
=COUNTIFS('ASUNAFU SAMPLE DATA_LOGS1'!A:A, A3,
          'ASUNAFU SAMPLE DATA_LOGS1'!E:E, "Nil",      <- should be "Gravel"
          'ASUNAFU SAMPLE DATA_LOGS1'!L:L, "",
          'ASUNAFU SAMPLE DATA_LOGS1'!K:K, "Traces")    <- should be "Nil"
```

It filters the material-type column (`E`) for the literal text `"Nil"`
(never a real material type -- SAMPLE_Type values are Overburden/Gravel/
Saprock) and the gold-flag column (`K`) for `"Traces"` instead of `"Nil"`.
Compare the pattern used by the other three counts in the same sheet
(`Traces In Gravels`, `Traces in Saprock`, `Nil in Saprock`), all of which
correctly filter `E` for the material and `K` for the qualitative flag --
`Nil in Gravels` is the one broken copy. `core/pit_summary.py`
implements the clearly-intended logic (material = Gravel/ORE AND flag =
Nil) instead.

## 2. `subs_A-MRE_15July2026.xlsx` -- inconsistent gram-to-troy-ounce constant

`Used_EST.!Minable (Oz)` divides by `31.1`; `raw_Sub Block Resources!
TOTAL RESOURCE (Ounces)` divides by `31`. Neither is the correct value
(`31.1034768`). `core/mre.py` uses the correct constant everywhere.

## 3. `subs_A-MRE_15July2026.xlsx` -- block grade/thickness wired by hardcoded cell position

`raw_Sub Block Resources!AVE. GRADE (g/m³)` and `!AVE. THICKNESS (m)` are
literal cross-sheet references to a specific row number in `raw_Sub
Block Grades` (e.g. `='raw_Sub Block Grades'!E10`), not a lookup by Block
ID. Insert or delete a row anywhere above it in either sheet and the link
silently points at the wrong block, with no error. `core/mre.py` joins on
a real `block_id` key instead.

## 4. `PURUNI__3D_DATA_FORMAT_29NOV.xlsx!COLLAR` -- `Pit Condition` sometimes holds the logger's name instead

Several real rows have `"John Owusu Konduah"` / `"Frank Oti-Boah"`
(with spacing typos) in the `Pit Condition` column, where every other row
holds an actual condition description (`"Gravely unit realised"`, etc.).
A column-mapping data-entry defect, excluded from the canonical
`PIT_CONDITION_OPTIONS` dropdown rather than folded into it.

## 5. `13072026_Significant_Intersections.xlsx` vs. `LOGGING_DATA_PURUNI_29NOV_Project.xlsx` -- two different volume conventions for the same physical interval

`13072026_Significant_Intersections.xlsx`'s row-level `Grade (g/m³)` is
`Weight(g) / "Measured Volume (m3)"`, where Measured Volume is its own
column -- for PRN001's 0.6-1.2 m interval it is a flat `1.1 m3`.
`LOGGING_DATA_PURUNI_29NOV_Project.xlsx!PITS DATA`'s own `Box Volume (m³)`
formula (`headpans * 0.1 / 8`) gives `1.5375 m3` for that same interval
(123 headpans). These do not agree, and it's a real methodology
difference between two of the user's own files, not a transcription typo
(the two numbers aren't close). `core/intercepts.py` (Module 3) uses
Module 1's own Box-Volume-derived grade consistently, so a freshly
computed significant intercept will not always reproduce the historical
file's number for the same pit -- it reproduces the *algorithm*
(zone-boundary stop, bridging, cutoff), verified against the real file's
observable behaviour, on this system's own single source of truth.
Flagging this now rather than quietly picking one convention to match
the other without saying so.

## 6. `subs_A-MRE_15July2026.xlsx!raw_Sub Block Resources` -- a units mismatch, not just the wrong constant

`TOTAL RESOURCE (Ounces) = TONNAGE * AVE. GRADE (g/m³) / 31`. `AVE. GRADE`
is grams **per cubic metre**, not grams per tonne -- multiplying it by a
*tonnage* figure (`VOLUME * DENSITY`) rather than the *volume* figure is
dimensionally wrong, and inflates the result by roughly the block's own
density factor (at density 1.5 t/m3, that's a ~50% overstatement, not a
rounding-level difference). `Used_EST.!Minable (Oz)` gets this right
(`VOLUME * GRADE / 31.1`, grade x volume = grams, directly). `core/
mre.py` follows `Used_EST.`'s dimensionally correct shape, with the
constant from #2 fixed too, and does not reproduce `raw_Sub Block
Resources`'s tonnage-based version.

## 7. `LOGGING_DATA_PURUNI_29NOV_Project.xlsx!SELECTORS` -- header typo

The real header row reads `LITHOOGY` (missing an "L"), not `LITHOLOGY`.
Cosmetic, not a data or formula defect -- noted for completeness since
`core/export_excel.py` corrects it rather than reproducing it, same as
every other divergence in this document.

## Full-dataset audit (every one of the 137 real Puruni pits, not just the handful already golden-tested)

Items 1-7 above came from reverse-engineering individual formulas. The
items below came from a second pass: running every real pit's rows
through `core/computations.py`, `core/validation.py`, and
`core/intercepts.py`, and classifying every one of the 201 distinct real
`Recovery REMARKS` values, to see what a full sweep turns up that a
handful of worked examples wouldn't. Regression-guarded in
`tests/test_real_data_audit.py`.

### 8. `PRN089` -- every interval's FROM is logged as 0, never chained

All four of PRN089's rows have `FROM = 0` (`0-0.3`, `0-0.8`, `0-1.3`,
`0-1.7`) instead of chaining `FROM[i] = TO[i-1]` the way every other one
of the 136 other real Puruni pits does. The workbook's own per-row
formulas (THICKNESS, Box Volume, etc.) were built on these same `FROM=0`
values, so they come out as *cumulative depth from surface* for that
row, not that row's own layer thickness/volume/grade -- e.g. its SAPROLITE
row's logged "thickness" is 1.7 m (its own `TO`), not the ~0.4 m the
layer actually is. This is exactly the failure mode `validate_interval_
chain` exists to catch; it does.

### 9. `PRN071` rows 5-6 -- Box Volume (and everything downstream of it) references the *next* row's headpan count

A classic spreadsheet row-insertion drag error: rows 5 and 6's cached Box
Volume/Bank Volume/Block Au/grade cells were computed from the
*following* row's `No. of Headpan`, not their own (row 5 shows a Box
Volume matching row 6's headpan count; row 6 shows one matching row 7's).
Row 7, the last one, is the only one of the three still wired correctly.
`core/computations.py` always uses each row's own headpan count, so it
does not reproduce rows 5-6's buggy cached values.

### 10. `PRN093` rows 3-5 -- THICKNESS is anchored to the wrong row instead of dragging

Rows 3-5's cached THICKNESS values equal `(this row's TO) - (row 2's TO,
1.3 m)` -- a cumulative-since-the-GRAVEL-zone-started figure, not each
row's own `TO - FROM`. The formula's FROM reference got anchored to row
3 instead of dragging down relatively for rows 4 and 5. `core/
computations.py` always computes `TO - FROM` for the row itself.

### 11. Three real pits where TOTAL DEPTH/m does not tally with the pit's own logged max(TO)

`PRN006` (declared 1.2 m, logged to 1.9 m), `PRN039` (declared 3.0 m,
logged to 3.4 m), and `PRN071` (declared 2.5 m, logged to 2.8 m) all fail
the Round-2 rule verbatim (`max(TO)` across a pit's intervals must equal
`TOTAL DEPTH/m` exactly). `core/validation.check_total_depth_consistency`
correctly flags all three; found by sweeping every pit rather than
assuming the rule holds everywhere in practice.

### 12. `DAM1` -- a real pit whose ID doesn't follow the project's `PRN` prefix convention

One row group in the Puruni dataset is `DAM1` (Landform `Dam`, COMMENTS
`Active dam excavation`) -- a water-dam excavation sample logged inside
the same `Puruni 3 Blocks` project as every `PRN`-prefixed pit, but not
itself `PRN`-prefixed. Confirms, with a real example, the plan's
previously-unconfirmed flag that a project's Pit ID prefix is not a
single fixed string every one of its pits must follow -- the UI/import
path must not hard-code or validate against exactly one prefix per
project.

### 13. Recovery Remarks: 5 real values were missing their first letter or had two letters transposed

A full classification of all 201 distinct real `Recovery REMARKS`
values (not just the ones already in `docs/RECOVERY_REMARKS_TAXONOMY.md`)
turned up 5 that fell through to the default "Recovered" significance
purely from a typo obscuring the actual significance keyword: `"elics
of..."`, `"elic of..."`, and `"relcis of..."` for `"relics of..."`;
`"races of..."` for `"traces of..."`; `"ver fined grained..."` for
`"over fine grained..."`. Fixed as explicit, auditable entries in
`remarks_classifier._TYPO_FIXES`, the same way the five previously-known
typos were handled -- not a fuzzy matcher, and not reclassifying anything
whose significance word is actually absent.

Three OTHER values genuinely are outside the two-axis taxonomy, not
typos -- `"Auriferrous molten material"`, `"gold in laterite"`, `"nugget
gold grains"` describe the *material*, not a significance-of-recovery
statement. Left at the deliberate "Recovered" default rather than
inventing a third classification axis to force a fit; flagged in
`tests/test_real_data_audit.py` for a reviewer with domain knowledge to
reclassify explicitly if a different significance was actually intended.

### 14. The historical Asunafu pit log (`UPDATED_25_JULY_SUMMARY_ALLUVIAL_PROJECT_REPORT.xlsx!ASUNAFU SAMPLE DATA_LOGS1`) records qualitative calls in what should be a numeric assay column

477 rows / 145 pits. Its `Au (g)` column -- the Asunafu-side equivalent
of Puruni's `Au WEIGHT (g)` -- holds the literal text `"Traces"` or
`"Nil"` in 138 of its 215 non-blank cells (64%); only 77 are an actual
number. That's the same qualitative-observation information `Recovery
REMARKS` already models on the Puruni side, but recorded in the
quantitative assay field instead of a separate remarks field. `core.
validation.validate_au_weight` requires a real number (or blank, for "not
yet assayed") and would correctly reject `"Traces"`/`"Nil"` if someone
tried to type them into Au WEIGHT through this app's Assay Entry screen
-- the intended fix for exactly this historical pattern, not a gap to
accommodate by loosening validation.

Separately, at the time this item was first written, this app had no
bulk-import path for Asunafu's historical log data at all (only
`db/seed.py`'s `ASUNAFU`/`AS` project/prospect lookup entry existed, so
new Asunafu pits could be captured going forward, but the 477 historical
rows stayed in the old workbook). `scripts/import_asunafu_historical.py`
now exists and does this -- see "Built" below.

**Follow-up check**: the same workbook's `ASUNAFU COLLAR DATA` sheet
(145 rows, one per pit -- Easting/Northing/Elevation/Depth/Starting
Date/Geologist/Landform/Comment) is exactly the pit-header data
`ASUNAFU SAMPLE DATA_LOGS1` itself is missing, and its 145 Pit IDs match
`LOGS1`'s 145 Pit IDs exactly (no pit in either sheet without the other)
-- so a historical importer, if ever built, has everywhere to join from.
Checking it against `LOGS1` the same way `PITS DATA`'s own TOTAL DEPTH/m
was checked (item 11) surfaced more of the same real-world pattern:

- 6 pits where `COLLAR DATA!DEPTH` doesn't tally with `max(TO)` from
  `LOGS1`'s own intervals: `AS012` (6.5 declared vs. 6.6 logged), `AS023`
  (1.7 vs. 1.6), `AS102`/`AS150` (2.0 vs. 1.9 each), `AS103` (1.9 vs.
  2.0), `AS116` (5.0 vs. 5.5).
- `AS054`'s `DEPTH` cell is stored as the text `"2.60"`, not a number
  (an Excel "number entered as text" slip -- harmless to a human reading
  the sheet, but it would need an explicit cast before `max_depth_m`
  could take it, which `check_total_depth_consistency` assumes is
  already a float).
- `Landform` has its own drift, distinct from Puruni's -- `"Aluvial"`
  (missing an L) alongside `"Alluvial"`, and `"Floodplain"`, which isn't
  in `LANDFORM_OPTIONS` at all (Puruni's real data never produced this
  value, so the fixed enum was never extended to include it).
- `COLLAR DATA`'s own free-text `Comment`/`Remarks` vocabulary
  (`"Pittied and backfilled successfully"`, `"Pitted, Partly Washed"`,
  `"Depth to bedrock could not be realised due to..."`) doesn't resemble
  `COMMENTS_OPTIONS` at all -- that enum was built from Puruni's own
  phrasing (`"Logging completed and pit rehabed"`, etc.) and has no
  Asunafu-shaped entry a historical import could map onto without
  inventing one.
- `LOGS1` itself has no `LITHOLOGY` or `COLOR` columns at all, only
  `SAMPLE_Type` (Overburden/Gravel/Saprock, with its own case/whitespace
  drift -- `"saprock"` vs `"Saprock"`, a trailing space on `"Overburden
  "`/`"Gravel "`), so even with the two sheets joined, there isn't
  enough historical data to populate both of `IntervalInput`'s required
  `lithology` and `color` fields without inventing values that were
  never actually logged.

None of this blocks capturing *new* Asunafu pits going forward through
the normal UI (which asks for all of this directly).

**Built**: `scripts/import_asunafu_historical.py` resolves every gap
above with an explicit, loudly-flagged placeholder rather than invented
data, going through `Repository.create_pit`/`save_interval` -- the same
write path and the same real validation the Flask UI itself uses, not a
bulk `INSERT` that bypasses it:

- Missing `LITHOLOGY`/`COLOR` -> an unmistakable placeholder string on
  every interval, never a guessed geological observation.
- Missing `ELEVATION` (31 of 145 pits) -> a `-9999.0` sentinel, never a
  plausible-looking `0`.
- Missing `Comment` (`AS116`, `AS118`, `AS121`) -> a placeholder string.
- `"Aluvial"` -> `"alluvial"`; `"Floodplain"` is now a real
  `LANDFORM_OPTIONS` entry (added for this import, not Puruni-derived).
- `Comment`'s free narrative text is written directly into `pits.
  comments` (typo-fixed: `"Pittied"`->`"Pitted"`, `"cound"`->`"could"`)
  rather than forced into the Puruni-built, every-project-shared
  `COMMENTS_OPTIONS` dropdown, which would otherwise show Asunafu-only
  one-off sentences to a Puruni geologist too.
- A qualitative `Au (g)` value (`"Traces"`/`"Nil"`/`"Nill"`/`"Nugget"`)
  is routed through `core.remarks_classifier.classify` into
  `recovery_remarks`, with `au_weight_g` left `None` -- `None` means
  "not yet assayed", which would misrepresent a value that genuinely
  *was* observed, just not as a lab number. (`"Nill"` needed one more
  typo-fix entry in `remarks_classifier._TYPO_FIXES`.)
- `LOGS1`'s rows are not reliably in depth order within a pit (`AS103`'s
  four rows are stored 4th, 1st, 2nd, 3rd) -- sorted by `FROM` before
  assigning `seq`, so a pit is only flagged as a genuine chaining defect
  when it actually is one.
- `AS021` -- found only once rows are correctly sorted by `FROM` -- has
  the exact same real defect as Puruni's `PRN089` (item 8): both of its
  rows log `FROM = 0` instead of chaining. `validate_interval_chain`
  correctly rejects it, same as it does for `PRN089`.
- The 6 `DEPTH`-vs-`max(TO)` mismatches above are imported with
  `max_depth_m` set to the sheet's own declared `DEPTH`, verbatim --
  `would_exceed_max_depth` then correctly rejects whichever interval
  would overshoot it (`AS012`, `AS103`, `AS116`: `max(TO)` is *larger*
  than declared, so their final interval is rejected; `AS023`, `AS102`,
  `AS150`: `max(TO)` is *smaller*, so nothing overshoots and every
  interval imports cleanly -- the pit just logs short of its own
  declared depth, which isn't itself a write the validator blocks).

Run against the real workbook: all 145 pits created; 473 of 477
intervals imported; the other 4 genuinely rejected by real validation
(`AS012`, `AS021`, `AS103`, `AS116`, one each) and recorded in the
importer's own report, not silently dropped. Separately worth knowing:
**zero** of the 145 imported pits are "fully assayed" by `core.
computations.is_fully_assayed` (every one has at least one never-washed
Overburden interval with no Au Weight at all) -- so Module 3
(significant intercepts) never fires for any pit from this import. Real
field practice, not an importer defect; regression-tested in `tests/
test_import_asunafu_historical.py` so an empty `significant_intercepts`
table here isn't later mistaken for a broken recompute cascade.

## 15. Building the Puruni historical importer turned up its own real gaps, distinct from items 1-13

`scripts/import_puruni_historical.py` (mirrors the Asunafu importer,
item 14) writes `LOGGING_DATA_PURUNI_29NOV_Project.xlsx!PITS DATA`'s 137
real pits / 642 real rows into the schema via `Repository.create_pit`/
`save_interval`. `PITS DATA` already carries real Lithology/Color/Zone/
Au Weight/Recovery Remarks per interval -- unlike Asunafu, no
placeholder was needed for any of those except 4 isolated rows (below).
Building and running it for real against the actual workbook turned up
several gaps the earlier full-dataset audit (items 8-13) hadn't:

- **Pit-level header fields aren't always on a pit's first row.**
  `PRN007` has Easting/Northing/RL/Total Depth/Project/Landform/Comments
  on its first row but Prospect/Logger/Date on its *second*; `PRN101`
  has everything on its first row except Easting, which is on its
  second. The importer scans every one of a pit's rows for the first
  non-null value per field; only `PRN074` (Landform, missing from every
  one of its rows) is left genuinely missing after that -- filled with
  a placeholder.
- **5 real rows (`PRN015`, `PRN016`, `PRN017`, `PRN018`, `PRN023`) have
  their `Date` cell formatted as a plain number**, not a date -- so
  openpyxl returns the raw Excel serial day count (e.g. `46133`)
  instead of a `datetime`. Converted with the standard `1899-12-30`
  epoch (Excel's own, not `1900-01-01`, to match its incorrect
  treatment of 1900 as a leap year) rather than left as a nonsense
  integer or dropped. One of the five (`PRN016` -> 2024-04-29) lands
  about two years earlier than its neighbouring Pit IDs' dates, which is
  plausible but worth a human's eye -- flagged in the importer's own
  report, not silently "corrected" to match its neighbours.
- **4 real rows (`PRN002`, `PRN093`, `PRN094`, `PRN110`) have no
  `COLOR` at all**, unlike every other row in the dataset (`LITHOLOGY`
  and `ZONE` are always present) -- filled with a placeholder, flagged.
- **`PURUNI__3D_DATA_FORMAT_29NOV.xlsx!COLLAR`'s own `RL`/`TOTAL
  DEPTH/m` columns are corrupted for 6 real rows** (`PRN081`-`PRN086`):
  `RL` holds what should be `TOTAL DEPTH/m`'s value (e.g. `PRN081`'s
  `RL` cell shows `2.7`, its real `TOTAL DEPTH/m`), and `TOTAL DEPTH/m`
  holds `Prospect`'s value (`"J87-1"`) -- a column-shift specific to
  this hand-reshaped sheet, confirmed by comparing against `PITS DATA`'s
  own (correct, already bit-for-bit-verified) values for the same 6
  pits. This is why the importer uses `COLLAR` ONLY for `Pit Condition`/
  `Type` (the two fields `PITS DATA` never captures at all, per the
  original plan's flagged gap) -- never for Easting/Northing/RL/Total
  Depth/Prospect/Project, which `PITS DATA` alone already covers
  completely once every row of a pit is scanned (see above).
- **`Landform` has 11 distinct real values outside `LANDFORM_OPTIONS`**
  found by the earlier full-dataset audit (`tests/
  test_real_data_audit.py` doesn't check this, the audit script that
  produced it did): `"Alluvium"`/`"Colluvium"` are clear synonyms,
  normalised to the existing `alluvial`/`colluvial` entries;
  `"Marshy Land"`/`"Marshy land"`/`"Marshy land "`/`"Masrshy swamp"`
  (26+ real rows) are a real, recurring, distinct category -> added as
  a new `"marshy land"` entry (the same treatment `"floodplain"` got
  for Asunafu); two compound values (`"Marshy Land; sources possibly
  tailings"`, `"Marshy Land; Close to mined out zone"`) normalise their
  landform to `"marshy land"` with the extra clause appended to
  `comments` instead of dropped; `"Hillside"` (`PRN060`/`PRN061`),
  `"Dam"` (`DAM1`'s own landform), and `"Bounding Hill Loop"`
  (`PRN063`) are genuinely one-off and written verbatim, not forced
  into the enum or guessed at -- flagged in the report.
- **`COMMENTS` has its own typo drift**, distinct from Asunafu's
  (`"rehabded"`, `"rehab"` with no `"ed"`, `"completedand"`, `"ans
  pit"`) -- fixed the same deterministic way as `remarks_classifier.
  _TYPO_FIXES`. `"Logging not completed and pit rehabed"` (a genuinely
  different situation, 2 real rows) is left as-is, never forced to
  match the "completed" enum entry.

Run against the real workbooks: all 137 pits created; 636 of 642
intervals imported; the other 6 genuinely rejected by real validation
-- `PRN089`'s rows 2-4 (the `FROM`-always-0 defect, item 8: once row 2
is rejected, row 3's candidate chain no longer includes it, so row 3 is
rejected too, and the same for row 4 -- only the first row ever lands),
and `PRN006`/`PRN039`/`PRN071`'s final interval (the declared-vs-logged
depth mismatch, item 11). Cross-checked against the earlier direct-
computation full-dataset audit: 43/137 pits "fully assayed", 18 with
zero significant intercepts, 2 with more than one -- identical numbers
either way, confirming the importer's reactive recompute cascade
reproduces the real engine faithfully, not just the row-level writes.

## 16. `UPDATED_25_JULY_SUMMARY_ALLUVIAL_PROJECT_REPORT.xlsx!UPDATED SUMMARY` -- `EASTING`/`NORTHING`/`RL`/`DATE COMPLETED` use a self-referencing lookup, so they are NOT a usable fallback for `ASUNAFU COLLAR DATA`'s 31 missing-`ELEVATION` pits

Asked directly: could `UPDATED SUMMARY`'s own `RL` column (and the
others alongside it) fill in the 31 pits `ASUNAFU COLLAR DATA` has no
`ELEVATION` for (item 14), the same way `PURUNI__3D_DATA_FORMAT_29NOV.
xlsx!COLLAR` genuinely supplements `PITS DATA`'s own header gaps (item
15)? **No -- and using it would make things WORSE, not better.**

The real formula, read directly (`data_only=False`), for every one of
these four columns:

```
=IFERROR(
   INDEX('ASUNAFU COLLAR DATA'!$I$2:$I$1048576,
         MATCH(A2, 'UPDATED SUMMARY'!$A$2:$A$1048576, 0)),
   "Not Found"
)
```

The `MATCH` looks up this row's Pit ID (`A2`) against **`UPDATED
SUMMARY`'s own Pit ID column** (`'UPDATED SUMMARY'!$A$2:...`) instead
of `'ASUNAFU COLLAR DATA'`'s (which would need to be `'ASUNAFU COLLAR
DATA'!$F$2:...`, that sheet's own Pit ID column). Since a pit's row
*position* is essentially always 1 (itself) within `UPDATED SUMMARY`'s
own column, this always resolves to `INDEX(..., 1)`-style behaviour
built on top of the WRONG row position relative to `ASUNAFU COLLAR
DATA`'s own, different, Pit ID ordering -- so the formula returns
whatever value happens to sit at *this row's own position* in `ASUNAFU
COLLAR DATA`, not the value belonging to the Pit ID it's supposed to
look up.

Confirmed exhaustively, not just plausibly: for every one of the 114
real rows where this could be checked, `UPDATED SUMMARY!RL` exactly
equals `ASUNAFU COLLAR DATA`'s `ELEVATION` at the row position this
pit occupies *within `UPDATED SUMMARY`'s own listing* -- 114/114, zero
counterexamples. Concretely: `UPDATED SUMMARY` lists `AS012` at
position 2 and `AS011` at position 3; `ASUNAFU COLLAR DATA` lists them
in the opposite order (`AS011` at position 2, `AS012` at position 3).
`UPDATED SUMMARY!RL` for `AS012` is `139` -- `AS011`'s real elevation,
not `AS012`'s own (`128`). 33 of the 114 checkable rows disagree with
`ASUNAFU COLLAR DATA`'s real value this way, several by a lot (`AS101`:
`96` vs. `176`); one row, `AS088`, returns `0` -- not a separate
glitch, but the exact same bug landing on a position that happens to
belong to one of the 31 blank-`ELEVATION` rows (Excel's `INDEX` returns
`0`, not an error, for a blank referenced cell, so `IFERROR` never
triggers).

This means `UPDATED SUMMARY`'s own `EASTING`/`NORTHING`/`RL`/`DATE
COMPLETED` are unreliable **for any pit**, not just the 31 missing
`ELEVATION` -- and specifically useless as a fallback for exactly those
31, since there's no independent way to tell, for a pit `ASUNAFU COLLAR
DATA` has no value for at all, whether this sheet's position-shifted
answer happens to land on the right row by coincidence (roughly 2 in 3
of the checkable rows do) or the wrong one (roughly 1 in 3). Using it
would silently inject a plausible-looking but essentially random real
number for about a third of those 31 pits -- a worse outcome than the
honest `RL_SENTINEL` (`-9999.0`) `scripts/import_asunafu_historical.py`
already uses, which at least cannot be mistaken for a real reading.
`core/pit_summary.py` was never at risk of this bug itself: its own
`PitSummary.easting`/`northing`/`rl` are read straight from each pit's
own `PitHeader` record (the real captured collar data), never from a
worksheet-style position-based lookup -- confirmed, not assumed, by
reading that module's own source. No code change follows from this
item; it's a boundary found and *not* crossed, documented so nobody
builds the fallback this request asked about on the strength of this
sheet looking plausible at a glance.

## 17. Verifying `core/export_excel.py`'s 3D_DATA_FORMAT export against ALL 137 real Puruni pits, not just one

`export_3d_data_format_workbook` (built in Phase 3, before this
session's importers existed) had only ever been checked against one
hand-seeded pit, `PRN001`. Now that `scripts/import_puruni_historical.
py` can load all 137 real pits for real, `tests/
test_export_3d_data_format_against_real_import.py` cross-checks the
FULL export against the real `PURUNI__3D_DATA_FORMAT_29NOV.xlsx`
workbook itself, row by row. Five divergences were already expected
(items 4, 8, 11, 15); building this exhaustive check found two more:

- **`PRN002`**: `COLLAR`'s `RL` (`96`) disagrees with `PITS DATA`'s own
  (`89`) -- an isolated one-off, unlike item 15's clear corruption
  pattern or item 3's clean swap: there's no row-position or column-
  shift mechanism behind this one, just a single wrong cell in one of
  the two files. `PITS DATA` is this system's verified single source
  of truth, so the export follows it, not `COLLAR`.
- **`PRN123`**: the real `LITHOLOGY` sheet has this pit's 5 real rows
  pasted in TWICE (10 rows total, byte-for-byte duplicates of each
  other) -- specific to `LITHOLOGY`; the real `ASSAY` sheet correctly
  has 5. Confirms the plan's own description of these sheets as
  "static pasted values, not live formulas" extends to a real copy-
  paste mistake, not just the sheets' general fragility in the
  abstract. The export correctly emits 5 rows, never the duplicate.

Also confirmed exhaustively (not just for `PRN001`): every one of the
137 real pits' `SURVEY` stations are exactly 2, at depth `0` and `max(TO)`,
`AZIMUTH 0`/`DIP -90` -- except `DAM1`, where the REAL `SURVEY` sheet's
own second station is stuck at depth `0` instead of DAM1's real total
depth (`3.6` m); the export correctly generates the real depth instead
of reproducing that gap. No code change was needed in `core/
export_excel.py` itself -- every divergence found traces to the
SOURCE workbooks, and the export was already doing the correct thing
in every one of these cases; this item exists to record that it was
actually checked against the real, full dataset, not assumed correct
from the one pit it had been checked against before.
