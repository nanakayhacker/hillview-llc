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

`raw_Sub Block Resources!AVE. GRADE (g/m3)` and `!AVE. THICKNESS (m)` are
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

`13072026_Significant_Intersections.xlsx`'s row-level `Grade (g/m3)` is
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

`TOTAL RESOURCE (Ounces) = TONNAGE * AVE. GRADE (g/m3) / 31`. `AVE. GRADE`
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
