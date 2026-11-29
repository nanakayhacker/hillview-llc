"""
Excel synthesis -- regenerates workbooks shaped exactly like the five
real workbooks already on file in `data/workbooks/`, from the SQLite
source of truth, so this app becomes the single upstream source feeding
both the existing day-to-day reporting shape and the 3D-modelling-ready
shape, instead of a one-off manual Excel hand-off at the end of a long
field day.

**Deliberate choice, stated once here rather than repeated per function**:
every exported cell is a computed VALUE, never a live Excel formula. The
source workbooks' own formulas are exactly what this whole system exists
to verify and then retire -- re-emitting them would reintroduce the kind
of fragility already documented in `docs/DATA_ISSUES.md` (hardcoded
cross-sheet row references, an `AVERAGE()` range that silently excludes a
row, two different unit constants in the same file). A value, once
computed by `core/`, is simply correct; it has no "stale until recalculated"
state for a downstream tool to get wrong.

Column headers are copied verbatim from the real workbooks wherever
possible (including their original spacing, e.g. `"Type "` with a
trailing space on `COLLAR`) so a tool already built against those shapes
keeps working unmodified. One header typo is NOT reproduced -- see the
note on `SELECTORS_HEADERS` below and docs/DATA_ISSUES.md #7.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl

from core.computations import compute_interval
from db.repository import Repository

# ---------------------------------------------------------------------------
# PITS DATA / QUALITATIVE PANNING LOG / SELECTORS
# (the LOGGING_DATA_PURUNI_29NOV_Project.xlsx shape)
# ---------------------------------------------------------------------------

PITS_DATA_HEADERS: tuple[str, ...] = (
    "PIT ID", "FROM", "TO", "THICKNESS", "LITHOLOGY", "COLOR", "ZONE", "DESCRIPTION",
    "SAMPLE TYPE", "HORIZON (m)", "No. of Headpan", "Box Volume (m³)",
    "Calc. Bank Vol (m³)", "Theoretical Bank Volume(m³)", "Au WEIGHT (g)",
    "Block Au (g) Calc.", "Washed Sect. Grade Au (g/m³)", "Pit Washed Grade (g/m³)",
    "SECTION GRADE (g/m³)-Adj.", "Pit Block Grade (g/m³)", "Bulk Block Grade (g/Tonnage)",
    "Recovery REMARKS", "Landform", "COMMENTS", "EASTING", "NORTHING", "RL", "TOTAL DEPTH/m",
    "Prospect", "Project", "Logger/Geologist", "Date", "Week", "Year",
)

# The real SELECTORS sheet's own header spells this "LITHOOGY" (missing an
# "L") -- a cosmetic typo, not a data/formula defect, but still a known
# divergence: corrected here rather than reproduced. See docs/DATA_ISSUES.md #7.
SELECTORS_HEADERS: tuple[str, ...] = ("LITHOLOGY", "COLOR", "ZONE")

QUALITATIVE_PANNING_LOG_HEADERS: tuple[str, ...] = (
    "PITID", "FROM", "TO", "INT", "MATERIAL TYPE", "COL", "MIN ZON", "DESCRIPTION",
)


def export_pits_data_workbook(repo: Repository, out_path: str | Path) -> None:
    """`PITS DATA` carries every pit's intervals; the three pit-level
    aggregates (`Pit Washed/Block Grade`, `Bulk Block Grade`) are written
    on that pit's FIRST row only and left blank on the rest -- matching
    exactly where the real workbook's own formulas live, not spread across
    every row. `QUALITATIVE PANNING LOG` is written with headers only:
    Module 1 does not capture pan-count data (that is a different
    workflow, `Refined_Au_Grade_Model.xlsx`'s own, read by `amop/`) -- an
    empty sheet here is honest; silently inventing pan counts would not
    be. `SELECTORS` is regenerated from the live, editable lookup tables.
    """
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "PITS DATA"
    ws.append(PITS_DATA_HEADERS)

    for pit in repo.list_pits():
        intervals = repo.get_intervals(pit.pit_id)
        washed, block_grade, bulk = repo.get_pit_aggregates(pit.pit_id)
        for i, interval in enumerate(intervals):
            computed = compute_interval(interval)
            is_first_row = i == 0
            ws.append(
                [
                    pit.pit_id, interval.from_m, interval.to_m, computed.thickness_m,
                    interval.lithology, interval.color, interval.zone, interval.description,
                    computed.sample_type, computed.horizon_m, interval.headpan_count,
                    computed.box_volume_m3, computed.calc_bank_vol_m3, computed.theoretical_bank_vol_m3,
                    interval.au_weight_g, computed.block_au_calc_g, computed.washed_sect_grade_g_m3,
                    washed if is_first_row else None, computed.section_grade_adj_g_m3,
                    block_grade if is_first_row else None, bulk if is_first_row else None,
                    interval.recovery_remarks, pit.landform, pit.comments,
                    pit.easting, pit.northing, pit.rl, pit.max_depth_m, pit.prospect, pit.project,
                    pit.logger, pit.date, pit.week, pit.year,
                ]
            )

    panning_ws = wb.create_sheet("QUALITATIVE PANNING LOG")
    panning_ws.append(QUALITATIVE_PANNING_LOG_HEADERS)
    panning_ws.append(["-- not captured by this system; see core/export_excel.py --"])

    selectors_ws = wb.create_sheet("SELECTORS")
    selectors_ws.append(SELECTORS_HEADERS)
    lithology = repo.list_lookup_values("lookup_lithology")
    color = repo.list_lookup_values("lookup_color")
    zone = repo.list_lookup_values("lookup_zone")
    for row in zip_longest_none(lithology, color, zone):
        selectors_ws.append(row)

    wb.save(out_path)


def zip_longest_none(*iterables):
    """`itertools.zip_longest` with `None` fill -- SELECTORS' three lookup
    columns are independent and almost never the same length."""
    iterators = [iter(it) for it in iterables]
    while True:
        row = []
        any_left = False
        for it in iterators:
            try:
                row.append(next(it))
                any_left = True
            except StopIteration:
                row.append(None)
        if not any_left:
            return
        yield row


# ---------------------------------------------------------------------------
# SURVEY / COLLAR / ASSAY / LITHOLOGY
# (the PURUNI__3D_DATA_FORMAT_29NOV.xlsx shape)
# ---------------------------------------------------------------------------

SURVEY_HEADERS: tuple[str, ...] = ("PIT ID", "DEPTH", "AZIMUTH", "DIP")
COLLAR_HEADERS: tuple[str, ...] = (
    "PIT ID", "EASTING", "NORTHING", "RL", "TOTAL DEPTH/m", "Prospect", "Project",
    "Pit Condition", "Type ",
)
ASSAY_HEADERS: tuple[str, ...] = (
    "PIT ID", "FROM", "TO", "THICKNESS", "LITHOLOGY", "COLOR", "ZONE", "DESCRIPTION",
    "SAMPLE TYPE", "HORIZON (m)", "No. of Headpan", "Box Volume (m³)",
    "Calc. Bank Vol (m³)", "Theoretical Bank Volume(m³)", "Au WEIGHT (g)",
    "Block Au (g) Calc.", "Washed Sect. Grade Au (g/m³)", "SECTION GRADE (g/m³)-Adj.",
    "Recovery REMARKS",
)
LITHOLOGY_SHEET_HEADERS: tuple[str, ...] = (
    "PIT ID", "FROM", "TO", "THICKNESS", "INTERVAL CHECK", "LITHOLOGY", "COLOR", "ZONE", "DESCRIPTION",
)

# Every real pit on file is a hand-dug vertical pit: 0 azimuth, -90 dip, no
# exceptions (verified across all 137 real COLLAR rows -- see the plan).
# Kept as named constants, not a hard-code buried in the loop below, so a
# future angled pit is one obvious edit away rather than a silent wrong answer.
DEFAULT_AZIMUTH = 0
DEFAULT_DIP = -90


def export_3d_data_format_workbook(repo: Repository, out_path: str | Path) -> None:
    """`SURVEY` is generated, not stored -- two stations per pit (depth 0
    and depth = Max Depth) at the vertical-pit constants above. `COLLAR`
    needs `Pit Condition`/`Type`, the two fields Module 1 added to its
    schema specifically to make this export lossless (see the plan's
    "Module 1 export target" section) -- a pit saved before those fields
    existed simply exports blank for them, not a guess."""
    wb = openpyxl.Workbook()
    survey_ws = wb.active
    survey_ws.title = "SURVEY"
    survey_ws.append(SURVEY_HEADERS)

    collar_ws = wb.create_sheet("COLLAR")
    collar_ws.append(COLLAR_HEADERS)

    assay_ws = wb.create_sheet("ASSAY")
    assay_ws.append(ASSAY_HEADERS)

    lithology_ws = wb.create_sheet("LITHOLOGY")
    lithology_ws.append(LITHOLOGY_SHEET_HEADERS)

    for pit in repo.list_pits():
        survey_ws.append([pit.pit_id, 0, DEFAULT_AZIMUTH, DEFAULT_DIP])
        survey_ws.append([pit.pit_id, pit.max_depth_m, DEFAULT_AZIMUTH, DEFAULT_DIP])

        collar_ws.append(
            [
                pit.pit_id, pit.easting, pit.northing, pit.rl, pit.max_depth_m,
                pit.prospect, pit.project, pit.pit_condition, pit.pit_type,
            ]
        )

        intervals = repo.get_intervals(pit.pit_id)
        for i, interval in enumerate(intervals):
            computed = compute_interval(interval)
            assay_ws.append(
                [
                    pit.pit_id, interval.from_m, interval.to_m, computed.thickness_m,
                    interval.lithology, interval.color, interval.zone, interval.description,
                    computed.sample_type, computed.horizon_m, interval.headpan_count,
                    computed.box_volume_m3, computed.calc_bank_vol_m3, computed.theoretical_bank_vol_m3,
                    interval.au_weight_g, computed.block_au_calc_g, computed.washed_sect_grade_g_m3,
                    computed.section_grade_adj_g_m3, interval.recovery_remarks,
                ]
            )
            # The real file's own `INTERVAL CHECK = this row's TO - next
            # row's FROM` chain-continuity auditor, kept as an independent
            # after-the-fact check even though Module 1 already enforces
            # the chain at capture time -- it should always be 0 here.
            next_interval = intervals[i + 1] if i + 1 < len(intervals) else None
            interval_check = (interval.to_m - next_interval.from_m) if next_interval else None
            lithology_ws.append(
                [
                    pit.pit_id, interval.from_m, interval.to_m, computed.thickness_m, interval_check,
                    interval.lithology, interval.color, interval.zone, interval.description,
                ]
            )

    wb.save(out_path)


# ---------------------------------------------------------------------------
# Pit Summary (Module 2) -- the UPDATED SUMMARY shape, plus one honest
# addition (`OTHER/m`) the real sheet's narrower 3-bucket assumption didn't
# anticipate -- see core/pit_summary.py and docs/DATA_ISSUES.md #1.
# ---------------------------------------------------------------------------

PIT_SUMMARY_HEADERS: tuple[str, ...] = (
    "PITID", "OB/m", "GR/m", "BDRK/m", "OTHER/m", "TD/m", "Pit Grade (g/m³)",
    "Traces In Gravels", "Nil in Gravels", "Traces in Saprock", "Nil in Saprock",
    "EASTING", "NORTHING", "RL", "DATE COMPLETED",
)


def export_pit_summary_workbook(repo: Repository, out_path: str | Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "PIT SUMMARY"
    ws.append(PIT_SUMMARY_HEADERS)
    for pit in repo.list_pits():
        summary = repo.get_pit_summary(pit.pit_id)
        if summary is None:
            continue
        ws.append(
            [
                summary.pit_id, summary.ob_m, summary.gr_m, summary.bdrk_m, summary.other_m, summary.td_m,
                summary.pit_grade_g_m3, summary.traces_in_gravels, summary.nil_in_gravels,
                summary.traces_in_saprock, summary.nil_in_saprock, summary.easting, summary.northing,
                summary.rl, summary.date_completed,
            ]
        )
    wb.save(out_path)


# ---------------------------------------------------------------------------
# Significant Intercepts (Module 3) -- the Sigfct Intcpt shape
# ---------------------------------------------------------------------------

SIGNIFICANT_INTERCEPTS_HEADERS: tuple[str, ...] = (
    "PROSPECT", "PIT ID", "FROM", "TO", "LENGTH", "AVE GRADE (g/m3)", "INTERCEPT",
)


def export_significant_intercepts_workbook(repo: Repository, out_path: str | Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sigfct Intcpt"
    ws.append(SIGNIFICANT_INTERCEPTS_HEADERS)
    for pit in repo.list_pits():
        for ic in repo.get_intercepts(pit.pit_id):
            ws.append(
                [pit.prospect, pit.pit_id, ic.from_m, ic.to_m, ic.total_thickness_m,
                 ic.average_grade_g_m3, ic.display_text]
            )
    wb.save(out_path)


# ---------------------------------------------------------------------------
# MRE / resource estimation (Module 4) -- the Used_EST. shape
# ---------------------------------------------------------------------------

MRE_HEADERS: tuple[str, ...] = (
    "BLOCK", "TARGET NAME", "AREA (acres)", "AREA (sqm)", "HORIZON (m)", "VOLUME (m3)",
    "DENSITY (t/m3)", "TONNAGE (t)", "GRADE (g/m3)", "RESOURCE (Oz)", "90% Recoverable (Oz)", "PITS USED",
)
SQM_PER_ACRE = 4046.856


def export_mre_workbook(repo: Repository, out_path: str | Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Used_EST."
    ws.append(MRE_HEADERS)
    for block in repo.list_blocks():
        estimate = repo.get_block_estimate(block.block_id)
        if estimate is None:
            continue
        ws.append(
            [
                block.block_id, block.target_name, block.area_sqm / SQM_PER_ACRE, block.area_sqm,
                estimate.average_thickness_m, estimate.volume_m3, block.density_t_m3, estimate.tonnage_t,
                estimate.average_grade_g_m3, estimate.resource_oz, estimate.recoverable_90pct_oz,
                ", ".join(block.pit_ids),
            ]
        )
    wb.save(out_path)


# ---------------------------------------------------------------------------
# Convenience: regenerate everything at once.
# ---------------------------------------------------------------------------


def export_all(repo: Repository, output_dir: str | Path, prefix: str = "FieldCapture") -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pits_data": output_dir / f"{prefix}_LOGGING_DATA.xlsx",
        "3d_data_format": output_dir / f"{prefix}_3D_DATA_FORMAT.xlsx",
        "pit_summary": output_dir / f"{prefix}_PIT_SUMMARY.xlsx",
        "significant_intercepts": output_dir / f"{prefix}_SIGNIFICANT_INTERCEPTS.xlsx",
        "mre": output_dir / f"{prefix}_MRE.xlsx",
    }
    export_pits_data_workbook(repo, paths["pits_data"])
    export_3d_data_format_workbook(repo, paths["3d_data_format"])
    export_pit_summary_workbook(repo, paths["pit_summary"])
    export_significant_intercepts_workbook(repo, paths["significant_intercepts"])
    export_mre_workbook(repo, paths["mre"])
    return paths
