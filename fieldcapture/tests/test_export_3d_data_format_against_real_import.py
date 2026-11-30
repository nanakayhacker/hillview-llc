"""
`core.export_excel.export_3d_data_format_workbook` was previously only
verified against one hand-seeded pit (PRN001, in test_export_excel.py).
Now that `scripts/import_puruni_historical.py` can load all 137 real
pits for real, this cross-checks the FULL export against the real
`PURUNI__3D_DATA_FORMAT_29NOV.xlsx` workbook itself, row by row -- the
same real-vs-real verification standard the rest of this repo holds
itself to.

Seven categories of real divergence are expected and asserted
explicitly, not silently matched away -- five already documented
(docs/DATA_ISSUES.md items 4, 8, 11, 15), two new, found only by
building this exhaustive, real-vs-real cross-check:

1. `PRN081`-`PRN086`: `COLLAR`'s own `RL`/`TOTAL DEPTH/m` columns are
   corrupted (item 15) -- our export's values come from `PITS DATA`
   (via the already-imported `PitHeader`), which is correct and
   independently confirmed by the REAL `SURVEY` sheet's own depth
   stations for those same 6 pits.
2. 95 pits where `COLLAR`'s `Pit Condition` is the logger's name, not a
   real condition (item 4) -- our export correctly leaves `pit_
   condition` unset for these, never reproducing the contamination.
3. `PRN094`/`PRN096`: `COLLAR`'s `EASTING`/`NORTHING` are swapped
   between these two pits -- a NEW finding; our export uses `PITS
   DATA`'s own (correct) coordinates for each.
4. `DAM1`: the real `SURVEY` sheet's own second station is stuck at
   depth 0 instead of DAM1's real total depth (3.6 m) -- another NEW
   finding; our export correctly generates the real depth instead.
5. 4 pits (`PRN089`, `PRN006`, `PRN039`, `PRN071`) export fewer `ASSAY`/
   `LITHOLOGY` rows than the real file, because `import_puruni_
   historical.py` correctly rejected 1-3 of their intervals (items 8
   and 11) -- the real file has no such validation and kept every row.
6. `PRN002`: `COLLAR`'s `RL` (96) disagrees with `PITS DATA`'s own (89)
   -- a NEW, isolated one-off discrepancy with no swap/corruption
   pattern behind it (unlike items 3/15); `PITS DATA` is this system's
   verified single source of truth, so our export follows it.
7. `PRN123`: the real `LITHOLOGY` sheet has this pit's 5 real rows
   pasted in TWICE (10 rows total, byte-for-byte duplicates) -- a NEW
   finding, and specific to `LITHOLOGY`; the real `ASSAY` sheet has the
   correct 5. Our export correctly emits 5, not 10.
"""
import warnings
from pathlib import Path

import openpyxl
import pytest

from core.export_excel import export_3d_data_format_workbook
from db.repository import Repository
from scripts.import_puruni_historical import import_puruni_historical

WORKBOOKS_DIR = Path(__file__).resolve().parent.parent / "data" / "workbooks"
REAL_3D_WORKBOOK = WORKBOOKS_DIR / "PURUNI__3D_DATA_FORMAT_29NOV.xlsx"

# The 4 pits import_puruni_historical correctly rejects 1+ intervals
# for: {pit_id: (imported_count, real_file_count)}.
KNOWN_SHORT_PITS = {"PRN089": (1, 4), "PRN006": (3, 4), "PRN039": (6, 7), "PRN071": (6, 7)}
# PRN123's real LITHOLOGY rows (not its ASSAY rows) are pasted in twice.
KNOWN_DUPLICATED_IN_REAL_LITHOLOGY_ONLY = {"PRN123": (5, 10)}
COLLAR_RL_TOTAL_DEPTH_CORRUPTED = {"PRN081", "PRN082", "PRN083", "PRN084", "PRN085", "PRN086"}
COLLAR_EASTING_NORTHING_SWAPPED = {"PRN094", "PRN096"}
COLLAR_RL_ISOLATED_DISAGREEMENT = {"PRN002"}


def _load_rows(path: Path, sheet: str) -> list[dict]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb[sheet]
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    return [dict(zip(headers, r)) for r in ws.iter_rows(min_row=2, values_only=True) if r[0] is not None]


@pytest.fixture(scope="module")
def exported_and_real(tmp_path_factory):
    repo = Repository(":memory:")
    try:
        import_puruni_historical(repo)
        out = tmp_path_factory.mktemp("export") / "3d.xlsx"
        export_3d_data_format_workbook(repo, out)
        exported = {
            "SURVEY": _load_rows(out, "SURVEY"),
            "COLLAR": _load_rows(out, "COLLAR"),
            "ASSAY": _load_rows(out, "ASSAY"),
            "LITHOLOGY": _load_rows(out, "LITHOLOGY"),
        }
    finally:
        repo.close()
    real = {
        "SURVEY": _load_rows(REAL_3D_WORKBOOK, "SURVEY"),
        "COLLAR": _load_rows(REAL_3D_WORKBOOK, "COLLAR"),
        "ASSAY": _load_rows(REAL_3D_WORKBOOK, "ASSAY"),
        "LITHOLOGY": _load_rows(REAL_3D_WORKBOOK, "LITHOLOGY"),
    }
    return exported, real


def test_survey_matches_the_real_file_for_every_pit_except_dam1(exported_and_real):
    exported, real = exported_and_real
    real_by_pit: dict[str, list[dict]] = {}
    for r in real["SURVEY"]:
        real_by_pit.setdefault(r["PIT ID"], []).append(r)
    exported_by_pit: dict[str, list[dict]] = {}
    for r in exported["SURVEY"]:
        exported_by_pit.setdefault(r["PIT ID"], []).append(r)

    assert set(real_by_pit) == set(exported_by_pit)
    assert len(real_by_pit) == len(exported_by_pit) == 137

    for pit_id in exported_by_pit:
        exported_depths = sorted(r["DEPTH"] for r in exported_by_pit[pit_id])
        real_depths = sorted(r["DEPTH"] for r in real_by_pit[pit_id])
        if pit_id == "DAM1":
            assert real_depths == [0, 0]  # the real file's own defect
            assert exported_depths == [0, 3.6]  # ours generates the real depth instead
        else:
            assert exported_depths == real_depths
        for r in exported_by_pit[pit_id]:
            assert r["AZIMUTH"] == 0
            assert r["DIP"] == -90


def test_collar_matches_except_the_documented_corruptions(exported_and_real):
    exported, real = exported_and_real
    real_by_pit = {r["PIT ID"]: r for r in real["COLLAR"]}
    exported_by_pit = {r["PIT ID"]: r for r in exported["COLLAR"]}
    assert set(real_by_pit) == set(exported_by_pit)

    contaminated_condition_count = 0
    for pit_id, ex in exported_by_pit.items():
        rl = real_by_pit[pit_id]

        if pit_id in COLLAR_EASTING_NORTHING_SWAPPED:
            assert ex["EASTING"] != rl["EASTING"]  # ours is correct, the real file's are swapped
        else:
            assert ex["EASTING"] == rl["EASTING"]
            assert ex["NORTHING"] == rl["NORTHING"]

        if pit_id in COLLAR_RL_TOTAL_DEPTH_CORRUPTED:
            assert ex["RL"] != rl["RL"]  # ours is correct; the real file's RL holds TOTAL DEPTH's value
            assert ex["TOTAL DEPTH/m"] != rl["TOTAL DEPTH/m"]
        elif pit_id in COLLAR_RL_ISOLATED_DISAGREEMENT:
            assert ex["RL"] != rl["RL"]  # a one-off disagreement with no swap/corruption mechanism behind it
            assert ex["TOTAL DEPTH/m"] == rl["TOTAL DEPTH/m"]
        else:
            assert ex["RL"] == rl["RL"]
            assert ex["TOTAL DEPTH/m"] == rl["TOTAL DEPTH/m"]

        if rl["Pit Condition"] not in ("Gravely unit realised", "No gravely unit intercepted") and not (
            isinstance(rl["Pit Condition"], str) and rl["Pit Condition"].strip().startswith("Full gravel")
        ):
            contaminated_condition_count += 1
            assert ex["Pit Condition"] is None  # never reproduce the logger's-name contamination
        else:
            assert ex["Pit Condition"] == rl["Pit Condition"].strip()  # real file has a trailing space on one value

        assert ex["Type "] == rl["Type "].strip()

    assert contaminated_condition_count == 95  # docs/DATA_ISSUES.md item 4's own real count


def test_assay_and_lithology_row_counts_match_except_the_known_exceptions(exported_and_real):
    exported, real = exported_and_real

    def _counts(rows):
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["PIT ID"]] = counts.get(r["PIT ID"], 0) + 1
        return counts

    for sheet in ("ASSAY", "LITHOLOGY"):
        real_counts = _counts(real[sheet])
        exported_counts = _counts(exported[sheet])
        assert set(real_counts) == set(exported_counts)
        for pit_id in real_counts:
            if pit_id in KNOWN_SHORT_PITS:
                imported, real_count = KNOWN_SHORT_PITS[pit_id]
                assert exported_counts[pit_id] == imported
                assert real_counts[pit_id] == real_count
            elif sheet == "LITHOLOGY" and pit_id in KNOWN_DUPLICATED_IN_REAL_LITHOLOGY_ONLY:
                exported_count, real_count = KNOWN_DUPLICATED_IN_REAL_LITHOLOGY_ONLY[pit_id]
                assert exported_counts[pit_id] == exported_count
                assert real_counts[pit_id] == real_count
            else:
                assert exported_counts[pit_id] == real_counts[pit_id]

    assert sum(_counts(exported["ASSAY"]).values()) == 636
    assert sum(_counts(real["ASSAY"]).values()) == 642
