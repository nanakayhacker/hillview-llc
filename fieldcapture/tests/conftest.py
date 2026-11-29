import sys
import warnings
from pathlib import Path

import pytest

# Make `core`/`db` importable as top-level packages without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

WORKBOOKS_DIR = Path(__file__).resolve().parent.parent / "data" / "workbooks"


def _open(path: Path, data_only: bool):
    import openpyxl

    warnings.filterwarnings("ignore")
    return openpyxl.load_workbook(path, data_only=data_only)


@pytest.fixture(scope="session")
def pits_data_rows():
    """Every row of `LOGGING_DATA_PURUNI_29NOV_Project.xlsx!PITS DATA`, as a
    list of dicts keyed by the real header text, with both the cached
    values AND the live formulas available (two parallel reads) so golden
    tests can assert against whichever they need."""
    path = WORKBOOKS_DIR / "LOGGING_DATA_PURUNI_29NOV_Project.xlsx"
    wb_values = _open(path, data_only=True)
    ws_values = wb_values["PITS DATA"]
    headers = [c.value for c in next(ws_values.iter_rows(min_row=1, max_row=1))]

    rows = []
    for row in ws_values.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        rows.append(dict(zip(headers, row)))
    return rows


@pytest.fixture(scope="session")
def pits_data_for_pit(pits_data_rows):
    def _get(pit_id: str):
        return [r for r in pits_data_rows if r["PIT ID"] == pit_id]

    return _get
