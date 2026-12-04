"""
Route-level test for the Bulk Import module through Flask's real test
client -- a genuine .xlsx upload (the real reference workbook, not a
mock), the same real-HTTP-workflow standard tests/test_webapp_gis.py
already holds Module 6 to.
"""
from pathlib import Path

from webapp.app import create_app

REAL_WORKBOOK = Path(__file__).resolve().parent.parent / "data" / "workbooks" / "LOGGING_DATA_PURUNI_29NOV_Project.xlsx"


def test_bulk_import_page_loads():
    app = create_app(":memory:")
    app.testing = True
    with app.test_client() as c:
        resp = c.get("/bulk-import")
        assert resp.status_code == 200
        assert b"Bulk pit data upload" in resp.data


def test_full_bulk_import_workflow_through_http(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        with open(REAL_WORKBOOK, "rb") as f:
            resp = c.post(
                "/bulk-import",
                data={
                    "project_name": "Puruni HTTP Test", "company": "Hillview LLC", "country": "Guyana",
                    "file": (f, "LOGGING_DATA_PURUNI_29NOV_Project.xlsx"),
                },
                content_type="multipart/form-data",
            )
        assert resp.status_code == 200
        text = resp.get_data(as_text=True)
        assert "137" in text  # pits created
        assert "331" in text  # Au Weight auto-filled count

    assert len(app.repo.list_pits()) == 137
    assert app.repo.get_pit("PRN001") is not None


def test_bulk_import_page_lists_projects_with_pit_counts_for_deletion(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        with open(REAL_WORKBOOK, "rb") as f:
            c.post(
                "/bulk-import",
                data={"project_name": "Puruni Delete Test", "company": "Hillview LLC",
                      "file": (f, "LOGGING_DATA_PURUNI_29NOV_Project.xlsx")},
                content_type="multipart/form-data",
            )
        resp = c.get("/bulk-import")
        text = resp.get_data(as_text=True)
        assert "Puruni Delete Test" in text
        assert "137" in text  # pit count shown in the delete table


def test_bulk_import_delete_requires_exact_confirmation_and_actually_removes_the_data(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        with open(REAL_WORKBOOK, "rb") as f:
            c.post(
                "/bulk-import",
                data={"project_name": "Puruni Delete Test", "company": "Hillview LLC",
                      "file": (f, "LOGGING_DATA_PURUNI_29NOV_Project.xlsx")},
                content_type="multipart/form-data",
            )
        assert len(app.repo.list_pits()) == 137

        # A wrong confirmation deletes nothing.
        resp = c.post(
            "/bulk-import/delete",
            data={"project_name": "Puruni Delete Test", "confirm_name": "wrong name"},
            follow_redirects=True,
        )
        assert resp.status_code == 200
        assert b"did not match" in resp.data
        assert len(app.repo.list_pits()) == 137

        # The exact project name actually deletes everything under it.
        resp = c.post(
            "/bulk-import/delete",
            data={"project_name": "Puruni Delete Test", "confirm_name": "Puruni Delete Test"},
            follow_redirects=True,
        )
        assert resp.status_code == 200
        assert b"Deleted 137 pit" in resp.data
        assert len(app.repo.list_pits()) == 0
        assert app.repo.get_pit("PRN001") is None
        assert app.repo.get_intercepts("PRN001") == []


def test_bulk_import_rejects_missing_project_name():
    app = create_app(":memory:")
    app.testing = True
    with app.test_client() as c:
        with open(REAL_WORKBOOK, "rb") as f:
            resp = c.post(
                "/bulk-import",
                data={"project_name": "", "file": (f, "x.xlsx")},
                content_type="multipart/form-data",
                follow_redirects=True,
            )
        assert resp.status_code == 200
        assert b"project name is required" in resp.data
