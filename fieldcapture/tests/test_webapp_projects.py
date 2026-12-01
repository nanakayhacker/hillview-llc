"""
Route-level tests for the company/country/tenement project module
(/projects, /companies/new, /projects/new, /projects/<name>/stage,
/projects/<name>/delete) through Flask's real test client.
"""
import pytest

from webapp.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield c


def test_projects_page_lists_seeded_projects_grouped_by_country(client):
    resp = client.get("/projects")
    assert resp.status_code == 200
    assert b"Guyana" in resp.data
    assert b"Ghana" in resp.data
    assert b"Puruni 3 Blocks" in resp.data


def test_new_project_requires_a_country(client):
    resp = client.post(
        "/projects/new",
        data={"name": "No Country Project", "pit_prefix": "NCP", "redirect_to": "projects_page"},
        follow_redirects=True,
    )
    assert b"country is required" in resp.data
    resp = client.get("/projects")
    assert b"No Country Project" not in resp.data


def test_new_project_rejects_an_invalid_code(client):
    resp = client.post(
        "/projects/new",
        data={"name": "Bad Code Project", "pit_prefix": "a", "country": "Guyana", "redirect_to": "projects_page"},
        follow_redirects=True,
    )
    assert b"2-8 letters" in resp.data


def test_full_project_lifecycle_through_http(client):
    resp = client.post(
        "/companies/new", data={"name": "Acme Mining"}, follow_redirects=True,
    )
    assert b"Acme Mining" in resp.data

    resp = client.post(
        "/projects/new",
        data={
            "name": "Hopeful Hill", "pit_prefix": "hh1", "country": "guyana",
            "company": "Acme Mining", "tenement_stage": "prospecting", "redirect_to": "projects_page",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Hopeful Hill" in resp.data
    assert b"Prospecting" in resp.data

    resp = client.post(
        "/projects/Hopeful%20Hill/stage", data={"tenement_stage": "mine_development"}, follow_redirects=True,
    )
    assert b"Mine development" in resp.data

    resp = client.post(
        "/projects/Hopeful%20Hill/delete", data={"confirm": "Hopeful Hill"}, follow_redirects=True,
    )
    assert b"have been deleted" in resp.data
    resp = client.get("/projects")
    assert b"Hopeful Hill" not in resp.data


def test_project_delete_requires_exact_name_confirmation(client):
    resp = client.post(
        "/projects/Puruni%203%20Blocks/delete", data={"confirm": "wrong name"}, follow_redirects=True,
    )
    assert b"Type the exact project name" in resp.data
    resp = client.get("/projects")
    assert b"Puruni 3 Blocks" in resp.data


def test_pit_new_only_lists_prospects_of_data_capture_eligible_projects(client):
    client.post(
        "/projects/new",
        data={
            "name": "Early Stage Tenement", "pit_prefix": "EST", "country": "Ghana",
            "tenement_stage": "legal_statutory_probity", "redirect_to": "projects_page",
        },
    )
    client.post(
        "/prospects/new", data={"name": "Early Prospect", "project_name": "Early Stage Tenement"},
    )
    resp = client.get("/pits/new")
    # the flash message from the prospect-creation POST above legitimately
    # echoes "Early Prospect" back on this same page -- check the actual
    # <option> text (name + its project in parens), not the bare name
    assert b"Early Prospect (Early Stage Tenement)" not in resp.data
    assert b"J87-1" in resp.data  # the legacy, unstaged seeded project stays eligible
