"""
A newly-initialised project must be immediately selectable in the Pit
module -- /pits/new's own selector is keyed by Prospect, not Project,
so a project with zero prospects is invisible there no matter how
correctly it was initialised on the Projects page. This was a real,
reported glitch: db/repository.py's `add_project` now guarantees a
default prospect exists (unless explicitly told not to, for seeding's
own two-phase project-then-real-prospect flow), and a startup self-heal
repairs any project already stuck with zero prospects from before this
existed.
"""
import datetime as dt

import pytest

from core.models import PitHeader
from db.repository import Repository
from webapp.app import create_app


@pytest.fixture
def repo():
    r = Repository(":memory:")
    yield r
    r.close()


def test_add_project_gives_it_a_default_prospect(repo):
    repo.add_company("Acme Mining")
    repo.add_project("Hopeful Hill", "HH1", company="Acme Mining", country="Guyana")
    prospects = repo.list_prospects("Hopeful Hill")
    assert len(prospects) == 1
    assert prospects[0]["name"] == "Hopeful Hill"


def test_add_project_does_not_duplicate_the_default_prospect_on_resave(repo):
    """Re-saving a project's settings (e.g. changing its tenement stage)
    through the same add_project path a second time must not keep
    adding more copies of the default prospect it already created the
    first time."""
    repo.add_project("Hopeful Hill", "HH1", country="Guyana")
    repo.add_project("Hopeful Hill", "HH1", country="Guyana", tenement_stage="prospecting")
    prospects = repo.list_prospects("Hopeful Hill")
    assert [p["name"] for p in prospects] == ["Hopeful Hill"]


def test_add_project_does_not_add_a_default_prospect_alongside_a_real_one(repo):
    """If the project was created with ensure_default_prospect=False
    (e.g. a caller about to add its own real-named prospect right
    away, the way db/seed.py does), a later plain add_project re-save
    must not retroactively add a redundant default on top of the real
    one."""
    repo.add_project("Hopeful Hill", "HH1", country="Guyana", ensure_default_prospect=False)
    repo.add_prospect("Real Prospect Name", "Hopeful Hill")
    repo.add_project("Hopeful Hill", "HH1", country="Guyana", tenement_stage="prospecting")
    prospects = repo.list_prospects("Hopeful Hill")
    assert [p["name"] for p in prospects] == ["Real Prospect Name"]


def test_seed_defaults_does_not_get_duplicate_prospects():
    """The real regression caught while building this fix: seed.py adds
    a project, then its own real-named prospect, in two separate steps
    -- add_project's own default-prospect guarantee must not race ahead
    and insert a redundant same-named placeholder before the real one
    lands."""
    from db.seed import seed_defaults

    r = Repository(":memory:")
    seed_defaults(r)
    assert [p["name"] for p in r.list_prospects("Puruni 3 Blocks")] == ["J87-1"]
    assert [p["name"] for p in r.list_prospects("ASUNAFU")] == ["AKROFUFU"]
    r.close()


def test_self_heals_a_project_with_zero_prospects_from_before_this_fix_existed(tmp_path):
    """Simulates a real on-disk database that already has the glitch
    (a project with no prospect, e.g. from an older build) -- restarting
    the app (a fresh Repository against the same file) must repair it
    without any user action."""
    path = str(tmp_path / "fieldcapture.db")
    r1 = Repository(path)
    r1.conn.execute("INSERT INTO projects (name, pit_prefix, country) VALUES ('Broken Project', 'BRK', 'Guyana')")
    r1.conn.commit()
    assert r1.list_prospects("Broken Project") == []
    r1.close()

    r2 = Repository(path)
    prospects = r2.list_prospects("Broken Project")
    assert len(prospects) == 1
    assert prospects[0]["name"] == "Broken Project"
    r2.close()


def test_self_heal_never_touches_a_project_that_already_has_a_real_prospect(tmp_path):
    path = str(tmp_path / "fieldcapture.db")
    r1 = Repository(path)
    r1.add_project("Fine Project", "FP1", country="Guyana", ensure_default_prospect=False)
    r1.add_prospect("Real Name", "Fine Project")
    r1.close()

    r2 = Repository(path)
    assert [p["name"] for p in r2.list_prospects("Fine Project")] == ["Real Name"]
    r2.close()


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield app, c


def test_a_newly_initialised_project_is_immediately_selectable_on_pits_new(client):
    """The end-to-end regression check: create a company + project
    through the real /projects routes, then confirm it's immediately a
    real <option> in /pits/new's own Prospect selector -- not just
    present somewhere in the page body (a flash message would also
    satisfy that, and did, in an earlier buggy version of this test)."""
    app, c = client
    c.post("/companies/new", data={"name": "Acme Mining"})
    c.post(
        "/projects/new",
        data={
            "name": "Hopeful Hill", "pit_prefix": "HH1", "country": "Guyana",
            "company": "Acme Mining", "tenement_stage": "prospecting", "redirect_to": "projects_page",
        },
    )

    resp = c.get("/pits/new")
    html = resp.data.decode()
    assert '<option value="Hopeful Hill"' in html
    assert "Acme Mining / Hopeful Hill / Hopeful Hill" in html


def test_the_pit_paste_page_also_shows_the_newly_initialised_project(client):
    app, c = client
    c.post("/companies/new", data={"name": "Acme Mining"})
    c.post(
        "/projects/new",
        data={
            "name": "Hopeful Hill", "pit_prefix": "HH1", "country": "Guyana",
            "company": "Acme Mining", "tenement_stage": "prospecting", "redirect_to": "projects_page",
        },
    )
    resp = c.get("/pits/paste")
    assert '<option value="Hopeful Hill"' in resp.data.decode()


def test_initialising_a_pit_under_the_auto_created_default_prospect_works_end_to_end(client):
    """Not just visible in the dropdown -- actually usable to log a
    real pit, proving the sync is more than cosmetic."""
    app, c = client
    c.post("/companies/new", data={"name": "Acme Mining"})
    c.post(
        "/projects/new",
        data={
            "name": "Hopeful Hill", "pit_prefix": "HH1", "country": "Guyana",
            "company": "Acme Mining", "tenement_stage": "prospecting", "redirect_to": "projects_page",
        },
    )
    resp = c.post(
        "/pits/new",
        data={
            "prospect": "Hopeful Hill", "pit_number": "001", "max_depth_m": "1.0", "planned_intervals": "1",
            "easting": "100", "northing": "200", "rl": "50", "date": "2026-01-01", "logger": "Field Geo",
            "landform": "alluvial", "comments": "washing completed",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    pit = app.repo.get_pit("HH1001")
    assert pit is not None
    assert pit.project == "Hopeful Hill"
