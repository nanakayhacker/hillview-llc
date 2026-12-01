"""
Repository-level tests for the company/country/tenement project module
(core/project_setup.py's rules, enforced in db/repository.py).
"""
import datetime as dt

import pytest

from core.models import IntervalInput, PitHeader
from db.repository import Repository, RepositoryError


@pytest.fixture
def repo():
    r = Repository(":memory:")
    yield r
    r.close()


def test_add_project_with_company_and_country(repo):
    repo.add_company("Acme Mining")
    repo.add_project("Tenement One", "TEN", company="Acme Mining", country="Guyana", tenement_stage="prospecting")
    rows = repo.list_projects()
    row = next(r for r in rows if r["name"] == "Tenement One")
    assert row["company"] == "Acme Mining"
    assert row["country"] == "Guyana"
    assert row["tenement_stage"] == "prospecting"


def test_list_projects_filters_by_company_and_country(repo):
    repo.add_company("Acme Mining")
    repo.add_project("A", "AAA", company="Acme Mining", country="Guyana")
    repo.add_project("B", "BBB", company="Acme Mining", country="Ghana")
    repo.add_project("C", "CCC", company=None, country="Guyana")

    by_company = repo.list_projects(company="Acme Mining")
    assert {r["name"] for r in by_company} == {"A", "B"}

    by_country = repo.list_projects(country="Guyana")
    assert {r["name"] for r in by_country} == {"A", "C"}


def test_add_project_rejects_a_colliding_pit_prefix(repo):
    repo.add_project("Project One", "ABC", country="Guyana")
    with pytest.raises(RepositoryError):
        repo.add_project("Project Two", "ABC", country="Ghana")
    # the first project is untouched
    assert repo.list_projects(country="Guyana")[0]["name"] == "Project One"


def test_add_project_same_name_updates_rather_than_duplicates(repo):
    repo.add_project("Project One", "ABC", country="Guyana")
    repo.add_project("Project One", "ABC", country="Guyana", tenement_stage="reconnaissance")
    rows = repo.list_projects()
    assert len(rows) == 1
    assert rows[0]["tenement_stage"] == "reconnaissance"


def _seed_pit(repo, project, pit_id):
    repo.add_project(project, pit_id[:3], country="Guyana")
    repo.add_prospect(f"{project} Prospect", project)
    pit = PitHeader(
        pit_id=pit_id, project=project, prospect=f"{project} Prospect", max_depth_m=1.0, planned_intervals=1,
        easting=1.0, northing=1.0, rl=1.0, logger="T", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    )
    repo.create_pit(pit)
    repo.save_interval(IntervalInput(pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology="GRAVEL",
                                      color="BR", zone="ORE", headpan_count=100, au_weight_g=0.2))


def test_delete_project_removes_all_of_its_data(repo):
    _seed_pit(repo, "DoomedProject", "DMD001")
    assert repo.get_pit("DMD001") is not None
    assert repo.get_intervals("DMD001")

    repo.delete_project("DoomedProject")

    assert repo.get_pit("DMD001") is None
    assert repo.get_intervals("DMD001") == []
    assert repo.get_intercepts("DMD001") == []
    assert repo.list_prospects("DoomedProject") == []
    assert all(r["name"] != "DoomedProject" for r in repo.list_projects())


def test_delete_project_recomputes_a_block_that_loses_all_its_pits(repo):
    from core.models import Block
    _seed_pit(repo, "DoomedProject", "DMD001")
    repo.create_block(Block(block_id="B1", target_name=None, area_sqm=100, density_t_m3=1.5, pit_ids=["DMD001"]))
    assert repo.get_block("B1") is not None

    repo.delete_project("DoomedProject")

    # the block shell survives (it is not itself project-scoped), but its
    # estimate is gone since it has no pits left to compute from
    assert repo.get_block("B1").pit_ids == []
    estimate_rows = repo.conn.execute("SELECT * FROM block_estimates WHERE block_id='B1'").fetchall()
    assert estimate_rows == []
