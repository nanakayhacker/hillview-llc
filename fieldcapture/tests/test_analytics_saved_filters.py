"""
Feature 8 -- named, reusable Analytics filters ("Subsets").
`Repository.save_analytics_filter` duck-types its `f` argument (a
`core.filtering.AnalyticsFilter`) rather than importing the dataclass,
since `core.filtering` itself imports `Repository` and importing it
back would be circular -- these tests build a real `AnalyticsFilter`
to prove the round trip works end to end regardless.
"""
import datetime as dt

import pytest

from core.filtering import AnalyticsFilter
from db.repository import Repository


@pytest.fixture
def repo():
    r = Repository(":memory:")
    r.add_project("FL", "FL", country="Guyana")
    yield r
    r.close()


def test_save_and_get_round_trips_every_field(repo):
    f = AnalyticsFilter(
        date_from=dt.date(2026, 1, 1), date_to=dt.date(2026, 3, 1),
        shape_kind="block", shape_id="B1", grade_min=0.1, grade_max=0.9,
    )
    filter_id = repo.save_analytics_filter("FL", "Q1 high grade", f)
    row = repo.get_analytics_filter(filter_id)
    assert row["project"] == "FL"
    assert row["name"] == "Q1 high grade"
    assert row["date_from"] == "2026-01-01"
    assert row["date_to"] == "2026-03-01"
    assert row["shape_kind"] == "block"
    assert row["shape_id"] == "B1"
    assert row["grade_min"] == 0.1
    assert row["grade_max"] == 0.9


def test_save_with_an_existing_name_overwrites_it_rather_than_duplicating(repo):
    repo.save_analytics_filter("FL", "My subset", AnalyticsFilter(shape_kind="block", shape_id="B1"))
    second_id = repo.save_analytics_filter("FL", "My subset", AnalyticsFilter(shape_kind="block", shape_id="B2"))
    filters = repo.list_analytics_filters("FL")
    assert len(filters) == 1
    assert filters[0]["shape_id"] == "B2"
    assert filters[0]["id"] == second_id


def test_list_analytics_filters_only_returns_that_projects_own(repo):
    repo.add_project("Other", "OTH", ensure_default_prospect=False)
    repo.save_analytics_filter("FL", "FL subset", AnalyticsFilter())
    repo.save_analytics_filter("Other", "Other subset", AnalyticsFilter())
    names = {f["name"] for f in repo.list_analytics_filters("FL")}
    assert names == {"FL subset"}


def test_delete_analytics_filter_removes_it(repo):
    filter_id = repo.save_analytics_filter("FL", "Temp", AnalyticsFilter())
    repo.delete_analytics_filter(filter_id)
    assert repo.get_analytics_filter(filter_id) is None
    assert repo.list_analytics_filters("FL") == []


def test_get_unknown_filter_id_returns_none(repo):
    assert repo.get_analytics_filter(99999) is None
