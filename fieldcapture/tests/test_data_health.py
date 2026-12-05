"""
Feature 7 -- the per-project Data Health report. `save_interval`
already prevents chain/Total-Depth/negative-value corruption at write
time (see tests/test_reactivity.py and core/validation.py itself), so
these tests only exercise the workflow-status aggregation this report
adds: incomplete pits, pending-assay intervals, missing headpan
counts, and comments/data status mismatches.
"""
import datetime as dt

import pytest

from core.data_health import compute_project_data_health
from core.models import IntervalInput, PitHeader
from db.repository import Repository


@pytest.fixture
def repo():
    r = Repository(":memory:")
    yield r
    r.close()


def _pit(repo, pit_id, planned_intervals=3, max_depth_m=1.5, comments="Logging completed and pit rehabed"):
    pit = PitHeader(
        pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=max_depth_m,
        planned_intervals=planned_intervals, easting=230000, northing=696000, rl=99, logger="T",
        date=dt.date(2026, 4, 5), landform="alluvial", comments=comments,
    )
    repo.create_pit(pit)
    return pit


def _interval(repo, pit_id, seq, from_m, to_m, zone="ORE", headpan_count=100, au_weight_g=0.1):
    errors = repo.save_interval(IntervalInput(
        pit_id=pit_id, seq=seq, from_m=from_m, to_m=to_m, lithology="GRAVEL", color="BR", zone=zone,
        headpan_count=headpan_count, au_weight_g=au_weight_g,
    ))
    assert errors == [], errors


def test_a_project_with_no_pits_is_perfectly_healthy(repo):
    health = compute_project_data_health(repo, "Puruni 3 Blocks")
    assert health.n_pits == 0
    assert health.issues == []


def test_a_fully_logged_and_assayed_pit_raises_no_issues(repo):
    _pit(repo, "PRN900", planned_intervals=1, max_depth_m=0.5)
    _interval(repo, "PRN900", 1, 0.0, 0.5)
    health = compute_project_data_health(repo, "Puruni 3 Blocks")
    assert health.n_pits == 1
    assert health.issues == []


def test_fewer_logged_intervals_than_planned_is_flagged_incomplete(repo):
    _pit(repo, "PRN900", planned_intervals=3, max_depth_m=1.5)
    _interval(repo, "PRN900", 1, 0.0, 0.5)
    health = compute_project_data_health(repo, "Puruni 3 Blocks")
    assert health.n_incomplete_pits == 1
    assert any(i.kind == "incomplete" and i.pit_id == "PRN900" for i in health.issues)


def test_an_interval_with_no_au_weight_is_counted_as_pending_assay(repo):
    _pit(repo, "PRN900", planned_intervals=1, max_depth_m=0.5, comments="logged but not washed")
    _interval(repo, "PRN900", 1, 0.0, 0.5, au_weight_g=None)
    health = compute_project_data_health(repo, "Puruni 3 Blocks")
    assert health.n_pending_assay_intervals == 1
    assert health.n_pending_assay_pits == 1
    # not yet assayed is the honest, expected state for "logged but not washed" -- no mismatch
    assert health.n_status_mismatch_pits == 0


def test_an_ore_interval_with_no_headpan_count_is_flagged(repo):
    _pit(repo, "PRN900", planned_intervals=1, max_depth_m=0.5)
    _interval(repo, "PRN900", 1, 0.0, 0.5, headpan_count=None)
    health = compute_project_data_health(repo, "Puruni 3 Blocks")
    assert health.n_missing_headpan_intervals == 1
    assert any(i.kind == "missing_headpan" and i.pit_id == "PRN900" for i in health.issues)


def test_a_non_ore_interval_with_no_headpan_count_is_never_flagged(repo):
    _pit(repo, "PRN900", planned_intervals=1, max_depth_m=0.5)
    _interval(repo, "PRN900", 1, 0.0, 0.5, zone="OVERBURDEN", headpan_count=None, au_weight_g=None)
    health = compute_project_data_health(repo, "Puruni 3 Blocks")
    assert health.n_missing_headpan_intervals == 0


def test_comments_claim_washed_but_nothing_assayed_is_a_status_mismatch(repo):
    _pit(repo, "PRN900", planned_intervals=1, max_depth_m=0.5, comments="washing completed")
    _interval(repo, "PRN900", 1, 0.0, 0.5, au_weight_g=None)
    health = compute_project_data_health(repo, "Puruni 3 Blocks")
    assert health.n_status_mismatch_pits == 1
    assert any(i.kind == "status_mismatch" and i.pit_id == "PRN900" for i in health.issues)


def test_comments_claim_not_washed_but_an_au_weight_is_recorded_is_a_status_mismatch(repo):
    _pit(repo, "PRN900", planned_intervals=1, max_depth_m=0.5, comments="logged but not washed")
    _interval(repo, "PRN900", 1, 0.0, 0.5, au_weight_g=0.2)
    health = compute_project_data_health(repo, "Puruni 3 Blocks")
    assert health.n_status_mismatch_pits == 1


def test_a_pit_with_zero_logged_intervals_only_raises_incomplete_not_a_status_mismatch(repo):
    _pit(repo, "PRN900", planned_intervals=2, max_depth_m=1.0, comments="washing completed")
    health = compute_project_data_health(repo, "Puruni 3 Blocks")
    assert health.n_incomplete_pits == 1
    assert health.n_status_mismatch_pits == 0  # nothing logged yet -- "incomplete" already says so, no double-flag


def test_other_projects_pits_are_never_counted(repo):
    repo.add_project("Other Project", "OTH", ensure_default_prospect=False)
    pit = PitHeader(
        pit_id="OTH001", project="Other Project", prospect="X", max_depth_m=0.5,
        planned_intervals=1, easting=0, northing=0, rl=0, logger="T",
        date=dt.date(2026, 4, 5), landform="alluvial", comments="washing completed",
    )
    repo.create_pit(pit)
    health = compute_project_data_health(repo, "Puruni 3 Blocks")
    assert health.n_pits == 0
