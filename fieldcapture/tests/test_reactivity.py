import datetime as dt

import pytest

from core.models import Block, IntervalInput, PitHeader
from db.repository import Repository


@pytest.fixture
def repo():
    r = Repository(":memory:")
    yield r
    r.close()


def _make_pit(repo, pit_id="PRN900", max_depth_m=1.5):
    pit = PitHeader(
        pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=max_depth_m,
        planned_intervals=3, easting=230000, northing=696000, rl=99, logger="John Owusu Konduah",
        date=dt.date(2026, 4, 5), landform="alluvial", comments="Logging completed and pit rehabed",
    )
    repo.create_pit(pit)
    return pit


def _save(repo, pit_id, seq, from_m, to_m, headpan, au_weight):
    errors = repo.save_interval(
        IntervalInput(
            pit_id=pit_id, seq=seq, from_m=from_m, to_m=to_m, lithology="GRAVEL", color="BR", zone="ORE",
            headpan_count=headpan, au_weight_g=au_weight,
        )
    )
    assert errors == [], errors
    return errors


def test_end_to_end_cascade_fires_without_a_manual_rerun_step(repo):
    _make_pit(repo)
    block = Block(block_id="1A", target_name="BLOCK 1A", area_sqm=1000.0, density_t_m3=1.5, pit_ids=["PRN900"])
    repo.create_block(block)

    # Not yet assayed: no pit grade, no intercept, no block estimate.
    washed, blockg, bulk = repo.get_pit_aggregates("PRN900")
    assert washed is None
    assert repo.get_intercepts("PRN900") == []
    assert repo.get_block_estimate("1A") is None

    # Log all three intervals, but leave Au Weight unset -- still not assayed.
    _save(repo, "PRN900", 1, 0.0, 0.5, headpan=100, au_weight=None)
    _save(repo, "PRN900", 2, 0.5, 1.0, headpan=100, au_weight=None)
    _save(repo, "PRN900", 3, 1.0, 1.5, headpan=100, au_weight=None)
    assert repo.get_intercepts("PRN900") == []
    assert repo.get_block_estimate("1A") is None

    # Fill in the first two assays -- STILL not fully assayed (interval 3 is None).
    _save(repo, "PRN900", 1, 0.0, 0.5, headpan=100, au_weight=0.1125)  # grade 0.09
    _save(repo, "PRN900", 2, 0.5, 1.0, headpan=100, au_weight=0.1125)  # grade 0.09
    assert repo.get_intercepts("PRN900") == []
    assert repo.get_block_estimate("1A") is None

    # Fill in the last assay -- the pit is NOW fully assayed. No manual
    # "run Module 3" or "recompute block" call anywhere in this test from
    # here on -- it all happens inside save_interval.
    _save(repo, "PRN900", 3, 1.0, 1.5, headpan=100, au_weight=0.1125)  # grade 0.09

    washed, blockg, bulk = repo.get_pit_aggregates("PRN900")
    assert washed == pytest.approx(0.09)

    intercepts = repo.get_intercepts("PRN900")
    assert len(intercepts) == 1
    assert intercepts[0].total_thickness_m == pytest.approx(1.5)
    assert intercepts[0].average_grade_g_m3 == pytest.approx(0.09)

    estimate_before = repo.get_block_estimate("1A")
    assert estimate_before is not None
    assert estimate_before.average_grade_g_m3 == pytest.approx(0.09)

    # Now edit ONE interval's Au Weight (e.g. a corrected lab result) and
    # confirm the whole chain updates on its own: pit grade -> intercept
    # -> the owning block's resource estimate, all three, from one write.
    _save(repo, "PRN900", 3, 1.0, 1.5, headpan=100, au_weight=0.225)  # grade 0.18, was 0.09

    washed_after, _, _ = repo.get_pit_aggregates("PRN900")
    assert washed_after != pytest.approx(0.09)
    assert washed_after > washed

    intercepts_after = repo.get_intercepts("PRN900")
    assert intercepts_after[0].average_grade_g_m3 != pytest.approx(0.09)
    assert intercepts_after[0].average_grade_g_m3 > intercepts[0].average_grade_g_m3

    estimate_after = repo.get_block_estimate("1A")
    assert estimate_after.average_grade_g_m3 != pytest.approx(estimate_before.average_grade_g_m3)
    assert estimate_after.resource_oz > estimate_before.resource_oz


def test_total_depth_consistency_check_is_a_batch_sweep_not_a_live_block(repo):
    """The pit does not have to reach Max Depth on every single save (a
    pit mid-logging legitimately hasn't yet) -- but the batch sweep must
    catch it once the geologist believes the pit is finished short of its
    declared depth."""
    _make_pit(repo, pit_id="PRN901", max_depth_m=3.0)
    _save(repo, "PRN901", 1, 0.0, 1.0, headpan=None, au_weight=None)
    assert repo.check_pit_total_depth("PRN901") != []  # only reaches 1m of 3m

    _save(repo, "PRN901", 2, 1.0, 2.0, headpan=None, au_weight=None)
    _save(repo, "PRN901", 3, 2.0, 3.0, headpan=None, au_weight=None)
    assert repo.check_pit_total_depth("PRN901") == []  # now reaches exactly 3m


def test_save_interval_rejects_without_writing_on_chain_violation(repo):
    _make_pit(repo, pit_id="PRN902", max_depth_m=1.0)
    errors = repo.save_interval(
        IntervalInput(pit_id="PRN902", seq=1, from_m=0.2, to_m=1.0, lithology="GRAVEL", color="BR", zone="ORE")
    )
    assert errors != []
    assert repo.get_intervals("PRN902") == []  # nothing written


def test_duplicate_pit_id_is_rejected(repo):
    _make_pit(repo, pit_id="PRN903")
    from db.repository import RepositoryError

    with pytest.raises(RepositoryError):
        _make_pit(repo, pit_id="PRN903")
