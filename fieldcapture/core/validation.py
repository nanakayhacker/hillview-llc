"""
Module 1 validation rules -- interval chaining, the Total Depth cross-
check, the Au Weight input rule, and the fixed dropdown enumerations.

Every check here returns a `ValidationError` (or a list of them) rather
than raising, so the Flask UI can show *all* problems with a save at once
instead of stopping at the first one -- and so a batch integrity sweep over
already-curated data (the Round-2 instruction: "surface data issues, never
silently fix") can run the same functions non-interactively.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.models import IntervalInput, PitHeader

# ---------------------------------------------------------------------------
# Fixed enumerations -- given verbatim in the request, NOT derived from the
# messy historical free text (which has drift like "Alluvium" vs "Alluvial",
# "rehabed" vs "rehabded"/"rehabd").
# ---------------------------------------------------------------------------

LANDFORM_OPTIONS: tuple[str, ...] = (
    "alluvial",
    "colluvial",
    "residual",
    "alluvial distal valleys",
    "alluvial sheetwash",
    "terrace",
    "mottle zone",
    # Added for the Asunafu historical import (scripts/import_asunafu_historical.py):
    # a real, distinct landform observed in ASUNAFU COLLAR DATA that Puruni's own
    # data never produced, not a typo of anything already above -- see docs/DATA_ISSUES.md.
    "floodplain",
    # Added for the Puruni historical import (scripts/import_puruni_historical.py):
    # a real, recurring landform (26+ real rows across several spellings --
    # "Marshy Land"/"Marshy land"/"Masrshy swamp") that doesn't match any
    # entry above -- see docs/DATA_ISSUES.md.
    "marshy land",
)

COMMENTS_OPTIONS: tuple[str, ...] = (
    "Logging completed and pit rehabed",
    "pit caving",
    "washing completed",
    "logged but not washed",
    "fully logged washed and rehabed",
)

# Flagged gap, not yet confirmed by the user (see plan): needed to make the
# PITS DATA -> 3D_DATA_FORMAT!COLLAR export lossless. Real observed values,
# whitespace-normalised, EXCLUDING the rows where the source data had the
# logger's own name in this column by mistake (a genuine column-mapping
# defect -- see docs/DATA_ISSUES.md).
PIT_TYPE_OPTIONS: tuple[str, ...] = (
    "Bulk Sampling",
    "Manual Pitting",
    "Dam Excavation",
)

PIT_CONDITION_OPTIONS: tuple[str, ...] = (
    "Gravely unit realised",
    "Full gravel layer could not be realised due to pit caving in",
    "No gravely unit intercepted",
)


@dataclass(frozen=True)
class ValidationError:
    field: str
    message: str
    pit_id: str | None = None
    seq: int | None = None


# ---------------------------------------------------------------------------
# Interval chaining (Module 1, "Pit initialisation / interval-chaining
# workflow"): FROM[0] = 0, FROM[i] = TO[i-1], and the running total can
# never exceed the pit's declared Total Depth.
# ---------------------------------------------------------------------------


def validate_interval_chain(intervals: list[IntervalInput]) -> list[ValidationError]:
    errors: list[ValidationError] = []
    ordered = sorted(intervals, key=lambda iv: iv.seq)
    for i, iv in enumerate(ordered):
        expected_from = 0.0 if i == 0 else ordered[i - 1].to_m
        if iv.from_m != expected_from:
            errors.append(
                ValidationError(
                    field="from_m",
                    pit_id=iv.pit_id,
                    seq=iv.seq,
                    message=(
                        f"interval {iv.seq}: FROM must equal {expected_from:g} "
                        f"(0 for the first interval, else the previous interval's TO); got {iv.from_m:g}"
                    ),
                )
            )
        if iv.to_m <= iv.from_m:
            errors.append(
                ValidationError(
                    field="to_m",
                    pit_id=iv.pit_id,
                    seq=iv.seq,
                    message=f"interval {iv.seq}: TO ({iv.to_m:g}) must be greater than FROM ({iv.from_m:g})",
                )
            )
    return errors


def check_total_depth_consistency(
    pit: PitHeader, intervals: list[IntervalInput]
) -> list[ValidationError]:
    """The Round-2 rule, verbatim: `max(TO)` across a pit's intervals must
    equal `TOTAL DEPTH/m` exactly -- a difference of zero, else it's an
    error. Run both live (block a TO that would overshoot Max Depth) and
    as a batch sweep over already-curated/imported pits."""
    if not intervals:
        return []
    max_to = max(iv.to_m for iv in intervals)
    if max_to != pit.max_depth_m:
        return [
            ValidationError(
                field="max_depth_m",
                pit_id=pit.pit_id,
                message=(
                    f"TOTAL DEPTH/m ({pit.max_depth_m:g}) does not tally with the pit's "
                    f"logged max(TO) ({max_to:g}); difference = {max_to - pit.max_depth_m:g}, must be zero"
                ),
            )
        ]
    return []


def would_exceed_max_depth(pit: PitHeader, candidate_to_m: float) -> bool:
    """Live guard while capturing: block a TO that would overshoot Max
    Depth before it's ever saved, rather than only catching it in a batch
    sweep afterwards."""
    return candidate_to_m > pit.max_depth_m


# ---------------------------------------------------------------------------
# Au Weight (g): numeric, >= 0, stored/displayed to 4 decimal places.
# `None` (not yet assayed) stays distinct from `0.0000` (assayed, nil) --
# see the plan's note on the spec's "no whole number inputs" wording.
# ---------------------------------------------------------------------------


def validate_au_weight(raw: object) -> tuple[float | None, ValidationError | None]:
    """Returns (normalised_value, error). `raw is None` -> (None, None):
    not yet assayed, perfectly valid. A real value must be numeric and
    non-negative; it is rounded to 4 decimal places on the way in so every
    stored value already carries the precision the spec requires, rather
    than trusting the UI to format it."""
    if raw is None or raw == "":
        return None, None
    if isinstance(raw, str):
        try:
            raw = float(raw)
        except ValueError:
            return None, ValidationError(field="au_weight_g", message=f"Au WEIGHT (g) must be numeric, got {raw!r}")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, ValidationError(field="au_weight_g", message=f"Au WEIGHT (g) must be numeric, got {raw!r}")
    if raw < 0:
        return None, ValidationError(field="au_weight_g", message=f"Au WEIGHT (g) cannot be negative, got {raw:g}")
    return round(float(raw), 4), None


# ---------------------------------------------------------------------------
# Pit ID uniqueness -- checked by the caller against `db.repository`'s
# `pits` table; this just centralises the message so the UI and any batch
# import path report it identically.
# ---------------------------------------------------------------------------


def duplicate_pit_id_error(pit_id: str) -> ValidationError:
    return ValidationError(field="pit_id", pit_id=pit_id, message=f"Pit ID {pit_id!r} already exists")
