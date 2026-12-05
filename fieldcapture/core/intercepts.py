"""
Module 3 -- Significant Intersections, fully automatic.

Per the user's explicit instruction, this runs with **no manual confirm
step**, straight off Module 1's completed (logged + assayed) data, with
an explicit **cutoff grade of 0.09 g/m³**.

Reverse-engineered from `13072026_Significant_Intersections.xlsx`
(`summary `/`Significant Intercepts` sheets, read with `data_only=False`).
Two things verified directly against that real file, not assumed:

- The composite's own display grade (e.g. PRN001's `1.9 m @ 0.09 g/m³`,
  true value `0.0890909...`) rounds to the cutoff at 2 decimal places --
  so the acceptance test here compares the **rounded** volume-weighted
  average against the cutoff, not a raw float `>=`. Without that, the one
  real worked example in the file (PRN001, average 0.089091) would fail
  its own reported cutoff by a hair.
- A short, clearly barren interval can be *bridged over* -- excluded
  entirely from the window's thickness/grade sums, not merely tolerated
  inside them -- to connect two separately-qualifying runs into one
  reported intercept (`raw_Sub Block Grades` and the `summary ` sheet's
  own `Total Thickness` formula for PRN002 is literally
  `=D8+D9+D11+D12+D13`, skipping row 10). Per the user's own explicit
  geological heuristic, this is a **horizon-count** rule, not a thickness
  threshold: internal waste spanning up to two consecutive horizons
  (intervals) may be bridged, however thick or thin each one is --
  `DEFAULT_MAX_BRIDGE_HORIZONS = 2` below (PRN002's own real single-row
  bridge is the 1-horizon case of this same rule).
- A composite never crosses a zone boundary (verified against PRN001: its
  seed interval, 1.85-2.5 m ORE at grade 0.1409, sits directly above a
  2.5-3.0 m SAPROCK interval small enough in volume that a bare
  volume-weighted-average test alone would happily absorb it -- the real
  file's composite stops at the ORE/SAPROCK contact instead). This same
  rule is what already satisfies the user's separate instruction that
  non-mineralized OVERBURDEN (grade below cutoff) must never enter a
  window's weight: an OVERBURDEN interval below cutoff can never be
  bridged into (or seed) an ORE/CLAY/SAPROLITE/SAPROCK window, since
  bridging and growth are both zone-locked to the window's own seed zone.
  An OVERBURDEN interval only ever enters a result at all if it is
  itself a qualifying seed (grade >= cutoff) -- i.e. mineralized enough
  to count on its own terms, exactly as instructed.

**Two honesty notes, not hidden assumptions:**

1. `13072026_Significant_Intersections.xlsx` computes its row-level
   `Grade (g/m³)` from a `Measured Volume (m3)` column that does **not**
   match Module 1's own headpan-derived Box Volume for the same physical
   interval (PRN001, 0.6-1.2 m: that file's Measured Volume is a flat
   `1.1 m3`; `PITS DATA`'s own Box Volume formula gives `1.5375 m3` from
   123 headpans). That's a real methodology difference between two of the
   user's own source files, not a typo -- flagged here rather than
   quietly picked one to match the other. This engine uses Module 1's own
   Box Volume/grade consistently (the single captured source of truth
   this whole system exists to establish), so a freshly-computed
   intercept here will not always reproduce that file's historical
   number for the same pit -- it reproduces the *algorithm*, verified
   against the real bridging/zone-boundary behaviour, on this system's
   own self-consistent grade.
2. Under the new 0.09 cutoff, PRN002's *historical* "2 m @ 0.04 g/m³"
   entry does not qualify under either volume convention -- none of its
   interval grades reach 0.09, and neither does any window average built
   from them. That number was produced under a different (lower) cutoff
   regime than the one specified now; this engine applies 0.09 literally,
   as instructed, and reports no intercept for a pit that doesn't clear
   it, rather than reverse-engineering a rule that forces a match.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.computations import compute_interval, compute_secondary_grade_g_m3
from core.models import IntervalInput, SignificantIntercept

DEFAULT_CUTOFF_G_M3 = 0.09
# The user's own explicit geological heuristic: "internal waste within two
# horizons of significant gold assay value is allowed" -- a count of
# consecutive sub-cutoff intervals (horizons), not a thickness threshold.
# PRN002's real single-row bridge (a ~0.5 m, ~0.00009 g/m³ interval
# bridged between two ore-grade groups) is the 1-horizon case of this
# same rule.
DEFAULT_MAX_BRIDGE_HORIZONS = 2


@dataclass
class _Row:
    seq: int
    zone: str
    from_m: float
    to_m: float
    thickness_m: float
    volume_m3: float | None
    grade_g_m3: float | None


def _rows_for_pit(intervals: list[IntervalInput]) -> list[_Row]:
    ordered = sorted(intervals, key=lambda iv: iv.seq)
    rows: list[_Row] = []
    for iv in ordered:
        c = compute_interval(iv)
        rows.append(
            _Row(
                seq=iv.seq,
                zone=iv.zone,
                from_m=iv.from_m,
                to_m=iv.to_m,
                thickness_m=c.thickness_m,
                volume_m3=c.box_volume_m3,
                grade_g_m3=c.washed_sect_grade_g_m3,
            )
        )
    return rows


def _volume_weighted_avg(rows: list[_Row], idx: set[int]) -> float | None:
    pairs = [(rows[i].volume_m3, rows[i].grade_g_m3) for i in idx if rows[i].volume_m3 and rows[i].grade_g_m3 is not None]
    if not pairs:
        return None
    total_v = sum(v for v, _ in pairs)
    if not total_v:
        return None
    return sum(v * g for v, g in pairs) / total_v


def _rounded_ge(value: float | None, cutoff: float, ndigits: int = 2) -> bool:
    return value is not None and round(value, ndigits) >= round(cutoff, ndigits)


def _grow(idx: set[int], rows: list[_Row], step: int, cutoff: float, max_bridge_horizons: int) -> set[int]:
    """Grows a window one interval at a time, never crossing a zone
    boundary. Verified necessary against the real PRN001 example: its
    1.85-2.5 m ORE interval (grade 0.1409, the seed) sits directly above a
    2.5-3.0 m SAPROCK interval (grade 0.048) -- small enough in volume
    that a bare volume-weighted-average test alone would happily absorb
    it, but the real file's composite stops at the ORE/SAPROCK contact.
    Reported "significant intersections" are an ORE-zone concept; they do
    not bleed into bedrock, no matter what the arithmetic alone would
    allow. This same zone lock is also what keeps a non-mineralized
    OVERBURDEN interval out of an ORE/CLAY/SAPROLITE/SAPROCK window's
    weight entirely -- it can never be bridged into a different zone's
    window, seed or not.
    """
    n = len(rows)
    current = set(idx)
    zone = rows[next(iter(idx))].zone
    while True:
        edge = max(current) if step == 1 else min(current)
        candidate = edge + step
        if not (0 <= candidate < n) or rows[candidate].volume_m3 is None or rows[candidate].zone != zone:
            break
        trial = current | {candidate}
        if _rounded_ge(_volume_weighted_avg(rows, trial), cutoff):
            current = trial
            continue
        # Bridging: skip up to `max_bridge_horizons` consecutive sub-cutoff
        # intervals entirely (excluded from the window's own thickness/
        # grade weighting, not merely tolerated inside it; still within
        # the same zone) to reach further qualifying material beyond
        # them -- a horizon-COUNT rule, independent of each skipped
        # interval's own thickness.
        probe = candidate
        bridged = 0
        advanced = False
        while bridged < max_bridge_horizons:
            if not (0 <= probe < n) or rows[probe].volume_m3 is None or rows[probe].zone != zone:
                break
            bridged += 1
            beyond = probe + step
            if 0 <= beyond < n and rows[beyond].volume_m3 is not None and rows[beyond].zone == zone:
                trial2 = current | {beyond}  # every bridged row in between stays excluded
                if _rounded_ge(_volume_weighted_avg(rows, trial2), cutoff):
                    current = trial2
                    advanced = True
                    break
            probe = beyond
        if advanced:
            continue
        break
    return current


def _merge_overlapping(windows: list[set[int]]) -> list[set[int]]:
    spans = sorted(windows, key=lambda w: min(w))
    merged: list[set[int]] = []
    for w in spans:
        if merged and max(merged[-1]) >= min(w) - 1 and (max(merged[-1]) >= min(w)):
            merged[-1] |= w
        else:
            merged.append(set(w))
    return merged


def _pit_windows(
    pit_id: str,
    intervals: list[IntervalInput],
    cutoff_g_m3: float = DEFAULT_CUTOFF_G_M3,
    max_bridge_horizons: int = DEFAULT_MAX_BRIDGE_HORIZONS,
) -> list[tuple[set[int], list[_Row]]]:
    """The window-selection half of `compute_pit_intercepts`, extracted
    as its own pure function (Feature 1) so Au's own qualifying windows
    -- seeded, grown, bridged, merged, exactly as before -- can be
    reused by `compute_secondary_intercept_grades` below without a
    second, independently-cut window for a secondary analyte. Same
    logic, same behaviour as before this function existed;
    `compute_pit_intercepts` itself still has the exact signature/
    output it always did, covered by this module's own golden tests.
    Each returned tuple pairs one window (its row indices) with the
    SAME shared `rows` list -- not a per-window copy, just the
    convenient shape a caller needs without a second call into this
    module's own private `_rows_for_pit`."""
    rows = _rows_for_pit(intervals)
    seeds = [i for i, r in enumerate(rows) if _rounded_ge(r.grade_g_m3, cutoff_g_m3)]
    if not seeds:
        return []

    windows = []
    for seed in seeds:
        window = {seed}
        window = _grow(window, rows, +1, cutoff_g_m3, max_bridge_horizons)
        window = _grow(window, rows, -1, cutoff_g_m3, max_bridge_horizons)
        windows.append(window)

    return [(w, rows) for w in _merge_overlapping(windows)]


def compute_pit_intercepts(
    pit_id: str,
    intervals: list[IntervalInput],
    cutoff_g_m3: float = DEFAULT_CUTOFF_G_M3,
    max_bridge_horizons: int = DEFAULT_MAX_BRIDGE_HORIZONS,
) -> list[SignificantIntercept]:
    """One pit can, in principle, yield more than one disjoint significant
    intersection (two separate ore-grade zones with a long barren gap
    between them) -- hence a list, not a single record."""
    results: list[SignificantIntercept] = []
    for window, rows in _pit_windows(pit_id, intervals, cutoff_g_m3, max_bridge_horizons):
        lo, hi = min(window), max(window)
        total_thickness = sum(rows[i].thickness_m for i in window)
        avg_grade = _volume_weighted_avg(rows, window)
        if avg_grade is None:
            continue
        results.append(
            SignificantIntercept(
                pit_id=pit_id,
                from_m=rows[lo].from_m,
                to_m=rows[hi].to_m,
                total_thickness_m=total_thickness,
                average_grade_g_m3=avg_grade,
            )
        )
    return results


def compute_secondary_intercept_grades(
    pit_id: str,
    intervals: list[IntervalInput],
    windows: list[tuple[set[int], list[_Row]]],
    secondary_weights: dict[int, dict[str, float]],
) -> dict[str, list[float | None]]:
    """One value per analyte per ACTUAL significant intercept this pit
    reports -- aligned 1:1, in order, with `compute_pit_intercepts`'s
    own filtered result for the same `pit_id`/`intervals`/`windows`. A
    window `compute_pit_intercepts` itself drops (its own Au volume-
    weighted average is `None`) is dropped here identically, never
    independently -- so a secondary grade can never exist for an
    intercept Au itself doesn't report.

    `secondary_weights` is keyed by interval SEQ (not row index -- the
    real identifier `db/repository.py`'s own `interval_secondary_grades`
    rows carry) -> {analyte: weight_g}, exactly what Module 1 already
    stores per analyte per interval.

    Secondary analytes are never independently seeded/grown/bridged --
    they ride Au's own qualifying `windows` exactly, a documented
    simplification (this keeps "one geological intersection, multiple
    co-located grades" coherent, rather than, e.g., an Ag-only window
    that disagrees with Au's own window boundaries for the same ground).
    An analyte with no logged weight anywhere inside a kept window is
    simply absent from that one entry (`None`), never a fabricated 0 --
    this keeps every analyte's own list the same length and order as
    the others and as `compute_pit_intercepts`' own result, so a
    position can always be read back by intercept index."""
    analytes: set[str] = set()
    for weights in secondary_weights.values():
        analytes.update(weights.keys())

    out: dict[str, list[float | None]] = {a: [] for a in analytes}
    for window, rows in windows:
        if _volume_weighted_avg(rows, window) is None:
            continue  # compute_pit_intercepts drops this exact window too
        for analyte in analytes:
            pairs: list[tuple[float, float]] = []
            for i in window:
                weight_g = secondary_weights.get(rows[i].seq, {}).get(analyte)
                vol = rows[i].volume_m3
                grade = compute_secondary_grade_g_m3(weight_g, vol)
                if grade is None:
                    continue
                pairs.append((vol, grade))
            if not pairs:
                out[analyte].append(None)
                continue
            total_v = sum(v for v, _ in pairs)
            out[analyte].append(sum(v * g for v, g in pairs) / total_v if total_v else None)
    return out
