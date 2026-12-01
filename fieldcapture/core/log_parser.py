"""
Free-text field-log ingestion: deterministic text parsing, NOT a live
LLM call. The user's own two real examples (quoted in full in this
module's tests) are a geologist's raw field notes -- a Pit ID, a
coordinates line, then repeated FROM-TO / material description / box
volume (m³) / recovery-remarks groups, one per logged interval, blank-
line separated. This parses that exact shape into structured data the
existing capture engine already understands (`IntervalInput`, reusing
`core/remarks_classifier.py` to canonicalise the recovery-remarks text
exactly the same way the manual-entry UI would), so a geologist can
paste the raw notes once instead of retyping every FROM/TO/lithology/
volume/remarks field by hand.

Deliberately NOT an LLM call at runtime: this whole app is offline-
first, built to run with zero connectivity on a geologist's laptop or
phone in the field (every other module in this codebase holds to that
same constraint) -- a cloud API call here would break that for the one
feature meant to save the MOST field time. A fixed, inspectable set of
regexes and keyword rules is also auditable the same way Module 2's
Recovery Remarks classifier already is: every inference this makes is
traceable to a specific rule, not a model's own opaque judgement.

What this CAN confidently infer from the raw text, verified against
both of the user's own real examples:
- Pit ID, Easting, Northing, RL (RL only when present -- see below).
- Each interval's FROM/TO (several real spacing variants tolerated:
  "0.0 m -0.8 m", "0.0 m- 2.2 m", "0.8m - 1.0m").
- Box Volume (m³), given directly in the raw text -- and from it,
  `headpan_count` (the inverse of core/computations.py's own
  `box_volume_m3 = headpan_count * 0.1 / 8` formula), since the raw
  field log gives volume, not a headpan tally.
- The recovery-remarks line, canonicalised via
  `core.remarks_classifier.classify` -- the exact same classifier the
  manual-entry dropdown already uses.

What this does NOT invent, and flags instead (`ParsedPitLog.warnings` /
`ParsedInterval.warnings`) for the geologist to confirm or fill in:
- RL, when the coordinates line omits it (the user's own second
  example does -- PRN116 has no RL given at all).
- Lithology/Color/Zone, inferred from the material-description text by
  a fixed keyword table below -- confirmed against both real examples,
  but a description this table doesn't recognise is left `None` with a
  warning, never silently guessed.
- `au_weight_g` is always left `None` (not yet assayed) -- a raw field
  log is written before lab results exist; assay entry stays its own
  separate step, exactly as it already is for manually-entered pits.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.remarks_classifier import classify

# Checked in this fixed order -- first match wins, mirroring how a
# geologist reads a description (the dominant material noun first).
# Confirmed against both of the user's own real examples; any
# description that matches none of these stays unclassified with a
# warning rather than falling through to a wrong guess.
_LITHOLOGY_KEYWORDS: tuple[tuple[str, str], ...] = (
    (r"overburden", "TOPSOIL"),
    (r"top\s*soil", "TOPSOIL"),
    (r"laterite", "LATERITE"),
    (r"saprock", "SAPROCK"),
    (r"saprolite", "SAPROLITE"),
    (r"gravel", "GRAVEL"),
    (r"\bclay", "CLAY"),
    (r"silt", "SILT"),
    (r"\bsand", "SAND"),
    (r"\bsoil\b", "SOIL"),
)

# Lithology -> the zone it belongs to, per this system's own established
# convention (db/seed.py's ZONE_OPTIONS; core/intercepts.py's own
# zone-boundary rule treats these as the geological grouping that must
# never be crossed by one significant-intercept window).
_LITHOLOGY_TO_ZONE: dict[str, str] = {
    "TOPSOIL": "OVERBURDEN", "SOIL": "OVERBURDEN",
    "GRAVEL": "ORE", "SAND": "ORE", "SILT": "ORE",
    "CLAY": "CLAY", "SAPROLITE": "SAPROLITE", "SAPROCK": "SAPROCK", "LATERITE": "OVERBURDEN",
}

_COLOR_KEYWORDS: tuple[tuple[str, str], ...] = (
    (r"black", "BK"),
    (r"brown|brownish", "BR"),
    (r"cream", "CR"),
    (r"grey|gray|green|greenish", "GY"),
    (r"orange", "OR"),
    (r"pink", "PK"),
    (r"purple", "PU"),
    (r"\bred\b", "RD"),
    (r"yellow|yellowish", "YE"),
)

_HEADER_COORDS_RE = re.compile(
    r"([\d.]+)\s*E\s*,\s*([\d.]+)\s*N(?:\s*,\s*RL\s*=\s*([\d.]+))?", re.IGNORECASE
)
_DEPTH_RANGE_RE = re.compile(r"^\s*([\d.]+)\s*m\s*-\s*([\d.]+)\s*m\s*$", re.IGNORECASE)
_VOLUME_RE = re.compile(r"^\s*([\d.]+)\s*m\s*[³3]\s*$", re.IGNORECASE)

# core/computations.py's own Box Volume formula, inverted: headpan_count
# = box_volume_m3 * 8 / 0.1. Verified against every interval in both of
# the user's own real examples -- each one inverts to a whole number
# (e.g. 0.70 m3 -> 56 headpans), consistent with headpan counts always
# being real, whole tallies.
_HEADPANS_PER_M3 = 8 / 0.1


@dataclass
class ParsedInterval:
    seq: int
    from_m: float
    to_m: float
    description: str
    box_volume_m3: float
    headpan_count: int
    lithology: str | None
    color: str | None
    zone: str | None
    recovery_remarks_raw: str
    recovery_remarks_canonical_id: str | None
    warnings: list[str] = field(default_factory=list)


@dataclass
class ParsedPitLog:
    pit_id: str
    easting: float
    northing: float
    rl: float | None
    intervals: list[ParsedInterval]
    warnings: list[str] = field(default_factory=list)


class LogParseError(Exception):
    """Raised only when the text is too malformed to extract even a Pit
    ID and coordinates -- anything parseable past that point is
    returned with warnings instead, so a partially-messy paste still
    gets the geologist most of the way there."""


def _infer_lithology_color_zone(description: str) -> tuple[str | None, str | None, str | None, list[str]]:
    warnings: list[str] = []
    text = description.lower()

    lithology = None
    for pattern, value in _LITHOLOGY_KEYWORDS:
        if re.search(pattern, text):
            lithology = value
            break
    if lithology is None:
        warnings.append(f"Could not infer a lithology from {description!r} -- set it manually.")

    color = None
    for pattern, value in _COLOR_KEYWORDS:
        if re.search(pattern, text):
            color = value
            break
    if color is None:
        warnings.append(f"Could not infer a color from {description!r} -- set it manually.")

    zone = _LITHOLOGY_TO_ZONE.get(lithology) if lithology else None
    if zone is None and lithology is not None:
        warnings.append(f"No zone mapping for lithology {lithology!r} -- set it manually.")

    return lithology, color, zone, warnings


def parse_raw_pit_log(text: str) -> ParsedPitLog:
    """Parses one pit's raw field log. Raises LogParseError only if the
    Pit ID or coordinates line can't be found at all; every other
    uncertainty is reported as a warning on the returned object instead
    of blocking the whole paste.

    Deliberately NOT paragraph/blank-line based: confirmed directly
    against both of the user's own real examples, a blank line
    separates each interval block from the NEXT one, but NOT the
    header from the FIRST interval block -- that one butts right up
    against the coordinates line with no gap. Relying on blank-line
    boundaries would silently swallow the first interval whole (caught
    here by running this parser against both real examples and noticing
    exactly that). Chunking by a fixed line COUNT instead -- 2 header
    lines, then every remaining non-blank line in groups of 4 -- is
    robust to that real inconsistency."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        raise LogParseError("Could not find a Pit ID and a coordinates line in the pasted text.")

    pit_id = lines[0]
    coords_line = lines[1]
    match = _HEADER_COORDS_RE.search(coords_line)
    if not match:
        raise LogParseError(
            f"Could not find Easting/Northing in {coords_line!r} -- expected a line like '230555E, 699215N, RL = 87'."
        )
    easting = float(match.group(1))
    northing = float(match.group(2))
    rl = float(match.group(3)) if match.group(3) else None

    pit_warnings: list[str] = []
    if rl is None:
        pit_warnings.append("No RL given in the raw log -- set it manually before saving this pit.")

    remaining = lines[2:]
    intervals: list[ParsedInterval] = []
    for block_num, start in enumerate(range(0, len(remaining), 4), start=1):
        block = remaining[start : start + 4]
        if len(block) < 4:
            pit_warnings.append(f"{len(block)} leftover line(s) after the last full interval block -- ignored: {block!r}")
            break
        depth_match = _DEPTH_RANGE_RE.match(block[0])
        volume_match = _VOLUME_RE.match(block[2])
        if not depth_match:
            pit_warnings.append(f"Interval block {block_num}: could not parse a FROM-TO depth range from {block[0]!r} -- skipped.")
            continue
        if not volume_match:
            pit_warnings.append(f"Interval block {block_num}: could not parse a box volume (m³) from {block[2]!r} -- skipped.")
            continue

        from_m, to_m = float(depth_match.group(1)), float(depth_match.group(2))
        description = block[1]
        box_volume_m3 = float(volume_match.group(1))
        headpan_count = round(box_volume_m3 * _HEADPANS_PER_M3)
        recovery_remarks_raw = block[3]

        lithology, color, zone, infer_warnings = _infer_lithology_color_zone(description)
        canonical_id = classify(recovery_remarks_raw).canonical_id if recovery_remarks_raw else None

        intervals.append(
            ParsedInterval(
                seq=len(intervals) + 1, from_m=from_m, to_m=to_m, description=description,
                box_volume_m3=box_volume_m3, headpan_count=headpan_count,
                lithology=lithology, color=color, zone=zone,
                recovery_remarks_raw=recovery_remarks_raw, recovery_remarks_canonical_id=canonical_id,
                warnings=infer_warnings,
            )
        )

    if not intervals:
        pit_warnings.append("No interval blocks could be parsed -- check the pasted text's formatting.")

    return ParsedPitLog(pit_id=pit_id, easting=easting, northing=northing, rl=rl, intervals=intervals, warnings=pit_warnings)
