"""
Company / country / project (tenement) initialisation.

Deterministic helpers only -- no network call, no LLM at runtime. This
app runs offline in the field (desktop or Android), so "an agent" here
means an algorithm the user drives through a form, exactly the same
sense Module 2's Recovery Remarks classifier already uses the word: a
named piece of logic with a single job, not a live model call.

What this covers, per the user's own explicit instructions:

- A project is never a bare, unscoped name. It belongs to a company
  (optional -- a project can exist without one, for continuity with the
  two real projects already on file before this module existed) and is
  always confined to exactly one country.
- A project's pit-ID prefix ("PRN" for Puruni, "AS" for Asunafu) is
  suggested automatically from the project's own name by
  `suggest_project_code`, but the user types/edits/validates it
  themselves before it is saved -- it is never silently auto-assigned.
  `validate_project_code` is the one gate every path to saving a project
  must go through (the webapp route, any future bulk-import tool).
- Once created, a project (and its code) stays in the system,
  referenceable and able to receive new data indefinitely, until the
  user explicitly deletes it -- at which point ALL of its data (pits,
  intervals, significant intercepts, GIS layers, block membership) is
  removed with it. `db/repository.py`'s `delete_project` is that one
  cascade.
- A project's tenement lifecycle stage is one of `TENEMENT_STAGES`
  (fixed, dropdown-only -- never free text, so a portfolio view can
  reliably color-code by it). Only the stages in
  `DATA_CAPTURE_ELIGIBLE_STAGES` allow a project to actually be
  initialised for pit data capture, per the user's explicit rule: a
  tenement still in a jurisdictional/legal/negotiation phase has no
  field data to capture yet.
"""
from __future__ import annotations

import re
from typing import Literal

TenementStage = Literal[
    "jurisdictional_phase",
    "legal_statutory_probity",
    "mineral_holder_negotiation",
    "reconnaissance",
    "prospecting",
    "feasibility_assessment",
    "mine_development",
    "mine_operationalization",
]

# Fixed, ordered list -- the full tenement lifecycle the user described,
# from first acquiring a mineral title through to an operating mine.
# Order matters: it's the order shown in the dropdown and the order a
# tenement is expected to move through (though nothing here enforces
# forward-only movement -- a geologist correcting a stage is not an error).
TENEMENT_STAGES: list[TenementStage] = [
    "jurisdictional_phase",
    "legal_statutory_probity",
    "mineral_holder_negotiation",
    "reconnaissance",
    "prospecting",
    "feasibility_assessment",
    "mine_development",
    "mine_operationalization",
]

TENEMENT_STAGE_LABELS: dict[TenementStage, str] = {
    "jurisdictional_phase": "Adjudicated / in jurisdictional phase",
    "legal_statutory_probity": "Legal and statutory probity",
    "mineral_holder_negotiation": "Mineral holder consultative negotiation",
    "reconnaissance": "Reconnaissance",
    "prospecting": "Prospecting",
    "feasibility_assessment": "Feasibility assessment",
    "mine_development": "Mine development",
    "mine_operationalization": "Mine operationalization",
}

# The user's own explicit rule: a project can only be initialised for
# pit data capture once its tenement has reached one of these stages.
DATA_CAPTURE_ELIGIBLE_STAGES: frozenset[TenementStage] = frozenset(
    {"reconnaissance", "prospecting", "feasibility_assessment", "mine_development", "mine_operationalization"}
)

# A stable, muted-but-distinct color per stage for the tenement
# portfolio map (core/mapping.py's own palette conventions -- see the
# dataviz skill -- extended with one more hue per stage, status-like
# rather than purely categorical since stage is an ordered state).
TENEMENT_STAGE_COLORS: dict[TenementStage, str] = {
    "jurisdictional_phase": "#9CA3AF",       # neutral grey -- not yet active work
    "legal_statutory_probity": "#A78BFA",    # violet
    "mineral_holder_negotiation": "#F472B6", # pink
    "reconnaissance": "#60A5FA",             # blue
    "prospecting": "#34D399",                # green
    "feasibility_assessment": "#FBBF24",     # amber
    "mine_development": "#FB923C",           # orange
    "mine_operationalization": "#F87171",    # red -- the most advanced, active stage
}

_CODE_PATTERN = re.compile(r"^[A-Z0-9]{2,8}$")


def suggest_project_code(project_name: str) -> str:
    """A starting-point suggestion only -- the user always types/edits
    and validates the final code themselves (`validate_project_code`).
    Mirrors the two real projects' own shorthand as closely as a simple
    rule can: take the first word's letters (uppercased), trimmed to 3
    characters, falling back to initials of multiple words if the first
    word alone is too short to be useful. "Puruni 3 Blocks" -> "PUR" (the
    real project's own code is "PRN", not reproduced exactly -- there is
    no deterministic rule that gets there from the name alone, which is
    exactly why this is a suggestion the user must confirm, not an
    auto-assignment)."""
    words = re.findall(r"[A-Za-z0-9]+", project_name)
    if not words:
        return ""
    first = words[0].upper()
    if len(first) >= 2:
        return first[:3]
    return "".join(w[0].upper() for w in words)[:4] or first


def validate_project_code(code: str) -> str | None:
    """Returns an error message, or None if `code` is acceptable.
    Alphanumeric, uppercase-normalised by the caller before this runs,
    2-8 characters -- long enough to be recognisable, short enough that
    `{code}{number}` pit IDs stay readable in the field."""
    if not code:
        return "A project code is required."
    if not _CODE_PATTERN.match(code):
        return "A project code must be 2-8 letters/digits (e.g. PRN, AS, KCM2)."
    return None


def validate_country(country: str) -> str | None:
    if not country or not country.strip():
        return "A country is required -- every project must be confined to one."
    return None


def normalize_country(country: str) -> str:
    """Title-cased so "ghana", "GHANA" and "Ghana" group together as the
    same country in any by-country listing, without maintaining a fixed
    enumeration of every country name on earth."""
    return " ".join(w if w.isupper() and len(w) <= 3 else w.capitalize() for w in country.strip().split())
