"""
Seeds a fresh database with the reference/master data this whole system
has verified so far -- the two real projects on file and the real
`SELECTORS` sheet lookup values -- so the Flask UI's dropdowns are never
empty on first run. Everything here stays editable afterwards through the
repository's `add_project`/`add_prospect`/`add_lookup_value` methods; this
is a starting point, not a hard-coded ceiling.
"""
from __future__ import annotations

from db.repository import Repository

# Project -> (PitID prefix, country), confirmed from the real workbooks
# (see the plan's flagged item: the prefix tracks Project, not Prospect,
# despite the original wording) and, for country, from reprojecting each
# project's own real logged coordinates (docs/GIS_MAPPING.md) -- Puruni's
# land in Guyana, Asunafu's in Ghana, not assumed from either name alone.
PROJECTS: tuple[tuple[str, str, str], ...] = (
    ("Puruni 3 Blocks", "PRN", "Guyana"),
    ("ASUNAFU", "AS", "Ghana"),
)

PROSPECTS: tuple[tuple[str, str], ...] = (
    ("J87-1", "Puruni 3 Blocks"),
    ("AKROFUFU", "ASUNAFU"),
)

# From LOGGING_DATA_PURUNI_29NOV_Project.xlsx!SELECTORS, verbatim.
LITHOLOGY_OPTIONS: tuple[str, ...] = (
    "TOPSOIL", "SOIL", "LATERITE", "CLAY", "GRAVEL", "SILT", "SAND", "SAPROLITE", "SAPROCK",
)
COLOR_OPTIONS: tuple[str, ...] = ("BK", "BR", "CR", "GY", "OR", "PK", "PU", "RD", "YE")
ZONE_OPTIONS: tuple[str, ...] = ("OVERBURDEN", "ORE", "CLAY", "SAPROLITE", "SAPROCK")


def seed_defaults(repo: Repository) -> None:
    for name, prefix, country in PROJECTS:
        repo.add_project(name, prefix, country=country, ensure_default_prospect=False)
    for name, project in PROSPECTS:
        repo.add_prospect(name, project)
    for value in LITHOLOGY_OPTIONS:
        repo.add_lookup_value("lookup_lithology", value)
    for value in COLOR_OPTIONS:
        repo.add_lookup_value("lookup_color", value)
    for value in ZONE_OPTIONS:
        repo.add_lookup_value("lookup_zone", value)
