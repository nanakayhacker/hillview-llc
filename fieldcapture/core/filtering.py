"""
Module 7 continued -- Feature 3: a shape/grade-scoped filter for the
Analytics page, composing with the existing date-range drill-down
(`core/time_series.py`) rather than replacing it.

No numeric range filter existed anywhere in this app before this module
-- only the Analytics date range and the MRE *parameter* validation
ranges (input constraints on how a target is estimated, not a filter
over already-logged data). This reuses two membership primitives that
already exist rather than inventing a third:

- `Block.pit_ids` (Module 4's own manual grouping -- Android-safe, zero
  geometry).
- `core.mre_geospatial.pits_in_boundary` (shapely point-in-polygon
  against any uploaded `GisLayer` -- Desktop-only).

This module itself stays Android-safe: only `filter_pits`'s own
`shape_kind == "gis_layer"` and `shape_kind == "shell"` branches lazily
import `core.mre_geospatial`/shapely, exactly the same guard every
other Desktop-only code path in this app already uses. Calling either
on Android (or any build without the GIS stack installed) raises the
same `ImportError` `core.mre_geospatial` itself would -- callers
handle it the same way every other geopandas-dependent route already
does (`webapp.app._import_error_message`).

`shape_kind == "shell"` (Feature 6) closes a gap named explicitly in
GeoChem Explorer's own v0.3.8 release notes -- "the Range Filter can
count only what lies inside a pit shell or wireframe" -- which this
app's own Feature 3 (the shape/grade filter itself) did not yet cover:
until now a filter could only scope to a Block or a GIS boundary
layer, never to one of this app's own Feature 2 pit shells
(`core.mre_geospatial.build_target_shells`). A shell's own block
coordinates are already in the target's project survey CRS (the same
CRS a pit's own easting/northing is recorded in -- see
`core.mre_geospatial.estimate_target`), so no reprojection is needed
here, unlike the `gis_layer` branch.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Literal

from core.models import PitHeader
from db.repository import Repository

ShapeKind = Literal["none", "block", "gis_layer", "shell"]
SHAPE_KINDS: tuple[ShapeKind, ...] = ("none", "block", "gis_layer", "shell")


@dataclass(frozen=True)
class AnalyticsFilter:
    """Every field is independently optional -- an all-`None`/`"none"`
    filter must narrow nothing, the exact same "whole project history"
    result as not filtering at all."""

    date_from: dt.date | None = None
    date_to: dt.date | None = None
    shape_kind: ShapeKind = "none"
    shape_id: str | None = None
    grade_min: float | None = None
    grade_max: float | None = None


def filter_pits(
    repo: Repository, project: str, f: AnalyticsFilter, layers_dir=None
) -> list[PitHeader]:
    """Date range -> shape membership -> grade range, applied in that
    order (narrowest-first is not required for correctness here, since
    each stage is a pure subset filter over whatever the previous stage
    kept, but date-then-shape-then-grade mirrors the Analytics page's
    own filter form, top to bottom).

    Grade means `pit.pit_block_grade_g_m3` specifically (the SAME cached
    number `live_map.html` already colours pits by) -- named explicitly
    here since "grade" is ambiguous across this app's washed/block/bulk
    grade fields. A pit with no grade yet (not fully assayed) is
    excluded by a grade bound, never silently treated as 0 -- the
    "never fabricate a number" rule this codebase applies everywhere
    else applies here too: a range filter cannot honestly place an
    unknown value inside or outside a range.
    """
    pits = [p for p in repo.list_pits() if p.project == project]

    if f.date_from is not None:
        pits = [p for p in pits if p.date >= f.date_from]
    if f.date_to is not None:
        pits = [p for p in pits if p.date <= f.date_to]

    if f.shape_kind == "block" and f.shape_id:
        block = repo.get_block(f.shape_id)
        allowed = set(block.pit_ids) if block is not None else set()
        pits = [p for p in pits if p.pit_id in allowed]
    elif f.shape_kind == "gis_layer" and f.shape_id:
        from core.mre_geospatial import pits_in_boundary

        layer = repo.get_gis_layer(int(f.shape_id))
        if layer is None or layers_dir is None:
            return []
        allowed = {p.pit_id for p in pits_in_boundary(repo, project, layer, layers_dir)}
        pits = [p for p in pits if p.pit_id in allowed]
    elif f.shape_kind == "shell" and f.shape_id:
        from shapely.geometry import Point

        from core.mre_geospatial import build_target_shells

        shell_config = repo.get_mre_target_shell(int(f.shape_id))
        target = repo.get_mre_target(shell_config.target_id) if shell_config is not None else None
        if shell_config is None or target is None:
            return []
        shells = build_target_shells(repo, target, [shell_config])
        if not shells:
            return []  # no qualifying blocks at this cutoff -- an honest empty result, not a fabricated one
        geometry = shells[0].geometry
        pits = [p for p in pits if geometry.contains(Point(p.easting, p.northing))]
    # shape_kind == "none" (the default): no shape narrowing at all.

    if f.grade_min is not None or f.grade_max is not None:
        kept: list[PitHeader] = []
        for p in pits:
            _, block_grade, _ = repo.get_pit_aggregates(p.pit_id)
            if block_grade is None:
                continue
            if f.grade_min is not None and block_grade < f.grade_min:
                continue
            if f.grade_max is not None and block_grade > f.grade_max:
                continue
            kept.append(p)
        pits = kept

    return pits
