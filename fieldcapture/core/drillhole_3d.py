"""
Module 7 continued -- full per-pit 3D drillhole visualization, draping
each interval's own lithology and grade along the hole, for a selected
company -> project -> pit (or several pits at once).

This is NOT a commercial drillhole-modelling plugin (Leapfrog,
Datamine, Micromine, etc.) -- those are licensed desktop applications
with their own file formats and Python scripting APIs, not embeddable
libraries this offline, cross-platform (Desktop + Android) app could
ship inside itself. What's built here instead is the closest honest
equivalent achievable in this app's own pure-Python stack: Plotly
(already Module 7's own cross-platform charting library, no native
extension, works on Android too) rendering each interval as its own
coloured 3D line segment, exactly the same underlying data
(COLLAR/SURVEY/LITHOLOGY/ASSAY -- see `core/export_excel.py`'s own
derivation of those four sheets from Module 1's capture data) a real
drillhole-modelling package would plot from.

Every one of this project's real pits logged so far is a vertical hole
(Azimuth 0, Dip -90 -- confirmed directly against every real SURVEY row
on file, 100% of them, no exceptions; see core/export_excel.py's own
docstring). `PitHeader.dip_deg`/`azimuth_deg` default to exactly that
(-90, 0), so nothing here changes for any pit that never sets them --
but every interval is now desurveyed for real, via
`core/drillhole_desurvey.py`'s minimum-curvature-reducing straight-line
formula, so a pit WITH a real non-vertical reading is placed correctly
in 3D too, not silently assumed vertical.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.computations import compute_interval
from core.drillhole_desurvey import Point3D, position_along_straight_hole
from db.repository import Repository

# Reuses Module 7's own fixed categorical palette (core/dashboard.py) so a
# lithology keeps the same colour everywhere in the app, rather than a
# second, divergent colour scheme just for this one chart.
from core.dashboard import CATEGORICAL, _LAYOUT_DEFAULTS

# Reuses the SAME discrete grade classes/colours as the live map
# (webapp/templates/live_map.html) and the static GIS maps
# (core/mapping.py's own generate_pit_grade_map/generate_resource_map),
# rather than inventing a second, divergent grade palette (e.g. a
# continuous scale) just for this one chart -- a grade value must look
# the same colour everywhere in the app it's shown. core/mapping.py's
# only module-level imports are dataclasses/pathlib/core.gis/core.models/
# db.repository (confirmed Android-safe -- its geopandas/matplotlib/
# rasterio imports are all lazy, inside function bodies), so importing
# these three names here does not pull anything Desktop-only into this
# cross-platform module.
from core.mapping import DEFAULT_GRADE_BREAKS_G_M3, GRADE_CLASS_COLORS, classify_grades

# Same "not yet assayed" grey as live_map.html's own notAssayedColor --
# kept identical (not re-derived) so an un-assayed interval reads the
# same regardless of which page shows it.
NOT_ASSAYED_COLOR = "#9CA3AF"

COLOR_BY_CHOICES: tuple[str, ...] = ("lithology", "grade")


def _lithology_colors(lithologies: list[str]) -> dict[str, str]:
    """Fixed, sorted order -- never cycled past 8 distinct lithologies
    per the dataviz skill's own CVD-safety rule; a 9th distinct value
    folds into a shared "Other" colour rather than generating a new hue."""
    ordered = sorted(set(lithologies))
    colors: dict[str, str] = {}
    for i, litho in enumerate(ordered):
        colors[litho] = CATEGORICAL[i] if i < len(CATEGORICAL) else CATEGORICAL[-1]
    return colors


@dataclass(frozen=True)
class DrillholeSegment:
    pit_id: str
    x_from: float
    y_from: float
    z_from: float
    x_to: float
    y_to: float
    z_to: float
    lithology: str
    description: str | None
    grade_g_m3: float | None
    recovery_remarks: str | None


def _pit_segments(repo: Repository, pit_id: str) -> list[DrillholeSegment]:
    """Desurveys every interval along the pit's own real (dip, azimuth)
    reading -- see core/drillhole_desurvey.py. For the real, universal
    case on file today (dip=-90, azimuth=0, every pit vertical), this
    reduces to exactly the previous `(pit.easting, pit.northing,
    pit.rl - depth)` formula; for an inclined hole, each interval's own
    endpoints now correctly drift in (x, y) with depth too, not just z."""
    pit = repo.get_pit(pit_id)
    if pit is None:
        return []
    collar = Point3D(easting=pit.easting, northing=pit.northing, rl=pit.rl)
    segments = []
    for iv in repo.get_intervals(pit_id):
        c = compute_interval(iv)
        p_from = position_along_straight_hole(collar, pit.dip_deg, pit.azimuth_deg, iv.from_m)
        p_to = position_along_straight_hole(collar, pit.dip_deg, pit.azimuth_deg, iv.to_m)
        segments.append(
            DrillholeSegment(
                pit_id=pit_id,
                x_from=p_from.easting, y_from=p_from.northing, z_from=p_from.rl,
                x_to=p_to.easting, y_to=p_to.northing, z_to=p_to.rl,
                lithology=iv.lithology, description=iv.description,
                grade_g_m3=c.section_grade_adj_g_m3, recovery_remarks=iv.recovery_remarks,
            )
        )
    return segments


def build_drillhole_3d(repo: Repository, pit_ids: list[str], color_by: str = "lithology"):
    """One figure, one or more pits (e.g. every pit in a selected
    project, or a hand-picked subset) -- each interval its own coloured
    3D segment, grade/description/recovery remarks always on hover
    regardless of `color_by`. Vertical exaggeration applied the same
    way, and for the same real reason, as `core.dashboard.
    build_significant_intercepts_3d`: a real alluvial pit is a few
    metres deep against a survey grid that can span hundreds of metres
    once more than one pit is shown -- the exaggeration factor is
    computed from the real data and disclosed in the axis title, never
    silently hidden.

    `color_by`: "lithology" (default, unchanged from before this
    parameter existed) or "grade" -- the same discrete grade classes
    this app already colours pits by everywhere else (see
    COLOR_BY_CHOICES/DEFAULT_GRADE_BREAKS_G_M3 above). An unrecognised
    value falls back to "lithology" rather than raising, matching this
    app's existing convention for query-string-driven display toggles."""
    import plotly.graph_objects as go

    if color_by not in COLOR_BY_CHOICES:
        color_by = "lithology"

    all_segments: list[DrillholeSegment] = []
    for pit_id in pit_ids:
        all_segments.extend(_pit_segments(repo, pit_id))

    fig = go.Figure()
    xs, ys, zs = [], [], []

    if color_by == "grade":
        grades = [s.grade_g_m3 for s in all_segments if s.grade_g_m3 is not None]
        class_idx, classes = classify_grades(grades, DEFAULT_GRADE_BREAKS_G_M3)
        grade_class_by_segment: dict[int, int] = {}
        i = 0
        for seg_i, s in enumerate(all_segments):
            if s.grade_g_m3 is not None:
                grade_class_by_segment[seg_i] = class_idx[i]
                i += 1

        def segment_name_and_color(seg_i: int, s: DrillholeSegment) -> tuple[str, str]:
            if seg_i not in grade_class_by_segment:
                return "Not yet assayed", NOT_ASSAYED_COLOR
            cls = classes[grade_class_by_segment[seg_i]]
            return cls.label, cls.color
    else:
        lith_colors = _lithology_colors([s.lithology for s in all_segments])

        def segment_name_and_color(seg_i: int, s: DrillholeSegment) -> tuple[str, str]:
            return s.lithology, lith_colors.get(s.lithology, CATEGORICAL[-1])

    shown_in_legend: set[str] = set()
    for seg_i, s in enumerate(all_segments):
        xs += [s.x_from, s.x_to]
        ys += [s.y_from, s.y_to]
        zs += [s.z_from, s.z_to]
        name, color = segment_name_and_color(seg_i, s)
        grade_text = f"{s.grade_g_m3:.3f} g/m³" if s.grade_g_m3 is not None else "not yet assayed"
        hover = (
            f"<b>{s.pit_id}</b> {s.lithology}<br>Grade: {grade_text}"
            + (f"<br>{s.description}" if s.description else "")
            + (f"<br>{s.recovery_remarks}" if s.recovery_remarks else "")
        )
        fig.add_trace(
            go.Scatter3d(
                x=[s.x_from, s.x_to], y=[s.y_from, s.y_to], z=[s.z_from, s.z_to],
                mode="lines+markers", line=dict(color=color, width=14), marker=dict(size=3, color=color),
                name=name, legendgroup=name, showlegend=name not in shown_in_legend,
                hovertemplate=hover + "<extra></extra>",
            )
        )
        shown_in_legend.add(name)

    horizontal_span = max((max(xs) - min(xs)) if xs else 0, (max(ys) - min(ys)) if ys else 0, 1.0)
    depth_span = max((max(zs) - min(zs)) if zs else 1.0, 1.0)
    exaggeration = max(1.0, (horizontal_span * 0.4) / depth_span)
    fig.update_layout(
        title=f"Drillhole log, 3D -- {', '.join(pit_ids)}" if len(pit_ids) <= 5 else f"Drillhole log, 3D -- {len(pit_ids)} pits",
        scene=dict(
            xaxis_title="Easting", yaxis_title="Northing",
            zaxis_title=f"RL (m, {exaggeration:.0f}x vertical exaggeration)" if exaggeration > 1 else "RL (m)",
            aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.4),
            camera=dict(eye=dict(x=1.4, y=-1.4, z=0.9)),
        ),
        **_LAYOUT_DEFAULTS,
    )
    return fig
