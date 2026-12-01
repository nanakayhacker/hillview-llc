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

Every one of this project's real pits is a vertical hole (Azimuth 0,
Dip -90 -- confirmed directly against every real SURVEY row on file,
100% of them, no exceptions; see core/export_excel.py's own docstring),
so a hole here is simply a vertical line at its own (Easting, Northing)
from its collar RL down to RL - max depth -- not a general 3D borehole
trace. If a future project ever logs a non-vertical pit, this will need
real survey-station interpolation; flagged here rather than silently
assumed to generalise.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.computations import compute_interval
from db.repository import Repository

# Reuses Module 7's own fixed categorical palette (core/dashboard.py) so a
# lithology keeps the same colour everywhere in the app, rather than a
# second, divergent colour scheme just for this one chart.
from core.dashboard import CATEGORICAL, _LAYOUT_DEFAULTS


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
    easting: float
    northing: float
    z_from: float  # RL - from_m
    z_to: float  # RL - to_m
    lithology: str
    description: str | None
    grade_g_m3: float | None
    recovery_remarks: str | None


def _pit_segments(repo: Repository, pit_id: str) -> list[DrillholeSegment]:
    pit = repo.get_pit(pit_id)
    if pit is None:
        return []
    segments = []
    for iv in repo.get_intervals(pit_id):
        c = compute_interval(iv)
        segments.append(
            DrillholeSegment(
                pit_id=pit_id, easting=pit.easting, northing=pit.northing,
                z_from=pit.rl - iv.from_m, z_to=pit.rl - iv.to_m,
                lithology=iv.lithology, description=iv.description,
                grade_g_m3=c.section_grade_adj_g_m3, recovery_remarks=iv.recovery_remarks,
            )
        )
    return segments


def build_drillhole_3d(repo: Repository, pit_ids: list[str]):
    """One figure, one or more pits (e.g. every pit in a selected
    project, or a hand-picked subset) -- each interval its own coloured
    3D segment, lithology in the legend, grade/description/recovery
    remarks on hover. Vertical exaggeration applied the same way, and
    for the same real reason, as `core.dashboard.
    build_significant_intercepts_3d`: a real alluvial pit is a few
    metres deep against a survey grid that can span hundreds of metres
    once more than one pit is shown -- the exaggeration factor is
    computed from the real data and disclosed in the axis title, never
    silently hidden."""
    import plotly.graph_objects as go

    all_segments: list[DrillholeSegment] = []
    for pit_id in pit_ids:
        all_segments.extend(_pit_segments(repo, pit_id))

    colors = _lithology_colors([s.lithology for s in all_segments])
    fig = go.Figure()
    shown_in_legend: set[str] = set()
    xs, ys, zs = [], [], []
    for s in all_segments:
        xs += [s.easting]
        ys += [s.northing]
        zs += [s.z_from, s.z_to]
        color = colors.get(s.lithology, CATEGORICAL[-1])
        grade_text = f"{s.grade_g_m3:.3f} g/m³" if s.grade_g_m3 is not None else "not yet assayed"
        hover = (
            f"<b>{s.pit_id}</b> {s.lithology}<br>Grade: {grade_text}"
            + (f"<br>{s.description}" if s.description else "")
            + (f"<br>{s.recovery_remarks}" if s.recovery_remarks else "")
        )
        fig.add_trace(
            go.Scatter3d(
                x=[s.easting, s.easting], y=[s.northing, s.northing], z=[s.z_from, s.z_to],
                mode="lines+markers", line=dict(color=color, width=14), marker=dict(size=3, color=color),
                name=s.lithology, legendgroup=s.lithology, showlegend=s.lithology not in shown_in_legend,
                hovertemplate=hover + "<extra></extra>",
            )
        )
        shown_in_legend.add(s.lithology)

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
