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
from core.dashboard import CATEGORICAL, INK_PRIMARY, _LAYOUT_DEFAULTS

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

COLOR_BY_CHOICES: tuple[str, ...] = ("lithology", "grade", "zone")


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
    zone: str = ""
    from_m: float = 0.0
    to_m: float = 0.0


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
                zone=iv.zone or "", from_m=iv.from_m, to_m=iv.to_m,
            )
        )
    return segments


ZONE_COLORS = {"ORE": "#d4a017", "OVERBURDEN": "#8d6e63", "SAPROCK": "#26a69a", "BEDROCK": "#546e7a"}


def build_drillhole_3d(repo: Repository, pit_ids: list[str], color_by: str = "lithology"):
    """One figure for one or more pits. Intervals that share a colour class (a lithology, a grade class or a zone)
    are drawn as ONE 3D line trace with gaps between intervals, instead of one trace per interval: a 79-pit project
    is then a handful of WebGL traces rather than hundreds, which is what used to freeze the browser tab. Grade,
    depth, description and recovery remarks are on hover whatever the colouring.

    `color_by`: "lithology" (default), "grade" (the app's shared grade classes) or "zone". Anything else falls back
    to "lithology". The vertical exaggeration is computed from the data and stated on the RL axis; the horizontal
    axes keep their true proportions."""
    import plotly.graph_objects as go

    if color_by not in COLOR_BY_CHOICES:
        color_by = "lithology"

    all_segments: list[DrillholeSegment] = []
    for pit_id in pit_ids:
        all_segments.extend(_pit_segments(repo, pit_id))

    fig = go.Figure()
    if color_by == "grade":
        grades = [s.grade_g_m3 for s in all_segments if s.grade_g_m3 is not None]
        class_idx, classes = classify_grades(grades, DEFAULT_GRADE_BREAKS_G_M3)
        it = iter(class_idx)
        keys = []
        for s in all_segments:
            if s.grade_g_m3 is None:
                keys.append(("Not yet assayed", NOT_ASSAYED_COLOR))
            else:
                cls = classes[next(it)]
                keys.append((cls.label, cls.color))
    elif color_by == "zone":
        zones = sorted({s.zone or "UNKNOWN" for s in all_segments})
        extra = iter(CATEGORICAL)
        palette = {z: ZONE_COLORS.get(z.upper()) or next(extra, CATEGORICAL[-1]) for z in zones}
        keys = [(s.zone or "UNKNOWN", palette[s.zone or "UNKNOWN"]) for s in all_segments]
    else:
        lith_colors = _lithology_colors([s.lithology for s in all_segments])
        keys = [(s.lithology, lith_colors.get(s.lithology, CATEGORICAL[-1])) for s in all_segments]

    groups: dict[tuple[str, str], list[DrillholeSegment]] = {}
    for key, s in zip(keys, all_segments):
        groups.setdefault(key, []).append(s)
    for (name, color), segs in groups.items():
        xs, ys, zs, text = [], [], [], []
        for s in segs:
            grade_text = f"{s.grade_g_m3:.3f} g/m³" if s.grade_g_m3 is not None else "not yet assayed"
            hover = (
                f"<b>{s.pit_id}</b> {s.from_m:g}-{s.to_m:g} m: {s.lithology}"
                + (f" ({s.zone})" if s.zone else "")
                + f"<br>Grade: {grade_text}"
                + (f"<br>{s.description}" if s.description else "")
                + (f"<br>{s.recovery_remarks}" if s.recovery_remarks else "")
            )
            xs += [s.x_from, s.x_to, None]
            ys += [s.y_from, s.y_to, None]
            zs += [s.z_from, s.z_to, None]
            text += [hover, hover, ""]
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=12), name=name, legendgroup=name,
            text=text, hovertemplate="%{text}<extra></extra>", connectgaps=False,
        ))

    xs = [v for s in all_segments for v in (s.x_from, s.x_to)]
    ys = [v for s in all_segments for v in (s.y_from, s.y_to)]
    zs = [v for s in all_segments for v in (s.z_from, s.z_to)]

    # Collars: a marker at the top of each hole, labelled when there are few enough to read.
    collars = []
    for pit_id in pit_ids:
        segs = [s for s in all_segments if s.pit_id == pit_id]
        if segs:
            top = min(segs, key=lambda s: s.from_m)
            collars.append((pit_id, top.x_from, top.y_from, top.z_from, max(s.to_m for s in segs)))
    if collars:
        fig.add_trace(go.Scatter3d(
            x=[c[1] for c in collars], y=[c[2] for c in collars], z=[c[3] for c in collars],
            mode="markers+text" if len(collars) <= 30 else "markers",
            text=[c[0] for c in collars], textposition="top center", textfont=dict(size=10, color=INK_PRIMARY),
            marker=dict(size=2.5, color="#444444", symbol="diamond"), name="Collars",
            customdata=[[c[4]] for c in collars],
            hovertemplate="<b>%{text}</b><br>Collar RL %{z:.1f} m<br>Logged to %{customdata[0]:.1f} m<extra></extra>",
        ))

    x_span = (max(xs) - min(xs)) if xs else 0.0
    y_span = (max(ys) - min(ys)) if ys else 0.0
    horizontal_span = max(x_span, y_span, 1.0)
    depth_span = max((max(zs) - min(zs)) if zs else 1.0, 1.0)
    exaggeration = max(1.0, (horizontal_span * 0.4) / depth_span)
    z_ratio = min(1.0, depth_span * exaggeration / horizontal_span)
    fig.update_layout(
        title=f"Drillhole log, 3D -- {', '.join(pit_ids)}" if len(pit_ids) <= 5 else f"Drillhole log, 3D -- {len(pit_ids)} pits",
        scene=dict(
            xaxis_title="Easting (m)", yaxis_title="Northing (m)",
            zaxis_title=f"RL (m, {exaggeration:.0f}x vert.)" if exaggeration > 1 else "RL (m)",
            xaxis=dict(tickformat="d"), yaxis=dict(tickformat="d"),
            aspectmode="manual",
            aspectratio=dict(x=max(0.15, x_span / horizontal_span), y=max(0.15, y_span / horizontal_span), z=z_ratio),
            camera=dict(eye=dict(x=1.3, y=-1.3, z=0.8)),
        ),
        legend=dict(bgcolor="rgba(255,255,255,0.85)", bordercolor="#cccccc", borderwidth=1, itemsizing="constant"),
        height=720,
        meta=dict(vertical_exaggeration=round(exaggeration, 2), z_ratio=z_ratio),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def drillhole_kpis(repo: Repository, pit_ids: list[str]) -> dict:
    """Headline numbers for the pits on show: metres logged, assay coverage, length-weighted grade, ore metres
    and the best interval."""
    metres = assayed_m = grade_m = ore_m = 0.0
    n_int = 0
    best = None
    depths = []
    for pit_id in pit_ids:
        segs = _pit_segments(repo, pit_id)
        if segs:
            depths.append(max(s.to_m for s in segs))
        for s in segs:
            L = max(0.0, s.to_m - s.from_m)
            metres += L
            n_int += 1
            if (s.zone or "").upper() == "ORE":
                ore_m += L
            if s.grade_g_m3 is not None:
                assayed_m += L
                grade_m += L * s.grade_g_m3
                if best is None or s.grade_g_m3 > best[3]:
                    best = (s.pit_id, s.from_m, s.to_m, s.grade_g_m3)
    return {
        "pits": len(pit_ids), "intervals": n_int, "metres": round(metres, 1),
        "mean_depth": round(sum(depths) / len(depths), 2) if depths else None,
        "assayed_pct": round(100 * assayed_m / metres, 1) if metres else None,
        "mean_grade": round(grade_m / assayed_m, 3) if assayed_m else None,
        "ore_m": round(ore_m, 1), "ore_pct": round(100 * ore_m / metres, 1) if metres else None,
        "best": None if best is None else {"pit": best[0], "from": best[1], "to": best[2], "grade": round(best[3], 3)},
    }
