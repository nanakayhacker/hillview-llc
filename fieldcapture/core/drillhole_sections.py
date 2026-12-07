"""
Module 7 / 4B -- drillhole cross-sections. A section is a vertical plane along a line on the map, with a window
either side of it; every pit inside the window is projected onto the plane at its chainage (distance along the
line), and drawn with its intervals (coloured by lithology or grade class), its significant intercepts and its
end of hole. When a Geospatial MRE target is chosen, the blocks of the target's block model that sit on the
section line are drawn behind the pits, with the ground surface and the mineralised domain.

Sections can be defined by two points, or by a centre, an azimuth and a length; a series of parallel sections at
a fixed spacing steps across the area (the usual way a deposit is sectioned). The view is either true RL or
"flattened" (depth below the ground surface), matching core/variography.py's flattening.

Interactive figures are Plotly (pages); static figures are Matplotlib (PNG/PDF export).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from core.computations import compute_interval
from core.drillhole_desurvey import Point3D, position_along_straight_hole


@dataclass(frozen=True)
class Section:
    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    half_width: float

    @property
    def length(self) -> float:
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])

    @property
    def unit(self) -> tuple[float, float]:
        L = self.length or 1.0
        return (self.end[0] - self.start[0]) / L, (self.end[1] - self.start[1]) / L

    @property
    def azimuth(self) -> float:
        ux, uy = self.unit
        return math.degrees(math.atan2(ux, uy)) % 360

    def chainage(self, x: float, y: float) -> float:
        ux, uy = self.unit
        return (x - self.start[0]) * ux + (y - self.start[1]) * uy

    def offset(self, x: float, y: float) -> float:
        """Signed distance from the line (positive to the right looking along the section)."""
        ux, uy = self.unit
        return (x - self.start[0]) * uy - (y - self.start[1]) * ux

    def contains(self, x: float, y: float) -> bool:
        c = self.chainage(x, y)
        return abs(self.offset(x, y)) <= self.half_width and -self.half_width <= c <= self.length + self.half_width

    def window_polygon(self) -> list[tuple[float, float]]:
        ux, uy = self.unit
        px, py = uy * self.half_width, -ux * self.half_width
        (x1, y1), (x2, y2) = self.start, self.end
        return [(x1 + px, y1 + py), (x2 + px, y2 + py), (x2 - px, y2 - py), (x1 - px, y1 - py), (x1 + px, y1 + py)]

    def shifted(self, distance: float, name: str) -> "Section":
        ux, uy = self.unit
        dx, dy = uy * distance, -ux * distance
        return Section(name, (self.start[0] + dx, self.start[1] + dy), (self.end[0] + dx, self.end[1] + dy),
                       self.half_width)

    def to_dict(self) -> dict:
        return dict(name=self.name, x1=self.start[0], y1=self.start[1], x2=self.end[0], y2=self.end[1],
                    half_width=self.half_width, azimuth=self.azimuth, length=self.length)


def section_from_centre(name, cx, cy, azimuth_deg, length, half_width) -> Section:
    t = math.radians(azimuth_deg)
    dx, dy = math.sin(t) * length / 2, math.cos(t) * length / 2
    return Section(name, (cx - dx, cy - dy), (cx + dx, cy + dy), half_width)


def auto_section(pits, azimuth_deg: float = 90.0, half_width: float | None = None, name: str = "A") -> Section | None:
    """A section through the centroid of the pits, long enough to cross all of them."""
    if not pits:
        return None
    xs = [p.easting for p in pits]
    ys = [p.northing for p in pits]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    t = math.radians(azimuth_deg)
    proj = [(x - cx) * math.sin(t) + (y - cy) * math.cos(t) for x, y in zip(xs, ys)]
    length = max(2 * max(abs(min(proj)), abs(max(proj))) + 20.0, 40.0)
    hw = half_width if half_width else max(10.0, _mean_spacing(xs, ys) / 2)
    return section_from_centre(name, cx, cy, azimuth_deg, length, hw)


def _mean_spacing(xs, ys) -> float:
    if len(xs) < 2:
        return 20.0
    d = []
    for i in range(len(xs)):
        d.append(min(math.hypot(xs[i] - xs[j], ys[i] - ys[j]) for j in range(len(xs)) if j != i))
    return sum(d) / len(d)


def section_series(base: Section, spacing: float, count: int) -> list[Section]:
    """`count` parallel sections centred on `base`, `spacing` metres apart (named 1..count from left to right
    looking along the section)."""
    count = max(1, min(int(count), 60))
    first = -(count - 1) / 2.0
    return [base.shifted((first + i) * spacing, f"{base.name}{i + 1}" if count > 1 else base.name)
            for i in range(count)]


# ------------------------------------------------------------------------------------ projection
@dataclass
class SectionInterval:
    c_from: float
    c_to: float
    z_from: float
    z_to: float
    d_from: float
    d_to: float
    lithology: str
    zone: str
    grade: float | None


@dataclass
class SectionHole:
    pit_id: str
    chainage: float
    offset: float
    collar_rl: float
    eoh_depth: float
    intervals: list[SectionInterval] = field(default_factory=list)
    intercepts: list[tuple[float, float, float, float]] = field(default_factory=list)  # from, to, thickness, grade


@dataclass
class SectionBlock:
    chainage: float
    width: float
    top: float
    bottom: float
    top_depth: float | None
    grade: float
    classification: str
    offset: float


@dataclass
class SectionData:
    section: Section
    holes: list[SectionHole]
    blocks: list[SectionBlock]
    surface: list[tuple[float, float]]                 # (chainage, RL)
    domain: list[tuple[float, float, float]]           # (chainage, top RL, base RL)


def project_holes(repo, pits, section: Section) -> list[SectionHole]:
    out = []
    for p in pits:
        if not section.contains(p.easting, p.northing):
            continue
        collar = Point3D(easting=p.easting, northing=p.northing, rl=p.rl)
        hole = SectionHole(p.pit_id, section.chainage(p.easting, p.northing), section.offset(p.easting, p.northing),
                           p.rl, 0.0)
        for iv in repo.get_intervals(p.pit_id):
            a = position_along_straight_hole(collar, p.dip_deg, p.azimuth_deg, iv.from_m)
            b = position_along_straight_hole(collar, p.dip_deg, p.azimuth_deg, iv.to_m)
            c = compute_interval(iv)
            hole.intervals.append(SectionInterval(
                section.chainage(a.easting, a.northing), section.chainage(b.easting, b.northing), a.rl, b.rl,
                p.rl - a.rl, p.rl - b.rl, iv.lithology, iv.zone, c.section_grade_adj_g_m3))
            hole.eoh_depth = max(hole.eoh_depth, iv.to_m)
        for ic in repo.get_intercepts(p.pit_id):
            hole.intercepts.append((ic.from_m, ic.to_m, ic.total_thickness_m, ic.average_grade_g_m3))
        out.append(hole)
    out.sort(key=lambda h: h.chainage)
    return out


def project_blocks(blocks, section: Section) -> list[SectionBlock]:
    """Slices the block model with the section plane: the line is walked in small steps, each step falls in one
    block column, and that column's blocks are drawn over the stretch of the line that crosses it -- the way
    mining software cuts a regular block model, whatever the angle between the line and the grid."""
    if not blocks or section.length <= 0:
        return []
    size = blocks[0].block_size_m
    x0 = min(b.block_x for b in blocks)
    y0 = min(b.block_y for b in blocks)
    by_col: dict[tuple[int, int], list] = {}
    for b in blocks:
        by_col.setdefault((int(round((b.block_x - x0) / size)), int(round((b.block_y - y0) / size))), []).append(b)
    ux, uy = section.unit
    step = size / 20.0
    n = int(section.length / step) + 1
    runs: list[tuple[tuple[int, int], float, float]] = []
    for k in range(n + 1):
        c = min(k * step, section.length)
        x, y = section.start[0] + ux * c, section.start[1] + uy * c
        key = (int(math.floor((x - x0) / size + 0.5)), int(math.floor((y - y0) / size + 0.5)))
        if runs and runs[-1][0] == key:
            runs[-1] = (key, runs[-1][1], c)
        else:
            runs.append((key, c, c))
    out = []
    for key, c0, c1 in runs:
        for b in by_col.get(key, []):
            c1e = max(c1, c0 + step)
            out.append(SectionBlock((c0 + c1e) / 2, c1e - c0, b.block_top_rl, b.block_top_rl - b.thickness_m,
                                    None if b.depth_m is None else b.depth_m - b.thickness_m / 2,
                                    b.diluted_grade_g_m3, b.classification,
                                    abs(section.offset(b.block_x, b.block_y))))
    return sorted(out, key=lambda s_: (s_.chainage, -s_.top))


def surface_profile(pits, section: Section, step: float | None = None) -> list[tuple[float, float]]:
    from core.block_model import idw
    import numpy as np

    if not pits:
        return []
    pts = np.array([[p.easting, p.northing] for p in pits])
    rl = np.array([p.rl for p in pits])
    step = step or max(section.length / 60.0, 1.0)
    ux, uy = section.unit
    out = []
    c = 0.0
    while c <= section.length + 1e-6:
        x, y = section.start[0] + ux * c, section.start[1] + uy * c
        out.append((c, idw(pts, rl, x, y, k=4)))
        c += step
    return out


def domain_profile(repo, pits, section: Section, radius: float, step: float | None = None):
    from core.block_model import idw
    from core.mre_geospatial import pit_domains
    import numpy as np

    doms = pit_domains(repo, pits)
    if not doms:
        return []
    pts = np.array([[d.x, d.y] for d in doms])
    tops = np.array([d.top_depth for d in doms])
    bases = np.array([d.base_depth for d in doms])
    rl = np.array([d.collar_rl for d in doms])
    step = step or max(section.length / 60.0, 1.0)
    ux, uy = section.unit
    out = []
    c = 0.0
    while c <= section.length + 1e-6:
        x, y = section.start[0] + ux * c, section.start[1] + uy * c
        t = idw(pts, tops, x, y, radius=radius)
        b = idw(pts, bases, x, y, radius=radius)
        s = idw(pts, rl, x, y, k=4)
        if t is not None and b is not None and b > t:
            out.append((c, s - t, s - b))
        else:
            out.append((c, None, None))
        c += step
    return out


def build_section(repo, pits, section: Section, blocks=None, domain_radius: float | None = None) -> SectionData:
    return SectionData(
        section=section, holes=project_holes(repo, pits, section),
        blocks=project_blocks(blocks or [], section),
        surface=surface_profile(pits, section),
        domain=domain_profile(repo, pits, section, domain_radius) if domain_radius else [],
    )


# --------------------------------------------------------------------------------------- figures
def _y(rl, depth, flattened):
    return -depth if flattened else rl


def _hole_width(sd: SectionData) -> float:
    return max(sd.section.length / 90.0, 0.6)


def section_figure(sd: SectionData, color_by: str = "lithology", flattened: bool = False,
                   exaggeration: float = 5.0, show_blocks: bool = True):
    """Interactive section: blocks (grade classes) behind, pits as coloured bars, intercept labels, surface and
    domain lines. Vertical exaggeration is applied through the axis scale ratio."""
    import plotly.graph_objects as go

    from core.drillhole_3d import NOT_ASSAYED_COLOR, _lithology_colors
    from core.mre_plots import CLASS_COLORS, GRADE_CLASS_COLORS, grade_class_index, grade_class_labels

    fig = go.Figure()
    sec = sd.section
    labels = grade_class_labels()
    if show_blocks and sd.blocks:
        idx = grade_class_index([b.grade for b in sd.blocks])
        for k, colr in enumerate(GRADE_CLASS_COLORS):
            xs, ys, txt = [], [], []
            for b, kk in zip(sd.blocks, idx):
                if kk != k:
                    continue
                x0, x1 = b.chainage - b.width / 2, b.chainage + b.width / 2
                if flattened:
                    if b.top_depth is None:
                        continue
                    y0, y1 = -b.top_depth, -(b.top_depth + (b.top - b.bottom))
                else:
                    y0, y1 = b.top, b.bottom
                xs += [x0, x1, x1, x0, x0, None]
                ys += [y0, y0, y1, y1, y0, None]
            if xs:
                fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", fillcolor=colr, opacity=0.55, mode="lines",
                                         line=dict(color="rgba(60,60,60,0.25)", width=0.5),
                                         name=f"Blocks {labels[k]}", hoverinfo="skip", legendgroup="blocks"))
        # hover points at block centres
        bx, by, bt = [], [], []
        for b in sd.blocks:
            if flattened and b.top_depth is None:
                continue
            bx.append(b.chainage)
            by.append(-(b.top_depth + (b.top - b.bottom) / 2) if flattened else (b.top + b.bottom) / 2)
            bt.append(f"Block {b.grade:.3f} g/m³ (diluted), {b.classification}<br>top RL {b.top:.2f}")
        fig.add_trace(go.Scatter(x=bx, y=by, mode="markers", marker=dict(size=4, color="rgba(0,0,0,0)"),
                                 text=bt, hovertemplate="%{text}<extra></extra>", showlegend=False))
    if sd.surface:
        fig.add_trace(go.Scatter(x=[c for c, _ in sd.surface], y=[0.0 if flattened else z for _, z in sd.surface],
                                 mode="lines", line=dict(color="#6d4c41", width=2), name="Ground surface"))
    if sd.domain:
        surf = dict(sd.surface)
        for idx_, name, dash in ((1, "Top of mineralised domain", "dash"), (2, "Base of mineralised domain", "dot")):
            xs, ys = [], []
            for row in sd.domain:
                c, v = row[0], row[idx_]
                if v is None:
                    xs.append(None); ys.append(None)
                    continue
                xs.append(c)
                ys.append(v - surf.get(c, v) if flattened and c in surf else v)
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#d6006e", width=1.5, dash=dash),
                                     name=name))

    w = _hole_width(sd)
    lith_colors = _lithology_colors([iv.lithology for h in sd.holes for iv in h.intervals])
    groups: dict[str, dict] = {}
    for h in sd.holes:
        for iv in h.intervals:
            if color_by == "grade":
                if iv.grade is None:
                    key, colr = "Not assayed", NOT_ASSAYED_COLOR
                else:
                    k = int(grade_class_index([iv.grade])[0])
                    key, colr = labels[k], GRADE_CLASS_COLORS[k]
            else:
                key, colr = iv.lithology, lith_colors.get(iv.lithology, "#999")
            g = groups.setdefault(key, dict(color=colr, x=[], y=[], hx=[], hy=[], ht=[]))
            cm = (iv.c_from + iv.c_to) / 2
            y0 = _y(iv.z_from, iv.d_from, flattened)
            y1 = _y(iv.z_to, iv.d_to, flattened)
            g["x"] += [cm - w / 2, cm + w / 2, cm + w / 2, cm - w / 2, cm - w / 2, None]
            g["y"] += [y0, y0, y1, y1, y0, None]
            g["hx"].append(cm)
            g["hy"].append((y0 + y1) / 2)
            gt = "not assayed" if iv.grade is None else f"{iv.grade:.3f} g/m³"
            g["ht"].append(f"<b>{h.pit_id}</b> {iv.d_from:.2f}-{iv.d_to:.2f} m<br>{iv.lithology} ({iv.zone})<br>{gt}"
                           f"<br>offset {h.offset:+.1f} m from the line")
    for key, g in groups.items():
        fig.add_trace(go.Scatter(x=g["x"], y=g["y"], fill="toself", fillcolor=g["color"], mode="lines",
                                 line=dict(color="#222", width=0.6), name=key, legendgroup="iv", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=g["hx"], y=g["hy"], mode="markers", marker=dict(size=6, color="rgba(0,0,0,0)"),
                                 text=g["ht"], hovertemplate="%{text}<extra></extra>", showlegend=False))
    ann_y = []
    for h in sd.holes:
        top = 0.0 if flattened else h.collar_rl
        fig.add_annotation(x=h.chainage, y=top, text=f"<b>{h.pit_id}</b>", showarrow=False, yshift=14,
                           font=dict(size=10), textangle=-60 if len(sd.holes) > 12 else 0)
        for fr, to, th, gr in h.intercepts:
            ymid = -(fr + to) / 2 if flattened else h.collar_rl - (fr + to) / 2
            fig.add_annotation(x=h.chainage + w, y=ymid, text=f"{th:.1f} m @ {gr:.2f}", showarrow=False,
                               xanchor="left", font=dict(size=9, color="#b00020"))
            fig.add_shape(type="rect", x0=h.chainage - w * 0.75, x1=h.chainage + w * 0.75,
                          y0=-fr if flattened else h.collar_rl - fr, y1=-to if flattened else h.collar_rl - to,
                          line=dict(color="#b00020", width=2))
        ann_y.append(top)
    fig.update_layout(
        title=f"Section {sec.name}: azimuth {sec.azimuth:.0f}°, {sec.length:.0f} m long, window ±{sec.half_width:g} m, "
              f"{len(sd.holes)} pits" + (", flattened to depth below surface" if flattened else ""),
        xaxis=dict(title=f"Distance along section from ({sec.start[0]:.0f}, {sec.start[1]:.0f}) (m)",
                   zeroline=False, gridcolor="#eee"),
        yaxis=dict(title="Depth below surface (m)" if flattened else f"RL (m), vertical exaggeration {exaggeration:g}x",
                   scaleanchor="x", scaleratio=exaggeration, gridcolor="#eee", zeroline=False),
        height=560, legend=dict(orientation="h", y=-0.18), margin=dict(l=60, r=20, t=60, b=60),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    )
    return fig


def plan_figure(pits, sections: list[Section], current: int = 0, boundary=None):
    """Plan locator: pits, every section line of the series, the current section's window. Clicking on it in
    the page sets the section end points."""
    import plotly.graph_objects as go

    fig = go.Figure()
    # An invisible grid over the whole area, so a click anywhere on the plan (not only on a pit) gives the page
    # a coordinate to start or end the section line.
    xs = [p.easting for p in pits] + [c for s in sections for c in (s.start[0], s.end[0])]
    ys = [p.northing for p in pits] + [c for s in sections for c in (s.start[1], s.end[1])]
    for ring in boundary or []:
        xs += [q[0] for q in ring]
        ys += [q[1] for q in ring]
    if xs:
        pad = 0.08 * max(max(xs) - min(xs), max(ys) - min(ys), 10.0)
        n = 60
        gx = [min(xs) - pad + i * (max(xs) - min(xs) + 2 * pad) / (n - 1) for i in range(n)]
        gy = [min(ys) - pad + i * (max(ys) - min(ys) + 2 * pad) / (n - 1) for i in range(n)]
        fig.add_trace(go.Heatmap(x=gx, y=gy, z=[[0] * n for _ in range(n)], showscale=False, opacity=0,
                                 hovertemplate="%{x:.0f}, %{y:.0f}<extra>click</extra>", name="click grid",
                                 colorscale=[[0, "white"], [1, "white"]]))
    for ring in boundary or []:
        fig.add_trace(go.Scatter(x=[p[0] for p in ring], y=[p[1] for p in ring], mode="lines",
                                 line=dict(color="#d6006e", width=1.5), name="Boundary", hoverinfo="skip"))
    for i, s in enumerate(sections):
        poly = s.window_polygon()
        if i == current:
            fig.add_trace(go.Scatter(x=[p[0] for p in poly], y=[p[1] for p in poly], fill="toself",
                                     fillcolor="rgba(31,120,180,0.15)", line=dict(color="rgba(31,120,180,0.5)"),
                                     name="Window", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[s.start[0], s.end[0]], y=[s.start[1], s.end[1]], mode="lines+text",
                                 text=[s.name, ""], textposition="bottom left",
                                 line=dict(color="#1f78b4" if i == current else "#9ecae1", width=3 if i == current else 1.5),
                                 name=f"Section {s.name}", showlegend=False, hoverinfo="skip"))
    inside = sections[current] if sections else None
    fig.add_trace(go.Scatter(
        x=[p.easting for p in pits], y=[p.northing for p in pits], mode="markers",
        marker=dict(size=7, color=["#b00020" if inside and inside.contains(p.easting, p.northing) else "#333"
                                   for p in pits]),
        text=[p.pit_id for p in pits], hovertemplate="%{text}<br>%{x:.1f}, %{y:.1f}<extra></extra>", name="Pits"))
    fig.update_layout(title="Plan", height=460,
                      xaxis=dict(title="Easting (m)", constrain="domain"),
                      yaxis=dict(title="Northing (m)", scaleanchor="x", scaleratio=1),
                      margin=dict(l=60, r=20, t=50, b=50), legend=dict(orientation="h", y=-0.2),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", clickmode="event")
    return fig


def section_png(sd: SectionData, path, color_by: str = "lithology", flattened: bool = False,
                exaggeration: float = 5.0, ax=None):
    """Static version of `section_figure` for PNG/PDF export."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    from core.drillhole_3d import NOT_ASSAYED_COLOR, _lithology_colors
    from core.mre_plots import GRADE_CLASS_COLORS, grade_class_index, grade_class_labels

    own = ax is None
    if own:
        zs = [(_y(iv.z_from, iv.d_from, flattened)) for h in sd.holes for iv in h.intervals] or [0.0, 1.0]
        ratio = (max(zs) - min(zs) + 4) * exaggeration / max(sd.section.length, 1.0)
        fig, ax = plt.subplots(figsize=(11, max(3.6, min(8.0, 9.0 * ratio + 2.2))), dpi=150)
    sec = sd.section
    labels = grade_class_labels()
    handles = []
    for b in sd.blocks:
        if flattened and b.top_depth is None:
            continue
        k = int(grade_class_index([b.grade])[0])
        y0 = -b.top_depth if flattened else b.top
        hgt = b.top - b.bottom
        ax.add_patch(Rectangle((b.chainage - b.width / 2, y0 - hgt), b.width, hgt, facecolor=GRADE_CLASS_COLORS[k],
                               alpha=0.5, edgecolor=(0.3, 0.3, 0.3, 0.2), lw=0.3))
    if sd.blocks:
        handles += [Patch(color=c, alpha=0.5, label=f"Blocks {l}") for c, l in zip(GRADE_CLASS_COLORS, labels)]
    if sd.surface:
        ax.plot([c for c, _ in sd.surface], [0 if flattened else z for _, z in sd.surface], color="#6d4c41", lw=1.5,
                label="Ground surface")
    if sd.domain:
        surf = {round(c, 6): z for c, z in sd.surface}

        def _dy(c, v):
            if v is None:
                return float("nan")
            return v - surf.get(round(c, 6), v) if flattened else v
        ax.plot([r[0] for r in sd.domain], [_dy(r[0], r[1]) for r in sd.domain], "--", color="#d6006e", lw=1,
                label="Domain top")
        ax.plot([r[0] for r in sd.domain], [_dy(r[0], r[2]) for r in sd.domain], ":", color="#d6006e", lw=1,
                label="Domain base")
    w = _hole_width(sd)
    lith_colors = _lithology_colors([iv.lithology for h in sd.holes for iv in h.intervals])
    seen = {}
    for h in sd.holes:
        for iv in h.intervals:
            if color_by == "grade":
                if iv.grade is None:
                    key, colr = "Not assayed", NOT_ASSAYED_COLOR
                else:
                    k = int(grade_class_index([iv.grade])[0])
                    key, colr = labels[k], GRADE_CLASS_COLORS[k]
            else:
                key, colr = iv.lithology, lith_colors.get(iv.lithology, "#999")
            seen[key] = colr
            cm = (iv.c_from + iv.c_to) / 2
            y0, y1 = _y(iv.z_from, iv.d_from, flattened), _y(iv.z_to, iv.d_to, flattened)
            ax.add_patch(Rectangle((cm - w / 2, y1), w, y0 - y1, facecolor=colr, edgecolor="#222", lw=0.4))
        top = 0 if flattened else h.collar_rl
        ax.text(h.chainage, top, h.pit_id, rotation=60, fontsize=6, ha="left", va="bottom")
        for fr, to, th, gr in h.intercepts:
            ymid = -(fr + to) / 2 if flattened else h.collar_rl - (fr + to) / 2
            ax.text(h.chainage + w, ymid, f"{th:.1f} m @ {gr:.2f}", fontsize=5.5, color="#b00020", va="center")
    handles += [Patch(color=c, label=k) for k, c in seen.items()]
    ax.set_aspect(exaggeration)
    ax.autoscale_view()
    ys = [(_y(iv.z_from, iv.d_from, flattened)) for h in sd.holes for iv in h.intervals]
    ys += [(_y(iv.z_to, iv.d_to, flattened)) for h in sd.holes for iv in h.intervals]
    ys += [0 if flattened else z for _, z in sd.surface if z is not None]
    if ys:
        ax.set_ylim(min(ys) - 1, max(ys) + 3)
    ax.set_xlim(-sec.half_width * 0.2, sec.length + sec.half_width * 0.2)
    ax.set_xlabel("Distance along section (m)", fontsize=8)
    ax.set_ylabel("Depth below surface (m)" if flattened else f"RL (m), {exaggeration:g}x vertical", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(color="#eee", lw=0.5)
    ax.set_title(f"Section {sec.name}: azimuth {sec.azimuth:.0f}°, window ±{sec.half_width:g} m, {len(sd.holes)} pits",
                 fontsize=9)
    ax.legend(handles=handles + ax.get_legend_handles_labels()[0], fontsize=6, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), ncol=6, framealpha=0.9)
    if own:
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return path


def series_pdf(sections_data: list[SectionData], plan_pits, path, color_by="lithology", flattened=False,
               exaggeration=5.0):
    """One page with the plan of the series, then one page per section."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        fig, ax = plt.subplots(figsize=(11, 7.5))
        ax.scatter([p.easting for p in plan_pits], [p.northing for p in plan_pits], s=10, color="#333")
        for sd in sections_data:
            poly = sd.section.window_polygon()
            ax.fill([p[0] for p in poly], [p[1] for p in poly], color="#1f78b4", alpha=0.08)
            ax.plot([sd.section.start[0], sd.section.end[0]], [sd.section.start[1], sd.section.end[1]], color="#1f78b4")
            ax.text(sd.section.start[0], sd.section.start[1], sd.section.name, fontsize=8)
        ax.set_aspect("equal")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.set_title("Section lines (plan)")
        pdf.savefig(fig)
        plt.close(fig)
        for sd in sections_data:
            fig, ax = plt.subplots(figsize=(11, 7.5))
            section_png(sd, None, color_by, flattened, exaggeration, ax=ax)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    return path


def auto_exaggeration(sd: "SectionData", target_ratio: float = 3.0) -> float:
    """Vertical exaggeration that makes the section's vertical extent about 1/target_ratio of its length, so
    thin alluvial layers along a long line stay readable (between 1x and 50x, rounded)."""
    tops = [h.collar_rl for h in sd.holes]
    bases = [h.collar_rl - h.eoh_depth for h in sd.holes]
    if not tops:
        return 5.0
    relief = max(tops) - min(bases)
    length = sd.section.length if hasattr(sd, "section") else 100.0
    ve = length / (target_ratio * max(relief, 0.5))
    return float(min(50.0, max(1.0, round(ve))))
