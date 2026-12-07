"""
Module 4B -- plots of the regular 3D block model: interactive Plotly figures for the pages and static
Matplotlib PNGs for the PDF/DOCX reports, built from the same numbers.

* 3D block model: every block a solid cuboid (one batched Mesh3d per colour), true coordinates on the axes,
  vertical exaggeration applied through the scene aspect ratio (so hover still reads the real RL), optional
  block edges, pit traces with their composites, the ground surface and a section slab.
* 2D "flattened" plans: the block columns summed into ore thickness, accumulation (grade x thickness), average
  grade, tonnage per column, classification and kriging variance; a level plan at one depth below surface.
* Grade-tonnage curve, swath plots (blocks against declustered composites along easting, northing and depth)
  and the variogram panel for the reports.

Grades are coloured with the app's own grade classes (core/mapping.DEFAULT_GRADE_BREAKS_G_M3 and
GRADE_CLASS_COLORS) so a grade looks the same here as on every other map; continuous quantities use a single
sequential scale.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core.mapping import DEFAULT_GRADE_BREAKS_G_M3, GRADE_CLASS_COLORS

CLASS_COLORS = {"Measured": "#2e7d32", "Indicated": "#f9a825", "Inferred": "#c62828"}
PASS_COLORS = {1: "#257de0", 2: "#f47230"}
SEQUENTIAL = "Viridis"
COLOR_BY = {
    "grade": "Diluted grade (g/m³), grade classes",
    "grade_continuous": "Diluted grade (g/m³), continuous",
    "classification": "Classification (indicative)",
    "kriging_variance": "Kriging variance",
    "slope": "Slope of regression",
    "efficiency": "Kriging efficiency",
    "pass": "Search pass",
    "depth": "Depth below surface (m)",
}
PLAN_VALUES = {
    "accumulation": ("Accumulation (g/m²)", "accumulation_g_m2"),
    "grade": ("Average diluted grade (g/m³)", "diluted_grade_g_m3"),
    "thickness": ("Ore thickness (m)", "ore_thickness_m"),
    "tonnage": ("Tonnage per column (t)", "tonnage_t"),
    "ounces": ("Gold per column (oz)", "resource_oz"),
    "top_depth": ("Depth to top of ore (m)", "top_depth_m"),
    "kriging_variance": ("Kriging variance (volume-weighted)", "kriging_variance"),
    "classification": ("Classification", "classification"),
}


def grade_class_index(values) -> np.ndarray:
    edges = np.array(DEFAULT_GRADE_BREAKS_G_M3[1:])
    return np.searchsorted(edges, np.asarray(values, float), side="right")


def grade_class_labels() -> list[str]:
    b = list(DEFAULT_GRADE_BREAKS_G_M3)
    out = []
    for i, lo in enumerate(b):
        out.append(f"{lo:.2f}-{b[i + 1]:.2f} g/m³" if i + 1 < len(b) else f"≥ {lo:.2f} g/m³")
    return out


def _value(b, key):
    return {
        "kriging_variance": b.kriging_variance, "slope": b.slope_of_regression, "efficiency": b.kriging_efficiency,
        "depth": b.depth_m, "grade_continuous": b.diluted_grade_g_m3,
    }[key]


def auto_exaggeration(blocks) -> float:
    if not blocks:
        return 1.0
    xs = [b.block_x for b in blocks]
    ys = [b.block_y for b in blocks]
    zs = [b.block_top_rl for b in blocks] + [b.block_top_rl - b.thickness_m for b in blocks]
    horiz = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    vert = max(max(zs) - min(zs), 0.5)
    return float(min(50.0, max(1.0, round(0.3 * horiz / vert))))


def _cuboid_arrays(blocks):
    """Vertices and triangles of all blocks at once (8 vertices, 12 triangles per block)."""
    n = len(blocks)
    cx = np.array([b.block_x for b in blocks])
    cy = np.array([b.block_y for b in blocks])
    hs = np.array([b.block_size_m / 2 for b in blocks])
    top = np.array([b.block_top_rl for b in blocks])
    bot = top - np.array([b.thickness_m for b in blocks])
    corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    X = cx[:, None] + corners[None, :, 0] * hs[:, None]
    Y = cy[:, None] + corners[None, :, 1] * hs[:, None]
    Z = np.where(corners[None, :, 2] == 1, top[:, None], bot[:, None])
    tri = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    off = (np.arange(n) * 8)[:, None, None]
    T = (tri[None, :, :] + off).reshape(-1, 3)
    return X.ravel(), Y.ravel(), Z.ravel(), T


def _edges_trace(blocks, go):
    xs, ys, zs = [], [], []
    for b in blocks:
        h = b.block_size_m / 2
        t, bo = b.block_top_rl, b.block_top_rl - b.thickness_m
        for z in (t, bo):
            xs += [b.block_x - h, b.block_x + h, b.block_x + h, b.block_x - h, b.block_x - h, None]
            ys += [b.block_y - h, b.block_y - h, b.block_y + h, b.block_y + h, b.block_y - h, None]
            zs += [z, z, z, z, z, None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="rgba(40,40,40,0.35)", width=1),
                        hoverinfo="skip", showlegend=False, name="Block edges")


def _mesh(blocks, go, name, color=None, intensity=None, colorscale=None, cmin=None, cmax=None, colorbar=None,
          showlegend=True, opacity=1.0):
    X, Y, Z, T = _cuboid_arrays(blocks)
    kw = dict(x=X, y=Y, z=Z, i=T[:, 0], j=T[:, 1], k=T[:, 2], name=name, flatshading=True, opacity=opacity,
              lighting=dict(ambient=0.55, diffuse=0.8, specular=0.05, roughness=0.9), hoverinfo="skip",
              showlegend=showlegend)
    if intensity is not None:
        kw.update(intensity=np.repeat(np.asarray(intensity, float), 12), intensitymode="cell",
                  colorscale=colorscale or SEQUENTIAL, cmin=cmin, cmax=cmax, colorbar=colorbar, showscale=True)
    else:
        kw.update(color=color)
    return go.Mesh3d(**kw)


def _hover_trace(blocks, go):
    txt = [
        (f"X {b.block_x:.1f}  Y {b.block_y:.1f}  Z {b.block_z_rl:.2f}<br>"
         f"Grade {b.grade_g_m3:.3f} g/m³ (diluted {b.diluted_grade_g_m3:.3f})<br>"
         f"Kriging variance {b.kriging_variance:.4g}<br>"
         + (f"Slope of regression {b.slope_of_regression:.2f}, efficiency {b.kriging_efficiency:.2f}<br>"
            if b.slope_of_regression is not None else "")
         + f"{b.n_samples_used} composites"
         + (f" from {b.n_holes} pits" if b.n_holes is not None else "")
         + (f", pass {b.estimation_pass}" if b.estimation_pass else "")
         + f"<br>{b.classification}, {b.tonnage_t:.0f} t, {b.resource_oz:.2f} oz"
         + (f"<br>Depth {b.depth_m:.2f} m below surface" if b.depth_m is not None else ""))
        for b in blocks
    ]
    return go.Scatter3d(x=[b.block_x for b in blocks], y=[b.block_y for b in blocks],
                        z=[b.block_z_rl for b in blocks], mode="markers",
                        marker=dict(size=2, color="rgba(0,0,0,0.01)"), text=txt,
                        hovertemplate="%{text}<extra></extra>", showlegend=False, name="Block info")


@dataclass
class Drillhole:
    pit_id: str
    x: float
    y: float
    collar_rl: float
    eoh_rl: float
    composites: list[tuple[float, float]]   # (RL of midpoint, grade)


def drillholes_for_pits(repo, pits) -> list[Drillhole]:
    from core.mre_geospatial import samples_from_pits

    samples = samples_from_pits(repo, pits)
    by_pit: dict[str, list] = {}
    for s in samples:
        by_pit.setdefault(s.pit_id, []).append((s.z, s.grade_g_m3))
    out = []
    for p in pits:
        ivs = repo.get_intervals(p.pit_id)
        eoh = max((iv.to_m for iv in ivs), default=p.max_depth_m or 0.0)
        out.append(Drillhole(p.pit_id, p.easting, p.northing, p.rl, p.rl - eoh, by_pit.get(p.pit_id, [])))
    return out


def block_model_3d(blocks, color_by: str = "grade", cutoff: float = 0.0, exaggeration: float | None = None,
                   drillholes: list[Drillhole] | None = None, edges: bool | None = None, wireframe=None,
                   surface: tuple | None = None, title: str | None = None, section=None):
    """Interactive 3D block model. `section`, if given, is a core.drillhole_sections.Section: only blocks and
    holes inside its window are drawn, and the section plane is shown."""
    import plotly.graph_objects as go

    fig = go.Figure()
    shown = [b for b in blocks if b.diluted_grade_g_m3 >= cutoff]
    if section is not None:
        shown = [b for b in shown if abs(section.offset(b.block_x, b.block_y)) <= section.half_width
                 and -section.half_width <= section.chainage(b.block_x, b.block_y) <= section.length + section.half_width]
        if drillholes:
            drillholes = [d for d in drillholes if section.contains(d.x, d.y)]
    ve = exaggeration or auto_exaggeration(blocks)
    if not shown:
        fig.update_layout(title=title or "No blocks to show -- run the estimate, or lower the cut-off")
    elif color_by == "classification":
        for cls, colr in CLASS_COLORS.items():
            sub = [b for b in shown if b.classification == cls]
            if sub:
                fig.add_trace(_mesh(sub, go, f"{cls} ({len(sub)})", color=colr))
    elif color_by == "pass":
        for p, colr in PASS_COLORS.items():
            sub = [b for b in shown if (b.estimation_pass or 1) == p]
            if sub:
                fig.add_trace(_mesh(sub, go, f"Pass {p} ({len(sub)})", color=colr))
    elif color_by == "grade" or color_by not in COLOR_BY:
        idx = grade_class_index([b.diluted_grade_g_m3 for b in shown])
        labels = grade_class_labels()
        for i, colr in enumerate(GRADE_CLASS_COLORS):
            sub = [b for b, k in zip(shown, idx) if k == i]
            if sub:
                fig.add_trace(_mesh(sub, go, f"{labels[i]} ({len(sub)})", color=colr))
    else:
        vals = np.array([_value(b, color_by) if _value(b, color_by) is not None else np.nan for b in shown], float)
        ok = np.isfinite(vals)
        sub = [b for b, k in zip(shown, ok) if k]
        if sub:
            lo, hi = float(np.nanpercentile(vals, 2)), float(np.nanpercentile(vals, 98))
            fig.add_trace(_mesh(sub, go, COLOR_BY[color_by], intensity=vals[ok], cmin=lo, cmax=hi if hi > lo else lo + 1e-9,
                                colorbar=dict(title=COLOR_BY[color_by], len=0.6), showlegend=False))
    if shown:
        if edges if edges is not None else len(shown) <= 4000:
            fig.add_trace(_edges_trace(shown, go))
        fig.add_trace(_hover_trace(shown, go))
    for d in drillholes or []:
        fig.add_trace(go.Scatter3d(x=[d.x, d.x], y=[d.y, d.y], z=[d.collar_rl, d.eoh_rl], mode="lines",
                                   line=dict(color="#333333", width=4), name="Pits", legendgroup="pits",
                                   showlegend=d is drillholes[0], hovertemplate=f"{d.pit_id}<extra></extra>"))
    comps = [(d.x, d.y, z, g, d.pit_id) for d in (drillholes or []) for z, g in d.composites]
    if comps:
        idx = grade_class_index([c[3] for c in comps])
        fig.add_trace(go.Scatter3d(
            x=[c[0] for c in comps], y=[c[1] for c in comps], z=[c[2] for c in comps], mode="markers",
            marker=dict(size=4, color=[GRADE_CLASS_COLORS[k] for k in idx], line=dict(color="#111", width=1)),
            name="Composites", text=[f"{c[4]}: {c[3]:.3f} g/m³ at RL {c[2]:.2f}" for c in comps],
            hovertemplate="%{text}<extra></extra>"))
        # Pit names: always on a few pits; on many they overprint each other, so they become a legend
        # entry the user can switch on.
        fig.add_trace(go.Scatter3d(x=[d.x for d in drillholes], y=[d.y for d in drillholes],
                                   z=[d.collar_rl + 0.3 for d in drillholes], mode="text",
                                   text=[d.pit_id for d in drillholes], textfont=dict(size=9, color="#444"),
                                   name="Pit names", showlegend=len(drillholes) > 25,
                                   visible=True if len(drillholes) <= 25 else "legendonly", hoverinfo="skip"))
    if surface is not None:
        sx, sy, sz = surface
        fig.add_trace(go.Surface(x=sx, y=sy, z=sz, opacity=0.25, colorscale=[[0, "#8d6e63"], [1, "#8d6e63"]],
                                 showscale=False, name="Ground surface", hoverinfo="skip", showlegend=True))
    if wireframe is not None:
        from core.geomodel_3d import add_wireframe_to_figure
        add_wireframe_to_figure(fig, wireframe)
    if section is not None:
        _add_section_plane(fig, go, section, blocks, drillholes)

    pts = shown or blocks
    if pts:
        xs = [b.block_x for b in pts] + [d.x for d in drillholes or []]
        ys = [b.block_y for b in pts] + [d.y for d in drillholes or []]
        zs = ([b.block_top_rl for b in pts] + [b.block_top_rl - b.thickness_m for b in pts]
              + [d.collar_rl for d in drillholes or []] + [d.eoh_rl for d in drillholes or []])
        dx, dy, dz = max(xs) - min(xs) or 1.0, max(ys) - min(ys) or 1.0, max(zs) - min(zs) or 1.0
        m = max(dx, dy)
        aspect = dict(x=dx / m, y=dy / m, z=min(2.0, dz * ve / m))
    else:
        aspect = dict(x=1, y=1, z=0.4)
    fig.update_layout(
        scene=dict(xaxis_title="Easting (m)", yaxis_title="Northing (m)",
                   zaxis_title=f"RL (m), vertical exaggeration {ve:g}x", aspectmode="manual", aspectratio=aspect,
                   camera=dict(eye=dict(x=1.35, y=-1.45, z=0.95))),
        legend=dict(orientation="h", y=-0.02), margin=dict(l=0, r=0, t=40, b=0), height=680,
        title=title, paper_bgcolor="#ffffff",
    )
    return fig


def _add_section_plane(fig, go, section, blocks, drillholes):
    zs = [b.block_top_rl for b in blocks] + [b.block_top_rl - b.thickness_m for b in blocks]
    zs += [d.collar_rl for d in drillholes or []] + [d.eoh_rl for d in drillholes or []]
    if not zs:
        return
    z0, z1 = min(zs) - 1, max(zs) + 1
    (x1, y1), (x2, y2) = section.start, section.end
    fig.add_trace(go.Mesh3d(x=[x1, x2, x2, x1], y=[y1, y2, y2, y1], z=[z0, z0, z1, z1], i=[0, 0], j=[1, 2],
                            k=[2, 3], color="#1f78b4", opacity=0.18, name=f"Section {section.name}",
                            hoverinfo="skip", showlegend=True))


def surface_grid(pits, extent, n: int = 40):
    """IDW ground surface from the pit collars over (xmin, ymin, xmax, ymax)."""
    from core.block_model import idw

    if len(pits) < 3:
        return None
    pts = np.array([[p.easting, p.northing] for p in pits])
    rl = np.array([p.rl for p in pits])
    xmin, ymin, xmax, ymax = extent
    gx = np.linspace(xmin, xmax, n)
    gy = np.linspace(ymin, ymax, n)
    z = np.array([[idw(pts, rl, x, y, k=6) for x in gx] for y in gy])
    return gx, gy, z


# ---------------------------------------------------------------------------------------- 2D plans
def column_grid(columns, size: float):
    xs = sorted({round(c.x, 3) for c in columns})
    ys = sorted({round(c.y, 3) for c in columns})
    if not xs:
        return [], [], {}
    x0, y0 = xs[0], ys[0]
    nx = int(round((xs[-1] - x0) / size)) + 1
    ny = int(round((ys[-1] - y0) / size)) + 1
    gx = [x0 + i * size for i in range(nx)]
    gy = [y0 + j * size for j in range(ny)]
    where = {(int(round((c.x - x0) / size)), int(round((c.y - y0) / size))): c for c in columns}
    return gx, gy, where


def plan_figure(columns, value: str = "accumulation", collars=None, boundary=None, title: str | None = None):
    import plotly.graph_objects as go

    label, attr = PLAN_VALUES.get(value, PLAN_VALUES["accumulation"])
    fig = go.Figure()
    if columns:
        size = columns[0].size_m
        gx, gy, where = column_grid(columns, size)
        z = [[None] * len(gx) for _ in gy]
        txt = [[""] * len(gx) for _ in gy]
        for (i, j), c in where.items():
            v = getattr(c, attr)
            txt[j][i] = (f"X {c.x:.0f} Y {c.y:.0f}<br>{c.n_blocks} blocks, {c.ore_thickness_m:.1f} m<br>"
                         f"Grade {c.diluted_grade_g_m3:.3f} g/m³ (diluted)<br>Accumulation {c.accumulation_g_m2:.3f} g/m²"
                         f"<br>{c.tonnage_t:.0f} t, {c.resource_oz:.2f} oz<br>{c.classification}")
            if value == "classification":
                v = {"Measured": 0, "Indicated": 1, "Inferred": 2}[v]
            z[j][i] = v
        if value == "classification":
            cs = [[0, CLASS_COLORS["Measured"]], [0.33, CLASS_COLORS["Measured"]], [0.34, CLASS_COLORS["Indicated"]],
                  [0.66, CLASS_COLORS["Indicated"]], [0.67, CLASS_COLORS["Inferred"]], [1, CLASS_COLORS["Inferred"]]]
            fig.add_trace(go.Heatmap(x=gx, y=gy, z=z, text=txt, hovertemplate="%{text}<extra></extra>", zmin=0,
                                     zmax=2, colorscale=cs, colorbar=dict(tickvals=[0, 1, 2],
                                                                          ticktext=list(CLASS_COLORS), title=label)))
        elif value == "grade":
            idx = [[None if v is None else int(grade_class_index([v])[0]) for v in row] for row in z]
            n = len(GRADE_CLASS_COLORS)
            cs = []
            for k, colr in enumerate(GRADE_CLASS_COLORS):
                cs += [[k / n, colr], [(k + 1) / n, colr]]
            fig.add_trace(go.Heatmap(x=gx, y=gy, z=idx, text=txt, hovertemplate="%{text}<extra></extra>",
                                     zmin=-0.5, zmax=n - 0.5, colorscale=cs,
                                     colorbar=dict(tickvals=list(range(n)), ticktext=grade_class_labels(), title=label)))
        else:
            fig.add_trace(go.Heatmap(x=gx, y=gy, z=z, text=txt, hovertemplate="%{text}<extra></extra>",
                                     colorscale=SEQUENTIAL, colorbar=dict(title=label)))
    if boundary is not None:
        for ring in boundary:
            fig.add_trace(go.Scatter(x=[p[0] for p in ring], y=[p[1] for p in ring], mode="lines",
                                     line=dict(color="#d6006e", width=2), name="Boundary", hoverinfo="skip"))
    if collars:
        fig.add_trace(go.Scatter(x=[c[1] for c in collars], y=[c[2] for c in collars], mode="markers",
                                 marker=dict(size=6, color="#111", symbol="circle-open"), name="Pits",
                                 text=[c[0] for c in collars], hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(title=title or label, xaxis=dict(title="Easting (m)", constrain="domain"),
                      yaxis=dict(title="Northing (m)", scaleanchor="x", scaleratio=1), height=620,
                      margin=dict(l=60, r=20, t=50, b=50), legend=dict(orientation="h", y=-0.12),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff")
    return fig


def level_depths(blocks) -> list[float]:
    return sorted({round(b.depth_m, 3) for b in blocks if b.depth_m is not None})


def level_plan_figure(blocks, depth: float, collars=None, boundary=None):
    """Plan of the blocks of one level (depth of the block centre below surface)."""
    from core.mre_geospatial import BlockColumn

    sel = [b for b in blocks if b.depth_m is not None and abs(b.depth_m - depth) < 1e-3]
    cols = [BlockColumn(x=b.block_x, y=b.block_y, size_m=b.block_size_m, n_blocks=1, ore_thickness_m=b.thickness_m,
                        top_rl=b.block_top_rl, base_rl=b.block_top_rl - b.thickness_m, top_depth_m=b.depth_m,
                        grade_g_m3=b.grade_g_m3, diluted_grade_g_m3=b.diluted_grade_g_m3,
                        accumulation_g_m2=b.grade_g_m3 * b.thickness_m, tonnage_t=b.tonnage_t,
                        resource_oz=b.resource_oz, classification=b.classification,
                        kriging_variance=b.kriging_variance) for b in sel]
    return plan_figure(cols, "grade", collars, boundary,
                       title=f"Level {depth:.2f} m below surface: diluted grade ({len(sel)} blocks)")


# ------------------------------------------------------------------------------- grade-tonnage, swath
def grade_tonnage(blocks, n: int = 40) -> list[dict]:
    if not blocks:
        return []
    g = np.array([b.diluted_grade_g_m3 for b in blocks])
    t = np.array([b.tonnage_t for b in blocks])
    oz = np.array([b.resource_oz for b in blocks])
    v = np.array([b.volume_m3 for b in blocks])
    cut = np.unique(np.concatenate([[0.0], np.linspace(0, np.percentile(g, 98), n), list(DEFAULT_GRADE_BREAKS_G_M3)]))
    rows = []
    for c in cut:
        m = g >= c
        if not m.any():
            continue
        rows.append(dict(cutoff=float(c), tonnage_t=float(t[m].sum()), volume_m3=float(v[m].sum()),
                         grade=float((g[m] * v[m]).sum() / v[m].sum()), ounces=float(oz[m].sum()),
                         blocks=int(m.sum())))
    return rows


def grade_tonnage_figure(rows):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=[r["cutoff"] for r in rows], y=[r["tonnage_t"] for r in rows], name="Tonnage (t)",
                             line=dict(color="#257de0", width=3)), secondary_y=False)
    fig.add_trace(go.Scatter(x=[r["cutoff"] for r in rows], y=[r["grade"] for r in rows],
                             name="Average diluted grade (g/m³)", line=dict(color="#f47230", width=3)), secondary_y=True)
    fig.update_xaxes(title="Cut-off, diluted grade (g/m³)")
    fig.update_yaxes(title="Tonnage above cut-off (t)", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title="Average grade above cut-off (g/m³)", secondary_y=True, rangemode="tozero")
    fig.update_layout(title="Grade-tonnage curve", height=420, legend=dict(orientation="h", y=-0.2),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", margin=dict(l=60, r=60, t=50, b=60))
    return fig


def swath(blocks, comps, axis: str, width: float) -> list[dict]:
    """Volume-weighted block grade against declustered composite grade in slices along an axis."""
    if not blocks or comps is None or comps.n == 0:
        return []
    from core.variography import cell_declustering_weights

    if axis == "depth":
        bv = np.array([b.depth_m if b.depth_m is not None else np.nan for b in blocks])
        cv = comps.depth
    else:
        bv = np.array([b.block_x if axis == "easting" else b.block_y for b in blocks])
        cv = comps.x if axis == "easting" else comps.y
    bg = np.array([b.grade_g_m3 for b in blocks])
    vol = np.array([b.volume_m3 for b in blocks])
    wts = cell_declustering_weights(comps.x, comps.y, width if axis != "depth" else 0.0)
    lo = float(np.nanmin(np.concatenate([bv, cv])))
    hi = float(np.nanmax(np.concatenate([bv, cv])))
    edges = np.arange(lo, hi + width, width) if hi > lo else np.array([lo, lo + width])
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        mb = (bv >= a) & (bv < b)
        mc = (cv >= a) & (cv < b)
        if not mb.any() and not mc.any():
            continue
        rows.append(dict(centre=float((a + b) / 2), block_grade=float((bg[mb] * vol[mb]).sum() / vol[mb].sum()) if mb.any() else None,
                         composite_grade=float((comps.grade[mc] * wts[mc]).sum() / wts[mc].sum()) if mc.any() else None,
                         n_blocks=int(mb.sum()), n_composites=int(mc.sum())))
    return rows


def swath_figure(rows_by_axis: dict):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    axes = [a for a in ("easting", "northing", "depth") if rows_by_axis.get(a)]
    fig = make_subplots(rows=1, cols=max(1, len(axes)), subplot_titles=[f"Swath by {a}" for a in axes],
                        specs=[[{"secondary_y": True}] * max(1, len(axes))])
    for i, a in enumerate(axes, 1):
        rows = rows_by_axis[a]
        x = [r["centre"] for r in rows]
        fig.add_trace(go.Scatter(x=x, y=[r["block_grade"] for r in rows], name="Blocks (kriged)", mode="lines+markers",
                                 line=dict(color="#257de0"), showlegend=i == 1), row=1, col=i, secondary_y=False)
        fig.add_trace(go.Scatter(x=x, y=[r["composite_grade"] for r in rows], name="Composites (declustered)",
                                 mode="lines+markers", line=dict(color="#f47230", dash="dot"), showlegend=i == 1),
                      row=1, col=i, secondary_y=False)
        # Sample support on its own axis, so the counts never squash the grade lines.
        fig.add_trace(go.Bar(x=x, y=[r["n_composites"] for r in rows], name="Composites per slice", opacity=0.18,
                             marker_color="#666", showlegend=i == 1), row=1, col=i, secondary_y=True)
        fig.update_yaxes(showgrid=False, rangemode="tozero", title="Composites" if i == len(axes) else None,
                         row=1, col=i, secondary_y=True)
        fig.update_yaxes(rangemode="tozero", row=1, col=i, secondary_y=False)
        fig.update_xaxes(title="Depth below surface (m)" if a == "depth" else f"{a.title()} (m)", row=1, col=i)
    fig.update_yaxes(title="Grade (g/m³)", row=1, col=1, secondary_y=False)
    fig.update_layout(height=380, legend=dict(orientation="h", y=-0.25), paper_bgcolor="#ffffff",
                      plot_bgcolor="#ffffff", margin=dict(l=60, r=20, t=50, b=70), barmode="overlay")
    return fig


# --------------------------------------------------------------------------------- static PNGs
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _grade_cmap():
    from matplotlib.colors import BoundaryNorm, ListedColormap
    b = list(DEFAULT_GRADE_BREAKS_G_M3) + [1e9]
    return ListedColormap(GRADE_CLASS_COLORS), BoundaryNorm(b, len(GRADE_CLASS_COLORS))


def plan_png(columns, value: str, path, collars=None, boundary=None, title: str | None = None):
    plt = _mpl()
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.collections import PatchCollection

    label, attr = PLAN_VALUES.get(value, PLAN_VALUES["accumulation"])
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=150)
    if columns:
        patches = [Rectangle((c.x - c.size_m / 2, c.y - c.size_m / 2), c.size_m, c.size_m) for c in columns]
        if value == "classification":
            pc = PatchCollection(patches, facecolor=[CLASS_COLORS[c.classification] for c in columns],
                                 edgecolor="none")
            ax.add_collection(pc)
            ax.legend(handles=[Patch(color=v, label=k) for k, v in CLASS_COLORS.items()], loc="upper left",
                      fontsize=7, framealpha=0.9)
        elif value == "grade":
            cmap, norm = _grade_cmap()
            pc = PatchCollection(patches, cmap=cmap, norm=norm, edgecolor="none")
            pc.set_array(np.array([c.diluted_grade_g_m3 for c in columns]))
            ax.add_collection(pc)
            ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(GRADE_CLASS_COLORS, grade_class_labels())],
                      loc="upper left", fontsize=7, framealpha=0.9, title="Diluted grade", title_fontsize=7)
        else:
            pc = PatchCollection(patches, cmap="viridis", edgecolor="none")
            vals = np.array([getattr(c, attr) if getattr(c, attr) is not None else np.nan for c in columns], float)
            pc.set_array(vals)
            ax.add_collection(pc)
            fig.colorbar(pc, ax=ax, shrink=0.8, label=label)
        xs = [c.x for c in columns]
        ys = [c.y for c in columns]
        s = columns[0].size_m
        ax.set_xlim(min(xs) - 2 * s, max(xs) + 2 * s)
        ax.set_ylim(min(ys) - 2 * s, max(ys) + 2 * s)
    for ring in boundary or []:
        ax.plot([p[0] for p in ring], [p[1] for p in ring], color="#d6006e", lw=1.5)
    if collars:
        ax.scatter([c[1] for c in collars], [c[2] for c in collars], s=10, facecolors="none", edgecolors="#111",
                   lw=0.7, zorder=5)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=7)
    ax.set_title(title or label, fontsize=10)
    ax.grid(color="#e7e7e7", lw=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def block3d_png(blocks, path, drillholes=None, exaggeration: float | None = None, title: str | None = None,
                max_blocks: int = 6000):
    """Isometric static view of the block model, coloured by grade class (report figure)."""
    plt = _mpl()
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(8, 6), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ve = exaggeration or auto_exaggeration(blocks)
    sel = blocks
    if len(sel) > max_blocks:
        sel = sorted(blocks, key=lambda b: -b.diluted_grade_g_m3)[:max_blocks]
    cmap, norm = _grade_cmap()
    faces, colors = [], []
    for b in sel:
        h = b.block_size_m / 2
        t = b.block_top_rl * ve
        bo = (b.block_top_rl - b.thickness_m) * ve
        x0, x1, y0, y1 = b.block_x - h, b.block_x + h, b.block_y - h, b.block_y + h
        c = cmap(norm(b.diluted_grade_g_m3))
        for f in ([(x0, y0, t), (x1, y0, t), (x1, y1, t), (x0, y1, t)],
                  [(x0, y0, bo), (x1, y0, bo), (x1, y0, t), (x0, y0, t)],
                  [(x1, y0, bo), (x1, y1, bo), (x1, y1, t), (x1, y0, t)]):
            faces.append(f)
            colors.append(c)
    if faces:
        pc = Poly3DCollection(faces, facecolors=colors, edgecolors=(0, 0, 0, 0.15), linewidths=0.2)
        ax.add_collection3d(pc)
        xs = [b.block_x for b in sel]
        ys = [b.block_y for b in sel]
        zs = [b.block_top_rl * ve for b in sel] + [(b.block_top_rl - b.thickness_m) * ve for b in sel]
        for d in drillholes or []:
            ax.plot([d.x, d.x], [d.y, d.y], [d.collar_rl * ve, d.eoh_rl * ve], color="#333", lw=0.8)
            zs += [d.collar_rl * ve, d.eoh_rl * ve]
        ax.set_xlim(min(xs), max(xs))
        ax.set_ylim(min(ys), max(ys))
        ax.set_zlim(min(zs), max(zs))
        try:
            ax.set_box_aspect((max(xs) - min(xs) or 1, max(ys) - min(ys) or 1,
                               max(1.0, (max(zs) - min(zs)))))
        except Exception:  # noqa: BLE001 -- older Matplotlib
            pass
        zt = ax.get_zticks()
        ax.set_zticks(zt)
        ax.set_zticklabels([f"{z / ve:.0f}" for z in zt], fontsize=6)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(GRADE_CLASS_COLORS, grade_class_labels())],
              loc="upper left", fontsize=6, title="Diluted grade", title_fontsize=6)
    ax.set_xlabel("Easting", fontsize=7)
    ax.set_ylabel("Northing", fontsize=7)
    ax.set_zlabel(f"RL (m, {ve:g}x)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.view_init(elev=28, azim=-55)
    ax.set_title(title or f"3D block model ({len(sel)} blocks, vertical exaggeration {ve:g}x)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def grade_tonnage_png(rows, path):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    c = [r["cutoff"] for r in rows]
    ax.plot(c, [r["tonnage_t"] for r in rows], color="#257de0", lw=2, label="Tonnage")
    ax.set_xlabel("Cut-off, diluted grade (g/m³)")
    ax.set_ylabel("Tonnage above cut-off (t)", color="#257de0")
    ax2 = ax.twinx()
    ax2.plot(c, [r["grade"] for r in rows], color="#f47230", lw=2, label="Grade")
    ax2.set_ylabel("Average grade above cut-off (g/m³)", color="#f47230")
    ax.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)
    ax.grid(color="#e7e7e7", lw=0.5)
    ax.set_title("Grade-tonnage curve", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def swath_png(rows_by_axis, path):
    plt = _mpl()
    axes = [a for a in ("easting", "northing", "depth") if rows_by_axis.get(a)]
    fig, axs = plt.subplots(1, max(1, len(axes)), figsize=(10, 3.3), dpi=150, squeeze=False)
    for ax, a in zip(axs[0], axes):
        rows = rows_by_axis[a]
        x = [r["centre"] for r in rows]
        ax.plot(x, [np.nan if r["block_grade"] is None else r["block_grade"] for r in rows], "o-", color="#257de0",
                ms=3, label="Blocks")
        ax.plot(x, [np.nan if r["composite_grade"] is None else r["composite_grade"] for r in rows], "s--",
                color="#f47230", ms=3, label="Composites (declustered)")
        ax.set_xlabel("Depth below surface (m)" if a == "depth" else f"{a.title()} (m)", fontsize=8)
        ax.set_title(f"Swath by {a}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.ticklabel_format(useOffset=False, style="plain", axis="x")
        ax.grid(color="#e7e7e7", lw=0.5)
    axs[0][0].set_ylabel("Grade (g/m³)", fontsize=8)
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def variogram_png(exp: dict, model, path):
    """Report panel: histogram, down-hole, variogram map, major, semi-major and minor with the model."""
    plt = _mpl()
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6), dpi=150)
    st = exp["stats"]
    ax = axs[0][0]
    if st.get("hist_counts"):
        e = st["hist_edges"]
        ax.bar(e[:-1], st["hist_counts"], width=np.diff(e), align="edge", color="#9dc8f7", edgecolor="#2370cd")
    sill = st.get("declustered_variance") if st.get("decluster_cell_m") else st.get("variance")
    ax.set_title(f"1. Composites: n={st.get('n')}, mean {st.get('mean', 0):.3f}, var {st.get('variance', 0):.4f}",
                 fontsize=8)
    ax.set_xlabel("Grade (g/m³)", fontsize=7)
    tot = model.total_sill

    def _panel(ax, pts, axis, title, hmax):
        if pts:
            ax.scatter([p["h"] for p in pts], [p["gamma"] for p in pts], s=[10 + 30 * p["pairs"] / max(q["pairs"] for q in pts) for p in pts],
                       color="#257de0", zorder=3, label="Experimental")
            for p in pts:
                ax.annotate(str(p["pairs"]), (p["h"], p["gamma"]), fontsize=5, color="#666", xytext=(2, 3),
                            textcoords="offset points")
        h = np.linspace(0, hmax, 80)
        ax.plot(h, model.gamma_along(h, axis), color="#f47230", lw=1.8, label="Model")
        if sill:
            ax.axhline(sill, color="#999", lw=0.8, ls="--", label="Variance")
        ax.set_title(title, fontsize=8)
        ax.set_ylim(bottom=0, top=max([tot * 1.25] + [p["gamma"] * 1.1 for p in pts or []]))
        ax.tick_params(labelsize=6)
        ax.grid(color="#e7e7e7", lw=0.5)

    st_main = model.main
    dh_max = max([p["h"] for p in exp.get("downhole") or []] + [st_main.minor * 1.3, 1.0])
    _panel(axs[0][1], exp.get("downhole"), "minor", f"2. Down-hole: nugget {model.nugget:.4f}", dh_max)
    vm = exp.get("map")
    ax = axs[0][2]
    if vm:
        g = np.array([[np.nan if v is None else v for v in row] for row in vm["gamma"]], float)
        im = ax.imshow(g, origin="lower", cmap="viridis",
                       extent=[vm["dx"][0], vm["dx"][-1], vm["dy"][0], vm["dy"][-1]])
        fig.colorbar(im, ax=ax, shrink=0.8)
        r = max(abs(vm["dx"][0]), 1)
        t = math.radians(model.azimuth)
        ax.plot([-r * math.sin(t), r * math.sin(t)], [-r * math.cos(t), r * math.cos(t)], color="w", lw=1.2)
    ax.set_title(f"3. Variogram map: major azimuth {model.azimuth:.0f}°", fontsize=8)
    ax.tick_params(labelsize=6)
    lag = exp.get("lag") or exp.get("settings", {}).get("lag") or 10
    hmax = max([p["h"] for p in (exp.get("major") or []) + (exp.get("semi") or [])] + [lag * 3])
    _panel(axs[1][0], exp.get("major"), "major",
           f"4. Major ({model.azimuth:.0f}°): range {st_main.major:.0f} m", max(hmax, st_main.major * 1.2))
    _panel(axs[1][1], exp.get("semi"), "semi",
           f"4. Semi-major ({(model.azimuth + 90) % 180:.0f}°): range {st_main.semi:.0f} m", max(hmax, st_main.semi * 1.2))
    _panel(axs[1][2], exp.get("downhole"), "minor", f"4. Minor (vertical): range {st_main.minor:.1f} m",
           max(dh_max, st_main.minor * 1.3))
    for ax in (axs[0][1], axs[1][0], axs[1][1], axs[1][2]):
        ax.set_xlabel("Separation (m)", fontsize=7)
        ax.set_ylabel("γ(h)", fontsize=7)
    axs[1][0].legend(fontsize=6)
    fig.suptitle(f"Variography: {', '.join(f'{s.type} sill {s.sill:.4f}' for s in model.structures)}; "
                 f"nugget {model.nugget:.4f}; total sill {tot:.4f} ({model.source})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
