"""Headline KPIs and the grade/spatial charts on the Insights -> Analytics page.

`analytics_kpis` gives the numbers a geologist or supervisor wants first (progress, metres, grade, hit rate,
logging rate); the `build_*` charts add what the original ten charts did not show: where the grade is (a plan
map), which pits carry it, how grade varies with lithology and depth, and who is logging what each week.
`polish` gives every Analytics chart the same compact, readable layout.

Cross-platform like core/dashboard.py: only plotly, imported inside the functions.
"""
from __future__ import annotations

import datetime as dt
import statistics
from collections import Counter, defaultdict

from core.computations import compute_interval
from core.dashboard import (
    BASELINE,
    CATEGORICAL,
    GRIDLINE,
    INK_SECONDARY,
    _LAYOUT_DEFAULTS,
    _project_pits,
    _team_metrics,
)
from core.mapping import DEFAULT_GRADE_BREAKS_G_M3, classify_grades
from db.repository import Repository

CUTOFF_G_M3 = DEFAULT_GRADE_BREAKS_G_M3[1]
GRADE_SCALE = [[0.0, "#fff7bc"], [0.25, "#fec44f"], [0.5, "#fe9929"], [0.75, "#d95f0e"], [1.0, "#7f2704"]]
ZONE_COLORS = {"ORE": "#d4a017", "OVERBURDEN": "#8d6e63", "SAPROCK": "#26a69a", "BEDROCK": "#546e7a"}


def _intervals(repo: Repository, pits):
    for pit in pits:
        for iv in repo.get_intervals(pit.pit_id):
            yield pit, iv, compute_interval(iv)


def analytics_kpis(repo: Repository, project: str, pit_ids: list[str] | None = None,
                   today: dt.date | None = None) -> dict:
    pits = _project_pits(repo, project, pit_ids)
    today = today or dt.date.today()
    status = Counter(p.status for p in pits)
    metres = ore_m = 0.0
    n_int = n_sig = 0
    for _pit, iv, c in _intervals(repo, pits):
        L = max(0.0, iv.to_m - iv.from_m)
        metres += L
        n_int += 1
        if (iv.zone or "").upper() == "ORE":
            ore_m += L
        if c.section_grade_adj_g_m3 is not None and c.section_grade_adj_g_m3 >= CUTOFF_G_M3:
            n_sig += 1
    grades = []
    for p in pits:
        _, g, _ = repo.get_pit_aggregates(p.pit_id)
        if g is not None:
            grades.append((g, p.pit_id))
    gv = [g for g, _ in grades]
    best = max(grades) if grades else None
    dates = sorted(p.date for p in pits if p.date)
    recent = [d for d in dates if (today - d).days < 28]
    volume = sum(t.total_volume_m3 for t in _team_metrics(repo, project, pit_ids))
    return {
        "pits": len(pits),
        "complete": status.get("complete", 0) + status.get("locked", 0),
        "complete_pct": round(100 * (status.get("complete", 0) + status.get("locked", 0)) / len(pits), 1) if pits else None,
        "open": status.get("open", 0),
        "metres": round(metres, 1), "intervals": n_int,
        "ore_m": round(ore_m, 1), "ore_pct": round(100 * ore_m / metres, 1) if metres else None,
        "volume_m3": round(volume, 2),
        "mean_grade": round(statistics.fmean(gv), 3) if gv else None,
        "median_grade": round(statistics.median(gv), 3) if gv else None,
        "best_grade": round(best[0], 3) if best else None, "best_pit": best[1] if best else None,
        "graded_pits": len(gv),
        "hit_rate_pct": round(100 * sum(1 for g in gv if g >= CUTOFF_G_M3) / len(gv), 1) if gv else None,
        "significant_intervals": n_sig, "cutoff": CUTOFF_G_M3,
        "pits_per_week": round(len(recent) / 4.0, 1) if dates else None,
        "first_date": dates[0].isoformat() if dates else None, "last_date": dates[-1].isoformat() if dates else None,
        "days_since_last": (today - dates[-1]).days if dates else None,
        "loggers": len({p.logger for p in pits if p.logger}),
    }


def _no_data(fig, message="No data for this selection yet"):
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, color=INK_SECONDARY),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def build_pit_grade_plan(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Where the grade is: every pit at its collar, coloured by Pit Block Grade and sized by ore thickness."""
    import plotly.graph_objects as go

    xs, ys, gs, sizes, text = [], [], [], [], []
    ungraded_x, ungraded_y, ungraded_t = [], [], []
    for p in _project_pits(repo, project, pit_ids):
        _, g, _ = repo.get_pit_aggregates(p.pit_id)
        ore = sum(iv.to_m - iv.from_m for iv in repo.get_intervals(p.pit_id) if (iv.zone or "").upper() == "ORE")
        label = f"<b>{p.pit_id}</b><br>Ore thickness {ore:.1f} m<br>Logged {p.date}<br>{p.logger}"
        if g is None:
            ungraded_x.append(p.easting)
            ungraded_y.append(p.northing)
            ungraded_t.append(label + "<br>Grade: not yet available")
            continue
        xs.append(p.easting)
        ys.append(p.northing)
        gs.append(g)
        sizes.append(8 + 6 * min(ore, 4.0))
        text.append(label + f"<br>Grade: {g:.3f} g/m³")
    fig = go.Figure()
    if ungraded_x:
        fig.add_trace(go.Scatter(x=ungraded_x, y=ungraded_y, mode="markers", name="No grade yet", text=ungraded_t,
                                 hovertemplate="%{text}<extra></extra>",
                                 marker=dict(color="#d0d0d0", size=8, line=dict(color="#888", width=1))))
    if xs:
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name="Pit Block Grade", text=text, hovertemplate="%{text}<extra></extra>",
            marker=dict(color=gs, colorscale=GRADE_SCALE, cmin=0, cmax=max(max(gs), CUTOFF_G_M3 * 2), size=sizes,
                        line=dict(color="#333", width=0.8), colorbar=dict(title=dict(text="g/m³"), thickness=12)),
        ))
    fig.update_layout(
        title=f"{project} -- Pit grade plan (size = ore thickness)", showlegend=bool(ungraded_x),
        xaxis=dict(title="Easting (m)", gridcolor=GRIDLINE, tickformat="d", constrain="domain"),
        yaxis=dict(title="Northing (m)", gridcolor=GRIDLINE, tickformat="d", scaleanchor="x", scaleratio=1),
        **_LAYOUT_DEFAULTS,
    )
    return fig if (xs or ungraded_x) else _no_data(fig, "No pits with coordinates yet")


def build_top_pits_bar(repo: Repository, project: str, pit_ids: list[str] | None = None, top: int = 15):
    import plotly.graph_objects as go

    rows = []
    for p in _project_pits(repo, project, pit_ids):
        _, g, _ = repo.get_pit_aggregates(p.pit_id)
        if g is not None:
            rows.append((g, p.pit_id))
    rows = sorted(rows, reverse=True)[:top][::-1]
    fig = go.Figure()
    if rows:
        cls_idx, classes = classify_grades([r[0] for r in rows], DEFAULT_GRADE_BREAKS_G_M3)
        fig.add_trace(go.Bar(
            x=[r[0] for r in rows], y=[r[1] for r in rows], orientation="h",
            marker=dict(color=[classes[i].color for i in cls_idx], line=dict(color="#333", width=0.5)),
            text=[f"{r[0]:.3f}" for r in rows], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:.3f} g/m³<extra></extra>",
        ))
        fig.add_vline(x=CUTOFF_G_M3, line=dict(color="#c0392b", dash="dash", width=1.2),
                      annotation_text=f"cut-off {CUTOFF_G_M3:g}", annotation_position="top")
    fig.update_layout(
        title=f"{project} -- Top {len(rows)} pits by Pit Block Grade",
        xaxis=dict(title="g/m³", gridcolor=GRIDLINE, linecolor=BASELINE, rangemode="tozero"),
        yaxis=dict(type="category", automargin=True), showlegend=False, **_LAYOUT_DEFAULTS,
    )
    return fig if rows else _no_data(fig, "No pit has a block grade yet")


def build_grade_by_lithology(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Distribution of assayed interval grade per lithology -- which host carries the gold."""
    import plotly.graph_objects as go

    by_lith: dict[str, list[float]] = defaultdict(list)
    for _pit, iv, c in _intervals(repo, _project_pits(repo, project, pit_ids)):
        if c.section_grade_adj_g_m3 is not None:
            by_lith[iv.lithology].append(c.section_grade_adj_g_m3)
    order = sorted(by_lith, key=lambda k: -statistics.fmean(by_lith[k]))[:8]
    fig = go.Figure()
    for i, lith in enumerate(order):
        fig.add_trace(go.Box(
            y=by_lith[lith], name=f"{lith} ({len(by_lith[lith])})", boxmean=True, boxpoints="all", jitter=0.35,
            pointpos=0, marker=dict(color=CATEGORICAL[i % len(CATEGORICAL)], size=4, opacity=0.6),
            line=dict(color=CATEGORICAL[i % len(CATEGORICAL)]),
            hovertemplate=f"{lith}: %{{y:.3f}} g/m³<extra></extra>",
        ))
    if order:
        fig.add_hline(y=CUTOFF_G_M3, line=dict(color="#c0392b", dash="dash", width=1),
                      annotation_text=f"cut-off {CUTOFF_G_M3:g}", annotation_position="top right")
    fig.update_layout(
        title=f"{project} -- Interval grade by lithology (mean dashed)", showlegend=False,
        yaxis=dict(title="g/m³", gridcolor=GRIDLINE, linecolor=BASELINE, rangemode="tozero"),
        **_LAYOUT_DEFAULTS,
    )
    return fig if order else _no_data(fig, "No assayed intervals yet")


def build_grade_depth_profile(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Interval grade against depth below collar, coloured by zone, with the mean per 0.5 m depth band."""
    import plotly.graph_objects as go

    pts = defaultdict(lambda: ([], [], []))
    bands: dict[float, list[float]] = defaultdict(list)
    for pit, iv, c in _intervals(repo, _project_pits(repo, project, pit_ids)):
        g = c.section_grade_adj_g_m3
        if g is None:
            continue
        mid = (iv.from_m + iv.to_m) / 2
        zone = (iv.zone or "UNKNOWN").upper()
        xs, ys, tx = pts[zone]
        xs.append(g)
        ys.append(mid)
        tx.append(f"<b>{pit.pit_id}</b> {iv.from_m:g}-{iv.to_m:g} m<br>{iv.lithology}, {zone}<br>{g:.3f} g/m³")
        bands[round(mid * 2) / 2].append(g)
    fig = go.Figure()
    extra = iter(CATEGORICAL)
    for zone, (xs, ys, tx) in sorted(pts.items()):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=zone, text=tx, hovertemplate="%{text}<extra></extra>",
                                 marker=dict(color=ZONE_COLORS.get(zone) or next(extra, CATEGORICAL[-1]), size=7,
                                             opacity=0.75, line=dict(color="#333", width=0.4))))
    if bands:
        d = sorted(bands)
        fig.add_trace(go.Scatter(x=[statistics.fmean(bands[k]) for k in d], y=d, mode="lines+markers",
                                 name="Mean per 0.5 m", line=dict(color="#111", width=2),
                                 hovertemplate="%{y:g} m: mean %{x:.3f} g/m³<extra></extra>"))
        fig.add_vline(x=CUTOFF_G_M3, line=dict(color="#c0392b", dash="dash", width=1))
    fig.update_layout(
        title=f"{project} -- Grade vs depth below collar",
        xaxis=dict(title="Interval grade (g/m³)", gridcolor=GRIDLINE, rangemode="tozero"),
        yaxis=dict(title="Depth (m)", gridcolor=GRIDLINE, autorange="reversed"),
        **_LAYOUT_DEFAULTS,
    )
    return fig if bands else _no_data(fig, "No assayed intervals yet")


def build_weekly_logging_by_logger(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Pits logged per ISO week, stacked by logger -- the team's real field rate."""
    import plotly.graph_objects as go

    counts: dict[str, Counter] = defaultdict(Counter)
    weeks = set()
    for p in _project_pits(repo, project, pit_ids):
        if not p.date:
            continue
        y, w, _ = p.date.isocalendar()
        key = f"{y}-W{w:02d}"
        weeks.add(key)
        counts[p.logger or "Unknown"][key] += 1
    weeks = sorted(weeks)
    fig = go.Figure()
    for i, (logger, c) in enumerate(sorted(counts.items(), key=lambda kv: -sum(kv[1].values()))):
        fig.add_trace(go.Bar(x=weeks, y=[c.get(w, 0) for w in weeks], name=logger,
                             marker=dict(color=CATEGORICAL[i % len(CATEGORICAL)]),
                             hovertemplate=f"{logger}<br>%{{x}}: %{{y}} pit(s)<extra></extra>"))
    fig.update_layout(
        title=f"{project} -- Pits logged per week, by logger", barmode="stack",
        xaxis=dict(title="Week", type="category"), yaxis=dict(title="Pits", gridcolor=GRIDLINE, rangemode="tozero"),
        **_LAYOUT_DEFAULTS,
    )
    return fig if weeks else _no_data(fig, "No dated pits yet")


def polish(fig, project: str):
    """Same compact look for every Analytics chart: the project is already in the page header, so titles drop it
    (no more clipped titles), legends sit under donuts, and an empty chart says so instead of drawing nothing."""
    title = fig.layout.title.text or ""
    if title.startswith(f"{project} -- "):
        title = title[len(project) + 4:]
    is_pie = any(t.type == "pie" for t in fig.data)
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=15)),
        height=420, margin=dict(l=60, r=20, t=55, b=50),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    if is_pie:
        fig.update_layout(legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
        pie = next(t for t in fig.data if t.type == "pie")
        if not pie.values or sum(v for v in pie.values if v) == 0:
            fig.layout.annotations = ()
            _no_data(fig, "Nothing logged for this chart yet")
    elif not fig.data and not fig.layout.annotations:
        _no_data(fig)
    return fig


def render_insight_fragments(repo: Repository, project: str, pit_ids: list[str] | None = None) -> list[str]:
    import plotly.io as pio

    figures = [
        build_pit_grade_plan(repo, project, pit_ids),
        build_top_pits_bar(repo, project, pit_ids),
        build_grade_by_lithology(repo, project, pit_ids),
        build_grade_depth_profile(repo, project, pit_ids),
        build_weekly_logging_by_logger(repo, project, pit_ids),
    ]
    config = {"displaylogo": False, "responsive": True,
              "toImageButtonOptions": {"format": "png", "scale": 2}}
    return [pio.to_html(polish(fig, project), include_plotlyjs=False, full_html=False, div_id=f"insight-{i}",
                        config=config)
            for i, fig in enumerate(figures)]
