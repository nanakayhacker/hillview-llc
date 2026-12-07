"""
Module 7 -- BI-style dashboard: donut/trend/spider/KPI/3D views over the
real pit log data, via Plotly (pure Python, no C extension -- unlike
Module 6's GIS stack, this runs on Android too; see docs/GIS_MAPPING.md
for the full cross-platform/Desktop-only split across both new
modules).

Not a literal Tableau/Power BI integration -- those are separate,
internet-connected, licensed products, fundamentally incompatible with
this app's offline-first, single-device design (the same reason the
GIS module's "live satellite" view needs its own honesty note in
docs/GIS_MAPPING.md). This delivers the same category of visual
reporting (donut/trend/radar/KPI/3D) as a self-contained, Plotly-
powered page bundled with `webapp/static/vendor/plotly.min.js` (fetched
once from the installed `plotly` package itself, not a CDN -- see that
file's own provenance comment), so it renders fully offline, including
on a phone with no signal.

Colour: the categorical palette and ink/grid roles below are the
validated defaults from the `dataviz` skill's own reference palette
(`references/palette.md`) -- fixed hue order, never cycled past 8
series; the sequential ramp is that same palette's single-hue blue
scale, light -> dark, for magnitude (grade intensity in the 3D view).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from core.computations import compute_interval
from db.repository import Repository

# Fixed order -- never cycled past 8, per the dataviz skill's own CVD-safety rule.
CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SEQUENTIAL_BLUE = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"
SURFACE = "#ffffff"

_LAYOUT_DEFAULTS = dict(
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
    font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", color=INK_PRIMARY),
    margin=dict(l=50, r=30, t=50, b=40),
)


def _project_pits(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """`pit_ids`, when given (e.g. from Feature 3's shape/grade filter in
    `core/filtering.py`), restricts the project's own pits to just that
    subset -- additive, `None` (the default) preserves today's unfiltered
    behaviour exactly, so every existing caller/test is untouched."""
    pits = [p for p in repo.list_pits() if p.project == project]
    if pit_ids is not None:
        allowed = set(pit_ids)
        pits = [p for p in pits if p.pit_id in allowed]
    return pits


def build_lithology_donut(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Identity/parts-of-whole: share of logged interval thickness by
    lithology for the project -- a donut, not a pie (the hole makes
    room for the project's own total metres logged as a centre label,
    the one number a reader wants first)."""
    import plotly.graph_objects as go

    counts: Counter[str] = Counter()
    for pit in _project_pits(repo, project, pit_ids):
        for interval in repo.get_intervals(pit.pit_id):
            counts[interval.lithology] += interval.to_m - interval.from_m

    labels = [k for k, _ in counts.most_common(8)]
    values = [counts[k] for k in labels]
    other = sum(v for k, v in counts.items() if k not in labels)
    if other > 0:
        labels.append("Other")
        values.append(other)

    fig = go.Figure(
        go.Pie(
            labels=labels, values=values, hole=0.55,
            marker=dict(colors=list(CATEGORICAL[: len(labels)]), line=dict(color=SURFACE, width=2)),
            textinfo="label+percent", textfont=dict(color=INK_PRIMARY),
            hovertemplate="%{label}: %{value:.1f} m logged (%{percent})<extra></extra>",
        )
    )
    total_m = sum(values)
    fig.add_annotation(text=f"<b>{total_m:,.0f} m</b><br>logged", showarrow=False, font=dict(size=16))
    fig.update_layout(title=f"{project} -- Lithology share of logged metres", **_LAYOUT_DEFAULTS)
    return fig


def build_grade_trend(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Magnitude-over-time: mean Pit Block Grade by ISO week for pits
    that have one -- a single-series line, one axis, no invented
    smoothing."""
    import plotly.graph_objects as go

    by_week: dict[tuple[int, int], list[float]] = defaultdict(list)
    for pit in _project_pits(repo, project, pit_ids):
        _, block_grade, _ = repo.get_pit_aggregates(pit.pit_id)
        if block_grade is not None:
            by_week[(pit.date.isocalendar()[0], pit.date.isocalendar()[1])].append(block_grade)

    weeks = sorted(by_week)
    x_labels = [f"{y}-W{w:02d}" for y, w in weeks]
    y_values = [sum(by_week[k]) / len(by_week[k]) for k in weeks]

    fig = go.Figure(
        go.Scatter(
            x=x_labels, y=y_values, mode="lines+markers",
            line=dict(color=CATEGORICAL[0], width=2), marker=dict(size=8, color=CATEGORICAL[0]),
            hovertemplate="%{x}: %{y:.3f} g/m³<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{project} -- Mean Pit Block Grade by week",
        xaxis=dict(title="Week", gridcolor=GRIDLINE, linecolor=BASELINE),
        yaxis=dict(title="g/m³", gridcolor=GRIDLINE, linecolor=BASELINE, rangemode="tozero"),
        **_LAYOUT_DEFAULTS,
    )
    return fig


@dataclass(frozen=True)
class TeamMetrics:
    logger: str
    pit_count: int
    fully_assayed_pct: float
    avg_grade_g_m3: float
    total_volume_m3: float


def _team_metrics(repo: Repository, project: str, pit_ids: list[str] | None = None) -> list[TeamMetrics]:
    from core.computations import is_fully_assayed

    by_logger: dict[str, list] = defaultdict(list)
    for pit in _project_pits(repo, project, pit_ids):
        by_logger[pit.logger].append(pit)

    out = []
    for logger, pits in by_logger.items():
        grades = []
        volumes = []
        fully = 0
        for pit in pits:
            intervals = repo.get_intervals(pit.pit_id)
            if is_fully_assayed(intervals):
                fully += 1
            _, block_grade, _ = repo.get_pit_aggregates(pit.pit_id)
            if block_grade is not None:
                grades.append(block_grade)
            for iv in intervals:
                vol = compute_interval(iv).box_volume_m3
                if vol is not None:
                    volumes.append(vol)
        out.append(
            TeamMetrics(
                logger=logger,
                pit_count=len(pits),
                fully_assayed_pct=100.0 * fully / len(pits) if pits else 0.0,
                avg_grade_g_m3=sum(grades) / len(grades) if grades else 0.0,
                total_volume_m3=sum(volumes),
            )
        )
    return sorted(out, key=lambda m: m.logger)


def build_team_spider(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Profile comparison: one closed radar trace per logger, each
    metric independently min-max normalised to 0-100 (so a pit count of
    40 and a grade of 0.09 share one radial scale) -- identity colour,
    fixed categorical order, never recoloured when the team roster
    filters change elsewhere on the page."""
    import plotly.graph_objects as go

    metrics = _team_metrics(repo, project, pit_ids)
    if not metrics:
        return go.Figure()

    axes = ["Pits logged", "% fully assayed", "Avg grade (g/m³)", "Volume washed (m³)"]
    raw = {
        "Pits logged": [m.pit_count for m in metrics],
        "% fully assayed": [m.fully_assayed_pct for m in metrics],
        "Avg grade (g/m³)": [m.avg_grade_g_m3 for m in metrics],
        "Volume washed (m³)": [m.total_volume_m3 for m in metrics],
    }

    def _norm(values: list[float]) -> list[float]:
        lo, hi = min(values), max(values)
        if hi == lo:
            return [50.0] * len(values)
        return [100 * (v - lo) / (hi - lo) for v in values]

    normed = {axis: _norm(raw[axis]) for axis in axes}

    fig = go.Figure()
    for i, m in enumerate(metrics):
        r = [normed[axis][i] for axis in axes]
        fig.add_trace(
            go.Scatterpolar(
                r=r + [r[0]], theta=axes + [axes[0]], name=m.logger, fill="toself",
                line=dict(color=CATEGORICAL[i % len(CATEGORICAL)]),
                hovertemplate="%{theta}: %{customdata}<extra>" + m.logger + "</extra>",
                customdata=[f"{v:.2f}" for v in [m.pit_count, m.fully_assayed_pct, m.avg_grade_g_m3, m.total_volume_m3]] * 2,
            )
        )
    layout = {**_LAYOUT_DEFAULTS, "margin": dict(l=110, r=30, t=50, b=40)}
    fig.update_layout(
        title=f"{project} -- Team profile (each axis independently normalised)",
        polar=dict(radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRIDLINE)),
        **layout,
    )
    return fig


def build_washing_kpi_bar(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Team KPI: total washed volume (sum of Box Volume, m³) per
    logger -- a single-series magnitude bar, sorted descending so the
    highest-output logger reads first."""
    import plotly.graph_objects as go

    metrics = sorted(_team_metrics(repo, project, pit_ids), key=lambda m: -m.total_volume_m3)
    fig = go.Figure(
        go.Bar(
            x=[m.logger for m in metrics], y=[m.total_volume_m3 for m in metrics],
            marker=dict(color=CATEGORICAL[0]),
            hovertemplate="%{x}: %{y:.2f} m³ washed<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{project} -- Team KPI: total volume washed (m³)",
        xaxis=dict(gridcolor=GRIDLINE, linecolor=BASELINE),
        yaxis=dict(title="m³", gridcolor=GRIDLINE, linecolor=BASELINE, rangemode="tozero"),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def build_zone_donut(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Identity/parts-of-whole, by ZONE rather than lithology --
    overburden vs ore vs saprock/saprolite share of logged metres,
    answering "how much of what we logged was actually ore-bearing"
    directly, which the lithology donut alone doesn't (a GRAVEL
    interval could be ORE or OVERBURDEN zone)."""
    import plotly.graph_objects as go

    counts: Counter[str] = Counter()
    for pit in _project_pits(repo, project, pit_ids):
        for interval in repo.get_intervals(pit.pit_id):
            counts[interval.zone] += interval.to_m - interval.from_m

    labels = [k for k, _ in counts.most_common(8)]
    values = [counts[k] for k in labels]
    other = sum(v for k, v in counts.items() if k not in labels)
    if other > 0:
        labels.append("Other")
        values.append(other)

    fig = go.Figure(
        go.Pie(
            labels=labels, values=values, hole=0.55,
            marker=dict(colors=list(CATEGORICAL[: len(labels)]), line=dict(color=SURFACE, width=2)),
            textinfo="label+percent", textfont=dict(color=INK_PRIMARY),
            hovertemplate="%{label}: %{value:.1f} m logged (%{percent})<extra></extra>",
        )
    )
    total_m = sum(values)
    fig.add_annotation(text=f"<b>{total_m:,.0f} m</b><br>logged", showarrow=False, font=dict(size=16))
    fig.update_layout(title=f"{project} -- Zone share of logged metres", **_LAYOUT_DEFAULTS)
    return fig


def build_recovery_significance_donut(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Identity/parts-of-whole over Module 1's own Recovery Remarks
    classification -- what share of logged, remarked intervals fall
    into each significance bucket (Nil, Traces, Recovered, etc). Each
    interval's own `recovery_remarks` IS already a canonical id of the
    shape `"{significance}|{size_classes}"` (`core.remarks_classifier.
    CanonicalRemark.canonical_id`, set once at capture/bulk-import
    time), so the significance half is read straight back off it
    rather than re-classifying raw text here. Intervals with no remark
    at all are excluded, not forced into "Nil" (a blank remark and an
    explicit "nil" observation are not the same claim)."""
    import plotly.graph_objects as go

    counts: Counter[str] = Counter()
    for pit in _project_pits(repo, project, pit_ids):
        for interval in repo.get_intervals(pit.pit_id):
            if interval.recovery_remarks:
                counts[interval.recovery_remarks.split("|")[0]] += 1

    labels = list(counts.keys())
    values = [counts[k] for k in labels]
    fig = go.Figure(
        go.Pie(
            labels=labels, values=values, hole=0.55,
            marker=dict(colors=list(CATEGORICAL[: len(labels)]), line=dict(color=SURFACE, width=2)),
            textinfo="label+percent", textfont=dict(color=INK_PRIMARY),
            hovertemplate="%{label}: %{value} interval(s) (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(text=f"<b>{sum(values)}</b><br>remarked", showarrow=False, font=dict(size=16))
    fig.update_layout(title=f"{project} -- Recovery significance share", **_LAYOUT_DEFAULTS)
    return fig


def build_grade_histogram(repo: Repository, project: str, n_bins: int = 10, pit_ids: list[str] | None = None):
    """Distribution, not just a mean: every Module-3 significant
    intercept's own volume-weighted average grade, binned -- a project
    whose grade trend line (`build_grade_trend`) looks flat can still
    hide a bimodal ore-vs-marginal split this histogram shows directly."""
    import plotly.graph_objects as go

    grades = [
        ic.average_grade_g_m3
        for pit in _project_pits(repo, project, pit_ids)
        for ic in repo.get_intercepts(pit.pit_id)
    ]
    fig = go.Figure(
        go.Histogram(
            x=grades, nbinsx=n_bins, marker=dict(color=CATEGORICAL[0], line=dict(color=SURFACE, width=1)),
            hovertemplate="%{x:.3f} g/m³: %{y} intercept(s)<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{project} -- Significant intercept grade distribution ({len(grades)} intercepts)",
        xaxis=dict(title="g/m³", gridcolor=GRIDLINE, linecolor=BASELINE),
        yaxis=dict(title="Intercepts", gridcolor=GRIDLINE, linecolor=BASELINE, rangemode="tozero"),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def build_pit_status_bar(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """A real-time snapshot, not a time series: how many of this
    project's own pits are open/complete/locked right now -- the one
    number a field supervisor wants at a glance that none of the other
    charts here show (they all look at logged DATA, not pit STATE)."""
    import plotly.graph_objects as go

    counts = Counter(p.status for p in _project_pits(repo, project, pit_ids))
    order = ["open", "complete", "locked"]
    labels = [s.capitalize() for s in order if counts.get(s, 0) > 0] or ["Open"]
    values = [counts.get(s, 0) for s in order if counts.get(s, 0) > 0] or [0]
    fig = go.Figure(
        go.Bar(
            x=labels, y=values, marker=dict(color=list(CATEGORICAL[: len(labels)])),
            hovertemplate="%{x}: %{y} pit(s)<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{project} -- Pit status snapshot",
        xaxis=dict(gridcolor=GRIDLINE, linecolor=BASELINE),
        yaxis=dict(title="Pits", gridcolor=GRIDLINE, linecolor=BASELINE, rangemode="tozero"),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def build_cumulative_pits_trend(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Complementary to `build_grade_trend`'s per-week view: a running
    TOTAL of pits logged over time, by week -- the project's own
    cumulative progress curve, the shape a field supervisor tracking
    campaign pace actually wants (a flattening curve means the
    campaign is slowing down, which a per-week bar chart alone doesn't
    read as clearly)."""
    import plotly.graph_objects as go

    by_week: Counter[tuple[int, int]] = Counter()
    for pit in _project_pits(repo, project, pit_ids):
        by_week[pit.date.isocalendar()[0], pit.date.isocalendar()[1]] += 1

    weeks = sorted(by_week)
    x_labels = [f"{y}-W{w:02d}" for y, w in weeks]
    running_total = 0
    y_values = []
    for k in weeks:
        running_total += by_week[k]
        y_values.append(running_total)

    fig = go.Figure(
        go.Scatter(
            x=x_labels, y=y_values, mode="lines+markers", fill="tozeroy",
            line=dict(color=CATEGORICAL[2], width=2), marker=dict(size=6, color=CATEGORICAL[2]),
            hovertemplate="%{x}: %{y} pits logged to date<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{project} -- Cumulative pits logged",
        xaxis=dict(title="Week", gridcolor=GRIDLINE, linecolor=BASELINE),
        yaxis=dict(title="Cumulative pits", gridcolor=GRIDLINE, linecolor=BASELINE, rangemode="tozero"),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def build_significant_intercepts_3d(repo: Repository, project: str, pit_ids: list[str] | None = None):
    """Geospatial magnitude in 3D: every significant intercept
    (Module 3's own output, never recomputed here) as a vertical
    segment at the pit's real Easting/Northing, from-depth to to-depth,
    coloured by its own volume-weighted average grade on the sequential
    blue ramp -- light = low grade, dark = high, never a rainbow."""
    import plotly.graph_objects as go

    xs, ys, zs_from, zs_to, grades, trace_pit_ids = [], [], [], [], [], []
    for pit in _project_pits(repo, project, pit_ids):
        for ic in repo.get_intercepts(pit.pit_id):
            xs.append(pit.easting)
            ys.append(pit.northing)
            zs_from.append(-ic.from_m)
            zs_to.append(-ic.to_m)
            grades.append(ic.average_grade_g_m3)
            trace_pit_ids.append(pit.pit_id)

    fig = go.Figure()
    if grades:
        lo, hi = min(grades), max(grades)
        for x, y, z0, z1, g, pid in zip(xs, ys, zs_from, zs_to, grades, trace_pit_ids):
            t = (g - lo) / (hi - lo) if hi > lo else 0.5
            idx = min(int(t * (len(SEQUENTIAL_BLUE) - 1)), len(SEQUENTIAL_BLUE) - 1)
            fig.add_trace(
                go.Scatter3d(
                    x=[x, x], y=[y, y], z=[z0, z1], mode="lines+markers",
                    line=dict(color=SEQUENTIAL_BLUE[idx], width=10),
                    marker=dict(size=3, color=SEQUENTIAL_BLUE[idx]),
                    name=pid, hovertemplate=f"{pid}: {g:.3f} g/m³<extra></extra>", showlegend=False,
                )
            )
    # A real alluvial intercept is a few metres deep; the survey grid it sits
    # in spans hundreds to thousands of metres -- true `aspectmode="data"`
    # flattens every intercept to an invisible dot. Vertical exaggeration (a
    # standard geological cross-section technique, not a distortion hidden
    # from the viewer) scales the Z axis alone so depth reads at all; the
    # axis title says so explicitly rather than silently rescaling.
    horizontal_span = max((max(xs) - min(xs)) if xs else 0, (max(ys) - min(ys)) if ys else 0, 1.0)
    depth_span = max((max(zs_from, default=0) - min(zs_to, default=0)), 1.0)
    exaggeration = max(1.0, (horizontal_span * 0.4) / depth_span)
    fig.update_layout(
        title=f"{project} -- Significant intersections, 3D",
        scene=dict(
            xaxis_title="Easting", yaxis_title="Northing",
            zaxis_title=f"Depth (m, negative down; {exaggeration:.0f}x vertical exaggeration)",
            aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.4),
            # Plotly's own auto camera can land nearly edge-on for this aspect
            # ratio; an explicit 3/4 oblique default gives a readable first
            # view (still fully interactive/rotatable once rendered).
            camera=dict(eye=dict(x=1.4, y=-1.4, z=0.9)),
        ),
        **_LAYOUT_DEFAULTS,
    )
    return fig


def build_secondary_analyte_correlation(
    repo: Repository, project: str, analyte: str, pit_ids: list[str] | None = None
):
    """Feature 12 -- a scatter of Au grade against one logged secondary
    analyte's own grade, one point per significant intercept that has
    BOTH values (an intercept with only one of the two contributes no
    point -- never a fabricated pairing). Inspired, in plain-English
    concept only, by GeoChem Explorer's own scatter-plot idea for
    comparing two analytes; built directly from this app's own
    `Repository.get_intercepts`/`get_secondary_intercepts` (Feature 1),
    not a new grade formula.

    An empty result (no project pit has logged this analyte yet, or
    none of its intercepts overlap with an Au-bearing one) renders a
    real, correctly-labelled empty chart -- never an error."""
    import plotly.graph_objects as go

    au_values: list[float] = []
    secondary_values: list[float] = []
    point_pit_ids: list[str] = []
    for pit in _project_pits(repo, project, pit_ids):
        intercepts = repo.get_intercepts(pit.pit_id)
        secondary_by_analyte = repo.get_secondary_intercepts(pit.pit_id)
        secondary_series = secondary_by_analyte.get(analyte)
        if not secondary_series:
            continue
        for ic, secondary_grade in zip(intercepts, secondary_series):
            if secondary_grade is None:
                continue
            au_values.append(ic.average_grade_g_m3)
            secondary_values.append(secondary_grade)
            point_pit_ids.append(pit.pit_id)

    fig = go.Figure()
    if au_values:
        fig.add_trace(go.Scatter(
            x=au_values, y=secondary_values, mode="markers",
            marker=dict(color=CATEGORICAL[0], size=9, line=dict(color=SURFACE, width=1)),
            text=point_pit_ids, hovertemplate="%{text}<br>Au %{x:.3f} g/m³<br>" + analyte + " %{y:.3f} g/m³<extra></extra>",
        ))
    fig.update_layout(
        title=f"{project} -- Au vs {analyte} (per significant intercept)",
        xaxis=dict(title="Au grade (g/m³)", gridcolor=GRIDLINE, zerolinecolor=BASELINE),
        yaxis=dict(title=f"{analyte} grade (g/m³)", gridcolor=GRIDLINE, zerolinecolor=BASELINE),
        showlegend=False,
        **_LAYOUT_DEFAULTS,
    )
    if not au_values:
        fig.update_layout(title=f"{project} -- Au vs {analyte}: no intercept has both grades logged yet")
    return fig


def render_dashboard_fragments(repo: Repository, project: str, pit_ids: list[str] | None = None) -> list[str]:
    """One HTML fragment per figure (`<div>` + its own inline script),
    `include_plotlyjs=False` on every one -- the page embedding these
    loads `/static/vendor/plotly.min.js` exactly once (see
    `webapp/templates/dashboard.html`), not re-inlined per chart. That
    vendor file is itself a local copy of the same JS (fetched once
    from the installed `plotly` package, not a CDN), so the whole page
    renders fully offline. `pit_ids`, when given, narrows every one of
    these ten charts to the same subset (Feature 3's shape/grade
    filter) -- `None` (the default) renders the whole project exactly
    as before this parameter existed."""
    import plotly.io as pio

    figures = [
        build_lithology_donut(repo, project, pit_ids),
        build_zone_donut(repo, project, pit_ids),
        build_recovery_significance_donut(repo, project, pit_ids),
        build_grade_trend(repo, project, pit_ids),
        build_cumulative_pits_trend(repo, project, pit_ids),
        build_grade_histogram(repo, project, pit_ids=pit_ids),
        build_pit_status_bar(repo, project, pit_ids),
        build_team_spider(repo, project, pit_ids),
        build_washing_kpi_bar(repo, project, pit_ids),
        build_significant_intercepts_3d(repo, project, pit_ids),
    ]
    # Feature 12: one Au-vs-secondary-analyte correlation chart per
    # analyte this project has actually logged -- never one for an
    # analyte nobody has used, and never a selector UI to pick just one.
    figures += [
        build_secondary_analyte_correlation(repo, project, analyte, pit_ids)
        for analyte in repo.list_project_analytes(project)
    ]
    from core.insights import polish

    config = {"displaylogo": False, "responsive": True, "toImageButtonOptions": {"format": "png", "scale": 2}}
    return [
        pio.to_html(polish(fig, project), include_plotlyjs=False, full_html=False, div_id=f"chart-{i}",
                    config=config)
        for i, fig in enumerate(figures)
    ]
