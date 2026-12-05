"""
Feature 10 -- side-by-side pit comparison. Inspired (in plain-English
concept only -- "pick two or more holes and see their own interval
logs/grades side by side on a shared depth scale") by how GeoChem
Explorer's user guide describes its own "Hole Comparison" modal;
nothing here ports its code or UI, and the comparison itself is built
from this app's own existing per-interval computation
(`core.computations.compute_interval`), not a new grade formula.

A Plotly figure with one grade-vs-depth column per pit, all sharing
one inverted depth axis (shallow at the top, the way a geologist
already reads a log), lets several pits be read at a glance. The
detail table a caller renders alongside it (see
`webapp/templates/pit_compare.html`) is the full-precision version of
the same comparison -- every logged value, not just the chart's own
rounded bars.

`build_pit_comparison` itself needs no plotting library -- only
`build_pit_comparison_figure` lazily imports `plotly`, matching the
same lazy-import convention every other Plotly-producing function in
this app already follows (see core/geomodel_3d.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from core.computations import compute_interval
from core.models import PitHeader
from db.repository import Repository


@dataclass(frozen=True)
class PitComparisonRow:
    seq: int
    from_m: float
    to_m: float
    lithology: str
    zone: str
    headpan_count: int | None
    au_weight_g: float | None
    washed_sect_grade_g_m3: float | None


@dataclass(frozen=True)
class PitComparisonColumn:
    pit: PitHeader
    rows: list[PitComparisonRow] = field(default_factory=list)


def build_pit_comparison(repo: Repository, pit_ids: list[str]) -> list[PitComparisonColumn]:
    """One column per pit ID that actually exists, in the order given
    -- an unknown pit ID is silently skipped rather than raising, since
    the picker UI only ever offers real pit IDs and a stale/typo'd one
    in a hand-edited URL is better shown as "not found in what's
    rendered" than a 500."""
    columns: list[PitComparisonColumn] = []
    for pit_id in pit_ids:
        pit = repo.get_pit(pit_id)
        if pit is None:
            continue
        intervals = sorted(repo.get_intervals(pit_id), key=lambda iv: iv.seq)
        rows = [
            PitComparisonRow(
                seq=iv.seq, from_m=iv.from_m, to_m=iv.to_m, lithology=iv.lithology, zone=iv.zone,
                headpan_count=iv.headpan_count, au_weight_g=iv.au_weight_g,
                washed_sect_grade_g_m3=compute_interval(iv).washed_sect_grade_g_m3,
            )
            for iv in intervals
        ]
        columns.append(PitComparisonColumn(pit=pit, rows=rows))
    return columns


def build_pit_comparison_figure(columns: list[PitComparisonColumn]):
    """An empty `columns` list (nothing to compare, or no pit ID in the
    request matched a real pit) renders a real, empty, correctly-
    labelled scene -- never an error, same "honest empty state"
    convention `core.geomodel_3d.build_block_model_figure` already
    holds itself to."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if not columns:
        fig = go.Figure()
        fig.update_layout(title="No pits selected yet -- pick two or more to compare.")
        return fig

    fig = make_subplots(
        rows=1, cols=len(columns), shared_yaxes=True,
        subplot_titles=[c.pit.pit_id for c in columns],
        horizontal_spacing=0.06 if len(columns) > 1 else 0.0,
    )
    for i, col in enumerate(columns, start=1):
        rows_with_grade = [r for r in col.rows if r.washed_sect_grade_g_m3 is not None]
        depths = [(r.from_m + r.to_m) / 2 for r in rows_with_grade]
        grades = [r.washed_sect_grade_g_m3 for r in rows_with_grade]
        fig.add_trace(
            go.Bar(x=grades, y=depths, orientation="h", name=col.pit.pit_id, showlegend=False,
                   marker=dict(color="#b8860b"), width=[r.to_m - r.from_m for r in rows_with_grade]),
            row=1, col=i,
        )
        fig.update_xaxes(title_text="Grade (g/m³)", row=1, col=i)

    fig.update_yaxes(autorange="reversed", title_text="Depth (m)", row=1, col=1)
    fig.update_layout(margin=dict(l=50, r=20, t=40, b=40), bargap=0)
    return fig
