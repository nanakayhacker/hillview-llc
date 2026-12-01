"""
Module 7 continued -- time-sliced analytics: daily, weekly, monthly,
quarterly and yearly aggregation, period-over-period comparison (this
period vs the previous one of the same granularity -- which is also
exactly "current month comparison" when `granularity="month"`), and a
pivot-table-style cross-tab (period x logger), mirroring Excel's own
PivotTable + time-slicer behaviour. Runs for as long as a project has
pits -- nothing here excludes a project once it's marked complete,
since the user's own instruction is that this keeps running "until the
project is earmarked as completed," and there is no separate "stop"
switch to build: a completed project simply gets no new pits, so its
own comparisons stop changing on their own.

Deliberately plain Python (dict/Counter), not pandas, even though
`pivot table` suggests it: pandas is not pure Python (it wraps
Cython/C-extension modules, same category of native-build risk as
Module 6's geopandas/rasterio stack), and Module 7's whole design
point, established when it was first built, is staying cross-platform
with zero native-build risk by using only pure-Python libraries
(Plotly). Introducing pandas here, unverified on Android, would quietly
undermine that. A plain dict-of-dicts cross-tab produces the identical
reader-facing result (period rows x logger columns, summed) with no
new dependency and no new platform-verification gap.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from core.computations import compute_interval, is_fully_assayed
from db.repository import Repository

Granularity = Literal["day", "week", "month", "quarter", "year"]
GRANULARITIES: tuple[Granularity, ...] = ("day", "week", "month", "quarter", "year")
GRANULARITY_LABELS: dict[Granularity, str] = {
    "day": "Daily", "week": "Weekly", "month": "Monthly", "quarter": "Quarterly", "year": "Yearly",
}

METRICS = ("pits_logged", "pct_fully_assayed", "avg_grade_g_m3", "washed_volume_m3")
METRIC_LABELS: dict[str, str] = {
    "pits_logged": "Pits logged",
    "pct_fully_assayed": "% fully assayed",
    "avg_grade_g_m3": "Avg grade (g/m³)",
    "washed_volume_m3": "Volume washed (m³)",
}


def period_key(date, granularity: Granularity) -> str:
    """A string label that also sorts chronologically as a plain string
    -- every component is zero-padded, so `sorted()` on the labels
    alone is correct with no separate date-parsing step needed anywhere
    downstream (webapp templates included)."""
    if granularity == "day":
        return date.isoformat()
    if granularity == "week":
        y, w, _ = date.isocalendar()
        return f"{y}-W{w:02d}"
    if granularity == "month":
        return f"{date.year}-{date.month:02d}"
    if granularity == "quarter":
        q = (date.month - 1) // 3 + 1
        return f"{date.year}-Q{q}"
    if granularity == "year":
        return str(date.year)
    raise ValueError(f"unknown granularity {granularity!r}")


@dataclass(frozen=True)
class PeriodMetrics:
    period: str
    pits_logged: int
    pct_fully_assayed: float
    avg_grade_g_m3: float
    washed_volume_m3: float


def _project_pits(repo: Repository, project: str):
    return [p for p in repo.list_pits() if p.project == project]


def aggregate_by_period(repo: Repository, project: str, granularity: Granularity) -> list[PeriodMetrics]:
    """One row per period that has at least one logged pit, in
    chronological order. Every number here is recomputed from the
    current state of the database on every call -- there is no cached
    "last generated" report to go stale, the same reactive rule the
    rest of this app already follows."""
    buckets: dict[str, list] = defaultdict(list)
    for pit in _project_pits(repo, project):
        buckets[period_key(pit.date, granularity)].append(pit)

    rows: list[PeriodMetrics] = []
    for period in sorted(buckets):
        bucket_pits = buckets[period]
        grades: list[float] = []
        volumes: list[float] = []
        fully = 0
        for pit in bucket_pits:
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
        rows.append(
            PeriodMetrics(
                period=period,
                pits_logged=len(bucket_pits),
                pct_fully_assayed=100.0 * fully / len(bucket_pits) if bucket_pits else 0.0,
                avg_grade_g_m3=sum(grades) / len(grades) if grades else 0.0,
                washed_volume_m3=sum(volumes),
            )
        )
    return rows


@dataclass(frozen=True)
class PeriodComparison:
    metric: str
    current_period: str
    current_value: float
    previous_period: str | None
    previous_value: float | None
    pct_change: float | None  # None if there's no previous period, or its value was 0


def compare_consecutive_periods(rows: list[PeriodMetrics]) -> list[PeriodComparison]:
    """Every period compared against the one immediately before it, for
    every metric -- this one function IS "weekly comparison", "month by
    month comparison", "quarter by quarter comparison" and "yearly by
    yearly comparison" all at once: the only thing that changes between
    those is which `granularity` `aggregate_by_period` was called with.
    `current_period_comparison` below picks out just the most recent
    row's own comparisons -- "current month comparison" when the rows
    came from `granularity="month"`."""
    out: list[PeriodComparison] = []
    for i, row in enumerate(rows):
        prev = rows[i - 1] if i > 0 else None
        for metric in METRICS:
            current_value = getattr(row, metric)
            previous_value = getattr(prev, metric) if prev is not None else None
            pct_change = (
                100.0 * (current_value - previous_value) / previous_value
                if previous_value else None
            )
            out.append(
                PeriodComparison(
                    metric=metric, current_period=row.period, current_value=current_value,
                    previous_period=prev.period if prev is not None else None,
                    previous_value=previous_value, pct_change=pct_change,
                )
            )
    return out


def current_period_comparison(rows: list[PeriodMetrics]) -> list[PeriodComparison]:
    """Just the most recent period's own comparisons against the one
    before it -- e.g. "current month comparison" when `rows` came from
    `granularity="month"`."""
    comparisons = compare_consecutive_periods(rows)
    if not rows:
        return []
    last_period = rows[-1].period
    return [c for c in comparisons if c.current_period == last_period]


def build_pivot_table(
    repo: Repository, project: str, granularity: Granularity, value: str = "pits_logged"
) -> tuple[list[str], list[str], dict[str, dict[str, float]]]:
    """A period (rows) x logger (columns) cross-tab, summed -- the same
    reader-facing result as an Excel PivotTable with Period on rows,
    Logger on columns, and `value` as the data field, sliced by
    `granularity` exactly as Excel's own time-grouping slicer would.
    Returns (sorted period labels, sorted logger names, {period:
    {logger: value}}) -- plain data, rendered as an HTML table by the
    caller, not a pandas DataFrame (see this module's own docstring on
    why)."""
    if value not in ("pits_logged", "washed_volume_m3"):
        raise ValueError(f"unsupported pivot value {value!r}")

    table: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    loggers: set[str] = set()
    periods: set[str] = set()
    for pit in _project_pits(repo, project):
        period = period_key(pit.date, granularity)
        periods.add(period)
        loggers.add(pit.logger)
        if value == "pits_logged":
            table[period][pit.logger] += 1
        else:
            for iv in repo.get_intervals(pit.pit_id):
                vol = compute_interval(iv).box_volume_m3
                if vol is not None:
                    table[period][pit.logger] += vol
    return sorted(periods), sorted(loggers), {p: dict(row) for p, row in table.items()}
