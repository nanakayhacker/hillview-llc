# Company/tenement management, time-sliced analytics, 3D drillhole, geological repository, and free-text ingestion

A single, large follow-on phase to Modules 1-7 (capture through the GIS/
BI dashboard), covering a long list of distinct requests in one pass.
Each section below says plainly what was built, what it's verified
against, and -- where relevant -- what was deliberately NOT built and
why, rather than overclaiming.

**Design constraint that shaped every decision below**: this app is
offline-first, built to run with zero connectivity on a geologist's own
laptop or phone in the field. Nowhere in this phase does anything make a
live network/LLM call at runtime. Every "agent" mentioned in the
original request is implemented as a deterministic algorithm -- fixed
regexes, keyword tables, geometric formulas -- the same sense Module 2's
Recovery Remarks classifier already used the word, not a cloud model
call. A cloud dependency here would break the one property this whole
system exists to have.

## Notation fix: g/m³, not g/m3

Every user-facing instance of "g/m3" (templates, generated Excel headers,
docs, chart labels) now reads "g/m³" throughout. Internal Python
identifiers (`average_grade_g_m3`, etc.) are unchanged -- `³` isn't a
legal identifier character, and nothing user-facing reads those names
directly.

## Significant intersection algorithm: horizon-count bridging

`core/intercepts.py`'s bridging rule changed from a thickness threshold
(0.5 m) to a horizon-COUNT rule: up to two consecutive sub-cutoff
intervals may be bridged (excluded from the window's own weight, not
merely tolerated inside it), however thick or thin each one is -- the
user's own explicit heuristic. The pre-existing zone-boundary rule (a
window never crosses from one zone into another) already satisfies the
separate instruction that non-mineralized OVERBURDEN must never enter a
different zone's weight: an OVERBURDEN interval below cutoff can never
be bridged into, or seed, an ORE/CLAY/SAPROLITE/SAPROCK window. Verified
with new tests for the 1-horizon, 2-horizon and (failing) 3-horizon
cases, plus a dedicated overburden-exclusion test, alongside the
existing real-PRN001/PRN002 golden tests (unaffected by the change,
since their own stopping point was always the zone boundary, not the
old thickness threshold).

## Company / country / tenement project module

`core/project_setup.py` + schema additions (`companies` table;
`projects.company`/`country`/`tenement_stage` columns, with a migration
guard in `Repository.__init__` so an already-existing database on a
geologist's machine gets the new columns added, not silently missing
them).

- A project (tenement) is tokenized into a short code suggested from its
  own name (`suggest_project_code`) but always typed/edited/confirmed by
  the user (`validate_project_code`) before saving -- it is the existing
  `pit_prefix` field, not a new, separate code column, since that's
  exactly the role it already played.
- Every project is confined to exactly one country (`validate_country`,
  `normalize_country` so case variants group together); a company can
  hold several projects in the same country or across several different
  ones.
- A project stays in the system, referenceable and able to receive new
  data, until explicitly deleted -- `Repository.delete_project` cascades
  through its pits, intervals, significant intercepts, GIS layers, block
  membership (and recomputes any block that loses every member pit), and
  the project row itself.
- `TENEMENT_STAGES` (full lifecycle: jurisdictional phase, legal and
  statutory probity, mineral-holder consultative negotiation,
  reconnaissance, prospecting, feasibility assessment, mine development,
  mine operationalization) and `DATA_CAPTURE_ELIGIBLE_STAGES`
  (reconnaissance onward) gate which prospects `/pits/new` offers: a
  project still in a jurisdictional/legal/negotiation stage has no field
  data to capture yet, per the user's own rule. A project with no stage
  set at all (every project that pre-dates this module) stays eligible,
  so nothing already in the field is retroactively locked out.
- New `/projects` page: create companies, initialise projects with their
  country/company/stage, list by country, change stage, delete (typed
  confirmation required).

## Collar (pit header) edit

`Repository.update_pit_header` lets easting/northing/rl/logger/date/
landform/comments/pit_condition/pit_type/max_depth_m be edited on an
existing pit, each change written to `audit_log`. `pit_id`/`project`/
`prospect`/`planned_intervals` stay fixed (identity and one-time
capture-workflow parameters, not collar facts). A `max_depth_m` edit
that would drop below the pit's own already-logged max(TO) is rejected
outright -- the Total Depth consistency rule enforced symmetrically on
edit, not just at capture time. New `/pits/<pit_id>/edit` page, linked
from the pit detail page.

## Live map: points, grade legend, pit ID labels, multi-select, CRS auto-detection

- Markers switched from Leaflet's `circleMarker` (a circle) to a small
  colored square `divIcon` (a point), per the user's explicit
  instruction, colored by the same grade-class palette `core.mapping`
  already uses for the static pit-grade map, with a fixed-order legend
  on the page and each pit's own ID shown as a permanent label next to
  its point.
- `/map` now accepts multiple selected projects at once
  (`?project=A&project=B`), only offering projects that have at least
  one logged pit.
- `core.gis.detect_epsg_for_project`: an automatic CRS-detection agent.
  Tries the known-project-name shortcut first (the two real,
  hand-confirmed projects), then the project's own country (set at
  initialisation) plus one of its logged pits' raw coordinates, tried
  against every UTM zone/hemisphere the country's bounding box touches
  -- the zone whose decoded (lon, lat) actually falls inside the country
  wins. Verified against the real Puruni/Guyana and Asunafu/Ghana
  coordinates with the name-based shortcut disabled, confirming the
  general heuristic itself works, not just the two hard-coded cases.
  Raises cleanly (never guesses) for a country not in its table, or when
  no candidate zone decodes inside the country at all. The country table
  (`_COUNTRY_BBOX_DEG`) is deliberately partial -- alluvial-gold-bearing
  jurisdictions plus a handful of other large countries, not all ~195 --
  extend it as real new-project countries are added.

## Time-sliced BI dashboard: daily/weekly/monthly/quarterly/yearly, period comparisons, pivot table

`core/time_series.py`. One pair of functions covers every comparison
the user listed -- daily, weekly, month-by-month, current-month,
quarterly, quarter-by-quarter, yearly, yearly-by-yearly -- because all
of those are the same operation (`aggregate_by_period` +
`compare_consecutive_periods`) parameterised only by which granularity
is passed in; `current_period_comparison` picks out just the most
recent period's own comparison. `build_pivot_table` is a period x
logger cross-tab, the same reader-facing result as an Excel PivotTable
sliced by time.

Deliberately plain Python (dict/Counter), not pandas, even though
"pivot table" suggests it: pandas is not pure Python (Cython/C-extension
internals), the same category of native-build risk Module 6's
geopandas/rasterio stack carries -- and Module 7's whole point, when it
was first built, was staying cross-platform (Desktop + Android) with
zero native-build risk via Plotly alone. Adding pandas here, unverified
on Android, would quietly undermine that. A dict-of-dicts cross-tab
produces the identical reader-facing table with no new dependency and
no new platform-verification gap.

`/analytics` gained a time-slicer control and a pivot-value selector,
rendering the current-vs-previous comparison, the full period-by-period
table, and the pivot table alongside the five existing charts -- plus a
self-proposed CSV export of both tables (`/analytics/export.csv`).
Every number here is verified against hand-computed values over a
controlled synthetic dataset (`tests/test_time_series.py`), including
the one real subtlety worth flagging: "Pit Block Grade" (the figure
these comparisons average) is `core/computations.py`'s own
`section_grade_adj_g_m3`, which for a single-interval pit with `from=0`
reduces to `1.2 * au_weight_g / box_volume_m3` -- not the plainer
`au_weight_g / box_volume_m3` someone might expect; the tests use the
real formula, not the simpler one.

Runs "until the project is marked complete" exactly as asked: nothing
here excludes a completed project from its own comparisons -- a
completed project simply gets no new pits, so its own numbers stop
changing on their own, with no separate stop switch to build.

### Real drill-down (day/week/month/quarter), and five more charts

Direct user request: "allow me to transcend deep down into day
specifics, week specifics, month specifics and quarterly specifics."
Before this, the time slicer could only show ONE flat granularity at a
time over the project's whole history -- `aggregate_by_period` already
supported being called with any granularity for any date range in
principle, but nothing in `/analytics` ever did that; there was no
actual drill-down *interaction*.

Now it does: each row in the period-by-period table is a real link
(`core.time_series.period_bounds` converts a period label like
`"2026-Q1"` back into its own real calendar start/end dates) to the
SAME chart at the next finer granularity
(`core.time_series.NEXT_FINER`: year -> quarter -> month -> week ->
day), scoped to exactly that period's own date range via two new
optional `date_from`/`date_to` parameters on `aggregate_by_period` and
`build_pivot_table`. The drilled-down view is a real, bookmarkable URL
(`/analytics?granularity=week&from=2026-01-01&to=2026-03-31`), matching
this app's own existing convention for server-rendered state via query
params (`live_map_page`'s `?project=A&project=B`,
`drillhole_3d_page`'s `?company=...&project=...&pit=...`) rather than
client-side-only state that vanishes on refresh. A breadcrumb
("Drilled down to 2026-01-01 to 2026-03-31") with a "View full
history" link is always shown alongside a drilled-down view, so a
geologist is never left with no way back up to the overview -- the
same "never trap the user on a page" care this session already applied
to the 3D Drillhole page's own pit-count cap (see `docs/ANDROID_APP.md`
-- a different real freeze risk, same underlying principle). A
malformed/hand-edited date in the URL falls back to the full history
rather than crashing the page.

Five new charts were added to the existing five (`core/dashboard.py`),
all built from numbers this app already computes correctly elsewhere
-- no new arithmetic invented at the display layer:
- **Zone share of logged metres** (`build_zone_donut`) -- overburden
  vs. ore vs. saprock/saprolite, answering "how much of what we logged
  was actually ore-bearing" directly (a GRAVEL interval's own
  LITHOLOGY alone doesn't say this -- it could be ORE or OVERBURDEN
  zone).
- **Recovery significance share** (`build_recovery_significance_donut`)
  -- reads the significance half straight back off each interval's own
  already-stored `recovery_remarks` canonical id (`"{significance}|
  {size_classes}"`, set once at capture/bulk-import time), never
  re-classifying raw text. Intervals with no remark at all are
  excluded, not folded into "Nil" -- a blank remark and an explicit nil
  observation are not the same claim.
- **Significant intercept grade distribution** (`build_grade_histogram`)
  -- every Module 3 intercept's own grade, binned; a project whose
  grade trend line looks flat can still hide a bimodal ore-vs-marginal
  split this shows directly.
- **Pit status snapshot** (`build_pit_status_bar`) -- a real-time count
  of open/complete/locked pits right now, the one number the other
  charts (all of which look at logged DATA, not pit STATE) don't show.
- **Cumulative pits logged** (`build_cumulative_pits_trend`) --
  complementary to the existing per-week grade trend: a running total
  by week, the shape that actually reads as "is the campaign slowing
  down," which a per-period bar chart alone doesn't show as clearly.

`render_dashboard_fragments` now returns 10 fragments, not 5 --
`tests/test_dashboard.py`'s own fragment-count test is updated to
match.

## Tenement portfolio: stage-colored map, boundary overlay

`/portfolio`: pick a company, see every one of its projects grouped by
country with its own tenement stage; a Leaflet map plots each project's
own uploaded boundary shapefile (Module 6's existing "boundary" purpose,
reused rather than duplicated) colored by `core/project_setup.py`'s
`TENEMENT_STAGE_COLORS`. Degrades gracefully to an empty map (no
geopandas on Android, or no boundary uploaded yet) rather than crashing,
the same pattern as every other Module 6 read path.

## 3D drillhole visualization

`core/drillhole_3d.py`: every logged interval of one or more selected
pits (company -> project -> pit, `/drillhole-3d`) as its own colored 3D
Plotly segment -- lithology on the legend/color, grade/description/
recovery remarks on hover, the same vertical-exaggeration technique (and
honest disclosure of it) `build_significant_intercepts_3d` already uses.

Honest about what this is: Plotly, not a commercial drillhole-modelling
plugin. Leapfrog/Datamine/Micromine etc. are licensed desktop
applications with their own file formats and scripting APIs, not
embeddable Python libraries this offline, cross-platform app could ship
inside itself -- "source codes and standard plug-ins" was read as "the
closest real equivalent achievable in this app's own stack," which is
what was built, not claimed to be something it isn't. Every real pit on
file is a vertical hole (Azimuth 0, Dip -90, confirmed against every
real SURVEY row -- see `core/export_excel.py`), so each hole here is a
straight vertical stick at its own Easting/Northing, not a general 3D
borehole trace; a future non-vertical pit would need real survey-station
interpolation, flagged here rather than silently assumed to generalise.

## Geological repository: country base-geology overlay

New `country_geology_layers` table (scoped to a COUNTRY, not a project
-- several companies' projects in the same country overlay the same
base layer) + `/geology-repository`: upload a country's own base
geology shapefile/GeoTIFF, pick a project to overlay its boundary on top
of, and the page pulls that project's own pit log data onto the same map
automatically if it has real logged coordinates (the same CRS
auto-detection the live map uses).

**Deliberately NOT built**: automatic fetching of any country's real
geological survey data from a global archive. There is no live,
licensed, verified-reachable source for that wired into this sandbox,
and fabricating one (or silently stubbing it with placeholder geometry)
would be worse than being honest about the gap. The user's own
instruction anticipated exactly this ("else, the user must provide this
or these pertinent country specific geological shapefiles") -- that
fallback is what got built, as the primary and only path, not a
secondary one. A live-fetch integration (e.g. against a specific, named,
licensed geological-data API the user picks) is a real follow-up, not
attempted here.

## Free-text field-log ingestion

`core/log_parser.py`: parses a geologist's raw field notes -- Pit ID,
Easting/Northing(/RL), then repeated FROM-TO / material description /
box volume (m³) / recovery-remarks groups -- into structured
`IntervalInput` data, verified against the user's own two real examples
(PRN134, PRN116) field-by-field in `tests/test_log_parser.py`.

- Box Volume is given directly in the raw text (not a headpan tally), so
  `headpan_count` is derived by inverting `core/computations.py`'s own
  `box_volume_m3 = headpan_count * 0.1 / 8` formula -- confirmed to
  invert to a whole number for every interval in both real examples.
- Lithology/color/zone are inferred from the description via a fixed,
  auditable keyword table (checked in a documented priority order, not
  by first-appearance-in-text) -- traceable to a specific rule, same as
  Module 2's own classifier, never an opaque guess.
- Recovery remarks are canonicalised through the exact same
  `core.remarks_classifier.classify` the manual-entry dropdown uses.
- `au_weight_g` is never set by this parser -- a raw field log is
  written before lab results exist; Assay entry stays its own separate
  step.

**Real bug found and fixed while building this**: both real examples
have a blank line between each interval block and the next one, but NOT
between the header and the FIRST interval block -- it butts right up
against the coordinates line. A naive blank-line/paragraph split
silently swallowed the first interval (Overburden, in both examples)
whole, with no warning. Caught by actually running the parser against
both real examples before writing the test file (not assumed to work),
fixed by chunking on a fixed line count instead of blank-line
boundaries -- `tests/test_log_parser.py`'s
`test_prn134_first_interval_overburden_is_not_dropped` is a standing
regression check for exactly this.

`/pits/paste`: pick a Prospect, supply Date/Logger/Landform/Comments
(the fields a raw field log never contains), paste the text. Auto-saves
every interval whose lithology AND zone resolved; stops at the first one
that doesn't (a load-bearing field is never guessed) and flashes exactly
which depth range still needs manual entry via the normal "Add Interval"
flow, which continues naturally from wherever auto-save stopped. A
missing color alone does not block saving -- it is purely descriptive
(feeds no calculation anywhere in this app), so it is saved with a
flagged "UNKNOWN" placeholder instead.

## Self-proposed addition

Per the user's own "loop engineer and suggest feasible features"
instruction: `/analytics/export.csv`, a real CSV of the period-by-period
and pivot tables, openable directly in Excel/Sheets. Proposed but not
built, for the record (feasible, but each adds enough surface area to
deserve its own pass rather than being squeezed in under time
pressure): bulk multi-pit paste (parsing several pits' raw logs in one
submission), an `audit_log` browser UI (the data already exists from
the collar-edit feature; nothing reads it back yet), a pit-ID quick-
search control in the nav.

## Bug fix: a newly-initialised project didn't appear in the Pit module

Reported and reproduced directly: `/pits/new`'s own selector is keyed
by **Prospect**, not Project -- a project with zero prospects is
invisible there no matter how correctly it was just initialised on the
`/projects` page. A brand-new project (and, in practice, every project
created through the Projects module, since nothing else ever added a
prospect for it automatically) had exactly zero prospects, so it never
showed up to be selected for pit capture at all -- confirmed by
inspecting the actual `<option>` elements rendered, not just checking
that the project's name appeared anywhere on the page (a flash message
echoing the project name back would have passed that weaker check
without the bug actually being fixed).

Fixed in two parts:
- `Repository.add_project` now guarantees at least one prospect exists
  for the project it just wrote, defaulting to a prospect named after
  the project itself -- the one write path every route that creates or
  updates a project goes through, so "initialise a project -> it's
  immediately pickable in the Pit module" needs no separate manual
  step. `db/seed.py`'s own two-phase seeding (add the project, then add
  its real named prospect) passes `ensure_default_prospect=False` on
  its project-creation call, so the two real seeded projects don't end
  up with a redundant same-named prospect alongside their real one --
  a real regression caught while building this fix and covered by its
  own test (`test_seed_defaults_does_not_get_duplicate_prospects`).
- A startup self-heal (`Repository._repair_projects_with_no_prospect`,
  run every time the app starts, not just once) finds and fixes any
  project already sitting in an existing database with zero prospects
  -- including ones created before this fix existed, so a geologist's
  already-running app repairs itself the next time it starts, with no
  manual step and no data migration script to run by hand.

`/pits/new` and `/pits/paste`'s own Prospect dropdowns also now show
the project's company, not just its name (e.g. "Acme Mining / Hopeful
Hill / Hopeful Hill"), so the Company <-> Project <-> Prospect chain
the Projects module sets up is visibly, not just functionally, in sync
with the Pit module.

## Bug fix: file upload buttons not responding (GIS Maps, Geological Repository)

Reproduced directly with a real headless-browser click against the
real running app (Playwright), not assumed: the Upload button itself
*was* submitting its form correctly in every case tried -- the real
fault was that `/gis/upload` and `/geology-repository/upload` crashed
with a raw, unhandled 500 (`zipfile.BadZipFile`) the moment the
uploaded file wasn't a perfectly well-formed zip, and `core.gis.
inspect_vector_file`/`inspect_raster_file` had the same gap one level
deeper -- a corrupt or incomplete shapefile/raster (e.g. missing a
companion `.dbf`/`.shx` file) raised a raw fiona/pyogrio/rasterio
exception that nothing caught. From the geologist's side, a crash like
that can look exactly like "the button isn't responding" -- the page
replaces itself with a bare error page instead of the clean, in-app
flash message every other failure mode in this module already gets.

Fixed at both levels: `inspect_vector_file`/`inspect_raster_file` now
catch any read failure and re-raise it as the one error type
(`GisError`) every upload route already handles cleanly; both upload
routes also now catch `zipfile.BadZipFile` directly and flash a clear
message. Verified both the fix (a real malformed-zip click no longer
crashes) and that the genuine happy path still works end-to-end (a
real valid shapefile zip, clicked through a real browser, uploads and
flashes success) -- confirming this was a robustness gap on bad input,
not a regression in the working case.
