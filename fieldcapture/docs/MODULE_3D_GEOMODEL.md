# The gempy-based 3D drillhole overhaul

This document covers a single, large request made of this app's
existing 3D drillhole module (`core/drillhole_3d.py`, Module 7) and its
geospatial MRE module (`core/mre_geospatial.py`, Module 4B): make the 3D
drillhole view plot like a real commercial geological modeller
(Leapfrog, Datamine), desurvey real inclined holes, composite gold
assays the industry-standard way, fit anisotropic variograms, wireframe
the ore zone implicitly (including a real depositional-unconformity
relationship), sub-block the resource model near that wireframe's own
relief, and quantify grade uncertainty with a real Monte Carlo method --
all stated using language borrowed from machine learning ("pattern
agent", "metaheuristic patternization", "self-organizational
mechanism", "autoencoders", "tokenization policies").

**Read this section first if nothing else.** Several of the terms in
that original request describe things that were deliberately **not**
built, because building them would have meant putting a decorative,
non-functional neural network into a resource-estimation pipeline and
calling it something it is not:

- **"Pattern agent" / "metaheuristic patternization" / "self-
  organizational mechanism to quantify uncertainty"** -- implemented
  honestly as a real **Monte Carlo conditional geostatistical
  simulation** (`core.geostatistics.conditional_simulate`, the
  Cholesky/LU method, Davis 1987). This is a genuine, textbook,
  peer-reviewed uncertainty-quantification method used throughout the
  mining industry. It is **not** a self-organizing map, it does not
  "learn a pattern" in any machine-learning sense, and it is not an
  agent. "Metaheuristic" is used correctly exactly once in this whole
  overhaul: the genetic algorithm that fits variogram parameters
  (`fit_variogram_ga`/`fit_anisotropy_ga`), which already existed
  before this overhaul and is a real metaheuristic optimizer.
- **"Autoencoders and strategic tokenization policies"** -- **not
  implemented**, and not approximated by anything else under a
  different name either. An autoencoder is a neural network trained to
  reconstruct its own input through a compressed bottleneck; nothing
  in this request's own real geostatistical workflow needs or is
  improved by one, and this project's own pure-Python,
  Android-compatible stack (see "Desktop-only" below) is a poor fit for
  a real trained neural network regardless. Putting an unused,
  untrained `torch.nn.Module` into this codebase just because the word
  "autoencoder" appeared in the request would be decoration, not
  engineering -- so it was not done. The real work that serves the
  request's own stated goal (quantifying alluvial gold uncertainty) is
  `conditional_simulate`, above.

Everything else below -- desurveying, compositing, anisotropic
variogram fitting, gempy wireframing, the depositional unconformity,
and sub-blocking -- is real, standard geoscience/geostatistics,
genuinely implemented and tested end-to-end.

## Desktop-only

gempy (and the numpy/scipy stack beneath it) is not installed on
Android, the same real constraint already documented for
geopandas/rasterio (`docs/GIS_MAPPING.md`). Every gempy-touching
function in `core/geomodel_3d.py` lazily `import gempy` *inside*
itself, never at module top, so importing the module -- or anything
that imports it, including `webapp/app.py` at Android launch -- never
raises `ModuleNotFoundError`. `core.geostatistics.conditional_simulate`
uses only numpy, same lazy-import convention as the rest of
`core/geostatistics.py`.

See `tests/test_android_import_safety_gempy.py` for the real-subprocess
proof of this, blocking `gempy`/`gempy_engine`/`numpy` the same way
`tests/test_android_import_safety.py` already does for numpy alone.

## 1-2. Real drillhole desurveying

`core/drillhole_desurvey.py` is new: `unit_direction(dip_deg,
azimuth_deg)` converts this app's own dip/azimuth convention (dip from
HORIZONTAL, negative = down; azimuth = compass bearing, clockwise from
north) into a 3D unit vector; `position_along_straight_hole` places a
point at a given depth along a straight-line hole;
`minimum_curvature_segment` implements the real minimum-curvature
method (dogleg angle, ratio factor) for two survey stations with
different orientations.

`PitHeader` gained `dip_deg`/`azimuth_deg` (default -90/0 -- every real
pit on file today is vertical, so nothing changes for them), with a
schema migration (`db/repository.py`'s `_migrate_existing_tables`) for
existing on-disk databases. `core/drillhole_3d.py`'s own segment
builder now desurveys every interval along the pit's own real trace
instead of assuming straight-down.

Verified in `tests/test_drillhole_desurvey.py` against hand-computed
positions (e.g. dip=-60°, azimuth=90°, depth=10m -> (1005.0, 2000.0,
41.339745962155616), computed independently of the function under
test).

## 3. Gold assay compositing

`core/mre_geospatial.py`'s `samples_from_pits` now composites raw
logged intervals within each pit's own significant intercept (the
"mineralised halo") to a fixed down-hole length
(`COMPOSITE_LENGTH_M = 1.0`, overridable) before they become 3D kriging
samples, using the real industry-standard length-weighted formula
`sum(grade_i * length_i) / sum(length_i)`. A composite never bridges two
disjoint intercepts in the same pit -- compositing is zone/intercept-
locked, matching Module 3's own significant-intercept boundaries.

Verified in `tests/test_mre_geospatial.py` with a hand-worked three-
interval example and a disjoint-intercept non-bridging test.

## 4. Anisotropic variogram fitting

`core/geostatistics.py` gained `directional_experimental_variogram`
(bins sample pairs by both lag distance and azimuth sector, 0-180°
convention) and `fit_anisotropy_ga` (a 5-gene genetic algorithm:
nugget, sill, range, anisotropy_ratio, azimuth_deg). Verified against
synthetic data generated from a known-anisotropy model
(`tests/test_geostatistics.py`), recovering sill within ~2%, range
within ~27%, ratio within ~0.08 absolute, azimuth within ~1° in a real
manual run (test tolerances set from that real achieved accuracy, not
an arbitrary bar).

**Honesty note:** `core/mre_geospatial.py`'s own `estimate_target` still
calls the pre-existing **isotropic** `fit_variogram_ga`, not
`fit_anisotropy_ga` -- `fit_anisotropy_ga` is a real, tested,
standalone capability in `core/geostatistics.py`, not yet wired into
the MRE orchestration layer's own block model. This is a deliberate
scope decision for this overhaul (see "What was deferred and why"
below), not an oversight; `core/mre_geospatial.py`'s own existing
docstring already states the isotropic-only simplification and remains
accurate.

## 5. gempy implicit wireframe + depositional unconformity

`core/geomodel_3d.py` is new. For a set of pits, it extracts each pit's
own real top-of-ore (OVERBURDEN -> ORE contact) and base-of-ore
(ORE -> SAPROLITE/SAPROCK contact -- the unconformity itself) depths
from that pit's own logged `Zone` sequence (never from a fabricated
contact), desurveys those depths to real 3D points
(`extract_ore_zone_surface_points`), and -- given at least 2 points per
surface from at least 2 different pits -- fits a real gempy implicit
potential-field model (`build_ore_zone_wireframe`) with:

- Two `StructuralElement`s, "top_ore" and "base_ore".
- Two `StructuralGroup`s related by `StackRelationType.ERODE` -- the
  real way gempy encodes a **depositional unconformity**: the younger
  alluvial ore horizon (group 0) erosionally truncates the older,
  weathered bedrock surface beneath it (group 1), rather than forcing
  the two surfaces to stay a fixed distance apart.
- `geo_model.input_transform.apply_inverse(...)` to convert gempy's own
  internal, rescaled coordinates back to this project's real-world
  (easting, northing, RL), verified directly against a live gempy
  installation.

The two resulting surfaces (`dc_meshes[0]`/`dc_meshes[1]` -- gempy's own
raw vertex/edge arrays, never `gempy_viewer`, which needs
pyvista/VTK) are rendered as semi-transparent `go.Mesh3d` traces added
directly onto `core/drillhole_3d.py`'s own existing Plotly figure
(`add_wireframe_to_figure`, wired into `/drillhole-3d` in
`webapp/app.py`).

Returns `None` -- never a fabricated surface -- when a project's real
pits don't yet support one. Verified end-to-end in
`tests/test_geomodel_3d.py` against a real synthetic 3x3 pit grid with
known contact depths, through a real, live gempy installation (not
mocked).

## 6. Sub-blocking

`core/mre_geospatial.py` gained `_top_ore_relief_m` (the gempy top-of-
ore wireframe's own real z-range across one block's footprint) and
`_expand_block_centers_with_subblocking`: a parent 20x20m block whose
footprint shows top-of-ore relief past `SUB_BLOCK_RELIEF_THRESHOLD_M`
(1.0m) is split into a 4x4 grid of 5x5m sub-blocks
(`SUB_BLOCK_SIZE_M`), each independently kriged exactly like any other
block. This is the same real concept Leapfrog/Datamine call sub-celling
-- refining block resolution where the modelled geological surface has
real local relief a single coarse block would poorly represent (e.g. a
channel margin or incised bedrock low).

`estimate_target` builds the wireframe for its own target's pits,
catching `ImportError` so this is a **graceful, by-construction no-op**
-- every block keeps its plain `BLOCK_SIZE_M` -- whenever gempy is
unavailable (Android, or a Desktop packaging gap) or there isn't yet
enough real pit data to fit a wireframe.

`MreTargetBlock` gained an honest `block_size_m` field (schema
migration; `core/mapping.py`'s map rendering, `core/mre_report.py`'s
XLSX/PDF output, and the block-model table in
`webapp/templates/mre_target_detail.html` all show each block's own
real size, never assuming a single fixed one).

Verified in `tests/test_mre_geospatial.py`: pure, deterministic unit
tests of the relief measurement and the splitting/no-op logic against a
hand-built wireframe, plus an integration test confirming today's
existing fixtures (no bedrock logged, so no wireframe fits) still
produce exactly `BLOCK_SIZE_M` blocks throughout.

## 7. Uncertainty quantification (the honest "self-organizational" item)

`core/geostatistics.py` gained `conditional_simulate`: a real
conditional Monte Carlo simulation (Cholesky/LU method, Davis 1987) of
the grade field at arbitrary target points (e.g. a target's own block
centres), under a simple-kriging (stationary-mean) framework -- stated
explicitly as that method's one real simplification, not hidden.
Returns `SimulationResult` (P10/P50/P90, standard deviation, and the
realization count) per target point, as a genuine complement to --
never a replacement for -- ordinary kriging variance, which measures
only spatial-configuration uncertainty, not the full grade
distribution.

Verified in `tests/test_geostatistics.py`: simulating at a sample's own
exact location reproduces that sample's value with near-zero spread
(the defining conditional-simulation property); simulating far from any
sample shows real, substantial spread with P10 <= P50 <= P90 holding by
construction.

**Scope decision:** `conditional_simulate` is a real, standalone,
tested core function. It is **not yet wired into**
`core/mre_geospatial.py`'s own block model/schema/UI (no
`p10_g_m3`/`p50_g_m3`/`p90_g_m3` columns on `MreTargetBlock` or the
block-model report) -- see "What was deferred and why" below.

## What was deferred and why

Two integration points were deliberately left as standalone, tested
core capabilities rather than wired all the way into
`core/mre_geospatial.py`'s own schema/report/UI:

- `fit_anisotropy_ga` is not called from `estimate_target`.
- `conditional_simulate` is not surfaced as P10/P50/P90 columns on
  `MreTargetBlock`/the block-model report.

Both are real, fully implemented, and fully tested; wiring either one
further into `core/mre_geospatial.py`'s own schema would mean another
round of `db/schema.sql`/`db/repository.py`/report/UI changes on top of
the sub-blocking schema change already made for item 6, on a module
other sessions were concurrently also changing (its own existing
block-size/parameter-editing features). Leaving them as callable,
tested functions avoids compounding that same schema surface further
in one pass; wiring either one in is a reasonable, well-scoped next
step on its own.
