# Module 4B: geospatially-constrained alluvial MRE (kriging)

A second, more sophisticated alluvial resource-estimation path, added
alongside Module 4 (`core/mre.py`, the manual Area/Density placeholder
path) -- not a replacement for it. Module 4 keeps working exactly as it
always has.

Built in response to an explicit request for a geospatially-bounded
estimation workflow: upload a target's own boundary polygon, let the
app find which of the project's own pits fall inside it, build a 3D
grade point cloud from their logged intervals, model a 3D variogram on
the live variography page (or let the app fit one), krige a regular 3D
block model (no sub-blocking), apply dilution and specific gravity,
classify each block, review it in 3D, in 2D flattened plans and in
drillhole sections, and generate reports.

## Files

- `core/variography.py` -- composites, statistics with cell
  declustering, down-hole / directional / omnidirectional experimental
  variograms, the variogram map and radial ranges, the 3D anisotropic
  model (`Variogram3D`: nugget plus one or two nested spherical /
  exponential / gaussian structures with major, semi-major and minor
  ranges and a major azimuth) and the assisted fit (`auto_fit`).
- `core/block_model.py` -- the regular block model: mineralised domain
  from the intercepts, ordinary block kriging with an anisotropic search
  ellipsoid, two search passes, slope of regression, kriging efficiency
  and classification (`EstimationSettings` holds every setting).
- `core/mre_geospatial.py` -- the orchestration layer (Desktop-only:
  geopandas/shapely for the boundary-polygon read): point-in-polygon
  pit filtering, enriched-interval composites, `estimate_target`,
  dilution/specific gravity, column aggregation and the shapefile/CSV
  export.
- `core/mre_plots.py` -- the interactive 3D block model, 2D flattened
  plans, level plans, grade-tonnage and swath plots (Plotly), and their
  static PNG versions for the reports (matplotlib).
- `core/drillhole_sections.py` -- section lines, projection of pits,
  intercepts, the domain and the blocks onto a section, section figures
  and the PDF section series.
- `core/geostatistics.py` -- the original isotropic GA variogram fit and
  point kriging (still used by other modules and kept for them).
- `core/mapping.py`'s `generate_target_resource_map` -- the
  georeferenced map.
- `core/mre_report.py` -- XLSX/DOCX/PDF reports.
- `db/schema.sql`'s `mre_targets`/`mre_target_blocks`/
  `mre_target_settings` tables, `db/repository.py`'s matching methods.
- `webapp/app.py`'s `/mre-targets*` routes and `webapp/mre_extra.py`
  (variography, settings, plans, figures, sections).

## Workflow

1. **Live variography** (`/mre-targets/<id>/variography`), six steps on
   one page:
   1. *Statistics -> sill*: histogram, mean, variance and CV of the
      composites, optionally cell-declustered; "Set total sill =
      variance".
   2. *Down-hole variogram -> nugget*: pairs within the same pit by
      vertical separation; its first points give the nugget, its range
      the vertical (minor) range.
   3. *Variogram map and radial ranges -> major direction*: low
      semivariance stretches along the direction of best continuity; the
      rose shows the range reached in each direction (click a bar to take
      it).
   4. *Directional variograms*: major, semi-major (major + 90°) and minor
      (vertical) with lag, number of lags, angle tolerance, bandwidth and
      vertical tolerance.
   5. *Model*: nugget plus up to two nested structures; every slider
      redraws the model curves instantly in the browser; "Assisted fit"
      gives a starting point (sill from the variance, nugget and vertical
      range from the down-hole variogram, azimuth from the radial ranges,
      horizontal ranges by pair-weighted least squares).
   6. *Save*: the model is stored on the target
      (`mre_target_settings.variogram`) and the next estimate krige with
      it. Without a saved model the estimate fits one automatically.

   Vertical coordinates are *flattened* by default (depth below each
   pit's collar), so a sloping ground surface does not mix different
   gravel horizons; "true RL" is available.
2. **Block model and kriging settings** on the target page (block
   height, discretisation, samples per block, per pit, minimum pits,
   second-pass factor, classification thresholds).
3. **Run the estimation.** Blocks are regular: block size × block size
   in plan and the block height in depth -- **no sub-blocking**. A block
   is estimated when its centre is inside the mineralised domain (the
   top and base of the significant intercepts interpolated between pits).
   Each block is an ordinary *block* kriging estimate (the block is
   discretised, default 3×3×1) using the saved/fitted 3D variogram and a
   search ellipsoid aligned with it (major radius = the target's search
   radius; semi-major and vertical scaled by the range ratios, never
   narrower than 1.5 × the mean pit spacing or one block height). Blocks
   that do not find enough samples are tried again with the search ×
   the second-pass factor. Each block keeps its kriging variance, slope
   of regression, kriging efficiency, number of samples and pits, mean
   sample distance and pass.
4. **Review**: the 3D block model, the 2D plans and validation, and the
   drillhole sections (below).
5. **Reports and exports.**

## How a target is scoped

A "target" belongs to one project and references one existing
`gis_layers` row with `purpose='block'` as its own boundary polygon --
reusing Module 6's catalogue rather than a second, parallel upload
mechanism. Only that project's own pits are ever considered (point-in-
polygon tested against the boundary, reprojected into the project's own
survey CRS); a project with no `epsg_code` set cannot have a target
estimated, the same rule Module 6 already enforces for its own maps.

If a project has several target polygons, each target's own point
cloud and estimate are fully independent -- a pit only ever contributes
samples to a target whose boundary it physically falls inside.

## Depth constraint ("enriched pit interval haloes")

Only logged intervals that fall **entirely within their own pit's own
Module-3 significant intercept** become 3D samples. An interval above
that range is overburden, below it is waste -- neither is ever sampled.
This is satisfied by construction (Module 3 already enforces the
0.09 g/m³ cutoff and the zone-boundary/bridging rules), not a second,
separately-tuned threshold here.

Every qualifying interval keeps its **own** 3D position (easting,
northing, RL minus its own mid-depth) and its own row grade -- a pit's
intercept is never collapsed to one point.

## Variogram, kriging, search radius

The variogram is 3D and anisotropic (see Workflow). The earlier
isotropic genetic-algorithm fit (`core/geostatistics.py`) is no longer
used by this module; the target's `variogram_model_choice` now chooses
the structure type of the automatic fit, and the GA population/
generation fields are kept in the database for compatibility but hidden.
The summary `variogram_model`/`nugget`/`sill`/`range_m` columns on the
target still record the main structure for older views; the full model
of each run is kept in `mre_target_settings.run.variogram`.

## Dilution and specific gravity

Per the explicit request: dilution 8-12%, specific gravity of
auriferous gravel 1.2-1.5 t/m³, both validated at target creation
(`core/mre_geospatial.validate_dilution_pct`/`validate_specific_
gravity`) and applied per block with **contained metal conserved**:

```
diluted_grade  = raw_grade / (1 + dilution_fraction)
diluted_volume = raw_volume * (1 + dilution_fraction)
tonnage        = diluted_volume * specific_gravity
resource_oz    = (diluted_volume * diluted_grade) / 31.1034768
```

`diluted_volume * diluted_grade == raw_volume * raw_grade` algebraically
-- dilution redistributes grade over more apparent mass, it does not
invent or destroy gold.

## Classification -- indicative only

Each block is classified from how well the kriging informed it
(`core/block_model.classify`, thresholds editable per target):

- **Measured**: estimated in the first search pass from at least 3 pits,
  slope of regression ≥ 0.8 and kriging efficiency ≥ 0.5;
- **Indicated**: first pass, at least 2 pits, slope ≥ 0.5;
- **Inferred**: everything else (including every second-pass block).

**This is never presented as a JORC-compliant Mineral Resource
statement.** The JORC Code (the Australasian Code for Reporting of
Mineral Resources and Ore Reserves) requires sign-off by a qualified
human Competent Person. Every report this module generates carries an
explicit disclaimer (`core/mre_report.JORC_DISCLAIMER`) saying exactly
this, and the webapp labels the classification "indicative" everywhere
it appears.

## Validation

Every run stores, in `mre_target_settings.run`, the settings and
variogram used, the composite statistics, the volume-weighted block mean
and its difference from the declustered composite mean, and the number
of second-pass blocks. The plans page adds a grade-tonnage curve and
swath plots (block grade against declustered composite grade by easting,
northing and depth).

## Views

- **3D block model** (`/mre-targets/<id>/block-model-3d`): every block
  as a cuboid, coloured by grade class, continuous grade,
  classification, kriging variance, slope of regression, kriging
  efficiency, search pass, depth or pit shell; a grade cut-off; the pits
  drawn from their collars with their composites; the interpolated
  ground surface; adjustable vertical exaggeration; optional gempy
  wireframe. Up to 30,000 blocks are drawn as one mesh.
- **2D plans and validation** (`/mre-targets/<id>/plans`): the model
  flattened to columns (accumulation, average grade, thickness, tonnage,
  ounces, depth to ore, kriging variance, classification) with collars
  and the boundary; level plans; grade-tonnage; swath plots; PNG
  downloads of every report figure (`/mre-targets/<id>/figures/<name>.png`).
- **Drillhole sections** (Insights → Drillhole Sections,
  `/drillhole-sections`): click two points on the plan or give an
  azimuth; pits within the half-width are projected with lithology or
  grade, the significant intercepts, the domain top and base and the
  ground surface, over the blocks of an estimated target the line
  crosses. True RL or flattened, automatic or chosen vertical
  exaggeration, a series of parallel sections with previous/next, a 3D
  view of the section slab, PNG of one section and a PDF of the series
  with a plan.

## Reports

Generated on demand from the current block model:

- a georeferenced map (JPEG);
- a PDF and a DOCX report: Competent Person statement, methodology (the
  variogram, block model, kriging and classification settings actually
  used), the resource statement, parameters, validation, grade-tonnage
  table, the map, and the figures (variography panel, accumulation,
  grade, thickness and classification plans, 3D view, long and cross
  section, grade-tonnage curve, swath plots);
- an XLSX workbook: summary and parameters, the full block listing (with
  Z, depth, slope, efficiency, pits, pass) and the grade-tonnage table;
- a ZIP with one polygon per block column (thickness, top/base RL,
  grade, accumulation, tonnage, ounces, class) and `<id>_blocks_3d.csv`
  with every block (XC, YC, ZC, XINC, YINC, ZINC, ...) for any mining
  package.

`python-docx`/`reportlab` are Desktop-only additions to `requirements.
txt` (not `requirements-android.txt`), matching the existing Module 6
GIS dependency split.

## Editable estimation parameters

Per the user's own explicit request ("make the geospatial MRE module
editable so that I can edit the input parameters prior to the block
modelling building process"), a target's own estimation inputs are no
longer fixed at the original hardcoded defaults:

- variogram model (spherical / exponential / gaussian)
- block size (m) -- default 20, the user's own original spec
- max search radius (m) -- default 25, the user's own original spec
- the block-model and kriging settings (`mre_target_settings.estimation`,
  see Workflow); these are saved separately and do not clear the model

**Design decision**: these are set on the `MreTarget` row itself (new
`variogram_model_choice`/`block_size_m`/`max_search_radius_m`/
`ga_population_size`/`ga_generations` columns, defaults matching the
previous hardcoded values so an existing target behaves identically
until edited), editable both at target creation (`/mre-targets/new`)
and any time afterward via an "Edit parameters" form on the target's
own detail page (`/mre-targets/<id>/params`) -- not re-entered on every
single estimation run. This matches the page's own existing "Run/
Re-run estimation" button (a bare form with no fields) and the already-
established convention for `dilution_pct`/`specific_gravity`: a
geologist sets these once, then re-runs as the field campaign's own
data grows, without re-typing the same settings each time.
`core/mre_geospatial.estimate_target` reads these straight off the
target by default; explicit keyword overrides remain available for
direct callers (e.g. tests) that want to try a one-off combination
without persisting it.

**Stale-result safety**: editing any of these parameters on a target
that already has a stored block model immediately clears that model
(and the fitted variogram fields) -- the stored blocks were built from
the OLD settings, so leaving them in place next to new input settings
would silently misrepresent what actually produced them. The geologist
must explicitly re-run estimation afterward to get a result that
matches the new settings. `Repository.update_mre_target_params` is the
one write path this goes through.

An existing on-disk database (created before this feature existed) has
no `mre_targets` columns for any of this -- `Repository.
_migrate_existing_tables` adds them with the same defaults a fresh
database gets, the same pattern already used for `projects.company`/
`country`/`tenement_stage`.

## 2D surface map + downloadable ESRI shapefile

Per the user's own explicit request, each estimated target's own block
model is also exportable as a real, downloadable ESRI shapefile (`.zip`
containing `.shp`/`.shx`/`.dbf`/`.prj`) -- `core/mre_geospatial.
export_target_blocks_shapefile`, reachable from the target detail page
("Block shapefile (ZIP)") and `/mre-targets/<id>/blocks.zip`. Every
block becomes one real square polygon feature (its own `block_size_m`
on a side, centred on `block_x`/`block_y`), with every `MreTargetBlock`
field as an attribute (grade, diluted grade, kriging variance, samples
used, thickness, volume, tonnage, resource oz, classification), in the
target's own project CRS (`block_x`/`block_y` are already in it -- no
reprojection needed). This is the real, inspectable 2D counterpart to
the 3D block model and the JPEG/PDF resource map: every number in it
traces back to the same `mre_target_blocks` rows every other output
already reads from, openable directly in any GIS tool, never a static
picture of the data.

## Windows GIS-visualization fix (same session)

Separately from Module 4B, the Live Map / Portfolio / Geological
Repository pages' `.geojson` endpoints could 500 uncaught if a
catalogued layer became unreadable for any reason (not just
`ImportError` on Android) -- reproduced directly, the client-side JS
swallowed the failed fetch silently, so from the geologist's side an
uploaded layer that failed to read looked exactly like "nothing is
visualized". Fixed with a shared `_read_layer_as_wgs84` helper
(`webapp/app.py`) that degrades to "skip this one layer" on any read
failure, plus a visible `#map-error` banner on each of those three
pages instead of a silent `.catch(function(){})`.
