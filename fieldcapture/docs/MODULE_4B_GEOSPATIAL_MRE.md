# Module 4B: geospatially-constrained alluvial MRE (kriging)

A second, more sophisticated alluvial resource-estimation path, added
alongside Module 4 (`core/mre.py`, the manual Area/Density placeholder
path) -- not a replacement for it. Module 4 keeps working exactly as it
always has.

Built in response to an explicit request for a geospatially-bounded
estimation workflow: upload a target's own boundary polygon, let the
app find which of the project's own pits fall inside it, build a 3D
grade point cloud from their logged intervals, fit a variogram, krige
a 20m x 20m block model, apply dilution and specific gravity, classify
each block, and generate reports.

## Files

- `core/geostatistics.py` -- the pure math (no geospatial dependency):
  experimental semivariogram, a real genetic algorithm that fits an
  isotropic variogram model's nugget/sill/range, and 3D ordinary
  kriging. Verified against the two properties any correct
  implementation must have (parameter recovery from known-model
  synthetic data; exact interpolation at a sample's own location) --
  see its own docstring and `tests/test_geostatistics.py`.
- `core/mre_geospatial.py` -- the orchestration layer (Desktop-only:
  geopandas/shapely for the boundary-polygon read): point-in-polygon
  pit filtering, enriched-interval sample construction, the 20x20m
  block grid, dilution/specific-gravity application, and the
  indicative classification heuristic.
- `core/mapping.py`'s `generate_target_resource_map` -- the
  georeferenced map (boundary, kriged blocks coloured by diluted
  grade, member pits).
- `core/mre_report.py` -- XLSX/DOCX/PDF report generation in a
  JORC-style layout.
- `db/schema.sql`'s `mre_targets`/`mre_target_blocks` tables,
  `db/repository.py`'s matching methods.
- `webapp/app.py`'s `/mre-targets*` routes and their templates.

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

`core/geostatistics.py`'s genetic algorithm (population, elitist
selection, crossover, Gaussian mutation over generations -- a real
evolutionary metaheuristic, not a label on a plain least-squares call)
fits an **isotropic** spherical/exponential/gaussian variogram to the
experimental semivariogram of a target's own samples. Ordinary kriging
then estimates each 20m x 20m block from samples within a
**25 m maximum radial search distance**, per the explicit request.

**Honesty note**: the fit is isotropic (`anisotropy_ratio=1.0`,
`azimuth_deg=0.0`) because directional variogram fitting needs
directional experimental-variogram bins this module does not build.
`VariogramModel.gamma()` itself supports anisotropy (used and tested in
`tests/test_geostatistics.py`), but nothing in this app's own fitting
pipeline estimates a real ratio/azimuth from data yet -- a real,
documented simplification, not a silently invented anisotropy.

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

`classify_block` buckets each block into Measured/Indicated/Inferred
from its own sample count and kriging variance relative to the fitted
model's sill (`core/mre_geospatial.ClassificationThresholds`, named and
documented, not buried literals).

**This is never presented as a JORC-compliant Mineral Resource
statement.** The JORC Code (the Australasian Code for Reporting of
Mineral Resources and Ore Reserves) requires sign-off by a qualified
human Competent Person. Every report this module generates carries an
explicit disclaimer (`core/mre_report.JORC_DISCLAIMER`) saying exactly
this, and the webapp labels the classification "indicative" everywhere
it appears.

## Reports

Four outputs per estimated target, all generated on demand from the
current stored block model (never a stale cached report):

- a georeferenced map (JPEG) -- boundary, kriged blocks by diluted-
  grade class, member pits
- a PDF report -- methodology, the classification summary table, the
  map, the Competent Person disclaimer
- an XLSX workbook -- a classification-summary sheet plus the full
  per-block listing (every number in the PDF/DOCX traces back to a row
  here)
- a DOCX report -- the same JORC-style narrative as the PDF, as an
  editable Word document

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
- GA population size and generations (the two most meaningful fit-
  quality/runtime levers; the GA's own `elite_fraction`/`mutation_rate`/
  `mutation_scale` stay at their code defaults, to avoid an over-
  exposed form a field geologist isn't expected to tune)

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
