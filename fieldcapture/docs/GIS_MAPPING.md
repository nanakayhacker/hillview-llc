# Modules 6 & 7: GIS mapping and BI dashboard

Two new modules, added on top of Modules 1-5 (pit capture through resource
estimation), answering the geologist's own request for map generation,
live pit tracking, and performance dashboards. They split cleanly along a
real technical boundary rather than being bolted on as one feature:

- **Module 6 -- GIS mapping** (`core/gis.py`, `core/mapping.py`): Desktop-
  only. Lets a geologist upload their own georeferenced shapefiles/
  GeoTIFFs and generate professional pit-grade and resource maps from
  them.
- **Module 7 -- BI dashboard** (`core/dashboard.py`): cross-platform
  (Desktop + Android). Donut/trend/spider/KPI/3D charts built straight
  from Module 1-5's own data, no file upload needed.

## What the attached reference files were actually usable for

Three files were supplied as references for this work: a geology map PDF,
a property/block-overview PDF, and a zipped set of field photos/notes.
None of the three is a machine-readable GIS file (a shapefile, a
GeoPackage, a GeoTIFF) -- they're flattened PDF exports and photos. They
were read directly and used for two things only, both honestly limited:

- Confirming the real coordinate ranges and legend/symbology conventions
  (graduated grade-class colouring, scale bar, north arrow, block
  outlines) that `generate_pit_grade_map`/`generate_resource_map` were
  then built to reproduce.
- Confirming which project (Puruni vs. Asunafu) uses which real-world
  UTM zone, cross-checked against each project's actual logged
  coordinates (see "CRS / EPSG codes" below) -- not read off the PDFs
  directly, since a flattened map image carries no embedded CRS.

They were **not** usable as actual input data for the map generator --
that needs a real shapefile/GeoTIFF with its coordinate reference system
intact, which a PDF or photo cannot carry. Test coverage for Module 6
therefore uses synthetic-but-realistic shapefiles (real coordinate
ranges, real EPSG codes, built with the same `geopandas`/`shapely` the
app itself uses), not the reference PDFs.

Per the user's own explicit instruction, **Asunafu's logged pit data is
not itself part of either module** -- it exists in this repo purely as a
reference for the data-collection format/conventions (column layout,
Recovery Remarks vocabulary, landform/comments enumerations) to be
replicated for new projects the geologist will supply going forward. Both
modules work identically for any project in the database, Asunafu
included, but nothing here was built or tuned specifically around
Asunafu's own numbers.

## Module 6 -- GIS mapping (Desktop-only)

### Why Desktop-only, and how that boundary is enforced

Module 6 is built on `geopandas`/`rasterio`/`shapely`/`fiona`/`pyproj`
(`requirements.txt`), which wrap the GDAL/GEOS/PROJ native C libraries.
There is no confirmed Chaquopy (Android-embedded-Python) build path for
that native toolchain -- this is a documented engineering judgment, not a
verified fact, since this sandbox cannot actually attempt a Chaquopy
build of GDAL. Rather than guess wrong silently, `requirements-android.txt`
deliberately excludes all five packages, and the three Flask routes that
need them (`/gis/upload`, `/gis/generate/pit-grade-map`,
`/gis/generate/resource-map` in `webapp/app.py`, plus Module 4B's
`/mre-targets/*` routes and the geological repository's own upload
route) catch `ImportError` around the call rather than crashing with a
raw `ModuleNotFoundError`/500 error. The `/gis` page itself (listing
projects/layers/maps) touches none of those five packages and works
identically on both platforms -- only generating a *new* map needs the
Desktop app.

**The exact same `ImportError` can also mean a real DESKTOP packaging
bug, not Android at all** -- confirmed directly, via a user's own
screenshot: a real Windows build showed "GIS Maps needs the Desktop
app -- this feature isn't available on Android" when uploading a real
zipped shapefile, while running the Desktop app itself. Root cause:
`pyogrio` (geopandas's own default file-reading engine since geopandas
1.0) and `rasterio` have no official PyInstaller hook in the installed
`pyinstaller-hooks-contrib` version (unlike `geopandas`/`fiona`/
`pyproj`/`shapely`, which do), so their own native GDAL/PROJ extension
modules and bundled DLLs were never reliably collected into the frozen
Windows build -- `desktop/launcher.spec` now runs `collect_all()` for
both as the fix. Separately, `webapp/app.py`'s `_import_error_message`
only blames "not available on Android" when `FIELDCAPTURE_PLATFORM`
(set to `"android"` only by `android/.../server_boot.py`) says so; on
Desktop, the same exception instead shows the real exception text and
calls it out as a packaging bug, so this specific confusion can't repeat
even if some OTHER native dependency gap shows up later. Verified by
`tests/test_real_pyinstaller_build.py`'s own real end-to-end shapefile
upload against a real frozen build (the exact gap
`test_real_pyinstaller_build_serves_a_real_page` alone never exercised,
since hitting `/` needs none of this).

### Supported vector formats: not ESRI Shapefile only

Direct user request: every upload path here must accept MapInfo files
(`.tab` and `.mif`/`.mid`) alongside ESRI Shapefiles, and must accept a
single/multi-part mix of a geometry (Polygon next to MultiPolygon, e.g.
a tenement boundary with a disjoint exclusion area, or a target split
across two separate alluvial splays) -- not reject it as "mixed".

Two real, distinct things were true here, found by testing rather than
assumed:

- **Reading a MapInfo file already worked, with zero code changes.**
  `inspect_vector_file` calls `geopandas.read_file`, which is GDAL/OGR-
  backed, and GDAL's own "MapInfo File" driver already handles both the
  native `.tab`/`.dat`/`.map`/`.id` bundle and the plain-text `.mif`/
  `.mid` interchange pair. Confirmed directly (`tests/test_gis.py`'s
  `test_inspect_vector_file_reads_mapinfo_files`) -- this was a real
  test of existing behaviour, not a fix.
- **The web upload routes had a real, confirmed gap**: after extracting
  an uploaded `.zip`, `/gis/upload` and the geological repository's own
  upload route both hardcoded looking for `*.shp` only
  (`shp_files = extract_dir.glob("*.shp"); if not shp_files: raise
  GisError(...)`) -- so a zipped MapInfo `.tab` bundle, which has no
  `.shp` inside at all, was wrongly rejected with "the uploaded zip has
  no .shp file in it" even though GDAL could read the `.tab` file
  perfectly well. Fixed with a shared `_find_extracted_vector_file`
  helper (`webapp/app.py`) that looks for `*.shp`, else `*.tab`, else
  `*.mif`, in that priority order -- used by both upload routes (they'd
  been carrying duplicated copies of the same zip-extraction logic).
- **`inspect_vector_file`'s own geometry-type check was too strict.**
  It used to reject any file whose features weren't all the exact same
  `geom_type` string, which wrongly caught the ordinary real-world case
  of a Polygon feature next to a MultiPolygon one in the same file --
  confirmed directly with a real geopandas-written shapefile mixing
  both, which round-trips as `{"Polygon", "MultiPolygon"}` from
  `gdf.geometry.geom_type`. Fixed via `_geometry_family`: `{Polygon,
  MultiPolygon}`, `{LineString, MultiLineString}`, and `{Point,
  MultiPoint}` are now recognised as the same underlying geometry's
  single- and multi-part forms, not an incompatible mix -- a genuinely
  incompatible mix (e.g. Point next to Polygon) is still rejected, per
  `tests/test_gis.py`'s own pre-existing
  `test_inspect_vector_file_rejects_mixed_geometry_types`.

This fix lives in the shared validation/upload layer (`core/gis.py`,
`webapp/app.py`), so it covers every module that goes through it, not
just the one it was first reported against:

- **Module 6 GIS Maps** (`/gis/upload`) -- fixed directly, as above.
- **Geological Repository** (its own upload route) -- fixed directly,
  as above; it had its own duplicated copy of the same zip-extraction
  bug.
- **Module 4B Geospatial MRE** -- has no upload route of its own at all
  (`webapp/app.py`'s `mre_target_new` only *lists* existing `gis_layers`
  rows with `purpose="block"` for the geologist to pick a target
  boundary from -- see `db/schema.sql`'s own comment on why it reuses
  Module 6's catalogue instead of a second upload mechanism), so it is
  covered automatically. Its own most safety-critical geometry use --
  `core/mre_geospatial.py`'s point-in-polygon pit filtering and 20m x
  20m block-grid generation, which decide which pits a resource
  estimate is even scoped to -- is additionally confirmed correct for a
  real, disjoint two-part MultiPolygon target boundary
  (`tests/test_mre_geospatial.py`'s
  `test_pits_in_boundary_and_block_grid_work_with_a_real_multipolygon_boundary`):
  pits in either part are kept, pits in the empty gap between the two
  parts are excluded, and the block grid only populates inside the
  parts, never the gap.

Also confirmed correct, with real rendered-map/real-GeoJSON tests, not
just assumed from the underlying libraries' reputations:

- `core/mapping.py`'s `generate_pit_grade_map` and `generate_resource_map`
  render real images with a MultiPolygon boundary/block layer and a
  MultiLineString contour layer respectively (`tests/test_mapping.py`) --
  geopandas/matplotlib's own `.plot()` already handles multi-part
  geometries the same as single-part ones.
- The live-map `.geojson` endpoint serializes a MultiPolygon boundary
  layer correctly (both disjoint parts present in the output)
  (`tests/test_webapp_gis.py`'s
  `test_live_map_geojson_serializes_a_multipolygon_boundary_layer_correctly`)
  -- shapely's own `__geo_interface__` protocol, which every GeoJSON-
  producing route here uses, already serializes multi-part geometries
  correctly.
- `generate_target_resource_map` (Module 4B's own map) was not
  separately re-tested with a multi-part fixture, since it shares the
  exact same `_load_layer_gdf`/`.plot()` machinery already proven above
  -- flagged here rather than silently assumed covered.

### Workflow

1. **Set the project's CRS once** (`/gis/epsg`): an EPSG code, e.g.
   `32621` for Puruni (UTM zone 21N, Guyana) or `32630` for Asunafu (UTM
   zone 30N, Ghana). `core/gis.py`'s `KNOWN_PROJECT_EPSG` suggests the
   right one for a recognised project name, but it is never assumed or
   silently defaulted -- a project with no EPSG code set simply can't
   generate a map or show pits on the live map yet, by design (a wrong
   guessed CRS would silently place every pit kilometres from where it
   actually is).
2. **Upload vector/raster layers** (`/gis/upload`): a zipped shapefile
   (`.shp`+`.shx`+`.dbf`+`.prj`+ optionally `.cpg` -- the full set a
   shapefile actually needs to be valid, not just the `.shp` alone) for
   boundary/geology/contour/block polygons, or a GeoTIFF/TIFF for raster
   imagery. Each upload is inspected (`inspect_vector_file`/
   `inspect_raster_file`) for a valid, present CRS and geometry type
   before being catalogued; files are stored exactly as uploaded under
   `<data dir>/gis_layers/<project>/`, never reprojected or rewritten on
   disk (`db/schema.sql`'s own comment on `gis_layers`) -- reprojection
   happens only in memory, at map-generation time, into the project's own
   EPSG code.
3. **Generate a pit-grade map** (`/gis/generate/pit-grade-map`,
   `core/mapping.generate_pit_grade_map`): drapes every fully-logged pit
   in the project onto the uploaded boundary/geology/imagery layers, each
   pit coloured by its own average-grade class (`classify_grades`,
   `GRADE_CLASS_COLORS`), with a legend, scale bar, and north arrow.
4. **Generate a resource/prospecting map**
   (`/gis/generate/resource-map`, `core/mapping.generate_resource_map`):
   the alluvial ore resource demarcation map, built from a geologist-
   supplied contour-line shapefile plus a chosen block's own alluvial
   block polygon (Module 4's own block), again with full cartographic
   dressing.

### CRS / EPSG codes

`KNOWN_PROJECT_EPSG` (`core/gis.py`) records the two real projects' own
verified EPSG codes, derived by actually reprojecting each project's
logged coordinates and checking the resulting latitude/longitude lands in
the real country (not assumed from the raw coordinate magnitude, which
can't distinguish UTM zones on its own):

| Project | EPSG | UTM zone | Country |
|---|---|---|---|
| Puruni 3 Blocks (J87-1) | 32621 | 21N | Guyana |
| ASUNAFU (Akrofufu) | 32630 | 30N | Ghana |

A new project supplied later will need its own EPSG code set explicitly
by the geologist (or added to `KNOWN_PROJECT_EPSG` once confirmed) --
never guessed from coordinate magnitude alone, since several UTM zones
can share similar-looking easting/northing ranges.

## Live pit-location map (cross-platform)

`/map` (`webapp/templates/live_map.html`) plots every logged pit plus the
project's own boundary layer (if uploaded) over a Google Satellite
basemap, using Leaflet.js -- vendored locally into
`webapp/static/vendor/leaflet/` so the map library itself needs no
network, only the satellite tile images do. Pit markers are coloured by
the same grade thresholds as Module 6's maps, with a popup showing each
pit's grade/status, so "anybody with access can see the status of the
pitting project in realtime" (the user's own requirement) without needing
the Desktop GIS stack at all.

This is the one Module 6-adjacent feature built to run on Android too,
specifically because it needs no `geopandas`/`pyproj`: `core/gis.py`'s
`utm_to_wgs84()` is a pure-Python inverse UTM-to-WGS84 transverse-Mercator
formula (Snyder, 1987), verified against `pyproj`'s own real PROJ-backed
transform to ~1e-9 degrees, used only for this one feature so the live
map's pit coordinates can be converted to lat/lon without the native GIS
dependencies.

**Two things flagged honestly, not glossed over:**
- The satellite imagery itself always needs internet -- tile images
  cannot be bundled offline at any reasonable size. With no connection,
  the page still renders every pit marker and the boundary on a plain
  background; only the satellite photo layer is missing.
- On Android, `MainActivity.java`'s navigation guard
  (`shouldOverrideUrlLoading`) only intercepts top-level page navigation,
  not sub-resource loads -- so it should not block the WebView's own
  requests for Leaflet's satellite tile images, which are sub-resource
  fetches, not page navigations. This is based on the documented Android
  `WebViewClient` API contract, not confirmed on a real device -- flagged
  the same way the rest of this project's Android-side claims are, per
  `docs/ANDROID_APP.md`'s own "what's verified vs. what needs a real
  device" distinction.

## Module 7 -- BI dashboard (cross-platform)

`/analytics` (`webapp/templates/analytics.html`, `core/dashboard.py`)
renders five chart types straight from Module 1-5's own data, needing
only `plotly` (pure Python, no C extension -- unlike Module 6's GIS
stack, this works on Android too, and is listed in both
`requirements.txt` and `requirements-android.txt`):

- **Lithology donut** (`build_lithology_donut`): share of logged interval
  thickness by lithology.
- **Grade trend** (`build_grade_trend`): pit-by-pit average grade over
  time.
- **Team KPI spider/radar** (`build_team_spider`): per-logger comparison
  across pits logged, average grade, washing throughput.
- **Washing KPI bar** (`build_washing_kpi_bar`): washed volume by team/
  logger, the "pit washing functionalities measurements based on output
  volumes" the user asked for.
- **3D significant intersections** (`build_significant_intercepts_3d`):
  Module 3's own intercepts plotted in 3D easting/northing/depth space,
  with an honestly-disclosed vertical exaggeration factor (real alluvial
  intercepts are a few metres deep against a survey grid spanning
  hundreds of metres; `aspectmode="manual"` + a computed, labelled "Nx
  vertical exaggeration" in the z-axis title, not a silently hidden
  distortion).

Chart colours/fonts/layout follow the `dataviz` skill's validated
categorical/sequential palettes and design rules (fixed hue order, one
axis, a legend for 2+ series, recessive gridlines) rather than Plotly's
own defaults. Plotly's JS bundle is extracted locally
(`plotly.offline.get_plotlyjs()`) into
`webapp/static/vendor/plotly.min.js` at build time, so the dashboard
needs no CDN and works fully offline on both platforms.

The user's request referenced "Tableau and Power BI functionalities" as
the kind of chart quality/variety wanted (donut, trend, spider, KPI, 3D)
-- this was read as a description of the desired output, not a literal
requirement to integrate those commercial products (which would also be
incompatible with this app's fully offline, embedded-Python
architecture on both platforms). Plotly was chosen specifically because
it delivers that same chart variety while staying cross-platform and
network-free.

## Attribute-based symbology and basemap outline contrast

Per the user's own explicit request: "all GIS layers or shapefiles or
vector or raster files must be visualized based on their attribute, as
aided by symbology and characterizations," and "their outline must
stand out when draped over the Google basemaps."

Two real, concrete gaps existed before this, found by reading the
actual route/template code rather than assumed:

1. The Live Map page's `.geojson` endpoint only ever included
   `purpose='boundary'` layers -- a geology/contour/block/other-purpose
   layer a geologist uploaded was completely invisible on that page,
   with no error anywhere (it simply never reached the response).
2. Every vector layer, wherever it DID render (the static maps AND, now,
   the live map), used one fixed colour per upload `purpose`
   (`core.mapping._PURPOSE_STYLE`) -- never by the layer's own real
   attribute data, and a single thin outline with no particular
   contrast guarantee against a visually busy satellite basemap.

### `core.mapping.pick_layer_symbology`

Picks ONE attribute column to symbolise a layer by -- the same idea
`classify_grades` already applies to pit grade, generalised to an
arbitrary uploaded shapefile/MapInfo file whose own attribute schema is
not known in advance. The heuristic (verified against real
geopandas-built fixtures in `tests/test_mapping.py`, not assumed):

- skips a bare feature-ID column (`fid`/`id`/`objectid`/`gid`/
  `shape_id`/`index`, case-insensitive) -- unique per feature,
  categorises nothing;
- a numeric column with at least two distinct real values ->
  **graduated**, 4 equal-interval classes over its own real min/max
  (equal-interval, not `classify_grades`'s own fixed domain-meaningful
  breaks, since an arbitrary uploaded attribute's own meaningful
  breakpoints cannot be known in advance the way 0.09 g/m³ is for
  grade);
- a text column with 2-12 distinct non-null values -> **categorical**,
  one colour per distinct value. More than 12 reads as closer to a
  free-text/ID field than a real category (an unreadable legend) and is
  skipped in favour of the next candidate column.
- nothing qualifies -> **fallback** to the existing purpose-based
  colour, never silently nothing.

Symbology is computed server-side in Python for BOTH the static maps
(`core.mapping.plot_layer_with_symbology`, used by
`generate_pit_grade_map`) and the live map (`live_map_data` embeds each
layer's own computed `SymbologyPlan` -- field, legend entries, and a
`class_index` per feature -- into the GeoJSON response's own top-level
`layers` list), so the two stay visually consistent rather than two
independently-maintained colour schemes.

### Outline "halo" contrast

Every vector layer's own outline is now drawn with a wide, light
stroke UNDERNEATH a narrower, saturated stroke on top (`core.mapping.
_plot_outline_with_halo` for the static maps; the same two-pass
casing-then-real-colour technique in `live_map.html`'s own Leaflet JS)
-- the standard cartographic technique for keeping an outline legible
against a visually busy or similarly-coloured basemap, instead of a
single thin line that can disappear into it. Verified by actually
rendering real fixtures for all three geometry families (Polygon,
LineString, Point) and checking the output, not assumed from the
library's own reputation -- a real bug was caught this way
(`LineCollection.set() got an unexpected keyword argument
'solid_capstyle'`, matplotlib's actual line-outline keyword is
`capstyle`, not `solid_capstyle`). Point layers are deliberately
skipped for the halo treatment -- a point marker's own dark edgecolor
already gives it enough contrast, and a halo around a 10px marker read
as visual noise, not help, when actually looked at.

### Raster layers

Leaflet cannot render an arbitrary GeoTIFF's own pixels without a tile
server -- NOT attempted here, a real scope limit, not a half-measure
dressed up as complete. What IS now shown: a raster layer's own extent,
reprojected to WGS84 (`rasterio.warp.transform_bounds`) and rendered as
a halo-outlined rectangle footprint, with a popup pointing the
geologist at the GIS Maps page's own static PNG export (which DOES
render the raster's real pixels, via `rasterio.plot.show`) for the full
image. Confirmed this is a real improvement over the prior state, which
had literally nothing for an uploaded raster on this page at all.

A new point/MultiPoint UPLOADED LAYER (as opposed to a pit) renders as
a small diamond marker -- deliberately a different shape from a pit's
own square marker, so the two are never confused on a map that shows
both.

## `requirements.txt` vs. `requirements-android.txt`

| Package | Desktop | Android | Why |
|---|---|---|---|
| `plotly` | yes | yes | pure Python, Module 7 |
| `geopandas`, `rasterio`, `shapely`, `fiona`, `pyproj`, `matplotlib` | yes | **no** | wrap GDAL/GEOS/PROJ native C libraries; no confirmed Chaquopy build path -- Module 6 |

Adding any of the five GIS packages to `requirements-android.txt` without
first confirming a real Chaquopy build succeeds would be worse than
leaving the boundary as documented here: the three guarded routes already
fail gracefully, but a native-extension build failure inside a Gradle/
Chaquopy pipeline is a much harder thing to diagnose after the fact than
a clear "Desktop-only" message at runtime.
