# GIS/plotting review notes

A review of this app's own geospatial plotting, shapefile visualization,
and drillhole-trace rendering, done after reading GeoChem Explorer's
public 179-page User Guide (a closed-source hard-rock drillhole/
geochemistry desktop tool) purely as plain-English inspiration for how it
describes handling the same concepts -- 3D scene navigation, layer trees,
colour-by-attribute, pit-shell visualization. GeoChem Explorer's own
source is not distributed and its licence forbids reverse-engineering/
decompiling/repackaging it, so nothing here was built from its code or
assets; every change below is an original, independently-designed
FieldCapture feature, scoped to this app's own alluvial-gold domain and
its existing architecture (`docs/GIS_MAPPING.md`, `core/drillhole_3d.py`,
`core/geomodel_3d.py`).

## What this review changed

- **`core/drillhole_3d.py` / `drillhole_3d.html`** -- a `color_by` toggle
  (`lithology` / `grade`), matching the colour-by-attribute idea already
  offered on the block-model-3D page. Reuses the SAME discrete grade-class
  palette (`core.mapping.GRADE_CLASS_COLORS`/`DEFAULT_GRADE_BREAKS_G_M3`)
  as `live_map.html` and the static GIS maps, not a second, divergent
  palette -- a grade value reads the same colour on every page that shows
  one.
- **`live_map.html`** -- a client-side layer-opacity slider (Leaflet
  `setStyle`/`setOpacity`, no server round-trip) so an uploaded layer can
  be faded to see the pit points or satellite imagery underneath it, and a
  "Download GeoJSON" button that Blob-saves the exact JSON already
  fetched and rendered on screen (no second fetch that could disagree with
  what's displayed).

## What was considered and deliberately deferred

Surfaced honestly rather than silently dropped -- each of these is a real
gap, not a hidden one, and none of them is a small fix:

- **No real raster tile rendering on the live map.** Leaflet cannot render
  an arbitrary GeoTIFF's own pixels without a tile server. The live map
  shows a raster layer's reprojected extent as a footprint rectangle only
  (see `docs/GIS_MAPPING.md`'s own "Raster layers" section); the real
  pixels are only ever shown via the GIS Maps page's static PNG export
  (`rasterio.plot.show`). Serving real raster tiles from an offline,
  single-device Flask app would need an embedded tile server (e.g.
  on-the-fly XYZ tile generation from the GeoTIFF) -- a genuinely new
  subsystem, not a template tweak, and out of scope for this review.
- **No live layer-tree / show-hide toggle on `gis.html`.** That page's
  workflow is still "upload, then regenerate a static map image" -- there
  is no per-layer checkbox to turn a layer on/off and re-render without a
  full regenerate. `live_map.html` already has a *legend*, but not an
  interactive layer tree either (every fetched layer is always shown,
  opacity aside). Adding one would mean turning the static-PNG workflow
  into a live interactive canvas -- a substantially larger change than
  this review's scope.
- **No LOD/decimation behind the 3D pages' hard count caps.**
  `drillhole_3d.html` and `mre_target_block_model_3d.html` both cap how
  much they render at once (`DRILLHOLE_3D_DEFAULT_PIT_LIMIT`,
  `BLOCK_MODEL_3D_DEFAULT_BLOCK_LIMIT` in `webapp/app.py`) rather than
  decimating/simplifying geometry to show everything at a coarser level
  of detail. The cap is a deliberate, disclosed limit (the page tells the
  geologist it truncated and lets them pick a subset) -- not a silent
  truncation -- but it is still a real ceiling on how much one page can
  show at once, not a scalable LOD system.

None of the three above block any existing workflow -- they're the
honest list of "what a more mature desktop GIS/drillhole tool offers that
this one doesn't yet," not a promise to build them next.
