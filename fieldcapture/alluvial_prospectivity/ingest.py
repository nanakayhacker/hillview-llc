"""Receiving GIS uploads, inspecting them and checking them against the layer catalogue.

Uploads are stored exactly as received; zip archives are extracted beside them with path-traversal
protection.  Nothing is reprojected or rewritten on disk: reprojection to the model grid happens in
memory during the run.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from . import catalog

VECTOR_SUFFIXES = ('.shp', '.gpkg', '.geojson', '.json', '.tab', '.mif')
RASTER_SUFFIXES = ('.tif', '.tiff')
GEOM_FAMILY = {'Polygon': catalog.POLYGON, 'MultiPolygon': catalog.POLYGON, 'LineString': catalog.LINE,
               'MultiLineString': catalog.LINE, 'LinearRing': catalog.LINE, 'Point': catalog.POINT,
               'MultiPoint': catalog.POINT}


class IngestError(ValueError):
    pass


def slot_spec(role: str, slot: str, mode: str = 'alluvial') -> dict:
    cat = catalog.view(mode)
    table = cat.INPUT_SLOTS if role == 'input' else cat.TARGET_SLOTS
    for s in table:
        if s['key'] == slot:
            return s
    raise IngestError(f'Unknown {role} slot {slot!r}')


def safe_extract(zpath: Path, dest: Path):
    dest = dest.resolve()
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if not str(target).startswith(str(dest)):
                raise IngestError(f'Unsafe path in zip: {m.filename}')
        z.extractall(dest)
    for inner in list(dest.rglob('*.zip')):                   # nested zips (as in a packaged data delivery)
        sub = inner.with_suffix('')
        sub.mkdir(exist_ok=True)
        safe_extract(inner, sub)


def _find_datasets(folder: Path):
    vec = sorted(p for p in folder.rglob('*') if p.suffix.lower() in VECTOR_SUFFIXES and '__MACOSX' not in p.parts)
    ras = sorted(p for p in folder.rglob('*') if p.suffix.lower() in RASTER_SUFFIXES and '__MACOSX' not in p.parts)
    return vec, ras


def field_types(path, layer=None, fields=None, limit=60):
    """Detected kind of every attribute (numeric, integer, ordinal, categorical, multi-categorical) with its classes:
    shown on the Data page so a label column (e.g. 'Au', 'Au, Cu') is read as labels, not as failed numbers."""
    import pyogrio
    from .engine.attrtypes import describe, profile
    df = pyogrio.read_dataframe(path, layer=layer, read_geometry=False, columns=(fields or None) and list(fields)[:limit])
    out = {}
    for c in list(df.columns)[:limit]:
        p = profile(df[c].values, max_classes=20)
        out[str(c)] = dict(kind=p['kind'], text=describe(p), classes=p.get('classes', [])[:20],
                           suggested=p.get('suggested', []), order=p.get('order', []))
    return out


def inspect_vector(path: Path, layer: str | None = None) -> dict:
    import pyogrio
    info = pyogrio.read_info(path, layer=layer)
    crs = info.get('crs')
    gt = (info.get('geometry_type') or '').replace(' Z', '').replace(' M', '').replace('3D ', '')
    fields = [str(f) for f in info.get('fields', [])]
    dtypes = [str(t) for t in info.get('dtypes', [])]
    out = dict(kind='vector', geometry_type=gt, geometry=GEOM_FAMILY.get(gt, gt), crs=crs, epsg=_epsg(crs),
               n_features=int(info.get('features', -1)), fields=fields,
               numeric_fields=[f for f, t in zip(fields, dtypes) if t.startswith(('int', 'float', 'uint'))],
               bounds=[float(x) for x in info.get('total_bounds', [np.nan] * 4)])
    try:
        out['field_types'] = field_types(path, layer, fields)
    except Exception:  # noqa: BLE001 -- a profile is a convenience for the Data page
        out['field_types'] = {}
    if layer is None:
        try:
            out['layers'] = [l[0] for l in pyogrio.list_layers(path)]
        except Exception:
            out['layers'] = []
    if out['geometry_type'] in ('Unknown', '', 'None', 'GeometryCollection'):
        import geopandas as gpd
        g = gpd.read_file(path, layer=layer, max_features=500)
        fams = {GEOM_FAMILY.get(t, t) for t in g.geom_type.dropna().unique()}
        if len(fams) == 1:
            out['geometry'] = fams.pop(); out['geometry_type'] = '/'.join(sorted(g.geom_type.dropna().unique()))
        else:
            out['geometry'] = 'Mixed'
    return out


def inspect_raster(path: Path) -> dict:
    import rasterio
    with rasterio.open(path) as s:
        b = s.read(1, masked=True, out_shape=(min(s.height, 512), min(s.width, 512)))
        v = b.compressed()
        return dict(kind='raster', geometry=catalog.RASTER, crs=s.crs.to_wkt() if s.crs else None,
                    epsg=_epsg(s.crs), width=s.width, height=s.height, bands=s.count, dtype=s.dtypes[0],
                    nodata=s.nodata, res=[float(s.res[0]), float(s.res[1])], bounds=list(map(float, s.bounds)),
                    stats=dict(min=float(v.min()) if v.size else None, max=float(v.max()) if v.size else None,
                               mean=float(v.mean()) if v.size else None, valid_pct=float(100 * v.size / max(b.size, 1))))


def _epsg(crs):
    if crs is None:
        return None
    try:
        from pyproj import CRS
        c = CRS.from_user_input(crs)
        e = c.to_epsg(min_confidence=60)
        return int(e) if e else None
    except Exception:
        return None


def is_projected_metres(crs) -> bool:
    try:
        from pyproj import CRS
        c = CRS.from_user_input(crs)
        return c.is_projected and c.axis_info[0].unit_name in ('metre', 'meter')
    except Exception:
        return False


def receive(store, proj: dict, role: str, slot: str, file_storage, display_name: str | None = None) -> dict:
    """Save an uploaded file for a slot, inspect it, validate it and register it on the project."""
    spec = slot_spec(role, slot, proj.get('mode') or 'alluvial')
    fname = Path(file_storage.filename or 'upload').name
    suffix = fname.lower().rsplit('.', 1)[-1] if '.' in fname else ''
    if f'.{suffix}' not in ('.zip', '.gpkg', '.geojson', '.json', '.tif', '.tiff'):
        raise IngestError(f'{fname}: unsupported file type. Use a zipped shapefile/MapInfo, GeoPackage, GeoJSON or GeoTIFF.')
    if not spec.get('multi') and any(l['slot'] == slot and l['role'] == role for l in proj['layers']):
        raise IngestError(f'{spec["label"]} already has a layer; remove it first to replace it.')
    lid, d = store.new_layer_dir(proj['id'])
    up = d / 'upload'; up.mkdir()
    src = up / fname
    file_storage.save(src)
    data = d / 'data'; data.mkdir()
    try:
        if suffix == 'zip':
            safe_extract(src, data)
            vec, ras = _find_datasets(data)
        else:
            vec, ras = ([src], []) if suffix in ('gpkg', 'geojson', 'json') else ([], [src])
        want = spec['kind']
        if want == 'raster' or (want == 'any' and ras and not vec):
            if not ras:
                raise IngestError(f'{spec["label"]} needs a GeoTIFF raster; none found in {fname}.')
            path = ras[0]; info = inspect_raster(path)
        else:
            if not vec:
                raise IngestError(f'{spec["label"]} needs a vector layer (shapefile, GeoPackage, GeoJSON or MapInfo); none found in {fname}.')
            shp = [p for p in vec if p.suffix.lower() == '.shp']
            path = (shp or vec)[0]
            if path.suffix.lower() == '.shp':
                missing = [e for e in ('.shx', '.dbf') if not path.with_suffix(e).exists()
                           and not path.with_suffix(e.upper()).exists()]
                if missing:
                    raise IngestError(f'{path.name} is missing {", ".join(missing)} (zip all shapefile parts together).')
            info = inspect_vector(path)
            if spec['geometry'] not in ('Any', info['geometry']):
                raise IngestError(f'{spec["label"]} must be {spec["geometry"]} geometry; {path.name} is {info["geometry_type"]}.')
        if not info.get('crs'):
            raise IngestError(f'{path.name} has no coordinate reference system (.prj / embedded CRS). Add one and upload again.')
    except Exception:
        import shutil
        shutil.rmtree(d, ignore_errors=True)
        raise
    layer = dict(id=lid, role=role, slot=slot, name=display_name or path.stem, filename=fname,
                 path=str(path.relative_to(store.pdir(proj['id']))), info=info, settings=_default_settings(spec, info))
    try:
        write_preview(layer, store.pdir(proj['id']) / path.relative_to(store.pdir(proj['id'])), d)
    except Exception as e:                                   # a preview is a convenience, never a blocker
        layer['preview_error'] = str(e)
    proj['layers'].append(layer)
    store.save(proj)
    return layer


def _default_settings(spec, info):
    s = {}
    for a in spec.get('attributes', []):
        if a['type'] == 'field':
            guess = _guess_field(a['key'], info.get('fields', []))
            s[a['key']] = guess if a.get('required') else ''
        elif 'default' in a:
            s[a['key']] = a['default']
        elif a['type'] == 'choice':
            s[a['key']] = ('continuous' if info['kind'] == 'raster' else
                           {'Polygon': 'categorical', 'Line': 'distance', 'Point': 'distance'}.get(info['geometry'], a['choices'][0]))
        else:
            s[a['key']] = ''
    return s


_GUESS = {'lith_attr': ['group', 'lithology', 'lith', 'unit', 'formation', 'rock'],
          'elev_attr': ['elev', 'elevation', 'contour', 'z', 'height', 'altitude'],
          'value_attr': ['f4', 'grade', 'au', 'au_ppb', 'au_ppb_ina', 'value', 'au_gpm3', 'g_m3']}


def _guess_field(key, fields):
    low = {f.lower(): f for f in fields}
    for cand in _GUESS.get(key, []):
        if cand in low:
            return low[cand]
    for cand in _GUESS.get(key, []):
        for f in fields:
            if cand in f.lower():
                return f
    return fields[0] if fields else ''


def write_preview(layer: dict, path: Path, d: Path):
    """A light WGS84 preview for the data map: simplified GeoJSON for vectors, a PNG overlay for rasters."""
    if layer['info']['kind'] == 'vector':
        import geopandas as gpd
        g = gpd.read_file(path, max_features=4000)
        g = g[g.geometry.notna()].to_crs(4326)
        tol = max(g.total_bounds[2] - g.total_bounds[0], g.total_bounds[3] - g.total_bounds[1]) / 1500
        if layer['info']['geometry'] != catalog.POINT:
            g['geometry'] = g.geometry.simplify(tol)
        keep = [c for c in g.columns if c != 'geometry'][:8]
        g = g[keep + ['geometry']]
        for c in keep:
            g[c] = g[c].astype(str)
        (d / 'preview.geojson').write_text(g.to_json(), encoding='utf-8')
    else:
        import rasterio
        from rasterio.warp import transform_bounds
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import cm
        from PIL import Image
        with rasterio.open(path) as s:
            scale = max(s.width, s.height) / 600
            a = s.read(1, masked=True, out_shape=(max(1, int(s.height / max(scale, 1))), max(1, int(s.width / max(scale, 1)))))
            b = transform_bounds(s.crs, 'EPSG:4326', *s.bounds)
        v = a.compressed()
        lo, hi = (np.percentile(v, [2, 98]) if v.size else (0, 1))
        rgba = (cm.viridis(np.clip((a.filled(lo) - lo) / (hi - lo + 1e-12), 0, 1)) * 255).astype('uint8')
        rgba[..., 3] = np.where(a.mask, 0, 200)
        Image.fromarray(rgba).save(d / 'preview.png')
        (d / 'preview.json').write_text(json.dumps(dict(bounds=[[b[1], b[0]], [b[3], b[2]]])), encoding='utf-8')


# ----------------------------------------------------------------------------------------------------
# Project readiness
# ----------------------------------------------------------------------------------------------------
def check_project(proj: dict) -> dict:
    """Return {'ready': bool, 'errors': [...], 'warnings': [...], 'epsg': int|None}."""
    errors, warnings = [], []
    L = proj['layers']
    mode = proj.get('mode') or 'alluvial'
    cat = catalog.view(mode)
    has = lambda role, slot: [l for l in L if l['role'] == role and l['slot'] == slot]
    for s in cat.INPUT_SLOTS:
        if s.get('required') and not has('input', s['key']):
            errors.append(f'Input "{s["label"]}" ({s["kind"]} {s["geometry"]}) is required.')
    if not has('input', 'contours') and not has('input', 'dem'):
        errors.append('Terrain is required: upload either topographic contours (vector lines) or a DEM (raster).')
    if mode == 'sourcetrap':
        if not has('target', 'samples'):
            errors.append('At least one gold evidence sample layer (points with a gold value) is required.')
    elif not any(l['role'] == 'target' for l in L):
        errors.append('At least one target layer is required (pits, geochemistry, known zones or a target raster).')
    for l in L:
        spec = slot_spec(l['role'], l['slot'], mode)
        for a in spec.get('attributes', []):
            v = l['settings'].get(a['key'])
            if a.get('required') and (v is None or v == ''):
                errors.append(f'{l["name"]}: set "{a["label"]}".')
            if a['type'] == 'field' and v and v not in l['info'].get('fields', []):
                errors.append(f'{l["name"]}: attribute {v!r} is not in the layer.')
            elif (a['type'] == 'field' and v and a['key'] in ('value_attr', 'elev_attr') and l['slot'] != 'zones'
                  and l['role'] == 'target' and l['slot'] in ('pits', 'geochem')
                  and (l['info'].get('field_types') or {}).get(v, {}).get('kind') in ('categorical', 'multi-categorical', 'ordinal')):
                ft = l['info']['field_types'][v]
                pc = l['settings'].get('positive_classes') or '; '.join(ft.get('suggested') or [])
                warnings.append(f'{l["name"]}: attribute {v!r} is {ft["text"]}. Positive records: '
                                f'{"labels " + pc if ft["kind"] != "ordinal" else "classes from " + (pc or "the second lowest")}'
                                f' (change "Positive classes" to choose others).')
            elif (a['type'] == 'field' and v and a['key'] in ('value_attr', 'elev_attr') and l['slot'] != 'zones'
                  and l['info'].get('numeric_fields') is not None and v not in l['info']['numeric_fields']):
                warnings.append(f'{l["name"]}: attribute {v!r} is stored as text. Entries such as "<0.005" are read as '
                                f'censored results; entries that are not numbers (e.g. "NS", "Au") are skipped and '
                                f'counted in the run log.')
        if l['slot'] == 'extra' and l['settings'].get('treatment') == 'categorical' and l['info']['kind'] == 'vector' \
                and not l['settings'].get('value_attr'):
            errors.append(f'{l["name"]}: categorical polygons need an attribute.')
    epsgs = {l['info'].get('epsg') for l in L if l['info'].get('epsg')}
    target = proj['params'].get('epsg') or None
    if not target:
        proj_epsgs = [e for e in epsgs if is_projected_metres(f'EPSG:{e}')]
        target = max(set(proj_epsgs), key=proj_epsgs.count) if proj_epsgs else None
    if not target:
        errors.append('No projected CRS in metres found: set the EPSG code on the parameters page.')
    elif not is_projected_metres(f'EPSG:{target}'):
        errors.append(f'EPSG:{target} is not a projected CRS in metres.')
    if len(epsgs) > 1:
        warnings.append(f'Layers use different CRSs ({", ".join("EPSG:%s" % e for e in sorted(epsgs))}); '
                        f'all are reprojected to EPSG:{target} for modelling.')
    if mode != 'sourcetrap' and not has('input', 'spi') and L:
        warnings.append('No SPI raster: stream power will be derived from the DEM.')
    if mode != 'sourcetrap' and not has('input', 'sti') and L:
        warnings.append('No STI raster: sediment transport will be derived from the DEM.')
    if not has('input', 'streams') and L:
        warnings.append('No stream layer: streams will be derived from flow accumulation.')
    if mode == 'hardrock' and not has('input', 'structures') and L:
        warnings.append('No faults / lineaments layer: structures are the main control on hard-rock gold, so the model '
                        'will rely on lithology, contacts and terrain only.')
    if mode == 'sourcetrap' and L:
        if not has('input', 'geology') and not has('input', 'prior'):
            warnings.append('No geology and no favourability raster: the plausibility prior is neutral, so the source '
                            'zones rest on the samples and terrain alone.')
        if not has('input', 'structures'):
            warnings.append('No faults / lineaments layer: the plausibility prior uses lithology, contacts and terrain only.')
        n_occ = len(has('target', 'occurrences'))
        if not n_occ and not has('target', 'zones'):
            warnings.append('No known occurrences or zones: the source zones cannot be checked against known gold.')
    if not has('input', 'boundary') and L:
        warnings.append('No boundary layer: the geology outline is used as the property boundary.' if mode != 'sourcetrap' else
                        'No boundary layer: the geology outline, else the extent of the samples, is the area of interest.')
    return dict(ready=not errors, errors=errors, warnings=warnings, epsg=target)
