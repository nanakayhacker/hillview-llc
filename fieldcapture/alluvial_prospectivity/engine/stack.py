"""Stage 1: build the model grid, the input stack and the target layer from whatever layers the project has.

Heuristics applied here (numbered as in the modelling brief):
  H2  stream flow from high to low contours: DEM -> depression filling -> D8 flow, accumulation, HAND
  H3  every layer on one grid; inputs and target written to separate files
  H4  blanks written as the fill sentinel, masked before any calculation, gap-filled; never reach a model
  H5  discretised lithological contacts and proximity zones (also used as WofE evidence classes)
  H6  stream energy from SPI (or SPI derived from the DEM)
  H7  material flow from STI (or STI derived from the DEM), contact-sourced load, trap score
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import catalog
from .hydro import FlowNet, priority_flood

MAX_CELLS = 4_000_000
MAX_UNITS_ONEHOT = 12
MAX_CONTACT_PAIRS = 6

FEATURE_DOC = {
    'dem': ('Terrain', 'Elevation (m) from the contours or DEM'),
    'slope': ('Terrain', 'Slope (degrees)'),
    'curvature': ('Terrain', 'Laplacian curvature (positive = concave, collecting)'),
    'tpi': ('Terrain', 'Topographic position index (cell minus neighbourhood mean)'),
    'log_facc': ('Flow', 'log10 contributing area (m2), D8 flow high to low'),
    'hand': ('Flow', 'Height above the drainage the cell flows to (m)'),
    'dist_stream': ('Flow', 'Distance to the nearest stream (m)'),
    'dist_contact': ('Contacts', 'Distance to the nearest lithological contact (m)'),
    'flowdist_contact': ('Contacts', 'Flow-path distance downslope from the nearest upslope contact (m)'),
    'contact_upslope': ('Contacts', '1 = a contact lies upslope along the flow path'),
    'log_spi': ('Stream energy (SPI)', 'log10 stream power index'),
    'spi_drop': ('Stream energy (SPI)', 'Drop in log SPI from the main upstream donor (energy loss)'),
    'log_sti': ('Material flow (STI)', 'log(1 + sediment transport index)'),
    'sti_dep': ('Material flow (STI)', 'Drop in log STI from the main upstream donor (deposition)'),
    'source_load': ('Material flow (STI)', 'Contact proximity x STI accumulated downslope (contact-sourced load)'),
    'trap_score': ('Trap', 'Geometric mean of percentile(spi_drop, sti_dep, flow) x contact proximity'),
    'dist_structure': ('Structure', 'Distance to the nearest fault / lineament (m)'),
}


@dataclass
class Grid:
    x0: float
    y1: float
    W: int
    H: int
    cell: float
    epsg: int

    @property
    def transform(self):
        from rasterio.transform import from_origin
        return from_origin(self.x0, self.y1, self.cell, self.cell)

    def centres(self):
        return np.meshgrid(self.x0 + self.cell * (np.arange(self.W) + .5), self.y1 - self.cell * (np.arange(self.H) + .5))

    def rasterize(self, shapes, fill=0, all_touched=False, dtype='float32'):
        from rasterio import features
        shapes = [(g, v) for g, v in shapes if g is not None and not g.is_empty]
        if not shapes:
            return np.full((self.H, self.W), fill, dtype)
        return features.rasterize(shapes, out_shape=(self.H, self.W), transform=self.transform, fill=fill,
                                  all_touched=all_touched, dtype=dtype)

    def resample(self, path, resampling='average', band=1):
        import rasterio
        from rasterio.warp import reproject, Resampling
        dst = np.full((self.H, self.W), np.nan, 'float32')
        with rasterio.open(path) as s:
            reproject(rasterio.band(s, band), dst, dst_transform=self.transform, dst_crs=f'EPSG:{self.epsg}',
                      src_nodata=s.nodata, dst_nodata=np.nan, resampling=getattr(Resampling, resampling))
        return dst.astype(float)

    def rowcol(self, x, y):
        c = np.floor((np.asarray(x) - self.x0) / self.cell).astype(int)
        r = np.floor((self.y1 - np.asarray(y)) / self.cell).astype(int)
        return r, c

    def to_json(self):
        return dict(x0=self.x0, y1=self.y1, W=self.W, H=self.H, cell=self.cell, epsg=self.epsg)


class StackError(ValueError):
    pass


def _read_vector(path, epsg):
    import geopandas as gpd, shapely
    g = gpd.read_file(path)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    g['geometry'] = shapely.force_2d(g.geometry.values)
    if g.crs is None:
        raise StackError(f'{Path(path).name} has no CRS')
    return g.to_crs(epsg) if g.crs.to_epsg() != epsg else g


def _write_tif(path, grid: Grid, bands, names, fill, dtype='float32'):
    import rasterio
    with rasterio.open(path, 'w', driver='GTiff', height=grid.H, width=grid.W, count=len(bands), dtype=dtype,
                       crs=f'EPSG:{grid.epsg}', transform=grid.transform, nodata=fill, compress='deflate',
                       tiled=grid.W >= 256 and grid.H >= 256) as d:
        for k, (b, n) in enumerate(zip(bands, names), 1):
            d.write(np.asarray(b).astype(dtype), k); d.set_band_description(k, n)


def _qclass(a, n):
    e = np.unique(np.quantile(a, np.linspace(0, 1, n + 1)[1:-1]))
    return np.searchsorted(e, a, side='right').astype(np.int16), e


def build_stack(layers: list[dict], params: dict, epsg: int, pdir: Path, work: Path, fill: float | None = None,
                log=print) -> dict:
    """Build the stack for a project.  `layers` are project layer records (paths relative to `pdir`)."""
    import shapely
    from scipy import ndimage
    from scipy.interpolate import griddata
    from rasterio.fill import fillnodata

    fill = float(params['fill'] if fill is None else fill)
    cell = float(params['cell'])
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    P = lambda l: Path(pdir) / l['path']
    inp = lambda slot: [l for l in layers if l['role'] == 'input' and l['slot'] == slot]
    notes, sources = [], {}

    # ---------------------------------------------------------------- read vectors
    geo_l = inp('geology')[0] if inp('geology') else None
    geo = _read_vector(P(geo_l), epsg) if geo_l else None
    lith = geo_l['settings']['lith_attr'] if geo_l else None
    if geo is not None:
        geo = geo[geo[lith].notna()].copy(); geo[lith] = geo[lith].astype(str)

    # ---------------------------------------------------------------- extent and grid (H3)
    if inp('boundary'):
        bnd = _read_vector(P(inp('boundary')[0]), epsg).union_all(); sources['boundary'] = 'boundary layer'
    elif geo is not None:
        bnd = geo.union_all(); sources['boundary'] = 'geology outline'
    else:
        raise StackError('Need a boundary or geology layer to define the extent')
    bnd = shapely.make_valid(bnd)
    minx, miny, maxx, maxy = bnd.bounds
    x0, y1 = np.floor(minx / cell) * cell, np.ceil(maxy / cell) * cell
    W, H = int(np.ceil((maxx - x0) / cell)), int(np.ceil((y1 - miny) / cell))
    if W * H > MAX_CELLS:
        raise StackError(f'The grid would have {W * H:,} cells ({W} x {H}); increase the cell size '
                         f'(about {cell * np.sqrt(W * H / MAX_CELLS):.0f} m keeps it under {MAX_CELLS:,}).')
    grid = Grid(float(x0), float(y1), W, H, cell, int(epsg))
    XX, YY = grid.centres()
    prop = grid.rasterize([(bnd, 1)], fill=0, dtype='uint8').astype(bool)
    log(f'Grid {W} x {H} cells of {cell:g} m; {prop.sum():,} cells inside the property '
        f'({prop.sum() * cell * cell / 1e4:,.1f} ha).')

    feat, ev, ev_labels = {}, {}, {}
    base = {}

    # ---------------------------------------------------------------- geology and contacts (H5)
    contact_any = np.zeros((H, W), bool); dist_contact = None; groups = []; gcode = {}
    if geo is not None:
        area = geo.dissolve(lith).area.sort_values(ascending=False)
        groups = list(area.index); gcode = {g: i + 1 for i, g in enumerate(groups)}
        order = geo.area.sort_values(ascending=False).index            # smaller, intrusive units burnt in last
        geol = grid.rasterize([(geo.geometry[i], gcode[geo[lith][i]]) for i in order], fill=0, dtype='int32')
        overlap = (geo.area.sum() - geo.union_all().area) / 1e4
        if overlap > 0.01:
            notes.append(f'Geology polygons overlap by {overlap:.1f} ha; smaller units take precedence.')
        base['geology_code'] = geol.astype(float)
        onehot = groups[:MAX_UNITS_ONEHOT]
        for g in onehot:
            feat[f'geol_{gcode[g]}'] = (geol == gcode[g]).astype(float)
            FEATURE_DOC[f'geol_{gcode[g]}'] = ('Lithology', f'1 = {g}')
        if len(groups) > MAX_UNITS_ONEHOT:
            feat['geol_other'] = np.isin(geol, [gcode[g] for g in groups[MAX_UNITS_ONEHOT:]]).astype(float)
            FEATURE_DOC['geol_other'] = ('Lithology', 'Units outside the 12 largest')
        ev['geology'] = np.maximum(geol - 1, 0).astype(np.int16)
        ev_labels['geology'] = groups
        diss = geo.dissolve(lith)
        pairs = []
        for i, a in enumerate(groups):
            for b in groups[i + 1:]:
                ln = diss.loc[a].geometry.boundary.intersection(diss.loc[b].geometry.buffer(max(1.0, cell / 20)))
                if not ln.is_empty and ln.length > 0:
                    pairs.append((f'{a} | {b}', ln))
        pairs.sort(key=lambda t: -t[1].length)
        contact_lines = []
        for k, (name, ln) in enumerate(pairs):
            m = grid.rasterize([(ln, 1)], fill=0, all_touched=True, dtype='uint8').astype(bool)
            contact_any |= m
            contact_lines.append(dict(contact=name, length_km=round(ln.length / 1000, 3), geometry=ln))
            if k < MAX_CONTACT_PAIRS:
                feat[f'dist_c{k + 1}'] = ndimage.distance_transform_edt(~m) * cell
                FEATURE_DOC[f'dist_c{k + 1}'] = ('Contacts', f'Distance to the {name} contact (m)')
            notes.append(f'Contact {name}: {ln.length / 1000:.2f} km')
        if contact_lines:
            import geopandas as gpd
            gpd.GeoDataFrame(contact_lines, crs=epsg).to_file(work / 'contacts.gpkg')
            dist_contact = ndimage.distance_transform_edt(~contact_any) * cell
        else:
            notes.append('Only one lithological unit: no contacts.')
        base['contact'] = contact_any.astype(float)

    # ---------------------------------------------------------------- terrain (H2)
    if inp('dem'):
        dem = grid.resample(P(inp('dem')[0]), 'bilinear'); sources['dem'] = 'DEM raster'
    else:
        cl = inp('contours')[0]; cont = _read_vector(P(cl), epsg); ea = cl['settings']['elev_attr']
        cont = cont[np.isfinite(cont[ea].astype(float))]
        xy = shapely.get_coordinates(cont.geometry.values)
        z = np.repeat(cont[ea].astype(float).values, shapely.get_num_coordinates(cont.geometry.values))
        if len(xy) > 600_000:                                       # thin very dense contour sets
            k = int(np.ceil(len(xy) / 600_000)); xy, z = xy[::k], z[::k]
            notes.append(f'Contour vertices thinned 1 in {k} for interpolation.')
        dem = griddata(xy, z, (XX, YY), method='linear')
        sources['dem'] = f'contours ({len(xy):,} vertices, attribute {ea})'
    blank_dem = ~np.isfinite(dem)
    if blank_dem.all():
        raise StackError('The terrain layer does not cover the property.')
    if blank_dem.any():
        _, (ri, ci) = ndimage.distance_transform_edt(blank_dem, return_indices=True)
        dem = dem[ri, ci]
    base['dem_m'] = np.where(blank_dem, np.nan, dem)

    # streams
    if inp('streams'):
        streams = _read_vector(P(inp('streams')[0]), epsg)
        stream = grid.rasterize([(g, 1) for g in streams.geometry], fill=0, all_touched=True, dtype='uint8').astype(bool)
        sources['streams'] = f'stream layer ({streams.length.sum() / 1000:.1f} km)'
        fn = FlowNet(priority_flood(dem - params['stream_burn_m'] * stream), cell)
        facc = fn.accumulate(np.ones((H, W)))
    else:
        fn = FlowNet(priority_flood(dem), cell)
        facc = fn.accumulate(np.ones((H, W)))
        stream = (facc * cell * cell / 1e4 >= params['stream_threshold_ha']) & prop
        sources['streams'] = f'derived from flow accumulation >= {params["stream_threshold_ha"]} ha'
        import geopandas as gpd
        from rasterio import features as rfeat
        shp = [shapely.geometry.shape(s) for s, v in rfeat.shapes(stream.astype('uint8'), mask=stream, transform=grid.transform)]
        if shp:
            gpd.GeoDataFrame(geometry=shp, crs=epsg).to_file(work / 'derived_streams.gpkg')
    base['stream'] = stream.astype(float)
    log(f'Flow routing: {len(fn.levels)} flow levels; streams from {sources["streams"]}.')
    dist_stream = ndimage.distance_transform_edt(~stream) * cell
    hand = fn.height_above(dem, stream)
    md = fn.main_donor(facc)
    gy, gx = np.gradient(dem, cell)
    slope_rad = np.arctan(np.hypot(gx, gy))
    win = max(3, int(round(params['tpi_window_m'] / cell)) | 1)
    feat.update({'dem': dem, 'slope': np.degrees(slope_rad),
                 'curvature': -ndimage.laplace(ndimage.gaussian_filter(dem, 1.0)) / cell ** 2 * 100,
                 'tpi': dem - ndimage.uniform_filter(dem, win),
                 'log_facc': np.log10(facc * cell ** 2), 'hand': hand, 'dist_stream': dist_stream})

    # ---------------------------------------------------------------- SPI / STI (H6, H7)
    a_spec = facc * cell                                           # specific catchment area (m2 per m width)
    tanb = np.maximum(np.tan(slope_rad), 1e-4); sinb = np.maximum(np.sin(slope_rad), 1e-4)
    gap = {}

    def gapfill(a, name):
        valid = np.isfinite(a)
        blanks = int((~valid & prop).sum())
        if blanks == 0:
            return a, np.zeros_like(valid), blanks
        maxd = max(1, int(params['gapfill_m'] / cell))
        out = fillnodata(np.where(valid, a, 0).astype('float32'), mask=valid.astype('uint8'),
                         max_search_distance=maxd, smoothing_iterations=0).astype(float)
        far = ~valid & ~ndimage.binary_dilation(valid, iterations=maxd)
        out[far] = np.median(a[valid]) if valid.any() else 0.0
        return out, ~valid, blanks

    blanks_before = {}
    for key, derived in (('spi', a_spec * tanb), ('sti', (a_spec / 22.13) ** 0.6 * (sinb / 0.0896) ** 1.3)):
        if inp(key):
            raw = grid.resample(P(inp(key)[0]), 'average'); sources[key] = f'{key.upper()} raster'
            base[key] = raw
            filled, g, nb = gapfill(raw, key); gap[key] = g & prop; blanks_before[key] = nb
            if nb:
                notes.append(f'{key.upper()}: {nb:,} blank cells inside the property were filled from neighbours '
                             f'(<= {params["gapfill_m"]:g} m) and flagged.')
            val = filled
        else:
            val = derived; sources[key] = f'derived from the DEM'; gap[key] = np.zeros((H, W), bool)
            base[key] = val
        if key == 'spi':
            spi = np.maximum(val, 0)
        else:
            sti = np.maximum(val, 0)

    log_spi, log_sti = np.log10(spi + 1e-5), np.log1p(sti)

    def donor_diff(a):
        af = a.ravel(); out = np.zeros(H * W); has = md >= 0
        out[has] = af[md[has]] - af[has]
        return out.reshape(H, W)
    spi_drop, sti_dep = donor_diff(log_spi), donor_diff(log_sti)
    if dist_contact is not None:
        prox = np.exp(-dist_contact / params['contact_scale_m'])
        dfc = fn.flow_distance_from(contact_any)
        feat.update({'dist_contact': dist_contact, 'flowdist_contact': np.where(np.isfinite(dfc), dfc, np.nanmax(np.where(np.isfinite(dfc), dfc, 0)) + 1000),
                     'contact_upslope': np.isfinite(dfc).astype(float)})
    else:
        prox = np.ones((H, W))
    sti_n = np.clip(sti / (np.percentile(sti[prop], 99) + 1e-12), 0, 1)
    pct = lambda a: (np.argsort(np.argsort(a.ravel())) / (a.size - 1)).reshape(a.shape)
    feat.update({'log_spi': log_spi, 'spi_drop': spi_drop, 'log_sti': log_sti, 'sti_dep': sti_dep,
                 'source_load': np.log1p(fn.accumulate(prox * sti_n)),
                 'trap_score': (pct(spi_drop) * pct(sti_dep) * pct(np.log(facc)) * prox) ** 0.25})

    # ---------------------------------------------------------------- structures and extra layers
    if inp('structures'):
        st = _read_vector(P(inp('structures')[0]), epsg)
        m = grid.rasterize([(g, 1) for g in st.geometry], fill=0, all_touched=True, dtype='uint8').astype(bool)
        feat['dist_structure'] = ndimage.distance_transform_edt(~m) * cell
    for i, l in enumerate(inp('extra')):
        tag = f'x{i + 1}'
        treat = l['settings'].get('treatment', 'continuous'); name = l['name']
        if l['info']['kind'] == 'raster':
            if treat == 'categorical':
                a = grid.resample(P(l), 'mode'); vals = np.unique(a[np.isfinite(a) & prop])[:MAX_UNITS_ONEHOT]
                for v in vals:
                    feat[f'{tag}_{int(v)}'] = (a == v).astype(float)
                    FEATURE_DOC[f'{tag}_{int(v)}'] = ('Extra', f'{name} = {v:g}')
                ev[f'{tag}_class'] = np.searchsorted(vals, np.where(np.isfinite(a), a, vals[0])).clip(0, len(vals) - 1).astype(np.int16)
                ev_labels[f'{tag}_class'] = [f'{name} = {v:g}' for v in vals]
            else:
                a = grid.resample(P(l), 'average'); base[tag] = a.copy()
                a, g, nb = gapfill(a, tag)
                if nb: notes.append(f'{name}: {nb:,} blank cells gap-filled.')
                feat[tag] = a; FEATURE_DOC[tag] = ('Extra', f'{name} (raster value)')
        else:
            g = _read_vector(P(l), epsg)
            if treat == 'categorical' and l['settings'].get('value_attr'):
                att = l['settings']['value_attr']; cats = list(g[att].astype(str).value_counts().index[:MAX_UNITS_ONEHOT])
                codes = {c: k + 1 for k, c in enumerate(cats)}
                a = grid.rasterize([(geom, codes.get(str(v), 0)) for geom, v in zip(g.geometry, g[att])], fill=0, dtype='int32')
                for c in cats:
                    feat[f'{tag}_{codes[c]}'] = (a == codes[c]).astype(float)
                    FEATURE_DOC[f'{tag}_{codes[c]}'] = ('Extra', f'{name}: {att} = {c}')
                ev[f'{tag}_class'] = a.astype(np.int16); ev_labels[f'{tag}_class'] = ['(none)'] + cats
            elif treat == 'density' and l['info']['geometry'] == catalog.POINT:
                r, c = grid.rowcol(g.geometry.x.values, g.geometry.y.values)
                ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
                cnt = np.zeros((H, W)); np.add.at(cnt, (r[ok], c[ok]), 1)
                feat[tag] = ndimage.gaussian_filter(cnt, sigma=max(1, 100 / cell)) * 1e4 / cell ** 2
                FEATURE_DOC[tag] = ('Extra', f'{name}: point density (per ha, ~100 m kernel)')
            else:
                m = grid.rasterize([(geom, 1) for geom in g.geometry], fill=0, all_touched=True, dtype='uint8').astype(bool)
                feat[tag] = ndimage.distance_transform_edt(~m) * cell
                FEATURE_DOC[tag] = ('Extra', f'Distance to {name} (m)')

    # ---------------------------------------------------------------- sentinel bookkeeping (H4)
    def no_collision(name, a):
        v = a[np.isfinite(a)]
        if np.any(v == fill):
            raise StackError(f'{name} holds a genuine {fill:g} value; choose another fill value.')

    blanks = {}
    for k, a in base.items():
        no_collision(k, a); blanks[k] = int((~np.isfinite(a) & prop).sum())
    _write_tif(work / 'base_stack.tif', grid, [np.where(prop & np.isfinite(a), a, fill) for a in base.values()],
               list(base), fill)
    for k, a in feat.items():
        if not np.all(np.isfinite(a[prop])):
            raise StackError(f'{k} has blank cells after gap filling')
        no_collision(k, a[prop])
    names = list(feat)
    _write_tif(work / 'input_stack.tif', grid, [np.where(prop, feat[k], fill) for k in names], names, fill)

    # ---------------------------------------------------------------- evidence classes for WofE (H5)
    nb = int(params['wofe_classes'])
    bands = catalog.parse_number_list(params['contact_bands'])
    if dist_contact is not None:
        ev['contact_band'] = np.digitize(dist_contact, bands).astype(np.int16)
        lab = [f'<={bands[0]:g} m'] + [f'{a:g}-{b:g} m' for a, b in zip(bands[:-1], bands[1:])] + [f'>{bands[-1]:g} m']
        ev_labels['contact_band'] = lab
    for k, src in (('spi_class', 'log_spi'), ('sti_class', 'log_sti'), ('trap_class', 'trap_score')):
        cls, _ = _qclass(feat[src][prop], nb)
        full = np.zeros((H, W), np.int16); full[prop] = cls; ev[k] = full
        ev_labels[k] = [f'{k.split("_")[0].upper()} Q{i + 1}' for i in range(int(cls.max()) + 1)]

    # ---------------------------------------------------------------- target layer
    tgt, tsrc, tinfo, grade = build_target(layers, grid, prop, pdir, epsg, fill)
    _write_tif(work / 'target_layer.tif', grid, [tgt, tsrc, np.where(np.isfinite(grade), grade, fill)],
               ['target', 'target_source', 'max_value'], fill)
    n_pos, n_neg = int((tgt == 1).sum()), int((tgt == 0).sum())
    if n_pos < 5:
        raise StackError(f'Only {n_pos} positive cells: the model needs at least 5. Check the cutoffs and target layers.')
    log(f'Target: {n_pos} positive and {n_neg} negative cells.')

    np.savez_compressed(work / 'stack_aux.npz', prop=prop, stream=stream, spi_gap=gap['spi'], sti_gap=gap['sti'],
                        **{f'ev_{k}': v for k, v in ev.items()},
                        geol=base.get('geology_code', np.zeros((H, W))).astype(np.int16))
    meta = dict(grid=grid.to_json(), fill=fill, property_cells=int(prop.sum()),
                property_ha=float(prop.sum() * cell * cell / 1e4), features=names,
                feature_doc={k: FEATURE_DOC.get(k, ('Other', k)) for k in names},
                groups=gcode, lith_attr=lith, evidence=list(ev), evidence_labels=ev_labels,
                blank_cells_before_fill=blanks, gapfilled_cells={k: int(v.sum()) for k, v in gap.items()},
                n_pos=n_pos, n_neg=n_neg, targets=tinfo, sources=sources, notes=notes,
                dem_range_m=[float(dem[prop].min()), float(dem[prop].max())])
    (work / 'stack_meta.json').write_text(json.dumps(meta, indent=1, default=str), encoding='utf-8')
    return meta


def build_target(layers, grid: Grid, prop, pdir, epsg, fill):
    """Combine all target layers: positive where any layer is positive; negative where a layer says negative
    and none says positive; everything else unknown (fill)."""
    H, W = grid.H, grid.W
    pos = np.zeros((H, W), bool); neg = np.zeros((H, W), bool); grade = np.full((H, W), np.nan)
    src = np.zeros((H, W), np.float32); info = []
    for k, l in enumerate([l for l in layers if l['role'] == 'target'], 1):
        s = l['settings']; path = Path(pdir) / l['path']
        if l['slot'] in ('pits', 'geochem'):
            g = _read_vector(path, epsg)
            g = g[g.geometry.geom_type == 'Point'] if (g.geometry.geom_type == 'Point').all() else g.explode(index_parts=False)
            att = s['value_attr']; v = g[att].astype(float).values
            ok = np.isfinite(v)
            xy = np.round(np.column_stack([g.geometry.x.values, g.geometry.y.values]), 1)
            _, first = np.unique(xy, axis=0, return_index=True)            # duplicates share a cell: max is kept
            dup = np.ones(len(g), bool); dup[first] = False
            keep = ok.copy()
            r, c = grid.rowcol(xy[keep, 0], xy[keep, 1]); v = v[keep]
            inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            r, c, v = r[inside], c[inside], v[inside]
            inside2 = prop[r, c]; r, c, v = r[inside2], c[inside2], v[inside2]
            cut = float(s['cutoff']); p = v >= cut
            for rr, cc, vv in zip(r, c, v):
                grade[rr, cc] = vv if np.isnan(grade[rr, cc]) else max(grade[rr, cc], vv)
            pos[r[p], c[p]] = True; src[r[p], c[p]] = k
            if s.get('below_is_negative'):
                neg[r[~p], c[~p]] = True
            info.append(dict(layer=l['name'], slot=l['slot'], attribute=att, cutoff=cut, records=int(len(g)),
                             used=int(len(v)), duplicate_locations=int(dup.sum()),
                             positive_cells=int(len({(a, b) for a, b in zip(r[p], c[p])})),
                             positive_points=int(p.sum()), negative_points=int((~p).sum()) if s.get('below_is_negative') else 0,
                             outside_property=int((~inside).sum() + (~inside2).sum())))
        elif l['slot'] == 'zones':
            g = _read_vector(path, epsg)
            if s.get('value_attr') and s.get('filter_value'):
                g = g[g[s['value_attr']].astype(str) == str(s['filter_value'])]
            m = grid.rasterize([(geom, 1) for geom in g.geometry], fill=0, dtype='uint8').astype(bool) & prop
            pos |= m; src[m] = k
            info.append(dict(layer=l['name'], slot='zones', features=int(len(g)), positive_cells=int(m.sum())))
        elif l['slot'] == 'raster_target':
            a = grid.resample(path, 'max'); cut = float(s['cutoff'])
            m = np.isfinite(a) & (a >= cut) & prop; pos |= m; src[m] = k
            if s.get('below_is_negative'):
                neg |= np.isfinite(a) & (a < cut) & prop
            info.append(dict(layer=l['name'], slot='raster_target', cutoff=cut, positive_cells=int(m.sum())))
    t = np.full((H, W), fill, np.float32)
    t[neg] = 0; t[pos] = 1; t[~prop] = fill
    return t, np.where(prop, src, fill), info, grade
