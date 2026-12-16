"""Grid, terrain, drainage and geomorphic indices for source-to-trap tracing, and the hard-rock plausibility prior.

Indices (all on one grid, D8 flow from high to low over a depression-filled DEM):
  flow distance to the outlet      D(i) = D(receiver) + step; the distance between two cells on one flow path
                                   is the difference of their D
  SPI                              a x tan(beta), a = specific catchment area (Moore et al. 1991)
  STI                              (a/22.13)^0.6 x (sin(beta)/0.0896)^1.3 (Moore & Burch 1986)
  TWI                              ln(a / tan(beta))
  unit stream power proxy          omega = A^0.5 x S: discharge ~ A and channel width ~ A^0.5, so the power per unit
                                   bed area ~ A S / A^0.5 (the usual hydraulic-geometry scaling)
  channel steepness                ksn = S x A^theta with a reference concavity theta (Wobus et al. 2006)
  chi                              integral of (A0/A)^theta along the channel from the outlet (A0 = 1 km2)
  slope break / knickpoint         log ratio of the smoothed channel slope upstream to here: positive where the
                                   gradient falls (energy loss, a placer trap), negative where it steepens
  valley-floor width               share of valley-floor cells (height above drainage < h) within a radius
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import catalog
from ..engine.hydro import FlowNet, priority_flood
from ..engine.stack import (Grid, StackError, _rank, _read_vector, _write_tif, _hardrock_features, terrain_classes)

MAX_CELLS = 4_000_000
A0 = 1e6


class Terrain:
    """Everything the tracing needs about the ground, as flat arrays of length H*W (row-major) plus the grid."""


def _extent(layers, pdir, epsg, params, sample_xy, log):
    import shapely
    from pathlib import Path
    P = lambda l: Path(pdir) / l['path']
    inp = lambda s: [l for l in layers if l['role'] == 'input' and l['slot'] == s]
    if inp('boundary'):
        aoi = shapely.make_valid(_read_vector(P(inp('boundary')[0]), epsg).union_all()); src = 'boundary layer'
    elif inp('geology'):
        aoi = shapely.make_valid(_read_vector(P(inp('geology')[0]), epsg).union_all()); src = 'geology outline'
    elif len(sample_xy):
        aoi = shapely.MultiPoint(sample_xy).envelope; src = 'extent of the samples'
    else:
        raise StackError('Need a boundary, a geology layer or samples to define the area.')
    ext = aoi.union(shapely.MultiPoint(sample_xy).envelope) if len(sample_xy) else aoi
    ext = ext.buffer(float(params['catchment_buffer_m'])).envelope
    # the terrain layer limits the grid: flow cannot be routed where there is no elevation
    if inp('dem'):
        import rasterio
        from rasterio.warp import transform_bounds
        with rasterio.open(P(inp('dem')[0])) as s:
            tb = transform_bounds(s.crs, f'EPSG:{epsg}', *s.bounds)
        terr = shapely.box(*tb)
    else:
        terr = shapely.box(*_read_vector(P(inp('contours')[0]), epsg).total_bounds)
    clipped = ext.intersection(terr)
    if clipped.is_empty:
        raise StackError('The terrain layer does not overlap the area of interest.')
    return aoi, clipped, src


def build(layers, params, epsg, pdir, work, sample_xy, log=print) -> Terrain:
    import shapely
    from pathlib import Path
    from scipy import ndimage
    from scipy.interpolate import griddata
    P = lambda l: Path(pdir) / l['path']
    inp = lambda s: [l for l in layers if l['role'] == 'input' and l['slot'] == s]
    cell = float(params['cell'])
    notes, sources = [], {}
    aoi, ext, sources['aoi'] = _extent(layers, pdir, epsg, params, sample_xy, log)
    minx, miny, maxx, maxy = ext.bounds
    x0, y1 = np.floor(minx / cell) * cell, np.ceil(maxy / cell) * cell
    W, H = int(np.ceil((maxx - x0) / cell)), int(np.ceil((y1 - miny) / cell))
    if W * H > MAX_CELLS:
        raise StackError(f'The grid would have {W * H:,} cells ({W} x {H}); increase the cell size (about '
                         f'{cell * np.sqrt(W * H / MAX_CELLS):.0f} m keeps it under {MAX_CELLS:,}) or reduce the catchment buffer.')
    grid = Grid(float(x0), float(y1), W, H, cell, int(epsg))
    XX, YY = grid.centres()
    aoi_m = grid.rasterize([(aoi, 1)], fill=0, dtype='uint8').astype(bool)
    log(f'Grid {W} x {H} cells of {cell:g} m ({W * H * cell * cell / 1e6:,.1f} km2, catchment buffer '
        f'{float(params["catchment_buffer_m"]):g} m); area of interest from the {sources["aoi"]}.')

    # ------------------------------------------------------------------ terrain
    if inp('dem'):
        dem = grid.resample(P(inp('dem')[0]), 'bilinear'); sources['dem'] = 'DEM raster'
    else:
        cl = inp('contours')[0]; cont = _read_vector(P(cl), epsg); ea = cl['settings']['elev_attr']
        from ..engine.values import no_numbers_message, parse_values
        zc, _, zinfo = parse_values(cont[ea].values)
        if not np.isfinite(zc).any():
            raise StackError(no_numbers_message(cl['name'], ea, zinfo))
        cont = cont.assign(_z=zc)[np.isfinite(zc)]
        xy = shapely.get_coordinates(cont.geometry.values)
        z = np.repeat(cont['_z'].values, shapely.get_num_coordinates(cont.geometry.values))
        if len(xy) > 600_000:
            k = int(np.ceil(len(xy) / 600_000)); xy, z = xy[::k], z[::k]
        dem = griddata(xy, z, (XX, YY), method='linear')
        sources['dem'] = f'contours ({len(xy):,} vertices)'
    blank = ~np.isfinite(dem)
    if blank.all():
        raise StackError('The terrain layer does not cover the grid.')
    if blank.any():
        _, (ri, ci) = ndimage.distance_transform_edt(blank, return_indices=True)
        dem = dem[ri, ci]
    domain = ~blank
    if blank.mean() > 0.02:
        notes.append(f'{100 * blank.mean():.1f}% of the grid has no elevation (filled from the nearest cell); flow there is '
                     f'approximate and catchments reaching it are flagged.')

    if inp('streams'):
        st = _read_vector(P(inp('streams')[0]), epsg)
        mapped = grid.rasterize([(g, 1) for g in st.geometry], fill=0, all_touched=True, dtype='uint8').astype(bool)
        filled = priority_flood(dem - float(params['stream_burn_m']) * mapped)
        sources['streams'] = f'stream layer burnt {float(params["stream_burn_m"]):g} m'
    else:
        mapped = None; filled = priority_flood(dem)
    fn = FlowNet(filled, cell)
    n = H * W
    facc = fn.accumulate(np.ones((H, W))).ravel()
    A = facc * cell * cell
    stream = A / 1e4 >= float(params['stream_threshold_ha'])
    if mapped is not None:
        stream |= mapped.ravel()
    sources.setdefault('streams', f'contributing area >= {float(params["stream_threshold_ha"]):g} ha')
    recv, step = fn.recv, fn.step
    # flow distance to the outlet (receivers before donors)
    D = np.zeros(n)
    for lv in reversed(fn.levels):
        r = recv[lv]; ok = r >= 0
        D[lv[ok]] = D[r[ok]] + step[lv[ok]]
    edge = np.zeros((H, W), bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    edge = edge.ravel() | ~domain.ravel()

    gy, gx = np.gradient(dem, cell)
    beta = np.arctan(np.hypot(gx, gy)).ravel()
    tanb, sinb = np.maximum(np.tan(beta), 1e-4), np.maximum(np.sin(beta), 1e-4)
    a_spec = A / cell
    spi = a_spec * tanb
    sti = (a_spec / 22.13) ** 0.6 * (sinb / 0.0896) ** 1.3
    twi = np.log(a_spec / tanb)
    fz = filled.ravel()
    S = np.where(recv >= 0, (fz - fz[np.maximum(recv, 0)]) / np.where(step > 0, step, cell), tanb)
    S = np.maximum(S, 1e-4)
    md = fn.main_donor(facc.reshape(H, W))
    # smooth the channel slope along the flow path (receiver and main donor), about ksn_smooth_m long
    it = int(round(float(params['ksn_smooth_m']) / cell / 2))
    Ss = S.copy()
    for _ in range(max(0, it)):
        up = np.where(md >= 0, Ss[np.maximum(md, 0)], Ss); dn = np.where(recv >= 0, Ss[np.maximum(recv, 0)], Ss)
        Ss = (Ss + up + dn) / 3.0
    th = float(params['theta_ref'])
    ksn = Ss * A ** th
    omega = A ** 0.5 * Ss
    # chi: integrate (A0/A)^theta upstream from the outlets
    chi = np.zeros(n); dchi = (A0 / A) ** th * step
    for lv in reversed(fn.levels):
        r = recv[lv]; ok = r >= 0
        chi[lv[ok]] = chi[r[ok]] + dchi[lv[ok]]
    # slope break: log of the smoothed slope upstream (main donor) over the slope here; > 0 = gradient falls
    sbreak = np.where(md >= 0, np.log(Ss[np.maximum(md, 0)] / Ss), 0.0)
    eloss = np.where(md >= 0, np.log(omega[np.maximum(md, 0)] / np.maximum(omega, 1e-9)), 0.0)
    hand = fn.height_above(dem, stream.reshape(H, W)).ravel()
    vf = (hand < float(params['valley_hand_m'])) | stream
    rad = max(1, int(round(float(params['valley_radius_m']) / cell)))
    vwidth = ndimage.uniform_filter(vf.reshape(H, W).astype(float), 2 * rad + 1).ravel()
    log(f'Drainage: {len(fn.levels)} flow levels, {int(stream.sum()):,} channel cells ({sources["streams"]}); '
        f'ksn with theta = {th:g}, chi with A0 = 1 km2.')

    T = Terrain()
    T.grid, T.H, T.W, T.n, T.cell = grid, H, W, n, cell
    T.dem, T.filled, T.fn, T.recv, T.step, T.md = dem.ravel(), fz, fn, recv, step, md
    T.A, T.D, T.stream, T.edge, T.domain, T.aoi = A, D, stream, edge, domain.ravel(), aoi_m.ravel()
    T.slope_deg = np.degrees(beta); T.sinb = sinb
    T.idx = dict(slope=np.degrees(beta), log_spi=np.log10(spi + 1e-5), log_sti=np.log1p(sti), twi=twi,
                 log_omega=np.log10(omega + 1e-9), ksn=np.where(stream, ksn, np.nan), chi=np.where(stream, chi, np.nan),
                 slope_break=np.where(stream, sbreak, np.nan), energy_loss=np.where(stream, eloss, np.nan),
                 hand=hand, valley_width=vwidth, log_area=np.log10(A))
    T.valley = vf
    T.sources, T.notes = sources, notes
    T.aoi_geom = aoi

    # ------------------------------------------------------------------ geology and the plausibility prior
    T.prior, T.prior_source, T.prior_known, T.evidence, T.geo = _prior(layers, params, epsg, pdir, work, grid, dem,
                                                                        hand.reshape(H, W), stream.reshape(H, W), domain,
                                                                        notes, log, P, inp)
    names = list(T.idx)
    _write_tif(work / 'geomorph.tif', grid, [np.where(np.isfinite(T.idx[k]), T.idx[k], -9999).reshape(H, W) for k in names],
               names, -9999)
    return T


def _prior(layers, params, epsg, pdir, work, grid, dem, hand, stream, domain, notes, log, P, inp):
    """The geological plausibility prior (0-1, percentile): a supplied favourability raster, else the knowledge-driven
    hard-rock score of the Hard Rock module (structures, contacts, complexity, terrain)."""
    from scipy import ndimage
    H, W, cell = grid.H, grid.W, grid.cell
    raster = None
    if inp('prior'):
        a = grid.resample(P(inp('prior')[0]), 'average')
        ok = np.isfinite(a) & domain
        if ok.sum() > 100:
            pr = np.full((H, W), 0.5); pr[ok] = _rank(a, ok)[ok]
            raster = (pr.ravel(), 'favourability raster (' + inp('prior')[0]['name'] + ')', ok.ravel())
        else:
            notes.append('The favourability raster barely covers the grid: the knowledge-driven score is used instead.')
    geo_l = inp('geology')[0] if inp('geology') else None
    geol = np.zeros((H, W), np.int32); gcode = {}; contact_any = np.zeros((H, W), bool); contact_lines = []; dist_contact = None
    fitinfo = None
    if geo_l:
        geo, fitinfo = _read_geology(P(geo_l), epsg, grid, work, geo_l['name'], notes, log)
        lith = geo_l['settings']['lith_attr']
        geo = geo[geo[lith].notna()].copy(); geo[lith] = geo[lith].astype(str)
        groups = list(geo.dissolve(lith).area.sort_values(ascending=False).index)
        gcode = {g: i + 1 for i, g in enumerate(groups)}
        order = geo.area.sort_values(ascending=False).index
        geol = grid.rasterize([(geo.geometry[i], gcode[geo[lith][i]]) for i in order], fill=0, dtype='int32')
        diss = geo.dissolve(lith)
        for i, a in enumerate(groups):
            for b in groups[i + 1:]:
                ln = diss.loc[a].geometry.boundary.intersection(diss.loc[b].geometry.buffer(max(1.0, cell / 20)))
                if not ln.is_empty and ln.length > 0:
                    contact_any |= grid.rasterize([(ln, 1)], fill=0, all_touched=True, dtype='uint8').astype(bool)
                    contact_lines.append(dict(contact=f'{a} | {b}', geometry=ln))
        if contact_lines:
            dist_contact = ndimage.distance_transform_edt(~contact_any) * cell
            import geopandas as gpd
            gpd.GeoDataFrame([{'CONTACT': c['contact']} for c in contact_lines], geometry=[c['geometry'] for c in contact_lines],
                             crs=epsg).to_file(work / 'contacts.gpkg')
    st = _read_vector(P(inp('structures')[0]), epsg) if inp('structures') else None
    tclass, ti = terrain_classes(dem, hand, stream, domain, params)
    feat, ev, evl = {}, {}, {}
    info = _hardrock_features(feat, ev, evl, grid, domain, params, dem, ti, tclass, stream, geol, gcode, contact_any,
                              dist_contact, contact_lines, st, np.zeros((H, W)), np.zeros((H, W)), work, epsg, notes, log)
    score = feat['hardrock_score']
    evidence = classed_evidence(feat, ev, evl, geol, gcode, domain, params)
    # kept for the Boolean aggregator: lithology, contacts (with their type) and structural distances
    geo = dict(geol=geol.ravel().astype(np.int16), gcode=gcode,
               dist_contact=None if dist_contact is None else dist_contact.ravel().astype(np.float32),
               contact_lines=[dict(contact=c['contact'], geometry=c['geometry']) for c in contact_lines],
               dist_structure=None if feat.get('dist_structure') is None else np.asarray(feat['dist_structure']).ravel().astype(np.float32))
    del feat
    if raster is not None:
        log(f'Plausibility prior: the supplied favourability raster covers {100 * raster[2].mean():.0f}% of the grid '
            f'(elsewhere neutral, 0.5).')
        return raster + (evidence, geo)
    has_geo = bool(gcode) and bool((geol[domain] > 0).any())
    if gcode and not has_geo:
        gb = _read_vector(P(geo_l), epsg).total_bounds
        msg = (f'The geology layer ({geo_l["name"]}) covers no cell of the grid (geology extent E {gb[0]:,.0f}-{gb[2]:,.0f}, '
               f'N {gb[1]:,.0f}-{gb[3]:,.0f}; grid E {grid.x0:,.0f}-{grid.x0 + W * cell:,.0f}, N {grid.y1 - H * cell:,.0f}-'
               f'{grid.y1:,.0f}, EPSG:{epsg}): lithology and contacts are left out and the prior uses the structures and '
               f'the terrain. Check that the geology lies in the area of interest and carries the right CRS.')
        if fitinfo and fitinfo.get('status') == 'no fit':
            msg += (' None of the usual CRS mix-ups puts it on the grid either (tried: '
                    + '; '.join(t['crs'] for t in fitinfo['tried']) + '), so it most likely covers another area.')
        notes.append(msg); log(msg)
    elif gcode:
        cov = float((geol[domain] > 0).mean())
        if cov < .5:
            msg = (f'The geology layer covers {100 * cov:.0f}% of the modelled ground; elsewhere lithology is unmapped '
                   f'(neutral in the prior and the evidence).')
            notes.append(msg); log(msg)
    known = domain & ((geol > 0) if has_geo else np.ones((H, W), bool))
    pr = np.full((H, W), 0.5); pr[known] = _rank(score, known)[known]
    parts = (['structures'] if st is not None else []) + (['contacts and lithological complexity'] if has_geo else []) + ['terrain']
    log(f'Plausibility prior: knowledge-driven hard-rock score from {", ".join(parts)} ({info.get("score_components")} '
        f'components); {100 * known.mean():.0f}% of the grid has geology (elsewhere neutral, 0.5).')
    T_geol = geol
    np.save(work / 'geology_code.npy', T_geol)
    return pr.ravel(), 'knowledge-driven hard-rock score (' + ', '.join(parts) + ')', known.ravel(), evidence, geo


def _read_geology(path, epsg, grid, work, name, notes, log):
    """The geology layer in the run CRS. When it does not reach the grid as declared (a wrong or missing .prj: another
    UTM zone or hemisphere, degrees tagged as metres, swapped axes), the coordinates are tried in the usual
    alternatives and the one that lands on the grid is used (engine.crsfit); the realigned copy is kept in the run's
    work folder. Returns (GeoDataFrame, fit info or None)."""
    from ..engine import crsfit
    box = (grid.x0, grid.y1 - grid.H * grid.cell, grid.x0 + grid.W * grid.cell, grid.y1)
    try:
        geo = _read_vector(path, epsg)
        b = geo.total_bounds
        if len(geo) and crsfit._box_overlap(tuple(float(v) for v in b), box) > 0:
            return geo, None                                   # as declared: the usual case, unchanged
    except StackError:
        geo = None                                             # no CRS at all: try the candidates
    g2, info = crsfit.fit(path, epsg, box)
    if info['status'] == 'realigned':
        msg = (f'The geology layer ({name}) did not reach the grid in its declared CRS ({info["declared"]}); its '
               f'coordinates fit {info["used"]} ({100 * info["overlap"]:.0f}% overlap with the grid), so it was realigned '
               f'to EPSG:{epsg}. The realigned copy is work/geology_realigned.gpkg; correct the .prj of the original '
               f'to avoid this step.')
        notes.append(msg); log(msg)
        try:
            crsfit.save(g2, work / 'geology_realigned.gpkg')
        except Exception:  # noqa: BLE001 -- the copy is a convenience
            pass
        return g2, info
    if geo is None:
        raise StackError(f'{Path(path).name} has no CRS, and none of the usual CRSs puts it on the grid.')
    return geo, info


def _quantile_classes(a, domain, k, unit='m', nd=0):
    """Classes of a continuous evidence map at its quantiles over the domain (ties merged), with readable labels."""
    v = a[domain & np.isfinite(a)]
    if v.size < 50:
        return None, None
    rng = np.random.default_rng(0)
    if v.size > 200_000:
        v = rng.choice(v, 200_000, replace=False)
    br = np.unique(np.quantile(v, np.linspace(0, 1, k + 1)[1:-1]))
    if not len(br):
        return None, None
    codes = np.digitize(np.where(np.isfinite(a), a, np.nanmedian(v)), br).astype(np.int16)
    f = (lambda x: f'{x:,.{nd}f}{(" " + unit) if unit else ""}')
    labels = [f'< {f(br[0])}'] + [f'{f(a_)} - {f(b_)}' for a_, b_ in zip(br[:-1], br[1:])] + [f'>= {f(br[-1])}']
    return codes, labels


def classed_evidence(feat, ev, evl, geol, gcode, domain, params, max_lith=11):
    """The geological evidence of the hybrid model as classed maps (flat int16 codes, 0..K-1, and class labels):
    lithology, distances to structures, contacts and structure-contact crossings (metres), structural density,
    lithological diversity and the terrain index. Only layers with at least two classes over the domain are kept."""
    out = []
    dm = domain

    def add(name, key, codes, labels, kind, note, missing=None):
        if codes is None:
            return
        c = codes.ravel().astype(np.int16)
        u = np.unique(c[dm.ravel()])
        if len(u[u != missing] if missing is not None else u) < 2:
            return
        out.append(dict(name=name, key=key, codes=c, labels=labels, kind=kind, note=note, missing=missing))

    if gcode:
        inv = {v: k for k, v in gcode.items()}
        on_grid = set(np.unique(geol[geol > 0]).tolist())  # units that reach the grid (a regional map may not)
        order = [c for c in sorted(gcode.values()) if c in on_grid]   # codes are ranked by area (1 = largest)
        keep = order[:max_lith]
        lut = np.zeros(max(int(geol.max()), max(gcode.values())) + 1, np.int16)   # 0 unmapped, 1..max_lith, last: other
        for i, c in enumerate(keep, 1):
            lut[c] = i
        other = len(keep) + 1
        lut[[c for c in order[max_lith:]]] = other
        labels = ['unmapped'] + [str(inv[c]) for c in keep] + (['other units'] if len(order) > max_lith else [])
        add('Lithology', 'lithology', lut[geol], labels, 'categorical', 'mapped geological units (largest first); '
            'unmapped ground is neutral (weight 0)', missing=0)
    bands = catalog.parse_number_list(params.get('structure_bands', '50,100,250,500,1000'))
    if 'structure_band' in ev:
        add('Distance to structures', 'dist_structure', ev['structure_band'], evl['structure_band'], 'distance',
            'distance bands from the faults / lineaments')
    if 'dist_contact' in feat:
        add('Distance to lithological contacts', 'dist_contact', np.digitize(feat['dist_contact'], bands).astype(np.int16),
            [f'<={bands[0]:g} m'] + [f'{a:g}-{b:g} m' for a, b in zip(bands[:-1], bands[1:])] + [f'>{bands[-1]:g} m'],
            'distance', 'distance bands from the mapped contacts')
    if 'dist_struct_contact' in feat:
        c, l = _quantile_classes(feat['dist_struct_contact'], dm, 5)
        add('Distance to structure-contact crossings', 'dist_struct_contact', c, l, 'distance', 'quintiles of the distance')
    if 'structure_density' in feat:
        c, l = _quantile_classes(feat['structure_density'], dm, 4, 'km/km2', 2)
        add('Structural density', 'structure_density', c, l, 'continuous', 'quartiles (km of structure per km2)')
    if 'lith_diversity' in feat:
        d = np.clip(np.round(feat['lith_diversity']), 1, 4).astype(np.int16) - 1
        add('Lithological diversity', 'lith_diversity', d, ['1 unit', '2 units', '3 units', '4 or more units'], 'continuous',
            'number of units within the complexity radius')
    if 'rel_relief' in feat:
        c, l = _quantile_classes(feat['rel_relief'], dm, 5, '', 0)
        add('Terrain index (relief above drainage)', 'terrain_index', c, l, 'continuous', 'quintiles of the terrain index (0-100)')
    return out
