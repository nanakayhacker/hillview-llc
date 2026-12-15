"""Outputs of the Boolean aggregator (hard-rock x tracing), all in the run's projected CRS.

outputs/rasters   aggregator.tif   1 hard-rock percentile, 2 tracing percentile, 3 aggregate class (1-5), 4 confidence
                                   (0-1), 5 confidence class (C-A fractal: 1 low, 2 moderate, 3 high), 6 WofE posterior,
                                   7 Bel, 8 Dis, 9 Unc, 10 Pls, 11 distance to contact (m), 12 contact multiplicity,
                                   13 halo (1 halo, 2 junction halo)
                  14 probability (calibrated, 0-1)
                  agg_class.tif (class colour table), agg_confidence_rank.tif (ranking), agg_probability.tif
outputs/vectors   agg_tiles.shp    square tiles: HR_PCT, ST_PCT, AGG_CLS, CLS_NAME, CONF, CONF_CLS, POST, BEL, DIS, UNC,
                                   PLS, D_CONT, MULT, HALO, LITH
                  agg_zones.shp    the concordant zones (class 4-5) as polygons, ranked, with area, confidence,
                                   occurrences inside, halo share and the main lithology
                  agg_haloes.shp   the inferred primary haloes (concordant ground within the contact buffer)
outputs/tables    agg_limits_search.csv, agg_folds.csv, agg_evidence.csv, agg_halo_buffers.csv, agg_lithology.csv,
                  agg_prediction_area.csv, agg_zones.csv
outputs/maps      st_agg_map.png, st_agg_confidence.png (ranking), st_agg_probability.png, st_agg_belief.png,
                  st_agg_uncertainty.png (one map each, same style), st_agg_probability_calibration.png, st_agg_analytics.png
"""
from __future__ import annotations

import numpy as np

from ..outputs import NODATA, _csv
from .aggregator import CLASS_COLOURS, CLASS_NAME, CLASSES
from .hybrid_out import _shp, crs_name, decorate

BANDS = ['agg_hr_pct', 'agg_st_pct', 'agg_class', 'agg_confidence', 'agg_conf_class', 'agg_posterior', 'agg_belief',
         'agg_disbelief', 'agg_uncertainty', 'agg_plausibility', 'agg_dist_contact', 'agg_contact_mult', 'agg_halo',
         'agg_probability']
CONF_CLASS = {1: 'low', 2: 'moderate', 3: 'high'}


def write(dirs, T, maps, res, log=print):
    R_, V, Tb, M = dirs
    A = res.get('aggregator') or {}
    if 'agg_class' not in maps:
        return {}, {}
    crs = f'EPSG:{T.grid.epsg}'
    import rasterio
    with rasterio.open(R_ / 'aggregator.tif', 'w', driver='GTiff', height=T.H, width=T.W, count=len(BANDS),
                       dtype='float32', crs=crs, transform=T.grid.transform, nodata=NODATA, compress='deflate',
                       tiled=T.W >= 256 and T.H >= 256) as o:
        for i, k in enumerate(BANDS, 1):
            a = np.asarray(maps[k], float).reshape(T.H, T.W)
            o.write(np.where(np.isfinite(a), a, NODATA).astype('float32'), i); o.set_band_description(i, k)
        o.update_tags(CRS_NAME=crs_name(T.grid.epsg), CLASSES='; '.join(f'{c}={n}' for c, n in CLASSES),
                      MODEL='Boolean aggregator: hard-rock prospectivity x tracing source confidence; confidence from '
                            'weights of evidence + evidential belief with contact-proximity haloes')
    with rasterio.open(R_ / 'agg_class.tif', 'w', driver='GTiff', height=T.H, width=T.W, count=1, dtype='uint8', crs=crs,
                       transform=T.grid.transform, nodata=0, compress='deflate') as o:
        c = np.asarray(maps['agg_class'], float).reshape(T.H, T.W)
        o.write(np.where(np.isfinite(c), c, 0).astype('uint8'), 1)
        o.write_colormap(1, {k: tuple(int(v[i:i + 2], 16) for i in (1, 3, 5)) + (255,) for k, v in CLASS_COLOURS.items()})
        o.set_band_description(1, '; '.join(f'{c_}={n}' for c_, n in CLASSES))
    # two separate maps: the ranking (percentile of the ground, 0-1) and the calibrated probability
    for fn, k, desc in (('agg_confidence_rank.tif', 'agg_confidence',
                         'confidence ranking: percentile of the ground (0-1), mean of the WofE and belief percentiles'),
                        ('agg_probability.tif', 'agg_probability',
                         'probability that the cell holds an occurrence (WofE posterior calibrated on the occurrences)')):
        a = np.asarray(maps[k], float).reshape(T.H, T.W)
        if not np.isfinite(a).any():
            continue
        with rasterio.open(R_ / fn, 'w', driver='GTiff', height=T.H, width=T.W, count=1, dtype='float32',
                           crs=crs, transform=T.grid.transform, nodata=NODATA, compress='deflate') as o:
            o.write(np.where(np.isfinite(a), a, NODATA).astype('float32'), 1); o.set_band_description(1, desc)
            o.update_tags(CRS_NAME=crs_name(T.grid.epsg), MEANING=desc)
    vec = {}
    tiles, f = _tiles(T, maps, res['params'])
    if tiles is not None:
        _shp(tiles, V / 'agg_tiles.shp', log)
        A['tiles'] = dict(n=int(len(tiles)), size_m=float(f * T.cell))
        log(f'Aggregator tiles: {len(tiles):,} square tiles of {f * T.cell:g} m in agg_tiles.shp.')
    zones = _zones(T, maps, res, (np.asarray(maps['agg_class']) >= 4), 'zone')
    if zones is not None and len(zones):
        _shp(zones, V / 'agg_zones.shp', log); vec['agg_zones'] = zones
        _csv(Tb / 'agg_zones.csv', zones.drop(columns='geometry').to_dict('records'))
        A['zones'] = int(len(zones))
    halo = _zones(T, maps, res, np.asarray(maps['agg_halo']) > 0, 'halo')
    if halo is not None and len(halo):
        _shp(halo, V / 'agg_haloes.shp', log); vec['agg_haloes'] = halo
        A['haloes'] = int(len(halo))
    _tables(Tb, A)
    figs = {}
    try:
        figs = _figures(M, T, maps, res)
    except Exception as e:                                       # a figure never blocks the run
        import traceback
        log(f'Aggregator figures incomplete: {type(e).__name__}: {e}\n' + traceback.format_exc(limit=3))
    return vec, figs


def _lith_names(T):
    g = getattr(T, 'geo', None) or {}
    names = {v: k for k, v in (g.get('gcode') or {}).items()}
    return g.get('geol'), names


def _tiles(T, maps, params):
    import geopandas as gpd
    import shapely
    cl = np.asarray(maps['agg_class'], float).reshape(T.H, T.W)
    nv = int(np.isfinite(cl).sum())
    if not nv:
        return None, 1
    mx = int(params.get('agg_max_tiles', 60000))
    f = max(1, int(np.ceil(np.sqrt(nv / mx))))
    while nv / (f * f) > 500_000:
        f += 1
    Hp, Wp = -(-T.H // f) * f, -(-T.W // f) * f

    def blocks(a):
        a = np.asarray(a, float).reshape(T.H, T.W)
        p = np.full((Hp, Wp), np.nan); p[:T.H, :T.W] = a
        return p.reshape(Hp // f, f, Wp // f, f)

    def mean(a):
        b = blocks(a); ok = np.isfinite(b)
        s = np.where(ok, b, 0).sum((1, 3)); c = ok.sum((1, 3))
        return np.where(c > 0, s / np.maximum(c, 1), np.nan), c

    def mx_(a):
        b = blocks(a); ok = np.isfinite(b)
        return np.where(ok.any((1, 3)), np.nanmax(np.where(ok, b, -np.inf), axis=(1, 3)), np.nan)
    _, cnt = mean(cl)
    keep = cnt > 0
    ii, jj = np.nonzero(keep)
    x0 = T.grid.x0 + jj * f * T.cell; x1 = x0 + f * T.cell          # square tiles, also at the grid edge
    y1 = T.grid.y1 - ii * f * T.cell; y0 = y1 - f * T.cell
    cls = np.nan_to_num(mx_(cl)[keep], nan=0).astype(int)        # a tile takes its best class
    d = dict(TILE_ID=np.arange(1, len(ii) + 1), ROW=ii + 1, COL=jj + 1, CELLS=cnt[keep].astype(int),
             HR_PCT=np.round(mean(maps['agg_hr_pct'])[0][keep], 4), ST_PCT=np.round(mean(maps['agg_st_pct'])[0][keep], 4),
             AGG_CLS=cls, CLS_NAME=[CLASS_NAME.get(int(c), '') for c in cls],
             CONF=np.round(mean(maps['agg_confidence'])[0][keep], 4),
             PROB=mean(maps['agg_probability'])[0][keep], PROB_MAX=mx_(maps['agg_probability'])[keep],
             CONF_CLS=np.nan_to_num(mx_(maps['agg_conf_class'])[keep], nan=0).astype(int))
    for k, fld in (('agg_posterior', 'POST'), ('agg_belief', 'BEL'), ('agg_disbelief', 'DIS'), ('agg_uncertainty', 'UNC'),
                   ('agg_plausibility', 'PLS'), ('agg_dist_contact', 'D_CONT')):
        d[fld] = np.round(mean(maps[k])[0][keep], 4 if fld != 'D_CONT' else 1)
    d['MULT'] = np.nan_to_num(mx_(maps['agg_contact_mult'])[keep], nan=0).astype(int)
    d['HALO'] = np.nan_to_num(mx_(maps['agg_halo'])[keep], nan=0).astype(int)
    geol, names = _lith_names(T)
    if geol is not None and names:
        g2 = blocks(np.where(geol > 0, geol, np.nan).astype(float))
        mode_ = np.full(g2.shape[0] * g2.shape[2], 0)
        flat = np.moveaxis(g2, 2, 1).reshape(g2.shape[0] * g2.shape[2], f * f)
        for i in np.flatnonzero(keep.ravel()):
            v = flat[i]; v = v[np.isfinite(v)].astype(int)
            mode_[i] = np.bincount(v).argmax() if len(v) else 0
        d['LITH'] = [names.get(int(x), '') for x in mode_[keep.ravel()]]
    return gpd.GeoDataFrame(d, geometry=shapely.box(x0, y0, x1, y1), crs=f'EPSG:{T.grid.epsg}'), f


def _zones(T, maps, res, mask, kind):
    """Connected areas of a mask as polygons with their statistics."""
    import geopandas as gpd
    import shapely
    from rasterio.features import shapes
    from scipy import ndimage
    m = np.asarray(mask, bool).reshape(T.H, T.W) & np.isfinite(np.asarray(maps['agg_class'], float).reshape(T.H, T.W))
    if not m.any():
        return None
    lab, nz = ndimage.label(m, structure=np.ones((3, 3)))
    if nz > 5000:                                  # keep the largest areas so the file stays usable
        sizes = np.bincount(lab.ravel())[1:]
        keep = np.argsort(sizes)[::-1][:5000] + 1
        lab = np.where(np.isin(lab, keep), lab, 0)
    geoms = {}
    for geom, v in shapes(lab.astype(np.int32), mask=lab > 0, transform=T.grid.transform):
        geoms.setdefault(int(v), []).append(shapely.geometry.shape(geom))
    ids = sorted(geoms)
    flat = lab.ravel()
    occ = np.asarray(getattr(T, 'occ', []), np.int64)
    conf = np.asarray(maps['agg_confidence'], float); cls = np.asarray(maps['agg_class'], float)
    prob = np.asarray(maps['agg_probability'], float)
    H_ = np.asarray(maps['agg_hr_pct'], float); S_ = np.asarray(maps['agg_st_pct'], float)
    halo = np.asarray(maps['agg_halo'], float); mult = np.asarray(maps['agg_contact_mult'], float)
    geol, names = _lith_names(T)
    idx = ndimage.find_objects(lab)
    rows = []
    a_cell = T.cell ** 2 / 1e4
    occ_lab = flat[occ] if len(occ) else np.array([], int)
    for z in ids:
        sl = idx[z - 1]
        if sl is None:
            continue
        sub = lab[sl] == z
        rr, cc = np.nonzero(sub)
        cells = (rr + sl[0].start) * T.W + (cc + sl[1].start)
        r = dict(ID=z, KIND=kind, AREA_HA=round(len(cells) * a_cell, 2),
                 CONF_MEAN=round(float(np.nanmean(conf[cells])), 4), CONF_MAX=round(float(np.nanmax(conf[cells])), 4),
                 PROB_MEAN=float(np.nanmean(prob[cells])) if np.isfinite(prob[cells]).any() else None,
                 PROB_MAX=float(np.nanmax(prob[cells])) if np.isfinite(prob[cells]).any() else None,
                 PROB_ANY=(float(1 - np.prod(1 - prob[cells][np.isfinite(prob[cells])]))
                           if np.isfinite(prob[cells]).any() else None),
                 CLS_MAX=int(np.nanmax(cls[cells])), HR_MEAN=round(float(np.nanmean(H_[cells])), 3),
                 ST_MEAN=round(float(np.nanmean(S_[cells])), 3), OCC=int((occ_lab == z).sum()),
                 HALO_PCT=round(100 * float(np.mean(halo[cells] > 0)), 1),
                 JUNC_PCT=round(100 * float(np.mean(halo[cells] == 2)), 1), MULT_MAX=int(np.nanmax(mult[cells])))
        if geol is not None and names:
            v = geol[cells]; v = v[v > 0]
            r['LITH'] = names.get(int(np.bincount(v).argmax()), '') if len(v) else ''
        r['CLS_NAME'] = CLASS_NAME.get(r['CLS_MAX'], '')
        rows.append(r)
    g = gpd.GeoDataFrame(rows, geometry=[shapely.unary_union(geoms[r['ID']]) for r in rows], crs=f'EPSG:{T.grid.epsg}')
    g['X'] = np.round(g.geometry.representative_point().x, 1); g['Y'] = np.round(g.geometry.representative_point().y, 1)
    g = g.sort_values(['CLS_MAX', 'CONF_MEAN', 'AREA_HA'], ascending=False).reset_index(drop=True)
    g.insert(0, 'RANK', np.arange(1, len(g) + 1))
    return g


def _tables(Tb, A):
    if A.get('search'):
        _csv(Tb / 'agg_limits_search.csv', [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in A['search']])
    if A.get('heldout'):
        _csv(Tb / 'agg_folds.csv', A['heldout']['folds'])
    if A.get('evidence'):
        _csv(Tb / 'agg_evidence.csv', A['evidence'])
    if (A.get('halo') or {}).get('buffers'):
        _csv(Tb / 'agg_halo_buffers.csv', A['halo']['buffers'])
    if A.get('lithology'):
        _csv(Tb / 'agg_lithology.csv', A['lithology'])
    pr = A.get('probability') or {}
    if pr.get('reliability'):
        _csv(Tb / 'agg_probability_calibration.csv', pr['reliability'])
    pa = A.get('pa') or {}
    if pa.get('t'):
        _csv(Tb / 'agg_prediction_area.csv', [dict(limit=round(t, 3), area_pct=round(a, 3), occurrences_pct=round(o, 2) if np.isfinite(o) else None)
                                              for t, a, o in zip(pa['t'], pa['area'], pa['occ'])])


def _figures(M, T, maps, res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    A = res['aggregator']; figs = {}
    ext = [T.grid.x0, T.grid.x0 + T.W * T.cell, T.grid.y1 - T.H * T.cell, T.grid.y1]
    img = lambda a: np.ma.masked_invalid(np.asarray(a, float).reshape(T.H, T.W))
    occ = np.asarray(getattr(T, 'occ', []), np.int64)
    ox = T.grid.x0 + (occ % T.W + .5) * T.cell; oy = T.grid.y1 - (occ // T.W + .5) * T.cell

    def save(fig, name, caption):
        fig.savefig(M / name, dpi=150, bbox_inches='tight'); plt.close(fig); figs[name] = caption

    def contacts(ax):
        for c in (getattr(T, 'geo', None) or {}).get('contact_lines') or []:
            gm = c['geometry']
            for part in getattr(gm, 'geoms', [gm]):
                if hasattr(part, 'xy'):
                    x, y = part.xy; ax.plot(x, y, color='#333333', lw=.35, alpha=.6, zorder=3)

    aspect = T.H / max(T.W, 1)
    # 1 the aggregate map
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 8.2 * aspect + .6)))
    cols = [CLASS_COLOURS[c] for c in (1, 2, 3, 4, 5)]
    ax.imshow(img(maps['agg_class']), extent=ext, cmap=ListedColormap(cols), norm=BoundaryNorm([.5, 1.5, 2.5, 3.5, 4.5, 5.5], 5),
              interpolation='nearest')
    halo = (np.asarray(maps['agg_halo'], float) > 0).reshape(T.H, T.W).astype(float)
    XX = T.grid.x0 + (np.arange(T.W) + .5) * T.cell; YY = T.grid.y1 - (np.arange(T.H) + .5) * T.cell
    if halo.any():
        ax.contour(XX, YY, halo, levels=[.5], colors='k', linewidths=.8)
    contacts(ax)
    if len(occ):
        ax.scatter(ox, oy, s=16, marker='*', c='gold', edgecolors='k', linewidths=.4, zorder=5)
    decorate(ax, T)
    lim = A['limits']
    ax.set_title(f'Boolean aggregator: hard-rock prospectivity x tracing source confidence\nmedium H >= {lim["medium"]["h"]:.0f}%, '
                 f'S >= {lim["medium"]["s"]:.0f}%; high H >= {lim["high"]["h"]:.0f}%, S >= {lim["high"]["s"]:.0f}% ({lim["how"].split(" (")[0]})',
                 fontsize=9, loc='left')
    hand = [Patch(color=CLASS_COLOURS[c], label=f'{n} ({A["class_area"][n]:.2f} km2)') for c, n in CLASSES]
    hand += [Line2D([], [], color='k', lw=.8, label=f'Inferred primary halo ({(A["halo"].get("width") or 0):g} m of a contact)'),
             Line2D([], [], color='#333333', lw=.5, label='Lithological contact')]
    if len(occ):
        hand.append(Line2D([], [], marker='*', ls='', mfc='gold', mec='k', ms=8, label=f'Known occurrence ({len(occ)})'))
    ax.legend(handles=hand, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=7.5, frameon=False)
    save(fig, 'st_agg_map.png', 'Boolean aggregator: concordant ground (hard-rock AND tracing medium-high), one-sided ground '
                                'and the inferred primary haloes within the contact buffer, in the projected CRS of the run.')
    # 2 the confidence maps, each on its own in the style of the aggregate map (mapstyle): classes by share of the
    #   ground, legend with the range, area and occurrences of every class, haloes, contacts, occurrences, north arrow
    from . import mapstyle as MS
    hw = (A["halo"].get("width") or 0)

    def over(ax):
        if halo.any():
            ax.contour(XX, YY, halo, levels=[.5], colors='k', linewidths=.8)
        contacts(ax)
        h = [Line2D([], [], color='k', lw=.8, label=f'Inferred primary halo ({hw:g} m of a contact)'),
             Line2D([], [], color='#333333', lw=.5, label='Lithological contact')]
        if len(occ):
            ax.scatter(ox, oy, s=16, marker='*', c='gold', edgecolors='k', linewidths=.4, zorder=5)
            h.append(Line2D([], [], marker='*', ls='', mfc='gold', mec='k', ms=8, label=f'Known occurrence ({len(occ)})'))
        return h

    pts = (occ, 'occurrence') if len(occ) else None

    def class_map(fname, cls, v, cols, names, fmt, title, caption, note=None, pre=''):
        save(MS.class_map(T, cls, v, cols, names, title, fmt=fmt, pre=pre, points=pts, overlay=over, note=note), fname, caption)

    HOT, COOL, names_top, area_classes = MS.HOT, MS.COOL, MS.TOP_NAMES, MS.area_classes
    conf = np.asarray(maps['agg_confidence'], float)
    if np.isfinite(conf).any():
        class_map('st_agg_confidence.png', MS.fixed_classes(conf, [.99, .95, .90, .75]), conf, HOT, names_top, MS.f2,
                  'Confidence RANKING of source mineralisation (percentile of the ground, 0-1)\n'
                  + ('weights of evidence + evidential belief on the hard-rock x tracing classes and the contact-proximity '
                     'evidence' if (A.get('probability') or {}).get('method')
                     else 'fuzzy AND of the two percentiles (too few occurrences to learn weights)'),
                  'Confidence RANKING: the percentile of the ground (0.95 = ranks above 95% of the area), in classes by share '
                  'of the ground; inferred primary haloes outlined. Use it to order ground for follow-up.')
    pv = np.asarray(maps['agg_probability'], float)
    pr = A.get('probability') or {}
    if np.isfinite(pv).any() and pr.get('method'):
        class_map('st_agg_probability.png', area_classes(pv), pv, HOT, names_top, MS.pct,
                  f'PROBABILITY that a cell holds a known-type occurrence (calibrated)\nlogistic calibration of the WofE '
                  f'posterior: a = {pr["a"]:.2f}, b = {pr["b"]:.2f}; base rate {100 * pr["base_rate"]:.3g}% per '
                  f'{1e6 * pr["cell_km2"]:g} m2 cell; highest {100 * pr["p_max"]:.2g}%',
                  'PROBABILITY that a cell holds an occurrence like the known ones: the weights-of-evidence posterior '
                  'calibrated on the occurrences (logistic), so the expected count equals the observed; classes by share '
                  'of the ground, with each class\'s probability range.',
                  note=(f'Held out: median {pr["heldout"]["median_lift"]:.1f}x the base rate' if pr.get('heldout') else None),
                  pre='P = ')
    for key, fname, label, good, cols, nm in (
            ('agg_belief', 'st_agg_belief.png', 'BELIEF that the ground is source ground (Dempster-Shafer, Bel)', True, HOT,
             names_top),
            ('agg_uncertainty', 'st_agg_uncertainty.png', 'UNCERTAINTY of the evidence (Dempster-Shafer, Unc = 1 - Bel - Dis)',
             False, COOL, ['Most certain 1%', '1-5%', '5-10%', '10-25%', 'Rest (75%)'])):
        v = np.asarray(maps[key], float)
        if not np.isfinite(v).any():
            continue
        class_map(fname, area_classes(v, good), v, cols, nm, MS.f2,
                  label + '\nevidential belief functions on the hard-rock x tracing classes and the contact-proximity evidence, '
                  'combined by Dempster\'s rule',
                  label.split(' (')[0].capitalize() + ' in classes by share of the ground'
                  + ('' if good else ' (dark: the evidence is most decisive)') + '; inferred primary haloes outlined.')
    # 2b the probability calibration, as a chart of its own
    if np.isfinite(pv).any() and pr.get('reliability'):
        fig, b = plt.subplots(figsize=(8, 4.6)); rel = pr['reliability']
        xs = np.arange(len(rel))
        b.bar(xs - .2, [r['expected'] for r in rel], .4, color='#41ae76', label='expected (sum of P)')
        b.bar(xs + .2, [r['observed'] for r in rel], .4, color='#253494', label='observed occurrence cells')
        b.set_xticks(xs); b.set_xticklabels([r['band'] for r in rel], fontsize=8)
        b.set_xlabel('ground ranked by probability (share of the area)'); b.set_ylabel('occurrence cells')
        h_ = pr.get('heldout') or {}
        b.set_title('Probability calibration (in-sample)' + (f'; held out: median {h_["median_lift"]:.1f}x the base rate' if h_ else ''),
                    fontsize=9, loc='left')
        b.legend(fontsize=8, frameon=False)
        save(fig, 'st_agg_probability_calibration.png', 'Expected (sum of the calibrated probability) against observed '
                                                        'occurrence cells per band of the ground ranked by probability.')
    # 3 analytics: limit search, P-A, C-A, halo buffers
    fig, axs = plt.subplots(2, 2, figsize=(12, 9.5))
    a = axs[0, 0]
    if A.get('search'):
        hs = sorted({r['h'] for r in A['search']}); ss = sorted({r['s'] for r in A['search']})
        Z = np.full((len(hs), len(ss)), np.nan)
        for r in A['search']:
            Z[hs.index(r['h']), ss.index(r['s'])] = r['occ_pct'] - r['area_pct']
        im = a.imshow(Z, origin='lower', cmap='viridis', aspect='auto', extent=[ss[0] - 2.5, ss[-1] + 2.5, hs[0] - 2.5, hs[-1] + 2.5])
        plt.colorbar(im, ax=a, label='Youden J = %occurrences - %area')
        a.plot(lim['medium']['s'], lim['medium']['h'], 'w*', ms=14, mec='k', label='medium limit')
        a.plot(lim['high']['s'], lim['high']['h'], 'ws', ms=8, mec='k', label='high limit')
        a.set_xlabel('tracing limit (percentile)'); a.set_ylabel('hard-rock limit (percentile)'); a.legend(fontsize=7, loc='lower left')
        a.set_title('a  Overlay optimisation: Youden J of the concordant zone\n(star: medium = max J; square: high = max contrast above it)',
                    fontsize=9, loc='left')
    else:
        a.axis('off'); a.text(.5, .5, 'Fixed limits: ' + lim['how'], ha='center', va='center', wrap=True, fontsize=8, transform=a.transAxes)
    a = axs[0, 1]
    pa = A.get('pa') or {}
    if pa.get('cross'):
        t = np.array(pa['t']); a.plot(t, pa['occ'], color='#b10026', label='% occurrences predicted')
        a.plot(t, 100 - np.array(pa['area']), color='#2171b5', label='% area (100 - area above the limit)')
        x = pa['cross']; a.axvline(x['t'], color='k', ls='--', lw=.7)
        a.set_title(f'b  Prediction-area: {x["occ_pct"]:.0f}% of occurrences in {x["area_pct"]:.0f}% of the area (Nd {x["Nd"]:.1f})',
                    fontsize=9, loc='left')
        a.set_xlabel('confidence limit'); a.set_ylabel('%'); a.legend(fontsize=7)
    else:
        a.axis('off'); a.text(.5, .5, 'Prediction-area needs known occurrences', ha='center', transform=a.transAxes, fontsize=8)
    a = axs[1, 0]
    ca = A.get('ca')
    if ca:
        x = np.array(ca['x']); y = np.array(ca['y'])
        a.plot(x, y, 'o', ms=3, color='#555')
        for (i0, i1), (m_, c_) in zip(ca['segments'], ca['fits']):
            xx = x[i0:i1]; a.plot(xx, m_ * xx + c_, lw=1.6)
        for b in ca['breaks']:
            a.axvline(np.log10(b), color='k', ls='--', lw=.7)
        a.set_xlabel(f'log10({ca.get("variable", "value")})'); a.set_ylabel('log10(area >= value, km2)')
        a.set_title('c  Concentration-area fractal: breaks split low / moderate / high', fontsize=9, loc='left')
    else:
        a.axis('off'); a.text(.5, .5, 'Too few distinct values for the C-A model', ha='center', transform=a.transAxes, fontsize=8)
    a = axs[1, 1]
    hb = (A.get('halo') or {}).get('buffers') or []
    if hb:
        b = [r['buffer_m'] for r in hb]
        a.plot(b, [r['Cs'] for r in hb], 'o-', color='#6a51a3', label='studentised contrast')
        a2 = a.twinx(); a2.plot(b, [r['occ_pct'] for r in hb], 's--', color='#e6550d', ms=4, label='% occurrences inside')
        a2.plot(b, [r['area_pct'] for r in hb], '^:', color='#636363', ms=4, label='% area inside')
        a2.set_ylabel('%'); a2.legend(fontsize=7, loc='lower right')
        if A['halo'].get('width'):
            a.axvline(A['halo']['width'], color='k', ls='--', lw=.7)
        a.axhline(2, color='#6a51a3', lw=.5, ls=':')
        a.set_xlabel('contact buffer (m)'); a.set_ylabel('C / s(C)')
        a.set_title(f'd  Contact-proximity halo: {A["halo"]["status"]}', fontsize=9, loc='left')
    else:
        a.axis('off'); a.text(.5, .5, 'No lithological contacts', ha='center', transform=a.transAxes, fontsize=8)
    fig.tight_layout()
    save(fig, 'st_agg_analytics.png', 'Aggregator analytics: (a) the limit search, (b) prediction-area plot, (c) concentration-'
                                      'area fractal model of the confidence, (d) the contact-buffer test for primary haloes.')
    return figs
