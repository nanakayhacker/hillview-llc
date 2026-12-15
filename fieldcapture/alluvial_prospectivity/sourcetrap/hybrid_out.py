"""Outputs of the hybrid model: CRS-tagged GeoTIFFs, square-tile and block shapefiles (.shp .shx .dbf .prj .cpg),
tables and map figures drawn in the projected coordinates of the run (easting / northing in metres, CRS name, north
arrow, scale bar, legend).

outputs/rasters   hybrid_prospectivity.tif  band 1 hybrid score (percentile 0-1), 2 class (1-5), 3 WofE posterior,
                                            4 Bel, 5 Dis, 6 Unc, 7 Pls, 8 unmixing P (soft label), 9 block id
                  hybrid_score.tif, hybrid_class.tif (single band, class colour table)
outputs/vectors   hybrid_tiles.shp  square tiles (cells aggregated so the file stays usable), mean and maximum score,
                                    class, WofE, Bel, Dis, Unc, Pls, prior and unmixing P per tile
                  hybrid_blocks.shp the analysis blocks with their held-out correlation, strength, associative factor
                                    and a one-line interpretation
                  hybrid_subzones.shp the subzones of the final model (uniform blocks or adaptive quadtree leaves):
                                    depth, size, samples, mean / max score, share of high classes
outputs/tables    hybrid_cv.csv, hybrid_folds.csv, hybrid_evidence_weights.csv, hybrid_blocks.csv,
                  hybrid_block_factors.csv, hybrid_convergence.csv
outputs/maps      st_hybrid_map.png, st_hybrid_wofe.png, st_hybrid_belief.png,
                  st_hybrid_uncertainty.png, st_hybrid_cv.png, st_hybrid_blocks.png, st_hybrid_weights.png
"""
from __future__ import annotations

import numpy as np

from ..outputs import NODATA, _csv
from .hybrid import CLASSES, COMP_LABEL

CLASS_COLOURS = {5: '#b10026', 4: '#fc4e2a', 3: '#feb24c', 2: '#ffeda0', 1: '#d9d9d9'}
STRENGTH_COLOURS = {'high': '#1a9850', 'moderate': '#91cf60', 'weak': '#fee08b', 'inverse': '#d73027',
                    'too few samples': '#f0f0f0', 'constant values': '#f0f0f0', 'not computed': '#f0f0f0'}


def crs_name(epsg):
    try:
        import pyproj
        return f'EPSG:{epsg} - {pyproj.CRS.from_epsg(int(epsg)).name}'
    except Exception:
        return f'EPSG:{epsg}'


def write(dirs, T, maps, res, LR, log=print):
    """Write the hybrid's rasters, shapefiles, tables and figures. Returns (vectors for the web map, figure captions)."""
    R_, V, Tb, M = dirs
    H = res['hybrid']
    if not H or 'hybrid_score' not in maps:
        return {}, {}
    crs = f'EPSG:{T.grid.epsg}'
    import rasterio
    keys = ['hybrid_score', 'hybrid_class', 'wofe_posterior', 'ebf_belief', 'ebf_disbelief', 'ebf_uncertainty',
            'ebf_plausibility', 'hybrid_data_p', 'hybrid_block']
    with rasterio.open(R_ / 'hybrid_prospectivity.tif', 'w', driver='GTiff', height=T.H, width=T.W, count=len(keys),
                       dtype='float32', crs=crs, transform=T.grid.transform, nodata=NODATA, compress='deflate',
                       tiled=T.W >= 256 and T.H >= 256) as o:
        for i, k in enumerate(keys, 1):
            a = np.asarray(maps[k], float).reshape(T.H, T.W)
            o.write(np.where(np.isfinite(a), a, NODATA).astype('float32'), i); o.set_band_description(i, k)
        o.update_tags(CRS_NAME=crs_name(T.grid.epsg), MODEL='hybrid: unmixing + weights of evidence + evidential belief, '
                                                          'metaheuristic-tuned under spatial-block cross-validation')
    with rasterio.open(R_ / 'hybrid_score.tif', 'w', driver='GTiff', height=T.H, width=T.W, count=1, dtype='float32',
                       crs=crs, transform=T.grid.transform, nodata=NODATA, compress='deflate') as o:
        a = np.asarray(maps['hybrid_score'], float).reshape(T.H, T.W)
        o.write(np.where(np.isfinite(a), a, NODATA).astype('float32'), 1); o.set_band_description(1, 'hybrid score (percentile 0-1)')
    with rasterio.open(R_ / 'hybrid_class.tif', 'w', driver='GTiff', height=T.H, width=T.W, count=1, dtype='uint8',
                       crs=crs, transform=T.grid.transform, nodata=0, compress='deflate') as o:
        c = np.asarray(maps['hybrid_class'], float).reshape(T.H, T.W)
        o.write(np.where(np.isfinite(c), c, 0).astype('uint8'), 1)
        o.write_colormap(1, {k: tuple(int(v[i:i + 2], 16) for i in (1, 3, 5)) + (255,) for k, v in CLASS_COLOURS.items()})
        o.set_band_description(1, '; '.join(f'{c_}={lab}' for _, c_, lab in CLASSES))
    vec = {}
    tiles, f = _tiles(T, maps, res['params'])
    if tiles is not None:
        _shp(tiles, V / 'hybrid_tiles.shp', log)
        H['tiles'] = dict(n=int(len(tiles)), size_m=float(f * T.cell), cells_per_tile=int(f * f))
        log(f'Hybrid tiles: {len(tiles):,} square tiles of {f * T.cell:g} m ({f} x {f} cells) in hybrid_tiles.shp.')
    blocks = _block_gdf(H, crs)
    if blocks is not None:
        _shp(blocks, V / 'hybrid_blocks.shp', log)
        vec['hybrid_blocks'] = blocks
    subz = _subzone_gdf(T, H, maps, crs)
    if subz is not None:
        _shp(subz, V / 'hybrid_subzones.shp', log)
        vec['hybrid_subzones'] = subz
        _csv(Tb / 'hybrid_subzones.csv', subz.drop(columns='geometry').to_dict('records'))
    _tables(Tb, H)
    figs = {}
    try:
        figs = _figures(M, T, maps, res, LR)
    except Exception as e:                                      # a figure never blocks the run
        import traceback
        log(f'Hybrid figures incomplete: {type(e).__name__}: {e}\n' + traceback.format_exc(limit=3))
    return vec, figs


def _shp(g, path, log):
    """ESRI shapefile with its .shx, .dbf, .prj (the CRS) and .cpg (UTF-8) files."""
    try:
        g.to_file(path, driver='ESRI Shapefile', encoding='UTF-8')
        cpg = path.with_suffix('.cpg')
        if not cpg.exists():
            cpg.write_text('UTF-8', encoding='ascii')
    except Exception as e:
        log(f'Shapefile {path.name} skipped: {e}')


def _tiles(T, maps, params):
    import geopandas as gpd
    import shapely
    hy = np.asarray(maps['hybrid_score'], float).reshape(T.H, T.W)
    valid = np.isfinite(hy)
    nv = int(valid.sum())
    if not nv:
        return None, 1
    tm = float(params.get('hybrid_tile_m', 0) or 0)
    mx = int(params.get('hybrid_max_tiles', 60000))
    f = max(1, int(round(tm / T.cell))) if tm > 0 else max(1, int(np.ceil(np.sqrt(nv / mx))))
    while nv / (f * f) > 500_000:                               # never write an unusable file
        f += 1
    Hp, Wp = -(-T.H // f) * f, -(-T.W // f) * f

    def agg(a, how='mean'):
        a = np.asarray(a, float).reshape(T.H, T.W)
        p = np.full((Hp, Wp), np.nan); p[:T.H, :T.W] = a
        b = p.reshape(Hp // f, f, Wp // f, f)
        ok = np.isfinite(b)
        if how == 'max':
            return np.where(ok.any((1, 3)), np.nanmax(np.where(ok, b, -np.inf), axis=(1, 3)), np.nan)
        s = np.where(ok, b, 0).sum((1, 3)); c = ok.sum((1, 3))
        return np.where(c > 0, s / np.maximum(c, 1), np.nan), c
    mean, cnt = agg(hy)
    keep = cnt > 0
    ii, jj = np.nonzero(keep)
    x0 = T.grid.x0 + jj * f * T.cell; x1 = x0 + f * T.cell          # square tiles, also at the grid edge
    y1 = T.grid.y1 - ii * f * T.cell; y0 = y1 - f * T.cell
    cls_of = lambda v: np.select([v >= t for t, _, _ in CLASSES[:-1]], [c for _, c, _ in CLASSES[:-1]], 1)
    d = dict(TILE_ID=np.arange(1, len(ii) + 1), ROW=ii + 1, COL=jj + 1, CELLS=cnt[keep].astype(int),
             HYB_MEAN=np.round(mean[keep], 4), HYB_MAX=np.round(agg(hy, 'max')[keep], 4))
    d['CLS_MEAN'] = cls_of(d['HYB_MEAN']).astype(int)
    d['CLS_MAX'] = cls_of(d['HYB_MAX']).astype(int)
    for k, fld in (('wofe_posterior', 'WOFE'), ('ebf_belief', 'BEL'), ('ebf_disbelief', 'DIS'), ('ebf_uncertainty', 'UNC'),
                   ('ebf_plausibility', 'PLS'), ('prior', 'PRIOR'), ('hybrid_data_p', 'DATA_P')):
        if k in maps:
            d[fld] = np.round(agg(maps[k])[0][keep], 4)
    blk = agg(maps['hybrid_block'], 'max')
    d['BLOCK'] = np.nan_to_num(blk[keep], nan=-1).astype(int)
    return gpd.GeoDataFrame(d, geometry=shapely.box(x0, y0, x1, y1), crs=f'EPSG:{T.grid.epsg}'), f


def _subzone_gdf(T, H, maps, crs):
    """The subzones of the final model (uniform blocks or adaptive quadtree leaves) with their sample count, depth in
    the hierarchy and summary of the hybrid score inside: one polygon per subzone for GIS."""
    import geopandas as gpd
    import shapely
    subs = (H.get('final') or {}).get('subzones') or []
    role, kind = 'model', str(H['final'].get('block_kind', 'uniform'))
    BA = H.get('blocks_analysis') or {}
    if len(subs) <= 1 and len(BA.get('subzones') or []) > 1:
        subs, role, kind = BA['subzones'], 'analysis', str(BA.get('kind', 'uniform'))
    if not subs:
        return None
    rho = {}
    for r in BA.get('rows') or []:
        if r.get('rho') is not None:
            rho.setdefault(r['label'], []).append((r['rho'], r['n']))
    sc = np.asarray(maps['hybrid_score'], float).reshape(T.H, T.W)
    cl = np.asarray(maps['hybrid_class'], float).reshape(T.H, T.W)
    recs, geoms = [], []
    for z in subs:
        x0, y0, x1, y1 = z['bounds']
        c0 = int(round((x0 - T.grid.x0) / T.cell)); c1 = int(round((x1 - T.grid.x0) / T.cell))
        r0 = int(round((T.grid.y1 - y1) / T.cell)); r1 = int(round((T.grid.y1 - y0) / T.cell))
        a = sc[r0:r1, c0:c1]; k = cl[r0:r1, c0:c1]; ok = np.isfinite(a)
        n = int(ok.sum())
        recs.append(dict(SUBZONE=z['label'], ID=int(z['id']), DEPTH=z['depth'], SIDE_M=z['side_m'], SAMPLES=z['samples'],
                         CELLS=n, AREA_HA=round(n * T.cell ** 2 / 1e4, 2),
                         SCORE_MEAN=round(float(a[ok].mean()), 4) if n else None,
                         SCORE_MAX=round(float(a[ok].max()), 4) if n else None,
                         HIGH_PCT=round(100 * float((k[ok] >= 4).mean()), 2) if n else None,
                         RHO_OOF=(round(sum(a_ * w_ for a_, w_ in rho[z['label']]) / max(sum(w_ for _, w_ in rho[z['label']]), 1), 3)
                                  if z['label'] in rho else None),
                         KIND=kind, ROLE=role))
        geoms.append(shapely.box(x0, y0, x1, y1))
    return gpd.GeoDataFrame(recs, geometry=geoms, crs=crs)


def _block_gdf(H, crs):
    import geopandas as gpd
    import shapely
    rows = H.get('blocks_analysis', {}).get('rows') or []
    if not rows:
        return None
    recs, geoms = [], []
    for r in rows:
        fa = (r.get('factors') or {}).get('associative_factor') or {}
        recs.append(dict(BLOCK=r['block'], LABEL=r['label'], LAYER=str(r['layer'])[:60], N=r['n'],
                         RHO=r.get('rho'), P=r.get('p'), STRENGTH=r['strength'], RHO_DATA=r.get('rho_data'),
                         RHO_IDW=r.get('rho_idw'), EIG1=fa.get('eigenvalue'),
                         FACTOR='; '.join(fa.get('with_gold') or [])[:250], TEXT=str(r.get('interpretation', ''))[:250]))
        geoms.append(shapely.box(*r['bounds']))
    return gpd.GeoDataFrame(recs, geometry=geoms, crs=crs)


def _tables(Tb, H):
    _csv(Tb / 'hybrid_cv.csv', [dict(method=k, label=v['label'], pooled_spearman=v['pooled'], fold_mean=v['fold_mean'],
                                     fold_sd=v['fold_sd'], **{f'layer:{n}': x for n, x in v['per_layer'].items()})
                                for k, v in H['cv'].items()])
    _csv(Tb / 'hybrid_folds.csv', [dict(fold=r['fold'], optimiser=r['optimiser'], blocks=r['blocks'],
                                        **{f'inner:{k}': v for k, v in r['inner'].items()},
                                        **{f'outer:{k}': v for k, v in r['outer'].items()}) for r in H['outer']])
    _csv(Tb / 'hybrid_evidence_weights.csv', [dict(layer=e['name'], reliability=e['alpha'], contrast=e['contrast'], cls=c['label'],
                                                   W=c['W'], Bel=c['Bel'], Dis=c['Dis'], train_cells=c['train_cells'],
                                                   soft_deposit_units=c['soft_deposit_units'])
                                              for e in H['evidence'] for c in e['classes']])
    rows = H['blocks_analysis']['rows']
    _csv(Tb / 'hybrid_blocks.csv', [dict(block=r['label'], layer=r['layer'], n=r['n'], rho=r.get('rho'), p=r.get('p'),
                                         strength=r['strength'], rho_data=r.get('rho_data'), rho_idw=r.get('rho_idw'),
                                         interpretation=r.get('interpretation')) for r in rows])
    fr = []
    for r in rows:
        fa = r.get('factors') or {}
        for s in fa.get('simple', []):
            fr.append(dict(block=r['label'], layer=r['layer'], kind='correlation', factor=s['factor'], value=s['rho'], p=s['p']))
        for s in fa.get('partial', []):
            fr.append(dict(block=r['label'], layer=r['layer'], kind='partial correlation', factor=s['factor'], value=s['partial'], p=s['p']))
        for e in fa.get('eigen', []):
            fr.append(dict(block=r['label'], layer=r['layer'], kind=f'eigenvalue {e["component"]}', factor='', value=e['eigenvalue'],
                           p=None, share=e['share'], kaiser=e['kaiser'], loadings='; '.join(f'{k}={v}' for k, v in e['loadings'].items())))
        for k, v in (r.get('drop_one') or {}).items():
            fr.append(dict(block=r['label'], layer=r['layer'], kind='drop-one fall in rho', factor=k, value=v, p=None))
    if fr:
        _csv(Tb / 'hybrid_block_factors.csv', fr)
    conv = []
    for k, h in H['final']['hist'].items():
        for i, v in enumerate(h, 1):
            conv.append(dict(optimiser=k, evaluation=i, best_so_far=round(float(v), 5)))
    _csv(Tb / 'hybrid_convergence.csv', conv)


# ---------------------------------------------------------------------------------------------------- figures
def _nice(x):
    e = 10 ** np.floor(np.log10(x)); m = x / e
    return (1 if m < 2 else 2 if m < 5 else 5) * e


def decorate(ax, T, fig=None):
    """Projected-coordinate axes, CRS label, north arrow and scale bar."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    import matplotlib.font_manager as fm
    fmt = FuncFormatter(lambda v, p: f'{v:,.0f}')
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(MaxNLocator(5)); ax.yaxis.set_major_locator(MaxNLocator(5, prune='lower'))
    ax.tick_params(labelsize=6.5)
    plt.setp(ax.get_yticklabels(), rotation=90, va='center')
    ax.set_xlabel('Easting (m)', fontsize=7.5); ax.set_ylabel('Northing (m)', fontsize=7.5)
    ax.grid(color='k', alpha=.12, lw=.5)
    width = T.W * T.cell
    L = _nice(width / 5)
    sb = AnchoredSizeBar(ax.transData, L, f'{L / 1000:g} km' if L >= 1000 else f'{L:g} m', 'lower left', pad=.4,
                         color='k', frameon=True, size_vertical=T.H * T.cell / 150, fontproperties=fm.FontProperties(size=7))
    sb.patch.set_alpha(.8)
    ax.add_artist(sb)
    ax.annotate('N', xy=(.955, .965), xytext=(.955, .84), xycoords='axes fraction', ha='center', va='center',
                fontsize=10, fontweight='bold', arrowprops=dict(facecolor='k', width=2.5, headwidth=8, headlength=8))
    ax.text(.995, .005, crs_name(T.grid.epsg), transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5,
            bbox=dict(fc='white', ec='none', alpha=.75, pad=1.5))


def _figures(M, T, maps, res, LR):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    H = res['hybrid']; figs = {}
    ext = [T.grid.x0, T.grid.x0 + T.W * T.cell, T.grid.y1 - T.H * T.cell, T.grid.y1]
    img = lambda a: np.ma.masked_invalid(np.asarray(a, float).reshape(T.H, T.W))

    def save(fig, name, caption):
        fig.savefig(M / name, dpi=150, bbox_inches='tight'); plt.close(fig); figs[name] = caption

    def samples(ax, legend):
        for i, R in enumerate(LR):
            S = R['S']; c = S['cell']
            ax.scatter(T.grid.x0 + (c % T.W + .5) * T.cell, T.grid.y1 - (c // T.W + .5) * T.cell, s=7,
                       c='k' if i == 0 else '#2171b5', marker='o' if i == 0 else '^', lw=0, zorder=4)
            legend.append(Line2D([], [], ls='', marker='o' if i == 0 else '^', color='k' if i == 0 else '#2171b5', ms=4,
                                 label=f'{S["name"]} ({len(S["obs"])} samples)'))

    def blocks(ax, legend):
        f = H['final']
        subs = f.get('subzones') or []
        if len(subs) > 1:
            from matplotlib.patches import Rectangle
            for z_ in subs:
                x0, y0, x1, y1 = z_['bounds']
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='#08306b', lw=.8, ls='--', zorder=3))
                if len(subs) <= 40:
                    ax.text(x0 + .03 * (x1 - x0), y1 - .03 * (y1 - y0), z_['label'], fontsize=5.5, color='#08306b',
                            va='top', ha='left', zorder=4)
            sm = min(z_['side_m'] for z_ in subs)
            legend.append(Line2D([], [], color='#08306b', lw=.8, ls='--',
                                 label=(f'model subzones ({len(subs)}, smallest {sm / 1000:.2f} km)' if f.get('block_kind') == 'adaptive'
                                        else f'model blocks ({sm / 1000:.1f} km)')))
        z = maps['zones'].reshape(T.H, T.W)
        if (z > 0).any():
            ax.contour((z > 0).astype(float), levels=[.5], colors='#00ffff', linewidths=1.0, extent=ext, origin='upper', zorder=3)
            legend.append(Line2D([], [], color='#00ffff', lw=1, label='source zones (unmixing)'))

    # 1 classified map
    fig, ax = plt.subplots(figsize=(10, 10 * T.H / T.W + 1.2))
    cl = np.asarray(maps['hybrid_class'], float)
    cmap = ListedColormap([CLASS_COLOURS[k] for k in (1, 2, 3, 4, 5)])
    ax.imshow(img(cl), extent=ext, cmap=cmap, norm=BoundaryNorm([.5, 1.5, 2.5, 3.5, 4.5, 5.5], 5), interpolation='nearest')
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    leg = [Patch(color=CLASS_COLOURS[c], label=f'{lab} ({np.sum(cl == c) * T.cell ** 2 / 1e6:.2f} km2)') for _, c, lab in CLASSES]
    samples(ax, leg); blocks(ax, leg)
    decorate(ax, T)
    ax.legend(handles=leg, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=7.5, title='Hybrid source prospectivity',
              title_fontsize=8, frameon=False)
    cv = H['cv']
    ax.set_title(f'Hybrid source prospectivity: held-out score {cv["hybrid"]["pooled"]:.2f} (unmixing alone '
                 f'{cv["data"]["pooled"]:.2f}, inverse distance {cv["idw"]["pooled"]:.2f})', fontsize=9, loc='left')
    save(fig, 'st_hybrid_map.png', 'Hybrid source prospectivity in five classes by area (top 2%, 2-5%, 5-10%, 10-25%, rest), in '
                                   f'the projected coordinates of the run ({crs_name(T.grid.epsg)}). The classes rank '
                                   'ground; they are not probabilities of a deposit.')
    # 2 components, each a map of its own in the class style of the aggregator (mapstyle)
    from . import mapstyle as MS

    def over(ax):
        leg = []
        samples(ax, leg); blocks(ax, leg)
        return leg

    for k, fname, title, cols, names, good, cap in (
            ('wofe_posterior', 'st_hybrid_wofe.png', 'Weights-of-evidence POSTERIOR of source ground\ntrained on the unmixing\'s '
             'soft labels (probability that a cell is source ground)', MS.HOT, MS.TOP_NAMES, True,
             'Weights-of-evidence posterior (trained on the unmixing\'s soft labels) in classes by share of the ground.'),
            ('ebf_belief', 'st_hybrid_belief.png', 'BELIEF that the ground is source ground (Dempster-Shafer, Bel)\nevidential '
             'belief functions on the evidence classes, combined by Dempster\'s rule', MS.HOT, MS.TOP_NAMES, True,
             'Belief (Bel) from the evidential belief functions, in classes by share of the ground.'),
            ('ebf_uncertainty', 'st_hybrid_uncertainty.png', 'UNCERTAINTY of the evidence (Dempster-Shafer, Unc = 1 - Bel - Dis)'
             '\nlow: the evidence is decisive either way; high: it says little', MS.COOL,
             ['Most certain 1%', '1-5%', '5-10%', '10-25%', 'Rest (75%)'], False,
             'Uncertainty (Unc) from the evidential belief functions, in classes by share of the ground (dark: the '
             'evidence is most decisive; high uncertainty: the evidence says little either way).')):
        v = np.asarray(maps.get(k, []), float)
        if v.size != T.H * T.W or not np.isfinite(v).any():
            continue
        save(MS.class_map(T, MS.area_classes(v, good), v, cols, names, title, fmt=MS.g, overlay=over), fname, cap)
    # 3 cross-validation and convergence
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ks = [k for k in ('hybrid', 'equal', 'data', 'wofe', 'ebf', 'prior', 'idw') if k in cv] + \
         [k for k in cv if k.startswith('opt:')]
    lab = {'hybrid': 'Optimised hybrid (nested)', 'equal': 'Equal-weight hybrid', 'data': 'Unmixing alone',
           'wofe': 'Weights of evidence alone', 'ebf': 'Belief alone', 'prior': 'Plausibility alone', 'idw': 'Inverse distance'}
    y = np.arange(len(ks))
    vals = [cv[k]['pooled'] if cv[k]['pooled'] is not None else np.nan for k in ks]
    cols = ['#08519c' if k == 'hybrid' else '#bdbdbd' if k == 'idw' else '#9ecae1' if not k.startswith('opt:') else '#c7e9c0' for k in ks]
    a.barh(y, vals, color=cols, height=.7)
    for yy, k in enumerate(ks):
        a.plot(cv[k]['folds'], [yy] * len(cv[k]['folds']), 'o', ms=2.5, color='#525252', zorder=3)
        v = vals[yy]
        if np.isfinite(v):
            a.text(v + (.006 if v >= 0 else -.006), yy - .3, f'{v:.3f}', va='center', ha='left' if v >= 0 else 'right', fontsize=7)
    a.set_yticks(y); a.set_yticklabels([lab.get(k, f'Hybrid, {k[4:]} in every fold') for k in ks], fontsize=7.5)
    a.axvline(0, color='k', lw=.6); a.set_ylim(len(ks) - .5, -.5)
    a.set_xlabel(f'held-out score: {H["objective_label"]} (bars: pooled; dots: each fold)', fontsize=7.5)
    a.set_title(H['fold_desc'], fontsize=9, loc='left')
    for k, h in H['final']['hist'].items():
        b.plot(np.arange(1, len(h) + 1), h, lw=1.2, label=f'{k} ({H["final"]["inner"][k]:.3f})')
    b.set_xlabel('objective evaluations'); b.set_ylabel('best inner cross-validated correlation')
    b.legend(fontsize=7, title=f'final model: {H["final"]["optimiser"]} chosen', title_fontsize=7.5)
    b.set_title('Optimiser convergence (final model)', fontsize=9, loc='left')
    fig.tight_layout()
    save(fig, 'st_hybrid_cv.png', 'Left: every method scored on the same spatial-block folds (samples held out with their '
                                  'neighbours). The optimised hybrid chooses its optimiser, weights, reliabilities and block '
                                  'size inside each training fold, so its score includes those choices. Right: convergence '
                                  'of each optimiser for the final model.')
    # 4 blocks
    BA = H['blocks_analysis']; rows = BA['rows']
    if rows:
        fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw=dict(width_ratios=[1.1, 1]))
        a.imshow(img(maps['hybrid_score']), extent=ext, cmap='Greys', vmin=0, vmax=1, alpha=.5, interpolation='nearest')
        main = max({r['layer'] for r in rows}, key=lambda L: sum(r['n'] for r in rows if r['layer'] == L))
        for r in rows:
            if r['layer'] != main:
                continue
            x0, y0, x1, y1 = r['bounds']
            a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc=STRENGTH_COLOURS.get(r['strength'], '#f0f0f0'), ec='k',
                                      lw=.6, alpha=.6))
            a.text((x0 + x1) / 2, (y0 + y1) / 2, f'{r["label"]}\nn={r["n"]}' + (f'\nrho {r["rho"]:.2f}' if r.get('rho') is not None else ''),
                   ha='center', va='center', fontsize=6.5)
        a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3])
        decorate(a, T)
        a.legend(handles=[Patch(color=c, label=s) for s, c in STRENGTH_COLOURS.items() if s in {r['strength'] for r in rows}],
                 fontsize=7, loc='upper left', bbox_to_anchor=(0, -.1), ncol=3, frameon=False)
        a.set_title(f'Held-out correlation per block ({main})', fontsize=9, loc='left')
        any_ = False
        for r in rows:
            e = (r.get('factors') or {}).get('eigen')
            if e:
                b.plot([x['component'] for x in e], [x['eigenvalue'] for x in e], 'o-', ms=3, label=f'{r["label"]} ({r["layer"]})')
                any_ = True
        b.axhline(1, color='#e31a1c', lw=.8, ls='--', label='Kaiser: eigenvalue 1')
        b.set_xlabel('component'); b.set_ylabel('eigenvalue of the rank-correlation matrix')
        b.set_title('Eigenvalues: blocks with a moderate or high correlation' if any_ else
                    'No block reached a moderate correlation: no factor analysis', fontsize=9, loc='left')
        b.legend(fontsize=6.5)
        fig.tight_layout()
        save(fig, 'st_hybrid_blocks.png', 'Left: the out-of-fold correlation between predicted and measured gold in each '
                                          'block. Right: for blocks with a moderate or high correlation, the eigenvalues of the '
                                          'rank-correlation matrix of the gold and its candidate factors; components above 1 '
                                          'carry shared variation (see the factor table for the loadings).')
    # 5 evidence weights
    ev = H['evidence']
    if ev:
        n = len(ev)
        fig, axs = plt.subplots(n, 1, figsize=(9, 1.0 + 0.32 * sum(len(e['classes']) for e in ev) + 0.5 * n), squeeze=False)
        for a, e in zip(axs[:, 0], ev):
            c = e['classes']; y = np.arange(len(c))
            W = [x['W'] for x in c]
            a.barh(y, W, color=['#d73027' if w > 0 else '#4575b4' for w in W], height=.7)
            a.set_yticks(y); a.set_yticklabels([x['label'] for x in c], fontsize=7); a.invert_yaxis()
            a.axvline(0, color='k', lw=.6)
            a.set_title(f'{e["name"]}: reliability {e["alpha"]:.2f}, contrast x reliability {e["contrast"]:.2f}', fontsize=8.5, loc='left')
            a.tick_params(axis='x', labelsize=7)
        axs[-1, 0].set_xlabel('weight of evidence W = ln P(class | source) / P(class | not source)  (whole area)')
        fig.tight_layout()
        save(fig, 'st_hybrid_weights.png', 'Weights of evidence of every class (red: more source ground than expected, blue: '
                                           'less), learnt from the unmixing\'s soft labels over the sampled ground. The '
                                           'reliability is the optimiser\'s weight on the layer (0 ignored, 1 full).')
    return figs
