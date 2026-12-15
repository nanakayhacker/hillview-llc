"""Outputs of a Source -> Pathway -> Trap run: GIS rasters and vectors, tables, figures, web layers, reports, bundle.

outputs/rasters   source_tracing.tif (source likelihood, source probability, plausibility prior, zones, placer
                  potential, trap efficiency, placer supply, dispersion), <layer>_unmixing.tif (concentration,
                  P(above threshold), 95th percentile, resolution, recovery), geomorphology.tif
outputs/vectors   source_pathway_trap.gpkg (every layer) and one shapefile each: source units, source zones,
                  source-to-trap paths, follow-up sites, samples (with fitted and held-out values)
outputs/tables    samples, units, model variants, smoothing curves, zones, paths, follow-up, validation (CSV)
outputs/maps      st_map_prior.png, st_map_source_probability.png, st_map_source_likelihood.png, st_map_placer.png,
                  st_cv.png, st_hawkes.png, st_resolution_L<n>.png, st_recovery_L<n>.png, st_geo_ksn.png,
                  st_geo_chi.png, st_geo_slope_break.png, st_geo_twi.png (one map per figure: mapstyle.py)
outputs/report    source_pathway_trap_report.pdf / .docx
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..outputs import NODATA, _csv, _hex, _rgba, _save_png, _warp_png

SLUG = 'source_pathway_trap'


def _slug(s):
    return (re.sub(r'[^A-Za-z0-9]+', '_', Path(str(s)).stem).strip('_').lower() or 'layer')[:30]


def _d(T):
    return SimpleNamespace(transform=T.grid.transform, W=T.W, H=T.H, cell=T.cell, crs=f'EPSG:{T.grid.epsg}', epsg=T.grid.epsg)


def _tif(path, T, bands, names):
    import rasterio
    with rasterio.open(path, 'w', driver='GTiff', height=T.H, width=T.W, count=len(bands), dtype='float32',
                       crs=f'EPSG:{T.grid.epsg}', transform=T.grid.transform, nodata=NODATA, compress='deflate') as o:
        for i, (b, nm) in enumerate(zip(bands, names), 1):
            a = np.asarray(b, float).reshape(T.H, T.W)
            o.write(np.where(np.isfinite(a), a, NODATA).astype('float32'), i); o.set_band_description(i, nm)


def _polys(T, lab, crs):
    import geopandas as gpd
    import shapely
    from rasterio import features as rfeat
    L = lab.reshape(T.H, T.W).astype(np.int32)
    g, v = [], []
    for geom, val in rfeat.shapes(L, mask=L >= 0, transform=T.grid.transform, connectivity=4):
        g.append(shapely.geometry.shape(geom)); v.append(int(val))
    if not g:
        return None
    return gpd.GeoDataFrame(dict(UNIT=v), geometry=g, crs=crs).dissolve('UNIT', as_index=False)


def write_all(rdir, T, LR, maps, res, path_geoms, log=print, progress=lambda *a, **k: None):
    import geopandas as gpd
    rdir = Path(rdir); out = rdir / 'outputs'; work = rdir / 'work'; web = rdir / 'web'
    R_, V, Tb, M, Rp = (out / s for s in ('rasters', 'vectors', 'tables', 'maps', 'report'))
    for p in (R_, V, Tb, M, Rp, web):
        p.mkdir(parents=True, exist_ok=True)
    crs = f'EPSG:{T.grid.epsg}'
    files = dict(rasters=[], vectors=[], tables=[], maps=[], report=[])

    # ------------------------------------------------------------------ rasters
    keys = [k for k in ('source_likelihood', 'source_probability', 'prior', 'zones', 'placer_potential', 'trap_efficiency',
                        'placer_supply', 'dispersion') if k in maps]
    zl = np.where(maps['zones'] > 0, maps['zones'], np.nan)
    _tif(R_ / 'source_tracing.tif', T, [zl if k == 'zones' else maps[k] for k in keys], keys)
    _tif(R_ / 'source_likelihood.tif', T, [maps['source_likelihood']], ['source_likelihood'])
    _tif(R_ / 'placer_potential.tif', T, [maps['placer_potential']], ['placer_potential'])
    for i, R in enumerate(LR, 1):
        nm = f'{_slug(R["S"]["name"])}_unmixing.tif'
        _tif(R_ / nm, T, [maps[f'L{i}_{k}'] for k in ('concentration', 'p_above', 'p95', 'resolution', 'recovery')],
             ['source_concentration', 'p_above_threshold', 'concentration_p95', 'resolution', 'recovery'])
        R['raster'] = nm
    if (work / 'geomorph.tif').exists():
        shutil.copy(work / 'geomorph.tif', R_ / 'geomorphology.tif')
    np.savez_compressed(work / 'st_maps.npz', **{k: np.asarray(v, np.float32) for k, v in maps.items()})
    progress(0.2, 'Vectors')

    # ------------------------------------------------------------------ vectors
    gpkg = V / f'{SLUG}.gpkg'
    if gpkg.exists():
        gpkg.unlink()
    vec = {}

    def save(g, name):
        if g is None or not len(g):
            return
        g = g.copy()
        g.to_file(gpkg, layer=name, driver='GPKG')
        try:
            g.to_file(V / f'{name}.shp')
        except Exception as e:                       # shapefile limits (field names) never block the run
            log(f'Shapefile {name} skipped: {e}')
        vec[name] = g

    for i, R in enumerate(LR, 1):
        S, U = R['S'], R['U']; tag = _slug(S['name'])
        up = _polys(T, U['lab'], crs)
        rows = _unit_rows(R)
        if up is not None:
            df = up.merge(gpd.GeoDataFrame(rows).drop(columns=[], errors='ignore'), on='UNIT', how='left')
            save(gpd.GeoDataFrame(df, geometry='geometry', crs=crs), f'source_units_{tag}')
        _csv(Tb / f'units_{tag}.csv', rows)
        srows = _sample_rows(R, T)
        _csv(Tb / f'samples_{tag}.csv', srows)
        save(gpd.GeoDataFrame(srows, geometry=gpd.points_from_xy([r['X'] for r in srows], [r['Y'] for r in srows]), crs=crs),
             f'samples_{tag}')
        R['tag'] = tag
    zones = res['zones']
    if zones:
        zp = _polys(T, np.where(maps['zones'] > 0, maps['zones'], -1).astype(np.int64), crs)
        if zp is not None:
            zp = zp.rename(columns={'UNIT': 'ZONE'}).merge(gpd.GeoDataFrame(zones), on='ZONE', how='left')
            save(gpd.GeoDataFrame(zp, geometry='geometry', crs=crs), 'source_zones')
    _csv(Tb / 'source_zones.csv', zones)
    if res['paths'] and path_geoms:
        save(gpd.GeoDataFrame(res['paths'], geometry=path_geoms, crs=crs), 'source_to_trap_paths')
    _csv(Tb / 'source_to_trap_paths.csv', res['paths'])
    if res['followup']:
        save(gpd.GeoDataFrame(res['followup'], geometry=gpd.points_from_xy([s['X'] for s in res['followup']],
                                                                         [s['Y'] for s in res['followup']]), crs=crs), 'followup_sites')
    _csv(Tb / 'followup_sites.csv', res['followup'])
    if (work / 'contacts.gpkg').exists():
        save(gpd.read_file(work / 'contacts.gpkg'), 'contacts')
    if (work / 'structure_intersections.gpkg').exists():
        save(gpd.read_file(work / 'structure_intersections.gpkg'), 'structure_intersections')
    # tables
    var = []
    for R in LR:
        for v in R['variants']:
            var.append(dict(layer=R['S']['name'], **{k: v.get(k) for k in ('key', 'label', 'lam', 'rmse_log10', 'median_err',
                                                                            'r2_log', 'spearman', 'within_2x', 'p_value', 'gain',
                                                                            'decision', 'selected')}))
        var.append(dict(layer=R['S']['name'], key='baseline_idw', label='Baseline: inverse-distance weighting',
                        rmse_log10=R['idw']['rmse_log10'], median_err=R['idw']['median_err'], r2_log=R['idw']['r2_log'],
                        spearman=R['idw']['spearman'], within_2x=R['idw']['within_2x'], p_value=R['idw'].get('p_vs_model')))
        var.append(dict(layer=R['S']['name'], key='baseline_median', label='Baseline: geometric median',
                        rmse_log10=R['median']['rmse_log10'], median_err=R['median']['median_err'], p_value=R['median'].get('p_vs_model')))
    _csv(Tb / 'model_variants.csv', var)
    _csv(Tb / 'smoothing_curves.csv', [dict(layer=R['S']['name'], variant=v['key'], lam=c['lam'], rmse_log10=c['rmse'],
                                            median_err=c['median']) for R in LR for v in R['variants'] for c in v.get('curve', [])])
    val = [dict(score=k, **v) for k, v in (res['validation'] or {}).items() if v]
    if val:                                   # needs at least 3 known occurrence cells
        _csv(Tb / 'validation_known_occurrences.csv', val)
    if res['placer_check']:                   # needs a concentrate / placer-grade layer
        _csv(Tb / 'placer_consistency.csv', res['placer_check'])
    hfigs = {}
    if res.get('hybrid') and 'hybrid_score' in maps:
        progress(0.35, 'Hybrid outputs')
        from . import hybrid_out
        try:
            hv, hfigs = hybrid_out.write((R_, V, Tb, M), T, maps, res, LR, log)
            for k, g in hv.items():
                g.to_file(gpkg, layer=k, driver='GPKG'); vec[k] = g
        except Exception as e:
            import traceback
            log(f'Hybrid outputs incomplete: {type(e).__name__}: {e}\n' + traceback.format_exc(limit=3))
    if (res.get('aggregator') or {}).get('class_area') and 'agg_class' in maps:
        progress(0.4, 'Aggregator outputs')
        from . import aggregator_out
        try:
            av, afigs = aggregator_out.write((R_, V, Tb, M), T, maps, res, log)
            for k, g in av.items():
                g.to_file(gpkg, layer=k, driver='GPKG'); vec[k] = g
            hfigs.update(afigs)
        except Exception as e:
            import traceback
            log(f'Aggregator outputs incomplete: {type(e).__name__}: {e}\n' + traceback.format_exc(limit=3))
    (out / 'tables' / 'source_pathway_trap.json').write_text(json.dumps(res, indent=1, default=_j), encoding='utf-8')
    progress(0.45, 'Figures')

    # ------------------------------------------------------------------ figures
    figs = {}
    try:
        figs = figures(M, T, LR, maps, res, vec)
    except Exception as e:                            # a figure never blocks the run
        log(f'Figures incomplete: {type(e).__name__}: {e}')
    figs.update(hfigs)
    progress(0.65, 'Web map layers')
    web_layers(web, T, LR, maps, res, vec)
    progress(0.8, 'Reports')
    if res['params'].get('write_report', True):
        try:
            from . import report
            res['_maps_dir'] = str(M)
            blocks = report.blocks(res, LR, figs, T)
            from ..report import write_docx, write_pdf
            write_pdf(blocks, Rp / f'{SLUG}_report.pdf', name='Source-Pathway-Trap Gold Tracing')
            write_docx(blocks, Rp / f'{SLUG}_report.docx', name='Source-Pathway-Trap Gold Tracing')
        except Exception as e:
            import traceback
            log(f'Report incomplete: {type(e).__name__}: {e}\n' + traceback.format_exc(limit=3))
        res.pop('_maps_dir', None)
    for sub in files:
        files[sub] = sorted(p.name for p in (out / sub).glob('*') if p.is_file())
    from ..outputs import bundle
    z = bundle(rdir, f'{SLUG}_{res.get("run_id") or "run"}')
    log(f'Outputs: {sum(len(v) for v in files.values())} files; bundle {z.name}.')
    return dict(files=files, bundle=z.name, zones=len(zones), followup=len(res['followup']), figures=figs)


def _j(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _f(v, nd=4):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def _unit_rows(R):
    U = R['U']; K = len(U['cells'])
    res = R['res'] if R['res'] is not None else np.full(K, np.nan)
    rows = []
    for k in range(K):
        r = dict(UNIT=k, AREA_HA=_f(U['area_m2'][k] / 1e4, 2), CENT_X=_f(U['cx'][k], 1), CENT_Y=_f(U['cy'][k], 1),
                 C_EST=_f(R['chat'][k]), C_P5=_f(R['p5'][k]), C_P50=_f(R['p50'][k]), C_P95=_f(R['p95'][k]),
                 P_ABOVE=_f(R['pex'][k], 3), ANOMALOUS=bool(R['pex'][k] >= .5), RESOL=_f(res[k], 3), RECOV=_f(R['rec'][k], 2),
                 TRUNC=bool(U['truncated'][k]))
        if 'hawkes' in R:
            h = R['hawkes']
            r.update(OBS=_f(R['S']['obs'][k]), HAWKES_P=_f(h['P'][k] / 1e4, 3), HAWKES_INC=_f(h['inc'][k] / 1e4, 3),
                     UNMIX_P=_f(h['Pmodel'][k] / 1e4, 3), DOWNSTREAM=int(U['dn'][k]))
        rows.append(r)
    return rows


def _sample_rows(R, T):
    S = R['S']; U = R['U']
    rows = []
    for j in range(len(S['obs'])):
        c = int(S['cell'][j])
        r = dict(SAMPLE=j, X=_f(T.grid.x0 + (c % T.W + .5) * T.cell, 1), Y=_f(T.grid.y1 - (c // T.W + .5) * T.cell, 1),
                 OBS=_f(S['obs'][j]), FIT=_f(R['fit'][j]), CV_PRED=_f(R['C']['p'][j]), CV_ERR=_f(R['C']['e'][j], 3),
                 IDW_PRED=_f(R['base']['p_idw'][j]), FOLD=int(R['folds'][j]), UNIT=int(U['lab'][c]),
                 N_MERGED=int(S['n_merged'][j]))
        if 'hawkes' in R:
            h = R['hawkes']
            r.update(AREA_UP_HA=_f(h['A_up'][j] / 1e4, 2), HAWKES_P=_f(h['P'][j] / 1e4, 3), HAWKES_INC=_f(h['inc'][j] / 1e4, 3),
                     TRUNC=bool(U['truncated'][j]))
        rows.append(r)
    return rows


# ---------------------------------------------------------------------------------------------------- figures
def figures(M, T, LR, maps, res, vec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figs = {}
    ext = [T.grid.x0, T.grid.x0 + T.W * T.cell, T.grid.y1 - T.H * T.cell, T.grid.y1]

    def save(fig, name, caption):
        fig.savefig(M / name, dpi=150, bbox_inches='tight'); plt.close(fig); figs[name] = caption

    # 1 maps: one map per figure in the class style of the aggregator (mapstyle)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from . import mapstyle as MS

    def marks(ax, zones=True, paths=False):
        h = []
        if paths and 'source_to_trap_paths' in vec:
            for g_ in vec['source_to_trap_paths'].geometry:
                for part in getattr(g_, 'geoms', [g_]):
                    x, y = part.xy; ax.plot(x, y, color='#08519c', lw=1, zorder=3)
            h.append(Line2D([], [], color='#08519c', lw=1, label='Flow path from a source zone'))
        z = maps['zones'].reshape(T.H, T.W)
        if zones and (z > 0).any():
            ax.contour((z > 0).astype(float), levels=[.5], colors='k', linewidths=.9, extent=ext, origin='upper', zorder=4)
            h.append(Line2D([], [], color='k', lw=.9, label='Source zone'))
        for i_, R in enumerate(LR):
            S = R['S']; x, y = MS.cell_xy(T, S['cell'])
            dr = S['spec']['transport'] == 'drainage'
            ax.scatter(x, y, s=9, c='k' if dr else '#2171b5', marker='o' if dr else '^', lw=0, zorder=5)
            h.append(Line2D([], [], ls='', marker='o' if dr else '^', color='k' if dr else '#2171b5', ms=4,
                            label=f'{S["name"]} ({len(S["obs"])} samples)'))
        return h

    P_NAMES = ['Very likely (P >= 0.9)', 'Likely (0.5-0.9)', 'Possible (0.1-0.5)', 'Unlikely (0.01-0.1)', 'Very unlikely (< 0.01)']
    for k, fname, title, cap, cls_of, cols, names, fmt, kw in (
            ('prior', 'st_map_prior.png', 'Geological PLAUSIBILITY prior of a hard-rock source (percentile of the ground)\n'
             'knowledge-driven: lithology, structure and contacts, before any sample is used',
             'Hard-rock plausibility prior in classes by share of the ground, with the source zones and the samples.',
             lambda v: MS.area_classes(v), MS.HOT, MS.TOP_NAMES, MS.f2, {}),
            ('source_probability', 'st_map_source_probability.png', 'PROBABILITY that the source unit of a cell is above '
             'the anomalous threshold\nfrom the samples alone: bootstrap of the drainage / slope unmixing',
             'Probability that the source unit holding each cell is above the anomalous threshold (bootstrap of the '
             'unmixing), in fixed probability classes.',
             lambda v: MS.fixed_classes(v, [.9, .5, .1, .01]), MS.HOT, P_NAMES, MS.f2, dict(pre='P = ')),
            ('source_likelihood', 'st_map_source_likelihood.png', 'SOURCE LIKELIHOOD (probability from the samples x '
             'plausibility prior) and the source zones\nzones: the top of the likelihood where the source unit is more '
             'likely than not above the threshold',
             'Source likelihood in classes by share of the ground; source zones outlined.',
             lambda v: MS.area_classes(v), MS.HOT, MS.TOP_NAMES, MS.g, {}),
            ('placer_potential', 'st_map_placer.png', 'PLACER POTENTIAL (routed supply from the sources x trap efficiency)'
             '\nvalley-floor cells downstream of the source zones, with the flow paths',
             'Placer potential in classes by share of the valley floor it covers, with the flow paths from each source '
             'zone. Black dots: drainage samples; blue triangles: soil / in-place samples.',
             lambda v: MS.area_classes(v), MS.GREEN, MS.TOP_NAMES, MS.g, {})):
        v = np.asarray(maps[k], float)
        if v.size != T.H * T.W or not np.isfinite(v).any():
            continue
        save(MS.class_map(T, cls_of(v), v, cols, names, title, fmt=fmt,
                          overlay=lambda ax, k=k: marks(ax, zones=True, paths=k == 'placer_potential'), **kw), fname, cap)
    # 2 cross-validation
    import textwrap
    fig, ax = plt.subplots(len(LR), 2, figsize=(12, 5.2 * len(LR)), squeeze=False, gridspec_kw=dict(width_ratios=[1, 1]))
    for i, R in enumerate(LR):
        o = R['S']['obs']; a = ax[i, 0]
        a.loglog(o, R['base']['p_idw'], 'o', ms=3, color='#bdbdbd', label=f'inverse-distance weighting (RMSE {R["idw"]["rmse_log10"]:.3f})')
        a.loglog(o, R['C']['p'], 'o', ms=4, color='#08519c', label=f'unmixing, held out (RMSE {R["cv"]["rmse_log10"]:.3f})')
        lo, hi = o.min() / 1.5, o.max() * 1.5
        a.plot([lo, hi], [lo, hi], 'k-', lw=.8); a.plot([lo, hi], [2 * lo, 2 * hi], 'k:', lw=.6); a.plot([lo, hi], [lo / 2, hi / 2], 'k:', lw=.6)
        a.axvline(R['threshold'], color='#e31a1c', lw=.8, ls='--')
        a.set_xlabel('observed'); a.set_ylabel('predicted without the sample'); a.legend(fontsize=7)
        a.set_title(f'{R["S"]["name"]}: held-out predictions ({R["fold_desc"]})', fontsize=9, loc='left')
        b = ax[i, 1]
        v = R['variants']
        names = [textwrap.shorten(x['label'].split(' (')[0], 60, placeholder='...') for x in v] + ['Baseline: inverse-distance', 'Baseline: median']
        vals = [x['rmse_log10'] for x in v] + [R['idw']['rmse_log10'], R['median']['rmse_log10']]
        cols = ['#08519c' if x['selected'] else '#9ecae1' for x in v] + ['#bdbdbd', '#d9d9d9']
        y = np.arange(len(vals))
        b.barh(y, vals, color=cols, height=.7); b.set_yticks([])
        for yy, (nm, vv, cc) in enumerate(zip(names, vals, cols)):
            b.text(max(vals) * .02, yy, nm.replace('\n', ' ') + f'   {vv:.3f}', va='center', ha='left', fontsize=7,
                   color='white' if cc == '#08519c' else 'black')
        b.set_ylim(len(vals) - .5, -.5); b.set_xlabel('held-out RMSE of log10 value (lower is better)')
        b.set_title('Model variants (dark: selected)', fontsize=9, loc='left')
    fig.tight_layout(h_pad=3.0, w_pad=2.0)
    save(fig, 'st_cv.png', 'Cross-validation: every sample predicted by a model fitted without it, against two baselines '
                           'that use no drainage or slope physics. Dotted lines: a factor of 2; red dashed: the anomalous threshold.')
    # 3 Hawkes
    dr = [R for R in LR if 'hawkes' in R]
    if dr:
        fig, ax = plt.subplots(1, len(dr), figsize=(5.5 * len(dr), 4.6), squeeze=False)
        for a, R in zip(ax[0], dr):
            h = R['hawkes']
            from scipy.stats import rankdata
            n_ = len(h['inc'])
            rx = (rankdata(h['inc']) - .5) / n_; ry = (rankdata(h['Pmodel']) - .5) / n_
            sc = a.scatter(rx, ry, s=16, c=R['pex'], cmap='magma_r', vmin=0, vmax=1, edgecolor='k', lw=.2)
            a.plot([0, 1], [0, 1], 'k:', lw=.6); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect('equal')
            plt.colorbar(sc, ax=a, fraction=.046, label='P(above threshold)')
            a.set_xlabel('rank of the Hawkes productivity increment (model-free)')
            a.set_ylabel('rank of the unmixed sub-catchment productivity')
            a.set_title(f'{R["S"]["name"]}: Spearman {h["spearman"]:.2f}', fontsize=9, loc='left')
        save(fig, 'st_hawkes.png', 'Conformity with Hawkes (1976): the productivity each sample adds over the samples '
                                   'immediately upstream (model-free) against the productivity the unmixing gives its '
                                   'sub-catchment, both as ranks (0 lowest, 1 highest), the scale Spearman correlation uses. '
                                   'Points near the dotted line agree.')
    # 4 resolution and recovery, one map each per layer
    unseen = Patch(facecolor='white', edgecolor='#999999', lw=.5, label='No sample sees the unit / not tested')
    for j_, R in enumerate(LR, 1):
        nm = R['S']['name']
        v = np.asarray(maps.get(f'L{j_}_resolution', []), float)
        if v.size == T.H * T.W and np.isfinite(v).any():
            save(MS.class_map(T, MS.fixed_classes(v, [.75, .5, .25]), v, ['#1a9850', '#91cf60', '#fee08b', '#d73027'],
                              ['Well resolved (>= 0.75)', 'Resolved (0.5-0.75)', 'Weakly resolved (0.25-0.5)',
                               'Poorly resolved (< 0.25)'],
                              f'{nm}: MODEL RESOLUTION of the source units (1 = the samples fully pin the unit)\n'
                              'diagonal of the model resolution matrix; low: the unit\'s value comes from smoothing',
                              overlay=lambda ax: [unseen] + marks(ax, zones=False)),
                 f'st_resolution_L{j_}.png', f'{nm}: where the sampling can resolve a source (diagonal of the model '
                                            'resolution matrix); white: no sample sees the unit.')
        v = np.asarray(maps.get(f'L{j_}_recovery', []), float)
        if v.size == T.H * T.W and np.isfinite(v).any():
            save(MS.class_map(T, MS.fixed_classes(v, [.75, .25]), None, ['#1a9850', '#fee08b', '#d73027'],
                              ['Recovered in its own unit', 'Recovered in a neighbouring unit', 'Missed'],
                              f'{nm}: POINT-SPREAD RECOVERY test\na synthetic source planted in each unit, observed '
                              'through the model with the measured noise, and searched for again',
                              overlay=lambda ax: [unseen] + marks(ax, zones=False)),
                 f'st_recovery_L{j_}.png', f'{nm}: point-spread recovery test (a synthetic source placed in a unit, '
                                           'observed through the model with the measured noise, and searched for again); '
                                           'white: the unit was not tested.')
    # 5 geomorphology, one map per index (channel indices classed by share of the channel cells)
    for k, fname, title, cols, names, good, fmt in (
            ('ksn', 'st_geo_ksn.png', 'CHANNEL STEEPNESS ksn = S A^theta (Wobus et al. 2006)\nclasses by share of the '
             'channel cells; steep reaches are knickzones', MS.PURPLE, ['Steepest 1%', '1-5%', '5-10%', '10-25%', 'Rest (75%)'],
             True, MS.g),
            ('chi', 'st_geo_chi.png', 'CHI, the integrated drainage-area coordinate (Perron & Royden 2013)\nclasses by '
             'share of the channel cells; high: far upstream in the network', MS.PURPLE,
             ['Highest 1%', '1-5%', '5-10%', '10-25%', 'Rest (75%)'], True, MS.g),
            ('slope_break', 'st_geo_slope_break.png', 'SLOPE BREAK log(S upstream / S here)\nclasses by share of the '
             'channel cells; positive: the gradient falls, a trap', MS.GREEN,
             ['Strongest 1% fall', '1-5%', '5-10%', '10-25%', 'Rest (75%)'], True, MS.f2),
            ('twi', 'st_geo_twi.png', 'TOPOGRAPHIC WETNESS INDEX ln(a / tan b) (Moore et al. 1991)\nclasses by share of '
             'the ground; high: valley floors that collect water and sediment', MS.COOL,
             ['Wettest 1%', '1-5%', '5-10%', '10-25%', 'Rest (75%)'], True, MS.f2)):
        v = np.asarray(T.idx.get(k, []), float)
        if v.size != T.H * T.W or not np.isfinite(v).any():
            continue
        save(MS.class_map(T, MS.area_classes(v, good), v, cols, names, title, fmt=fmt),
             fname, title.split('\n')[0].capitalize() + ' of the pathway, in classes by share of the cells.')
    return figs


# ---------------------------------------------------------------------------------------------------- web
def web_layers(web, T, LR, maps, res, vec):
    import matplotlib
    (web / 'rasters').mkdir(exist_ok=True); (web / 'vectors').mkdir(exist_ok=True)
    d = _d(T)
    man = dict(rasters=[], vectors=[], crs=d.crs, mode='sourcetrap')

    def add_r(key, title, arr, cmap, vmin, vmax, unit, group, cat=None, names=None):
        full = np.where(np.isfinite(arr), arr, NODATA).astype(np.float32).reshape(T.H, T.W)
        w, bounds = _warp_png(None, full, d, NODATA, 'nearest')
        valid = w != NODATA
        if not valid.any():
            return
        if cat:
            rgba = np.zeros(w.shape + (4,), np.uint8)
            for k, col in cat.items():
                rgba[valid & (np.round(w) == k)] = _hex(col) + (255,)
            legend = [dict(label=names[k], color=c) for k, c in cat.items()]
            lo, hi = min(cat), max(cat)
        else:
            rgba, lo, hi = _rgba(w, cmap, vmin, vmax, valid)
            legend = dict(cmap=cmap, stops=[matplotlib.colors.to_hex(matplotlib.colormaps[cmap](t)) for t in np.linspace(0, 1, 7)])
        _save_png(web / 'rasters' / f'{key}.png', rgba)
        man['rasters'].append(dict(key=key, title=title, group=group, url=f'rasters/{key}.png', bounds=bounds,
                                   vmin=lo, vmax=hi, unit=unit, legend=legend))
    add_r('source_likelihood', 'Source likelihood', maps['source_likelihood'], 'inferno_r', 0, 1, '0-1', 'Result')
    add_r('source_probability', 'P(source unit above threshold)', maps['source_probability'], 'magma_r', 0, 1, 'probability', 'Result')
    add_r('placer_potential', 'Placer potential (routed supply x trap)', maps['placer_potential'], 'viridis', 0, 1, '0-1', 'Pathway and trap')
    add_r('trap_efficiency', 'Placer trap efficiency', maps['trap_efficiency'], 'YlGnBu', 0, 1, '0-1', 'Pathway and trap')
    if 'dispersion' in maps:
        v = maps['dispersion']; ok = np.isfinite(v)
        add_r('dispersion', f'Predicted dispersion train ({res.get("dispersion_layer")})', v, 'plasma',
              float(np.nanpercentile(v[ok], 2)) if ok.any() else None, float(np.nanpercentile(v[ok], 99)) if ok.any() else None,
              'value', 'Pathway and trap')
    add_r('prior', 'Geological plausibility prior', maps['prior'], 'YlOrBr', 0, 1, 'percentile', 'Plausibility')
    if 'hybrid_score' in maps:
        from .hybrid import CLASSES
        from .hybrid_out import CLASS_COLOURS
        add_r('hybrid_class', 'Hybrid prospectivity class', maps['hybrid_class'], None, None, None, 'class', 'Hybrid',
              cat={c: CLASS_COLOURS[c] for _, c, _ in CLASSES}, names={c: lab for _, c, lab in CLASSES})
        add_r('hybrid_score', 'Hybrid score (percentile)', maps['hybrid_score'], 'inferno_r', 0, 1, 'percentile', 'Hybrid')
        add_r('wofe_posterior', 'Weights-of-evidence posterior', maps['wofe_posterior'], 'magma_r', 0,
              float(np.nanpercentile(maps['wofe_posterior'], 99.5)), 'probability', 'Hybrid')
        add_r('ebf_belief', 'Evidential belief (Bel)', maps['ebf_belief'], 'YlOrRd', 0,
              float(np.nanpercentile(maps['ebf_belief'], 99.5)), 'mass', 'Hybrid')
        add_r('ebf_uncertainty', 'Evidential uncertainty (Unc)', maps['ebf_uncertainty'], 'Greys', 0, 1, 'mass', 'Hybrid')
    if 'agg_class' in maps:
        from .aggregator import CLASSES as ACL, CLASS_COLOURS as ACC
        add_r('agg_class', 'Aggregate class (hard-rock x tracing)', maps['agg_class'], None, None, None, 'class', 'Aggregator',
              cat={c: ACC[c] for c, _ in ACL}, names=dict(ACL))
        add_r('agg_confidence', 'Confidence ranking (percentile, 0-1)', maps['agg_confidence'], 'magma_r', 0, 1, 'percentile', 'Aggregator')
        pr = np.asarray(maps.get('agg_probability', np.full(T.H * T.W, np.nan)), float)
        if np.isfinite(pr).any():
            add_r('agg_probability', 'Probability of an occurrence per cell (calibrated)', pr, 'viridis', 0,
                  float(max(np.nanpercentile(pr, 99.5), 1e-6)), 'probability', 'Aggregator')
        add_r('agg_hr_pct', 'Hard-rock prospectivity (percentile, common ground)', maps['agg_hr_pct'], 'Purples', 0, 1, 'percentile', 'Aggregator')
        add_r('agg_st_pct', 'Tracing source confidence (percentile, common ground)', maps['agg_st_pct'], 'Blues', 0, 1, 'percentile', 'Aggregator')
        if np.isfinite(np.asarray(maps['agg_uncertainty'], float)).any():
            add_r('agg_uncertainty', 'Aggregate uncertainty (Unc)', maps['agg_uncertainty'], 'Greys', 0, 1, 'mass', 'Aggregator')
    for i, R in enumerate(LR, 1):
        n = R['S']['name']
        v = maps[f'L{i}_concentration']; ok = np.isfinite(v)
        if ok.any():
            add_r(f'L{i}_concentration', f'{n}: unmixed source concentration', np.log10(np.where(ok, v, np.nan)), 'magma', None, None,
                  'log10 value', 'Unmixing')
        add_r(f'L{i}_resolution', f'{n}: resolution', maps[f'L{i}_resolution'], 'RdYlGn', 0, 1, '0-1', 'Uncertainty')
        add_r(f'L{i}_recovery', f'{n}: recovery test', maps[f'L{i}_recovery'], 'RdYlGn', 0, 1, '0-1', 'Uncertainty')
    for k in ('ksn', 'chi', 'slope_break', 'twi', 'log_omega'):
        v = np.asarray(T.idx[k], float)
        if np.isfinite(v).any():
            lo, hi = np.nanpercentile(v, [2, 98])
            add_r(f'g_{k}', {'ksn': 'Channel steepness ksn', 'chi': 'chi', 'slope_break': 'Slope break (+ gradient falls)',
                             'twi': 'Topographic wetness index', 'log_omega': 'log10 unit stream power (proxy)'}[k],
                  v, 'RdBu_r' if k == 'slope_break' else 'viridis', float(lo), float(hi), k, 'Geomorphology')
    styles = {'source_zones': (dict(color='#e31a1c', weight=2, fillOpacity=0), 'Result', 'Source zones',
                               ['ZONE', 'AREA_HA', 'MEAN_SL', 'MAX_P', 'MEAN_PRIOR', 'LAYER', 'OCC_IN']),
              'source_to_trap_paths': (dict(color='#ff7f00', weight=2), 'Pathway and trap', 'Source-to-trap flow paths',
                                       ['ZONE', 'LEN_M', 'ANOM_M', 'TRAP_MAX', 'TRAP_M']),
              'followup_sites': (dict(color='#1a9850', weight=1, radius=6), 'Follow-up', 'Next samples (follow-up sites)',
                                 ['SITE', 'KIND', 'SHARE', 'AREA_HA', 'WHY']),
              'contacts': (dict(color='#7a0177', weight=1.5), 'Plausibility', 'Lithological contacts', []),
              'structure_intersections': (dict(color='#e31a1c', weight=1, radius=3), 'Plausibility', 'Structure intersections', ['KIND']),
              'hybrid_blocks': (dict(color='#08306b', weight=1.5, fillOpacity=0, dashArray='4 3'), 'Hybrid',
                                'Hybrid analysis blocks (held-out correlation)',
                                ['LABEL', 'LAYER', 'N', 'RHO', 'P', 'STRENGTH', 'RHO_DATA', 'RHO_IDW', 'FACTOR', 'TEXT']),
              'agg_zones': (dict(color='#7f0000', weight=1.8, fillOpacity=0), 'Aggregator', 'Concordant zones (ranked)',
                            ['RANK', 'CLS_NAME', 'AREA_HA', 'CONF_MEAN', 'CONF_MAX', 'HR_MEAN', 'ST_MEAN', 'OCC', 'HALO_PCT', 'LITH']),
              'agg_haloes': (dict(color='#000000', weight=1.2, fillOpacity=0, dashArray='3 2'), 'Aggregator',
                             'Inferred primary haloes (contact buffer)',
                             ['RANK', 'AREA_HA', 'CONF_MEAN', 'JUNC_PCT', 'MULT_MAX', 'OCC', 'LITH'])}
    for k, g in vec.items():
        if k.startswith('samples_'):
            st, grp, title, pop = dict(color='#000', weight=1, radius=4), 'Samples', 'Samples: ' + k[8:], \
                ['SAMPLE', 'OBS', 'FIT', 'CV_PRED', 'CV_ERR', 'UNIT', 'AREA_UP_HA', 'HAWKES_INC']
        elif k.startswith('source_units_'):
            st, grp, title, pop = dict(color='#08519c', weight=.6, fillOpacity=0), 'Unmixing', 'Source units: ' + k[13:], \
                ['UNIT', 'AREA_HA', 'C_EST', 'C_P5', 'C_P95', 'P_ABOVE', 'RESOL', 'RECOV', 'OBS']
        elif k in styles:
            st, grp, title, pop = styles[k]
        else:
            continue
        gg = g.to_crs(4326)
        if gg.geom_type.iloc[0] not in ('Point',):
            gg['geometry'] = gg.geometry.simplify(0.00002, preserve_topology=True)
        for c in gg.columns:
            if c != 'geometry' and gg[c].dtype == object:
                gg[c] = gg[c].astype(str)
        (web / 'vectors' / f'{k}.geojson').write_text(gg.to_json(drop_id=True), encoding='utf-8')
        man['vectors'].append(dict(key=k, title=title, url=f'vectors/{k}.geojson', style=st, group=grp, popup=[p for p in pop if p in g.columns]))
    man['grid'] = dict(x0=T.grid.x0, y1=T.grid.y1, cell=T.cell, H=T.H, W=T.W, epsg=T.grid.epsg)
    (web / 'layers.json').write_text(json.dumps(man, indent=1, default=_j), encoding='utf-8')
    return man
