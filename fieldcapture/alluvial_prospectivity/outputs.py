"""Stage 9: every GIS layer, table, map, web overlay and report of a run.

outputs/
  rasters/     prospectivity_stack.tif (multi-band), prospectivity.tif, prospect_class.tif (colour table),
               uncertainty_agreement.tif, uncertainty_cv.tif, novelty.tif, extrapolation.tif, wofe_posterior.tif,
               candidate_maps.tif (one band per candidate), input_stack.tif, target_layer.tif
  vectors/     prospectivity_grid.shp, prospect_classes.shp, priority_targets.shp, training_cells.shp,
               cv_blocks.shp, contacts.shp (+ derived_streams.shp), alluvial_prospectivity.gpkg (all layers)
               hard-rock runs: hardrock_prospectivity.gpkg, terrain_domain.tif/.shp, structure_intersections.shp,
               tables/projected_targets.csv
  tables/      leaderboard.csv, cv_outer_folds.csv, priority_targets.csv, importance.csv, wofe_weights.csv,
               contact_buffers.csv, model_configs.json, statistics.json, results.json
  maps/        PNG maps and validation figures
  report/      run report (PDF and DOCX)
web/           WGS84 PNG overlays + GeoJSON + layers.json manifest for the in-app map
"""
from __future__ import annotations

import csv
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

CLASS_NAMES = {1: 'Low', 2: 'Moderate', 3: 'High', 4: 'Very High'}
CLASS_COLORS = {1: '#4575b4', 2: '#fee090', 3: '#f46d43', 4: '#a50026'}
NODATA = -9999.0
TERRAIN_NAMES = {1: 'Low terrain (not modelled)', 2: 'Medium terrain', 3: 'High terrain'}
TERRAIN_COLORS = {1: '#bdbdbd', 2: '#a6d96a', 3: '#8c510a'}

RASTER_STYLE = {   # band -> (title, colormap, vmin, vmax, legend unit)
    'prospectivity': ('Prospectivity (percentile)', 'turbo', 0, 1, 'percentile'),
    'prospect_class': ('Prospectivity class', None, 1, 4, 'class'),
    'agreement_sd': ('Uncertainty: model disagreement (SD)', 'magma', 0, None, 'SD of percentile'),
    'cv_sd': ('Uncertainty: cross-validation spread (SD)', 'magma', 0, None, 'SD of percentile'),
    'novelty': ('Novelty (autoencoder error percentile)', 'cividis', 0, 1, 'percentile'),
    'extrapolation': ('Extrapolation distance to training data', 'viridis', 0, None, 'z units'),
    'wofe_posterior': ('Weights-of-evidence posterior probability', 'YlOrRd', 0, None, 'probability'),
    'score': ('Raw model score', 'turbo', None, None, 'score'),
    'conformal_p_prospective': ('Conformal p-value: prospective', 'magma', 0, 1, 'p-value'),
    'conformal_p_background': ('Conformal p-value: background', 'magma', 0, 1, 'p-value'),
    'grade_pred': ('Predicted grade (regression)', 'YlOrRd', 0, None, 'grade'),
    'grade_lower': ('Predicted grade: lower conformal bound', 'YlOrRd', 0, None, 'grade'),
    'grade_upper': ('Predicted grade: upper conformal bound', 'YlOrRd', 0, None, 'grade'),
    'grade_exceed': ('Conformal probability of exceeding the cutoff', 'viridis', 0, 1, 'probability'),
}
SET_NAMES = {0: 'Empty (unlike both)', 1: 'Background only', 2: 'Uncertain (both)', 3: 'Prospective only'}
SET_COLORS = {0: '#969696', 1: '#9ecae1', 2: '#fdd49e', 3: '#cb181d'}


def _full(d, v, fill=NODATA, dtype='float32'):
    a = np.full(d.H * d.W, fill, dtype); a[d.cells] = v
    return a.reshape(d.H, d.W)


def _write(path, d, bands, names, dtype='float32', nodata=NODATA, colormap=None):
    import rasterio
    with rasterio.open(path, 'w', driver='GTiff', height=d.H, width=d.W, count=len(bands), dtype=dtype, crs=d.crs,
                       transform=d.transform, nodata=nodata, compress='deflate') as o:
        for i, (b, n) in enumerate(zip(bands, names), 1):
            o.write(b.astype(dtype), i); o.set_band_description(i, n)
        if colormap:
            o.write_colormap(1, colormap)


def _hex(c):
    c = c.lstrip('#'); return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _csv(path, rows, cols=None):
    if not rows:
        Path(path).write_text('', encoding='utf-8'); return
    cols = cols or list(rows[0])
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore'); w.writeheader()
        for r in rows:
            w.writerow({k: (', '.join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()})


def generate(run_dir, d, results, maps, cand_maps, params, log=print, progress=None, xai=None):
    import geopandas as gpd
    import shapely
    from rasterio import features as rfeat
    from scipy import ndimage
    from scipy.spatial import cKDTree

    run_dir = Path(run_dir); out = run_dir / 'outputs'; web = run_dir / 'web'
    for sub in ('rasters', 'vectors', 'tables', 'maps', 'report'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    web.mkdir(exist_ok=True)
    work = run_dir / 'work'; crs = f'EPSG:{d.epsg}'; cell = d.cell
    prog = progress or (lambda *a, **k: None)
    files = []

    # ------------------------------------------------------------------ rasters
    R = out / 'rasters'
    names = list(maps)
    _write(R / 'prospectivity_stack.tif', d, [_full(d, maps[k]) for k in names], names)
    cls_full = _full(d, maps['prospect_class'], 0, 'uint8')
    cmap = {0: (0, 0, 0, 0), **{k: _hex(v) + (255,) for k, v in CLASS_COLORS.items()}}
    _write(R / 'prospect_class.tif', d, [cls_full], ['prospect_class'], 'uint8', 0, colormap=cmap)
    single = {'prospectivity': 'prospectivity.tif', 'agreement_sd': 'uncertainty_agreement.tif',
              'cv_sd': 'uncertainty_cv.tif', 'novelty': 'novelty.tif', 'extrapolation': 'extrapolation.tif',
              'wofe_posterior': 'wofe_posterior.tif', 'conformal_p_prospective': 'conformal_p_prospective.tif',
              'conformal_p_background': 'conformal_p_background.tif', 'grade_pred': 'grade_predicted.tif',
              'grade_exceed': 'grade_exceedance.tif'}
    if 'conformal_set' in maps:
        _write(R / 'conformal_set.tif', d, [_full(d, maps['conformal_set'], 255, 'uint8')], ['conformal_set'], 'uint8', 255,
               colormap={255: (0, 0, 0, 0), **{k: _hex(v) + (255,) for k, v in SET_COLORS.items()}})
    if 'grade_lower' in maps:
        _write(R / 'grade_interval.tif', d, [_full(d, maps[k]) for k in ('grade_lower', 'grade_pred', 'grade_upper')],
               ['lower', 'predicted', 'upper'])
    for k, fn in single.items():
        if k in maps:
            _write(R / fn, d, [_full(d, maps[k])], [k])
    cn = list(cand_maps)
    _write(R / 'candidate_maps.tif', d, [_full(d, cand_maps[c]) for c in cn], [c.replace(':', '_') for c in cn])
    for fn in ('input_stack.tif', 'target_layer.tif', 'base_stack.tif'):
        if (work / fn).exists():
            shutil.copy(work / fn, R / fn)
    prog(.15)

    # ------------------------------------------------------------------ vectors
    hr = params.get('mode') == 'hardrock'
    V = out / 'vectors'; gpkg = V / ('hardrock_prospectivity.gpkg' if hr else 'alluvial_prospectivity.gpkg')
    if gpkg.exists(): gpkg.unlink()
    layers_written = []

    def save(gdf, name, shp=True):
        gdf.to_file(gpkg, layer=name, driver='GPKG')
        if shp:
            gdf.to_file(V / f'{name}.shp')
        layers_written.append(dict(name=name, features=int(len(gdf)), geometry=str(gdf.geom_type.iloc[0]) if len(gdf) else '-'))
        return gdf

    x0, y1 = d.transform.c, d.transform.f
    xmin = x0 + d.rc[:, 1] * cell; ymax = y1 - d.rc[:, 0] * cell
    cls = maps['prospect_class'].astype(int)
    grid_attrs = dict(CELL_ID=d.cells.astype(np.int64), ROW=d.rc[:, 0], COL=d.rc[:, 1],
                      PROSP=np.round(maps['prospectivity'], 4), PCLASS=cls,
                      CLASSNM=[CLASS_NAMES[c] for c in cls], SCORE=np.round(maps['score'], 5),
                      UNC_AGR=np.round(maps['agreement_sd'], 4), UNC_CV=np.round(maps['cv_sd'], 4),
                      NOVELTY=np.round(maps['novelty'], 4), EXTRAP=np.round(maps['extrapolation'], 3))
    if 'wofe_posterior' in maps:
        grid_attrs['WOFE_P'] = np.round(maps['wofe_posterior'], 5)
    for k, f in (('conformal_p_prospective', 'CONF_P1'), ('conformal_p_background', 'CONF_P0'), ('conformal_set', 'CONF_SET'),
                 ('grade_pred', 'GRADE_P'), ('grade_lower', 'GRADE_LO'), ('grade_upper', 'GRADE_HI'), ('grade_exceed', 'GRADE_EX')):
        if k in maps:
            grid_attrs[f] = np.round(maps[k], 4) if k != 'conformal_set' else maps[k].astype(int)
    used = set()
    for j, n in enumerate(d.names):                       # input layer values, field names <= 10 characters
        f = n.upper().replace('_', '')[:10]
        while f in used or f in grid_attrs: f = f[:8] + str(j).zfill(2)
        used.add(f); grid_attrs[f] = np.round(d.Xraw[:, j], 4)
    big = len(d.cells) > 500_000
    grid = gpd.GeoDataFrame(grid_attrs, geometry=shapely.box(xmin, ymax - cell, xmin + cell, ymax), crs=crs)
    save(grid, 'prospectivity_grid', shp=not big)
    del grid
    prog(.3)
    # dissolved classes
    geoms, vals = [], []
    for geom, v in rfeat.shapes(cls_full, mask=cls_full > 0, transform=d.transform, connectivity=8):
        geoms.append(shapely.geometry.shape(geom)); vals.append(int(v))
    cg = gpd.GeoDataFrame(dict(PCLASS=vals), geometry=geoms, crs=crs).dissolve('PCLASS', as_index=False)
    cg['CLASSNM'] = cg.PCLASS.map(CLASS_NAMES); cg['AREA_HA'] = (cg.area / 1e4).round(2)
    cg['AREA_PCT'] = (100 * cg.AREA_HA / cg.AREA_HA.sum()).round(2)
    save(cg[['PCLASS', 'CLASSNM', 'AREA_HA', 'AREA_PCT', 'geometry']], 'prospect_classes')
    # priority targets: connected High + Very High cells
    hi = cls_full >= 3
    lab, n = ndimage.label(hi, structure=np.ones((3, 3)))
    sampled = d.lab[d.kind != 'pseudo']; kd = cKDTree(d.xy[sampled]) if len(sampled) else None
    pos_cells = set((d.all_pos if getattr(d, 'all_pos', None) is not None else d.lab[d.y == 1]).tolist())  # every positive, not only the declustered training ones
    cell_index = -np.ones(d.H * d.W, np.int64); cell_index[d.cells] = np.arange(len(d.cells))
    tg_geoms, rows = [], []
    flat = lab.ravel()
    min_cells = max(1, int(np.ceil(float(params['target_min_ha']) * 1e4 / cell ** 2)))
    for geom, v in rfeat.shapes(lab.astype(np.int32), mask=lab > 0, transform=d.transform, connectivity=8):
        v = int(v); idx = cell_index[flat == v]; idx = idx[idx >= 0]
        if len(idx) < min_cells:
            continue
        p = maps['prospectivity'][idx]
        cxy = d.xy[idx].mean(0)
        npos = sum(1 for i in idx if i in pos_cells)
        dist = float(kd.query(cxy)[0]) if kd is not None else np.nan
        tg_geoms.append(shapely.geometry.shape(geom))
        rows.append(dict(_peak=int(idx[int(np.argmax(p))]), AREA_HA=round(len(idx) * cell * cell / 1e4, 2), CELLS=len(idx), MEAN_P=round(float(p.mean()), 4),
                         MAX_P=round(float(p.max()), 4), VH_PCT=round(100 * float(np.mean(maps['prospect_class'][idx] == 4)), 1),
                         UNC=round(float(maps['agreement_sd'][idx].mean()), 4), NOVELTY=round(float(maps['novelty'][idx].mean()), 3),
                         N_POS=npos, TESTED='yes' if npos else 'no', DIST_SAMP=round(dist, 1),
                         CENT_X=round(float(cxy[0]), 1), CENT_Y=round(float(cxy[1]), 1)))
    tg = gpd.GeoDataFrame(rows, geometry=tg_geoms, crs=crs) if rows else gpd.GeoDataFrame(
        dict(AREA_HA=[]), geometry=[], crs=crs)
    if len(tg):
        tg = tg.dissolve(by=['CENT_X', 'CENT_Y'], as_index=False, aggfunc='first')     # multipart regions
        tg['PRIORITY'] = (tg.MEAN_P * np.sqrt(tg.AREA_HA) * (1 - tg.UNC)).round(4)
        tg = tg.sort_values(['TESTED', 'PRIORITY'], ascending=[True, False]).reset_index(drop=True)
        tg.insert(0, 'RANK', np.arange(1, len(tg) + 1)); tg.insert(0, 'TGT_ID', [f'T{i:03d}' for i in range(1, len(tg) + 1)])
        lon_lat = gpd.GeoSeries(gpd.points_from_xy(tg.CENT_X, tg.CENT_Y), crs=crs).to_crs(4326)
        tg['LON'], tg['LAT'] = lon_lat.x.round(6), lon_lat.y.round(6)
        tg['PEAK_X'] = np.round(d.xy[tg['_peak'].astype(int).values, 0], 1)
        tg['PEAK_Y'] = np.round(d.xy[tg['_peak'].astype(int).values, 1], 1)
        ex = ((xai or {}).get('explainers') or {}).get('classification')
        if ex is not None:                                    # what drives each priority target (SHAP at its peak cell)
            try:
                from .engine.xai import target_drivers
                n_ = min(20, len(tg)); drv, _ = target_drivers(ex, tg['_peak'].values[:n_].astype(np.int64))
                for j in range(3):
                    tg[f'DRIVER{j + 1}'] = [drv[i][j][0] if i < n_ and j < len(drv[i]) else '' for i in range(len(tg))]
                    tg[f'SHAP{j + 1}'] = [round(drv[i][j][1], 4) if i < n_ and j < len(drv[i]) else np.nan for i in range(len(tg))]
                log(f'SHAP drivers written for the top {n_} priority targets.')
            except Exception as e:
                log(f'Target drivers failed: {type(e).__name__}: {e}')
    if len(tg) and '_peak' in tg:
        tg = tg.drop(columns='_peak')
    save(tg, 'priority_targets') if len(tg) else None
    _csv(out / 'tables' / 'priority_targets.csv', tg.drop(columns='geometry').to_dict('records') if len(tg) else [])
    prog(.4)
    # training cells with fold membership and out-of-fold scores
    fold0 = np.array(results['fold_of_row']['0'])
    oof = np.full(len(d.lab), np.nan)
    import pickle
    cvr = pickle.load(open(work / 'cv_results.pkl', 'rb'))
    for x in cvr['res']:
        if x['cand'] == results['winner'] and x['rep'] == 0:
            oof[x['te']] = x['te_pct']
    lc = d.lab
    tc = gpd.GeoDataFrame(dict(KIND=d.kind, Y=d.y, FOLD=fold0 + 1, BLOCK=d.groups.astype(np.int64),
                               OOF_PCT=np.round(oof, 4), FIN_PCT=np.round(maps['prospectivity'][lc], 4),
                               PCLASS=cls[lc], CLASSNM=[CLASS_NAMES[c] for c in cls[lc]],
                               HIT=np.where(d.y == 1, np.where(cls[lc] >= 3, 'captured', 'missed'), '')),
                          geometry=gpd.points_from_xy(d.xy[lc, 0], d.xy[lc, 1]), crs=crs)
    save(tc, 'training_cells')
    # spatial cross-validation blocks
    bc = d.block_cells; br, bcol = d.rc[lc, 0] // bc, d.rc[lc, 1] // bc
    blk = {}
    for i, (a, b) in enumerate(zip(br, bcol)):
        e = blk.setdefault((a, b), dict(FOLD=fold0[i] + 1, N_POS=0, N_NEG=0, N_PSEUDO=0))
        e['N_POS' if d.kind[i] == 'positive' else 'N_NEG' if d.kind[i] == 'negative' else 'N_PSEUDO'] += 1
    bx = [x0 + b * bc * cell for a, b in blk]; by = [y1 - a * bc * cell for a, b in blk]
    bg = gpd.GeoDataFrame(list(blk.values()), geometry=[shapely.box(x, y - bc * cell, x + bc * cell, y) for x, y in zip(bx, by)],
                          crs=crs)
    bg.insert(0, 'BLOCK_M', d.block_m)
    save(bg, 'cv_blocks')
    if hr:
        _hardrock_outputs(d, work, R, out / 'tables', save, crs)
        try:
            _contact_zone_outputs(d, work, R, out / 'tables', results.get('contact_zone') or {}, save, crs)
        except Exception as e:                                  # never block the other outputs
            log(f'Contact-zone outputs failed: {type(e).__name__}: {e}')
    for extra in ('contacts.gpkg', 'derived_streams.gpkg', 'structure_intersections.gpkg'):
        if (work / extra).exists():
            g = gpd.read_file(work / extra)
            g.columns = [c[:10] if c != 'geometry' else c for c in g.columns]
            save(g, extra.split('.')[0])
    prog(.5)

    # ------------------------------------------------------------------ tables
    T = out / 'tables'
    board = results['leaderboard']
    _csv(T / 'leaderboard.csv', board, ['rank', 'cand', 'label', 'kind', 'folds', 'PR-AUC', 'PR-AUC sd', 'ROC-AUC', 'ROC-AUC sd',
                                       'Capture@5%', 'Capture@10%', 'Capture@20%', 'Lift@10%', 'inner', 'train PR-AUC', 'gap',
                                       'mean_components', 'algorithms'])
    rows = []
    for x in cvr['res']:
        r_ = dict(candidate=x['cand'], repeat=x['rep'] + 1, fold=x['fold'] + 1, algorithm=x['cfg']['algo'] if x['cfg'] else '',
                  inputs=x['cfg']['ncomp'] if x['cfg'] else '', inner=x['inner'], evaluations=x['evals'])
        r_.update(x['metrics']); rows.append(r_)
    _csv(T / 'cv_outer_folds.csv', sorted(rows, key=lambda r: (r['candidate'], r['repeat'], r['fold'])))
    dg = results['diagnostics']
    _csv(T / 'importance.csv', dg.get('importance', {}).get('rows', []))
    _csv(T / 'wofe_weights.csv', dg.get('wofe_table', []))
    _csv(T / 'contact_buffers.csv', dg.get('contact_buffers', []))
    (T / 'model_configs.json').write_text(json.dumps(results['finals'], indent=1, default=str), encoding='utf-8')
    (T / 'statistics.json').write_text(json.dumps(dict(selection=results['stats'], pr_auc=results['stats_pr']), indent=1, default=str), encoding='utf-8')
    xp = None
    try:
        xp = _xai_tables(T, d, results.get('xai') or {}, xai, crs, save)
    except Exception as e:
        log(f'XAI tables failed: {type(e).__name__}: {e}')
    prog(.55)

    # ------------------------------------------------------------------ maps (PNG)
    try:
        from . import figures
        figs = figures.make_all(out / 'maps', d, results, maps, cand_maps, tg, log=log)
    except Exception as e:                                  # figures never block the GIS outputs
        log(f'Figures failed: {e}'); figs = []
    if results.get('xai', {}).get('tasks'):
        try:
            from . import xai_figures
            figs += xai_figures.make_all(out / 'maps', d, results, xai, maps, tg, log=log)
        except Exception as e:
            log(f'XAI figures failed: {type(e).__name__}: {e}')
    prog(.75)

    # ------------------------------------------------------------------ web overlays
    try:
        manifest = web_layers(web, d, maps, tg, tc, bg, cg, results, xp)
    except Exception as e:
        log(f'Web overlays failed: {e}'); manifest = {}
    prog(.85)
    return dict(rasters=sorted(p.name for p in R.iterdir()), vectors=layers_written, figures=figs,
                web=len(manifest.get('rasters', [])), targets=int(len(tg)))


# ---------------------------------------------------------------------------------------- web overlays
def _rgba(a, cmap, vmin, vmax, valid):
    import matplotlib
    vmin = np.nanmin(a[valid]) if vmin is None else vmin
    vmax = np.nanpercentile(a[valid], 99) if vmax is None else vmax
    if vmax <= vmin: vmax = vmin + 1e-9
    z = np.clip((a - vmin) / (vmax - vmin), 0, 1)
    rgba = (matplotlib.colormaps[cmap](z) * 255).astype(np.uint8); rgba[..., 3] = np.where(valid, 255, 0)
    return rgba, float(vmin), float(vmax)


def _warp_png(path, arr, d, nodata, resampling):
    """Reproject one grid band to WGS84 and return (array, bounds [[s, w], [n, e]])."""
    import rasterio
    from rasterio.warp import Resampling, calculate_default_transform, reproject
    left, top = d.transform.c, d.transform.f
    right, bottom = left + d.W * d.cell, top - d.H * d.cell
    T, w, h = calculate_default_transform(d.crs, 'EPSG:4326', d.W, d.H, left, bottom, right, top)
    dst = np.full((h, w), nodata, np.float32)
    reproject(arr.astype(np.float32), dst, src_transform=d.transform, src_crs=d.crs, dst_transform=T, dst_crs='EPSG:4326',
              src_nodata=nodata, dst_nodata=nodata, resampling=getattr(Resampling, resampling))
    b = rasterio.transform.array_bounds(h, w, T)          # (west, south, east, north)
    return dst, [[b[1], b[0]], [b[3], b[2]]]


def _save_png(path, rgba):
    from PIL import Image
    Image.fromarray(rgba, 'RGBA').save(path, optimize=True)


def web_layers(web, d, maps, tg, tc, bg, cg, results, xp=None):
    import matplotlib
    (web / 'rasters').mkdir(exist_ok=True)
    man = dict(rasters=[], vectors=[], crs=f'EPSG:{d.epsg}')
    def add_raster(key, title, arr, cmap, vmin, vmax, unit, group, resampling='nearest', categorical=None, names=CLASS_NAMES):
        full = _full(d, arr, NODATA)
        w, bounds = _warp_png(None, full, d, NODATA, resampling)
        valid = w != NODATA
        if categorical:
            rgba = np.zeros(w.shape + (4,), np.uint8)
            for k, col in categorical.items():
                m = valid & (np.round(w) == k); rgba[m] = _hex(col) + (255,)
            legend = [dict(label=names[k], color=c) for k, c in categorical.items()]
            lo, hi = min(categorical), max(categorical)
        else:
            rgba, lo, hi = _rgba(w, cmap, vmin, vmax, valid)
            legend = dict(cmap=cmap, stops=[matplotlib.colors.to_hex(matplotlib.colormaps[cmap](t)) for t in np.linspace(0, 1, 7)])
        _save_png(web / 'rasters' / f'{key}.png', rgba)
        man['rasters'].append(dict(key=key, title=title, group=group, url=f'rasters/{key}.png', bounds=bounds,
                                   vmin=lo, vmax=hi, unit=unit, legend=legend))
    add_raster('prospect_class', 'Prospectivity classes', maps['prospect_class'], None, 1, 4, 'class', 'Result',
               categorical=CLASS_COLORS)
    for k in ('prospectivity', 'agreement_sd', 'cv_sd', 'novelty', 'extrapolation', 'wofe_posterior'):
        if k in maps:
            t, cm, lo, hi, unit = RASTER_STYLE[k]
            add_raster(k, t, maps[k], cm, lo, hi, unit, 'Result' if k == 'prospectivity' else
                       ('Uncertainty' if k in ('agreement_sd', 'cv_sd', 'novelty', 'extrapolation') else 'Knowledge-driven'),
                       resampling='bilinear')
    if 'conformal_set' in maps:
        add_raster('conformal_set', f'Conformal prediction set ({(results.get("xai") or {}).get("classification", {}).get("conformal", {}).get("confidence", 0.9) * 100:.0f}% confidence)',
                   maps['conformal_set'], None, 0, 3, 'set', 'Explainable AI', categorical={3: SET_COLORS[3], 2: SET_COLORS[2], 1: SET_COLORS[1], 0: SET_COLORS[0]},
                   names=SET_NAMES)
    for k in ('conformal_p_prospective', 'grade_pred', 'grade_upper', 'grade_exceed'):
        if k in maps:
            t, cm, lo, hi, unit = RASTER_STYLE[k]
            add_raster(k, t, maps[k], cm, lo, hi if hi is not None else float(np.percentile(maps[k], 99)), unit,
                       'Explainable AI', resampling='bilinear')
    cz = results.get('contact_zone') or {}
    zf = Path(d.work) / 'contact_zone.npz'
    if cz.get('tested') and zf.exists():
        zc = np.load(zf)['zone'].ravel()[d.cells].astype(float) + 1
        add_raster('contact_zone', 'Contact influence zone (' + ('adopted' if cz.get('adopted') else 'tested, not adopted') + ')',
                   np.where(zc <= 2, zc, np.nan), None, 1, 2, 'zone', 'Knowledge-driven',
                   categorical={1: '#7a0177', 2: '#c994c7'},
                   names={1: f'Core (<= {cz["width_m"]:g} m)', 2: f'Halo (<= {cz["halo_m"]:g} m)'})
    for j, n in enumerate(d.names):
        add_raster(f'in_{n}', f'{n}', d.Xraw[:, j], 'viridis', None, None, n, 'Input layers', 'bilinear')
    # vectors
    V = web / 'vectors'; V.mkdir(exist_ok=True)
    def add_vec(key, title, gdf, style, group, popup):
        if gdf is None or not len(gdf):
            return
        g = gdf.to_crs(4326)
        if g.geom_type.iloc[0] != 'Point':
            g['geometry'] = g.geometry.simplify(0.00003, preserve_topology=True)
        (V / f'{key}.geojson').write_text(g.to_json(drop_id=True), encoding='utf-8')
        man['vectors'].append(dict(key=key, title=title, url=f'vectors/{key}.geojson', style=style, group=group, popup=popup))
    add_vec('priority_targets', 'Priority targets', tg, dict(color='#000', weight=2, fillOpacity=0), 'Result',
            ['TGT_ID', 'RANK', 'AREA_HA', 'MEAN_P', 'MAX_P', 'UNC', 'TESTED', 'N_POS', 'DIST_SAMP'])
    add_vec('prospect_classes', 'Class polygons', cg, dict(byClass=True, weight=0.5, fillOpacity=.5), 'Result',
            ['CLASSNM', 'AREA_HA', 'AREA_PCT'])
    add_vec('training_cells', 'Training cells (positives, negatives, pseudo-absences)', tc, dict(points='kind'), 'Validation',
            ['KIND', 'FOLD', 'OOF_PCT', 'FIN_PCT', 'CLASSNM', 'HIT'])
    if xp is not None and len(xp):
        add_vec('xai_shap_points', 'SHAP: strongest driver of each explained cell', xp, dict(color='#6a3d9a', weight=1, radius=4),
                'Explainable AI', ['DRIVER', 'DRV_SHAP', 'PRED', 'BASE', 'SECOND', 'SEC_SHAP'])
    add_vec('cv_blocks', 'Spatial CV blocks (fold)', bg, dict(byFold=True, weight=1, fillOpacity=.25), 'Validation',
            ['FOLD', 'N_POS', 'N_NEG', 'N_PSEUDO', 'BLOCK_M'])
    work = web.parent / 'work'
    if (work / 'contacts.gpkg').exists():
        import geopandas as gpd
        add_vec('contacts', 'Lithological contacts', gpd.read_file(work / 'contacts.gpkg'), dict(color='#7a0177', weight=2),
                'Inputs', [])
    if (work / 'derived_streams.gpkg').exists():
        import geopandas as gpd
        add_vec('derived_streams', 'Derived streams', gpd.read_file(work / 'derived_streams.gpkg'), dict(color='#08519c', weight=1.5),
                'Inputs', [])
    if (work / 'structure_intersections.gpkg').exists():
        import geopandas as gpd
        add_vec('structure_intersections', 'Structure intersections', gpd.read_file(work / 'structure_intersections.gpkg'),
                dict(color='#e31a1c', weight=1, radius=4), 'Inputs', ['KIND'])
    aux = np.load(work / 'stack_aux.npz')
    if 'terrain_class' in aux.files:                  # hard rock: where the model applies and where it does not
        tcl = aux['terrain_class'].astype(np.float32); tcl[tcl == 0] = NODATA
        w, bounds = _warp_png(None, tcl, d, NODATA, 'nearest')
        rgba = np.zeros(w.shape + (4,), np.uint8)
        for k, col in TERRAIN_COLORS.items():
            rgba[(w != NODATA) & (np.round(w) == k)] = _hex(col) + (170,)
        _save_png(web / 'rasters' / 'terrain_domain.png', rgba)
        man['rasters'].append(dict(key='terrain_domain', title='Terrain domain (low terrain is not modelled)', group='Inputs',
                                   url='rasters/terrain_domain.png', bounds=bounds, vmin=1, vmax=3, unit='class',
                                   legend=[dict(label=TERRAIN_NAMES[k], color=c) for k, c in TERRAIN_COLORS.items()]))
    # grid lookup for click queries (row/col -> values) is served by the blueprint from final_maps.npz
    man['grid'] = dict(x0=d.transform.c, y1=d.transform.f, cell=d.cell, H=d.H, W=d.W, epsg=d.epsg)
    (web / 'layers.json').write_text(json.dumps(man, indent=1), encoding='utf-8')
    return man


def bundle(run_dir, name):
    """Zip the outputs folder for download."""
    run_dir = Path(run_dir); z = run_dir / f'{name}.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((run_dir / 'outputs').rglob('*')):
            if p.is_file():
                zf.write(p, p.relative_to(run_dir / 'outputs'))
    return z


def _hardrock_outputs(d, work, R, T, save, crs):
    """Terrain-domain raster and polygons, and the table of low-terrain targets moved upslope."""
    import geopandas as gpd
    import shapely
    from rasterio import features as rfeat
    aux = np.load(work / 'stack_aux.npz')
    if 'terrain_class' not in aux.files:
        return
    tcl = aux['terrain_class'].astype(np.uint8)
    dom = aux['prop'].astype(bool)
    cmap = {0: (0, 0, 0, 0), **{k: _hex(v) + (255,) for k, v in TERRAIN_COLORS.items()}}
    _write(R / 'terrain_domain.tif', d, [tcl, dom.astype(np.uint8)], ['terrain_class', 'modelled'], 'uint8', 0, colormap=cmap)
    geoms, vals = [], []
    for geom, v in rfeat.shapes(tcl, mask=tcl > 0, transform=d.transform, connectivity=8):
        geoms.append(shapely.geometry.shape(geom)); vals.append(int(v))
    if geoms:
        tg = gpd.GeoDataFrame(dict(TCLASS=vals), geometry=geoms, crs=crs).dissolve('TCLASS', as_index=False)
        tg['TERRAIN'] = tg.TCLASS.map(TERRAIN_NAMES)
        modelled = set(np.unique(tcl[dom]).tolist())
        tg['MODELLED'] = np.where(tg.TCLASS.isin(modelled), 'yes', 'no')
        tg['AREA_HA'] = (tg.area / 1e4).round(2)
        save(tg[['TCLASS', 'TERRAIN', 'MODELLED', 'AREA_HA', 'geometry']], 'terrain_domain')
    pj = work / 'projected_targets.json'
    rows = json.loads(pj.read_text(encoding='utf-8')) if pj.exists() else []
    _csv(T / 'projected_targets.csv', rows, ['from_x', 'from_y', 'value', 'status', 'to_x', 'to_y', 'distance_m', 'climb_m'])


def _contact_zone_outputs(d, work, R, T, cz, save, crs):
    """The evidence-tested contact influence zone: raster, polygons and the test / impact tables."""
    if not cz.get('tested'):
        return
    _csv(T / 'contact_zone_scan.csv', cz.get('scan', []))
    _csv(T / 'contact_zone_folds.csv', (cz.get('oof') or {}).get('folds', []))
    _csv(T / 'contact_zone_impact.csv', cz.get('impact', []))
    _csv(T / 'contact_zone_classes.csv', cz.get('classes', []))
    (T / 'contact_zone.json').write_text(json.dumps(cz, indent=1, default=float), encoding='utf-8')
    zf = work / 'contact_zone.npz'
    if not zf.exists():
        return
    import geopandas as gpd
    import shapely
    from rasterio import features as rfeat
    Z = np.load(zf); zone = Z['zone']
    f = lambda a: np.where(np.isfinite(a), a, NODATA).astype(np.float32)
    _write(R / 'contact_influence_zone.tif', d,
           [np.where(zone >= 0, zone + 1, NODATA).astype(np.float32), f(Z['membership']), f(Z['score_default']),
            f(Z['score_contact'])],
           ['zone (1 core, 2 halo, 3 outside)', 'membership', 'hardrock_score_default', 'hardrock_score_contact_zone'])
    z8 = np.where(zone >= 0, zone + 1, 0).astype(np.uint8)
    geoms, vals = [], []
    for geom, v in rfeat.shapes(z8, mask=(z8 == 1) | (z8 == 2), transform=d.transform, connectivity=8):
        geoms.append(shapely.geometry.shape(geom)); vals.append(int(v))
    if geoms:
        g = gpd.GeoDataFrame(dict(ZCLASS=vals), geometry=geoms, crs=crs).dissolve('ZCLASS', as_index=False)
        g['ZONE'] = g.ZCLASS.map({1: 'core', 2: 'halo'})
        g['MAX_DIST_M'] = g.ZCLASS.map({1: cz['width_m'], 2: cz['halo_m']})
        g['MEMBERSHIP'] = g.ZCLASS.map({k + 1: c['membership'] for k, c in enumerate(cz.get('classes', []))})
        g['ADOPTED'] = 'yes' if cz.get('adopted') else 'no'
        g['AREA_HA'] = (g.area / 1e4).round(2)
        save(g[['ZCLASS', 'ZONE', 'MAX_DIST_M', 'MEMBERSHIP', 'ADOPTED', 'AREA_HA', 'geometry']], 'contact_influence_zone')


def _xai_tables(T, d, X, xai, crs, save):
    """CSV tables of every explanation and the SHAP point layer (one point per explained cell)."""
    import geopandas as gpd
    if not X.get('tasks'):
        return None
    _csv(T / 'xai_players.csv', X.get('players') or [])
    names = [p['player'] for p in X.get('players') or []]
    xp = None
    for task, pre in (('classification', 'xai'), ('regression', 'xai_grade')):
        S = X.get(task); A = ((xai or {}).get('fig') or {}).get(task)
        if not S:
            continue
        _csv(T / f'{pre}_shap_importance.csv', S.get('importance') or [], ['player', 'mean_abs_shap', 'direction', 'layers'])
        eff = []
        for r in S.get('importance') or []:
            e = r.get('effect') or {}
            for b in e.get('bins', []):
                eff.append(dict(player=r['player'], value_from=b['lo'], value_to=b['hi'], category='', cells=b['n'],
                                mean_shap=b['mean_shap']))
            for c in e.get('categories', []):
                eff.append(dict(player=r['player'], value_from='', value_to='', category=c['label'], cells=c['n'],
                                mean_shap=c['mean_shap']))
        _csv(T / f'{pre}_effects.csv', eff, ['player', 'value_from', 'value_to', 'category', 'cells', 'mean_shap'])
        cases = S.get('cases') or []
        _csv(T / f'{pre}_cases_shap.csv', [dict(case=c['case'], x=c['x'], y=c['y'], prediction=c.get('f'), base=S['base_value'],
                                                player=names[j], shap=v) for c in cases for j, v in enumerate(c.get('shap') or [])])
        _csv(T / f'{pre}_lime.csv', [dict(case=c['case'], x=c['x'], y=c['y'], condition=r['condition'], player=r['player'],
                                          weight=r['weight'], local_r2=c['lime']['r2'], model_pred=c['lime']['model_pred'],
                                          surrogate_pred=c['lime']['local_pred'])
                                     for c in cases if c.get('lime') for r in c['lime']['rows']])
        cf_rows = []
        for c in cases:
            cf = c.get('counterfactual') or {}
            for k, sol in enumerate(cf.get('found') or ([cf['closest']] if cf.get('closest') else []), 1):
                for ch in sol['changes']:
                    cf_rows.append(dict(case=c['case'], x=c['x'], y=c['y'], option=k, reached='yes' if cf.get('found') else 'no',
                                        goal=f'{"reach" if cf.get("direction") == "raise" else "fall below"} {cf.get("target"):.4g}',
                                        before_pred=cf.get('f_before'), after_pred=sol['f_after'], class_after=sol.get('class_after', ''),
                                        n_changes=sol['n_changes'], player=ch['player'], before=ch['before'], after=ch['after'],
                                        analogue_x=sol['analogue_x'], analogue_y=sol['analogue_y']))
        _csv(T / f'{pre}_counterfactuals.csv', cf_rows)
        if A is not None and len(A['glob']):
            glob, phi = np.asarray(A['glob']), np.asarray(A['phi'])
            rows = []
            for i, c in enumerate(glob):
                r = dict(x=round(float(d.xy[c, 0]), 1), y=round(float(d.xy[c, 1]), 1), prediction=float(A['fx'][i]),
                         base=S['base_value'])
                r.update({names[j]: float(phi[i, j]) for j in range(len(names))}); rows.append(r)
            _csv(T / f'{pre}_shap_values.csv', rows)
            if task == 'classification':
                o = np.argsort(-np.abs(phi), 1)
                attrs = dict(DRIVER=[names[o[i, 0]] for i in range(len(glob))],
                             DRV_SHAP=np.round(phi[np.arange(len(glob)), o[:, 0]], 4),
                             SECOND=[names[o[i, 1]] if phi.shape[1] > 1 else '' for i in range(len(glob))],
                             SEC_SHAP=np.round(phi[np.arange(len(glob)), o[:, 1]], 4) if phi.shape[1] > 1 else 0.0,
                             PRED=np.round(A['fx'], 4), BASE=round(S['base_value'], 4))
                for j in range(min(len(names), 99)):
                    attrs[f'S{j + 1:02d}'] = np.round(phi[:, j], 4)
                xp = gpd.GeoDataFrame(attrs, geometry=gpd.points_from_xy(d.xy[glob, 0], d.xy[glob, 1]), crs=crs)
                save(xp, 'xai_shap_points')
    C = (X.get('classification') or {}).get('conformal')
    if C:
        _csv(T / 'xai_conformal_coverage.csv', C['coverage'])
    G = X.get('regression')
    if G:
        _csv(T / 'grade_model_leaderboard.csv', G['leaderboard'])
        _csv(T / 'grade_conformal_coverage.csv', G['coverage'])
    (T / 'xai_summary.json').write_text(json.dumps(X, indent=1, default=float), encoding='utf-8')
    return xp
