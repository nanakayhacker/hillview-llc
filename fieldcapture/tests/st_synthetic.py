"""A synthetic source-to-trap test area with a known answer.

The terrain, geology and faults of the hard-rock synthetic property, larger, with one planted lode source (a disc of
high gold where a fault crosses the granite-greenstone contact). Stream sediments are made with the conservative
mixing model on the same D8 network the engine builds (cell 25 m, no stream layer) plus lognormal noise; soils
are residual (in place) with noise. The engine must find the planted source from the samples alone."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def make(folder, seed=3, epsg=32620, cell=25.0, n=150, noise=0.25, n_stream=45, n_soil=160, source_rc=None,
         source_ppb=400.0, bg_ppb=4.0, radius_m=175.0):
    import geopandas as gpd
    import rasterio
    import shapely
    from rasterio.transform import from_origin
    from alluvial_prospectivity.engine.hydro import FlowNet, priority_flood
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x0, y1 = 500000.0, 800000.0
    yy, xx = np.mgrid[0:n, 0:n]
    z = 320 - 0.8 * yy + 16 * np.sin(xx / 8.0) + 9 * np.cos((xx + yy) / 13.0) + 6 * np.sin(yy / 11.0) + rng.normal(0, 0.5, (n, n))
    T = from_origin(x0, y1, cell, cell)
    with rasterio.open(folder / 'dem.tif', 'w', driver='GTiff', height=n, width=n, count=1, dtype='float32',
                       crs=f'EPSG:{epsg}', transform=T, nodata=-9999) as o:
        o.write(z.astype('float32'), 1)
    W = n * cell
    box = lambda a, b, c, d: shapely.box(x0 + a * W, y1 - d * W, x0 + b * W, y1 - c * W)
    gpd.GeoDataFrame(dict(UNIT=['Granite', 'Greenstone', 'Sediments']),
                     geometry=[box(0, .45, 0, 1), box(.45, 1, 0, .55), box(.45, 1, .55, 1)], crs=epsg).to_file(folder / 'geology.gpkg')
    gpd.GeoDataFrame(dict(name=['aoi']), geometry=[box(.05, .95, .05, .95)], crs=epsg).to_file(folder / 'boundary.geojson')
    faults = [shapely.LineString([(x0 + .2 * W, y1 - .1 * W), (x0 + .8 * W, y1 - .9 * W)]),
              shapely.LineString([(x0 + .15 * W, y1 - .75 * W), (x0 + .85 * W, y1 - .3 * W)])]
    gpd.GeoDataFrame(dict(id=[1, 2]), geometry=faults, crs=epsg).to_file(folder / 'faults.gpkg')
    # planted source: near where fault 1 crosses the contact (x = 0.45 W), unless given
    if source_rc is None:
        cxw = .45 * W; t = (cxw - .2 * W) / (.6 * W); cyw = .1 * W + t * .8 * W
        source_rc = (int(cyw / cell), int(cxw / cell) + 3)
    r0, c0 = source_rc
    d = np.hypot(yy - r0, xx - c0) * cell
    conc = bg_ppb * np.exp(rng.normal(0, 0.3, (n, n)))
    src = d <= radius_m
    conc[src] = source_ppb * np.exp(rng.normal(0, 0.3, src.sum()))
    fn = FlowNet(priority_flood(z), cell)
    acc = fn.accumulate(np.ones((n, n)))
    gold = fn.accumulate(conc)
    mix = gold / acc
    chan = (acc * cell * cell / 1e4 >= 10.0)
    inner = (xx > 3) & (xx < n - 4) & (yy > 3) & (yy < n - 4)
    rr, cc = np.nonzero(chan & inner)
    pick = rng.choice(len(rr), min(n_stream, len(rr)), replace=False)
    # make sure the source's own drainage is sampled a little downstream of it
    k = int(np.argmax(np.where(chan & (d < 600) & (d > radius_m), acc, -1)))
    sr, sc = divmod(k, n)
    pts = [(sr, sc)] + [(rr[i], cc[i]) for i in pick]
    vals = [float(mix[a, b] * np.exp(rng.normal(0, noise))) for a, b in pts]
    cen = lambda a, b: (x0 + (b + .5) * cell, y1 - (a + .5) * cell)
    xy = [cen(a, b) for a, b in pts]
    gpd.GeoDataFrame(dict(Au_ppb=vals), geometry=gpd.points_from_xy([p[0] for p in xy], [p[1] for p in xy]), crs=epsg) \
        .to_file(folder / 'stream_sediments.gpkg')
    # residual soils: a loose grid around the source and elsewhere
    sr2 = rng.integers(5, n - 5, n_soil); sc2 = rng.integers(5, n - 5, n_soil)
    near = np.argwhere(d < 600)
    sel = near[rng.choice(len(near), 25, replace=False)]
    sr2 = np.r_[sr2, sel[:, 0]]; sc2 = np.r_[sc2, sel[:, 1]]
    sv = [float(conc[a, b] * np.exp(rng.normal(0, noise))) for a, b in zip(sr2, sc2)]
    sxy = [cen(a, b) for a, b in zip(sr2, sc2)]
    gpd.GeoDataFrame(dict(Au_ppb=sv), geometry=gpd.points_from_xy([p[0] for p in sxy], [p[1] for p in sxy]), crs=epsg) \
        .to_file(folder / 'soils.gpkg')
    ox, oy = cen(r0, c0)
    gpd.GeoDataFrame(dict(NAME=['Known reef']), geometry=gpd.points_from_xy([ox], [oy]), crs=epsg).to_file(folder / 'occurrences.gpkg')
    return dict(folder=folder, source_rc=source_rc, source_mask=src, cell=cell, n=n, x0=x0, y1=y1, stream_sample_rc=pts)


def make_settings(folder, seed=11, epsg=32620, cell=25.0, n=240, noise=0.3, n_stream=90, n_soil=420):
    """Two geological settings in one area, for the hybrid model: in the west, lode sources where faults cross the
    granite-greenstone contact; in the east, sources where faults cut black-shale belts in the sediments. Background
    gold depends on the rock (greenstone and shale higher), as it does in nature. Streams mix conservatively on the
    D8 network; soils are residual. Returns the truth (source mask) and the setting of every source."""
    import geopandas as gpd
    import rasterio
    import shapely
    from rasterio.transform import from_origin
    from alluvial_prospectivity.engine.hydro import FlowNet, priority_flood
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x0, y1 = 600000.0, 900000.0
    yy, xx = np.mgrid[0:n, 0:n]
    z = 420 - 0.9 * yy + 18 * np.sin(xx / 9.0) + 10 * np.cos((xx + yy) / 15.0) + 7 * np.sin(yy / 12.0) + rng.normal(0, 0.5, (n, n))
    T = from_origin(x0, y1, cell, cell)
    with rasterio.open(folder / 'dem.tif', 'w', driver='GTiff', height=n, width=n, count=1, dtype='float32',
                       crs=f'EPSG:{epsg}', transform=T, nodata=-9999) as o:
        o.write(z.astype('float32'), 1)
    W = n * cell
    box = lambda a, b, c, d: shapely.box(x0 + a * W, y1 - d * W, x0 + b * W, y1 - c * W)
    units = [('Granite', box(0, .28, 0, 1)), ('Greenstone', box(.28, .5, 0, 1)), ('Sediments', box(.5, 1, 0, 1))]
    shale = [box(.5, 1, .18, .26), box(.5, 1, .52, .60), box(.5, 1, .80, .86)]
    sed = units[2][1].difference(shapely.union_all(shale))
    geo = [('Granite', units[0][1]), ('Greenstone', units[1][1]), ('Sediments', sed), ('Black shale', shapely.union_all(shale))]
    gpd.GeoDataFrame(dict(UNIT=[g[0] for g in geo]), geometry=[g[1] for g in geo], crs=epsg).to_file(folder / 'geology.gpkg')
    gpd.GeoDataFrame(dict(name=['aoi']), geometry=[box(.03, .97, .03, .97)], crs=epsg).to_file(folder / 'boundary.geojson')
    P = lambda fx, fy: (x0 + fx * W, y1 - fy * W)
    faults = [shapely.LineString([P(.10, .05), P(.45, .40)]), shapely.LineString([P(.08, .55), P(.48, .80)]),
              shapely.LineString([P(.12, .95), P(.45, .62)]),
              shapely.LineString([P(.62, .05), P(.70, .95)]), shapely.LineString([P(.85, .05), P(.80, .95)])]
    gpd.GeoDataFrame(dict(id=range(1, 6)), geometry=faults, crs=epsg).to_file(folder / 'faults.gpkg')
    rc = lambda p: (int((y1 - p[1]) / cell), int((p[0] - x0) / cell))
    src_pts = []
    contact = shapely.LineString([P(.28, 0), P(.28, 1)])
    for f in faults[:3]:
        q = f.intersection(contact)
        if not q.is_empty:
            src_pts.append(('west: fault x granite-greenstone contact', rc((q.x + 2 * cell, q.y))))
    for f, belt in ((faults[3], shale[1]), (faults[4], shale[0])):
        q = f.intersection(belt).centroid
        src_pts.append(('east: fault x black shale', rc((q.x, q.y))))
    geol = np.zeros((n, n), int)
    cx = (xx + .5) / n; cy = (yy + .5) / n
    geol[cx < .28] = 1; geol[(cx >= .28) & (cx < .5)] = 2; geol[cx >= .5] = 3
    for a, b in ((.18, .26), (.52, .60), (.80, .86)):
        geol[(cx >= .5) & (cy >= a) & (cy < b)] = 4
    bgmap = np.array([0, 3.0, 7.0, 2.0, 6.0])[geol]
    conc = bgmap * np.exp(rng.normal(0, 0.35, (n, n)))
    src = np.zeros((n, n), bool)
    for _, (r0, c0) in src_pts:
        d = np.hypot(yy - r0, xx - c0) * cell
        s_ = d <= 150
        conc[s_] = 250 * np.exp(rng.normal(0, 0.4, s_.sum())); src |= s_
    fn = FlowNet(priority_flood(z), cell)
    acc = fn.accumulate(np.ones((n, n))); gold = fn.accumulate(conc); mix = gold / acc
    chan = acc * cell * cell / 1e4 >= 10.0
    inner = (xx > 3) & (xx < n - 4) & (yy > 3) & (yy < n - 4)
    rr, cc = np.nonzero(chan & inner)
    pick = rng.choice(len(rr), min(n_stream, len(rr)), replace=False)
    pts = [(rr[i], cc[i]) for i in pick]
    vals = [float(mix[a, b] * np.exp(rng.normal(0, noise))) for a, b in pts]
    cen = lambda a, b: (x0 + (b + .5) * cell, y1 - (a + .5) * cell)
    xy = [cen(a, b) for a, b in pts]
    gpd.GeoDataFrame(dict(Au_ppb=vals), geometry=gpd.points_from_xy([p[0] for p in xy], [p[1] for p in xy]), crs=epsg) \
        .to_file(folder / 'stream_sediments.gpkg')
    sr = rng.integers(5, n - 5, n_soil); sc = rng.integers(5, n - 5, n_soil)
    sv = [float(conc[a, b] * np.exp(rng.normal(0, noise))) for a, b in zip(sr, sc)]
    sxy = [cen(a, b) for a, b in zip(sr, sc)]
    gpd.GeoDataFrame(dict(Au_ppb=sv), geometry=gpd.points_from_xy([p[0] for p in sxy], [p[1] for p in sxy]), crs=epsg) \
        .to_file(folder / 'soils.gpkg')
    occ = [cen(*rc_) for _, rc_ in src_pts]
    gpd.GeoDataFrame(dict(NAME=[s for s, _ in src_pts]), geometry=gpd.points_from_xy([p[0] for p in occ], [p[1] for p in occ]),
                     crs=epsg).to_file(folder / 'occurrences.gpkg')
    return dict(folder=folder, source_mask=src, sources=src_pts, cell=cell, n=n, x0=x0, y1=y1, geol=geol)
