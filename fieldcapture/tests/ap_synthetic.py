"""A synthetic alluvial property, unlike Puruni: DEM raster instead of contours, no streams, no SPI/STI
(all derived), a fault layer, a boundary polygon, a different CRS (UTM 20N) and a geochemistry-only target.
Gold is placed where streams leave a granite-greenstone contact and lose energy: the model must find that."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def make(folder, seed=1, epsg=32620, cell=25.0, n=120):
    import geopandas as gpd
    import rasterio
    import shapely
    from rasterio.transform import from_origin
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x0, y1 = 500000.0, 800000.0
    yy, xx = np.mgrid[0:n, 0:n]
    # a tilted surface with three valleys and noise
    z = 300 - 0.9 * yy + 18 * np.sin(xx / 9.0) + 10 * np.cos((xx + yy) / 15.0) + rng.normal(0, 0.6, (n, n))
    T = from_origin(x0, y1, cell, cell)
    with rasterio.open(folder / 'dem.tif', 'w', driver='GTiff', height=n, width=n, count=1, dtype='float32',
                       crs=f'EPSG:{epsg}', transform=T, nodata=-9999) as o:
        o.write(z.astype('float32'), 1)
    W = n * cell
    box = lambda a, b, c, d: shapely.box(x0 + a * W, y1 - d * W, x0 + b * W, y1 - c * W)
    geo = gpd.GeoDataFrame(dict(UNIT=['Granite', 'Greenstone', 'Sediments']),
                           geometry=[box(0, .45, 0, 1), box(.45, 1, 0, .55), box(.45, 1, .55, 1)], crs=epsg)
    geo.to_file(folder / 'geology.gpkg')
    gpd.GeoDataFrame(dict(name=['boundary']), geometry=[box(.02, .98, .02, .98)], crs=epsg).to_file(folder / 'boundary.geojson')
    gpd.GeoDataFrame(dict(id=[1]), geometry=[shapely.LineString([(x0 + .2 * W, y1 - .1 * W), (x0 + .8 * W, y1 - .9 * W)])],
                     crs=epsg).to_file(folder / 'faults.gpkg')
    # gold: valley floors (local minima across x) downslope of the contact (x = 0.45 W), in the middle band
    valley = np.sin(xx / 9.0) < -0.75
    contact_d = np.abs(xx * cell - .45 * W)
    p = valley & (contact_d < 600) & (yy > 0.35 * n) & (yy < 0.9 * n)
    r, c = np.nonzero(p)
    pick = rng.choice(len(r), min(60, len(r)), replace=False)
    pts_pos = [(x0 + (c[i] + .5) * cell, y1 - (r[i] + .5) * cell, float(rng.uniform(20, 300))) for i in pick]
    q = ~valley & (yy > 0.1 * n) & (yy < 0.95 * n)
    r2, c2 = np.nonzero(q)
    pick2 = rng.choice(len(r2), 40, replace=False)
    pts_neg = [(x0 + (c2[i] + .5) * cell, y1 - (r2[i] + .5) * cell, float(rng.uniform(0, 4))) for i in pick2]
    P = pts_pos + pts_neg
    gpd.GeoDataFrame(dict(Au_ppb=[v for _, _, v in P]), geometry=gpd.points_from_xy([a for a, _, _ in P], [b for _, b, _ in P]),
                     crs=epsg).to_file(folder / 'soil_geochem.gpkg')
    return folder


def make_hardrock(folder, seed=2, epsg=32620, cell=25.0, n=120):
    """The same property (DEM, geology, boundary) with a crossing fault set and lode-style gold: on medium and high
    ground near faults, near the granite-greenstone contact and near where the faults cross it, plus a few results
    on the valley floors just below (shed from the slopes), which the hard-rock module must move upslope."""
    import geopandas as gpd
    import shapely
    folder = make(folder, seed=seed, epsg=epsg, cell=cell, n=n)
    rng = np.random.default_rng(seed + 100)
    x0, y1 = 500000.0, 800000.0
    W = n * cell
    faults = [shapely.LineString([(x0 + .2 * W, y1 - .1 * W), (x0 + .8 * W, y1 - .9 * W)]),
              shapely.LineString([(x0 + .15 * W, y1 - .75 * W), (x0 + .85 * W, y1 - .3 * W)]),
              shapely.LineString([(x0 + .45 * W, y1 - .05 * W), (x0 + .55 * W, y1 - .95 * W)])]
    gpd.GeoDataFrame(dict(id=[1, 2, 3]), geometry=faults, crs=epsg).to_file(folder / 'faults.gpkg')
    yy, xx = np.mgrid[0:n, 0:n]
    cx, cy = x0 + (xx + .5) * cell, y1 - (yy + .5) * cell
    fu = shapely.union_all(faults)
    dfault = shapely.distance(fu, shapely.points(cx.ravel(), cy.ravel())).reshape(n, n)
    dcontact = np.abs(xx * cell - .45 * W)
    ridge = np.sin(xx / 9.0) > 0.2                      # medium and high ground between the valleys
    inner = (xx > 4) & (xx < n - 4) & (yy > 4) & (yy < n - 4)
    fav = ridge & inner & (dfault < 300) & (dcontact < 900)
    r, c = np.nonzero(fav)
    pick = rng.choice(len(r), min(55, len(r)), replace=False)
    pos = [(cx[r[i], c[i]], cy[r[i], c[i]], float(rng.uniform(15, 400))) for i in pick]
    valley = (np.sin(xx / 9.0) < -0.85) & inner & (dfault < 400) & (dcontact < 900)
    r, c = np.nonzero(valley)
    pick = rng.choice(len(r), min(8, len(r)), replace=False)
    pos += [(cx[r[i], c[i]], cy[r[i], c[i]], float(rng.uniform(15, 100))) for i in pick]
    neg_ok = inner & (dfault > 600)
    r, c = np.nonzero(neg_ok)
    pick = rng.choice(len(r), 45, replace=False)
    neg = [(cx[r[i], c[i]], cy[r[i], c[i]], float(rng.uniform(0, 4))) for i in pick]
    P = pos + neg
    gpd.GeoDataFrame(dict(Au_ppb=[v for _, _, v in P]), geometry=gpd.points_from_xy([a for a, _, _ in P], [b for _, b, _ in P]),
                     crs=epsg).to_file(folder / 'soil_geochem.gpkg')
    return folder
