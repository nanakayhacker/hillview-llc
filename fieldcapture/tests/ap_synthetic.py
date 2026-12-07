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
