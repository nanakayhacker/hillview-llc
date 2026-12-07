"""A synthetic alluvial gold target for the MRE tests and demonstrations: ~100 pits on a jittered 25 m grid
across a palaeochannel trending 045 degrees (NE), on ground that falls gently to the south. Each pit logs
topsoil/overburden, 0.5 m gravel intervals and saprock at the base. Gold is rich along the channel axis and fades
across it, so the variography must find the major direction near 045."""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np

from core.models import GisLayer, IntervalInput, MreTarget, PitHeader
from db.repository import Repository

EPSG = 32621
PROJECT = "Synthetic Creek"
X0, Y0, W, H = 600000.0, 700000.0, 300.0, 220.0
CHANNEL_AZIMUTH = 45.0


def channel_grade(x, y, rng=None):
    """Mean grade (g/m3) at a point: a Gaussian profile across the channel, a slow pulse along it."""
    ue, un = math.sin(math.radians(CHANNEL_AZIMUTH)), math.cos(math.radians(CHANNEL_AZIMUTH))
    cx, cy = X0 + W / 2, Y0 + H / 2
    along = (x - cx) * ue + (y - cy) * un
    across = (x - cx) * un - (y - cy) * ue
    g = 0.05 + 1.6 * math.exp(-(across / 45.0) ** 2) * (0.75 + 0.25 * math.cos(along / 60.0))
    return g


def build(tmp_path: Path, seed: int = 7, spacing: float = 25.0, repo: Repository | None = None):
    """Seed `repo` (a new in-memory one if None); `tmp_path` must be the layers directory the boundary is
    read from."""
    import geopandas as gpd
    from shapely.geometry import Polygon

    rng = np.random.default_rng(seed)
    repo = repo if repo is not None else Repository(":memory:")
    repo.add_project(PROJECT, "SYN")
    repo.set_project_epsg_code(PROJECT, EPSG)
    repo.add_prospect("Creek-1", PROJECT)
    pits = []
    n = 0
    for gx in np.arange(X0 + 10, X0 + W, spacing):
        for gy in np.arange(Y0 + 10, Y0 + H, spacing):
            n += 1
            x = float(gx + rng.uniform(-4, 4))
            y = float(gy + rng.uniform(-4, 4))
            rl = 120.0 - 0.03 * (y - Y0) + 0.8 * math.sin((x - X0) / 40.0)
            pit_id = f"SYN{n:03d}"
            over = float(rng.uniform(1.0, 2.5))
            over = round(over * 2) / 2
            ore_th = round(float(rng.uniform(1.0, 3.0)) * 2) / 2
            depth = over + ore_th + 0.5
            repo.create_pit(PitHeader(
                pit_id=pit_id, project=PROJECT, prospect="Creek-1", max_depth_m=depth,
                planned_intervals=int(depth / 0.5), easting=x, northing=y, rl=rl, logger="Synthetic",
                date=dt.date(2026, 11, 1), landform="alluvial flat", comments="synthetic test pit"))
            seq = 1
            d = 0.0
            while d < over - 1e-9:
                repo.save_interval(IntervalInput(pit_id=pit_id, seq=seq, from_m=d, to_m=d + 0.5,
                                                 lithology="CLAY" if d else "TOPSOIL", color="BR", zone="OVERBURDEN",
                                                 headpan_count=80, au_weight_g=round(float(rng.uniform(0, .03)), 4)))
                seq += 1
                d += 0.5
            base_g = channel_grade(x, y)
            while d < over + ore_th - 1e-9:
                g = base_g * float(rng.lognormal(0, 0.35)) * (1.15 if d - over < 1 else 0.9)
                repo.save_interval(IntervalInput(pit_id=pit_id, seq=seq, from_m=d, to_m=d + 0.5,
                                                 lithology="GRAVEL", color="YE", zone="ORE", headpan_count=80,
                                                 au_weight_g=round(g, 4)))
                seq += 1
                d += 0.5
            repo.save_interval(IntervalInput(pit_id=pit_id, seq=seq, from_m=d, to_m=d + 0.5, lithology="SAPROCK",
                                             color="GR", zone="SAPROCK", headpan_count=80, au_weight_g=0.0))
            pits.append(pit_id)

    shp_dir = tmp_path / "syn_boundary"
    shp_dir.mkdir(parents=True, exist_ok=True)
    boundary = Polygon([(X0, Y0), (X0 + W, Y0), (X0 + W, Y0 + H), (X0, Y0 + H)])
    gpd.GeoDataFrame({"n": ["target"]}, geometry=[boundary], crs=f"EPSG:{EPSG}").to_file(shp_dir / "boundary.shp")
    layer = GisLayer(id=None, project=PROJECT, purpose="block", kind="vector",
                     file_path="syn_boundary/boundary.shp", display_name="Synthetic Creek boundary",
                     epsg_code=EPSG, geometry_type="Polygon", uploaded_at=dt.datetime.now())
    layer_id = repo.add_gis_layer(layer)
    layer = repo.get_gis_layer(layer_id)
    target = MreTarget(target_id="SYN-T1", project=PROJECT, boundary_layer_id=layer_id, dilution_pct=10.0,
                       specific_gravity=1.35, created_at=dt.datetime.now(), block_size_m=10.0,
                       max_search_radius_m=40.0)
    repo.create_mre_target(target)
    return repo, layer, repo.get_mre_target("SYN-T1"), pits
