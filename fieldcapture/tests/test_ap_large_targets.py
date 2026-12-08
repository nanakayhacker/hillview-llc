"""A run on a large property whose targets are zone polygons (144,518 positive cells, no negatives) sat in the
spatial cross-validation for hours with no log line: every model fit used ~300,000 labelled rows. The training
set is now declustered to a bounded size, slow algorithms are fitted on a capped subset, each optimiser search
has a time limit, and a heartbeat keeps the log and progress moving."""
import time

import numpy as np
import pytest

pytest.importorskip("sklearn")

from alluvial_prospectivity import catalog  # noqa: E402
from alluvial_prospectivity.engine import models as M  # noqa: E402
from alluvial_prospectivity.engine.data import decluster  # noqa: E402
from alluvial_prospectivity.engine.optimizers import optimise  # noqa: E402


def test_decluster_bounds_the_count_and_keeps_the_spread():
    rng = np.random.default_rng(0)
    dense = np.argwhere(np.ones((400, 400), bool))            # 160,000 cells: one big target zone
    isolated = np.array([[1000, 1000], [1500, 20], [20, 1500]])
    rc = np.r_[dense, isolated]
    keep, block = decluster(rc, 3000, rng)
    assert 0 < len(keep) <= 3000 and block > 1
    assert len(np.unique(keep)) == len(keep)
    sel = rc[keep]
    assert sel[:, 0].min() < 20 and sel[:, 0].max() > 380         # still spans the zone
    assert len(set(map(tuple, sel)) & set(map(tuple, isolated))) == 3  # isolated samples are never thinned away
    k2, b2 = decluster(rc[:100], 3000, rng)
    assert len(k2) == 100 and b2 == 1                              # small sets are untouched
    assert len(decluster(rc, 0, rng)[0]) == len(rc)                # 0 = no limit


def test_parameters_exist_in_both_modules():
    for mode in ('alluvial', 'hardrock'):
        p = catalog.default_params(mode)
        assert p['max_positive_cells'] == 3000 and p['max_negative_cells'] == 3000 and p['search_minutes'] == 10.0


def test_search_time_limit_keeps_the_best_so_far():
    calls = []

    def slow(g):
        calls.append(1); time.sleep(0.05); return float(-np.sum((g - .3) ** 2))
    obj = optimise('DE', slow, 4, budget=1000, seed=1, pop=6, deadline=time.time() + 0.3)
    assert obj.timed_out and 1 <= obj.n < 1000 and obj.bestg is not None
    obj2 = optimise('PSO', slow, 4, budget=8, seed=1, pop=4)
    assert not obj2.timed_out and obj2.n == 8


def test_slow_algorithms_fit_on_a_capped_balanced_subset():
    rows = np.arange(50000); y = (np.arange(50000) % 3 == 0).astype(int)
    sub = M._cap_rows(rows, y, 4000, 0)
    assert len(sub) == 4000 and 0.3 < y[sub].mean() <= 0.5
    assert len(M._cap_rows(rows[:100], y[:100], 4000, 0)) == 100
    assert M.MAX_FIT_ROWS['SVM'] <= 5000 and M.MAX_FIT_ROWS['CNN'] <= 10000


def test_large_zone_target_is_declustered_in_a_real_stack(tmp_path):
    """Zone polygons around every fault make thousands of positive cells; the model data keeps at most the cap."""
    import geopandas as gpd
    from alluvial_prospectivity.engine import data as DATA
    from alluvial_prospectivity.engine.stack import build_stack
    from tests.ap_synthetic import make_hardrock
    syn = make_hardrock(tmp_path / 'syn')
    f = gpd.read_file(syn / 'faults.gpkg')
    gpd.GeoDataFrame(dict(n=[1] * len(f)), geometry=f.buffer(400), crs=f.crs).to_file(syn / 'zones.gpkg')
    L = lambda role, slot, fn, **st: dict(role=role, slot=slot, path=str(syn / fn), settings=st, name=fn,
                                         info=dict(kind='raster' if fn.endswith('.tif') else 'vector'))
    layers = [L('input', 'boundary', 'boundary.geojson'), L('input', 'geology', 'geology.gpkg', lith_attr='UNIT'),
              L('input', 'dem', 'dem.tif'), L('input', 'structures', 'faults.gpkg'), L('target', 'zones', 'zones.gpkg')]
    p = dict(catalog.default_params('hardrock'), mode='hardrock', cell=25.0, max_positive_cells=300)
    meta = build_stack(layers, p, 32620, tmp_path, tmp_path / 'work', log=lambda *a: None)
    assert meta['n_pos'] > 1000
    lines = []
    d = DATA.load(tmp_path / 'work', p, log=lines.append)
    assert d.n_pos <= 300 and len(d.all_pos) == meta['n_pos']
    assert d.n_pseudo <= 2 * 300 + 1
    assert d.thin_rule['positive']['before'] == meta['n_pos'] and any('declustered' in s for s in lines)
    assert DATA.summary(d)['thinning']['positive']['after'] == d.n_pos


def test_projects_saved_with_the_old_default_of_two_workers_switch_to_automatic(tmp_path):
    from alluvial_prospectivity.engine.pipeline import resolve_workers
    from alluvial_prospectivity.storage import Store, write_json
    st = Store(tmp_path, 'hardrock')
    p = st.create_project('Aurora')
    assert p['params']['workers'] == 0
    old = dict(p); old['params'] = {k: v for k, v in p['params'].items() if k not in ('search_minutes',)}
    old['params']['workers'] = 2
    write_json(st.pdir(p['id']) / 'project.json', old)
    assert st.get(p['id'])['params']['workers'] == 0               # old default -> automatic
    old['params']['workers'] = 6
    write_json(st.pdir(p['id']) / 'project.json', old)
    assert st.get(p['id'])['params']['workers'] == 6               # a deliberate choice is kept
    assert resolve_workers(0) >= 1 and resolve_workers(3) == 3 and resolve_workers(None) >= 1
