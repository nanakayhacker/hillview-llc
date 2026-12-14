"""Point evidence of gold enrichment: reading, cleaning, snapping and merging, one sample layer at a time."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import catalog
from ..engine.stack import StackError, _read_vector


def read_points(layers, pdir, epsg):
    """Every sample layer as (layer, x, y, value, flatness) before the grid exists (the grid extent needs them)."""
    out = []
    for l in layers:
        if l['role'] != 'target' or l['slot'] != 'samples':
            continue
        g = _read_vector(Path(pdir) / l['path'], epsg)
        g = g.explode(index_parts=False)
        g = g[g.geometry.geom_type == 'Point']
        s = l['settings']; att = s.get('value_attr')
        if not att or att not in g.columns:
            raise StackError(f'{l["name"]}: choose the value attribute.')
        from ..engine.values import no_numbers_message, parse_values
        v, cens, vinfo = parse_values(g[att].values)
        if not np.isfinite(v).any():
            from ..engine.attrtypes import describe, profile
            pf = profile(g[att].values)
            if pf['kind'] in ('categorical', 'multi-categorical', 'ordinal'):
                raise StackError(f'{l["name"]}: attribute "{att}" holds labels, not measured gold ({describe(pf)}). The '
                                 f'unmixing needs gold values; put a label layer in "Known primary gold occurrences" '
                                 f'(it filters on the labels) or choose the column with the assay results.')
            raise StackError(no_numbers_message(l['name'], att, vinfo))
        v = np.where(cens, -v, v)                                          # censored: negative, as "<DL" convention below
        fl = parse_values(g[s['flatness_attr']].values)[0] if s.get('flatness_attr') in g.columns else np.full(len(g), np.nan)
        out.append(dict(layer=l, x=g.geometry.x.values, y=g.geometry.y.values, v=v, flat=fl, text=vinfo))
    return out


def prepare(raw, T, params, log=print):
    """Clean one layer and put its samples on the grid.

    * values written as "<DL" are read as negative numbers (a laboratory convention); they, zeros and values below
      the stated detection limit become half the detection limit (the usual substitution for censored values);
    * drainage samples are snapped to the cell with the largest contributing area within snap_m;
    * samples sharing a cell are merged (geometric mean of the values);
    * samples outside the grid, or with no value, are dropped and counted."""
    l = raw['layer']; s = l['settings']
    dt = s.get('data_type') or 'Stream sediment'
    spec = catalog.DATA_TYPES.get(dt)
    if spec is None:
        raise StackError(f'{l["name"]}: unknown data type {dt!r}.')
    x, y, v, fl = raw['x'], raw['y'], raw['v'].copy(), raw['flat']
    rep = dict(layer=l['name'], data_type=dt, transport=spec['transport'], particulate=spec['particulate'], records=int(len(v)),
               not_numeric=int((raw.get('text') or {}).get('text', 0)), not_numeric_examples=(raw.get('text') or {}).get('examples', []))
    dl = float(s.get('detection_limit') or 0)
    rep['dl_source'] = 'given'
    cens = (v < 0) | (v == 0) | ((dl > 0) & (v < dl))
    if (v < 0).any() and dl <= 0:
        dl = float(np.nanmax(-v[v < 0]))                 # "<0.5" style values give the detection limit
        rep['dl_source'] = 'from "<" values'
    finite_pos = v[np.isfinite(v) & (v > 0)]
    if dl <= 0:
        dl = float(finite_pos.min()) if finite_pos.size else 1.0
        rep['dl_source'] = 'none given: smallest positive value (used only for zero values)'
    v = np.where(cens & np.isfinite(v), dl / 2.0, v)
    rep['censored'] = int((cens & np.isfinite(raw['v'])).sum()); rep['detection_limit'] = dl
    ok = np.isfinite(v) & (v > 0)
    rep['no_value'] = int((~ok).sum())
    g = T.grid
    r, c = g.rowcol(x, y)
    inside = ok & (r >= 0) & (r < g.H) & (c >= 0) & (c < g.W)
    rep['outside_grid'] = int((ok & ~inside).sum())
    r, c, v, x, y, fl = r[inside], c[inside], v[inside], x[inside], y[inside], fl[inside]
    idx = r * g.W + c
    moved = np.zeros(len(idx))
    if spec['transport'] == 'drainage' and float(params['snap_m']) > 0 and len(idx):
        # to the NEAREST channel cell within snap_m (not the largest: that jumps a tributary sample onto the trunk
        # stream beside it, the wrong catchment); a sample already on a channel stays; ties go to the larger area
        rad = int(np.ceil(float(params['snap_m']) / g.cell))
        st2 = T.stream.reshape(g.H, g.W); A2 = T.A.reshape(g.H, g.W)
        for k in range(len(idx)):
            r0, c0 = divmod(int(idx[k]), g.W)
            if st2[r0, c0]:
                continue
            rr = slice(max(0, r0 - rad), min(g.H, r0 + rad + 1)); cc = slice(max(0, c0 - rad), min(g.W, c0 + rad + 1))
            yy, xx = np.mgrid[rr, cc]
            d = np.hypot(yy - r0, xx - c0) * g.cell
            ok = st2[rr, cc] & (d <= float(params['snap_m']))
            if not ok.any():
                continue
            key = np.where(ok, d - 1e-9 * A2[rr, cc] / A2.max(), np.inf)
            j = np.unravel_index(int(np.argmin(key)), key.shape)
            moved[k] = d[j]; idx[k] = (rr.start + j[0]) * g.W + (cc.start + j[1])
        rep['snapped'] = int((moved > 0).sum()); rep['snap_median_m'] = float(np.median(moved[moved > 0])) if (moved > 0).any() else 0.0
        rep['off_channel'] = int((~T.stream[idx]).sum())
    # merge samples in the same cell (geometric mean)
    uniq, inv = np.unique(idx, return_inverse=True)
    lv = np.bincount(inv, np.log(v)) / np.bincount(inv)
    cnt = np.bincount(inv)
    xs = np.bincount(inv, x) / cnt; ys = np.bincount(inv, y) / cnt
    flv = np.full(len(uniq), np.nan)
    if np.isfinite(fl).any():
        okf = np.isfinite(fl)
        num = np.bincount(inv[okf], fl[okf], minlength=len(uniq)); den = np.bincount(inv[okf], minlength=len(uniq))
        flv = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    rep['merged'] = int(len(v) - len(uniq)); rep['used'] = int(len(uniq))
    if len(uniq) < 5:
        raise StackError(f'{l["name"]}: only {len(uniq)} usable samples inside the grid; at least 5 are needed.')
    log(f'{l["name"]} ({dt}): {rep["used"]} samples used of {rep["records"]} ({rep["censored"]} below detection set to '
        f'{dl / 2:g}, {rep["outside_grid"]} outside the grid, {rep["merged"]} merged into shared cells'
        + (f', {rep["snapped"]} snapped to the channel, median {rep["snap_median_m"]:.0f} m' if rep.get('snapped') else '') + ').')
    return dict(name=l['name'], lid=l['id'], spec=spec, data_type=dt, cell=uniq.astype(np.int64), obs=np.exp(lv),
                x=xs, y=ys, n_merged=cnt, flatness=flv, cutoff=float(s.get('cutoff') or 0), report=rep)
