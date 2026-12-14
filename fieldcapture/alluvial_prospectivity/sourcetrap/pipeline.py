"""Source -> Pathway -> Trap run: stages, per-layer unmixing, combination, zones, pathways, traps, follow-up."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .. import catalog
from ..engine.stack import StackError, _rank, _read_vector
from . import followup, geomorph, inverse, network, pathway, samples

STAGES = [('read', 'Read the gold evidence samples', 2),
          ('terrain', 'Grid, drainage, geomorphic indices and plausibility prior', 12),
          ('unmix', 'Unmixing: forward models, variants and cross-validation', 30),
          ('uncert', 'Uncertainty: bootstrap, resolution and recovery tests', 16),
          ('trace', 'Source zones, pathways, placer traps and follow-up sites', 8),
          ('hybrid', 'Hybrid: weights of evidence, belief functions, metaheuristics, subzone analysis', 19),
          ('aggregate', 'Boolean aggregator: hard-rock x tracing, contact haloes, confidence', 4),
          ('outputs', 'GIS outputs, figures and reports', 9)]
STAGES_LABEL = [(k, l) for k, l, _ in STAGES]


def _numlist(t):
    return [float(x) for x in str(t).replace(';', ',').split(',') if x.strip()]


def _variants(S, params):
    kind, part = S['spec']['transport'], S['spec']['particulate']
    test = bool(params.get('test_variants', True))
    v = []
    if kind == 'drainage':
        v.append(('conservative', 'Conservative mixing, uniform erosion (Hawkes 1976; Lipp et al. 2021)', dict(erosion='uniform')))
        if test:
            v.append(('slope_erosion', 'Conservative mixing, erosion weighted by slope', dict(erosion='slope')))
            if part:
                kms = _numlist(params['transport_km'])
                for km in kms:
                    v.append((f'loss_{km:g}km', f'Grain loss along the way, length {km:g} km', dict(erosion='uniform', loss_m=km * 1000)))
                v.append(('trap', 'Conservative mixing scaled by the trap efficiency at the sample', dict(erosion='uniform', beta=1.0)))
                if np.isfinite(S['flatness']).mean() >= 0.5 and kms:
                    mid = float(np.median(kms))
                    v.append(('flatness', f'Grain loss {mid:g} km scaled by the measured grain flatness',
                              dict(erosion='uniform', loss_m=mid * 1000, flat=True)))
    elif kind == 'slope':
        v.append(('insitu', 'Residual: the soil reflects the ground where it was taken', dict(L=0.0)))
        if test:
            for mm in _numlist(params['soil_transport_m']):
                v.append((f'soil_{mm:g}m', f'Downslope transport, length {mm:g} m', dict(L=mm)))
    else:
        v.append(('insitu', 'In place: the value reflects the ground where it was taken', dict(L=0.0)))
    return v


def _operator(T, S, U, kw, trap, csr):
    if S['spec']['transport'] == 'drainage':
        fs = None
        if kw.get('flat'):
            f = S['flatness']; med = np.nanmedian(f)
            fs = np.where(np.isfinite(f), 2.0 ** np.round(np.log2(np.clip(f / med, .25, 4))), 1.0)
        G, Wk = network.drainage_operator(T, S, U, erosion=kw.get('erosion', 'uniform'), loss_m=kw.get('loss_m'),
                                          trap=trap, beta=kw.get('beta', 0.0), flat_scale=fs)
        return G, Wk
    G = network.slope_operator(T, S, U, kw.get('L', 0.0), *csr)
    return G, U['area_m2'].astype(float)


def unmix_layer(T, S, params, trap, csr, seed, log, cancel, progress):
    kind = S['spec']['transport']
    o = S['obs']; N = len(o)
    m = float(np.exp(np.median(np.log(o))))
    if kind == 'drainage':
        U = network.drainage_units(T, S)
    else:
        reach = 3 * max([0.0] + (_numlist(params['soil_transport_m']) if kind == 'slope' and params.get('test_variants', True) else []))
        U = network.block_units(T, S, int(params['max_units']), reach)
    edges = U['edges']
    folds, fold_desc = inverse.folds_for(S, kind, int(params['cv_folds']), seed)
    base = inverse.baselines(S, folds)
    vs = _variants(S, params)
    rows, cand = [], {}
    for i, (key, label, kw) in enumerate(vs):
        if cancel():
            from ..engine.optimizers import Cancelled
            raise Cancelled()
        progress(i / max(len(vs), 1), f'{S["name"]}: {label}')
        G, Wk = _operator(T, S, U, kw, trap, csr)
        lam, e, p, curve = inverse.choose_lambda(G, o, m, edges, folds, cancel=cancel)
        cand[key] = dict(G=G, Wk=Wk, lam=lam, e=e, p=p, curve=curve, label=label, kw=kw)
        s = inverse.summarise(e, p, o)
        rows.append(dict(key=key, label=label, lam=lam, curve=curve, **s))
        log(f'  {S["name"]} - {label}: held-out RMSE(log10) {s["rmse_log10"]:.3f}, median error x{10 ** s["median_err"]:.2f}, '
            f'R2(log) {s["r2_log"]:.2f}, Spearman {s["spearman"]:.2f} (smoothing {lam:.3g}).')
    dkey = vs[0][0]; chosen = dkey
    e_def = cand[dkey]['e']; rms = lambda e: float(np.sqrt(np.mean(e ** 2))); best = rms(e_def)
    alpha, gain = float(params['adopt_alpha']), float(params['adopt_gain'])
    for r in rows:
        if r['key'] == dkey:
            r.update(adopted=True, p_value=None, gain=0.0, decision='default'); continue
        ok, pv, rel = inverse.adopt(e_def, cand[r['key']]['e'], alpha, gain)
        r.update(p_value=pv, gain=rel, adopted=False,
                 decision=('supported' if ok else ('not significant' if pv >= alpha else 'gain too small')))
        if ok and rms(cand[r['key']]['e']) < best:
            best = rms(cand[r['key']]['e']); chosen = r['key']
    for r in rows:
        r['selected'] = r['key'] == chosen
        if r['key'] == chosen and chosen != dkey:
            r['decision'] = 'adopted'
    C = cand[chosen]
    s_model = inverse.summarise(C['e'], C['p'], o)
    s_idw = inverse.summarise(base['idw'], base['p_idw'], o)
    s_med = dict(median_err=float(np.median(base['median'])), rmse_log10=float(np.sqrt(np.mean(base['median'] ** 2))))
    # is the model's held-out error different from the baselines'? (paired, two-sided Wilcoxon on squared errors)
    from scipy.stats import wilcoxon
    for b, sm in (('idw', s_idw), ('median', s_med)):
        d = C['e'] ** 2 - base[b] ** 2
        try:
            sm['p_vs_model'] = float(wilcoxon(d, zero_method='zsplit').pvalue) if not np.allclose(d, 0) else 1.0
        except ValueError:
            sm['p_vs_model'] = 1.0
    log(f'{S["name"]}: model "{C["label"]}"; held-out RMSE(log10) {s_model["rmse_log10"]:.3f} against {s_idw["rmse_log10"]:.3f} '
        f'for inverse-distance weighting and {float(np.sqrt(np.mean(base["median"] ** 2))):.3f} for the median.')
    G, lam = C['G'], C['lam']
    x = inverse.solve(G, o, m, edges, lam)
    fit = inverse.predict(G, x, m)
    lr = np.log(C['p'] / o)
    sigma = float(max(0.05, 1.4826 * np.median(np.abs(lr - np.median(lr)))))
    return dict(S=S, U=U, m=m, folds=folds, fold_desc=fold_desc, variants=rows, chosen=chosen, C=C, x=x, fit=fit,
                sigma=sigma, cv=s_model, idw=s_idw, median=s_med, base=base, kind=kind)


def uncertainty(R, params, seed, log, cancel, progress):
    S, U, C = R['S'], R['U'], R['C']
    o = S['obs']; m = R['m']; G = C['G']; lam = C['lam']; edges = U['edges']
    B = int(params['bootstrap'])
    progress(0.0, f'{S["name"]}: bootstrap')
    X = inverse.bootstrap(G, o, m, edges, lam, R['sigma'], B, seed, cancel)
    Cb = m * X
    thr = S['cutoff'] if S['cutoff'] > 0 else inverse.eda_threshold(o)
    R['threshold'] = float(thr); R['threshold_source'] = 'user cutoff' if S['cutoff'] > 0 else 'boxplot fence of the samples (Q3 + 1.5 IQR, log10)'
    R['chat'] = m * R['x']
    R['p5'], R['p50'], R['p95'] = np.percentile(Cb, [5, 50, 95], axis=0)
    R['pex'] = (Cb > thr).mean(0)
    progress(0.5, f'{S["name"]}: resolution and recovery tests')
    R['res'] = inverse.resolution(G, o, m, edges, lam)
    R['seen'] = np.asarray(abs(G).sum(0)).ravel() > 0          # units at least one sample sees
    W = C['Wk'] if R['kind'] == 'drainage' else U['area_m2'].astype(float)
    R['rec'], R['rec_tested'] = inverse.recovery(G, m, edges, lam, R['sigma'], W, int(params['recovery_tests']), seed, cancel=cancel)
    t = np.isfinite(R['rec'])
    R['recovery'] = dict(tested=int(t.sum()), hit=float(np.mean(R['rec'][t] == 1)) if t.any() else None,
                         hit_or_neighbour=float(np.mean(R['rec'][t] >= .5)) if t.any() else None)
    rs = R['res']
    log(f'{S["name"]}: noise (held-out, log) sigma {R["sigma"]:.2f}; anomalous threshold {thr:.4g} ({R["threshold_source"]}); '
        f'{int((R["pex"] >= .5).sum())} of {len(R["pex"])} units more likely than not above it; '
        + (f'median resolution {np.median(rs[R["seen"]]):.2f} over the {int(R["seen"].sum())} units the samples see; '
           if rs is not None and R['seen'].any() else '')
        + (f'recovery test: {100 * R["recovery"]["hit"]:.0f}% exact, {100 * R["recovery"]["hit_or_neighbour"]:.0f}% within a neighbour '
           f'({R["recovery"]["tested"]} units).' if R['recovery']['tested'] else 'no recovery test.'))
    if R['kind'] == 'drainage':
        R['hawkes'] = pathway.hawkes(S, U, C['Wk'], float(np.median(o)), R['chat'])
        log(f'{S["name"]}: Hawkes productivity increments vs unmixed sub-catchment productivity: Spearman '
            f'{R["hawkes"]["spearman"]:.2f}, top-10% overlap {100 * R["hawkes"]["top10_overlap"]:.0f}%.')
    return R


def filter_labels(g, l):
    """Keep the features whose label attribute carries a chosen class. Works for one label per feature ('Au') and for
    several ('Au, Cu Zn'): a feature is kept when any of its labels is chosen; 'gold' and 'Au' are the same label."""
    from ..engine.attrtypes import to_target
    s = l.get('settings') or {}
    att = s.get('value_attr')
    want = s.get('positive_classes') or s.get('filter_value')
    if not att or att not in g.columns:
        return g
    kind = s.get('value_type') or 'auto'
    t = to_target(g[att].values, kind, want or None, s.get('cutoff') if s.get('cutoff') not in (None, '', 0, 0.0) else None)
    if t['kind'] in ('numeric', 'integer') and not want and s.get('cutoff') in (None, '', 0, 0.0):
        return g                                            # a numeric column without a cutoff: keep every feature
    return g[t['pos']]


def _occurrence_cells(layers, pdir, epsg, T):
    cells = []
    for l in layers:
        if l['role'] != 'target' or l['slot'] not in ('occurrences', 'zones'):
            continue
        g = _read_vector(Path(pdir) / l['path'], epsg)
        g = filter_labels(g, l)
        if l['slot'] == 'zones':
            m = T.grid.rasterize([(geom, 1) for geom in g.geometry], fill=0, dtype='uint8').astype(bool).ravel()
            cells.append(np.flatnonzero(m))
        else:
            g = g.explode(index_parts=False); g = g[g.geometry.geom_type == 'Point']
            r, c = T.grid.rowcol(g.geometry.x.values, g.geometry.y.values)
            ok = (r >= 0) & (r < T.H) & (c >= 0) & (c < T.W)
            cells.append(r[ok] * T.W + c[ok])
    return np.unique(np.concatenate(cells)) if cells else np.array([], np.int64)


def _auc_capture(score, mask, pos):
    from sklearn.metrics import roc_auc_score
    y = np.zeros(mask.sum(), bool)
    idx = -np.ones(len(mask), np.int64); idx[mask] = np.arange(mask.sum())
    p = idx[pos]; p = p[p >= 0]
    if len(p) < 3 or len(p) >= mask.sum():
        return None
    y[p] = True
    s = score[mask]
    top = s >= np.quantile(s, 0.9)
    return dict(auc=float(roc_auc_score(y, s)), capture10=float(top[y].mean()), n=int(len(p)))


def run(rdir, layers, params, epsg, pdir, name, progress=lambda *a, **k: None, log=print, cancel=lambda: False, run_id=None):
    rdir = Path(rdir); work = rdir / 'work'; work.mkdir(parents=True, exist_ok=True)
    seed = int(params.get('seed', 2026))
    times = {}
    t_all = time.time()
    weights = {k: w for k, _, w in STAGES}
    done = [0.0]

    def stage(key):
        def cb(frac, msg=None):
            progress(key, (done[0] + weights[key] * min(max(frac, 0), 1)) / 100.0, msg)
        return cb

    def finish(key, t0):
        times[key] = round(time.time() - t0, 1); done[0] += weights[key]; progress(key, done[0] / 100.0)

    # ---------------------------------------------------------------- read
    t0 = time.time(); stage('read')(0)
    raw = samples.read_points(layers, pdir, epsg)
    if not raw:
        raise StackError('Upload at least one gold evidence sample layer.')
    allxy = np.concatenate([np.column_stack([r['x'], r['y']]) for r in raw])
    finish('read', t0)

    # ---------------------------------------------------------------- terrain
    t0 = time.time(); stage('terrain')(0, 'Grid, flow routing and indices')
    T = geomorph.build(layers, params, epsg, pdir, work, allxy, log)
    trap, base = pathway.trap_efficiency(T)
    csr = network.donors_csr(T.recv)
    finish('terrain', t0)

    # ---------------------------------------------------------------- unmix
    t0 = time.time()
    Ss = [samples.prepare(r, T, params, log) for r in raw]
    LR = []
    for i, S in enumerate(Ss):
        cb = stage('unmix')
        sub = lambda f, msg=None, i=i: cb((i + f) / len(Ss), msg)
        LR.append(unmix_layer(T, S, params, trap, csr, seed + i, log, cancel, sub))
    finish('unmix', t0)

    # ---------------------------------------------------------------- uncertainty
    t0 = time.time()
    for i, R in enumerate(LR):
        cb = stage('uncert')
        uncertainty(R, params, seed + i, log, cancel, lambda f, msg=None, i=i: cb((i + f) / len(LR), msg))
    finish('uncert', t0)

    # ---------------------------------------------------------------- combine, zones, pathways, traps, follow-up
    t0 = time.time(); stage('trace')(0, 'Combining the layers')
    n = T.n
    P = np.zeros(n); constrained = np.zeros(n, bool); notP = np.ones(n)
    for R in LR:
        lab = R['U']['lab']; inu = lab >= 0
        p = np.zeros(n); p[inu] = R['pex'][lab[inu]]
        notP[inu] *= (1 - p[inu]); constrained |= inu
        R['cell_pex'] = np.where(inu, p, np.nan)
        R['cell_c'] = np.where(inu, R['chat'][np.maximum(lab, 0)], np.nan)
        R['cell_p95'] = np.where(inu, R['p95'][np.maximum(lab, 0)], np.nan)
        R['cell_res'] = (np.where(inu & R['seen'][np.maximum(lab, 0)], R['res'][np.maximum(lab, 0)], np.nan)
                         if R['res'] is not None else np.full(n, np.nan))
        R['cell_rec'] = np.where(inu, R['rec'][np.maximum(lab, 0)], np.nan)
    P[constrained] = 1 - notP[constrained]
    constrained &= T.domain
    prior = T.prior
    occ = _occurrence_cells(layers, pdir, epsg, T)
    T.occ = occ
    pu = params.get('prior_use', 'auto')
    ev = {}
    if constrained.sum() > 20 and len(occ):
        for k, sc in (('prior', prior), ('data', P), ('combined', P * prior)):
            ev[k] = _auc_capture(sc, constrained, occ)
    gamma, gamma_why = 1.0, 'on (the samples choose the catchment, the plausibility places the source in it)'
    if pu == 'off':
        gamma, gamma_why = 0.0, 'off (set by the user)'
    elif pu == 'auto' and ev.get('combined') and ev.get('data'):
        if ev['combined']['auc'] < ev['data']['auc'] - 0.02:
            gamma, gamma_why = 0.0, (f'off: with it the known occurrences score worse (ROC-AUC {ev["combined"]["auc"]:.2f} '
                                     f'against {ev["data"]["auc"]:.2f} without)')
        else:
            gamma_why = (f'on: checked on {ev["combined"]["n"]} known-occurrence cells (ROC-AUC {ev["combined"]["auc"]:.2f} with, '
                         f'{ev["data"]["auc"]:.2f} without)')
    elif pu == 'auto':
        gamma_why += '; not checked: fewer than 3 known occurrences inside the sampled ground'
    SL = np.where(constrained, P * prior ** gamma, np.nan)
    log(f'Source likelihood = P(source unit above threshold) x plausibility^{gamma:g}: plausibility {gamma_why}.')

    # zones
    from scipy import ndimage
    zshare = float(params['zone_share']) / 100.0
    zl = np.zeros(n, np.int32); nz = 0; zones = []
    if constrained.any():
        q = np.nanquantile(SL[constrained], 1 - zshare)
        cand = constrained & (P >= 0.5) & (SL >= q)
        lab2, nz0 = ndimage.label(cand.reshape(T.H, T.W), structure=np.ones((3, 3)))
        lab2 = lab2.ravel()
        info = []
        for z in range(1, nz0 + 1):
            c = np.flatnonzero(lab2 == z)
            if len(c) < 2:
                continue
            info.append((float(SL[c].mean()), len(c), z, c))
        info.sort(key=lambda t: (-t[0], -t[1]))
        for rank, (msl, nc, z, c) in enumerate(info, 1):
            zl[c] = rank
            drs = [R for R in LR if (R['U']['lab'][c] >= 0).any()]
            dom = max(drs, key=lambda R: np.nanmean(R['cell_pex'][c])) if drs else None
            xs = T.grid.x0 + (c % T.W + .5) * T.cell; ys = T.grid.y1 - (c // T.W + .5) * T.cell
            occ_in = int(np.isin(c, occ).sum()) if len(occ) else 0
            zones.append(dict(ZONE=rank, CELLS=len(c), AREA_HA=round(len(c) * T.cell ** 2 / 1e4, 2), MEAN_SL=round(msl, 4),
                              MAX_P=round(float(P[c].max()), 3), MEAN_PRIOR=round(float(prior[c].mean()), 3),
                              LAYER=dom['S']['name'] if dom else '', DATA_TYPE=dom['S']['data_type'] if dom else '',
                              UNITS=','.join(str(int(u)) for u in np.unique(dom['U']['lab'][c]) if u >= 0)[:60] if dom else '',
                              CENT_X=round(float(xs.mean()), 1), CENT_Y=round(float(ys.mean()), 1), IN_AOI=bool(T.aoi[c].any()),
                              OCC_IN=occ_in))
        nz = len(zones)
    log(f'Source zones: {nz} (cells in the top {100 * zshare:g}% of the source likelihood over the sampled ground, where the '
        f'source unit is more likely than not above the threshold).')
    stage('trace')(0.3, 'Pathways and traps')
    # placer supply: source likelihood routed downstream (ground no sample sees: its plausibility x the mean probability)
    base_rate = float(np.nanmean(P[constrained])) if constrained.any() else 0.0
    src = np.where(constrained, np.nan_to_num(SL), base_rate * prior ** gamma) * T.domain
    Lg = float(params['gold_transport_km']) * 1000
    dr = [R for R in LR if R['kind'] == 'drainage']
    for R in dr:
        if R['C']['kw'].get('loss_m'):
            Lg = float(R['C']['kw']['loss_m']); break
    supply = pathway.accumulate_decay(T, src, Lg)
    vmask = trap > 0
    potential = np.zeros(n)
    if vmask.any():
        potential[vmask] = np.sqrt(np.clip(_rank(supply, vmask)[vmask], 0, 1) * trap[vmask])
    placer_check = []
    for R in LR:
        if R['S']['spec']['particulate']:
            from scipy.stats import spearmanr
            v = potential[R['S']['cell']]
            placer_check.append(dict(layer=R['S']['name'], n=len(v), spearman=float(spearmanr(v, R['S']['obs'])[0]),
                                     note='consistency only: these samples also informed the source model'))
    disp, dthr, dlayer = None, None, None
    if dr:
        R = dr[0]; kw = R['C']['kw']
        e = network.erosion_weight(T, kw.get('erosion', 'uniform'))
        disp = pathway.dispersion(T, R['U']['lab'], R['chat'], float(np.median(R['S']['obs'])), e, kw.get('loss_m'))
        dthr, dlayer = R['threshold'], R['S']['name']
    paths, path_geoms = pathway.source_paths(T, zl, nz, disp, dthr, potential)

    # follow-up
    stage('trace')(0.6, 'Follow-up sites')
    sites = []
    nzf = min(nz, int(params['followup_zones']))
    for z in range(1, nzf + 1):
        c = np.flatnonzero(zl == z)
        drs = [R for R in LR if (R['U']['lab'][c] >= 0).any()]
        if not drs:
            continue
        R = max(drs, key=lambda R: np.nanmean(R['cell_pex'][c]))
        lab = R['U']['lab']
        if R['kind'] == 'drainage':
            u = int(np.bincount(lab[c][lab[c] >= 0]).argmax())
            wgt = (prior ** gamma) * T.domain
            for k, (cell, share) in enumerate(followup.drainage_sites(T, lab, u, wgt, int(params['followup_sites']),
                                                                      lambda w: pathway.accumulate_decay(T, w)), 1):
                sites.append(dict(SITE=f'Z{z}-{k}', ZONE=z, LAYER=R['S']['name'], KIND='channel sample',
                                  X=round(T.grid.x0 + (cell % T.W + .5) * T.cell, 1), Y=round(T.grid.y1 - (cell // T.W + .5) * T.cell, 1),
                                  UNIT=u, SHARE=round(share, 3), AREA_HA=round(float(T.A[cell]) / 1e4, 1),
                                  WHY=f'Drains {100 * share:.0f}% of the posterior source mass of sub-catchment {u}: '
                                      f'its result tells which part holds the source.'))
        else:
            sampled = set(np.unique(lab[R['S']['cell']]).tolist())
            res = R['res'] if R['res'] is not None else np.full(len(R['pex']), np.nan)
            for k, (u, x, y, pp, rr) in enumerate(followup.block_sites(c, lab, R['pex'], res, R['U']['cx'], R['U']['cy'],
                                                                       sampled, int(params['followup_sites'])), 1):
                sites.append(dict(SITE=f'Z{z}-{k}', ZONE=z, LAYER=R['S']['name'], KIND='infill sample', X=round(x, 1), Y=round(y, 1),
                                  UNIT=u, SHARE=round(pp, 3), AREA_HA=round(float(R['U']['area_m2'][u]) / 1e4, 2),
                                  WHY=f'Block {u}: P(above threshold) {pp:.2f}, resolution {rr if rr is not None else float("nan"):.2f}: '
                                      f'unsampled ground inside the zone that the current samples resolve least.'))
    log(f'Follow-up: {len(sites)} new sites proposed for {nzf} zones.')

    # iteration: compare with the previous finished run of this project
    iteration = _previous(rdir, run_id, Ss, zones)
    finish('trace', t0)

    # ---------------------------------------------------------------- hybrid
    t0 = time.time(); stage('hybrid')(0, 'Hybrid model')
    hyb_maps, hyb = None, None
    if params.get('hybrid', True):
        from . import hybrid
        from ..engine.optimizers import Cancelled
        try:
            hyb_maps, hyb = hybrid.run(T, LR, params, occ, seed, log, cancel, stage('hybrid'))
        except Cancelled:
            raise
        except Exception as e:                     # the hybrid never takes the tracing results down with it
            import traceback
            hyb = dict(skipped=f'Failed: {type(e).__name__}: {e}')
            log('Hybrid failed: ' + traceback.format_exc(limit=4))
        if hyb_maps is None:
            log(f'Hybrid: {hyb["skipped"]}')
            T.notes.append(f'Hybrid model: {hyb["skipped"]}')
    finish('hybrid', t0)

    # ---------------------------------------------------------------- results and outputs
    t0 = time.time(); stage('outputs')(0, 'Writing outputs')
    res = dict(module='sourcetrap', name=name, run_id=run_id, params=params, epsg=epsg,
               grid=T.grid.to_json(), sources=T.sources, notes=T.notes, prior=dict(source=T.prior_source, gamma=gamma, why=gamma_why,
                                                                                    known_pct=float(100 * T.prior_known.mean())),
               layers=[_layer_summary(R) for R in LR], validation=ev, n_occurrence_cells=int(len(occ)),
               zones=zones, paths=paths, followup=sites, placer_check=placer_check, dispersion_layer=dlayer,
               iteration=iteration, hybrid=hyb, area=dict(grid_km2=T.n * T.cell ** 2 / 1e6, constrained_km2=float(constrained.sum()) * T.cell ** 2 / 1e6,
                                              constrained_pct=float(100 * constrained[T.domain].mean())))
    maps = dict(source_likelihood=SL, source_probability=np.where(constrained, P, np.nan), prior=prior,
                placer_potential=np.where(vmask, potential, np.nan), trap_efficiency=np.where(vmask, trap, np.nan),
                placer_supply=np.where(T.domain, supply, np.nan), zones=zl.astype(float))
    if disp is not None:
        maps['dispersion'] = np.where(T.stream, disp, np.nan)
    if hyb_maps:
        maps.update(hyb_maps)
    for i, R in enumerate(LR, 1):
        maps[f'L{i}_concentration'] = R['cell_c']; maps[f'L{i}_p_above'] = R['cell_pex']
        maps[f'L{i}_p95'] = R['cell_p95']; maps[f'L{i}_resolution'] = R['cell_res']; maps[f'L{i}_recovery'] = R['cell_rec']

    # ---------------------------------------------------------------- Boolean aggregator (hard-rock x tracing)
    t1 = time.time(); stage('aggregate')(0, 'Boolean aggregator')
    from . import aggregator
    from ..engine.optimizers import Cancelled
    try:
        agg_maps, agg = aggregator.run(T, maps, layers, pdir, epsg, params, occ, hyb, log, cancel)
    except Cancelled:
        raise
    except Exception as e:                         # never takes the tracing results down with it
        import traceback
        agg_maps, agg = None, dict(skipped=f'Failed: {type(e).__name__}: {e}')
        log('Aggregator failed: ' + traceback.format_exc(limit=4))
    if agg_maps is None:
        log(f'Aggregator: {agg["skipped"]}')
    else:
        maps.update(agg_maps)
    res['aggregator'] = agg
    finish('aggregate', t1)
    from . import outputs
    out = outputs.write_all(rdir, T, LR, maps, res, path_geoms, log, lambda f, msg=None: stage('outputs')(f, msg))
    res['outputs'] = out
    times['outputs'] = round(time.time() - t0, 1)
    res['stage_times'] = times; res['minutes'] = round((time.time() - t_all) / 60, 2)
    (work / 'results.json').write_text(json.dumps(res, indent=1, default=_json), encoding='utf-8')
    progress('outputs', 1.0)
    return res


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _layer_summary(R):
    S, U = R['S'], R['U']
    d = dict(name=S['name'], data_type=S['data_type'], transport=S['spec']['transport'], particulate=S['spec']['particulate'],
             report=S['report'], n=len(S['obs']), units=len(U['cells']), block_m=U.get('block_m'),
             fold_desc=R['fold_desc'], variants=R['variants'], chosen=R['chosen'], chosen_label=R['C']['label'],
             lam=R['C']['lam'], lambda_curve=R['C']['curve'], cv=R['cv'], idw=R['idw'], median=R['median'], sigma=R['sigma'],
             threshold=R['threshold'], threshold_source=R['threshold_source'],
             units_above=int((R['pex'] >= .5).sum()), recovery=R['recovery'],
             resolution_median=float(np.median(R['res'][R['seen']])) if R['res'] is not None and R['seen'].any() else None,
             units_seen=int(R['seen'].sum()),
             truncated_units=int(U['truncated'].sum()), geo_median=R['m'],
             obs_range=[float(S['obs'].min()), float(np.median(S['obs'])), float(S['obs'].max())])
    if 'hawkes' in R:
        h = R['hawkes']; d['hawkes'] = dict(spearman=h['spearman'], top10_overlap=h['top10_overlap'], background=h['background'])
    d['beats_idw'] = bool(R['cv']['rmse_log10'] < R['idw']['rmse_log10'])
    d['beats_median'] = bool(R['cv']['rmse_log10'] < R['median']['rmse_log10'])
    return d


def _previous(rdir, run_id, Ss, zones):
    runs = sorted(p for p in rdir.parent.glob('*/work/results.json') if p.parent.parent != rdir)
    if not runs:
        return None
    try:
        prev = json.loads(runs[-1].read_text(encoding='utf-8'))
    except Exception:
        return None
    pz = prev.get('zones') or []
    return dict(previous_run=prev.get('run_id'), samples_before=sum(l['n'] for l in prev.get('layers', [])),
                samples_now=int(sum(len(S['obs']) for S in Ss)), zones_before=len(pz), zones_now=len(zones),
                zone_area_before_ha=round(sum(z['AREA_HA'] for z in pz), 2), zone_area_now_ha=round(sum(z['AREA_HA'] for z in zones), 2),
                top_zone_before=pz[0] if pz else None, top_zone_now=zones[0] if zones else None)
