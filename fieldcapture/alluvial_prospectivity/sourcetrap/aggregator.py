"""Boolean aggregator: hard-rock prospectivity x source-pathway-trap source confidence -> one decision map.

WHY
  The hard-rock model says where the ground looks like ground that hosts known gold (structures, rocks, contacts,
  terrain, learnt from the known occurrences). The tracing says where the gold in the samples most probably came
  from (sinks traced back to sources). The two are different lines of evidence. Ground where BOTH are medium-high is
  the best-supported ground for follow-up and ground truthing; ground where only one is high says which evidence is
  missing.

INPUTS
  H   the hard-rock prospectivity percentile (the "Hard-rock result" layer: prospectivity.tif of a hard-rock run,
      resampled to this grid; cells the hard-rock model did not assess -- its low-terrain exclusion -- are left out);
  S   the tracing source confidence: the hybrid score (weights of evidence + belief functions + plausibility +
      unmixing, tuned on held-out samples). When the plausibility prior IS the hard-rock map, S is the hybrid without
      the prior (so the hard-rock map is not counted twice). If the hybrid did not run, the source likelihood;
  D   the known occurrences (points or zones of the tracing project; for a project sent from a hard-rock run, its
      label layer, e.g. Label = Au). Where an occurrence was also a hard-rock training cell, its hard-rock value is the
      OUT-OF-FOLD percentile of that run (training_cells.shp), not the fitted map, so the overlay is not scored on
      points the hard-rock model was trained on;
  lithological contacts (from the geology): distance to the nearest contact and the number of different contact
      types (unit pairs) within the halo buffer.

MECHANISM AND FORMULAS
  1  Common ground and percentiles. Both maps are re-ranked to percentiles (0-1) over the cells both assess.
  2  Boolean overlay. With medium limits (h_m, s_m) and high limits (h_h, s_h):
        5 Concordant high          H >= h_h and S >= s_h
        4 Concordant medium-high   H >= h_m and S >= s_m (not 5)
        3 Hard-rock only           H >= h_m, S <  s_m
        2 Tracing only             S >= s_m, H <  h_m
        1 Neither                  both below their medium limit
  3  Overlay optimisation (agg_thresholds = optimise, at least 3 occurrences). Every pair (h_m, s_m) on a
     5-percentile grid from agg_min_pct to 95 is scored against the occurrences D for the concordant pattern
     A = {H >= h_m and S >= s_m}:
        Youden index J = %D inside A - %area inside A        (how many occurrences the zone captures for its area)
        W+ = ln[ P(A | D) / P(A | not D) ],  W- = ln[ P(not A | D) / P(not A | not D) ],  C = W+ - W-,
        s(C) = sqrt(1/n(A,D) + 1/n(not A,D) + 1/n(A,not D) + 1/n(not A,not D)),   Cs = C / s(C)
     (counts in cells, 0.5 added to every count of the contrast). The medium limit is the pair with the largest J
     (the broad zone that holds most occurrences for its area); the high limit is the pair at or above it with the
     largest Cs that still holds at least 2 occurrences (the most efficient core). Held-out check: the occurrences
     are grouped in square spatial tiles; each group is left out, the medium limit is searched again on the rest, and
     the left-out occurrences are scored (inside the concordant zone or not) -- the held-out capture is compared with
     the area share of the zone.
  4  Contact-proximity haloes. For every candidate buffer b (agg_halo_buffers), the pattern {distance to a
     lithological contact <= b} gets its own Cs against the occurrences; the buffer with the largest Cs (C > 0) is
     the halo width (else agg_halo_default_m, flagged "not tested" or "not supported"). Contact multiplicity = number
     of distinct contact types (unit pairs) within b: 2 or more marks contact junctions / closely spaced contacts.
     Inferred primary halo = concordant cells (class 4-5) within b of a contact; a "junction halo" has
     multiplicity >= 2.
  5  Confidence (weights of evidence + evidential belief). Two joint evidential layers:
        (hard-rock band x tracing band), bands <50, 50-75, 75-90, 90-95, >=95% (25 classes): the two maps agree near
        good ground, so as separate layers their weights would count the same signal twice; a joint class does not;
        (distance to contacts band x contact multiplicity 0 / 1 / 2+) (the contact-proximity evidence).
     Weights of evidence: W_k = ln[ P(k|D) / P(k|not D) ]; posterior logit = logit(D/N) + sum of W. Counts are in
     cells, with one pseudo-deposit spread over the classes by area (P(k|D) = (d_k + a_k/N) / (D + 1)), so a class
     with no occurrence gets a weight shrunk towards 0 from below, never an inflated positive one. Evidential belief functions (Carranza and Hale 2003): Bel_k = W_kD / sum W_jD,
     Dis_k = W_k~D / sum W_j~D, Unc = 1 - Bel - Dis, Pls = Bel + Unc, combined over the layers with Dempster's rule.
     Confidence = the mean of the percentile of the posterior and the percentile of Bel (0-1). Held-out: the
     weights are refitted without each spatial group and the left-out occurrences are scored with them.
     With fewer than 3 occurrences no weights can be learnt: confidence = sqrt(H x S) (a fuzzy AND), raised by up to
     15% inside the halo buffer, and the classes use the fixed limits.
  6  Quantisation. (a) Concentration-area (C-A) fractal model (Cheng et al. 1994): log(area with confidence >= v)
     against log(v) is fitted with three straight segments; the two breaks split the confidence into low / moderate
     / high populations. (b) Prediction-area (P-A) plot (Yousefi and Carranza 2015): % of occurrences predicted
     against % of area as the confidence limit falls; the intersection gives the limit where both are equal,
     normalised density Nd = %occ / %area and weight ln(Nd). (c) Per lithology: area, occurrences, concordant share
     and mean confidence.

READING IT
  Concordant high / medium-high: both lines of evidence agree -- the first places to ground-truth. A halo (and
  especially a junction halo) narrows that to the ground next to lithological contacts, where a primary halo is
  most likely if the occurrences say contacts matter. Hard-rock only: the geology looks right but no sample traces
  gold to it (sample it). Tracing only: the gold points there but the hard-rock model does not see the setting
  (check the geology). Confidence is a relative ranking, not a probability of a deposit; it is as good as the
  occurrences that weight it (their number and spatial spread are in the report).
"""
from __future__ import annotations

import numpy as np

CLASSES = [(5, 'Concordant high'), (4, 'Concordant medium-high'), (3, 'Hard-rock only'), (2, 'Tracing only'),
           (1, 'Neither')]
CLASS_NAME = dict(CLASSES)
CLASS_COLOURS = {5: '#7f0000', 4: '#e34a33', 3: '#6a51a3', 2: '#2b8cbe', 1: '#e0e0e0'}
PCT_BANDS = [0.5, 0.75, 0.9, 0.95]
PCT_LABELS = ['< 50%', '50-75%', '75-90%', '90-95%', '>= 95%']
EPS = 0.5


def _rank(v, valid):
    """Percentile (0-1) of every valid cell; ties share their mean rank."""
    from scipy.stats import rankdata
    out = np.full(v.shape, np.nan)
    if valid.any():
        out[valid] = (rankdata(v[valid]) - 0.5) / valid.sum()
    return out


def _contrast(N_A, N, d_in, D):
    """Studentised WofE contrast of a binary pattern: inA cells of N, d_in of D deposits inside."""
    a, b = d_in + EPS, (D - d_in) + EPS
    c, d = (N_A - d_in) + EPS, (N - N_A - (D - d_in)) + EPS
    wp = np.log((a / (a + b)) / (c / (c + d)))
    wm = np.log((b / (a + b)) / (d / (c + d)))
    C = wp - wm
    s = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return C, C / s, wp, wm


def _tiles(cells, W, cell, k=5):
    """Square spatial tiles over the occurrences: about 4k tiles, folded into k groups (as the hybrid's folds)."""
    if len(cells) < 2 * k:
        return np.arange(len(cells)), len(cells)
    r, c = cells // W, cells % W
    nt = int(np.ceil(np.sqrt(4 * k)))
    rr = np.floor((r - r.min()) / max(np.ptp(r) + 1, 1) * nt).astype(int)
    cc = np.floor((c - c.min()) / max(np.ptp(c) + 1, 1) * nt).astype(int)
    t = rr * nt + cc
    u, inv = np.unique(t, return_inverse=True)
    rng = np.random.default_rng(0)
    g = rng.permutation(len(u)) % k
    return g[inv], k


def area_table(Hp, Sp, grid_pcts):
    """Cells with H >= h and S >= s for every pair of limits (2-D cumulative histogram), computed once."""
    hs = np.asarray(grid_pcts, float) / 100.0
    K = len(hs)
    hb = np.searchsorted(hs, Hp, side='right'); sb = np.searchsorted(hs, Sp, side='right')
    hist = np.bincount(hb * (K + 1) + sb, minlength=(K + 1) ** 2).reshape(K + 1, K + 1).astype(float)
    cum = hist[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]   # cum[i, j] = cells with hb >= i and sb >= j
    return dict(hs=hs, cum=cum, N=len(Hp))


def search_limits(tab, occH, occS):
    """Pairs (h, s) of percentile limits scored by the studentised contrast of {H >= h & S >= s}."""
    hs, cum, N = tab['hs'], tab['cum'], tab['N']
    D = len(occH)
    ohb = np.searchsorted(hs, occH, side='right'); osb = np.searchsorted(hs, occS, side='right')
    rows = []
    for i, h in enumerate(hs):
        for j, s in enumerate(hs):
            NA = cum[i + 1, j + 1]
            dA = int(((ohb >= i + 1) & (osb >= j + 1)).sum())
            C, Cs, wp, wm = _contrast(NA, N, dA, D)
            rows.append(dict(h=round(h * 100, 1), s=round(s * 100, 1), area_pct=100 * NA / N, occ_in=dA,
                             occ_pct=100 * dA / max(D, 1), C=float(C), Cs=float(Cs), w_plus=float(wp), w_minus=float(wm)))
    return rows


def _pick(rows, min_occ=1, above=None, how='J'):
    """J: the largest Youden index %occurrences - %area (the zone that captures most occurrences for its area);
    Cs: the largest studentised contrast (the most efficient core)."""
    ok = [r for r in rows if r['occ_in'] >= min_occ and r['C'] > 0
          and (above is None or (r['h'] >= above['h'] and r['s'] >= above['s'] and (r['h'], r['s']) != (above['h'], above['s'])))]
    if not ok:
        return None
    if how == 'J':
        return max(ok, key=lambda r: (round(r['occ_pct'] - r['area_pct'], 6), -r['area_pct']))
    return max(ok, key=lambda r: (r['Cs'], -r['area_pct']))


def _ebf_layer(codes_occ, area_k, D, a=1.0):
    """Per class k of one layer (cells area_k, occurrences d_k): W, Bel, Dis, Unc (Carranza and Hale 2003).
    The pseudo-counts follow the class areas (a deposits spread like the ground): a class with no occurrence gets a
    negative weight shrunk towards 0, never a positive one, however small the class."""
    K = len(area_k)
    d = np.bincount(codes_occ, minlength=K).astype(float)[:K]
    N = area_k.sum()
    share = area_k / max(N, 1e-12)
    pD = (d + a * share) / (D + a)
    pN = (np.maximum(area_k - d, 0) + a * share) / (N - D + a)
    W = np.where(area_k > 0, np.log(np.maximum(pD, 1e-300) / np.maximum(pN, 1e-300)), 0.0)
    WD = np.where(area_k > 0, pD / np.maximum(pN, 1e-300), 0.0)
    WnD = np.where(area_k > 0, (1 - pD) / np.maximum(1 - pN, 1e-12), 0.0)
    Bel = WD / WD.sum(); Dis = WnD / WnD.sum()
    f = 1.0 / np.maximum(Bel + Dis, 1.0)               # keep Bel + Dis <= 1
    Bel, Dis = Bel * f, Dis * f
    return dict(W=W, Bel=Bel, Dis=Dis, Unc=1 - Bel - Dis, d=d, area=area_k)


def _dempster(B1, D1, U1, B2, D2, U2):
    beta = np.maximum(1 - B1 * D2 - D1 * B2, 1e-12)
    return (B1 * B2 + B1 * U2 + B2 * U1) / beta, (D1 * D2 + D1 * U2 + D2 * U1) / beta, U1 * U2 / beta


def fit_confidence(codes, combo_inv, combo_area, occ_combo, layers_k, D_total=None):
    """WofE posterior and Dempster-combined Bel/Dis/Unc for every class combination, from the occurrences in
    occ_combo (combination index of each training occurrence)."""
    nL = codes.shape[1]
    D = len(occ_combo) if D_total is None else D_total
    N = combo_area.sum()
    tabs = []
    for L in range(nL):
        K = layers_k[L]
        area_k = np.bincount(codes[:, L], weights=combo_area, minlength=K)[:K]
        tabs.append(_ebf_layer(codes[occ_combo, L], area_k, D))
    prior = (D + EPS) / (N + 2 * EPS)
    logit = np.log(prior / (1 - prior)) + sum(t['W'][codes[:, L]] for L, t in enumerate(tabs))
    post = 1 / (1 + np.exp(-logit))
    B, Dd, U = tabs[0]['Bel'][codes[:, 0]], tabs[0]['Dis'][codes[:, 0]], tabs[0]['Unc'][codes[:, 0]]
    for L in range(1, nL):
        t = tabs[L]
        B, Dd, U = _dempster(B, Dd, U, t['Bel'][codes[:, L]], t['Dis'][codes[:, L]], t['Unc'][codes[:, L]])
    ci = float((post * combo_area).sum() / max(D, 1))       # predicted / observed deposits (conditional independence)
    return dict(post=post, Bel=B, Dis=Dd, Unc=U, tabs=tabs, ci_ratio=ci)


def calibrate(post, area, occ_combo):
    """Probability that a cell holds a known occurrence, from the WofE posterior by logistic (Platt) calibration on
    the occurrences: P = 1 / (1 + exp(-(a + b logit(post)))), a and b by binomial maximum likelihood over the
    combination classes (area cells, d occurrence cells each), b >= 0. The intercept makes the expected number of
    occurrences equal the observed number, which corrects the over-prediction of WofE when the evidence layers overlap
    (conditional dependence); b < 1 shrinks over-confident weights. Returns (P per combination, a, b)."""
    from scipy.optimize import minimize
    d = np.bincount(occ_combo, minlength=len(post)).astype(float)[:len(post)]
    pc = np.clip(post, 1e-12, 1 - 1e-12)
    x = np.log(pc / (1 - pc))
    xm = float((x * area).sum() / area.sum())
    xc = x - xm

    def nll(t):
        z = t[0] + t[1] * xc
        return float(-(d * z - area * np.logaddexp(0, z)).sum())

    def grad(t):
        z = t[0] + t[1] * xc; r = d - area / (1 + np.exp(-z))
        return np.array([-r.sum(), -(r * xc).sum()])
    D, N = d.sum(), area.sum()
    a0 = np.log(max(D, .5) / max(N - D, 1))
    o = minimize(nll, np.array([a0, 1.0]), jac=grad, method='L-BFGS-B', bounds=[(None, None), (0.0, 10.0)])
    a, b = float(o.x[0]), float(o.x[1])
    P = 1 / (1 + np.exp(-(a + b * xc)))
    return P, a - b * xm, b


def reliability(P, area, d, cell_km2):
    """Calibration table: ground ranked by probability, bands by share of the area; expected (sum of P) against
    observed occurrence cells in each band."""
    o = np.argsort(-P, kind='mergesort'); cs = np.cumsum(area[o]) / area.sum()
    start = np.concatenate([[0.0], cs[:-1]])
    rows, lo = [], 0.0
    for hi, lab in ((.01, 'top 1%'), (.05, '1-5%'), (.10, '5-10%'), (.25, '10-25%'), (.50, '25-50%'), (1.0, '50-100%')):
        sel = o[(start >= lo - 1e-12) & (start < hi - 1e-12)]      # a class goes to the band where it starts
        lo = hi
        if not len(sel):
            continue
        ar = area[sel]
        rows.append(dict(band=lab, area_km2=round(float(ar.sum()) * cell_km2, 3),
                         p_min=float(P[sel].min()), p_max=float(P[sel].max()),
                         expected=round(float((P[sel] * ar).sum()), 2), observed=int(d[sel].sum())))
    return rows


def _wpct(v, area):
    """Area-weighted percentile of every combination value."""
    o = np.argsort(v, kind='mergesort')
    cs = np.cumsum(area[o])
    p = np.empty(len(v)); p[o] = (cs - area[o] / 2) / cs[-1]
    # equal values share the mean
    u, inv = np.unique(v, return_inverse=True)
    m = np.bincount(inv, weights=p * area) / np.bincount(inv, weights=area)
    return m[inv]


def ca_fractal(values, area_per_cell):
    """Concentration-area model: three straight segments in log(area >= v) vs log(v); returns the two breaks."""
    v = values[np.isfinite(values) & (values > 0)]
    if len(v) < 50:
        return None
    u = np.unique(v)
    qs = np.unique(np.quantile(v, np.linspace(0.0, 0.995, 60))) if len(u) > 60 else u[:-1]
    if len(qs) < 12:
        return None
    A = np.array([(v >= q).sum() * area_per_cell for q in qs])
    x, y = np.log10(qs), np.log10(A)
    best = None
    n = len(x)
    for i in range(3, n - 6):
        for j in range(i + 3, n - 3):
            sse = 0.0; fits = []
            for a, b in ((0, i), (i, j), (j, n)):
                X = np.column_stack([x[a:b], np.ones(b - a)])
                coef, res, *_ = np.linalg.lstsq(X, y[a:b], rcond=None)
                sse += float(((X @ coef - y[a:b]) ** 2).sum()); fits.append(coef.tolist())
            if best is None or sse < best[0]:
                best = (sse, i, j, fits)
    sse, i, j, fits = best
    return dict(breaks=[float(qs[i]), float(qs[j])], x=x.tolist(), y=y.tolist(), fits=fits, sse=sse,
                segments=[(0, i), (i, j), (j, n)])


def pa_curve(score, occ_score):
    """Prediction-area: for limits t, % occurrences with score >= t and % area with score >= t."""
    ts = np.linspace(0, 1, 101)
    s = np.sort(score)
    area = 100 * (1 - np.searchsorted(s, ts, side='left') / len(s))
    occ = np.array([100 * np.mean(occ_score >= t) for t in ts]) if len(occ_score) else np.full(len(ts), np.nan)
    k = int(np.nanargmin(np.abs(occ - (100 - area)))) if len(occ_score) else None
    out = dict(t=ts.tolist(), area=area.tolist(), occ=occ.tolist())
    if k is not None:
        nd = occ[k] / max(area[k], 1e-9)
        out.update(cross=dict(t=float(ts[k]), occ_pct=float(occ[k]), area_pct=float(area[k]), Nd=float(nd),
                              weight=float(np.log(nd)) if nd > 0 else None))
    return out


def _contact_types(T, b_max):
    """Distance to each contact type (unit pair), for the multiplicity count; capped to the 24 longest types."""
    from scipy import ndimage
    g = T.geo
    lines = sorted(g.get('contact_lines') or [], key=lambda c: -c['geometry'].length)[:24]
    out = []
    for c in lines:
        m = T.grid.rasterize([(c['geometry'], 1)], fill=0, all_touched=True, dtype='uint8').astype(bool)
        if not m.any():
            continue
        d = ndimage.distance_transform_edt(~m) * T.cell
        out.append((c['contact'], np.minimum(d, b_max * 1.01).ravel().astype(np.float32)))
    return out


def run(T, maps, layers, pdir, epsg, params, occ, hyb, log=print, cancel=lambda: False):
    """Returns (maps, summary) or (None, dict(skipped=...))."""
    from pathlib import Path
    hr = [l for l in layers if l['role'] == 'input' and l['slot'] == 'hr_result']
    if not params.get('aggregator', True):
        return None, dict(skipped='Off (parameter).')
    if not hr:
        return None, dict(skipped='No hard-rock result layer: send a finished hard-rock run to this project '
                                  '("Send to Source-Pathway-Trap" on its run page) or upload its prospectivity.tif.')
    hl = hr[0]
    n, W = T.n, T.W
    Hraw = T.grid.resample(Path(pdir) / hl['path'], 'average').ravel()
    # the tracing source confidence (without the prior when the prior is the hard-rock map)
    prior_is_hr = any(l['role'] == 'input' and l['slot'] == 'prior' and str(l.get('imported_from', '')).startswith('hardrock:')
                      for l in layers)
    if 'hybrid_score' in maps:
        if not prior_is_hr and 'prior' in maps and np.isfinite(Hraw).sum() > 100:
            from scipy.stats import spearmanr
            ok = np.isfinite(Hraw) & np.isfinite(np.asarray(maps['prior'], float))
            if ok.sum() > 100:
                rho = spearmanr(Hraw[ok][::max(1, ok.sum() // 50000)], np.asarray(maps['prior'], float)[ok][::max(1, ok.sum() // 50000)])[0]
                prior_is_hr = bool(rho > 0.95)
        key = 'hybrid_score_noprior' if prior_is_hr and 'hybrid_score_noprior' in maps else 'hybrid_score'
        S_src = 'hybrid score' + (' without the plausibility prior (the prior is the hard-rock map)' if key.endswith('noprior') else '')
    else:
        key = 'source_likelihood'; S_src = 'source likelihood (the hybrid did not run)'
    Sraw = np.asarray(maps[key], float).ravel()
    valid = np.isfinite(Hraw) & np.isfinite(Sraw) & T.domain
    if valid.sum() < 100:
        return None, dict(skipped=f'The hard-rock map and the tracing result share only {int(valid.sum())} cells: '
                                  'check that the hard-rock result covers this project area (same CRS).')
    Hp, Sp = _rank(Hraw, valid), _rank(Sraw, valid)
    vi = np.flatnonzero(valid)
    log(f'Aggregator: hard-rock map ({hl["name"]}) and tracing {S_src} share {len(vi):,} cells '
        f'({len(vi) * T.cell ** 2 / 1e6:.1f} km2).')

    # ------------------------------------------------ occurrences and the hard-rock out-of-fold values
    oc = np.asarray(occ, np.int64)
    oc = oc[valid[oc]] if len(oc) else oc
    occH = Hp[oc].copy(); occS = Sp[oc].copy()
    oof_used = 0
    tc = Path(pdir) / Path(hl['path']).parent / 'training_cells.shp'
    if len(oc) and tc.exists():
        try:
            import geopandas as gpd
            g = gpd.read_file(tc)
            g = g[(g['KIND'] == 'positive') & g['OOF_PCT'].notna()].to_crs(epsg)
            if len(g):
                r, c = T.grid.rowcol(g.geometry.x.values, g.geometry.y.values)
                ok = (r >= 0) & (r < T.H) & (c >= 0) & (c < W)
                cell_oof = {}
                for cc, v in zip(r[ok] * W + c[ok], g['OOF_PCT'].values[ok]):
                    cell_oof[int(cc)] = min(cell_oof.get(int(cc), 1.0), float(v))
                Hs_sorted = np.sort(Hraw[valid])
                for i, cc in enumerate(oc):
                    nb = [cc + dr * W + dc for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
                    vals = [cell_oof[x] for x in nb if x in cell_oof]
                    if vals:                     # the out-of-fold percentile, put on this map's percentile scale
                        occH[i] = np.searchsorted(Hs_sorted, min(vals)) / len(Hs_sorted); oof_used += 1
        except Exception as e:  # noqa: BLE001
            log(f'Aggregator: could not read the hard-rock training cells ({type(e).__name__}: {e}); fitted values used.')
    D = len(oc)
    learn = D >= 3
    log(f'Aggregator: {D} known-occurrence cells in the common ground'
        + (f'; {oof_used} use the hard-rock out-of-fold percentile (they trained the hard-rock model)' if oof_used else '') + '.')

    # ------------------------------------------------ overlay limits
    lo = float(params.get('agg_min_pct', 50))
    grid_pcts = [p for p in np.arange(5, 100, 5) if p >= lo] or [50]
    mode = params.get('agg_thresholds', 'optimise')
    search = None; heldout = None
    med = dict(h=float(params.get('agg_medium_pct', 75)), s=float(params.get('agg_medium_pct', 75)))
    high = dict(h=float(params.get('agg_high_pct', 90)), s=float(params.get('agg_high_pct', 90)))
    how = 'fixed limits (parameters)'
    if mode == 'optimise' and learn:
        tab = area_table(Hp[vi], Sp[vi], grid_pcts)
        rows = search_limits(tab, occH, occS)
        m = _pick(rows, 1)
        if m is not None:
            med = dict(h=m['h'], s=m['s'])
            hrow = _pick(rows, min(2, D), above=m, how='Cs')
            if hrow is not None:
                high = dict(h=hrow['h'], s=hrow['s'])
            else:
                high = dict(h=min(99.0, med['h'] + (100 - med['h']) / 2), s=min(99.0, med['s'] + (100 - med['s']) / 2))
            how = ('optimised: medium = largest Youden index (%occurrences - %area) of the concordant zone, high = largest '
                   'studentised contrast above it')
            search = rows
            # held-out: limits searched without each spatial group of occurrences
            grp, K = _tiles(oc, W, T.cell)
            hits = np.zeros(D, bool); area_f = []
            folds = []
            for k in range(K):
                te = grp == k
                if not te.any() or te.all():
                    continue
                r2 = search_limits(tab, occH[~te], occS[~te])
                mk = _pick(r2, 1)
                if mk is None:
                    continue
                inside = (occH[te] >= mk['h'] / 100) & (occS[te] >= mk['s'] / 100)
                hits[te] = inside
                area_f.append(mk['area_pct'])
                folds.append(dict(fold=k + 1, h=mk['h'], s=mk['s'], area_pct=round(mk['area_pct'], 2),
                                  held_out=int(te.sum()), inside=int(inside.sum())))
            if folds:
                n_te = sum(f['held_out'] for f in folds)
                cap = 100 * sum(f['inside'] for f in folds) / max(n_te, 1)
                ar = float(np.mean(area_f))
                heldout = dict(folds=folds, capture_pct=round(cap, 1), area_pct=round(ar, 2), n=n_te,
                               ratio=round(cap / max(ar, 1e-9), 2),
                               groups='leave-one-out' if K == D else f'{K} spatial groups of square tiles')
        else:
            how = 'fixed limits (no limit pair puts an occurrence in a positive-contrast zone)'
    elif mode == 'optimise':
        how = f'fixed limits (only {D} occurrence cell(s): at least 3 are needed to optimise)'
    H_ = np.where(valid, Hp, np.nan); S_ = np.where(valid, Sp, np.nan)
    cls = np.zeros(n, np.uint8)
    hm, sm, hh, sh = med['h'] / 100, med['s'] / 100, high['h'] / 100, high['s'] / 100
    v = valid
    cls[v] = 1
    cls[v & (H_ >= hm) & (S_ < sm)] = 3
    cls[v & (S_ >= sm) & (H_ < hm)] = 2
    cls[v & (H_ >= hm) & (S_ >= sm)] = 4
    cls[v & (H_ >= hh) & (S_ >= sh)] = 5
    area = {CLASS_NAME[c]: round(float((cls == c).sum()) * T.cell ** 2 / 1e6, 3) for c, _ in CLASSES}
    oc_cls = np.ones(D, np.uint8)
    oc_cls[(occH >= hm) & (occS < sm)] = 3
    oc_cls[(occS >= sm) & (occH < hm)] = 2
    oc_cls[(occH >= hm) & (occS >= sm)] = 4
    oc_cls[(occH >= hh) & (occS >= sh)] = 5
    occ_cls = {CLASS_NAME[c]: int((oc_cls == c).sum()) for c, _ in CLASSES}
    conc = (occH >= hm) & (occS >= sm)
    log(f'Aggregator: limits {how}: medium H >= {med["h"]:.0f}% and S >= {med["s"]:.0f}%, high H >= {high["h"]:.0f}% and '
        f'S >= {high["s"]:.0f}%; concordant ground {area["Concordant high"] + area["Concordant medium-high"]:.2f} km2'
        + (f' holding {int(conc.sum())} of {D} occurrences' if D else '') + '.')

    # ------------------------------------------------ contact-proximity haloes
    g = getattr(T, 'geo', None) or {}
    dc = g.get('dist_contact')
    bufs = sorted({float(x) for x in str(params.get('agg_halo_buffers', '50,100,150,250,400,600,1000')).replace(';', ',').split(',')
                   if x.strip()})
    halo = dict(buffers=[], width=None, status='no lithological contacts (no geology layer, or one unit)')
    mult = np.zeros(n, np.int16)
    if dc is not None and bufs:
        dcv = dc[vi]
        for b in bufs:
            inA = dcv <= b
            NA = int(inA.sum()); dA = int((dc[oc] <= b).sum()) if D else 0
            C, Cs, wp, wm = _contrast(NA, len(vi), dA, max(D, 0))
            halo['buffers'].append(dict(buffer_m=b, area_pct=round(100 * NA / len(vi), 2), occ_in=dA,
                                        occ_pct=round(100 * dA / max(D, 1), 1), C=round(float(C), 3), Cs=round(float(Cs), 2)))
        sup = [r for r in halo['buffers'] if r['C'] > 0 and r['occ_in'] >= 1] if learn else []
        if sup:
            best = max(sup, key=lambda r: r['Cs'])
            halo['width'] = best['buffer_m']
            halo['status'] = ('supported (studentised contrast {:.1f} >= 2)'.format(best['Cs']) if best['Cs'] >= 2
                              else 'weakly supported (studentised contrast {:.1f} < 2)'.format(best['Cs']))
        else:
            halo['width'] = float(params.get('agg_halo_default_m', 250))
            halo['status'] = ('not tested (fewer than 3 occurrences): default width' if not learn
                              else 'not supported by the occurrences (no buffer has a positive contrast): default width, shown for reference')
        bw = halo['width']
        types = _contact_types(T, bw)
        for name_, d in types:
            mult += (d <= bw).astype(np.int16)
        halo['types'] = len(types)
        in_b = (dc <= bw) & valid
        hz = np.zeros(n, np.uint8)
        hz[in_b & (cls >= 4)] = 1
        hz[in_b & (cls >= 4) & (mult >= 2)] = 2
        halo.update(halo_km2=round(float((hz > 0).sum()) * T.cell ** 2 / 1e6, 3),
                    junction_km2=round(float((hz == 2).sum()) * T.cell ** 2 / 1e6, 3),
                    occ_in_halo=int(((hz[oc] > 0)).sum()) if D else 0)
        log(f'Aggregator: contact-proximity halo width {bw:g} m ({halo["status"]}); inferred primary halo '
            f'{halo["halo_km2"]:.2f} km2 ({halo["junction_km2"]:.2f} km2 at contact junctions).')
    else:
        hz = np.zeros(n, np.uint8)

    # ------------------------------------------------ confidence: WofE + evidential belief on class combinations
    # joint layers: the two maps agree near good ground, so as separate layers their weights would count the same
    # signal twice (conditional dependence); one joint class per (hard-rock band, tracing band) avoids that, and the
    # same for (contact-distance band, contact multiplicity)
    hb_, sb_ = np.digitize(H_[vi], PCT_BANDS), np.digitize(S_[vi], PCT_BANDS)
    layers_def = [('Hard-rock x tracing percentile bands', hb_ * len(PCT_LABELS) + sb_,
                   [f'H {a} / S {b}' for a in PCT_LABELS for b in PCT_LABELS])]
    if dc is not None and bufs:
        edges = bufs
        lab = [f'<= {edges[0]:g} m'] + [f'{a:g}-{b:g} m' for a, b in zip(edges[:-1], edges[1:])] + [f'> {edges[-1]:g} m']
        mm = np.minimum(mult[vi], 2)
        mlab = ['no contact type', '1 contact type', '2+ types (junction)']
        layers_def.append(('Contact distance x contact multiplicity (halo buffer)',
                           np.digitize(dc[vi], edges, right=True) * 3 + mm, [f'{a}; {b}' for a in lab for b in mlab]))
    codes_full = np.column_stack([c for _, c, _ in layers_def]).astype(np.int64)
    Ks = [len(l) for _, _, l in layers_def]
    mix = np.zeros(len(vi), np.int64)
    for L, K in enumerate(Ks):
        mix = mix * K + codes_full[:, L]
    u, inv, area_c = np.unique(mix, return_inverse=True, return_counts=True)
    first = np.zeros(len(u), np.int64); first[inv[::-1]] = np.arange(len(vi))[::-1]
    codes = codes_full[first]
    pos_of = -np.ones(n, np.int64); pos_of[vi] = np.arange(len(vi))
    occ_combo = inv[pos_of[oc]] if D else np.array([], np.int64)
    ev_rows = []; conf_held = None; cv_note = None
    if learn:
        F = fit_confidence(codes, inv, area_c.astype(float), occ_combo, Ks)
        rp = _wpct(F['post'], area_c.astype(float)); rb = _wpct(F['Bel'], area_c.astype(float))
        conf_c = (rp + rb) / 2
        Pc, ca_, cb_ = calibrate(F['post'], area_c.astype(float), occ_combo)
        d_c = np.bincount(occ_combo, minlength=len(area_c)).astype(float)
        prob_info = dict(method='logistic (Platt) calibration of the WofE posterior on the occurrence cells',
                         a=round(ca_, 4), b=round(cb_, 4), base_rate=D / float(len(vi)), cell_km2=T.cell ** 2 / 1e6,
                         expected=round(float((Pc * area_c).sum()), 2), observed=int(D),
                         p_max=float(Pc.max()), p_median=float(np.median(Pc[inv])),
                         reliability=reliability(Pc, area_c.astype(float), d_c, T.cell ** 2 / 1e6))
        held_lift = np.full(D, np.nan)
        for L, (nm, _, labs) in enumerate(layers_def):
            t = F['tabs'][L]
            for k, lb in enumerate(labs):
                if t['area'][k] <= 0:
                    continue
                ev_rows.append(dict(layer=nm, cls=lb, area_km2=round(float(t['area'][k]) * T.cell ** 2 / 1e6, 3),
                                    occurrences=int(t['d'][k]), W=round(float(t['W'][k]), 3), Bel=round(float(t['Bel'][k]), 4),
                                    Dis=round(float(t['Dis'][k]), 4), Unc=round(float(t['Unc'][k]), 4)))
        # held-out: weights refitted without each spatial group; the left-out occurrences scored with them
        grp, K = _tiles(oc, W, T.cell)
        held = np.full(D, np.nan)
        for k in range(K):
            te = grp == k
            if not te.any() or te.sum() == D:
                continue
            Fk = fit_confidence(codes, inv, area_c.astype(float), occ_combo[~te], Ks)
            ck = (_wpct(Fk['post'], area_c.astype(float)) + _wpct(Fk['Bel'], area_c.astype(float))) / 2
            held[te] = ck[occ_combo[te]]
            Pk, _, _ = calibrate(Fk['post'], area_c.astype(float), occ_combo[~te])
            bk = (~te).sum() / float(len(vi))                  # the training base rate
            held_lift[te] = Pk[occ_combo[te]] / max(bk, 1e-12)
        hv = held[np.isfinite(held)]
        if len(hv):
            conf_held = dict(n=int(len(hv)), median=round(float(np.median(hv)), 3), auc=round(float(np.mean(hv)), 3),
                             top10=round(100 * float(np.mean(hv >= 0.9)), 1), top25=round(100 * float(np.mean(hv >= 0.75)), 1),
                             groups='leave-one-out' if K == D else f'{K} spatial groups of square tiles')
            lift = held_lift[np.isfinite(held_lift)]
            if len(lift):
                prob_info['heldout'] = dict(n=int(len(lift)), median_lift=round(float(np.median(lift)), 2),
                                            share_above_base=round(100 * float(np.mean(lift > 1)), 1),
                                            share_10x=round(100 * float(np.mean(lift >= 10)), 1))
        conf = np.full(n, np.nan); conf[vi] = conf_c[inv]
        prob = np.full(n, np.nan); prob[vi] = Pc[inv]
        post = np.full(n, np.nan); post[vi] = F['post'][inv]
        bel = np.full(n, np.nan); bel[vi] = F['Bel'][inv]
        dis = np.full(n, np.nan); dis[vi] = F['Dis'][inv]
        unc = np.full(n, np.nan); unc[vi] = F['Unc'][inv]
        ci_ratio = F['ci_ratio']
        method = 'weights of evidence + evidential belief functions (Dempster) learnt from the occurrences'
    else:
        base = np.sqrt(np.clip(H_, 0, 1) * np.clip(S_, 0, 1))
        boost = np.where((dc <= (halo['width'] or 0)) if dc is not None else False, 1.15, 1.0)
        conf = np.where(valid, np.clip(base * boost, 0, 1), np.nan)
        post = bel = dis = unc = np.full(n, np.nan)
        prob = np.full(n, np.nan)
        prob_info = dict(method=None, note='Fewer than 3 occurrences: a probability cannot be calibrated; only the '
                                           'ranking is mapped.')
        ci_ratio = None
        method = 'fuzzy AND sqrt(H x S), raised by 15% inside the halo buffer (fewer than 3 occurrences: no weights learnt)'
        cv_note = 'Not cross-validated: no occurrences to learn from.'
    pls = np.where(np.isfinite(bel), bel + unc, np.nan)

    # ------------------------------------------------ quantisation analytics
    cvals = conf[vi]
    ca = ca_fractal(post[vi] if learn else cvals, T.cell ** 2 / 1e6)
    pa = pa_curve(cvals, conf[oc] if D else np.array([]))
    conf_cls = np.zeros(n, np.uint8)
    if ca is not None:
        ca['variable'] = 'WofE posterior' if learn else 'confidence'
        b1, b2 = ca['breaks']
        src = post if learn else conf
        conf_cls[valid] = 1
        conf_cls[valid & (src >= b1)] = 2
        conf_cls[valid & (src >= b2)] = 3
        ca['classes_km2'] = {lab: round(float((conf_cls == k).sum()) * T.cell ** 2 / 1e6, 3)
                             for k, lab in ((1, 'low'), (2, 'moderate'), (3, 'high'))}
    lith = []
    gl = g.get('geol')
    if gl is not None and g.get('gcode'):
        names = {v_: k_ for k_, v_ in g['gcode'].items()}
        for code in np.unique(gl[vi]):
            sel = vi[gl[vi] == code]
            nm = names.get(int(code), 'unmapped')
            lith.append(dict(lithology=nm, area_km2=round(len(sel) * T.cell ** 2 / 1e6, 3),
                             area_pct=round(100 * len(sel) / len(vi), 2),
                             occurrences=int((gl[oc] == code).sum()) if D else 0,
                             concordant_pct=round(100 * float(np.mean(cls[sel] >= 4)), 1),
                             mean_confidence=round(float(np.nanmean(conf[sel])), 3),
                             halo_km2=round(float((hz[sel] > 0).sum()) * T.cell ** 2 / 1e6, 3)))
        lith.sort(key=lambda r: -r['area_km2'])

    out = dict(agg_hr_pct=H_, agg_st_pct=S_, agg_class=np.where(valid, cls, np.nan).astype(float),
               agg_confidence=conf, agg_probability=prob, agg_conf_class=np.where(valid, conf_cls, np.nan).astype(float),
               agg_posterior=post, agg_belief=bel, agg_disbelief=dis, agg_uncertainty=unc, agg_plausibility=pls,
               agg_dist_contact=np.where(valid, dc, np.nan) if dc is not None else np.full(n, np.nan),
               agg_contact_mult=np.where(valid, mult, np.nan).astype(float),
               agg_halo=np.where(valid, hz, np.nan).astype(float))
    summary = dict(hr_layer=hl['name'], hr_link=hl.get('hr_link'), st_source=S_src, prior_is_hr=prior_is_hr,
                   common_km2=round(len(vi) * T.cell ** 2 / 1e6, 3), occurrences=D, oof_used=oof_used,
                   limits=dict(how=how, medium=med, high=high), search=search, heldout=heldout,
                   class_area=area, occ_in_classes=occ_cls, occ_concordant=int(conc.sum()) if D else 0,
                   halo=halo, confidence=dict(method=method, heldout=conf_held, ci_ratio=ci_ratio, note=cv_note),
                   probability=prob_info,
                   evidence=ev_rows, ca=ca, pa=pa, lithology=lith)
    summary['interpretation'] = _interpret(summary)
    return out, summary


def _interpret(s):
    out = []
    a = s['class_area']
    conc = a['Concordant high'] + a['Concordant medium-high']
    out.append(f'{conc:.2f} km2 ({100 * conc / max(s["common_km2"], 1e-9):.1f}% of the {s["common_km2"]:.1f} km2 both maps cover) is '
               f'concordant: medium-high on the hard-rock map AND in the tracing; {a["Concordant high"]:.2f} km2 of it is high on both.')
    if s['occurrences']:
        out.append(f'{s["occ_concordant"]} of the {s["occurrences"]} known-occurrence cells fall in the concordant zone'
                   + (f' (hard-rock values out-of-fold for {s["oof_used"]})' if s['oof_used'] else '') + '.')
    h = s.get('heldout')
    if h:
        verdict = ('it holds more occurrences than its area share' if h['ratio'] > 1.5 else
                   'it holds about its area share of occurrences: the limits are not well supported')
        out.append(f'Held out ({h["groups"]}): {h["capture_pct"]:.0f}% of the left-out occurrences fell in a concordant zone '
                   f'covering {h["area_pct"]:.1f}% of the ground (ratio {h["ratio"]:.1f}): {verdict}.')
    c = s['confidence']
    if c.get('heldout'):
        ch = c['heldout']
        out.append(f'Confidence ({c["method"]}): held-out occurrences have median confidence {ch["median"]:.2f} '
                   f'(ROC-AUC {ch["auc"]:.2f}); {ch["top10"]:.0f}% are in the top 10% of the ground.')
    else:
        out.append(f'Confidence: {c["method"]}.')
    pr = s.get('probability') or {}
    if pr.get('method'):
        t = (f'Probability (calibrated on the occurrences, a cell of {1e6 * pr["cell_km2"]:g} m2): from the base rate '
             f'{pr["base_rate"]:.2e} up to {pr["p_max"]:.3g} ({pr["p_max"] / max(pr["base_rate"], 1e-12):.0f} times the base rate); '
             f'expected {pr["expected"]:.1f} occurrence cells against {pr["observed"]} observed')
        if pr.get('heldout'):
            h_ = pr['heldout']
            t += (f'; held out, the median left-out occurrence had {h_["median_lift"]:.1f} times the base-rate probability '
                  f'({h_["share_above_base"]:.0f}% above the base rate, {h_["share_10x"]:.0f}% at 10 times or more)')
        out.append(t + '. It is the chance that a cell holds a known-type occurrence, not the chance of a deposit.')
    elif pr.get('note'):
        out.append(pr['note'])
    if c.get('ci_ratio') is not None:
        r = c['ci_ratio']
        out.append(f'Conditional independence: predicted / observed occurrences {r:.2f}'
                   + (' (fine).' if 0.85 <= r <= 1.15 else ' (the layers overlap: read the posterior as a ranking, not a probability).'))
    hl = s['halo']
    if hl.get('width'):
        out.append(f'Primary haloes: contact buffer {hl["width"]:g} m, {hl["status"]}; {hl.get("halo_km2", 0):.2f} km2 of concordant '
                   f'ground lies within it ({hl.get("junction_km2", 0):.2f} km2 where two or more contact types meet).')
    pa = s.get('pa') or {}
    if pa.get('cross'):
        x = pa['cross']
        out.append(f'Prediction-area: at confidence {x["t"]:.2f}, {x["occ_pct"]:.0f}% of the occurrences lie in {x["area_pct"]:.0f}% '
                   f'of the ground (normalised density {x["Nd"]:.1f}).')
    out.append('These are associations between two models and the known occurrences: they rank ground for ground '
               'truthing; they do not prove a deposit.')
    return out
