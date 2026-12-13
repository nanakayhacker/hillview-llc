"""HR4: the evidence-tested contact influence zone (hard-rock mode).

Lode gold often sits within a short distance of lithological contacts (competency and chemical contrasts focus
fluids and deformation), but not everywhere and not at one fixed distance.  The default hard-rock heuristics
already use contact proximity as one rank-based component of the knowledge-driven score and as fixed WofE
distance bands.  This stage asks the training data whether a *zone of influence* around the contacts is
supported, and only then adds it:

1. Width by evidence.  Buffers of increasing width are scanned; the width with the largest studentised WofE
   contrast (positives vs area) is the zone; twice the width is its halo.  Widths covering less than 1% or more
   than 60% of the domain are not zones and are not considered.
2. Inferential test, out of fold.  On every outer spatial fold of the main cross-validation the width is chosen
   from the training positives only, and the held-out positives are counted inside that zone against the share
   of the area it covers.  The pooled excess is tested one-sided; the variance is inflated by the design effect
   (positives per spatial block) so clustered samples do not count as independent evidence.  The zone is
   *supported* when the whole-data contrast is significant, the out-of-fold excess is significant and at least
   half of the folds show a lift above 1.
3. The zone as heuristic.  Its strength comes from the evidence: the core has membership 1 and the halo and the
   outside exp(W+ - W+core), never rising away from the contact, so a strong contrast makes the outside clearly
   less favourable and a weak one changes little.  The membership joins the hard-rock score as one more component of its geometric mean (the
   default components stay), and in the weights of evidence the three zone classes replace the fixed contact
   distance bands (both describe the same distance, so keeping both would count it twice).
4. Impact, out of fold.  Default and contact-zone versions are compared on the same folds through three
   lenses: the hard-rock score itself, weights of evidence, and a reference random forest on all layers (the
   kind of model the search selects).  Map-level change is measured on the whole property.
5. Decision.  'auto' adopts the zone only when it is supported, no lens loses more than the tolerance in
   PR-AUC or ROC-AUC, or five times that in top-10% capture (very negative), and the zone does not take a share of the top-decile area far beyond
   the share of held-out positives it holds, nor reorder the heuristic map wholesale (very exaggerative).
   Otherwise the default heuristics are kept.  'always' adopts it whatever the test says (still reported);
   'off' skips the stage.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from . import cv as CV
from . import features as F

MIN_AREA, MAX_AREA = 0.01, 0.60          # a zone covers at least 1% and at most 60% of the domain
MIN_MAP_CORR = 0.6                        # below this rank correlation with the default the heuristic map is reordered
MEMBER_FLOOR = 0.05                       # lowest membership of a zone class
CAPTURE_FACTOR = 5                        # capture of the top 10% may fall by 5x the PR-AUC tolerance (it is noisier)
ZONE_LABELS = ['Contact zone core', 'Contact zone halo', 'Outside the contact zone']
LENSES = (('heuristic', 'Hard-rock heuristic score'), ('wofe', 'Weights of evidence'),
          ('reference', 'Reference model (random forest)'))
METRICS = ('PR-AUC', 'ROC-AUC', 'Capture@10%')


# ------------------------------------------------------------------------------------------ building blocks
def candidate_widths(dist, cell):
    base = {25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 750, 1000, 1250, 1500, 2000, 2500, 3000}
    base |= {cell * k for k in (1, 1.5, 2, 3, 4, 6, 8)}
    out = []
    for x in sorted(b for b in base if b >= 2 * cell):            # at least two cells: one cell is the grid, not a zone
        a = float(np.mean(dist <= x))
        if MIN_AREA <= a <= MAX_AREA:
            out.append(float(x))
    return out


def scan(dist, pos, widths):
    """Binary WofE of each buffer width against the positives (cells), positives vs area."""
    N, Nd = len(dist), len(pos); rows = []
    for x in widths:
        inb = dist <= x; Nk = float(inb.sum()); nk = float(inb[pos].sum())
        wp, wm, sC = F.weights(nk, Nk, Nd, N)
        rows.append(dict(width_m=float(x), area_pct=100 * Nk / N, positives_in=int(nk), positives=int(Nd),
                         Wplus=float(wp), Wminus=float(wm), C=float(wp - wm), studC=float((wp - wm) / sC)))
    return rows


def best(rows):
    ok = [r for r in rows if r['C'] > 0 and r['positives_in'] >= 2]
    return max(ok, key=lambda r: r['studC']) if ok else None


def zone_classes(dist, width):
    return np.where(dist <= width, 0, np.where(dist <= 2 * width, 1, 2)).astype(int)


def membership(cls, pos):
    """Evidence-calibrated membership of each zone class: the core is 1, the halo and the outside exp(W+ - W+core),
    never rising away from the contact (influence decays outwards), floored."""
    N, Nd = len(cls), len(pos)
    Nk = np.bincount(cls, minlength=3).astype(float); nk = np.bincount(cls[pos], minlength=3).astype(float)
    wp, _, _ = F.weights(nk, Nk, Nd, N)
    m = np.ones(3)
    for k in (1, 2):
        m[k] = m[k - 1] if Nk[k] == 0 else min(m[k - 1], float(np.exp(wp[k] - wp[0])))
    m = np.clip(m, MEMBER_FLOOR, 1.0)
    return m[cls], m, np.where(Nk > 0, wp, np.nan)


def heuristic(S0, m_cells, n):
    """The hard-rock score with the zone membership as one more geometric-mean component."""
    return np.exp((n * np.log(np.clip(S0, 1e-6, None)) + np.log(m_cells)) / (n + 1))


def _qclass(a, n):
    e = np.unique(np.quantile(a, np.linspace(0, 1, n + 1)[1:-1]))
    return np.searchsorted(e, a, side='right').astype(int)


def _evidence(d, S, cls, nb):
    """The WofE evidence set with the zone classes in place of the fixed contact bands."""
    ev = {k: v for k, v in d.ev.items() if k != 'contact_band'}
    ev['contact_zone'] = cls
    if 'hardrock_class' in ev:
        ev['hardrock_class'] = _qclass(S, nb)
    return ev


def _variant(d, j, S, ev):
    """A shallow copy of the model data with a different hard-rock score column and evidence set."""
    dd = copy.copy(d)
    Xs = d.Xs.copy(); mu, sd = S.mean(), S.std() or 1.0
    Xs[:, j] = (S - mu) / sd
    dd.Xs, dd.ev = Xs, ev
    return dd


def _pct_from(sample_scores, v):
    s = np.sort(sample_scores)
    return (np.searchsorted(s, v, 'left') + np.searchsorted(s, v, 'right') + 1) / (2.0 * len(s))


def _metrics_full(d, te, s):
    pct = CV.pct_rank(s)
    return CV.metrics(d.y[te], s[d.lab[te]], pct[d.lab[te]])


def _top_share(pct, zone, q=.9):
    top = pct >= q
    return float(zone[top].mean()) if top.any() else float('nan')


# ------------------------------------------------------------------------------------------ the stage
def assess(d, params, folds, seed=0, log=print):
    """Test the zone, measure its impact and decide.  Returns (summary, apply_state or None)."""
    from scipy.stats import norm, spearmanr
    mode = str(params.get('contact_zone', 'auto'))
    S = dict(mode=mode, tested=False, supported=False, adopted=False, reasons=[])
    if mode == 'off':
        S['decision'] = 'Switched off: the default hard-rock heuristics are used.'
        return S, None
    if 'dist_contact' not in d.names or 'hardrock_score' not in d.names:
        S['decision'] = 'No lithological contacts in the domain: the default hard-rock heuristics are used.'
        return S, None
    n_comp = int(((d.meta.get('hardrock') or {}).get('score_components')) or 0)
    if n_comp < 1:
        S['decision'] = 'The hard-rock score has no components to extend: the default heuristics are used.'
        return S, None
    alpha = float(params.get('contact_zone_alpha', .05)); tol = float(params.get('contact_zone_tolerance', .02))
    margin = float(params.get('contact_zone_exaggeration', .25)); nb = int(params.get('wofe_classes', 5))
    rules = dict(alpha=alpha, tolerance=tol, capture_tolerance=CAPTURE_FACTOR * tol, exaggeration=margin, min_map_corr=MIN_MAP_CORR,
                 area_range_pct=[100 * MIN_AREA, 100 * MAX_AREA])
    S['rules'] = rules
    j = d.names.index('hardrock_score'); dist = d.Xraw[:, d.names.index('dist_contact')]
    S0 = d.Xraw[:, j].astype(float)
    pos = d.lab[d.y == 1]
    widths = candidate_widths(dist, d.cell)
    rows = scan(dist, pos, widths)
    S['scan'] = rows
    b = best(rows)
    z_need = float(norm.ppf(1 - alpha / 2))
    if b is None:
        S.update(tested=True, decision='No contact buffer holds more positives than its area share: the data do not '
                                       'support a contact zone, and the default hard-rock heuristics are kept.')
        S['reasons'].append('no buffer width with a positive contrast')
        return S, None
    D = b['width_m']; cls_all = zone_classes(dist, D)
    m_all, m_cls, wp_cls = membership(cls_all, pos)
    S.update(tested=True, width_m=D, halo_m=2 * D, area_pct=b['area_pct'], positives_in=b['positives_in'],
             C=b['C'], studC=b['studC'], studC_needed=z_need,
             classes=[dict(zone=ZONE_LABELS[k], Wplus=None if not np.isfinite(wp_cls[k]) else float(wp_cls[k]),
                           membership=float(m_cls[k]), area_pct=float(100 * np.mean(cls_all == k)),
                           positives=int(np.sum(cls_all[pos] == k))) for k in range(3)])
    log(f'Contact influence zone: best width {D:g} m ({b["area_pct"]:.1f}% of the domain, {b["positives_in"]} of '
        f'{len(pos)} positives, contrast {b["C"]:.2f}, studentised {b["studC"]:.2f}; needs {z_need:.2f}).')

    # ---------------------------------------------------------------- out-of-fold test and impact
    rng = np.random.default_rng(seed)
    samp = rng.choice(len(d.cells), min(len(d.cells), 20000), replace=False)
    base_ev = dict(d.ev)
    ref_cfg = dict(algo='RandomForest', h=[.4, .6, .2, .2], inp='raw', ae=0, wofe=bool(d.ev),
                   mask=[True] * d.nfeat, ncomp=d.nfeat)
    from . import models as M
    fold_rows, per = [], {k: {'default': [], 'contact_zone': []} for k, _ in LENSES}
    K = E = V = 0.0; n_tot = nb_tot = 0
    for f, (tr, te) in enumerate(folds):
        ptr = d.lab[tr][d.y[tr] == 1]; te_pos_rows = te[d.y[te] == 1]; pte = d.lab[te_pos_rows]
        bf = best(scan(dist, ptr, widths))
        row = dict(fold=f + 1, train_positives=int(len(ptr)), test_positives=int(len(pte)),
                   test_blocks=int(len(np.unique(d.groups[te_pos_rows]))) if len(pte) else 0)
        if bf is None:
            row.update(width_m=None, area_pct=None, test_in=None, expected_in=None, lift=None)
            fold_rows.append(row)
            continue
        Df = bf['width_m']; zf = dist <= Df; a = float(zf.mean())
        k = int(zf[pte].sum()); n = len(pte)
        row.update(width_m=Df, area_pct=100 * a, test_in=k, expected_in=n * a, lift=(k / n) / a if n and a else None)
        fold_rows.append(row)
        K += k; E += n * a; V += n * a * (1 - a); n_tot += n; nb_tot += row['test_blocks']
        # impact through the three lenses, the zone fitted on the training positives only
        cls_f = zone_classes(dist, Df); m_f, _, _ = membership(cls_f, ptr)
        S1f = heuristic(S0, m_f, n_comp)
        per['heuristic']['default'].append(_metrics_full(d, te, S0))
        per['heuristic']['contact_zone'].append(_metrics_full(d, te, S1f))
        ev_f = _evidence(d, S1f, cls_f, nb)
        for key, evx in (('default', base_ev), ('contact_zone', ev_f)):
            dd = copy.copy(d); dd.ev = evx
            per['wofe'][key].append(_metrics_full(d, te, F.wofe_posterior(dd, F.wofe_fit(dd, ptr))))
        for key, dd in (('default', d), ('contact_zone', _variant(d, j, S1f, ev_f))):
            cells = np.r_[d.lab[te], samp]
            try:
                sc = M.fit_predict(dd, ref_cfg, tr, cells, seed)
                st, ss = sc[:len(te)], sc[len(te):]
                per['reference'][key].append(CV.metrics(d.y[te], st, _pct_from(ss, st)))
            except Exception as e:                                       # the reference lens is optional
                log(f'  Reference model on fold {f + 1} failed: {type(e).__name__}: {e}')
    deff = n_tot / nb_tot if nb_tot else 1.0
    z = (K - E) / np.sqrt(V) if V > 0 else float('nan')
    z_adj = (K - E) / np.sqrt(V * deff) if V > 0 else float('nan')
    p = float(1 - norm.cdf(z_adj)) if np.isfinite(z_adj) else float('nan')
    lifts = [r['lift'] for r in fold_rows]
    consistent = int(sum(1 for v in lifts if v is not None and v > 1))
    S['oof'] = dict(folds=fold_rows, held_out_positives=int(n_tot), held_out_blocks=int(nb_tot),
                    inside=float(K), expected=float(E), share_inside=float(K / n_tot) if n_tot else None,
                    design_effect=float(deff), z=float(z), z_adjusted=float(z_adj), p=p,
                    folds_with_lift=consistent, folds_total=len(fold_rows))
    sup = []
    if not b['studC'] >= z_need:
        sup.append(f'the whole-data contrast is not significant (studentised {b["studC"]:.2f} < {z_need:.2f})')
    if not (np.isfinite(p) and p < alpha):
        sup.append(f'held-out positives are not significantly concentrated in the zone (p = {p:.3f}, alpha {alpha:g})')
    if consistent * 2 < len(fold_rows):
        sup.append(f'only {consistent} of {len(fold_rows)} folds show a lift above 1')
    S['supported'] = not sup
    log(f'  Out of fold: {K:.0f} of {n_tot} held-out positives inside the zone where {E:.1f} were expected by area '
        f'(design effect {deff:.2f}, z {z_adj:.2f}, p {p:.4f}); lift above 1 in {consistent} of {len(fold_rows)} folds '
        f'-> {"supported" if not sup else "not supported"} by the evidence.')

    # impact table
    imp, neg = [], []
    for key, lab in LENSES:
        a_, b_ = per[key]['default'], per[key]['contact_zone']
        if not a_ or len(a_) != len(b_):
            continue
        for mt in METRICS:
            v0 = float(np.nanmean([m[mt] for m in a_])); v1 = float(np.nanmean([m[mt] for m in b_]))
            imp.append(dict(lens=lab, metric=mt, default=v0, contact_zone=v1, delta=v1 - v0))
            lim = tol if mt != 'Capture@10%' else CAPTURE_FACTOR * tol
            if np.isfinite(v1 - v0) and v1 - v0 < -lim:
                neg.append(f'{lab}: {mt} falls by {v0 - v1:.3f} (more than the {lim:g} tolerance)')
    S['impact'] = imp

    # map-level change, the zone fitted on every positive
    S1 = heuristic(S0, m_all, n_comp)
    zone = cls_all == 0
    p0, p1 = CV.pct_rank(S0), CV.pct_rank(S1)
    ev_all = _evidence(d, S1, cls_all, nb)
    dd0 = copy.copy(d); dd1 = copy.copy(d); dd1.ev = ev_all
    w0 = CV.pct_rank(F.wofe_posterior(dd0, F.wofe_fit(dd0, pos))); w1 = CV.pct_rank(F.wofe_posterior(dd1, F.wofe_fit(dd1, pos)))
    edges = params.get('_class_edges') or [.85, .90, .95]
    cl = lambda q: np.searchsorted(np.asarray(edges), q, side='right')
    share_pos = S['oof']['share_inside']
    mp = dict(spearman=float(spearmanr(S0, S1).correlation), mean_abs_change=float(np.mean(np.abs(p1 - p0))),
              class_change_pct=float(100 * np.mean(cl(p0) != cl(p1))),
              zone_area_pct=float(100 * zone.mean()), positives_in_zone_oof=share_pos,
              top10_in_zone_default=_top_share(p0, zone), top10_in_zone_contact=_top_share(p1, zone),
              wofe_spearman=float(spearmanr(w0, w1).correlation),
              wofe_top10_in_zone_default=_top_share(w0, zone), wofe_top10_in_zone_contact=_top_share(w1, zone),
              wofe_class_change_pct=float(100 * np.mean(cl(w0) != cl(w1))))
    S['map'] = mp
    exa = []
    if share_pos is not None:
        for nm, t0, t1 in (('hard-rock score', mp['top10_in_zone_default'], mp['top10_in_zone_contact']),
                           ('weights of evidence', mp['wofe_top10_in_zone_default'], mp['wofe_top10_in_zone_contact'])):
            if t1 - share_pos > margin and t1 > t0 + .02:
                exa.append(f'the {nm} would put {100 * t1:.0f}% of its top decile in the zone, which holds only '
                           f'{100 * share_pos:.0f}% of held-out positives (margin {100 * margin:.0f} points)')
    if mp['spearman'] < MIN_MAP_CORR:
        exa.append(f'the hard-rock score map would be reordered (rank correlation with the default {mp["spearman"]:.2f} '
                   f'< {MIN_MAP_CORR})')
    S['negative'], S['exaggerated'] = neg, exa

    # ---------------------------------------------------------------- decision
    if mode == 'always':
        S['adopted'] = True
        S['reasons'] = sup + neg + exa
        S['decision'] = ('Included because the run asks for it always ("always"). '
                         + ('The checks found: ' + '; '.join(S['reasons']) + '.' if S['reasons'] else
                            'The evidence supports it and its impact is acceptable.'))
    elif sup:
        S['reasons'] = sup
        S['decision'] = 'Not supported by the evidence, so the default hard-rock heuristics are kept: ' + '; '.join(sup) + '.'
    elif neg or exa:
        S['reasons'] = neg + exa
        S['decision'] = ('Supported by the evidence, but its impact is ' + ('very negative' if neg else '')
                         + (' and ' if neg and exa else '') + ('exaggerated' if exa else '')
                         + ', so the default hard-rock heuristics are kept: ' + '; '.join(neg + exa) + '.')
    else:
        S['adopted'] = True
        S['decision'] = (f'Supported by the evidence and its impact is acceptable: the {D:g} m contact influence zone '
                         f'(halo to {2 * D:g} m) is added to the hard-rock score and replaces the fixed contact bands '
                         f'in the weights of evidence.')
    log(f'  Contact influence zone {"ADOPTED" if S["adopted"] else "not adopted"}: {S["decision"]}')
    state = dict(S1=S1, cls=cls_all, m=m_all, S0=S0, j=j, ev=ev_all)
    return S, state


def apply(d, state, work, adopted, labels=ZONE_LABELS):
    """Write the zone rasters for the outputs; when adopted, put the zone into the model data and the stack."""
    import rasterio
    work = Path(work)

    def full(v, fill):
        a = np.full(d.H * d.W, fill, float); a[d.cells] = v
        return a.reshape(d.H, d.W)
    np.savez_compressed(work / 'contact_zone.npz', membership=full(state['m'], np.nan), zone=full(state['cls'], -1),
                        score_default=full(state['S0'], np.nan), score_contact=full(state['S1'], np.nan),
                        adopted=np.array(bool(adopted)))
    if not adopted:
        return
    j = state['j']; S1 = state['S1']
    d.Xraw[:, j] = S1
    d.mu[j], d.sd[j] = S1.mean(), (S1.std() or 1.0)
    d.Xs[:, j] = (S1 - d.mu[j]) / d.sd[j]
    if getattr(d, 'cube', None) is not None:
        d.cube[d.rc[:, 0] + d.R, d.rc[:, 1] + d.R, j] = d.Xs[:, j].astype(np.float32)
    d.ev = state['ev']
    d.ev_labels = {k: v for k, v in d.ev_labels.items() if k != 'contact_band'}
    d.ev_labels['contact_zone'] = list(labels)
    if 'hardrock_class' in d.ev:
        d.ev_labels['hardrock_class'] = [f'HARDROCK Q{i + 1}' for i in range(int(d.ev['hardrock_class'].max()) + 1)]
    # keep the stack files in step (map queries, downloads and the input-layer rasters read them)
    with rasterio.open(work / 'input_stack.tif', 'r+') as s:
        band = s.read(j + 1)
        band.ravel()[d.cells] = S1
        s.write(band, j + 1)
    aux = dict(np.load(work / 'stack_aux.npz'))
    aux.pop('ev_contact_band', None)
    for k in ('contact_zone', 'hardrock_class'):
        if k in d.ev:
            aux[f'ev_{k}'] = full(d.ev[k], 0).astype(np.int16)
    np.savez_compressed(work / 'stack_aux.npz', **aux)
    meta = json.loads((work / 'stack_meta.json').read_text(encoding='utf-8'))
    meta['evidence'] = list(d.ev); meta['evidence_labels'] = d.ev_labels
    (work / 'stack_meta.json').write_text(json.dumps(meta, indent=1, default=str), encoding='utf-8')
    d.meta.update(evidence=list(d.ev), evidence_labels=d.ev_labels)
