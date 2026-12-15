"""Nested spatial cross-validation, metrics, statistical comparison and model diagnostics.

Outer loop  spatial-block folds (stratified by class, grouped by block) estimate how each candidate predicts
            ground it has never seen.  Repeats re-draw the folds with a new seed.
Inner loop  inside every outer training set, each optimiser tunes the genome by an inner spatial CV
            (fitness = mean inner PR-AUC minus a parsimony penalty per input component).  The outer test fold
            is never seen during tuning, so the outer score is an honest estimate of the whole procedure.
"""
from __future__ import annotations

import warnings

import numpy as np

from . import features as F
from . import models as M
from .data import spatial_folds
from .optimizers import optimise

_trapz = getattr(np, "trapezoid", None) or np.trapz

METRICS = ['PR-AUC', 'ROC-AUC', 'Capture@5%', 'Capture@10%', 'Capture@20%', 'Lift@10%']


def pct_rank(s):
    from scipy.stats import rankdata
    s = np.asarray(s, float)
    return rankdata(s) / len(s)


def metrics(y, s_test, pct_test):
    """y: test labels; s_test: model scores at the test cells; pct_test: percentile of those cells in the full map."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y); out = {}
    out['PR-AUC'] = float(average_precision_score(y, s_test)) if y.sum() else np.nan
    out['ROC-AUC'] = float(roc_auc_score(y, s_test)) if 0 < y.sum() < len(y) else np.nan
    p = pct_test[y == 1]
    for k in (5, 10, 20):
        out[f'Capture@{k}%'] = float(np.mean(p >= 1 - k / 100)) if len(p) else np.nan
    out['Lift@10%'] = out['Capture@10%'] / .10 if np.isfinite(out['Capture@10%']) else np.nan
    return out


# ------------------------------------------------------------------------------------------ inner CV fitness
def make_fitness(d, space, folds, parsimony, seed):
    from sklearn.metrics import average_precision_score
    cache = {}
    f_entries = {}                         # key -> (score, standard error over the inner folds, cfg)

    def f(g):
        cfg = space.decode(g); key = M.cfg_key(cfg)
        if key in cache:
            return cache[key]
        aps = []
        for tr, te in folds:
            try:
                s = M.fit_predict(d, cfg, tr, d.lab[te], seed)
                aps.append(average_precision_score(d.y[te], s))
            except Exception:                                   # a numerically failed fit scores zero
                aps.append(0.0)
        cache[key] = float(np.mean(aps)) - parsimony * cfg['ncomp'] if aps else -1.0
        se = float(np.std(aps, ddof=1) / np.sqrt(len(aps))) if len(aps) > 1 else 0.0
        f_entries[key] = (cache[key], se, cfg)
        return cache[key]
    f.entries = f_entries
    return f


def inner_score(d, cfg, rows, inner_k, seed, parsimony=0.0):
    """Inner-CV PR-AUC of a fixed configuration (used for baselines and nested ensemble membership)."""
    from sklearn.metrics import average_precision_score
    folds = spatial_folds(d, rows, inner_k, seed)
    aps = []
    for tr, te in folds:
        try:
            aps.append(average_precision_score(d.y[te], M.fit_predict(d, cfg, tr, d.lab[te], seed)))
        except Exception:
            aps.append(0.0)
    return float(np.mean(aps)) - parsimony * cfg.get('ncomp', 0) if aps else np.nan


def tune(d, space, opt, rows, params, seed, cancel=None, init=None, budget=None):
    import time
    folds = spatial_folds(d, rows, int(params['inner_folds']), seed)
    f = make_fitness(d, space, folds, float(params['parsimony']), seed)
    mins = float(params.get('search_minutes') or 0)
    obj = optimise(opt, f, space.D, int(budget or params['budget']), seed, pop=int(params['population']), cancel=cancel,
                   deadline=time.time() + 60 * mins if mins > 0 else None, init=init)
    obj.entries = list(f.entries.values())
    return obj


def is_race(params):
    return str(params.get('tuning') or 'joint') == 'race'


# ------------------------------------------------------------------------------------------ candidates
def candidate_list(params, d):
    cands = [f'opt:{o}' for o in params['optimisers']]
    if is_race(params):                      # every algorithm tuned with the same effort (engine/race.py)
        cands = [f'tuned:{a}' for a in params['algorithms']] + cands
    if params['baselines']:
        cands += [f'base:{a}' for a in params['algorithms']]
    if d.ev:
        cands.append('WofE')
    cands.append('AE_oneclass')
    return cands


def label(c):
    if c.startswith('opt:'):
        return f'{c[4:]}-tuned search'
    if c.startswith('tuned:'):
        return f'{c[6:]} (tuned)'
    if c.startswith('base:'):
        return f'{c[5:]} (untuned)'
    return {'WofE': 'Weights of evidence', 'AE_oneclass': 'One-class autoencoder',
            'ens:all_tuned': 'Ensemble: all tuned searches', 'ens:top3_inner': 'Ensemble: top 3 by inner score',
            'ens:all': 'Ensemble: all candidates'}.get(c, c)


def run_candidate(d, space, cand, tr, params, seed, pred_cells, cancel=None, keep_model=False, warm=None):
    """Train one candidate on labelled rows `tr` and score `pred_cells`.
    Returns dict(scores, cfg, inner, hist, trace); with keep_model also the fitted model and WofE tables (the
    explainable-AI stage re-scores perturbed cells with exactly the model that drew the map).
    warm: in the fair race, the stage-1 configurations of the finalists ({algorithm: cfg}) the evolutionary
    optimiser starts from."""
    inner_k = int(params['inner_folds'])
    kept = {}
    if cand.startswith(('opt:', 'base:', 'tuned:')):
        if cand.startswith('tuned:'):
            from . import race
            cfg, info, hist, trace = race.study_algorithm(d, space, cand[6:], tr, params, seed, cancel)
            out = dict(cfg=cfg, inner=info['chosen_inner'], hist=hist, trace=trace, evals=info['trials'],
                       timed_out=info['timed_out'], race=info)
        elif cand.startswith('opt:') and warm:
            from . import race
            sp = M.Space(d, list(warm), space.use_ae, space.use_wofe)
            obj = tune(d, sp, cand[4:], tr, params, seed, cancel, init=[sp.encode(c) for c in warm.values()],
                       budget=int(params.get('refine_budget') or params['budget']))
            wk = {M.cfg_key(sp.decode(sp.encode(c))) for c in warm.values()}
            start = [e[0] for e in obj.entries if M.cfg_key(e[2]) in wk]       # the tuned starting points
            pick = race.one_se_pick(obj.entries, floor=max(start) if start else None)
            cfg = pick[2] if pick else sp.decode(obj.bestg)
            out = dict(cfg=cfg, inner=pick[0] if pick else obj.best, hist=obj.hist, trace=obj.trace, evals=obj.n,
                       timed_out=obj.timed_out, refined_from=list(warm), within_1se=pick[3] if pick else 1)
        elif cand.startswith('opt:'):
            obj = tune(d, space, cand[4:], tr, params, seed, cancel)
            cfg = space.decode(obj.bestg)
            out = dict(cfg=cfg, inner=obj.best, hist=obj.hist, trace=obj.trace, evals=obj.n, timed_out=obj.timed_out)
        else:
            cfg = space.baseline(cand[5:])
            out = dict(cfg=cfg, inner=inner_score(d, cfg, tr, inner_k, seed), hist=[], trace=[], evals=0)
        model, tabs = M.fit_model(d, cfg, tr, seed)
        out['scores'] = M.predict_cells(d, cfg, model, tabs, pred_cells)
        if keep_model:
            out.update(model=model, tabs=tabs)
        return out
    pos = d.lab[tr][d.y[tr] == 1]
    if cand == 'WofE':
        tabs = F.wofe_fit(d, pos)
        s = F.wofe_posterior(d, tabs)[pred_cells]; kept = dict(tabs=tabs)
    elif cand == 'AE_oneclass':
        s, m = F.oneclass_ae(d, pos, seed, return_model=True); s = s[pred_cells]; kept = dict(model=m)
    else:
        raise KeyError(cand)
    inner = np.nan
    try:                                                  # inner score for the knowledge-driven candidates
        from sklearn.metrics import average_precision_score
        aps = []
        for a, b in spatial_folds(d, tr, inner_k, seed):
            p2 = d.lab[a][d.y[a] == 1]
            ss = F.wofe_posterior(d, F.wofe_fit(d, p2)) if cand == 'WofE' else F.oneclass_ae(d, p2, seed)
            aps.append(average_precision_score(d.y[b], ss[d.lab[b]]))
        inner = float(np.mean(aps))
    except Exception:
        pass
    return dict(scores=s, cfg=None, inner=inner, hist=[], trace=[], evals=0, **(kept if keep_model else {}))


def outer_task(d, space, cand, rep, fold, tr, te, params, seed, cancel=None, map_dir=None, warm=None):
    allc = np.arange(len(d.cells))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = run_candidate(d, space, cand, tr, params, seed, allc, cancel, warm=warm)
    pct = pct_rank(r['scores'])
    if map_dir is not None:
        np.save(map_dir / f'{cand.replace(":", "_")}_r{rep}_f{fold}.npy', pct.astype(np.float32))
    m = metrics(d.y[te], r['scores'][d.lab[te]], pct[d.lab[te]])
    tr_m = metrics(d.y[tr], r['scores'][d.lab[tr]], pct[d.lab[tr]])           # resubstitution (for the gap)
    return dict(cand=cand, rep=rep, fold=fold, cfg=r['cfg'], inner=r['inner'], hist=r['hist'], trace=r['trace'],
                evals=r['evals'], timed_out=r.get('timed_out', False), race=r.get('race'),
                refined_from=r.get('refined_from'), te=te, te_score=r['scores'][d.lab[te]], te_pct=pct[d.lab[te]], metrics=m,
                train_metrics=tr_m)


# ------------------------------------------------------------------------------------------ statistics
def holm(pvals):
    p = np.asarray(pvals, float); n = len(p); order = np.argsort(p); adj = np.empty(n); run = 0
    for i, j in enumerate(order):
        run = max(run, (n - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def compare(table, cands, metric, winner):
    """Friedman test across candidates (blocks = outer folds) and Wilcoxon signed-rank winner-vs-each (Holm)."""
    from scipy.stats import friedmanchisquare, wilcoxon
    blocks = sorted({k for c in cands for k in table.get(c, {})})
    M_ = np.array([[table[c].get(b, {}).get(metric, np.nan) for b in blocks] for c in cands])
    ok = ~np.isnan(M_).any(0); M_ = M_[:, ok]
    out = dict(metric=metric, blocks=int(ok.sum()), friedman=None, pairwise=[])
    if M_.shape[1] >= 2 and len(cands) >= 3:
        try:
            st, p = friedmanchisquare(*M_)
            out['friedman'] = dict(statistic=float(st), p=float(p))
        except Exception:
            pass
    from scipy.stats import rankdata
    if M_.shape[1]:
        ranks = np.mean([rankdata(-M_[:, j]) for j in range(M_.shape[1])], 0)
        out['mean_rank'] = {c: float(r) for c, r in zip(cands, ranks)}
    wi = cands.index(winner) if winner in cands else None
    if wi is not None and M_.shape[1] >= 2:
        ps, rows = [], []
        for i, c in enumerate(cands):
            if i == wi:
                continue
            diff = M_[wi] - M_[i]
            try:
                p = float(wilcoxon(diff, zero_method='zsplit').pvalue) if np.any(diff != 0) else 1.0
            except Exception:
                p = 1.0
            ps.append(p); rows.append(dict(other=c, mean_diff=float(diff.mean()), wins=int((diff > 0).sum()),
                                           losses=int((diff < 0).sum()), p=p))
        for r_, a in zip(rows, holm(ps)):
            r_['p_holm'] = float(a)
        out['pairwise'] = rows
    return out


# ------------------------------------------------------------------------------------------ curves
def roc_pr_curves(y, s, n=101):
    from sklearn.metrics import precision_recall_curve, roc_curve
    fpr, tpr, _ = roc_curve(y, s); pr, rc, _ = precision_recall_curve(y, s)
    def thin(a, b):
        if len(a) <= n: return a.tolist(), b.tolist()
        i = np.unique(np.linspace(0, len(a) - 1, n).astype(int)); return a[i].tolist(), b[i].tolist()
    f, t = thin(fpr, tpr); r, p = thin(rc[::-1], pr[::-1])
    return dict(roc=dict(fpr=f, tpr=t), pr=dict(recall=r, precision=p, base_rate=float(np.mean(y))))


def rate_curve(pct_pos, n=101):
    """Share of positives captured vs share of area classified (top-down). AUC = efficiency."""
    area = np.linspace(0, 1, n)
    cap = [float(np.mean(pct_pos >= 1 - a)) if len(pct_pos) else 0 for a in area]
    return dict(area=area.tolist(), captured=cap, auc=float(_trapz(cap, area)))


def confusion(y, pct, threshold_share):
    """Confusion matrix of labelled cells when the top `threshold_share` of the area is called prospective."""
    pred = pct >= 1 - threshold_share; y = np.asarray(y).astype(bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum()); fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    n = tp + fp + fn + tn
    po = (tp + tn) / n; pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    return dict(threshold_area=threshold_share, TP=tp, FP=fp, FN=fn, TN=tn,
                sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                precision=tp / max(tp + fp, 1), accuracy=po, kappa=(po - pe) / (1 - pe) if pe < 1 else 0.0,
                f1=2 * tp / max(2 * tp + fp + fn, 1))


# ------------------------------------------------------------------------------------------ importance
def column_groups(d, cfg):
    """Map model-matrix columns (or CNN channels) to interpretable groups."""
    groups = {}
    if cfg['algo'] == 'CNN':
        for j, n in enumerate([n for n, m in zip(d.names, cfg['mask']) if m]):
            groups[n] = [j]
        return groups
    names = M.column_names(d, cfg)
    for j, n in enumerate(names):
        g = 'Autoencoder features' if n.startswith('AE') else ('Weights-of-evidence features' if n.startswith(('W+', 'WofE')) else n)
        groups.setdefault(g, []).append(j)
    return groups


def permutation_importance(d, cfg, folds, seed=0, n_perm=5, cancel=None):
    """Spatial-CV permutation importance: drop in test-fold PR-AUC when a feature (group) is shuffled."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed); drops = {}
    for tr, te in folds:
        if cancel and cancel(): break
        model, tabs = M.fit_model(d, cfg, tr, seed)
        cells = d.lab[te]; y = d.y[te]
        Xte = M.build(d, cfg, cells, tabs)
        base = average_precision_score(y, M.score(model, Xte))
        for g, cols in column_groups(d, cfg).items():
            vals = []
            for _ in range(n_perm):
                perm = rng.permutation(len(cells))
                if cfg['algo'] == 'CNN':
                    s = M.score(model, Xte, swap=(cols[0], perm))
                else:
                    Xp = Xte.copy(); Xp[:, cols] = Xte[perm][:, cols]; s = M.score(model, Xp)
                vals.append(base - average_precision_score(y, s))
            drops.setdefault(g, []).append(float(np.mean(vals)))
    rows = [dict(feature=g, mean_drop=float(np.mean(v)), sd=float(np.std(v)), folds=len(v)) for g, v in drops.items()]
    return sorted(rows, key=lambda r: -r['mean_drop'])


def response_curves(d, score_pct, names, bins=20):
    """Marginal response: mean final prospectivity percentile by feature decile/bins over the property."""
    out = {}
    for n in names:
        if n not in d.names:
            continue
        x = d.Xraw[:, d.names.index(n)]
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            continue
        b = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, len(edges) - 2)
        cnt = np.bincount(b, minlength=len(edges) - 1)
        mean = np.bincount(b, weights=score_pct, minlength=len(edges) - 1) / np.maximum(cnt, 1)
        pos = d.lab[d.y == 1]
        out[n] = dict(x=((edges[:-1] + edges[1:]) / 2).tolist(), mean_pct=mean.tolist(), cells=cnt.tolist(),
                      positives=np.bincount(b[pos], minlength=len(edges) - 1).tolist())
    return out
