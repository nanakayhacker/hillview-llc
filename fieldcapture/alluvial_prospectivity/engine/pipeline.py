"""The run pipeline: stack -> sentinel test -> model data -> learned features -> nested spatial CV of every
candidate -> ensembles -> data-driven selection -> final models -> diagnostics -> GIS outputs -> report.

Every stage reports progress and checks for cancellation.  Heavy work runs on a thread pool (the host is a
frozen Windows application, where process pools are fragile); NumPy, scikit-learn and XGBoost release the GIL.
"""
from __future__ import annotations

import json
import pickle
import shutil
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import cv as CV
from . import data as DATA
from . import features as F
from . import models as M
from .optimizers import Cancelled
from .stack import build_stack

STAGES = [('stack', 'Build the layer stack', 6), ('sentinel', 'Blank-cell sentinel test', 4),
          ('data', 'Labels, pseudo-absences and spatial blocks', 2),
          ('contacts', 'Contact influence zone: evidence test and impact (hard rock)', 2), ('features', 'Autoencoders', 4),
          ('cv', 'Nested spatial cross-validation', 58), ('select', 'Ensembles and model selection', 2),
          ('final', 'Final models on all data', 14), ('diagnostics', 'Validation diagnostics', 5),
          ('xai', 'Explainable AI (SHAP, LIME, counterfactuals, conformal)', 6),
          ('outputs', 'GIS layers, maps and report', 5)]


class Reporter:
    def __init__(self, progress=None, log=print, cancel=None):
        self._p, self.log, self._c = progress, log, cancel
        self.weights = {k: w for k, _, w in STAGES}; self.total = sum(self.weights.values())
        self.done = 0.0; self.stage = None; self.t0 = time.time(); self.times = {}

    def cancelled(self):
        return bool(self._c and self._c())

    def check(self):
        if self.cancelled():
            raise Cancelled

    def start(self, key):
        if self.stage:
            self.finish()
        self.stage = key; self._ts = time.time()
        self.emit(0.0)

    def finish(self):
        self.times[self.stage] = round(time.time() - self._ts, 1)
        self.done += self.weights[self.stage]; self.stage = None

    def emit(self, frac, msg=None):
        if self._p:
            p = (self.done + self.weights.get(self.stage, 0) * float(np.clip(frac, 0, 1))) / self.total
            self._p(self.stage, p, msg)


STAGES_LABEL = [(k, l) for k, l, _ in STAGES]


def resolve_workers(v):
    """Parallel workers: the number asked for, or (0 / blank) the processor cores minus one, at most 8."""
    import os
    try:
        n = int(float(v or 0))
    except (TypeError, ValueError):
        n = 0
    return n if n > 0 else max(1, min(8, (os.cpu_count() or 2) - 1))


class Heartbeat:
    """While a long stage runs, write a log line every `every` seconds and move the progress bar by the model fits
    made so far, so a long but healthy run never looks frozen (the per-task lines only appear when a whole outer
    task -- one optimiser search on one fold -- finishes, which can take many minutes on a large property)."""

    def __init__(self, R, log, what, n_tasks, expected_fits, every=60.0):
        import threading
        self.R, self.log, self.what, self.n_tasks = R, log, what, n_tasks
        self.expected = max(1, int(expected_fits)); self.every = every
        self.done = 0; self.t0 = time.time(); self.f0 = M.fits_done(); self.last_f = self.f0
        self._stop = threading.Event(); self._t = threading.Thread(target=self._loop, daemon=True, name='ap-heartbeat')

    def __enter__(self):
        self._t.start(); return self

    def __exit__(self, *a):
        self._stop.set(); self._t.join(timeout=5)

    def frac(self):
        fits = M.fits_done() - self.f0
        return min(0.99, max(self.done / max(self.n_tasks, 1), 0.98 * fits / self.expected))

    def _loop(self):
        while not self._stop.wait(self.every):
            fits = M.fits_done()
            el = int(time.time() - self.t0)
            self.log(f'  ... {self.what}: {self.done} of {self.n_tasks} tasks finished, {fits - self.f0:,} model fits '
                     f'so far ({fits - self.last_f:,} in the last {int(self.every)} s), {el // 3600} h {el % 3600 // 60:02d} min '
                     f'in this stage -- still working.')
            self.last_f = fits
            self.R.emit(self.frac(), f'{self.done} of {self.n_tasks} tasks, {fits - self.f0:,} model fits')


def sentinel_test(layers, params, epsg, pdir, work, alt_fill=-77777.0, log=print):
    """H4: rebuild the stack with a different fill value; the modelled values must be identical."""
    import rasterio
    alt = work / 'sentinel_check'
    build_stack(layers, params, epsg, pdir, alt, fill=alt_fill, log=lambda *a: None)
    with rasterio.open(work / 'input_stack.tif') as a, rasterio.open(alt / 'input_stack.tif') as b:
        A, B = a.read(), b.read()
    fa, fb = float(params['fill']), alt_fill
    ma, mb = np.all(A != fa, 0), np.all(B != fb, 0)
    same_mask = bool(np.array_equal(ma, mb))
    maxdiff = float(np.abs(A[:, ma] - B[:, ma]).max()) if same_mask and ma.any() else float('nan')
    shutil.rmtree(alt, ignore_errors=True)
    ok = same_mask and maxdiff < 1e-4
    res = dict(fill=fa, alternative_fill=fb, same_valid_mask=same_mask, max_abs_difference=maxdiff, passed=ok)
    log(f'Sentinel test: {"passed" if ok else "FAILED"} (mask identical: {same_mask}, max difference {maxdiff:.2e}).')
    return res


def _expected_fits(c, params, ik):
    """Model fits a candidate is expected to make (for the progress estimate)."""
    if c.startswith('opt:'):
        return (int(params.get('refine_budget') or params['budget']) if CV.is_race(params) else int(params['budget'])) * ik + 1
    if c.startswith('tuned:'):
        return int(params.get('race_trials') or 20) * ik + 1
    return ik + 1 if c.startswith('base:') else 0


def _finalists(entries, params):
    """entries: [(algo, race info, cfg)] of one fold (or the final models): {algo: tuned cfg} of the finalists."""
    from . import race
    infos = {a: i for a, i, _ in entries}
    keep = race.finalists(infos, int(params.get('race_finalists') or 3))
    cfgs = {a: c for a, _, c in entries}
    return {a: cfgs[a] for a in keep if cfgs.get(a)}


def _finalists_by_fold(res, params):
    by = {}
    for x in res:
        if x['cand'].startswith('tuned:') and x.get('race') and x.get('cfg'):
            by.setdefault((x['rep'], x['fold']), []).append((x['cand'][6:], x['race'], x['cfg']))
    return {k: _finalists(v, params) for k, v in by.items()}


def fit_diagnosis(row, best_outer, base_rate):
    """Under- / over-fitting flags of a leaderboard row from its training (resubstitution), inner-tuning and outer
    (held-out) PR-AUC. Rules, in order:
      underfit  the model does not fit its own training rows better than the best model predicts unseen ground
                (train PR-AUC < best outer PR-AUC), or it barely beats chance on its training rows
      overfit   the held-out score is clearly below the best (more than its own fold standard deviation) while the
                training score is far above the held-out score (gap > 0.25), or the tuning was optimistic: the inner
                score exceeds the held-out score by more than 0.10 (selection to noise in the inner folds)
      sound     otherwise."""
    tr, te, sd = row.get('train PR-AUC', np.nan), row.get('PR-AUC', np.nan), row.get('PR-AUC sd', np.nan)
    inner = row.get('inner', np.nan)
    if not np.isfinite(te):
        return dict(fit='n/a', why='')
    opt = inner - te if np.isfinite(inner) else np.nan
    if np.isfinite(tr) and (tr < best_outer - 1e-9 or tr < base_rate + 0.25 * (1 - base_rate)):
        return dict(fit='underfit', why=f'training PR-AUC {tr:.2f} is below the best held-out {best_outer:.2f}'
                    if tr < best_outer else f'training PR-AUC {tr:.2f} is close to chance ({base_rate:.2f})', optimism=opt)
    below = best_outer - te > (sd if np.isfinite(sd) else 0)
    if np.isfinite(tr) and below and tr - te > 0.25:
        return dict(fit='overfit', why=f'training {tr:.2f} vs held-out {te:.2f}', optimism=opt)
    if np.isfinite(opt) and opt > 0.10:
        return dict(fit='overfit', why=f'tuning optimism: inner {inner:.2f} vs held-out {te:.2f}', optimism=opt)
    return dict(fit='sound', why='', optimism=opt)


def _class_edges(params):
    from .. import catalog
    vh, h, m = (catalog.parse_number_list(params['class_shares']) + [5, 10, 15])[:3]
    return [1 - (vh + h + m) / 100, 1 - (vh + h) / 100, 1 - vh / 100], dict(vh=vh, h=h, m=m)


def run(run_dir: Path, layers: list, params: dict, epsg: int, pdir: Path, project_name: str = '',
        progress=None, log=print, cancel=None, run_id: str = '') -> dict:
    run_dir = Path(run_dir); work = run_dir / 'work'; work.mkdir(parents=True, exist_ok=True)
    from .. import catalog
    params = {**catalog.default_params(params.get('mode', 'alluvial')), **params}   # every key of the module's mode
    R = Reporter(progress, log, cancel)
    seed = int(params['seed']); workers = resolve_workers(params.get('workers'))
    warnings.filterwarnings('ignore')

    # ------------------------------------------------------------------ 1 stack
    R.start('stack')
    meta = build_stack(layers, params, epsg, pdir, work, log=log)
    R.check()
    # ------------------------------------------------------------------ 2 sentinel
    R.start('sentinel')
    sent = sentinel_test(layers, params, epsg, pdir, work, log=log)
    R.check()
    # ------------------------------------------------------------------ 3 data
    R.start('data')
    d = DATA.load(work, params, log=log)
    log(f'Labelled cells: {d.n_pos} positive, {d.n_neg} true negative, {d.n_pseudo} pseudo-absence.')
    # ------------------------------------------------------------------ 3b contact influence zone (hard rock)
    R.start('contacts')
    cz, cz_state = None, None
    if params.get('mode') == 'hardrock':
        from . import contacts as CZ
        try:
            folds0 = DATA.spatial_folds(d, np.arange(len(d.lab)), d.outer_k, seed + 1000)   # = repeat 1 of the CV
            cz, cz_state = CZ.assess(d, {**params, '_class_edges': _class_edges(params)[0]}, folds0, seed, log)
            if cz_state is not None:
                CZ.apply(d, cz_state, work, cz['adopted'])
                meta.update(evidence=d.meta.get('evidence', meta.get('evidence')),
                            evidence_labels=d.meta.get('evidence_labels', meta.get('evidence_labels')))
        except Exception as e:                                   # the default heuristics stay on any failure
            log(f'Contact influence zone test failed ({type(e).__name__}: {e}); the default heuristics are used.')
            cz = dict(mode=params.get('contact_zone', 'auto'), tested=False, adopted=False,
                      decision=f'The test failed ({type(e).__name__}: {e}); the default hard-rock heuristics are used.')
            cz_state = None
    R.check()
    # ------------------------------------------------------------------ 4 features
    R.start('features')
    if params['use_autoencoders']:
        F.train_autoencoders(d, int(params['n_autoencoders']), seed, cancel=R.cancelled, log=log)
    R.check()
    space = M.Space(d, params['algorithms'], params['use_autoencoders'], params['use_wofe_features'])

    # ------------------------------------------------------------------ 5 nested spatial CV
    R.start('cv')
    cands = CV.candidate_list(params, d)
    rows = np.arange(len(d.lab))
    folds = {r: DATA.spatial_folds(d, rows, d.outer_k, seed + 1000 * (r + 1)) for r in range(int(params['repeats']))}
    map_dir = work / 'cv_maps'; map_dir.mkdir(exist_ok=True)
    tasks = [(c, r, f, tr, te) for r in folds for f, (tr, te) in enumerate(folds[r]) for c in cands]
    tasks.sort(key=lambda t: (not t[0].startswith(('opt:', 'tuned:')), t[0] not in ('opt:CNN', 'tuned:CNN')))
    race_mode = CV.is_race(params)
    log(f'{len(cands)} candidates x {sum(len(v) for v in folds.values())} outer folds = {len(tasks)} outer tasks '
        f'on {workers} worker(s).')
    if race_mode:
        log(f'Fair race: each of {len(params["algorithms"])} algorithms gets {int(params["race_trials"])} tuning trials '
            f'(TPE with median pruning, the same inner folds' + (f', at most {float(params["race_minutes"]):g} min each'
            if float(params.get('race_minutes') or 0) > 0 else '') + f'); then the evolutionary optimisers refine the '
            f'{int(params["race_finalists"])} best of each fold for {int(params["refine_budget"])} evaluations, '
            f'warm-started from their tuned configurations. Both stages keep the least flexible configuration within one '
            f'standard error of the best, never one that scores below the starting configuration.')
    elif float(params.get('search_minutes') or 0) > 0:
        log(f'Each optimiser search stops after {float(params["search_minutes"]):g} min or {int(params["budget"])} '
            f'evaluations, whichever comes first.')
    res, errors = [], []
    ik = int(params['inner_folds'])
    expected = sum(_expected_fits(c, params, ik) for c, *_ in tasks)
    phases = ([[t for t in tasks if not t[0].startswith('opt:')], [t for t in tasks if t[0].startswith('opt:')]]
              if race_mode else [tasks])
    warm_by_fold = {}
    with ThreadPoolExecutor(workers) as ex, Heartbeat(R, log, 'cross-validation', len(tasks), expected) as hb:
        n_done = 0
        for ph, ptasks in enumerate(phases):
            if race_mode and ph == 1:
                warm_by_fold = _finalists_by_fold(res, params)
                for (r, f), w in sorted(warm_by_fold.items()):
                    log(f'  Finalists repeat {r + 1} fold {f + 1}: ' + ', '.join(w))
            futs = {ex.submit(CV.outer_task, d, space, c, r, f, tr, te, params, seed + 100 * r + f, R.cancelled, map_dir,
                              warm_by_fold.get((r, f))): (c, r, f) for c, r, f, tr, te in ptasks}
            for fu in as_completed(futs):
                n_done += 1; hb.done = n_done
                c, r, f = futs[fu]
                try:
                    x = fu.result(); res.append(x)
                    m = x['metrics']
                    extra = ''
                    if x.get('race'):
                        q = x['race']
                        extra = (f', {q["trials"]} trials ({q["pruned"]} pruned) in {q["seconds"]:g} s'
                                 + (', stopped by the time limit' if q['timed_out'] else ''))
                    log(f'  [{n_done}/{len(tasks)}] {CV.label(c)} repeat {r + 1} fold {f + 1}: PR-AUC {m["PR-AUC"]:.3f}, '
                        f'ROC-AUC {m["ROC-AUC"]:.3f}' + (f' ({x["cfg"]["algo"]})' if x['cfg'] else '') + extra
                        + (f', search stopped by the time limit after {x["evals"]} evaluations'
                           if x.get('timed_out') and not x.get('race') else ''))
                except Cancelled:
                    pass
                except Exception as e:                                   # one failed candidate never stops the run
                    errors.append(dict(cand=c, repeat=r, fold=f, error=f'{type(e).__name__}: {e}'))
                    log(f'  {CV.label(c)} repeat {r + 1} fold {f + 1} failed: {e}')
                R.emit(hb.frac(), f'Outer task {n_done} of {len(tasks)}')
                if R.cancelled():
                    for g in futs: g.cancel()
            if R.cancelled():
                break
    R.check()

    # ------------------------------------------------------------------ 6 ensembles and selection
    R.start('select')
    table = {}
    for x in res:
        table.setdefault(x['cand'], {})[(x['rep'], x['fold'])] = x['metrics']
    byfold = {}
    for x in res:
        byfold.setdefault((x['rep'], x['fold']), {})[x['cand']] = x
    ens_members = {}
    if params['ensembles']:
        tuned = [c for c in cands if c.startswith(('opt:', 'tuned:'))]
        defs = {'ens:all_tuned': lambda fx: [c for c in tuned if c in fx],
                'ens:top3_inner': lambda fx: [c for c, _ in sorted(((c, v['inner']) for c, v in fx.items()
                                                                     if np.isfinite(v['inner'] if v['inner'] is not None else np.nan)),
                                                                    key=lambda t: -t[1])[:3]],
                'ens:all': lambda fx: list(fx)}
        for key, (rep, fold) in [(k, rf) for k in defs for rf in byfold]:
            fx = byfold[(rep, fold)]; mem = defs[key](fx)
            if len(mem) < 2:
                continue
            S = np.mean([np.load(map_dir / f'{c.replace(":", "_")}_r{rep}_f{fold}.npy') for c in mem], 0)
            pct = CV.pct_rank(S); te = folds[rep][fold][1]
            m = CV.metrics(d.y[te], S[d.lab[te]], pct[d.lab[te]])
            table.setdefault(key, {})[(rep, fold)] = m
            ens_members.setdefault(key, {})[f'{rep}-{fold}'] = mem
            res.append(dict(cand=key, rep=rep, fold=fold, cfg=None, inner=np.nan, hist=[], trace=[], evals=0, te=te,
                            te_score=S[d.lab[te]], te_pct=pct[d.lab[te]], metrics=m, train_metrics={}))
            np.save(map_dir / f'{key.replace(":", "_")}_r{rep}_f{fold}.npy', pct.astype(np.float32))
    metric = params['selection_metric']
    board = []
    for c, tb in table.items():
        xs = [x for x in res if x['cand'] == c]
        row = dict(cand=c, label=CV.label(c), kind=c.split(':')[0] if ':' in c else 'knowledge', folds=len(tb))
        for k in CV.METRICS:
            v = np.array([m[k] for m in tb.values()], float)
            row[k] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            row[k + ' sd'] = float(np.nanstd(v)) if np.isfinite(v).any() else np.nan
        inn = [x['inner'] for x in xs if x['inner'] is not None and np.isfinite(x['inner'])]
        row['inner'] = float(np.mean(inn)) if inn else np.nan
        trn = [x['train_metrics'].get('PR-AUC', np.nan) for x in xs if x.get('train_metrics')]
        row['train PR-AUC'] = float(np.nanmean(trn)) if trn else np.nan
        row['gap'] = row['train PR-AUC'] - row['PR-AUC'] if np.isfinite(row['train PR-AUC']) else np.nan
        cf = [x['cfg'] for x in xs if x['cfg']]
        row['algorithms'] = sorted({q['algo'] for q in cf})
        row['mean_components'] = float(np.mean([q['ncomp'] for q in cf])) if cf else np.nan
        board.append(row)
    if not board:
        raise RuntimeError('No candidate finished the cross-validation: ' + '; '.join(e['error'] for e in errors[:3]))
    second = 'ROC-AUC' if metric != 'ROC-AUC' else 'PR-AUC'
    board.sort(key=lambda r: (-np.nan_to_num(r[metric], nan=-9), -np.nan_to_num(r[second], nan=-9),
                              np.nan_to_num(r['mean_components'], nan=0)))
    for i, r_ in enumerate(board):
        r_['rank'] = i + 1
    best_outer = float(np.nanmax([r_['PR-AUC'] for r_ in board]))
    for r_ in board:                                   # under- / over-fitting flags (see fit_diagnosis)
        q = fit_diagnosis(r_, best_outer, float(np.mean(d.y)))
        r_['fit'] = q['fit']; r_['fit_why'] = q.get('why', '')
        r_['optimism'] = q.get('optimism', np.nan)
    winner = board[0]['cand']
    stats = CV.compare(table, [r_['cand'] for r_ in board], metric, winner)
    stats_pr = CV.compare(table, [r_['cand'] for r_ in board], 'PR-AUC', winner) if metric != 'PR-AUC' else stats
    log(f'Winner by {metric}: {CV.label(winner)} ({board[0][metric]:.3f}).')
    best_single = next(r_['cand'] for r_ in board if r_['cand'].startswith(('opt:', 'base:', 'tuned:')))

    # ------------------------------------------------------------------ 7 final models on all labelled data
    R.start('final')
    need = [c for c in cands]
    final, final_err = {}, []
    final_params = dict(params, inner_folds=min(5, int(params['inner_folds']) + 1))
    allc = np.arange(len(d.cells))
    fik = int(final_params['inner_folds'])
    expected = sum(_expected_fits(c, params, fik) for c in need)
    fphases = ([[c for c in need if not c.startswith('opt:')], [c for c in need if c.startswith('opt:')]]
               if race_mode else [need])
    final_warm = None
    with ThreadPoolExecutor(workers) as ex, Heartbeat(R, log, 'final models', len(need), expected) as hb:
        n_done = 0
        for ph, pc in enumerate(fphases):
            if race_mode and ph == 1:
                final_warm = _finalists([(c[6:], v['race'], v['cfg']) for c, v in final.items()
                                         if c.startswith('tuned:') and v.get('race')], params)
                log('  Final finalists for the evolutionary refinement: ' + ', '.join(final_warm or ['none']))
            futs = {ex.submit(CV.run_candidate, d, space, c, rows, final_params, seed + 7, allc, R.cancelled,
                              bool(params.get('xai', True)), final_warm): c for c in pc}
            for fu in as_completed(futs):
                c = futs[fu]; n_done += 1; hb.done = n_done
                try:
                    x = fu.result(); x['pct'] = CV.pct_rank(x['scores']).astype(np.float32); final[c] = x
                    log(f'  Final {CV.label(c)}' + (f': {x["cfg"]["algo"]}, {x["cfg"]["ncomp"]} inputs, inner {x["inner"]:.3f}'
                                                     if x['cfg'] else ''))
                except Cancelled:
                    pass
                except Exception as e:
                    final_err.append(dict(cand=c, error=f'{type(e).__name__}: {e}')); log(f'  Final {c} failed: {e}')
                R.emit(hb.frac())
            if R.cancelled():
                break
    R.check()
    for key in ('ens:all_tuned', 'ens:top3_inner', 'ens:all'):
        if key not in table:
            continue
        if key == 'ens:all_tuned':
            mem = [c for c in final if c.startswith(('opt:', 'tuned:'))]
        elif key == 'ens:top3_inner':
            mem = [c for c, _ in sorted(((c, v['inner']) for c, v in final.items() if v['inner'] is not None
                                         and np.isfinite(v['inner'])), key=lambda t: -t[1])[:3]]
        else:
            mem = list(final)
        if len(mem) >= 2:
            S = np.mean([final[c]['pct'] for c in mem], 0)
            final[key] = dict(scores=S, pct=CV.pct_rank(S).astype(np.float32), cfg=None, inner=np.nan, hist=[],
                              trace=[], evals=0, members=mem)
    if winner not in final:                       # fall back to the best candidate that has a final model
        winner = next(r_['cand'] for r_ in board if r_['cand'] in final)
    W = final[winner]
    win_pct = W['pct'].astype(float)

    # ------------------------------------------------------------------ 8 diagnostics
    R.start('diagnostics')
    edges, shares = _class_edges(params)
    cls = 1 + np.searchsorted(np.array(edges), win_pct, side='right')
    diag = {}
    wx = [x for x in res if x['cand'] == winner]
    y_oof = np.concatenate([d.y[x['te']] for x in wx if x['rep'] == 0])
    s_oof = np.concatenate([x['te_pct'] for x in wx if x['rep'] == 0])
    diag['oof_curves'] = CV.roc_pr_curves(y_oof, s_oof)
    diag['prediction_rate'] = CV.rate_curve(np.concatenate([x['te_pct'][d.y[x['te']] == 1] for x in wx]))
    diag['success_rate'] = CV.rate_curve(win_pct[d.lab[d.y == 1]])
    pos_kinds = {}
    for kind in ('positive', 'negative', 'pseudo'):
        sel = d.kind == kind
        pos_kinds[kind] = np.bincount(cls[d.lab[sel]], minlength=5)[1:].tolist()
    diag['labels_by_class'] = pos_kinds
    thr = (shares['vh'] + shares['h']) / 100
    diag['confusion_oof'] = CV.confusion(y_oof, s_oof, thr)
    diag['confusion_resub'] = CV.confusion(d.y, win_pct[d.lab], thr)
    diag['class_area'] = {n: float(np.mean(cls == k) * 100) for k, n in zip((1, 2, 3, 4), ('Low', 'Moderate', 'High', 'Very High'))}
    # per-candidate pooled curves for the comparison charts
    diag['candidate_curves'] = {}
    for r_ in board[:10]:
        xs = [x for x in res if x['cand'] == r_['cand'] and x['rep'] == 0]
        yy = np.concatenate([d.y[x['te']] for x in xs]); ss = np.concatenate([x['te_pct'] for x in xs])
        cc = CV.roc_pr_curves(yy, ss, 60)
        cc['rate'] = CV.rate_curve(np.concatenate([x['te_pct'][d.y[x['te']] == 1] for x in xs]), 51)
        diag['candidate_curves'][r_['cand']] = cc
    # importance on the best single machine-learning model
    imp_cfg = final[best_single]['cfg'] if best_single in final else None
    if imp_cfg:
        log(f'Permutation importance for {CV.label(best_single)} ({imp_cfg["algo"]}).')
        diag['importance'] = dict(cand=best_single, algo=imp_cfg['algo'],
                                  rows=CV.permutation_importance(d, imp_cfg, folds[0], seed, 5 if len(d.lab) < 3000 else 3,
                                                                 R.cancelled))
    R.emit(.5)
    top_feats = [r_['feature'] for r_ in diag.get('importance', {}).get('rows', []) if r_['feature'] in d.names][:8]
    if len(top_feats) < 4:
        fallback = (('hardrock_score', 'dist_structure', 'dist_struct_contact', 'dist_contact', 'tpi_regional', 'rel_relief')
                    if params.get('mode') == 'hardrock' else
                    ('trap_score', 'dist_contact', 'log_spi', 'log_sti', 'hand', 'dist_stream'))
        top_feats = (top_feats + [n for n in fallback if n in d.names and n not in top_feats])[:8]
    diag['response'] = CV.response_curves(d, win_pct, top_feats)
    # uncertainty: disagreement between the top candidates and spread of the winner's fold models
    top_c = [r_['cand'] for r_ in board if r_['cand'] in final and not r_['cand'].startswith('ens:')][:5]
    agree_sd = np.std([final[c]['pct'] for c in top_c], 0) if len(top_c) >= 2 else np.zeros(len(d.cells))
    fm = [np.load(map_dir / f'{winner.replace(":", "_")}_r{r}_f{f}.npy') for r in folds for f in range(len(folds[r]))
          if (map_dir / f'{winner.replace(":", "_")}_r{r}_f{f}.npy').exists()]
    cv_sd = np.std(fm, 0) if len(fm) >= 2 else np.zeros(len(d.cells))
    nov_pct, _ = F.novelty(d, seed)
    extrap = F.extrapolation_distance(d)
    tabs_all = F.wofe_fit(d, d.lab[d.y == 1]) if d.ev else None
    wofe_post = F.wofe_posterior(d, tabs_all) if tabs_all else None
    diag['wofe_table'] = F.wofe_tables(d, tabs_all) if tabs_all else []
    diag['contact_buffers'] = F.contact_buffer_contrast(d, d.lab[d.y == 1])
    # how dynamic was the search: algorithms and layers chosen by the tuned searches
    tuned_cfgs = [x['cfg'] for x in res if x['cand'].startswith('opt:') and x['cfg']] + \
                 [v['cfg'] for k, v in final.items() if k.startswith('opt:') and v.get('cfg')]
    algo_freq = {}
    for q in tuned_cfgs:
        algo_freq[q['algo']] = algo_freq.get(q['algo'], 0) + 1
    layer_freq = {n: float(np.mean([q['mask'][i] for q in tuned_cfgs])) for i, n in enumerate(d.names)} if tuned_cfgs else {}
    diag['algorithm_choice'] = algo_freq
    diag['layer_selection'] = layer_freq
    diag['input_sets'] = {k: sum(1 for q in tuned_cfgs if q['inp'] == k) for k in M.INPUT_SETS}
    diag['wofe_used'] = sum(1 for q in tuned_cfgs if q['wofe'])
    conv = {}
    for x in res:
        if x['cand'].startswith('opt:') and x['hist']:
            conv.setdefault(x['cand'][4:], []).append(x['hist'])
    diag['convergence'] = {k: dict(mean=np.mean([h + [h[-1]] * (max(map(len, v)) - len(h)) for h in v], 0).tolist(),
                                   runs=[h[::max(1, len(h) // 60)] for h in v])
                           for k, v in conv.items()}
    diag['final_convergence'] = {k[4:]: v['hist'] for k, v in final.items() if k.startswith('opt:')}
    if race_mode:                                         # the fair race, per algorithm over the outer folds
        brow = {r_['cand']: r_ for r_ in board}
        fin_count = {}
        for w in warm_by_fold.values():
            for a_ in w:
                fin_count[a_] = fin_count.get(a_, 0) + 1
        rr = []
        for a_ in params['algorithms']:
            qs = [x['race'] for x in res if x['cand'] == f'tuned:{a_}' and x.get('race')]
            if not qs:
                continue
            b_ = brow.get(f'tuned:{a_}', {})
            rr.append(dict(algo=a_, folds=len(qs), trials=float(np.mean([q['trials'] for q in qs])),
                           pruned=float(np.mean([q['pruned'] for q in qs])),
                           seconds=float(np.mean([q['seconds'] for q in qs])),
                           timed_out=int(sum(q['timed_out'] for q in qs)),
                           inner=float(np.nanmean([q['chosen_inner'] for q in qs])),
                           best_inner=float(np.nanmean([q['best_inner'] for q in qs])),
                           default_inner=float(np.nanmean([q.get('default_inner', np.nan) for q in qs])),
                           within_1se=float(np.mean([q['within_1se'] for q in qs])),
                           outer=b_.get('PR-AUC', np.nan), outer_sd=b_.get('PR-AUC sd', np.nan),
                           roc=b_.get('ROC-AUC', np.nan), rank=b_.get('rank'), fit=b_.get('fit'), fit_why=b_.get('fit_why'),
                           finalist_folds=fin_count.get(a_, 0)))
        rr.sort(key=lambda t: -np.nan_to_num(t['outer'], nan=-9))
        diag['race'] = dict(rows=rr, sampler=next((x['race']['sampler'] for x in res if x.get('race')), ''),
                            trials=int(params['race_trials']), finalists=int(params['race_finalists']),
                            refine_budget=int(params['refine_budget']),
                            finalists_by_fold={f'{r + 1}-{f + 1}': list(w) for (r, f), w in sorted(warm_by_fold.items())},
                            final_finalists=list(final_warm or []))
    diag['sentinel'] = sent
    if cz is not None and cz_state is not None:                    # where the final prediction sits against the zone
        zone = cz_state['cls'] == 0; hi = cls >= 3; pz = zone[d.lab[d.y == 1]]
        cz['final'] = dict(zone_area_pct=float(100 * zone.mean()),
                           high_in_zone_pct=float(100 * zone[hi].mean()) if hi.any() else None,
                           zone_high_pct=float(100 * hi[zone].mean()) if zone.any() else None,
                           outside_high_pct=float(100 * hi[~zone].mean()) if (~zone).any() else None,
                           mean_pct_zone=float(win_pct[zone].mean()) if zone.any() else None,
                           mean_pct_outside=float(win_pct[~zone].mean()) if (~zone).any() else None,
                           positives_in_zone_pct=float(100 * pz.mean()) if len(pz) else None)
    R.emit(1)

    # ------------------------------------------------------------------ 9 explainable AI
    R.start('xai')
    xai_summary, xai_maps, xai_data = {}, {}, None
    if params.get('xai', True):
        from . import xai as X
        try:
            xai_summary, xai_maps, figd, explainers, players = X.run(d, final, winner, win_pct, res, folds, params, edges,
                                                                     seed, R.cancelled, log)
            xai_data = dict(fig=figd, explainers=explainers, players=players)
        except Exception as e:                                   # explanations never stop a finished model
            log(f'Explainable AI failed: {type(e).__name__}: {e}')
            xai_summary = dict(tasks=[], error=f'{type(e).__name__}: {e}')
    R.check()

    # ------------------------------------------------------------------ persist
    maps = dict(prospectivity=win_pct, prospect_class=cls.astype(float), score=np.asarray(W['scores'], float),
                agreement_sd=agree_sd, cv_sd=cv_sd, novelty=nov_pct, extrapolation=extrap)
    if wofe_post is not None:
        maps['wofe_posterior'] = wofe_post
    maps.update({k: np.asarray(v, float) for k, v in xai_maps.items()})
    cand_maps = {c: final[c]['pct'] for c in final}
    np.savez_compressed(work / 'final_maps.npz', **maps)
    np.savez_compressed(work / 'grid_index.npz', cells=d.cells, lab=d.lab, y=d.y)
    np.savez_compressed(work / 'candidate_maps.npz', **{c.replace(':', '_'): v for c, v in cand_maps.items()})
    slim = [{k: v for k, v in x.items() if k not in ('te_score',)} for x in res]
    with open(work / 'cv_results.pkl', 'wb') as fh:
        pickle.dump(dict(res=slim, folds=folds, board=board), fh)
    finals_info = {c: dict(cfg=v.get('cfg'), inner=v.get('inner'), members=v.get('members'), evals=v.get('evals', 0),
                           hyper=M.describe_hyper(v['cfg']['algo'], v['cfg']['h'], d.y) if v.get('cfg') else None,
                           columns=M.column_names(d, v['cfg']) if v.get('cfg') else None)
                   for c, v in final.items()}
    results = dict(project=project_name, winner=winner, winner_label=CV.label(winner), best_single=best_single,
                   selection_metric=metric, leaderboard=board, stats=stats, stats_pr=stats_pr,
                   finals=finals_info, ensembles=ens_members, data=DATA.summary(d), stack=meta,
                   ae_info=d.ae_info, class_edges=edges, class_shares=shares, diagnostics=diag,
                   cv_errors=errors, final_errors=final_err, candidates=cands,
                   folds={str(r): [dict(train=len(tr), test=len(te), test_pos=int(d.y[te].sum()))
                                   for tr, te in folds[r]] for r in folds},
                   fold_of_row={str(r): _fold_of_rows(folds[r], len(d.lab)) for r in folds},
                   fold_metrics=[dict(cand=x['cand'], rep=x['rep'], fold=x['fold'], inner=x['inner'],
                                      algo=x['cfg']['algo'] if x['cfg'] else None,
                                      ncomp=x['cfg']['ncomp'] if x['cfg'] else None, **x['metrics']) for x in res],
                   params=params, stage_times=R.times, xgboost_native=M.HAVE_XGB, xai=xai_summary,
                   contact_zone=cz)
    (work / 'results.json').write_text(json.dumps(_jsonable(results), indent=1), encoding='utf-8')

    # ------------------------------------------------------------------ 9 outputs
    R.start('outputs')
    from .. import outputs
    out = outputs.generate(run_dir, d, results, maps, cand_maps, params, log=log, progress=R.emit, xai=xai_data)
    for c in final.values():                                       # release the fitted models
        c.pop('model', None); c.pop('tabs', None)
    results['outputs'] = out
    (work / 'results.json').write_text(json.dumps(_jsonable(results), indent=1), encoding='utf-8')
    if params.get('write_report', True):
        from .. import report
        results['outputs']['reports'] = report.write(_jsonable(results), dict(id=run_id), run_dir / 'outputs', log=log)
    if (results.get('xai') or {}).get('tasks'):                 # the explanations as their own Word document
        from .. import xai_report
        fn = xai_report.write(_jsonable(results), dict(id=run_id), run_dir / 'outputs', log=log)
        if fn:
            results['outputs']['reports'] = list(results['outputs'].get('reports') or []) + [fn]
            log(f'Explainable-AI report written: report/{fn}.')
    for p in run_dir.glob('*.zip'):
        p.unlink()
    slug = 'hardrock_prospectivity' if params.get('mode') == 'hardrock' else 'alluvial_prospectivity'
    bz = outputs.bundle(run_dir, f'{slug}_{run_id or "run"}')
    results['outputs']['bundle'] = bz.name
    log(f'Outputs written: {len(out["rasters"])} rasters, {len(out["vectors"])} vector layers, {len(out["figures"])} figures, '
        f'{out["targets"]} priority targets; bundle {bz.name} ({bz.stat().st_size / 1e6:.1f} MB).')
    R.finish()
    results['stage_times'] = R.times
    (work / 'results.json').write_text(json.dumps(_jsonable(results), indent=1), encoding='utf-8')
    shutil.rmtree(map_dir, ignore_errors=True)
    return results


def _fold_of_rows(fl, n):
    f = -np.ones(n, int)
    for i, (_, te) in enumerate(fl):
        f[te] = i
    return f.tolist()


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k) if not isinstance(k, tuple) else '-'.join(map(str, k)): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o
