"""Fair race: every algorithm tuned with the same effort, then the best refined by the evolutionary optimisers.

Why. In the joint genome search (`models.Space`) the algorithm is one gene among 8 + n-layer genes, so the share
of evaluations each algorithm receives is decided by chance and by its first results: an algorithm that scores well
with random hyper-parameters (extremely randomised trees, random forests) collects the population early, while an
algorithm that needs a narrow region of its hyper-parameter space (boosting: learning rate x trees; RBF SVM: C x
gamma; neural networks: width x L2 x learning rate) may be evaluated two or three times and never tuned. A time
limit on the search makes this worse when the slow learners spend it. The race removes both effects.

Stage 1, per-algorithm studies. Each enabled algorithm gets its own Optuna study (Akiba et al. 2019) with the same
number of trials and the same time cap, on the same inner spatial folds:
  sampler   TPE (Bergstra et al. 2011), multivariate, seeded; the library-default configuration is trial 0, so a
            tuned model is never worse on the inner folds than the untuned one (guards against under-tuning)
  space     only the genes the algorithm reads (`models.ACTIVE_GENES`), the input set (raw layers, autoencoder
            latent, both) and the weights-of-evidence features; every layer is used (layer selection is left to
            stage 2)
  pruning   median rule after the first inner fold (a trial below the median of earlier trials at the same fold
            stops), which saves most of the cost of poor trials without seeing other data
  choice    one-standard-error rule: among the completed trials within one standard error (over the inner folds)
            of the best, and no worse than the library defaults, the least flexible configuration
            (`models.capacity`) is kept. This counters the selection
            optimism that grows with the number of trials (Cawley & Talbot 2010) and prefers the simpler model when
            the data cannot tell the difference (Breiman et al. 1984; Hastie et al. 2009)
Each tuned algorithm is a candidate of its own ('tuned:<algorithm>') and is scored on the outer folds like every
other candidate, so the leaderboard shows how each algorithm does when properly tuned.

Stage 2, evolutionary refinement. The evolutionary optimisers (DE, PSO, GA, Wildcat, DogMating) search the genome
restricted to the finalists (the algorithms with the best stage-1 lower bound, mean - SE) and start from their tuned
configurations (warm start); they now also select layers, autoencoder variants and features. Their result is again
chosen by the one-standard-error rule.

Nothing here sees the outer test fold: stage 1 and stage 2 use the outer training rows only, so the outer scores stay
an honest estimate of the whole procedure (nested cross-validation; Varma & Simon 2006).
"""
from __future__ import annotations

import time
import warnings

import numpy as np

from . import models as M
from .data import spatial_folds

try:
    import optuna
    HAVE_OPTUNA = True
except Exception:                                   # pragma: no cover - the race falls back to seeded random search
    optuna = None
    HAVE_OPTUNA = False


def one_se_pick(entries, floor=None):
    """entries: list of (score, se, cfg). The least flexible configuration whose score is within one standard error
    of the best, and not below `floor` (the score of the configuration the search started from: the library defaults
    in stage 1, the tuned configurations in stage 2), so the rule can trade flexibility for simplicity but never pick
    a configuration that fits the inner folds worse than the starting point (no under-fitting by the rule itself).
    Returns (score, se, cfg, n_within)."""
    ok = [e for e in entries if e[2] is not None and np.isfinite(e[0])]
    if not ok:
        return None
    best = max(ok, key=lambda e: e[0])
    lim = best[0] - (best[1] if np.isfinite(best[1]) else 0.0)
    if floor is not None and np.isfinite(floor):
        lim = max(lim, min(float(floor), best[0]))
    within = [e for e in ok if e[0] >= lim]
    pick = min(within, key=lambda e: (M.capacity(e[2]), -e[0]))
    return pick[0], pick[1], pick[2], len(within)


def _cfg(space, algo, h, inp, ae, wofe):
    cfg = dict(algo=algo, h=[round(float(v), 3) for v in h], inp=inp, ae=int(ae), wofe=bool(wofe),
               mask=[True] * space.d.nfeat)
    cfg['ncomp'] = M.ncomp(space.d, cfg)
    return cfg


def _fold_scores(d, cfg, folds, seed, report=None):
    from sklearn.metrics import average_precision_score
    aps = []
    for i, (tr, te) in enumerate(folds):
        try:
            aps.append(float(average_precision_score(d.y[te], M.fit_predict(d, cfg, tr, d.lab[te], seed))))
        except Exception:                                   # a numerically failed fit scores zero
            aps.append(0.0)
        if report is not None:
            report(float(np.mean(aps)), i)
    return aps


def _se(aps):
    return float(np.std(aps, ddof=1) / np.sqrt(len(aps))) if len(aps) > 1 else 0.0


def study_algorithm(d, space, algo, rows, params, seed, cancel=None):
    """Stage 1 for one algorithm on labelled rows `rows`. Returns the chosen configuration and the study record."""
    folds = spatial_folds(d, rows, int(params['inner_folds']), seed)
    n_trials = max(2, int(params.get('race_trials') or 20))
    mins = float(params.get('race_minutes') or 0)
    # no per-component penalty here: every layer is used in stage 1, and a penalty would push the study towards the
    # smallest input sets (autoencoder codes alone), which carry less information - under-fitting, not parsimony.
    # Over-fitting is guarded by the one-standard-error rule; layer selection is left to stage 2.
    active = M.ACTIVE_GENES.get(algo, (0, 1, 2, 3))
    base = space.baseline(algo)
    inps = M.INPUT_SETS if (space.use_ae and algo != 'CNN') else ['raw']
    use_w = space.use_wofe and algo != 'CNN'
    nae = max(len(space.d.Z), 1) if space.use_ae else 1
    entries, trace, hist = [], [], []
    start = {}                                                  # score of the library defaults (trial 0)
    t0 = time.time(); n_pruned = 0; timed_out = False

    def record(score, se, cfg):
        entries.append((score, se, cfg)); trace.append(score)
        hist.append(max(hist[-1], score) if hist else score)

    if HAVE_OPTUNA:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')                     # TPE multivariate is flagged experimental
            sampler = optuna.samplers.TPESampler(seed=int(seed) % (2 ** 31), multivariate=True,
                                                 n_startup_trials=max(4, n_trials // 3))
            pruner = optuna.pruners.MedianPruner(n_startup_trials=max(4, n_trials // 4), n_warmup_steps=0)
            study = optuna.create_study(direction='maximize', sampler=sampler, pruner=pruner)
        p0 = {f'h{i}': float(base['h'][i]) for i in active}
        p0.update(inp='raw')
        if use_w:
            p0['wofe'] = False
        study.enqueue_trial(p0)                                 # the library defaults are always tried first

        def objective(trial):
            h = list(base['h'])
            for i in active:
                h[i] = trial.suggest_float(f'h{i}', 0.0, 1.0)
            inp = trial.suggest_categorical('inp', inps)
            ae = trial.suggest_int('ae', 0, nae - 1) if 'latent' in inp else 0
            wofe = trial.suggest_categorical('wofe', [False, True]) if use_w else False
            cfg = _cfg(space, algo, h, inp, ae, wofe)

            def rep(v, i):
                trial.report(v, i)
                if i < len(folds) - 1 and trial.should_prune():
                    raise optuna.TrialPruned()
            aps = _fold_scores(d, cfg, folds, seed, rep)
            score = float(np.mean(aps))
            record(score, _se(aps), cfg)
            if trial.number == 0:
                start['default'] = score
            return score

        def stop(st, tr):
            if cancel is not None and cancel():
                st.stop()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            study.optimize(objective, n_trials=n_trials, timeout=60 * mins if mins > 0 else None, callbacks=[stop],
                           catch=(Exception,), gc_after_trial=False)
        states = [t.state for t in study.trials]
        n_pruned = sum(1 for s in states if s == optuna.trial.TrialState.PRUNED)
        n_done = len(study.trials)
        timed_out = mins > 0 and n_done < n_trials and not (cancel is not None and cancel())
        sampler_name = 'TPE (Optuna ' + optuna.__version__ + ')'
    else:                                                       # seeded random search with the same budget
        rng = np.random.default_rng(seed)
        deadline = time.time() + 60 * mins if mins > 0 else None
        n_done = 0
        for k in range(n_trials):
            if (cancel is not None and cancel()) or (deadline and k and time.time() > deadline):
                timed_out = bool(deadline and time.time() > deadline)
                break
            h = list(base['h'])
            if k:
                for i in active:
                    h[i] = float(rng.random())
            inp = 'raw' if k == 0 else inps[int(rng.integers(len(inps)))]
            cfg = _cfg(space, algo, h, inp, int(rng.integers(nae)) if 'latent' in inp else 0,
                       bool(k and use_w and rng.random() > .5))
            aps = _fold_scores(d, cfg, folds, seed)
            record(float(np.mean(aps)), _se(aps), cfg)
            if k == 0:
                start['default'] = float(np.mean(aps))
            n_done += 1
        sampler_name = 'random search (Optuna not installed)'
    pick = one_se_pick(entries, floor=start.get('default'))
    if pick is None:                                            # every trial failed: the untuned defaults
        cfg = base; score, se, n_within = np.nan, np.nan, 0
    else:
        score, se, cfg, n_within = pick
    best = max((e[0] for e in entries), default=np.nan)
    info = dict(algo=algo, sampler=sampler_name, trials=int(n_done), completed=len(entries), pruned=int(n_pruned),
                timed_out=bool(timed_out), seconds=round(time.time() - t0, 1), best_inner=float(best),
                default_inner=float(start.get('default', np.nan)),
                chosen_inner=float(score), chosen_se=float(se), within_1se=int(n_within),
                lower_bound=float(score - se) if np.isfinite(score) and np.isfinite(se) else np.nan,
                capacity=round(M.capacity(cfg), 3))
    return cfg, info, hist, trace


def finalists(fold_infos, k):
    """The k algorithms with the highest lower bound (chosen inner score minus its standard error)."""
    ok = [(a, i) for a, i in fold_infos.items() if i and np.isfinite(i.get('lower_bound', np.nan))]
    ok.sort(key=lambda t: -t[1]['lower_bound'])
    return [a for a, _ in ok[:max(1, int(k))]]
