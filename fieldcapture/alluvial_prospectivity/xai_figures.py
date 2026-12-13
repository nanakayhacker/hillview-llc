"""PNG figures of the explainable-AI stage: SHAP (beeswarm, importance, dependence, waterfalls, decision, map), LIME,
counterfactuals, conformal prediction, ensemble members and the grade regression."""
from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np

from .figures import GRID, INK, MUTED, _decorate, _extent, _img, _style

UP, DOWN, NEUTRAL = '#c0392b', '#2471a3', '#8c8c8c'
SET_COLORS = {0: '#969696', 1: '#9ecae1', 2: '#fdd49e', 3: '#cb181d'}
SET_NAMES = {0: 'Empty (unlike both)', 1: 'Background only', 2: 'Uncertain (both)', 3: 'Prospective only'}


def _w(s, n=34):
    return '\n'.join(textwrap.wrap(str(s), n)) or str(s)


def _short(s, n=30):
    s = str(s); return s if len(s) <= n else s[:n - 1] + '…'


def _norm_rank(v):
    from scipy.stats import rankdata
    v = np.asarray(v, float)
    if len(v) < 2 or np.all(v == v[0]):
        return np.full(len(v), .5)
    return (rankdata(v) - 1) / (len(v) - 1)


def make_all(folder, d, results, xai, maps, targets=None, log=print):
    plt = _style()
    folder = Path(folder); made = []
    X = results.get('xai') or {}

    def save(fig, name, caption):
        fig.savefig(folder / name, dpi=140); plt.close(fig); made.append(dict(file=name, caption=caption))
    for task, pre in (('classification', 'xai_'), ('regression', 'xai_grade_')):
        S = X.get(task); A = (xai or {}).get('fig', {}).get(task)
        if not S or A is None:
            continue
        unit = 'percentile' if task == 'classification' else (S.get('unit') or 'grade')
        what = 'prospectivity percentile' if task == 'classification' else f'predicted {unit}'
        names = [p['player'] for p in X['players']]
        S = dict(S, players=X['players'], category_labels=X.get('category_labels') or {})
        A = dict(A, map_bg=maps.get('prospectivity'))
        try:
            _shap_figs(plt, save, d, S, A, names, pre, what, task)
        except Exception as e:
            log(f'XAI SHAP figures ({task}) failed: {type(e).__name__}: {e}')
        try:
            _case_figs(plt, save, S, names, pre, what, task)
        except Exception as e:
            log(f'XAI case figures ({task}) failed: {type(e).__name__}: {e}')
    try:
        if X.get('classification'):
            _conformal_figs(plt, save, d, X['classification'], maps)
    except Exception as e:
        log(f'XAI conformal figures failed: {type(e).__name__}: {e}')
    try:
        if X.get('regression') and (xai or {}).get('fig', {}).get('regression') is not None:
            _grade_figs(plt, save, d, X['regression'], xai['fig']['regression'], maps)
    except Exception as e:
        log(f'XAI grade figures failed: {type(e).__name__}: {e}')
    return made


# ------------------------------------------------------------------------------------------------ SHAP
def _shap_figs(plt, save, d, S, A, names, pre, what, task):
    phi, vals, glob = np.asarray(A['phi']), np.asarray(A['vals']), np.asarray(A['glob'])
    if not len(phi):
        return
    imp = np.abs(phi).mean(0); order = np.argsort(-imp); top = order[:min(20, len(order))]
    cat = {p['player']: p['kind'] in ('lith', 'ev') for p in (S.get('players') or [])}
    label = 'Prospectivity' if task == 'classification' else 'Grade'
    # beeswarm
    fig, ax = plt.subplots(figsize=(9, .38 * len(top) + 1.6))
    rng = np.random.default_rng(0)
    for row, p in enumerate(top[::-1]):
        x = phi[:, p]; c = _norm_rank(vals[:, p])
        h, edges = np.histogram(x, bins=40); b = np.clip(np.digitize(x, edges) - 1, 0, 39)
        jit = (rng.random(len(x)) - .5) * .7 * h[b] / max(h.max(), 1)
        sc = ax.scatter(x, row + jit, c=c, cmap='coolwarm', vmin=0, vmax=1, s=9, alpha=.85, lw=0)
    ax.axvline(0, color=MUTED, lw=.8)
    ax.set_yticks(range(len(top))); ax.set_yticklabels([_short(names[p], 38) for p in top[::-1]], fontsize=7)
    ax.set_xlabel(f'SHAP value: change in {what}'); ax.grid(axis='x', color=GRID)
    cb = fig.colorbar(sc, ax=ax, shrink=.6, pad=.01); cb.set_ticks([0, 1]); cb.set_ticklabels(['low', 'high']); cb.set_label('Layer value')
    ax.set_title(f'{label} SHAP summary: {len(phi)} cells, base value {S["base_value"]:.3g}', loc='left')
    save(fig, f'{pre}shap_beeswarm.png', f'SHAP summary ({task}): each dot is a cell; its position is how much that layer '
                                         f'moved the {what} away from the property average, its colour the layer value.')
    # importance bar with direction
    fig, ax = plt.subplots(figsize=(8, .32 * len(top) + 1.4))
    dirs = {r['player']: r.get('direction') for r in S['importance']}
    cols = []
    for p in top[::-1]:
        dv = dirs.get(names[p]); dv = np.nan if dv is None else dv
        cols.append(NEUTRAL if cat.get(names[p]) or not np.isfinite(dv) or abs(dv) < .3 else (UP if dv > 0 else DOWN))
    ax.barh(range(len(top)), imp[top[::-1]], color=cols)
    ax.set_yticks(range(len(top))); ax.set_yticklabels([_short(names[p], 38) for p in top[::-1]], fontsize=7)
    ax.set_xlabel(f'Mean |SHAP| ({what})'); ax.grid(axis='x', color=GRID)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=UP, label='higher values raise it'), Patch(color=DOWN, label='lower values raise it'),
                       Patch(color=NEUTRAL, label='mixed / categorical')], fontsize=7, loc='lower right')
    ax.set_title(f'{label}: global importance of each layer (SHAP)', loc='left')
    save(fig, f'{pre}shap_importance.png', f'Global SHAP importance ({task}) with the direction of each layer\'s effect.')
    # dependence plots
    k = min(6, len(order)); fig, axs = plt.subplots(2, 3, figsize=(13, 7.5), squeeze=False)
    from .engine.xai import interaction_partner
    for ax, p in zip(axs.ravel(), order[:k]):
        q = interaction_partner(phi[:, p], vals, p)
        if cat.get(names[p]):
            cats = np.unique(vals[:, p])
            data = [phi[vals[:, p] == c, p] for c in cats]
            ax.boxplot(data, widths=.6, showfliers=False)
            for i, dv in enumerate(data):
                ax.scatter(np.full(len(dv), i + 1) + (rng.random(len(dv)) - .5) * .3, dv, s=6, color=UP, alpha=.5, lw=0)
            labs = _cat_labels(S, names[p], cats)
            ax.set_xticks(range(1, len(cats) + 1)); ax.set_xticklabels([_short(l, 12) for l in labs], rotation=40, fontsize=7)
        else:
            c = _norm_rank(vals[:, q]) if q is not None else 'k'
            ax.scatter(vals[:, p], phi[:, p], c=c, cmap='coolwarm', s=9, lw=0, alpha=.85)
            ax.set_xlabel(_short(_rep(S, names[p]), 40), fontsize=8)
        ax.axhline(0, color=MUTED, lw=.8); ax.grid(color=GRID)
        ax.set_title(_w(names[p], 40), fontsize=8, loc='left')
        ax.set_ylabel('SHAP', fontsize=8)
        if q is not None and not cat.get(names[p]):
            ax.text(.99, .02, f'colour: {_short(names[q], 26)}', transform=ax.transAxes, ha='right', fontsize=6, color=MUTED)
    for ax in axs.ravel()[k:]:
        ax.axis('off')
    fig.suptitle(f'{label}: SHAP dependence of the six most important layers (how the effect changes with the value)',
                 fontsize=10, x=.01, ha='left'); fig.tight_layout()
    save(fig, f'{pre}shap_dependence.png', f'SHAP dependence ({task}): the effect of each layer against its value; colour '
                                           f'is the layer it interacts with most.')
    # SHAP on the map: dominant driver of each explained cell
    if len(glob):
        dom = np.argmax(np.abs(phi), 1); dn = np.unique(dom, return_counts=True)
        keep = [p for p, _ in sorted(zip(*dn), key=lambda t: -t[1])][:9]
        cm = plt.get_cmap('tab10')
        fig, ax = plt.subplots(figsize=(8.5, 7.5))
        bgv = np.asarray(A.get('map_bg')) if A.get('map_bg') is not None else None
        if bgv is not None:
            ax.imshow(_img(d, bgv), extent=_extent(d), cmap='Greys', vmin=0, vmax=1.4, alpha=.6, interpolation='nearest')
        for i, p in enumerate(keep):
            s_ = dom == p
            ax.scatter(*d.xy[glob[s_]].T, s=10 + 120 * np.abs(phi[s_, p]) / max(np.abs(phi).max(), 1e-9), color=cm(i),
                       edgecolors='k', lw=.2, label=_short(names[p], 30))
        o = ~np.isin(dom, keep)
        if o.any():
            ax.scatter(*d.xy[glob[o]].T, s=8, color='#cccccc', edgecolors='k', lw=.2, label='other')
        ax.legend(fontsize=6.5, loc='lower right', title='Strongest driver', title_fontsize=7, framealpha=.9)
        _decorate(ax, d, f'{label}: the layer that drives each explained cell most (size = its |SHAP|)')
        save(fig, f'{pre}shap_map.png', f'Spatial pattern of the strongest SHAP driver ({task}).')
    # ensemble members
    mi = S.get('member_importance') or {}
    if mi and all(len(v) for v in mi.values()) and len(mi) >= 2:
        Mx = np.array([mi[m] for m in mi]); Mx = Mx / np.maximum(Mx.sum(1, keepdims=True), 1e-12)
        o2 = np.argsort(-Mx.mean(0))[:min(15, Mx.shape[1])]
        fig, ax = plt.subplots(figsize=(1.1 + .55 * len(o2), .45 * len(mi) + 2.4))
        im = ax.imshow(Mx[:, o2] * 100, cmap='YlOrRd', aspect='auto')
        ax.set_xticks(range(len(o2))); ax.set_xticklabels([_short(names[p], 22) for p in o2], rotation=60, ha='right', fontsize=7)
        from .engine.cv import label as clab
        ax.set_yticks(range(len(mi))); ax.set_yticklabels([clab(m) for m in mi], fontsize=7)
        for i in range(Mx.shape[0]):
            for j, p in enumerate(o2):
                ax.text(j, i, f'{Mx[i, p] * 100:.0f}', ha='center', va='center', fontsize=6)
        fig.colorbar(im, ax=ax, shrink=.8, label='% of the member\'s total |SHAP|')
        ax.set_title('How each ensemble member uses the layers (share of mean |SHAP|)', loc='left')
        save(fig, 'xai_ensemble_members.png', 'SHAP importance of every model in the selected ensemble.')


def _rep(S, player):
    for p in S.get('players') or []:
        if p['player'] == player:
            return p['layers'].split(', ')[0]
    return player


def _cat_labels(S, player, cats):
    lab = (S.get('category_labels') or {}).get(player) or {}
    return [lab.get(str(int(c)), str(int(c))) for c in cats]


# ------------------------------------------------------------------------------------------------ cases
def _case_figs(plt, save, S, names, pre, what, task):
    cases = [c for c in S.get('cases') or [] if 'shap' in c]
    if not cases:
        return
    n = len(cases); cols = 3; rows = int(np.ceil(n / cols))
    label = 'Prospectivity' if task == 'classification' else 'Grade'
    # waterfalls
    fig, axs = plt.subplots(rows, cols, figsize=(15, 4.4 * rows), squeeze=False)
    for ax, c in zip(axs.ravel(), cases):
        phi = np.asarray(c['shap']); o = np.argsort(-np.abs(phi)); top = o[:8]; rest = phi[o[8:]].sum()
        items = [(names[p], phi[p]) for p in top] + ([(f'{len(o) - 8} other layers', rest)] if len(o) > 8 else [])
        x = S['base_value']; ys = range(len(items))[::-1]
        path = S['base_value'] + np.r_[0, np.cumsum([v for _, v in items])]
        lo, hi = min(path.min(), c['f']), max(path.max(), c['f']); pad = .18 * max(hi - lo, 1e-9)
        ax.set_xlim(lo - pad, hi + pad)
        for y, (nm, v) in zip(ys, items):
            ax.barh(y, v, left=x, color=UP if v > 0 else DOWN, height=.7)
            ax.text(x + v + (.01 if v >= 0 else -.01) * (hi - lo + 1e-9), y, f'{v:+.3g}', va='center',
                    ha='left' if v >= 0 else 'right', fontsize=6.5)
            x += v
        ax.axvline(S['base_value'], color=MUTED, ls=':', lw=.8); ax.axvline(c['f'], color=INK, lw=1)
        ax.set_yticks(list(ys)); ax.set_yticklabels([_short(nm, 30) for nm, _ in items], fontsize=7)
        extra = f' ({c["class"]})' if c.get('class') else (f', measured {c["measured"]:.3g}' if c.get('measured') is not None else '')
        ax.set_title(_w(f'{c["case"]}: {c["f"]:.3g}{extra}', 52), fontsize=8, loc='left')
        ax.set_xlabel(f'{what}  (base {S["base_value"]:.3g} → {c["f"]:.3g})', fontsize=7); ax.grid(axis='x', color=GRID)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    fig.suptitle(f'{label}: SHAP waterfalls -- how each layer moves the cell from the property average to its prediction',
                 fontsize=10, x=.01, ha='left'); fig.tight_layout()
    save(fig, f'{pre}shap_waterfalls.png', f'SHAP waterfall of every explained cell ({task}).')
    # decision plot
    imp = np.abs(np.array([c['shap'] for c in cases])).mean(0); o = np.argsort(-imp)[:min(15, len(imp))]
    fig, ax = plt.subplots(figsize=(8, .32 * len(o) + 2))
    cm = plt.get_cmap('tab10')
    for i, c in enumerate(cases):
        phi = np.asarray(c['shap']); rest = phi.sum() - phi[o].sum()
        path = S['base_value'] + rest + np.r_[0, np.cumsum(phi[o[::-1]])]
        ax.plot(path, np.arange(len(o) + 1), '-o', ms=2.5, color=cm(i % 10), label=_short(c['case'], 40))
    ax.set_yticks(np.arange(1, len(o) + 1)); ax.set_yticklabels([_short(names[p], 30) for p in o[::-1]], fontsize=7)
    ax.axvline(S['base_value'], color=MUTED, ls=':', lw=.8); ax.grid(color=GRID)
    ax.set_xlabel(what); ax.legend(fontsize=6.5, loc='best')
    ax.set_title(f'{label}: SHAP decision plot of the explained cells (read upwards)', loc='left')
    save(fig, f'{pre}shap_decision.png', f'SHAP decision plot ({task}): the path of each explained cell from the base '
                                         f'value to its prediction, layer by layer.')
    # LIME
    fig, axs = plt.subplots(rows, cols, figsize=(15, 4 * rows), squeeze=False)
    for ax, c in zip(axs.ravel(), cases):
        L = c.get('lime') or {}; rr = (L.get('rows') or [])[:8][::-1]
        ax.barh(range(len(rr)), [r['weight'] for r in rr], color=[UP if r['weight'] > 0 else DOWN for r in rr])
        ax.set_yticks(range(len(rr))); ax.set_yticklabels([_short(r['condition'], 42) for r in rr], fontsize=6.5)
        ax.axvline(0, color=MUTED, lw=.8); ax.grid(axis='x', color=GRID)
        ax.set_title(_w(f'{c["case"]}: model {L.get("model_pred", np.nan):.3g}, local surrogate {L.get("local_pred", np.nan):.3g}, '
                        f'R² {L.get("r2", np.nan):.2f}', 56), fontsize=8, loc='left')
        ax.set_xlabel(f'LIME weight ({what})', fontsize=7)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    fig.suptitle(f'{label}: LIME -- the conditions of each cell that push its prediction up (red) or down (blue)',
                 fontsize=10, x=.01, ha='left'); fig.tight_layout()
    save(fig, f'{pre}lime.png', f'LIME local explanations ({task}).')
    # counterfactuals
    fig, axs = plt.subplots(rows, cols, figsize=(15, 2.7 * rows), squeeze=False)
    for ax, c in zip(axs.ravel(), cases):
        cf = c.get('counterfactual') or {}; sols = cf.get('found') or []
        best = sols[0] if sols else cf.get('closest')
        ax.axis('off')
        tgt = cf.get('target', np.nan)
        head = (f'{c["case"]}\nnow {cf.get("f_before", np.nan):.3g}; goal: {"reach" if cf.get("direction") == "raise" else "fall below"} '
                f'{tgt:.3g}')
        ax.text(0, 1, head, fontsize=8, fontweight='bold', va='top', transform=ax.transAxes)
        if not best:
            ax.text(0, .7, 'No counterfactual found.', fontsize=8, transform=ax.transAxes); continue
        y = .74
        tag = 'Fewest changes' if sols else 'Not reached; closest attempt'
        ax.text(0, y, f'{tag}: {best["n_changes"]} layer(s) -> {best["f_after"]:.3g}'
                      + (f' ({best.get("class_after")})' if best.get('class_after') else ''), fontsize=7.5,
                color=UP if sols else MUTED, transform=ax.transAxes, va='top'); y -= .12
        for ch in best['changes'][:6]:
            ax.text(.02, y, _w(f'• {ch["before"]}  →  {ch["after"].split(" = ", 1)[-1]}', 70), fontsize=7, va='top',
                    transform=ax.transAxes); y -= .1 * (1 + _w(ch['before'], 70).count('\n'))
        ax.text(0, max(y - .02, .0), f'Analogue cell: {best["analogue_x"]:.0f} E, {best["analogue_y"]:.0f} N'
                                + (f'   (+{len(sols) - 1} other option(s))' if len(sols) > 1 else ''),
                fontsize=6.5, color=MUTED, transform=ax.transAxes)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    fig.suptitle(f'{label}: counterfactuals -- the fewest layer changes that move each cell across the class edge',
                 fontsize=10, x=.01, ha='left'); fig.tight_layout()
    save(fig, f'{pre}counterfactuals.png', f'Counterfactual explanations ({task}); the new values are copied from a real '
                                           f'analogue cell.')


# ------------------------------------------------------------------------------------------------ conformal
def _conformal_figs(plt, save, d, S, maps):
    C = S.get('conformal') or {}
    cov = C.get('coverage') or []
    if not cov:
        return
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    lv = [r['confidence'] * 100 for r in cov]
    axs[0].plot([45, 100], [45, 100], ':', color=MUTED, label='ideal')
    axs[0].plot(lv, [100 * (r['coverage_positive'] or np.nan) for r in cov], 'o-', color=UP, label='positives')
    axs[0].plot(lv, [100 * (r['coverage_background'] or np.nan) for r in cov], 's-', color=DOWN, label='background')
    axs[0].set(xlabel='Nominal confidence (%)', ylabel='Empirical coverage on held-out folds (%)', title='Conformal coverage')
    axs[0].legend(fontsize=7); axs[0].grid(color=GRID)
    axs[1].plot(lv, [r['mean_set_size'] for r in cov], 'o-', color=INK, label='mean set size')
    axs[1].plot(lv, [r['singleton_share'] for r in cov], 's--', color='#2ca02c', label='share of single-class sets')
    axs[1].set(xlabel='Nominal confidence (%)', title='Efficiency of the prediction sets'); axs[1].legend(fontsize=7)
    axs[1].grid(color=GRID)
    bc = C.get('sets_by_class') or {}
    order = ['Low', 'Moderate', 'High', 'Very High']; left = np.zeros(4)
    for k in (3, 2, 1, 0):
        v = np.array([bc.get(o, {}).get(SET_NAMES[k], 0) for o in order])
        axs[2].barh(range(4), v, left=left, color=SET_COLORS[k], edgecolor='#999', lw=.4, label=SET_NAMES[k]); left += v
    axs[2].set_yticks(range(4)); axs[2].set_yticklabels(order)
    axs[2].set(xlabel='% of the class area', title=f'Prediction sets at {C["confidence"] * 100:.0f}% by prospectivity class')
    axs[2].legend(fontsize=6.5, loc='lower right')
    fig.tight_layout()
    save(fig, 'xai_conformal.png', 'Conformal prediction: coverage checked on held-out spatial folds, set efficiency, and '
                                   'the prediction sets inside each prospectivity class.')
    if 'conformal_set' in maps:
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        fig, axs = plt.subplots(1, 2, figsize=(15, 6.8))
        axs[0].imshow(_img(d, maps['conformal_set']), extent=_extent(d), cmap=ListedColormap([SET_COLORS[k] for k in range(4)]),
                      vmin=-.5, vmax=3.5, interpolation='nearest')
        axs[0].legend(handles=[Patch(facecolor=SET_COLORS[k], edgecolor='#999', label=SET_NAMES[k]) for k in (3, 2, 1, 0)],
                      fontsize=7, loc='lower right')
        _decorate(axs[0], d, f'Conformal prediction sets at {C["confidence"] * 100:.0f}% confidence')
        im = axs[1].imshow(_img(d, maps['conformal_p_prospective']), extent=_extent(d), cmap='magma', vmin=0, vmax=1)
        fig.colorbar(im, ax=axs[1], shrink=.7, label='p-value')
        _decorate(axs[1], d, 'Conformal p-value of "prospective" (how much the cell scores like known positives)')
        save(fig, 'xai_conformal_map.png', 'Conformal prediction sets and the p-value of the prospective class.')


# ------------------------------------------------------------------------------------------------ grade regression
def _grade_figs(plt, save, d, S, A, maps):
    unit = S.get('unit') or 'grade'
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    lb = S['leaderboard']
    axs[0].barh(range(len(lb))[::-1], [r['r2'] for r in lb], color=['#1f77b4' if r['model'] == S['model'] else '#bbbbbb' for r in lb])
    axs[0].set_yticks(range(len(lb))[::-1]); axs[0].set_yticklabels([r['model'] for r in lb], fontsize=7)
    axs[0].axvline(0, color=MUTED, lw=.8); axs[0].set(xlabel='Spatial-CV R²' + (' (log scale)' if S['transform'] != 'none' else ''),
                                                      title='Grade model selection'); axs[0].grid(axis='x', color=GRID)
    y, oof = np.asarray(A['y']), np.asarray(A['oof'])
    lg = S['transform'] != 'none'
    axs[1].scatter(y, oof, s=8, alpha=.6, color='#1f77b4', lw=0)
    lo_, hi_ = max(min(y.min(), oof.min()), 1e-3 if lg else -np.inf), max(y.max(), oof.max())
    if lg:
        axs[1].set_xscale('symlog', linthresh=max(1e-3, np.percentile(y[y > 0], 5) if (y > 0).any() else 1))
        axs[1].set_yscale('symlog', linthresh=max(1e-3, np.percentile(y[y > 0], 5) if (y > 0).any() else 1))
    xx = np.linspace(min(y.min(), oof.min()), hi_, 50)
    axs[1].plot(xx, xx, ':', color=MUTED)
    if S.get('cutoff') is not None:
        axs[1].axvline(S['cutoff'], color=UP, lw=.8, ls='--'); axs[1].axhline(S['cutoff'], color=UP, lw=.8, ls='--')
    axs[1].set(xlabel=f'Measured {unit}', ylabel=f'Out-of-fold predicted {unit}', title=f'{S["model"]}: held-out predictions')
    axs[1].grid(color=GRID)
    cov = S['coverage']
    axs[2].plot([45, 100], [45, 100], ':', color=MUTED)
    axs[2].plot([r['confidence'] * 100 for r in cov], [r['coverage'] * 100 for r in cov], 'o-', color=UP)
    axs[2].set(xlabel='Nominal confidence (%)', ylabel='Empirical coverage on held-out folds (%)',
               title='Conformal interval coverage'); axs[2].grid(color=GRID)
    fig.tight_layout()
    save(fig, 'xai_grade_model.png', 'Grade regression: model selection by spatial cross-validation, held-out predictions '
                                     'and conformal interval coverage.')
    keys = [k for k in ('grade_pred', 'grade_lower', 'grade_upper', 'grade_exceed') if k in maps]
    if keys:
        fig, axs = plt.subplots(1, len(keys), figsize=(5 * len(keys), 5), squeeze=False)
        vmax = np.percentile(maps['grade_upper'], 99) if 'grade_upper' in maps else None
        ttl = {'grade_pred': f'Predicted {unit}', 'grade_lower': f'Lower {unit} ({S["confidence"] * 100:.0f}% interval)',
               'grade_upper': f'Upper {unit} ({S["confidence"] * 100:.0f}% interval)',
               'grade_exceed': f'P({unit} >= cutoff {S.get("cutoff")})'}
        for ax, k in zip(axs.ravel(), keys):
            v = maps[k]
            im = ax.imshow(_img(d, v), extent=_extent(d), cmap='YlOrRd' if k != 'grade_exceed' else 'viridis',
                           vmin=0, vmax=1 if k == 'grade_exceed' else vmax, interpolation='nearest')
            fig.colorbar(im, ax=ax, shrink=.7); _decorate(ax, d, ttl[k])
        fig.tight_layout()
        save(fig, 'xai_grade_maps.png', 'Grade regression maps: prediction, conformal interval and exceedance probability.')
