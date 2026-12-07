"""PNG maps and validation figures for a run (matplotlib, Agg backend)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

CLASS_NAMES = {1: 'Low', 2: 'Moderate', 3: 'High', 4: 'Very High'}
CLASS_COLORS = ['#4575b4', '#fee090', '#f46d43', '#a50026']
KIND_COLORS = {'pos': '#a50026', 'base': '#7f7f7f', 'opt': '#1f77b4', 'ens': '#2ca02c', 'knowledge': '#9467bd'}
INK, MUTED, GRID = '#222222', '#666666', '#e5e5e5'


def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'figure.dpi': 110,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
    return plt


def _img(d, v, fill=np.nan):
    a = np.full(d.H * d.W, fill, float); a[d.cells] = v
    return a.reshape(d.H, d.W)


def _extent(d):
    x0, y1 = d.transform.c, d.transform.f
    return [x0, x0 + d.W * d.cell, y1 - d.H * d.cell, y1]


def _decorate(ax, d, title):
    ax.set_title(title, loc='left'); ax.set_aspect('equal')
    ax.ticklabel_format(style='plain', useOffset=False); ax.tick_params(labelsize=7)
    ax.set_xlabel(f'Easting (m), EPSG:{d.epsg}', fontsize=7); ax.set_ylabel('Northing (m)', fontsize=7)
    e = _extent(d); span = e[1] - e[0]
    bar = 10 ** np.floor(np.log10(span / 4)); bar = bar * (2 if span / bar > 8 else 1)
    xs, ys = e[0] + span * .05, e[2] + (e[3] - e[2]) * .05
    ax.plot([xs, xs + bar], [ys, ys], color=INK, lw=3, solid_capstyle='butt')
    ax.text(xs + bar / 2, ys + (e[3] - e[2]) * .015, f'{bar / 1000:g} km' if bar >= 1000 else f'{bar:g} m', ha='center', fontsize=7)
    ax.annotate('N', xy=(.95, .95), xytext=(.95, .86), xycoords='axes fraction', ha='center', fontsize=9, fontweight='bold',
                arrowprops=dict(arrowstyle='-|>', color=INK))


def make_all(folder, d, results, maps, cand_maps, targets, log=print):
    plt = _style()
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    folder = Path(folder); made = []

    def save(fig, name, caption):
        fig.savefig(folder / name, dpi=150); plt.close(fig); made.append(dict(file=name, caption=caption))

    pos = d.lab[d.y == 1]; neg = d.lab[d.kind == 'negative']
    hr = (results.get('params') or {}).get('mode') == 'hardrock'
    low = None
    if hr and (Path(d.work) / 'stack_aux.npz').exists():
        aux = np.load(Path(d.work) / 'stack_aux.npz')
        if 'terrain_class' in aux.files:
            low = np.where((aux['terrain_class'] > 0) & ~aux['prop'].astype(bool), 1.0, np.nan)
    # 1 class map
    fig, ax = plt.subplots(figsize=(8, 7))
    if low is not None:                              # the low terrain the hard-rock model does not cover
        ax.imshow(low, extent=_extent(d), cmap=ListedColormap(['#d9d9d9']), vmin=0, vmax=2, interpolation='nearest')
    ax.imshow(_img(d, maps['prospect_class']), extent=_extent(d), cmap=ListedColormap(CLASS_COLORS), vmin=.5, vmax=4.5,
              interpolation='nearest')
    if targets is not None and len(targets):
        targets.boundary.plot(ax=ax, color='black', lw=.8)
        for _, t in targets.head(15).iterrows():
            ax.annotate(t.TGT_ID, (t.CENT_X, t.CENT_Y), fontsize=6, ha='center', fontweight='bold')
    ax.scatter(*d.xy[pos].T, s=12, c='white', edgecolors='black', lw=.6, label=f'Positive cells ({len(pos)})', zorder=5)
    if len(neg):
        ax.scatter(*d.xy[neg].T, s=12, marker='x', c='black', lw=.8, label=f'True negatives ({len(neg)})', zorder=5)
    h = [Patch(color=c, label=f'{CLASS_NAMES[i + 1]} ({results["diagnostics"]["class_area"][CLASS_NAMES[i + 1]]:.0f}% area)')
         for i, c in enumerate(CLASS_COLORS)][::-1]
    if low is not None:
        h.append(Patch(color='#d9d9d9', label='Low terrain (not modelled)'))
    ax.legend(handles=h + ax.get_legend_handles_labels()[0], loc='lower right', fontsize=7, framealpha=.9)
    _decorate(ax, d, f'{"Hard-rock" if hr else "Alluvial"} gold prospectivity classes: {results["winner_label"]}')
    save(fig, 'map_prospectivity_classes.png', 'Prospectivity classes of the selected model with priority targets and target cells.')
    # 2 continuous
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(_img(d, maps['prospectivity']), extent=_extent(d), cmap='turbo', vmin=0, vmax=1)
    ax.scatter(*d.xy[pos].T, s=8, c='white', edgecolors='black', lw=.5)
    fig.colorbar(im, ax=ax, shrink=.7, label='Prospectivity percentile')
    _decorate(ax, d, 'Prospectivity (percentile of the property)')
    save(fig, 'map_prospectivity_continuous.png', 'Continuous prospectivity percentile.')
    # 3 uncertainty panel
    keys = [('agreement_sd', 'Model disagreement (SD)', 'magma'), ('cv_sd', 'Cross-validation spread (SD)', 'magma'),
            ('novelty', 'Novelty (AE error percentile)', 'cividis'), ('extrapolation', 'Extrapolation distance (z)', 'viridis')]
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.5))
    for ax, (k, t, cm) in zip(axs.ravel(), keys):
        v = maps[k]; im = ax.imshow(_img(d, v), extent=_extent(d), cmap=cm, vmin=0, vmax=np.percentile(v, 99) if k != 'novelty' else 1)
        fig.colorbar(im, ax=ax, shrink=.75); _decorate(ax, d, t)
    save(fig, 'map_uncertainty.png', 'Uncertainty and applicability-domain layers.')
    # 4 candidates
    board = [r for r in results['leaderboard'] if r['cand'].replace(':', '_') in {c.replace(':', '_') for c in cand_maps}][:6]
    if board:
        fig, axs = plt.subplots(2, 3, figsize=(13, 8.5))
        for ax, r in zip(axs.ravel(), board):
            ax.imshow(_img(d, cand_maps[r['cand']]), extent=_extent(d), cmap='turbo', vmin=0, vmax=1)
            ax.set_title(f'#{r["rank"]} {r["label"]}\nPR-AUC {r["PR-AUC"]:.3f}', fontsize=8, loc='left'); ax.set_xticks([]); ax.set_yticks([])
            ax.set_aspect('equal')
        for ax in axs.ravel()[len(board):]:
            ax.axis('off')
        save(fig, 'map_top_candidates.png', 'Final maps of the six best candidates (percentile).')
    # 5 inputs
    n = d.nfeat; cols = 6; rows_ = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows_, cols, figsize=(2.3 * cols, 2.2 * rows_))
    for ax, j in zip(np.atleast_1d(axs).ravel(), range(n)):
        v = d.Xraw[:, j]; lo, hi = np.percentile(v, [1, 99])
        ax.imshow(_img(d, v), extent=_extent(d), cmap='viridis', vmin=lo, vmax=hi if hi > lo else lo + 1)
        ax.set_title(d.names[j], fontsize=7); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
    for ax in np.atleast_1d(axs).ravel()[n:]:
        ax.axis('off')
    save(fig, 'map_input_layers.png', 'Model input layers on the common grid (1-99% stretch).')

    dg = results['diagnostics']
    # 6 validation curves of the winner
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    oc = dg['oof_curves']
    axs[0].plot(oc['roc']['fpr'], oc['roc']['tpr'], color='#a50026', lw=2); axs[0].plot([0, 1], [0, 1], ':', color=MUTED)
    axs[0].set(xlabel='False positive rate', ylabel='True positive rate', title='ROC (out-of-fold)')
    axs[1].plot(oc['pr']['recall'], oc['pr']['precision'], color='#a50026', lw=2)
    axs[1].axhline(oc['pr']['base_rate'], ls=':', color=MUTED); axs[1].set(xlabel='Recall', ylabel='Precision', title='Precision-recall (out-of-fold)')
    pr_, sr = dg['prediction_rate'], dg['success_rate']
    axs[2].plot(np.array(pr_['area']) * 100, np.array(pr_['captured']) * 100, color='#a50026', lw=2, label=f'Prediction rate (AUC {pr_["auc"]:.2f})')
    axs[2].plot(np.array(sr['area']) * 100, np.array(sr['captured']) * 100, color='#1f77b4', lw=1.5, ls='--', label=f'Success rate (AUC {sr["auc"]:.2f})')
    axs[2].plot([0, 100], [0, 100], ':', color=MUTED)
    axs[2].set(xlabel='Area classified prospective (%)', ylabel='Positives captured (%)', title='Prediction- and success-rate curves')
    axs[2].legend(fontsize=7)
    for ax in axs: ax.grid(color=GRID)
    save(fig, 'val_curves.png', 'Validation curves of the selected model from the outer spatial folds.')
    # 7 leaderboard
    lb = results['leaderboard']; m = results['selection_metric']
    fig, ax = plt.subplots(figsize=(9, .32 * len(lb) + 1))
    yy = np.arange(len(lb))[::-1]
    ax.barh(yy, [r[m] or 0 for r in lb], xerr=[r.get(m + ' sd') or 0 for r in lb],
            color=[KIND_COLORS.get(r['kind'], '#999') for r in lb], error_kw=dict(ecolor='#444', lw=.8, capsize=2))
    ax.set_yticks(yy); ax.set_yticklabels([r['label'] for r in lb], fontsize=7)
    ax.set_xlabel(f'{m} (mean ± SD over outer spatial folds)'); ax.set_title('Candidate leaderboard', loc='left')
    ax.legend(handles=[Patch(color=c, label=l) for l, c in (('Tuned search', KIND_COLORS['opt']), ('Untuned baseline', KIND_COLORS['base']),
                                                             ('Ensemble', KIND_COLORS['ens']), ('Knowledge / one-class', KIND_COLORS['knowledge']))],
              fontsize=7, loc='lower right'); ax.grid(axis='x', color=GRID)
    save(fig, 'val_leaderboard.png', 'Leaderboard of every candidate.')
    # 8 convergence
    if dg.get('convergence'):
        fig, ax = plt.subplots(figsize=(7, 4))
        for k, v in dg['convergence'].items():
            ax.plot(np.arange(1, len(v['mean']) + 1), v['mean'], lw=2, label=k)
        ax.set(xlabel='Evaluation', ylabel='Best inner fitness (mean over outer folds)', title='Optimiser convergence')
        ax.legend(fontsize=7); ax.grid(color=GRID)
        save(fig, 'val_convergence.png', 'Convergence of the metaheuristic optimisers.')
    # 9 importance
    imp = dg.get('importance', {}).get('rows', [])
    if imp:
        imp = imp[:20]
        fig, ax = plt.subplots(figsize=(7, .3 * len(imp) + 1))
        yy = np.arange(len(imp))[::-1]
        ax.barh(yy, [r['mean_drop'] for r in imp], xerr=[r['sd'] for r in imp], color='#1f77b4', error_kw=dict(lw=.8))
        ax.set_yticks(yy); ax.set_yticklabels([r['feature'] for r in imp], fontsize=7); ax.axvline(0, color=MUTED, lw=.8)
        ax.set_xlabel('Drop in test PR-AUC when shuffled'); ax.set_title(f'Permutation importance ({dg["importance"]["algo"]})', loc='left')
        save(fig, 'val_importance.png', 'Spatial-CV permutation importance.')
    # 10 folds map
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(_img(d, np.ones(len(d.cells))), extent=_extent(d), cmap=ListedColormap(['#f0f0f0']))
    fold = np.array(results['fold_of_row']['0'])
    cm = plt.get_cmap('tab10')
    for f in np.unique(fold):
        s = fold == f
        for kind, mk in (('positive', 'o'), ('negative', 'x'), ('pseudo', '.')):
            q = s & (d.kind == kind)
            if q.any():
                ax.scatter(*d.xy[d.lab[q]].T, s=16 if kind != 'pseudo' else 10, marker=mk, color=cm(int(f) % 10),
                           label=f'Fold {f + 1}' if kind == 'positive' else None)
    bc = d.block_cells * d.cell; e = _extent(d)
    for x in np.arange(e[0], e[1], bc): ax.axvline(x, color='#bbbbbb', lw=.4)
    for y in np.arange(e[3], e[2], -bc): ax.axhline(y, color='#bbbbbb', lw=.4)
    ax.legend(fontsize=7, loc='lower right')
    _decorate(ax, d, f'Spatial cross-validation: {d.block_m:g} m blocks, {d.outer_k} folds (o positive, x negative, . pseudo)')
    save(fig, 'val_fold_map.png', 'Spatial blocks and fold assignment of the labelled cells.')
    # 11 dynamic search
    if dg.get('algorithm_choice'):
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
        ac = sorted(dg['algorithm_choice'].items(), key=lambda t: -t[1])
        axs[0].bar([a for a, _ in ac], [b for _, b in ac], color='#1f77b4'); axs[0].tick_params(axis='x', rotation=45)
        axs[0].set(title='Algorithms chosen by the tuned searches', ylabel='Tuned models')
        lf = sorted(dg['layer_selection'].items(), key=lambda t: -t[1])
        axs[1].bar([a for a, _ in lf], [b * 100 for _, b in lf], color='#2ca02c'); axs[1].tick_params(axis='x', rotation=70, labelsize=7)
        axs[1].set(title='Input layers kept by the searches', ylabel='% of tuned models')
        save(fig, 'val_dynamic_search.png', 'What the searches chose: algorithms and input layers.')
    # 12 response curves
    rc = dg.get('response', {})
    if rc:
        k = len(rc); cols = 4; rows_ = int(np.ceil(k / cols))
        fig, axs = plt.subplots(rows_, cols, figsize=(3.2 * cols, 2.6 * rows_), squeeze=False)
        for ax, (n_, v) in zip(axs.ravel(), rc.items()):
            ax.plot(v['x'], v['mean_pct'], color='#a50026', lw=2); ax.set_title(n_, fontsize=8)
            ax2 = ax.twinx(); ax2.bar(v['x'], v['positives'], width=(v['x'][1] - v['x'][0]) * .8 if len(v['x']) > 1 else 1,
                                      color='#999', alpha=.35); ax2.set_yticks([])
            ax.set_ylim(0, 1); ax.grid(color=GRID)
        for ax in axs.ravel()[k:]: ax.axis('off')
        fig.suptitle('Response of the final prospectivity to the most important layers (bars: positives)', fontsize=10, x=.01, ha='left')
        save(fig, 'val_response_curves.png', 'Marginal response curves.')
    # 13 WofE contact buffers
    cb = dg.get('contact_buffers', [])
    if cb:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.plot([r['buffer_m'] for r in cb], [r['C'] for r in cb], 'o-', color='#7a0177', label='Contrast C')
        ax.plot([r['buffer_m'] for r in cb], [r['studC'] for r in cb], 's--', color='#1f77b4', label='Studentised C')
        ax.axhline(0, color=MUTED, lw=.8); ax.set_xscale('log')
        ax.set(xlabel='Contact buffer (m)', ylabel='Weight', title='Weights-of-evidence contrast of contact buffers')
        ax.legend(fontsize=7); ax.grid(color=GRID)
        save(fig, 'val_wofe_contacts.png', 'WofE contrast against distance from the lithological contacts.')
    return made
