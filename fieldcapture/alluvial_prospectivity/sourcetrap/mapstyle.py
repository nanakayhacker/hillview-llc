"""One map style for every map figure of the source-pathway-trap module.

Every map is a single large panel in the projected CRS of the run: a few crisp classes on a light-grey "rest" class,
the legend on the right giving each class's value range and area (and, where there are points, how many fall in it),
outlines and points on top, north arrow, scale bar, CRS label and grid (``hybrid_out.decorate``), and a two-line title
aligned left. Continuous surfaces are cut into classes by share of the ground (top 1%, 1-5%, 5-10%, 10-25%, rest),
which is how the ground is ranked for follow-up; ties are never split, so a plateau of equal values stays in one class.
"""
from __future__ import annotations

import numpy as np

SHARES = [(.01, 'Top 1%'), (.05, '1-5%'), (.10, '5-10%'), (.25, '10-25%')]
TOP_NAMES = [n for _, n in SHARES] + ['Rest (75%)']
REST = '#e0e0e0'
HOT = ['#7f0000', '#e34a33', '#fc8d59', '#fdd49e', REST]
COOL = ['#08306b', '#2171b5', '#6baed6', '#c6dbef', REST]
GREEN = ['#00441b', '#238b45', '#74c476', '#c7e9c0', REST]
PURPLE = ['#3f007d', '#6a51a3', '#9e9ac8', '#dadaeb', REST]


def area_classes(v, high_is_good=True):
    """Class 1 = the best 1% of the ground ... 5 = the rest. A cell's share is the fraction of the ground at least as good
    as it, so tied cells share one class (a plateau is never split between classes)."""
    v = np.asarray(v, float); ok = np.isfinite(v)
    c = np.full(v.shape, np.nan)
    if not ok.any():
        return c
    w = v[ok] if high_is_good else -v[ok]
    srt = np.sort(w)
    share = (len(w) - np.searchsorted(srt, w, side='left')) / len(w)     # fraction of the ground >= this cell
    k = np.full(len(w), 5.0)
    for i in range(len(SHARES) - 1, -1, -1):
        k[share <= SHARES[i][0] + 1e-12] = i + 1
    c[ok] = k
    return c


def fixed_classes(v, edges, high_is_good=True):
    """Classes by fixed limits: edges in decreasing order of goodness (e.g. [.75, .5, .25] gives 4 classes)."""
    v = np.asarray(v, float); ok = np.isfinite(v)
    c = np.full(v.shape, np.nan)
    w = v if high_is_good else -v
    e = np.asarray(edges, float) * (1 if high_is_good else -1)
    c[ok] = 1 + np.searchsorted(-e, -w[ok], side='right')
    return c


def f2(x, d=2):
    return f'{x:.{d}f}'


def pct(x, d=2):
    return f'{100 * x:.{d}g}%'


def g(x, d=2):
    return f'{x:.{d + 1}g}'


def _range(lo, hi, fmt):
    for d in (2, 3, 4, 6):              # add digits until the two ends of the range read differently
        a, b = fmt(lo, d), fmt(hi, d)
        if a != b or lo == hi:
            break
    if a == b:                          # tied values: one short number
        return fmt(lo, 2)
    return f'{a} to {b}'


def class_map(T, cls, v, cols, names, title, *, fmt=None, pre='', points=None, overlay=None, note=None,
              legend_title=None):
    """Draw one classified map and return the figure.

    cls: class 1..len(cols) per cell (NaN: no data, left white); v: the values behind the classes (for the ranges in
    the legend; None to show no range); points: (cells, noun) to count per class; overlay(ax) draws outlines and points
    and returns their legend handles."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    from .hybrid_out import decorate
    ext = [T.grid.x0, T.grid.x0 + T.W * T.cell, T.grid.y1 - T.H * T.cell, T.grid.y1]
    aspect = T.H / max(T.W, 1)
    n = len(cols)
    cls = np.asarray(cls, float).ravel()
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 8.2 * aspect + .6)))
    ax.imshow(np.ma.masked_invalid(cls.reshape(T.H, T.W)), extent=ext, cmap=ListedColormap(cols),
              norm=BoundaryNorm(np.arange(.5, n + 1), n), interpolation='nearest')
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    vv = None if v is None else np.asarray(v, float).ravel()
    pc = None
    if points is not None and len(points[0]):
        pc = cls[np.asarray(points[0], np.int64)]
    cell_km2 = T.cell ** 2 / 1e6
    hand = []
    n_ok = int(np.isfinite(cls).sum())
    for k in range(1, n + 1):
        sel = cls == k
        if not sel.any():
            continue
        lab = names[k - 1]
        if lab.startswith('Rest (') and n_ok:      # the true share (ties can leave the upper classes nearly empty)
            lab = f'Rest ({100 * sel.sum() / n_ok:.0f}%)'
        if vv is not None and np.isfinite(vv[sel]).any():
            lab += f': {pre}' + _range(float(np.nanmin(vv[sel])), float(np.nanmax(vv[sel])), fmt or f2)
        lab += f' ({sel.sum() * cell_km2:.2f} km2'
        if pc is not None:
            m = int(np.sum(pc == k)); noun = points[1]
            lab += f', {m} {noun}{"s" if m != 1 else ""}'
        hand.append(Patch(color=cols[k - 1], label=lab + ')'))
    if overlay is not None:
        hand += list(overlay(ax) or [])
    decorate(ax, T)
    ax.set_title(title, fontsize=9, loc='left')
    ax.legend(handles=hand, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=7.5, frameon=False,
              title=legend_title, title_fontsize=8)
    if note:
        ax.text(1.02, 0.0, note, transform=ax.transAxes, fontsize=7, va='bottom', ha='left', color='#444', wrap=True)
    return fig


def cell_xy(T, cells):
    c = np.asarray(cells, np.int64)
    return T.grid.x0 + (c % T.W + .5) * T.cell, T.grid.y1 - (c // T.W + .5) * T.cell
