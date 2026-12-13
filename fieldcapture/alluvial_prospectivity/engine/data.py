"""Stage 2: the model data set built from the stack.

* property cells only; the fill sentinel is masked and asserted absent from every model matrix (H4);
* features standardised (z-scores over the property);
* labelled cells = positive target cells + true negatives + pseudo-absences drawn in two rings
  (a local ring around the sampled ground and the far background), never closer than `pseudo_min_m`
  to any sample;
* very large target sets (zone polygons, target rasters) are declustered to a bounded number of training
  cells -- one per spatial block, so the spread is kept -- because every model fit scales with the number of
  labelled cells (a 433,000-cell training set made one cross-validation search run for days);
* spatial blocks and folds chosen automatically from the spatial spread of the positives, so that
  a new area with a different sampling density gets a different, defensible validation design;
* a zero-padded standardised cube for the convolutional network's image patches.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BLOCK_CANDIDATES_M = [3000, 2500, 2000, 1500, 1200, 1000, 800, 600, 500, 400, 300, 200, 150, 100]
MAX_PATCH = 7


class ModelData:
    pass


def _read_stack(path):
    import rasterio
    with rasterio.open(path) as s:
        return s.read().astype(float), list(s.descriptions), s.transform, s.crs


def load(work: Path, params: dict, log=print) -> ModelData:
    from scipy.spatial import cKDTree
    work = Path(work)
    meta = json.loads((work / 'stack_meta.json').read_text(encoding='utf-8'))
    fill = float(meta['fill'])
    d = ModelData(); d.meta, d.fill, d.work = meta, fill, work
    A, d.names, d.transform, d.crs = _read_stack(work / 'input_stack.tif')
    T, _, _, _ = _read_stack(work / 'target_layer.tif')
    aux = np.load(work / 'stack_aux.npz')
    d.H, d.W = A.shape[1:]
    g = meta['grid']; d.cell, d.epsg = float(g['cell']), int(g['epsg'])
    d.prop = aux['prop'].astype(bool) & np.all(A != fill, axis=0)
    d.cells = np.flatnonzero(d.prop.ravel()); N = len(d.cells)
    X = A.reshape(len(d.names), -1).T[d.cells]
    if np.any(X == fill) or not np.all(np.isfinite(X)):
        raise ValueError('The fill sentinel or a non-finite value leaked into the model matrix.')
    d.Xraw = X
    d.mu, d.sd = X.mean(0), X.std(0); d.sd[d.sd == 0] = 1
    d.Xs = (X - d.mu) / d.sd
    d.rc = np.column_stack(np.divmod(d.cells, d.W))
    d.xy = np.column_stack([d.transform.c + (d.rc[:, 1] + .5) * d.cell, d.transform.f - (d.rc[:, 0] + .5) * d.cell])
    d.nfeat = len(d.names)

    # ---------------------------------------------------------------- labels
    t = T[0].ravel()[d.cells]
    pos, neg = np.flatnonzero(t == 1), np.flatnonzero(t == 0)
    rng = np.random.default_rng(int(params['seed']))
    sampled = np.r_[pos, neg]
    dist, _ = cKDTree(d.xy[sampled]).query(d.xy)          # pseudo-absences keep away from EVERY sample
    d.all_pos = pos.copy()
    d.thin_rule = {}
    for kind, cap in (('positive', params.get('max_positive_cells', 3000)), ('negative', params.get('max_negative_cells', 3000))):
        idx = pos if kind == 'positive' else neg
        keep, block = decluster(d.rc[idx], int(cap or 0), rng)
        if len(keep) < len(idx):
            d.thin_rule[kind] = dict(before=int(len(idx)), after=int(len(keep)), block_m=float(block * d.cell))
            log(f'{len(idx):,} {kind} cells are more than the {int(cap):,} the models train on: declustered to '
                f'{len(keep):,} (one per {block * d.cell:g} m block). The map still covers every cell.')
            if kind == 'positive':
                pos = idx[keep]
            else:
                neg = idx[keep]
    n_pa = int(round(float(params['pseudo_ratio']) * len(pos)))
    dmin, dloc = float(params['pseudo_min_m']), float(params['pseudo_local_max_m'])
    local = np.flatnonzero((dist >= dmin) & (dist <= dloc)); far = np.flatnonzero(dist > dloc)
    n_loc = min(len(local), int(round(n_pa * float(params['pseudo_local_share']))))
    n_far = min(len(far), n_pa - n_loc)
    if n_loc + n_far < n_pa:                           # small areas: top up from whichever ring has room
        extra = n_pa - n_loc - n_far
        if len(local) - n_loc >= extra: n_loc += extra
        else: n_far = min(len(far), n_far + extra)
    pa = np.r_[rng.choice(local, n_loc, replace=False) if n_loc else np.zeros(0, int),
               rng.choice(far, n_far, replace=False) if n_far else np.zeros(0, int)].astype(int)
    if len(pa) < max(5, len(pos) // 2):
        log(f'Only {len(pa)} pseudo-absences fit the distance rules; the rules were relaxed to half distances.')
        cand = np.flatnonzero(dist >= dmin / 2); pa = rng.choice(cand, min(len(cand), n_pa), replace=False)
    pa = np.sort(pa)
    d.lab = np.r_[pos, neg, pa]
    d.y = np.r_[np.ones(len(pos)), np.zeros(len(neg) + len(pa))].astype(int)
    d.kind = np.array(['positive'] * len(pos) + ['negative'] * len(neg) + ['pseudo'] * len(pa))
    d.target_src = T[1].ravel()[d.cells] if len(T) > 1 else np.zeros(N)
    g_ = T[2].ravel()[d.cells] if len(T) > 2 else np.full(N, np.nan)          # measured value (grade) per cell
    d.grade = np.where((g_ != fill) & np.isfinite(g_), g_, np.nan)
    d.n_pos, d.n_neg, d.n_pseudo = len(pos), len(neg), len(pa)
    d.pseudo_rule = dict(requested=n_pa, local=int(n_loc), far=int(n_far), min_m=dmin, local_max_m=dloc)

    # ---------------------------------------------------------------- evidence classes (WofE)
    d.ev = {}
    for k in meta.get('evidence', []):
        key = f'ev_{k}'
        if key in aux.files:
            d.ev[k] = aux[key].ravel()[d.cells].astype(int)
    d.ev_labels = meta.get('evidence_labels', {})
    d.spi_gap = aux['spi_gap'].ravel()[d.cells] if 'spi_gap' in aux.files else np.zeros(N, bool)
    d.sti_gap = aux['sti_gap'].ravel()[d.cells] if 'sti_gap' in aux.files else np.zeros(N, bool)

    # ---------------------------------------------------------------- spatial blocks and folds
    choose_blocks(d, params, log)

    # ---------------------------------------------------------------- CNN cube
    R = MAX_PATCH // 2
    cube = np.zeros((d.H + 2 * R, d.W + 2 * R, d.nfeat), np.float32)
    cube[d.rc[:, 0] + R, d.rc[:, 1] + R] = d.Xs.astype(np.float32)
    d.cube, d.R = cube, R
    d.Z = d.E = None; d.ae_info = []
    return d


def decluster(rc, cap, rng):
    """Indices (into rc) of at most `cap` cells, one random cell per square block, the block the smallest that
    brings the count under the cap (so dense target zones are thinned and isolated samples are all kept).
    Returns (indices, block size in cells). cap <= 0 keeps everything."""
    n = len(rc)
    if cap <= 0 or n <= cap:
        return np.arange(n), 1
    perm = rng.permutation(n)
    b = 1.0
    while True:
        bb = max(1, int(round(b)))
        key = (rc[perm, 0] // bb).astype(np.int64) * 10_000_000 + rc[perm, 1] // bb
        _, first = np.unique(key, return_index=True)
        if len(first) <= cap:
            return np.sort(perm[first]), bb
        b = max(b * 1.15, bb + 1)


def choose_blocks(d, params, log=print):
    """Pick the spatial block size and the number of outer folds from the spread of the positives."""
    pos_rc = d.rc[d.lab[d.y == 1]]
    want_k = int(params['outer_folds']) or 5
    if float(params['block_m']) > 0:
        size = float(params['block_m']); why = 'set by the user'
    else:
        size, why = None, ''
        for s in BLOCK_CANDIDATES_M:
            bc = max(1, int(round(s / d.cell)))
            nblk = len({(r // bc, c // bc) for r, c in pos_rc})
            if nblk >= max(2 * want_k, 8):
                size, why = s, f'largest block with at least {max(2 * want_k, 8)} blocks holding positives ({nblk})'
                break
        if size is None:
            size, why = BLOCK_CANDIDATES_M[-1], 'positives are tightly clustered: the smallest candidate block is used'
    bc = max(1, int(round(size / d.cell)))
    r, c = d.rc[d.lab].T
    d.groups = (r // bc) * 100000 + (c // bc)
    d.block_cells, d.block_m = bc, bc * d.cell
    n_pos_blocks = len(np.unique(d.groups[d.y == 1]))
    k = int(params['outer_folds']) or int(np.clip(n_pos_blocks // 2, 2, 5))
    k = int(min(k, n_pos_blocks))
    if k < 2:
        raise ValueError('The positives fall in a single spatial block: spatial cross-validation is impossible. '
                         'Add target data or reduce the block size.')
    d.outer_k = k
    d.block_rule = dict(block_m=d.block_m, why=why, blocks_with_positives=int(n_pos_blocks),
                        labelled_blocks=int(len(np.unique(d.groups))), outer_folds=k)
    log(f'Spatial blocks of {d.block_m:g} m ({why}); {n_pos_blocks} blocks hold positives -> {k} outer folds.')


def spatial_folds(d, rows, k, seed):
    """Stratified group k-fold on spatial blocks; every test fold keeps at least one positive."""
    from sklearn.model_selection import StratifiedGroupKFold
    rows = np.asarray(rows)
    k = int(min(k, len(np.unique(d.groups[rows][d.y[rows] == 1]))))
    if k < 2:
        return []
    for attempt in range(20):
        sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed + attempt)
        folds = [(rows[a], rows[b]) for a, b in sgk.split(rows, d.y[rows], d.groups[rows])]
        if all(d.y[te].sum() >= 1 and d.y[tr].sum() >= 2 for tr, te in folds):
            return folds
    return [f for f in folds if d.y[f[1]].sum() >= 1 and d.y[f[0]].sum() >= 2]


def summary(d) -> dict:
    return dict(features=d.nfeat, property_cells=len(d.cells), positives=d.n_pos, negatives=d.n_neg,
                pseudo_absences=d.n_pseudo, pseudo_rule=d.pseudo_rule, block_rule=d.block_rule,
                positive_cells_total=int(len(getattr(d, 'all_pos', []))), thinning=getattr(d, 'thin_rule', {}),
                evidence_layers=list(d.ev))
