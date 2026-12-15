"""Hybrid source prospectivity: the unmixing, weights of evidence and evidential belief functions combined, with the
combination, the evidence reliabilities and the block size tuned by metaheuristics under spatial-block
cross-validation, and a per-block correlation, partial-correlation and eigen analysis of what goes with the gold.

WHY A HYBRID
  The unmixing (pipeline.unmix_layer) says which source units the samples point to, but only where a sample sees
  the ground, and it cannot say where inside a unit the source lies. The geology (lithology, structures, contacts,
  terrain) is mapped everywhere. The hybrid learns, from the ground the samples do see, how the gold relates to the
  geology, carries that relation to the ground no sample sees, and combines it with the unmixing and the
  knowledge-driven plausibility. Every choice is scored on samples the model has not seen.

INPUTS
  * the samples of every gold-evidence layer, their forward operator G (sample <- source units; rows sum to 1), the
    smoothing chosen for the unmixing, the anomalous threshold and the held-out noise sigma (pipeline);
  * the classed geological evidence maps (geomorph.classed_evidence): lithology, distance bands to structures and
    contacts, distance to structure-contact crossings, structural density, lithological diversity, terrain index;
  * the knowledge-driven plausibility prior (0-1 percentile; or the supplied favourability raster).

1  TRAINING LABELS (soft, from the unmixing)
  For a set of training samples the unmixing is solved again (same smoothing) and every source unit k gets
      p_k = Phi( (ln c_k - ln threshold) / sigma )
  the probability that its concentration is above the anomalous threshold (normal on the log scale with the
  held-out noise sigma: a fast stand-in for the bootstrap). Layers are combined per cell by noisy-OR,
  t = 1 - prod_l (1 - p_l). Only cells in units that a training sample sees are training ground; t is a soft
  ("fuzzy") deposit label, in the spirit of fuzzy and weighted-training weights of evidence (Cheng & Agterberg 1999).
  Counts are expressed in unit equivalents (cell counts divided by the mean cells per seen unit) so the pseudo-counts
  below are on the scale of the evidence actually available.

2  WEIGHTS OF EVIDENCE (Bonham-Carter, Agterberg & Wright 1989; Bonham-Carter 1994)
  For evidence layer L and its class k (multi-class form), with D the soft deposit count:
      W_Lk = ln( P(class k | D) / P(class k | not D) )
      posterior logit(cell) = logit(base rate) + sum_L alpha_L W_L,k(cell)
  P(class | D) and P(class | not D) carry a pseudo-count of 0.5 unit per class (no infinite weights from empty
  classes). Missing data (ground outside the geological map) gets weight 0 and, below, no belief and no disbelief
  (Unc = 1), so it neither raises nor lowers a cell (Bonham-Carter 1994). alpha_L in [0, 1] is a reliability set by the optimiser: alpha < 1 tempers a layer, the usual remedy
  for the conditional dependence that naive weights of evidence ignores. The conditional-independence ratio
  (sum of the posterior over the training ground / soft deposit count; Bonham-Carter 1994: values far from 1,
  outside about 0.85-1.15, flag dependence) is reported.

3  EVIDENTIAL BELIEF FUNCTIONS (Dempster-Shafer; Carranza & Hale 2003; Carranza 2009)
      W_kD   = P(class k | D) / P(class k | not D)
      W_k~D  = (1 - P(class k | D)) / (1 - P(class k | not D))
      Bel_k  = W_kD / sum_j W_jD        Dis_k = W_k~D / sum_j W_j~D        Unc_k = 1 - Bel_k - Dis_k   Pls = Bel + Unc
  (if Bel + Dis > 1 both are scaled to sum to 1, so Unc >= 0.) Each layer is discounted by its reliability
  (Shafer 1976): Bel' = alpha Bel, Dis' = alpha Dis, Unc' = 1 - Bel' - Dis'. Layers are combined with Dempster's rule:
      Bel = (B1 B2 + B1 U2 + B2 U1) / beta    Dis = (D1 D2 + D1 U2 + D2 U1) / beta    Unc = U1 U2 / beta
      beta = 1 - B1 D2 - D1 B2   (the conflict-free mass).

4  SUB-BLOCKS (local models for large areas with several geological settings)
  The grid is cut into n x n square blocks (n = 1 is one block, the whole area). In each block the class
  distributions P(class | D) and P(class | not D) are those of the block, pulled towards the whole area's by kappa = 10
  pseudo-units (a Dirichlet prior): a block with few samples keeps the regional relation, a block with many learns its
  own. The block count n is a gene of the optimiser, so the block size is chosen by the same cross-validation as
  everything else, never by hand. Candidate n are those for which at least two blocks hold the minimum number of
  samples.

5  THE COMBINATION
  Each component is turned into a percentile over the grid (scale-free fusion):
      score(cell) = w_W rank(WofE posterior) + w_B rank(Bel) + w_K plausibility + w_P rank(P from the unmixing)
  with w >= 0 summing to 1. A sample is predicted by its forward model: the G-weighted mean of the unit means of the
  score (drainage: the catchment upstream; soil: the ground around and upslope of it).

6  OPTIMISATION AND CROSS-VALIDATION (nested, spatial blocks)
  Genes (all in [0, 1]): the four weights, one reliability per evidence layer and the block count n.
  Objective: the Spearman correlation between the predictions and the measured values of held-out samples,
  averaged over folds (per layer, weighted by the number of samples). Samples are grouped into K folds by square
  spatial tiles (Roberts et al. 2017) so that neighbours of a held-out sample are held out with it.
  * Outer loop: each fold in turn is held out. On the other K-1 folds every optimiser (differential evolution,
    particle swarm, genetic algorithm, wildcat, dog-mating) maximises the inner cross-validated correlation; the
    optimiser with the best inner score is chosen; its solution predicts the held-out fold. This outer score is the
    honest estimate of the whole procedure, the optimiser choice included.
  * Final model: the same, with all K folds as the inner cross-validation; the best optimiser's solution, fitted
    on all samples, gives the maps.
  * The same outer folds score fixed alternatives: the unmixing alone, the plausibility alone, weights of evidence
    alone, belief alone, an equal-weight hybrid, and inverse-distance weighting of neighbouring samples.
  The outer predictions are pooled and the hybrid is compared with the unmixing alone by a paired bootstrap of the
  correlation difference (95% interval). Nothing is claimed better unless that interval excludes zero.

7  PER-BLOCK ANALYSIS (association, not causation)
  In every block with at least 8 samples of a layer the out-of-fold predictions are correlated with the measured
  values (Spearman rho, p). Strength: high rho >= 0.5, moderate 0.3-0.5, weak |rho| < 0.3, inverse rho <= -0.3.
  For moderate and high blocks the analysis goes further, on the same out-of-fold quantities:
  * the correlation of the gold with each candidate factor (the upstream mean of each evidence layer's weight, the
    plausibility, the unmixing probability), and the partial correlation of each with the others held fixed
    (from the inverse of the rank-correlation matrix);
  * the eigen-decomposition of that rank-correlation matrix: all eigenvalues of a correlation matrix are >= 0; the
    components with eigenvalue > 1 (Kaiser) carry more than one variable's worth of shared variation; the
    component on which the gold loads most is read as the associative factor, with the variables loading >= 0.5
    with the same sign as the gold;
  * a drop-one test: the out-of-fold correlation again with each factor switched off (alpha = 0 or weight 0).
  These identify factors that go with the gold and that the prediction relies on. Correlation is not causation:
  a factor is a candidate control on the gold, to be confirmed by geological mechanism and new samples.

REFERENCES
  Bonham-Carter G.F., Agterberg F.P., Wright D.F. 1989. Weights of evidence modelling: a new approach to mapping
    mineral potential. Geological Survey of Canada Paper 89-9, 171-183.
  Bonham-Carter G.F. 1994. Geographic Information Systems for Geoscientists. Pergamon.
  Cheng Q., Agterberg F.P. 1999. Fuzzy weights of evidence method and its application in mineral potential mapping.
    Natural Resources Research 8, 27-35.
  Carranza E.J.M., Hale M. 2003. Evidential belief functions for data-driven geologically constrained mapping of
    gold potential, Baguio district, Philippines. Ore Geology Reviews 22, 117-132.
  Carranza E.J.M. 2009. Geochemical Anomaly and Mineral Prospectivity Mapping in GIS. Elsevier.
  Shafer G. 1976. A Mathematical Theory of Evidence. Princeton University Press.
  Roberts D.R. et al. 2017. Cross-validation strategies for data with temporal, spatial, hierarchical, or
    phylogenetic structure. Ecography 40, 913-929.
  Storn R., Price K. 1997 (differential evolution); Kennedy J., Eberhart R. 1995 (particle swarm); Holland J.H. 1975
    (genetic algorithms).
"""
from __future__ import annotations

import time

import numpy as np

KAPPA = 10.0
EPS = 0.5
COMP = ('wofe', 'ebf', 'prior', 'data')
COMP_LABEL = dict(wofe='Weights of evidence', ebf='Evidential belief (Bel)', prior='Knowledge-driven plausibility',
                  data='Unmixing: P(above threshold)')
CLASSES = [(0.98, 5, 'Very high (top 2%)'), (0.95, 4, 'High (top 2-5%)'), (0.90, 3, 'Moderate (top 5-10%)'),
           (0.75, 2, 'Low (top 10-25%)'), (-1.0, 1, 'Background (lower 75%)')]
STRENGTH = [(0.5, 'high'), (0.3, 'moderate'), (-0.3, 'weak'), (-2, 'inverse')]


# --------------------------------------------------------------------------------------------- small helpers
def _wrank(v, w):
    """Mid-rank percentile (0-1) of values v, each carried by w cells: the share of cells below plus half the ties."""
    o = np.argsort(v, kind='stable'); vs = v[o]; ws = w[o]
    st = np.r_[True, vs[1:] != vs[:-1]]
    g = np.cumsum(st) - 1
    gs = np.bincount(g, ws); ge = np.cumsum(gs)
    mid = (ge - gs / 2) / max(ge[-1], 1e-12)
    r = np.empty(len(v)); r[o] = mid[g]
    return r


def _ranks(a):
    from scipy.stats import rankdata
    return rankdata(a)


def _spear(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def _metric(p, o, thr, kind):
    """Agreement of predictions p with measured values o: Spearman rho over all samples, the rank-biserial
    correlation with the anomalous samples (o >= threshold; when fewer than 3 are anomalous, the top 10% if that is
    more), or their mean."""
    p = np.asarray(p, float); o = np.asarray(o, float)
    s = _spear(p, o)
    if kind == 'spearman':
        return s
    y = o >= thr
    if y.sum() < 3:                                  # too few anomalous: the top 10% if that is more
        y = o >= min(thr, np.quantile(o, 0.9))
    elif (~y).sum() < 3:                             # nearly all anomalous: the top 10%
        y = o >= np.quantile(o, 0.9)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 < 2 or n0 < 2 or np.ptp(p) == 0:
        rb = np.nan
    else:
        r = _ranks(p)
        rb = 2 * (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) - 1
    if kind == 'anomaly':
        return rb
    v = [x for x in (s, rb) if np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def _strength(r):
    if not np.isfinite(r):
        return 'not computed'
    for t, s in STRENGTH:
        if r >= t:
            return s
    return 'inverse'


def _row_norm(M):
    from scipy import sparse
    M = sparse.csr_matrix(M, dtype=float)
    rs = np.asarray(M.sum(1)).ravel()
    return sparse.diags(1.0 / np.where(rs > 0, rs, 1.0)) @ M


# --------------------------------------------------------------------------------------------- set-up
class Setup:
    """Everything that does not change between folds: evidence combinations, block partitions, unit maps."""

    def __init__(self, T, LR, evidence, params, seed, log):
        from scipy import sparse
        self.T, self.LR, self.ev, self.log = T, LR, evidence, log
        dom = np.flatnonzero(T.domain); self.dom = dom; nd = len(dom)
        self.nL = len(evidence)
        rows, cols = dom // T.W, dom % T.W
        # base combination of classes
        if self.nL:
            K = np.array([max(int(e['codes'][dom].max()) + 1, len(e['labels'])) for e in evidence], np.int64)
            code = np.zeros(nd, np.int64)
            for e, k in zip(evidence, K):
                code = code * k + e['codes'][dom].astype(np.int64)
            ub, binv = np.unique(code, return_inverse=True)
            cls = np.zeros((len(ub), self.nL), np.int64); rem = ub.copy()
            for L in range(self.nL - 1, -1, -1):
                cls[:, L] = rem % K[L]; rem //= K[L]
        else:
            K = np.zeros(0, np.int64); binv = np.zeros(nd, np.int64); cls = np.zeros((1, 0), np.int64)
        self.K = K
        self.missing = [e.get('missing') for e in evidence]
        # block candidates: uniform n x n squares, and adaptive quadtree subzones (squares split into four only where
        # at least two of the quarters hold enough samples; each subzone is pulled towards its parent, not the region)
        side_cells = lambda n: int(np.ceil(max(T.W, T.H) / n))
        txt = str(params.get('hybrid_blocks', 'auto')).strip().lower()
        cand_n = [1, 2, 3, 4, 6] if txt in ('', 'auto') else sorted({max(1, int(float(x))) for x in txt.replace(';', ',').split(',') if x.strip()})
        min_s = int(params.get('hybrid_min_block_samples', 12))
        dmax = int(params.get('hybrid_adaptive_depth', 4) or 0)
        srow = np.concatenate([R['S']['cell'] // T.W for R in LR]); scol = np.concatenate([R['S']['cell'] % T.W for R in LR])
        parts = []
        for n in cand_n:
            s_ = side_cells(n); nbx = int(np.ceil(T.W / s_)); nby = int(np.ceil(T.H / s_))
            leaves = [dict(r0=by * s_, c0=bx * s_, size=s_, depth=1 if n > 1 else 0, label=f'B{by + 1}-{bx + 1}' if n > 1 else 'whole area')
                      for by in range(nby) for bx in range(nbx)]
            parent = np.array([-1] + [0] * len(leaves)) if n > 1 else np.array([-1])
            leaf_node = np.arange(1, len(leaves) + 1) if n > 1 else np.array([0])
            parts.append(dict(n=n, kind='uniform', label=f'{nbx} x {nby}', side=s_, leaves=leaves, parent=parent, leaf_node=leaf_node))
        if dmax > 0:
            seen_sig = set()
            for d in range(2, dmax + 1):
                q = _quadtree(T.H, T.W, srow, scol, min_s, d)
                sig = tuple((l['r0'], l['c0'], l['size']) for l in q['leaves'])
                if len(q['leaves']) < 3 or sig in seen_sig or len({l['size'] for l in q['leaves']}) < 2:
                    continue                      # no split, the same as a shallower tree, or a plain uniform grid
                seen_sig.add(sig)
                parts.append(dict(n=len(q['leaves']), kind='adaptive', label=f'adaptive, depth {d} ({len(q["leaves"])} subzones)',
                                  side=min(l['size'] for l in q['leaves']), leaves=q['leaves'], parent=q['parent'],
                                  leaf_node=q['leaf_node'], depth=d))
        self.cands = []
        for P_ in parts:
            leaves = P_['leaves']
            lid = np.full((T.H, T.W), -1, np.int64)
            for i, l in enumerate(leaves):
                lid[l['r0']:l['r0'] + l['size'], l['c0']:l['c0'] + l['size']] = i
            blk = lid[rows, cols]
            sblk = [lid[S['cell'] // T.W, S['cell'] % T.W] for S in (R['S'] for R in LR)]
            counts = np.bincount(np.concatenate(sblk), minlength=len(leaves))
            if P_['n'] > 1 and (counts >= min_s).sum() < 2:
                continue
            nb = len(leaves)
            full = binv * nb + blk
            uc, inv = np.unique(full, return_inverse=True)
            cblock = (uc % nb).astype(np.int64)
            cbase = (uc // nb).astype(np.int64)
            cnt = np.bincount(inv, minlength=len(uc)).astype(float)
            M = []
            for R in LR:
                lab = R['U']['lab'][dom]; ok = lab >= 0
                M.append(_row_norm(sparse.coo_matrix((np.ones(ok.sum()), (lab[ok], inv[ok])),
                                                     shape=(len(R['U']['area_m2']), len(uc)))))
            par = np.asarray(P_['parent'], np.int64)
            depth = np.zeros(len(par), np.int64)
            for i in range(1, len(par)):
                depth[i] = depth[par[i]] + 1 if par[i] >= 0 else 0
            for l in leaves:
                l['x0'] = T.grid.x0 + l['c0'] * T.cell; l['y1'] = T.grid.y1 - l['r0'] * T.cell
                l['side_m'] = l['size'] * T.cell
                l['w_m'] = max(0, min(l['size'], T.W - l['c0'])) * T.cell      # clipped to the grid
                l['h_m'] = max(0, min(l['size'], T.H - l['r0'])) * T.cell
            self.cands.append(dict(n=P_['n'], kind=P_['kind'], label=P_['label'], side_m=P_['side'] * T.cell,
                                   blk=blk.astype(np.int32), inv=inv.astype(np.int32), leaves=leaves,
                                   tree=dict(parent=par, order=np.argsort(depth, kind='stable'),
                                             leaf_node=np.asarray(P_['leaf_node'], np.int64)),
                                   ncombo=len(uc), cblock=cblock, ccls=cls[cbase], cnt=cnt, M=M, nblk=nb,
                                   sblk=sblk, occupied=int((counts > 0).sum()), rich=int((counts >= min_s).sum()),
                                   samples=counts))
        # unit means of the prior; operators
        pr = T.prior[dom]
        self.prior_dom = pr
        self.lab = [R['U']['lab'][dom] for R in LR]
        self.prior_u = []
        self.G = []
        for R, lab in zip(LR, self.lab):
            ok = lab >= 0; Ku = len(R['U']['area_m2'])
            c = np.bincount(lab[ok], minlength=Ku); s = np.bincount(lab[ok], pr[ok], minlength=Ku)
            self.prior_u.append(np.where(c > 0, s / np.maximum(c, 1), 0.5))
            self.G.append(_row_norm(R['C']['G']))
        self.unit_cells = [np.bincount(lab[lab >= 0], minlength=len(R['U']['area_m2'])) for R, lab in zip(LR, self.lab)]

    # ------------------------------------------------------------------ folds: square tiles over the samples
    def folds(self, K, seed):
        xs = np.concatenate([R['S']['x'] for R in self.LR]); ys = np.concatenate([R['S']['y'] for R in self.LR])
        nt = int(np.ceil(np.sqrt(4 * K)))
        bx = np.minimum(((xs - xs.min()) / (np.ptp(xs) + 1e-9) * nt).astype(int), nt - 1)
        by = np.minimum(((ys - ys.min()) / (np.ptp(ys) + 1e-9) * nt).astype(int), nt - 1)
        tiles = bx * nt + by; ut, ti = np.unique(tiles, return_inverse=True)
        rng = np.random.default_rng(seed)
        tf = rng.permutation(np.arange(len(ut)) % K)
        g = tf[ti]
        uniq = np.unique(g); g = np.searchsorted(uniq, g)              # drop empty groups
        out, i = [], 0
        for R in self.LR:
            n = len(R['S']['obs']); out.append(g[i:i + n]); i += n
        tile_m = max(np.ptp(xs), np.ptp(ys)) / nt
        return out, len(uniq), f'{len(uniq)} spatial-block folds ({nt} x {nt} tiles of about {tile_m / 1000:.1f} km over the samples)'


# --------------------------------------------------------------------------------------------- one training set
class State:
    """The model fitted on one training set (samples whose fold is not excluded): unmixing probabilities, rank of the
    data component, and per block-candidate the WofE weights and belief masses of every class combination."""

    def __init__(self, H, groups, excl):
        from scipy.special import ndtr
        from . import inverse
        T, LR = H.T, H.LR
        nd = len(H.dom)
        notP = np.ones(nd); seen_cell = np.zeros(nd, bool); inany = np.zeros(nd, bool)
        self.pu = []
        seen_units, seen_sizes = 0, 0.0
        for R, g, lab, uc in zip(LR, groups, H.lab, H.unit_cells):
            S = R['S']; o = S['obs']; m = R['m']
            tr = np.flatnonzero(~np.isin(g, list(excl)))
            Ku = len(R['U']['area_m2'])
            if len(tr) >= 3:
                x = inverse.solve(R['C']['G'], o, m, R['U']['edges'], R['C']['lam'], rows=tr, lb=0.5 * np.min(o) / m)
                p = ndtr((np.log(np.maximum(m * x, 1e-12)) - np.log(R['threshold'])) / R['sigma'])
                Gt = R['C']['G'][tr]
                seen = np.asarray(abs(Gt).sum(0)).ravel() > 0
            else:
                p = np.zeros(Ku); seen = np.zeros(Ku, bool)
            self.pu.append(p)
            ok = lab >= 0
            notP[ok] *= 1 - p[lab[ok]]; inany |= ok
            seen_cell[ok] |= seen[lab[ok]]
            seen_units += int(seen.sum()); seen_sizes += float(uc[seen].sum())
        Pc = 1 - notP
        base = float(Pc[seen_cell].mean()) if seen_cell.any() else 0.0
        Pc[~inany] = base
        self.Pc = Pc; self.seen = seen_cell
        u, ui, uc_ = np.unique(Pc, return_inverse=True, return_counts=True)
        self.Prank = _wrank(u, uc_.astype(float))[ui]
        self.Prank_u = []
        for lab, ucells in zip(H.lab, H.unit_cells):
            ok = lab >= 0
            s = np.bincount(lab[ok], self.Prank[ok], minlength=len(ucells))
            self.Prank_u.append(np.where(ucells > 0, s / np.maximum(ucells, 1), 0.5))
        a = seen_sizes / max(seen_units, 1)                # cells per training unit: counts -> unit equivalents
        self.a = max(a, 1.0)
        self.c = []
        t = Pc[seen_cell]
        for C in H.cands:
            inv = C['inv'][seen_cell]
            Nc = np.bincount(inv, minlength=C['ncombo']).astype(float) / self.a
            Dc = np.bincount(inv, t, minlength=C['ncombo']) / self.a
            self.c.append(self._tables(H, C, Nc, Dc))

    @staticmethod
    def _tables(H, C, Nc, Dc):
        """Per block (leaf) class distributions, each pulled by KAPPA pseudo-units towards its parent's (the parent's
        towards its own parent, up to the whole area): a subzone with few samples keeps the relation of the larger
        square it sits in, one with many learns its own."""
        nb = C['nblk']; out = dict(N=float(Nc.sum()), D=float(Dc.sum()))
        Ng, Dg = Nc.sum(), Dc.sum()
        rg = (Dg + EPS) / (Ng + 2 * EPS)
        tree = C.get('tree')
        Nb = np.bincount(C['cblock'], Nc, minlength=nb); Db = np.bincount(C['cblock'], Dc, minlength=nb)
        if tree is None:
            tree = dict(parent=np.array([-1] + [0] * nb) if nb > 1 else np.array([-1]),
                        leaf_node=np.arange(1, nb + 1) if nb > 1 else np.array([0]))
            tree['order'] = np.arange(len(tree['parent']))
        par, order, leaf_node = tree['parent'], tree['order'], tree['leaf_node']
        nn = len(par)

        def up(x):                                  # leaf sums -> node sums (every ancestor holds its leaves)
            a = np.zeros((nn,) + x.shape[1:]); np.add.at(a, leaf_node, x)
            for i in order[::-1]:
                if par[i] >= 0:
                    a[par[i]] += a[i]
            return a

        def down(cnt, base):                        # root = base; child = (own counts + KAPPA x parent) / (n + KAPPA)
            p = np.zeros((nn,) + np.shape(base)); p[order[0]] = base
            for i in order[1:]:
                v = cnt[i] + KAPPA * p[par[i]]
                p[i] = v / v.sum() if np.ndim(base) else v
            return p
        nN, nD = up(Nb), up(Db)
        r = np.zeros(nn); r[order[0]] = rg
        for i in order[1:]:
            r[i] = (nD[i] + KAPPA * r[par[i]]) / (nN[i] + KAPPA)
        rb = r[leaf_node]
        out['lz'] = np.log(rb / (1 - rb))[C['cblock']]
        nL = H.nL
        Wc = np.zeros((C['ncombo'], nL)); Bc = np.zeros((C['ncombo'], nL)); Dsc = np.zeros((C['ncombo'], nL))
        out['W_global'], out['W_block'] = [], []
        for L in range(nL):
            k = int(H.K[L]); cl = C['ccls'][:, L]
            Nk = np.bincount(cl, Nc, minlength=k); Dk = np.bincount(cl, Dc, minlength=k)
            pDg = (Dk + EPS) / (Dk.sum() + EPS * k); pNg = (Nk - Dk + EPS) / ((Nk - Dk).sum() + EPS * k)
            idx = C['cblock'] * k + cl
            Nbk = np.bincount(idx, Nc, minlength=nb * k).reshape(nb, k); Dbk = np.bincount(idx, Dc, minlength=nb * k).reshape(nb, k)
            pD = down(up(Dbk), pDg)[leaf_node]
            pN = down(up(np.maximum(Nbk - Dbk, 0)), pNg)[leaf_node]
            W = np.log(pD / pN)
            WD = pD / pN; WnD = (1 - pD) / np.maximum(1 - pN, 1e-12)
            miss = (getattr(H, 'missing', None) or [None] * nL)[L]
            if miss is not None and miss < k:       # missing data (unmapped): weight 0, no belief, no disbelief
                W[:, miss] = 0.0; WD[:, miss] = 0.0; WnD[:, miss] = 0.0
            Bel = WD / WD.sum(1, keepdims=True); Dis = WnD / WnD.sum(1, keepdims=True)
            f = 1.0 / np.maximum(Bel + Dis, 1.0); Bel *= f; Dis *= f          # Unc = 1 - Bel - Dis >= 0
            Wc[:, L] = W[C['cblock'], cl]; Bc[:, L] = Bel[C['cblock'], cl]; Dsc[:, L] = Dis[C['cblock'], cl]
            Wg = np.log(pDg / pNg)
            if miss is not None and miss < k:
                Wg[miss] = 0.0
            out['W_global'].append(Wg)
            out['W_block'].append(dict(W=W, Bel=Bel, Dis=Dis, N=Nbk, D=Dbk))
        out.update(Wc=Wc, Bc=Bc, Dc=Dsc)
        return out


def _quadtree(H_, W_, srow, scol, min_s, dmax, min_cells=8):
    """Adaptive subzones: start from one square over the grid; split a square into four while it is shallower than
    dmax, at least 2 x min_cells wide, and at least two of its quarters hold min_s samples (or one quarter holds
    2 x min_s, enough to be split again: samples crowded in one corner still get fine subzones). Quarters with few
    samples stay whole (as subzones pulled to their parent). Returns leaves (r0, c0, size, depth, label) and the node tree."""
    q = 2 ** max(int(dmax), 0)
    S0 = q * int(np.ceil(max(H_, W_) / q))       # halves exactly at every depth: square subzones nested in square parents
    nodes = [dict(r0=0, c0=0, size=S0, depth=0, parent=-1, label='Q')]
    leaves, leaf_node = [], []
    stack = [0]
    while stack:
        i = stack.pop(); nd = nodes[i]
        kids = []
        if nd['depth'] < dmax and nd['size'] >= 2 * min_cells:
            h = nd['size'] // 2
            for k, (dr, dc) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                r0, c0 = nd['r0'] + dr * h, nd['c0'] + dc * h
                if r0 >= H_ or c0 >= W_:
                    continue
                cnt = int(((srow >= r0) & (srow < r0 + h) & (scol >= c0) & (scol < c0 + h)).sum())
                kids.append((r0, c0, h, cnt, k))
        if kids and (sum(c >= min_s for *_, c, _ in kids) >= 2 or max(c for *_, c, _ in kids) >= 2 * min_s):
            for r0, c0, h, cnt, k in sorted(kids, key=lambda t: -t[4]):
                nodes.append(dict(r0=r0, c0=c0, size=h, depth=nd['depth'] + 1, parent=i, label=f'{nd["label"]}{k + 1}'))
                stack.append(len(nodes) - 1)
        else:
            leaves.append(dict(r0=nd['r0'], c0=nd['c0'], size=nd['size'], depth=nd['depth'],
                               label=nd['label'] if nd['label'] != 'Q' else 'whole area'))
            leaf_node.append(i)
    order = sorted(range(len(leaves)), key=lambda j: (leaves[j]['r0'], leaves[j]['c0']))
    leaves = [leaves[j] for j in order]; leaf_node = [leaf_node[j] for j in order]
    for l in leaves:                                # Q.2.4 = second quarter, then its fourth quarter
        l['label'] = 'Q' + '.'.join(l['label'][1:]) if l['label'].startswith('Q') and len(l['label']) > 1 else l['label']
    return dict(leaves=leaves, parent=np.array([n['parent'] for n in nodes], np.int64), leaf_node=np.array(leaf_node, np.int64))


# --------------------------------------------------------------------------------------------- the model
def decode(g, H):
    g = np.clip(np.asarray(g, float), 0, 1)
    w = g[:4].copy()
    if H.nL == 0:
        w[:2] = 0
    if w.sum() < 1e-6:
        w = np.array([1, 1, 1, 1.0]) if H.nL else np.array([0, 0, 1, 1.0])
    w = w / w.sum()
    alpha = g[4:4 + H.nL] if H.nL else np.zeros(0)
    ci = min(int(g[4 + H.nL] * len(H.cands)), len(H.cands) - 1) if len(g) > 4 + H.nL else 0
    return w, alpha, ci


def combo_scores(tab, alpha):
    """WofE logit and Dempster-Shafer belief masses of every class combination, for reliabilities alpha."""
    zW = tab['lz'] + (tab['Wc'] @ alpha if len(alpha) else 0.0)
    n = len(tab['lz'])
    if not len(alpha):
        return zW, np.zeros(n), np.zeros(n), np.ones(n)
    B = alpha[0] * tab['Bc'][:, 0]; D = alpha[0] * tab['Dc'][:, 0]; U = 1 - B - D
    for L in range(1, len(alpha)):
        b2 = alpha[L] * tab['Bc'][:, L]; d2 = alpha[L] * tab['Dc'][:, L]; u2 = 1 - b2 - d2
        beta = np.maximum(1 - B * d2 - D * b2, 1e-9)
        B, D, U = (B * b2 + B * u2 + b2 * U) / beta, (D * d2 + D * u2 + d2 * U) / beta, U * u2 / beta
    return zW, B, D, U


class Model:
    def __init__(self, H, st, g):
        self.w, self.alpha, self.ci = decode(g, H)
        C = H.cands[self.ci]; tab = st.c[self.ci]
        self.zW, self.B, self.D, self.U = combo_scores(tab, self.alpha)
        self.rW = _wrank(self.zW, C['cnt']) if H.nL else np.zeros(C['ncombo'])
        self.rB = _wrank(self.B, C['cnt']) if H.nL else np.zeros(C['ncombo'])
        self.H, self.st, self.C, self.tab = H, st, C, tab

    def unit_score(self, l):
        M = self.C['M'][l]; w = self.w
        return w[0] * (M @ self.rW) + w[1] * (M @ self.rB) + w[2] * self.H.prior_u[l] + w[3] * self.st.Prank_u[l]

    def predict(self, l, rows):
        return np.asarray(self.H.G[l][rows] @ self.unit_score(l)).ravel()

    def factors(self, l, rows):
        """Out-of-fold candidate factors at the samples: the upstream mean of each layer's weight, the plausibility
        and the unmixing probability (all through the sample's forward operator)."""
        M = self.C['M'][l]; Gr = self.H.G[l][rows]; out = {}
        for L, e in enumerate(self.H.ev):
            out[e['name'] + ' (favourability)'] = np.asarray(Gr @ (M @ self.tab['Wc'][:, L])).ravel()
        out['Plausibility prior'] = np.asarray(Gr @ self.H.prior_u[l]).ravel()
        out['Unmixing probability'] = np.asarray(Gr @ self.st.Prank_u[l]).ravel()
        return out


def fold_preds(H, st, g, groups, test):
    m = Model(H, st, g)
    return [m.predict(l, np.flatnonzero(gr == test)) for l, gr in enumerate(groups)]


# --------------------------------------------------------------------------------------------- the run
def run(T, LR, params, occ, seed, log=print, cancel=lambda: False, progress=lambda *a, **k: None):
    """Fit, cross-validate and map the hybrid. Returns (maps, summary) or (None, summary with the reason)."""
    from ..engine.optimizers import OPTIMISERS, Cancelled, optimise
    t_start = time.time()
    evidence = getattr(T, 'evidence', None) or []
    nS = sum(len(R['S']['obs']) for R in LR)
    if nS < 20:
        return None, dict(skipped=f'Not run: {nS} samples (at least 20 are needed for a cross-validated hybrid).')
    H = Setup(T, LR, evidence, params, seed, log)
    if not H.cands:
        return None, dict(skipped='Not run: no block partition fits the samples.')
    K = int(params.get('hybrid_folds', 5))
    groups, nG, fold_desc = H.folds(K, seed + 17)
    if nG < 3:
        return None, dict(skipped='Not run: the samples fall in fewer than 3 spatial folds.')
    names = [o.strip() for o in str(params.get('hybrid_optimisers', 'DE,PSO,GA,Wildcat,DogMating')).split(',')
             if o.strip() in OPTIMISERS] or ['DE']
    budget = int(params.get('hybrid_budget', 120))
    minutes = float(params.get('hybrid_minutes', 10))
    D = 4 + H.nL + 1
    kind = str(params.get('hybrid_objective', 'blend'))
    thr = [float(R['threshold']) for R in LR]
    log(f'Hybrid: {H.nL} evidence layers ({", ".join(e["name"] for e in evidence) or "none"}); block candidates '
        + ', '.join(f'{C["label"]} ({C["side_m"] / 1000:.1f} km{" smallest" if C["kind"] == "adaptive" else ""})' for C in H.cands)
        + f'; {fold_desc}; optimisers {", ".join(names)}, {budget} evaluations each.')
    cache = {}

    def state(excl):
        key = frozenset(excl)
        if key not in cache:
            if cancel():
                raise Cancelled()
            cache[key] = State(H, groups, key)
        return cache[key]

    n_runs = (nG + 1) * len(names)
    per_run = max(5.0, minutes * 60 / n_runs)
    done = [0]

    def search(train_groups, tag, s0):
        """Every optimiser maximises the cross-validated correlation over the given training groups."""
        inner = [(state(set(range(nG)) - set(train_groups) | {g}), g) for g in train_groups]
        obs_in = [np.concatenate([R['S']['obs'][gr == g] for _, g in inner]) for R, gr in zip(LR, groups)]

        def f(gv):                                  # held-out predictions of the inner folds, pooled per layer
            P = [fold_preds(H, st, gv, groups, g) for st, g in inner]
            v = _wscore([np.concatenate([p[l] for p in P]) for l in range(len(LR))], obs_in, thr, kind)
            return v if v is not None else -1.0
        res = {}
        for j, nm in enumerate(names):
            obj = optimise(nm, f, D, budget, s0 + 31 * j, pop=12, cancel=cancel, deadline=time.time() + per_run)
            res[nm] = dict(best=float(obj.best), g=obj.bestg, evals=obj.n, hist=list(obj.hist), timed_out=obj.timed_out)
            done[0] += 1
            progress(done[0] / (n_runs + 1), f'Hybrid {tag}: {nm} inner correlation {obj.best:.3f}')
        best = max(res, key=lambda k: res[k]['best'])
        return best, res

    fixed = dict(data=np.r_[0, 0, 0, 1, np.ones(H.nL), 0], prior=np.r_[0, 0, 1, 0, np.ones(H.nL), 0],
                 wofe=np.r_[1, 0, 0, 0, np.ones(H.nL), 0], ebf=np.r_[0, 1, 0, 0, np.ones(H.nL), 0],
                 equal=np.r_[1, 1, 1, 1, np.ones(H.nL), 0])
    if not H.nL:
        fixed.pop('wofe'); fixed.pop('ebf'); fixed.pop('equal')
    methods = ['hybrid'] + list(fixed) + ['idw'] + [f'opt:{nm}' for nm in names]
    oof = {k: [np.full(len(R['S']['obs']), np.nan) for R in LR] for k in methods}
    abl_keys = [e['name'] + ' (favourability)' for e in evidence] + ['Plausibility prior', 'Unmixing probability']
    oof_abl = {k: [np.full(len(R['S']['obs']), np.nan) for R in LR] for k in abl_keys}
    fac = [dict() for _ in LR]
    outer = []
    for f in range(nG):
        tr = [g for g in range(nG) if g != f]
        best, res = search(tr, f'fold {f + 1}/{nG}', seed + 1000 * (f + 1))
        st = state({f})
        row = dict(fold=f + 1, optimiser=best, inner={k: round(v['best'], 4) for k, v in res.items()})
        gbest = res[best]['g']
        m = Model(H, st, gbest)
        row['blocks'] = H.cands[m.ci]['label']
        for l, gr in enumerate(groups):
            rows = np.flatnonzero(gr == f)
            if not len(rows):
                continue
            oof['hybrid'][l][rows] = m.predict(l, rows)
            for k, gv in fixed.items():
                oof[k][l][rows] = Model(H, st, gv).predict(l, rows)
            for nm in names:
                oof[f'opt:{nm}'][l][rows] = Model(H, st, res[nm]['g']).predict(l, rows)
            oof['idw'][l][rows] = _idw(LR[l]['S'], np.flatnonzero(gr != f), rows)
            for k, v in m.factors(l, rows).items():
                fac[l].setdefault(k, np.full(len(gr), np.nan))[rows] = v
            for L, e in enumerate(evidence):
                g2 = gbest.copy(); g2[4 + L] = 0
                oof_abl[e['name'] + ' (favourability)'][l][rows] = Model(H, st, g2).predict(l, rows)
            for k, wi in (('Plausibility prior', 2), ('Unmixing probability', 3)):
                g2 = gbest.copy(); g2[wi] = 0
                if g2[:4].sum() < 1e-6:
                    g2[:4] = 0; g2[0 if wi != 0 else 1] = 1
                oof_abl[k][l][rows] = Model(H, st, g2).predict(l, rows)
        row['outer'] = {k: _wscore([oof[k][l][gr == f] for l, gr in enumerate(groups)],
                                   [LR[l]['S']['obs'][gr == f] for l, gr in enumerate(groups)], thr, kind) for k in methods}
        outer.append(row)
        log(f'Hybrid fold {f + 1}/{nG}: optimiser {best} (inner {res[best]["best"]:.3f}), blocks {row["blocks"]}; '
            f'held-out correlation {row["outer"]["hybrid"]:.3f} against {row["outer"]["data"]:.3f} for the unmixing alone.')
    # final model on all samples
    best, res_final = search(list(range(nG)), 'final', seed + 99)
    st_all = state(set())
    gstar = res_final[best]['g']
    mf = Model(H, st_all, gstar)
    summary = _summary(H, LR, groups, nG, fold_desc, names, methods, oof, outer, best, res_final, mf, evidence, params, thr, kind)
    summary['blocks_analysis'] = _blocks(H, LR, mf, oof, oof_abl, fac, summary)
    maps, mstats = _maps(T, H, mf, st_all, occ)
    summary.update(mstats)
    summary['interpretation'] = _interpret(summary, evidence)
    summary['minutes'] = round((time.time() - t_start) / 60, 2)
    log(f'Hybrid: final optimiser {best}, blocks {mf.C["label"]}; outer cross-validated correlation '
        f'{summary["cv"]["hybrid"]["pooled"]:.3f} (unmixing alone {summary["cv"]["data"]["pooled"]:.3f}, inverse-distance '
        f'{summary["cv"]["idw"]["pooled"]:.3f}; {OBJ_LABEL[kind]}); {summary["minutes"]:.1f} min.')
    return maps, summary


def _idw(S, tr, te):
    from scipy.spatial import cKDTree
    if len(tr) < 1:
        return np.full(len(te), np.nan)
    xy = np.column_stack([S['x'], S['y']]); lo = np.log(S['obs'])
    k = min(8, len(tr))
    d, i = cKDTree(xy[tr]).query(xy[te], k=k)
    d = np.asarray(d).reshape(len(te), k); i = np.asarray(i).reshape(len(te), k)
    w = 1.0 / np.maximum(d, 1.0) ** 2
    return (w * lo[tr][i]).sum(1) / w.sum(1)


def _wscore(preds, obss, thrs, kind='spearman'):
    num, den = 0.0, 0
    for p, o, t in zip(preds, obss, thrs):
        ok = np.isfinite(p)
        if ok.sum() >= 3:
            r = _metric(p[ok], o[ok], t, kind)
            if np.isfinite(r):
                num += r * ok.sum(); den += ok.sum()
    return round(num / den, 4) if den else None


def _pooled(oof_k, LR, thr, kind):
    return _wscore(oof_k, [R['S']['obs'] for R in LR], thr, kind)


def _boot_diff(a, b, LR, thr, kind, B=1000, seed=0):
    """Paired bootstrap (resampling samples within each layer) of pooled Spearman(a) - Spearman(b)."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        pa, pb, oo = [], [], []
        for l, R in enumerate(LR):
            n = len(R['S']['obs']); i = rng.integers(0, n, n)
            pa.append(a[l][i]); pb.append(b[l][i]); oo.append(R['S']['obs'][i])
        x, y = _wscore(pa, oo, thr, kind), _wscore(pb, oo, thr, kind)
        if x is not None and y is not None:
            d.append(x - y)
    if len(d) < 50:
        return None
    return dict(diff=round(float(np.median(d)), 4), lo=round(float(np.percentile(d, 2.5)), 4), hi=round(float(np.percentile(d, 97.5)), 4))


OBJ_LABEL = dict(blend='mean of Spearman rho and the rank-biserial correlation with the anomalous samples',
                 spearman='Spearman rho with the measured values', anomaly='rank-biserial correlation with the anomalous samples')
METHOD_LABEL = dict(hybrid='Optimised hybrid (nested: optimiser chosen inside each fold)', data='Unmixing alone',
                    prior='Knowledge-driven plausibility alone', wofe='Weights of evidence alone (all reliabilities 1)',
                    ebf='Evidential belief alone (all reliabilities 1)', equal='Equal-weight hybrid (no optimiser)',
                    idw='Inverse-distance weighting of neighbouring samples (no geology, no transport model)')


def _summary(H, LR, groups, nG, fold_desc, names, methods, oof, outer, best, res_final, mf, evidence, params, thr, kind):
    cv = {}
    for k in methods:
        folds = [r['outer'][k] for r in outer if r['outer'][k] is not None]
        cv[k] = dict(label=METHOD_LABEL.get(k, f'Hybrid tuned by {k[4:]} in every fold'), pooled=_pooled(oof[k], LR, thr, kind),
                     spearman=_pooled(oof[k], LR, thr, 'spearman'), anomaly=_pooled(oof[k], LR, thr, 'anomaly'),
                     fold_mean=round(float(np.mean(folds)), 4) if folds else None,
                     fold_sd=round(float(np.std(folds)), 4) if folds else None, folds=folds,
                     per_layer={R['S']['name']: _wscore([oof[k][l]], [R['S']['obs']], [thr[l]], kind) for l, R in enumerate(LR)})
    comp = {}
    for k in ('data', 'idw', 'equal', 'prior'):
        if k in oof:
            comp[k] = _boot_diff(oof['hybrid'], oof[k], LR, thr, kind, 1000, 7)
    w, alpha, ci = mf.w, mf.alpha, mf.ci
    C = H.cands[ci]
    layers = []
    tab = mf.tab
    for L, e in enumerate(evidence):
        Wg = tab['W_global'][L]
        n_cls = len(Wg)
        order = np.argsort(-Wg)
        layers.append(dict(name=e['name'], key=e['key'], note=e['note'], alpha=round(float(alpha[L]), 3),
                           contrast=round(float(alpha[L] * (Wg.max() - Wg.min())), 3),
                           classes=[dict(label=e['labels'][k] if k < len(e['labels']) else str(k), W=round(float(Wg[k]), 3),
                                         Bel=round(float(tab['W_block'][L]['Bel'].mean(0)[k]), 3),
                                         Dis=round(float(tab['W_block'][L]['Dis'].mean(0)[k]), 3),
                                         train_cells=int(round(tab['W_block'][L]['N'].sum(0)[k] * mf.st.a)),
                                         soft_deposit_units=round(float(tab['W_block'][L]['D'].sum(0)[k]), 2))
                                    for k in range(n_cls)],
                           favourable=[e['labels'][k] for k in order if k < len(e['labels']) and Wg[k] > 0
                                       and k != e.get('missing')][:2],
                           unfavourable=[e['labels'][k] for k in order[::-1] if k < len(e['labels']) and Wg[k] < 0
                                         and k != e.get('missing')][:2]))
    # conditional independence check on the training ground (WofE with the fitted reliabilities, no rank)
    st = mf.st
    post = 1 / (1 + np.exp(-mf.zW))
    inv = C['inv'][st.seen]
    expected = float(post[inv].sum()) / st.a; observed = float(st.Pc[st.seen].sum()) / st.a
    ci_ratio = expected / observed if observed > 0 else None
    choice_counts = {}
    for r in outer:
        choice_counts[r['optimiser']] = choice_counts.get(r['optimiser'], 0) + 1
    block_counts = {}
    for r in outer:
        block_counts[r['blocks']] = block_counts.get(r['blocks'], 0) + 1
    better = comp.get('data')
    verdict = ('better than the unmixing alone' if better and better['lo'] > 0 else
               'worse than the unmixing alone' if better and better['hi'] < 0 else
               'not distinguishable from the unmixing alone' if better else 'not compared')
    return dict(fold_desc=fold_desc, n_folds=nG, optimisers=names, budget=int(params.get('hybrid_budget', 120)),
                objective=kind, objective_label=OBJ_LABEL[kind],
                anomalous={R['S']['name']: dict(threshold=round(t, 4), n=int((R['S']['obs'] >= t).sum()), of=len(R['S']['obs']))
                           for R, t in zip(LR, thr)},
                cv=cv, compare=comp, verdict=verdict, outer=outer, optimiser_choice=choice_counts, block_choice=block_counts,
                final=dict(optimiser=best, inner={k: round(v['best'], 4) for k, v in res_final.items()},
                           evals={k: v['evals'] for k, v in res_final.items()},
                           timed_out=[k for k, v in res_final.items() if v['timed_out']],
                           hist={k: v['hist'] for k, v in res_final.items()},
                           weights={c: round(float(x), 3) for c, x in zip(COMP, w)},
                           blocks=C['label'], block_kind=C['kind'], n_subzones=int(C['nblk']),
                           block_side_m=round(C['side_m'], 1), n_blocks_occupied=C['occupied'],
                           subzones=[dict(id=i, label=l['label'], depth=int(l['depth']), side_m=round(l['side_m'], 1),
                                          samples=int(C['samples'][i]),
                                          bounds=[round(l['x0'], 1), round(l['y1'] - l['side_m'], 1),
                                                  round(l['x0'] + l['side_m'], 1), round(l['y1'], 1)])
                                     for i, l in enumerate(C['leaves']) if l['w_m'] > 0 and l['h_m'] > 0],
                           candidates=[dict(label=c['label'], kind=c['kind'], n=int(c['nblk']), side_m=round(c['side_m'], 1),
                                            rich_blocks=c['rich']) for c in H.cands]),
                evidence=layers, ci_ratio=round(ci_ratio, 3) if ci_ratio else None,
                training=dict(soft_deposit_units=round(observed, 2), unit_cells=round(st.a, 1),
                              training_km2=round(float(st.seen.sum()) * H.T.cell ** 2 / 1e6, 2)))


def _blocks(H, LR, mf, oof, oof_abl, fac, summary):
    """Per block and layer: out-of-fold correlation; for moderate and high, the associative-factor analysis."""
    from scipy.stats import spearmanr, t as tdist
    C = mf.C
    if C['nblk'] == 1:                # one block: analyse the candidate with the most subzones that has two rich ones
        alt = [c for c in H.cands if c['nblk'] > 1 and c['rich'] >= 2]
        C = max(alt, key=lambda c: (c['kind'] == 'adaptive', c['nblk'])) if alt else C
    rows = []
    for l, R in enumerate(LR):
        S = R['S']; o = S['obs']
        sb = C['sblk'][l]
        for b in np.unique(sb):
            idx = np.flatnonzero(sb == b)
            p = oof['hybrid'][l][idx]; ok = np.isfinite(p)
            idx = idx[ok]; p = p[ok]
            if b < 0:
                continue
            L = C['leaves'][int(b)]
            x0 = L['x0']; y1 = L['y1']
            r = dict(block=int(b), label=L['label'], depth=int(L['depth']), layer=S['name'], n=int(len(idx)),
                     bounds=[round(x0, 1), round(y1 - L['side_m'], 1), round(x0 + L['side_m'], 1), round(y1, 1)],
                     side_m=round(L['side_m'], 1))
            if len(idx) < 8 or np.ptp(o[idx]) == 0:
                r.update(rho=None, p=None, strength='too few samples' if len(idx) < 8 else 'constant values')
                rows.append(r); continue
            rho, pv = spearmanr(p, o[idx])
            if not np.isfinite(rho):
                r.update(rho=None, p=None, strength='not computed', interpretation=f'{r["label"]}: the predictions do not vary here.')
                rows.append(r); continue
            r.update(rho=round(float(rho), 3), p=round(float(pv), 4), strength=_strength(rho),
                     rho_data=_r(oof['data'][l][idx], o[idx]), rho_idw=_r(oof['idw'][l][idx], o[idx]))
            if r['strength'] in ('high', 'moderate'):
                r['factors'] = _factor_analysis(o[idx], {k: v[idx] for k, v in fac[l].items()}, tdist)
                drop = {}
                for k, arr in oof_abl.items():
                    q = arr[l][idx]
                    if np.isfinite(q).all():
                        rr = _spear(q, o[idx])
                        drop[k] = round(float(rho - rr), 3) if np.isfinite(rr) else None
                r['drop_one'] = drop
                r['interpretation'] = _block_text(r)
            else:
                r['interpretation'] = _block_text(r)
            rows.append(r)
    return dict(blocks=C['label'], kind=C['kind'], n_subzones=int(C['nblk']), side_m=round(C['side_m'], 1), rows=rows,
                subzones=[dict(id=i, label=l['label'], depth=int(l['depth']), side_m=round(l['side_m'], 1),
                               samples=int(C['samples'][i]),
                               bounds=[round(l['x0'], 1), round(l['y1'] - l['side_m'], 1), round(l['x0'] + l['side_m'], 1), round(l['y1'], 1)])
                          for i, l in enumerate(C['leaves']) if l['w_m'] > 0 and l['h_m'] > 0],
                note=(('the model uses one block (the whole area); the analysis uses the '
                       + ('adaptive subzones (split only where the samples support it)' if C['kind'] == 'adaptive' else 'finest candidate split'))
                      if mf.C['nblk'] == 1 and C['nblk'] > 1 else 'the blocks (subzones) of the final model'))


def _r(a, b):
    ok = np.isfinite(a)
    v = _spear(a[ok], b[ok]) if ok.sum() >= 3 else np.nan
    return round(float(v), 3) if np.isfinite(v) else None


def _factor_analysis(obs, F, tdist):
    """Rank correlation, partial correlation and eigen-decomposition of the gold with its candidate factors."""
    names = [k for k, v in F.items() if np.isfinite(v).all() and len(np.unique(np.round(v, 9))) >= 3]
    n = len(obs)
    X = np.column_stack([_ranks(np.log(obs))] + [_ranks(F[k]) for k in names]) if names else None
    out = dict(variables=names)
    if X is None:
        return out
    Rm = np.corrcoef(X, rowvar=False)
    Rm = np.atleast_2d(Rm)
    simple = []
    for i, k in enumerate(names, 1):
        r = float(Rm[0, i]); tt = r * np.sqrt(max(n - 2, 1) / max(1 - r * r, 1e-12))
        simple.append(dict(factor=k, rho=round(r, 3), p=round(float(2 * tdist.sf(abs(tt), max(n - 2, 1))), 4)))
    out['simple'] = simple
    k = len(names)
    if n > k + 3:
        P = np.linalg.pinv(Rm)
        part = []
        df = n - 2 - (k - 1)
        for i, nm in enumerate(names, 1):
            r = float(-P[0, i] / np.sqrt(max(P[0, 0] * P[i, i], 1e-12)))
            r = max(min(r, 0.999), -0.999)
            tt = r * np.sqrt(max(df, 1) / (1 - r * r))
            part.append(dict(factor=nm, partial=round(r, 3), p=round(float(2 * tdist.sf(abs(tt), max(df, 1))), 4)))
        out['partial'] = part
    ev, V = np.linalg.eigh(Rm)
    o = np.argsort(ev)[::-1]; ev = np.maximum(ev[o], 0); V = V[:, o]
    load = V * np.sqrt(ev)
    labels = ['gold (measured)'] + names
    out['eigen'] = [dict(component=i + 1, eigenvalue=round(float(e), 3), share=round(float(e / ev.sum()), 3), kaiser=bool(e > 1),
                         loadings={lb: round(float(load[j, i]), 3) for j, lb in enumerate(labels)}) for i, e in enumerate(ev)]
    kai = [i for i, e in enumerate(ev) if e > 1] or [0]
    i = max(kai, key=lambda i: abs(load[0, i]))
    sgn = np.sign(load[0, i])
    members = [names[j - 1] for j in range(1, len(labels)) if abs(load[j, i]) >= 0.5 and np.sign(load[j, i]) == sgn]
    out['associative_factor'] = dict(component=i + 1, eigenvalue=round(float(ev[i]), 3), gold_loading=round(float(load[0, i]), 3),
                                     with_gold=members,
                                     against_gold=[names[j - 1] for j in range(1, len(labels))
                                                   if abs(load[j, i]) >= 0.5 and np.sign(load[j, i]) == -sgn])
    return out


def _block_text(r):
    s = r['strength']
    head = f'{r["label"]} ({r["layer"]}, {r["n"]} samples): '
    if s in ('too few samples', 'constant values', 'not computed'):
        return head + 'not enough samples to judge.'
    sig = 'significant' if r['p'] is not None and r['p'] < 0.05 else 'not significant at 5%'
    t = head + f'held-out predictions and measured gold correlate {s}ly (rho {r["rho"]:.2f}, {sig}; the unmixing alone ' \
               f'{r["rho_data"] if r["rho_data"] is not None else float("nan"):.2f}, inverse distance ' \
               f'{r["rho_idw"] if r["rho_idw"] is not None else float("nan"):.2f}).' if s != 'inverse' else \
        head + f'the predictions run against the measured gold (rho {r["rho"]:.2f}): the model does not hold in this block; ' \
               f'its geology or transport differs from the rest, or the samples are too few or too noisy.'
    if s == 'weak':
        t = head + f'only a weak correlation (rho {r["rho"]:.2f}): the model adds little here.'
    fa = r.get('factors')
    if fa and fa.get('partial'):
        top = sorted(fa['partial'], key=lambda d: -d['partial'])
        pos = [d for d in top if d['partial'] >= 0.2 and d['p'] < 0.1]
        if pos:
            t += ' Gold goes with ' + ', '.join(f'{d["factor"].lower()} (partial rho {d["partial"]:.2f})' for d in pos[:3]) \
                 + ' with the other factors held fixed.'
        else:
            t += ' No single factor stands out once the others are held fixed.'
    if fa and fa.get('associative_factor'):
        a = fa['associative_factor']
        if a['with_gold']:
            t += f' Component {a["component"]} (eigenvalue {a["eigenvalue"]:.2f}) groups the gold with ' \
                 + ', '.join(x.lower() for x in a['with_gold']) + '.'
    dr = r.get('drop_one') or {}
    if dr:
        k = max(dr, key=lambda k: dr[k] if dr[k] is not None else -9)
        if dr[k] is not None and dr[k] > 0.02:
            t += f' Switching off {k.lower()} lowers the correlation most (by {dr[k]:.2f}).'
    if s in ('high', 'moderate'):
        t += ' These are associations the data support, not proven causes.'
    return t


def _maps(T, H, mf, st, occ):
    n = T.n; dom = H.dom
    inv = mf.C['inv']
    w = mf.w
    raw = w[0] * mf.rW[inv] + w[1] * mf.rB[inv] + w[2] * H.prior_dom + w[3] * st.Prank
    u, ui, uc = np.unique(raw, return_inverse=True, return_counts=True)
    hs = _wrank(u, uc.astype(float))[ui]
    def full(v):
        a = np.full(n, np.nan); a[dom] = v
        return a
    hyb = full(hs)
    cls = np.full(n, np.nan)
    for t, c, _ in CLASSES:
        sel = np.isnan(cls) & (hyb >= t)
        cls[sel] = c
    cls[~np.isfinite(hyb)] = np.nan
    post = 1 / (1 + np.exp(-mf.zW))
    # the same combination without the plausibility prior: the Boolean aggregator uses it when the prior IS the
    # hard-rock map, so that map is not counted twice
    wn = w[[0, 1, 3]]
    raw_np = (wn[0] * mf.rW[inv] + wn[1] * mf.rB[inv] + wn[2] * st.Prank) / max(float(wn.sum()), 1e-9)
    u2, ui2, uc2 = np.unique(raw_np, return_inverse=True, return_counts=True)
    maps_np = full(_wrank(u2, uc2.astype(float))[ui2])
    maps = dict(hybrid_score=hyb, hybrid_class=cls, hybrid_score_noprior=maps_np, wofe_posterior=full(post[inv]), ebf_belief=full(mf.B[inv]),
                ebf_disbelief=full(mf.D[inv]), ebf_uncertainty=full(mf.U[inv]), ebf_plausibility=full(mf.B[inv] + mf.U[inv]),
                hybrid_data_p=full(st.Pc), hybrid_block=full(mf.C['blk'].astype(float)))
    stats = dict(class_area={lab: round(float(np.sum(cls == c)) * T.cell ** 2 / 1e6, 3) for _, c, lab in CLASSES})
    if len(occ):
        v = hyb[occ]; v = v[np.isfinite(v)]
        if len(v):
            stats['occurrences'] = dict(n=int(len(v)), median_percentile=round(float(np.median(v)), 3),
                                        in_top10=int((v >= 0.9).sum()), in_top25=int((v >= 0.75).sum()))
            if len(v) >= 3:
                stats['occurrences']['auc'] = round(float(np.mean(v)), 3)   # mean percentile = ROC-AUC against all cells
    return maps, stats


def _interpret(s, evidence):
    out = []
    cv = s['cv']; h = cv['hybrid']; d = cv['data']; idw = cv['idw']
    cmp_ = s['compare'].get('data')
    f3 = lambda k, m: (f'{cv[k][m]:.2f}' if cv[k].get(m) is not None else 'n/a')
    out.append(f'Cross-validated on {s["fold_desc"]}, scored by the {s["objective_label"]}: optimised hybrid {f3("hybrid", "pooled")}, '
               f'unmixing alone {f3("data", "pooled")}, inverse-distance weighting of the neighbours {f3("idw", "pooled")}. '
               f'Spearman over all samples: {f3("hybrid", "spearman")}, {f3("data", "spearman")} and {f3("idw", "spearman")}; '
               f'rank-biserial with the anomalous samples: {f3("hybrid", "anomaly")}, {f3("data", "anomaly")} and {f3("idw", "anomaly")}.')
    if cmp_:
        out.append(f'Hybrid minus unmixing alone: {cmp_["diff"]:+.2f} (95% bootstrap interval {cmp_["lo"]:+.2f} to {cmp_["hi"]:+.2f}): '
                   f'the hybrid is {s["verdict"]}.')
    ci = s['compare'].get('idw')
    if ci:
        out.append(f'Against inverse-distance weighting: {ci["diff"]:+.2f} ({ci["lo"]:+.2f} to {ci["hi"]:+.2f})'
                   + ('; nearby samples alone predict as well or better, so the map adds most where there are no samples.'
                      if ci['hi'] < 0 or ci['lo'] < 0 else '.'))
    f = s['final']
    oc = ', '.join(f'{k} {v}x' for k, v in sorted(s['optimiser_choice'].items(), key=lambda t: -t[1]))
    out.append(f'Optimiser: {f["optimiser"]} gave the best cross-validated correlation for the final model '
               f'({", ".join(f"{k} {v:.3f}" for k, v in f["inner"].items())}); chosen in the outer folds: {oc}.')
    bc = ', '.join(f'{k}: {v}' for k, v in sorted(s['block_choice'].items(), key=lambda t: str(t[0])))
    if f.get('block_kind') == 'adaptive':
        out.append(f'Subzones: {f["blocks"]}, smallest {f["block_side_m"] / 1000:.2f} km. The area was split into quarters '
                   'only where at least two quarters hold enough samples, so dense ground has small subzones and sparse '
                   'ground stays in larger ones; each subzone keeps its own evidence weights, pulled first to its parent '
                   'zone and then to the region where it has few samples'
                   + f'; chosen in the outer folds: {bc}.')
    else:
        out.append(f'Block size: {f["blocks"]} blocks of {f["block_side_m"] / 1000:.1f} km'
               + (' (one model for the whole area)' if f.get('n_subzones', 2) == 1 else ' (each block keeps its own evidence weights, pulled to the regional ones where it has few samples)')
               + f'; chosen in the outer folds: {bc}.')
    wt = f['weights']
    out.append('Weights of the final combination: ' + ', '.join(f'{COMP_LABEL[k].lower()} {v:.2f}' for k, v in wt.items()) + '.')
    lay = sorted(s['evidence'], key=lambda e: -e['contrast'])
    for e in lay[:3]:
        if e['contrast'] > 0.2:
            out.append(f'{e["name"]} (reliability {e["alpha"]:.2f}, contrast {e["contrast"]:.2f}): favourable '
                       + (', '.join(e['favourable']) or 'none') + '; unfavourable ' + (', '.join(e['unfavourable']) or 'none') + '.')
    if s.get('ci_ratio'):
        r = s['ci_ratio']
        out.append(f'Conditional independence (weights of evidence): predicted / observed soft deposit count {r:.2f}'
                   + (' - within 0.85-1.15.' if 0.85 <= r <= 1.15 else
                      ' - outside 0.85-1.15: the layers overlap in what they say; read the WofE posterior as a ranking, not a probability.'))
    oc_ = s.get('occurrences')
    if oc_:
        out.append(f'Known occurrences (not used to train): median hybrid percentile {oc_["median_percentile"]:.2f}; '
                   f'{oc_["in_top10"]} of {oc_["n"]} in the top 10% of the area.')
    hi = [r for r in s['blocks_analysis']['rows'] if r.get('strength') in ('high', 'moderate')]
    inv_ = [r for r in s['blocks_analysis']['rows'] if r.get('strength') == 'inverse']
    out.append(f'Blocks: {len(hi)} with a moderate or high held-out correlation, {len(inv_)} where the model runs against the data.')
    return out
