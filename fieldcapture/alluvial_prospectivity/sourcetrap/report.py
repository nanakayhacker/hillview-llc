"""Report of a Source -> Pathway -> Trap run (blocks for the shared PDF / Word writers)."""
from __future__ import annotations

import numpy as np

REFERENCES = [
    'Hawkes, H.E. (1976). The downstream dilution of stream sediment anomalies. Journal of Geochemical Exploration 6, 345-358.',
    'Moon, C.J. (1999). Towards a quantitative model of downstream dilution of point source geochemical anomalies '
    '(doi:10.1016/S0375-6742(98)00065-X).',
    'Lipp, A.G., Roberts, G.G., Whittaker, A.C., Gowing, C.J.B., Fernandes, V.M. (2021). Source region geochemistry from '
    'unmixing downstream sedimentary elemental compositions. Geochemistry, Geophysics, Geosystems 22, e2021GC009838.',
    'Barnes, R., Lipp, A.G. (2024). Using convex optimization to efficiently apportion tracer and pollutant sources from '
    'point concentration observations. Water Resources Research (doi:10.1029/2023WR036159).',
    'Shahrestani, S., Mokhtari, A.R. (2017). Dilution correction equation revisited. Journal of African Earth Sciences.',
    'Carranza, E.J.M. Catchment basin modelling of stream sediment anomalies revisited: incorporation of EDA and fractal analysis.',
    'Tukey, J.W. (1977). Exploratory Data Analysis. Addison-Wesley.',
    'Moore, I.D., Grayson, R.B., Ladson, A.R. (1991). Digital terrain modelling: a review of hydrological, geomorphological '
    'and biological applications. Hydrological Processes 5, 3-30.',
    'Moore, I.D., Burch, G.J. (1986). Physical basis of the length-slope factor in the Universal Soil Loss Equation. '
    'Soil Science Society of America Journal 50, 1294-1298.',
    'Wobus, C., Whipple, K.X., Kirby, E., Snyder, N., Johnson, J., Spyropolou, K., Crosby, B., Sheehan, D. (2006). '
    'Tectonics from topography: procedures, promise, and pitfalls. GSA Special Paper 398, 55-74.',
    'Perron, J.T., Royden, L. (2013). An integral approach to bedrock river profile analysis. Earth Surface Processes '
    'and Landforms 38, 570-576.',
    'Townley, B.K., Herail, G., Maksaev, V., Palacios, C., de Parseval, P., Sepulveda, F., Orellana, R., Rivas, P., '
    'Ulloa, C. (2003). Gold grain morphology and composition as an exploration tool: application to gold exploration in '
    'covered areas. Geochemistry: Exploration, Environment, Analysis 3, 29-38.',
    'Youngson, J.H., Craw, D. (1999). Variation in placer style, gold morphology, and gold particle behavior down '
    'gravel bed-load rivers: an example from the Shotover/Arrow-Kawarau-Clutha river system, Otago, New Zealand. '
    'Economic Geology 94, 615-634.',
    'Bonham-Carter G.F., Agterberg F.P., Wright D.F. 1989. Weights of evidence modelling: a new approach to mapping mineral '
    'potential. Geological Survey of Canada Paper 89-9, 171-183.',
    'Bonham-Carter G.F. 1994. Geographic Information Systems for Geoscientists: Modelling with GIS. Pergamon.',
    'Cheng Q., Agterberg F.P. 1999. Fuzzy weights of evidence method and its application in mineral potential mapping. '
    'Natural Resources Research 8, 27-35.',
    'Carranza E.J.M., Hale M. 2003. Evidential belief functions for data-driven geologically constrained mapping of gold '
    'potential, Baguio district, Philippines. Ore Geology Reviews 22, 117-132.',
    'Carranza E.J.M. 2009. Geochemical Anomaly and Mineral Prospectivity Mapping in GIS. Handbook of Exploration and '
    'Environmental Geochemistry 11, Elsevier.',
    'Shafer G. 1976. A Mathematical Theory of Evidence. Princeton University Press.',
    'Cheng Q., Agterberg F.P., Ballantyne S.B. 1994. The separation of geochemical anomalies from background by fractal methods. Journal of Geochemical Exploration 51, 109-130.',
    'Yousefi M., Carranza E.J.M. 2015. Prediction-area (P-A) plot and C-A fractal analysis to classify and evaluate evidential maps for mineral prospectivity modeling. Computers & Geosciences 79, 69-81.',
    'Youden W.J. 1950. Index for rating diagnostic tests. Cancer 3, 32-35.',
    'Roberts D.R. et al. 2017. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic '
    'structure. Ecography 40, 913-929.',
    'Storn R., Price K. 1997. Differential evolution: a simple and efficient heuristic for global optimization over continuous '
    'spaces. Journal of Global Optimization 11, 341-359.',
    'Kennedy J., Eberhart R. 1995. Particle swarm optimization. Proceedings of ICNN 95, 1942-1948.',
]


def _xy(v):
    try:
        return f'{float(v):.0f}'
    except (TypeError, ValueError):
        return '-'


def _f(v, n=3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return '-'
    if not np.isfinite(v):
        return '-'
    return f'{v:.{n}g}' if abs(v) < 1e-3 or abs(v) >= 1e4 else f'{v:.{n}f}'.rstrip('0').rstrip('.') if n else f'{v:.0f}'


def _bl(x):
    """Block label: old runs store n (an n x n grid), new ones a label such as '3 x 3' or 'adaptive, depth 3 (10 subzones)'."""
    return f'{x} x {x}' if isinstance(x, (int, float)) else str(x)


def blocks(res, LR, figs, T):
    M = lambda n: T_out(res) / n
    B = [('title', 'Source-Pathway-Trap Gold Tracing'),
         ('p', f'<b>Project:</b> {res["name"]} | <b>Run:</b> {res.get("run_id") or "-"} | '
               f'<b>CRS:</b> EPSG:{res["epsg"]} | <b>Cell:</b> {res["grid"]["cell"]:g} m | '
               f'<b>Grid:</b> {res["area"]["grid_km2"]:.1f} km2, of which {res["area"]["constrained_km2"]:.1f} km2 '
               f'({res["area"]["constrained_pct"]:.0f}%) is seen by at least one sample.')]
    B += [('h1', 'At a glance'), ('bullets', _glance(res, LR))]
    B += [('h1', '1  What the module does'),
          ('p', 'Gold found in a stream, a placer or a soil (the sink, or trap) is traced back along the way it travelled '
                '(the pathway) to where it most probably came from (the source). The samples are explained by a forward '
                'model of that journey, and the model is inverted to estimate how much gold each part of the ground '
                'supplies. The geological plausibility (the hard-rock score) then places the source within the part '
                'the samples point to, and the inferred sources are routed downstream again to find where their gold '
                'should be trapped.'),
          ('bullets', [
              '<b>Drainage data</b> (stream sediment, concentrates, placer): every sample delimits a sub-catchment. Under '
              'conservative mixing the value at a sample is the erosion-weighted mean of the source concentrations of the '
              'sub-catchments upstream: o_j = sum_k W_k c_k / sum_k W_k (Lipp et al. 2021; Barnes & Lipp 2024). Hawkes\' '
              '(1976) productivity relation A_sample (M_sample - M_bg) = A_source (M_source - M_bg) is the case of a single '
              'anomalous sub-catchment.',
              '<b>Variants</b> tested against the data: erosion weighted by slope (Shahrestani & Mokhtari 2017 add slope '
              'and relief to Hawkes\' equation), grain loss along the way for particulate gold (exp(-distance/L)), the '
              'trap efficiency at the sample, and grain flatness as a relative transport-distance indicator (Townley et '
              'al. 2003; Youngson & Craw 1999).',
              '<b>Soil and in-place data</b>: the value mixes the site and the ground upslope along the flow path within '
              'a transport length (0 = residual soil); the length is tested against the data.',
              '<b>Inversion</b>: a convex, bounded least-squares problem with relative misfit, smoothness between '
              'neighbouring units and a weak pull to the scale where the data are silent; the smoothing is chosen by '
              'cross-validation. A variant replaces the default only if it predicts held-out samples significantly '
              '(paired Wilcoxon test) and materially better.',
              '<b>Uncertainty</b>: a bootstrap perturbs the samples by the held-out error; the model resolution matrix '
              'and a point-spread recovery test show which units the sampling can resolve.',
              '<b>Anomalous threshold</b>: the user cutoff, else the upper inner fence of the boxplot of log values '
              '(Tukey 1977; the exploratory-data-analysis threshold of catchment-basin modelling, Carranza).',
              '<b>Pathway and trap</b>: the inferred sources are routed downstream (dispersion trains); placer trap '
              'efficiency combines the loss of unit stream power, the fall of channel gradient and the valley-floor '
              'width; geomorphic indices include SPI, STI, TWI (Moore et al. 1991; Moore & Burch 1986), channel '
              'steepness ksn (Wobus et al. 2006) and chi (Perron & Royden 2013).'])]
    B += [('h1', '2  Data and terrain')]
    rows = []
    for L in res['layers']:
        r = L['report']
        rows.append([L['name'], L['data_type'], L['transport'], str(r['records']), str(L['n']), str(r.get('censored', 0)),
                     str(r.get('snapped', '-')), str(L['units']), str(L.get('truncated_units', 0))])
    B += [('table', ['Layer', 'Data type', 'Pathway', 'Records', 'Used', 'Below DL', 'Snapped', 'Source units', 'Catchments at grid edge'], rows),
          ('p', f'Terrain: {res["sources"].get("dem")}; streams: {res["sources"].get("streams")}; area of interest: '
                f'{res["sources"].get("aoi")}. Plausibility prior: {res["prior"]["source"]}.')]
    if res['notes']:
        B += [('bullets', res['notes'][:12])]
    for k in ('st_geo_ksn.png', 'st_geo_chi.png', 'st_geo_slope_break.png', 'st_geo_twi.png'):
        if k in figs:
            B += [('img', M(k), figs[k])]
    B += [('h1', '3  Unmixing: model choice and how well it predicts')]
    for L in res['layers']:
        B += [('h2', f'{L["name"]} ({L["data_type"]})')]
        vr = [[v['label'], _f(v['lam']), _f(v['rmse_log10']), f'x{10 ** v["median_err"]:.2f}', _f(v['r2_log'], 2),
               _f(v['spearman'], 2), '-' if v.get('p_value') is None else _f(v['p_value'], 3), v['decision']] for v in L['variants']]
        vr.append(['Baseline: inverse-distance weighting', '-', _f(L['idw']['rmse_log10']), f'x{10 ** L["idw"]["median_err"]:.2f}',
                   _f(L['idw']['r2_log'], 2), _f(L['idw']['spearman'], 2), _f(L['idw'].get('p_vs_model'), 3), 'baseline'])
        vr.append(['Baseline: geometric median', '-', _f(L['median']['rmse_log10']), f'x{10 ** L["median"]["median_err"]:.2f}',
                   '-', '-', _f(L['median'].get('p_vs_model'), 3), 'baseline'])
        B += [('table', ['Model', 'Smoothing', 'Held-out RMSE log10', 'Median error', 'R2 (log)', 'Spearman', 'p', 'Decision'], vr),
              ('p', _cv_text(L))]
    if 'st_cv.png' in figs:
        B += [('img', M('st_cv.png'), figs['st_cv.png'])]
    B += [('h1', '4  Uncertainty, resolution and conformity with Hawkes')]
    ur = []
    for L in res['layers']:
        rc = L['recovery']
        ur.append([L['name'], _f(L['sigma'], 2), _f(L['threshold'], 4), L['threshold_source'], f'{L["units_above"]} / {L["units"]}',
                   (_f(L['resolution_median'], 2) + (f' ({L["units_seen"]} seen)' if L.get('units_seen') is not None else '')), '-' if not rc['tested'] else f'{100 * rc["hit"]:.0f}% / {100 * rc["hit_or_neighbour"]:.0f}% of {rc["tested"]}',
                   '-' if 'hawkes' not in L else f'{L["hawkes"]["spearman"]:.2f} ({100 * L["hawkes"]["top10_overlap"]:.0f}%)'])
    B += [('table', ['Layer', 'Noise sigma (ln)', 'Threshold', 'Threshold from', 'Units P>=0.5', 'Median resolution (units seen by a sample)',
                     'Recovery exact / neighbour', 'Hawkes Spearman (top-10% overlap)'], ur),
          ('p', 'Noise sigma is the robust spread of the held-out log errors; the bootstrap uses it. Resolution near 1 means '
                'a unit is pinned by the samples, near 0 that its value comes from smoothing; units no sample sees (soil blocks outside every sample footprint) are left out of the median. The recovery test plants a '
                'source in a unit, observes it through the model with the same noise, and checks whether the inversion '
                'puts the largest excess productivity back in that unit (exact) or a neighbour. The Hawkes check compares '
                'the model-free productivity each drainage sample adds over the samples immediately upstream with the '
                'productivity the unmixing gives its sub-catchment.')]
    for k in sorted(f for f in figs if f.startswith(('st_resolution_L', 'st_recovery_L'))) + ['st_hawkes.png']:
        if k in figs:
            B += [('img', M(k), figs[k])]
    B += [('h1', '5  Source zones')]
    pr = res['prior']
    B += [('p', f'Source likelihood = P(the source unit is above the threshold) x plausibility^{pr["gamma"]:g}. Plausibility: '
                f'{pr["why"]}. Zones are the cells in the top {res["params"]["zone_share"]:g}% of the source likelihood over '
                f'the sampled ground, where the source unit is more likely than not above the threshold.')]
    if res['zones']:
        B += [('table', ['Zone', 'Area ha', 'Mean likelihood', 'Max P', 'Mean prior', 'From layer', 'Units', 'E', 'N', 'Known occ.'],
               [[str(z['ZONE']), _f(z['AREA_HA'], 2), _f(z['MEAN_SL'], 3), _f(z['MAX_P'], 2), _f(z['MEAN_PRIOR'], 2), z['LAYER'],
                 z['UNITS'], _xy(z['CENT_X']), _xy(z['CENT_Y']), str(z['OCC_IN'])] for z in res['zones'][:25]])]
    else:
        B += [('p', '<b>No source zone</b>: no source unit is more likely than not above the threshold. The samples do not '
                    'point to an anomalous source at this threshold; see the follow-up and the resolution maps before '
                    'concluding there is none.')]
    v = res.get('validation') or {}
    if any(v.values()):
        B += [('table', ['Score', 'ROC-AUC on known occurrences', 'Occurrences in the top 10%', 'Occurrence cells'],
               [[{'prior': 'Plausibility prior alone', 'data': 'Samples alone (P above threshold)',
                  'combined': 'Source likelihood (combined)'}[k], _f(x['auc'], 3), f'{100 * x["capture10"]:.0f}%', str(x['n'])]
                for k, x in v.items() if x]),
              ('p', 'The known occurrences are never used to fit the model: this is an independent check over the sampled ground.')]
    elif res['n_occurrence_cells']:
        B += [('p', 'Known occurrences were supplied, but fewer than 3 lie inside the ground the samples see: no independent check is possible.')]
    for k in ('st_map_prior.png', 'st_map_source_probability.png', 'st_map_source_likelihood.png', 'st_map_placer.png'):
        if k in figs:
            B += [('img', M(k), figs[k])]
    B += [('h1', '6  Pathways and traps')]
    if res['paths']:
        B += [('table', ['Zone', 'Path length m', 'Anomalous for m', 'At source', 'At 1 km', 'At 2 km', 'At 5 km', 'Best trap', 'Trap at m'],
               [[str(p['ZONE']), _f(p['LEN_M'], 0), _f(p['ANOM_M'], 0), _f(p['C_0'], 3), _f(p['C_1KM'], 3), _f(p['C_2KM'], 3),
                 _f(p['C_5KM'], 3), _f(p['TRAP_MAX'], 2), _f(p['TRAP_M'], 0)] for p in res['paths'][:25]]),
              ('p', f'Concentrations along each path are the dispersion train the inferred sources predict for '
                    f'{res.get("dispersion_layer") or "the drainage data"}; "anomalous for" is how far it stays above the '
                    f'threshold. The best trap is the valley-floor cell on the path with the highest placer potential.')]
    for c in res['placer_check']:
        B += [('p', f'Placer potential against {c["layer"]}: Spearman {c["spearman"]:.2f} over {c["n"]} samples ({c["note"]}).')]
    B += [('h1', '7  Where to sample next')]
    if res['followup']:
        B += [('table', ['Site', 'Zone', 'Kind', 'E', 'N', 'Share', 'Why'],
               [[s['SITE'], str(s['ZONE']), s['KIND'], _xy(s['X']), _xy(s['Y']), _f(s['SHARE'], 2), s['WHY']] for s in res['followup'][:40]]),
              ('p', 'Add the results of these samples to the project and run again: each round halves the ground left to '
                    'search in every zone (drainage) or fills the least-resolved part of it (soil).')]
    else:
        B += [('p', 'No follow-up sites: there is no source zone to narrow down.')]
    it = res.get('iteration')
    if it:
        B += [('h2', 'Compared with the previous run'),
              ('p', f'Samples {it["samples_before"]} -> {it["samples_now"]}; source zones {it["zones_before"]} -> {it["zones_now"]}; '
                    f'total zone area {it["zone_area_before_ha"]} ha -> {it["zone_area_now_ha"]} ha (previous run {it["previous_run"]}).')]
    B += _hybrid(res, figs, M)
    B += _aggregator(res, figs, M)
    B += [('h1', '10  Limitations'),
          ('bullets', ['Mixing assumes the sampled fraction represents the eroding ground, a steady erosion pattern and that '
                       'gold is neither added nor removed between source and sample except where a grain-loss length is '
                       'adopted. Gold\'s particle (nugget) effect makes single values noisy: the held-out error measures it.',
                       'A sub-catchment can only be resolved if a sample sits at its outlet; units with low resolution are '
                       'estimates guided by smoothing and should be sampled before they are trusted.',
                       'The soil transport model is a simple downslope mixing along the D8 flow path, tested against the data '
                       'rather than taken from a published calibration.',
                       'Catchments that reach the edge of the terrain layer are incomplete: their areas, and so their '
                       'productivities, are underestimated.',
                       'Source values are kept at or above half the lowest sample so a held-out prediction cannot collapse '
                       'to zero; a unit whose true value is below that floor (background well below every sample) is held '
                       'at it. This does not affect anomalous sources.',
                       'The placer supply decay length is a setting unless the data adopted a grain-loss length; placer '
                       'potential is a ranking, not a grade.',
                       'Hybrid: the soft labels use a normal approximation with the held-out noise instead of the bootstrap; '
                       'the smoothing and the anomalous threshold are set once from all samples, a small optimism in its '
                       'cross-validation. Weights of evidence assumes conditional independence, which the reliabilities '
                       'only temper. With few anomalous samples the comparison intervals are wide. Block edges can show '
                       'steps where neighbouring blocks learnt different weights.']),
          ('h1', 'References'), ('bullets', REFERENCES)]
    return B


def _hybrid(res, figs, M):
    h = res.get('hybrid') or {}
    B = [('h1', '8  Hybrid model: weights of evidence, belief functions and metaheuristics')]
    if not h.get('cv'):
        return B + [('p', h.get('skipped') or 'The hybrid model was switched off for this run.')]
    f = h['final']
    B += [('p', 'The unmixing says which ground the samples point to, but only where a sample sees the ground. The hybrid learns '
                'from that ground how the gold relates to the geology and carries the relation to the ground no sample sees. '
                'Weights of evidence and Dempster-Shafer belief functions are trained on the unmixing\'s probabilities (soft '
                'labels), combined with the unmixing and the plausibility, and tuned by metaheuristic optimisers on samples '
                'held out in spatial blocks.'),
          ('bullets', [
              'Soft labels: p = Phi((ln c - ln threshold) / sigma) for every source unit, from an unmixing of the training samples; '
              'layers combined by noisy-OR.',
              'Weights of evidence: W = ln[P(class | source) / P(class | not source)]; posterior logit = logit(base rate) + '
              'sum of reliability x W (Bonham-Carter et al. 1989).',
              'Belief functions: Bel = W_D / sum W_D, Dis = W_notD / sum W_notD, Unc = 1 - Bel - Dis, combined by Dempster\'s '
              'rule after discounting each layer by its reliability (Carranza & Hale 2003; Shafer 1976).',
              'Score = w_W rank(WofE) + w_B rank(Bel) + w_K plausibility + w_P rank(P); a sample is predicted through its '
              'forward model.',
              f'Optimisers {", ".join(h["optimisers"])} compete ({h["budget"]} evaluations each) to maximise the {h["objective_label"]} '
              f'of held-out samples; genes: the four weights, one reliability per evidence layer and the n x n block count. '
              f'Nested cross-validation: {h["fold_desc"]}.'])]
    B += [('h2', 'How well it predicts held-out samples'),
          ('table', ['Method', 'Held-out score', 'Spearman', 'Rank-biserial (anomalous)', 'Fold mean', 'Fold sd'],
           [[v['label'], _f(v['pooled'], 3), _f(v['spearman'], 3), _f(v['anomaly'], 3), _f(v['fold_mean'], 3), _f(v['fold_sd'], 3)]
            for v in h['cv'].values()]),
          ('bullets', h['interpretation'])]
    B += [('h2', 'Outer folds'),
          ('table', ['Fold', 'Optimiser chosen', 'Blocks'] + [f'{o} inner' for o in h['optimisers']] + ['Hybrid held out', 'Unmixing alone', 'Inverse distance'],
           [[str(r['fold']), r['optimiser'], _bl(r['blocks'])] + [_f(r['inner'].get(o), 3) for o in h['optimisers']]
            + [_f(r['outer'].get('hybrid'), 3), _f(r['outer'].get('data'), 3), _f(r['outer'].get('idw'), 3)] for r in h['outer']])]
    B += [('h2', 'Evidence layers'),
          ('table', ['Layer', 'Reliability', 'Contrast x reliability', 'Favourable', 'Unfavourable'],
           [[e['name'], _f(e['alpha'], 2), _f(e['contrast'], 2), ', '.join(e['favourable']) or '-', ', '.join(e['unfavourable']) or '-']
            for e in h['evidence']]),
          ('p', 'Final weights: ' + ', '.join(f'{k} {v:.2f}' for k, v in f['weights'].items())
                + f'; blocks {_bl(f["blocks"])}, smallest {f["block_side_m"] / 1000:.2f} km.')]
    for k in ('st_hybrid_map.png', 'st_hybrid_wofe.png', 'st_hybrid_belief.png', 'st_hybrid_uncertainty.png',
              'st_hybrid_cv.png', 'st_hybrid_weights.png'):
        if k in figs:
            B += [('img', M(k), figs[k])]
    BA = h['blocks_analysis']
    B += [('h2', f'Blocks ({_bl(BA["blocks"])}, {BA["side_m"] / 1000:.2f} km; {BA["note"]})'),
          ('table', ['Block', 'Layer', 'Samples', 'rho', 'p', 'Strength', 'Unmixing alone', 'Inverse distance'],
           [[r['label'], r['layer'], str(r['n']), _f(r.get('rho'), 2), _f(r.get('p'), 3), r['strength'], _f(r.get('rho_data'), 2),
             _f(r.get('rho_idw'), 2)] for r in BA['rows']]),
          ('bullets', [r['interpretation'] for r in BA['rows'] if r.get('interpretation')])]
    for r in BA['rows']:
        fa = r.get('factors') or {}
        if not fa.get('simple'):
            continue
        part = {d['factor']: d for d in fa.get('partial', [])}
        B += [('h2', f'{r["label"]} ({r["layer"]}): associative factors'),
              ('table', ['Factor', 'rho with gold', 'p', 'Partial rho', 'p', 'Drop-one fall'],
               [[d['factor'], _f(d['rho'], 2), _f(d['p'], 3), _f(part.get(d['factor'], {}).get('partial'), 2),
                 _f(part.get(d['factor'], {}).get('p'), 3), _f((r.get('drop_one') or {}).get(d['factor']), 2)] for d in fa['simple']]),
              ('table', ['Component', 'Eigenvalue', 'Share', 'Kaiser'] + ['Gold loading'],
               [[str(e['component']), _f(e['eigenvalue'], 2), f'{100 * e["share"]:.0f}%', 'yes' if e['kaiser'] else '',
                 _f(e['loadings'].get('gold (measured)'), 2)] for e in fa.get('eigen', [])])]
    if 'st_hybrid_blocks.png' in figs:
        B += [('img', M('st_hybrid_blocks.png'), figs['st_hybrid_blocks.png'])]
    B += [('p', 'Associative factors are what goes with the gold in a block and what the prediction relies on. Correlation is '
                'not causation: treat them as candidate controls to be confirmed by the geological mechanism and new samples. '
                'Hybrid classes rank ground by area and are not probabilities of a deposit.')]
    return B


def _aggregator(res, figs, M):
    A = res.get('aggregator') or {}
    B = [('h1', '9  Boolean aggregator: hard-rock prospectivity x source tracing')]
    if not A.get('class_area'):
        return B + [('p', A.get('skipped') or 'The aggregator did not run.')]
    B += [('p', 'The aggregator overlays the hard-rock prospectivity map (H) and the source-tracing map (S) on the same cells. '
                'Both are re-ranked on the ground they share. A cell is concordant when both are medium-high: these cells are '
                'pointed to by two independent lines of evidence (the rock and its geochemistry on one side, the dispersed '
                'samples traced up-gradient on the other). Each cell then gets a confidence of source mineralisation, learnt '
                'from the known occurrences by weights of evidence and evidential belief functions, with the distance to '
                'lithological contacts and the number of contact types nearby as a second evidence layer.'),
          ('bullets', [
              'Classes: 5 concordant high (H and S above the high limits), 4 concordant medium-high, 3 hard-rock only, '
              '2 tracing only, 1 neither.',
              f'Limits: {A["limits"]["how"]}. Medium: H >= {A["limits"]["medium"]["h"]:g}, S >= {A["limits"]["medium"]["s"]:g}; '
              f'high: H >= {A["limits"]["high"]["h"]:g}, S >= {A["limits"]["high"]["s"]:g} (percentiles).',
              'Contrast C = W+ - W-, W+ = ln[P(zone | occurrence) / P(zone | no occurrence)]; studentised Cs = C / s(C) '
              '(Bonham-Carter 1994). Youden J = %occurrences - %area.',
              'Belief functions: Bel, Dis, Unc and Pls per evidence class (Carranza & Hale 2003), combined by Dempster\'s rule. '
              'Confidence = mean of the percentile of the WofE posterior and the percentile of Bel.',
              'Primary haloes: concordant cells within the contact buffer whose width has the largest studentised contrast; '
              'junctions where two or more contact types lie within the buffer.',
              f'Hard-rock layer: {A["hr_layer"]}; tracing layer: {A["st_source"]}'
              + (' (the tracing prior was the hard-rock map, so its no-prior score is used to keep the two independent)' if A.get('prior_is_hr') else '') + '.']),
          ('h2', 'Reading'), ('bullets', A['interpretation'])]
    ca = A['class_area']; oc = A.get('occ_in_classes') or {}
    B += [('h2', 'Area and occurrences per class'),
          ('table', ['Class', 'Area (km2)', 'Share of area', 'Occurrences'],
           [[k, _f(v, 3), f'{100 * v / max(A["common_km2"], 1e-9):.1f}%', str(oc.get(k, 0))] for k, v in ca.items()])]
    h = A.get('heldout') or {}
    if h.get('folds'):
        B += [('h2', f'Held-out check ({h.get("groups", "")})'),
              ('table', ['Group', 'Medium limit H', 'Medium limit S', 'Area %', 'Held out', 'Inside'],
               [[str(r['fold']), _f(r['h'], 0), _f(r['s'], 0), _f(r['area_pct'], 2), str(r['held_out']), str(r['inside'])] for r in h['folds']])]
    hl = A.get('halo') or {}
    if hl.get('buffers'):
        B += [('h2', 'Contact buffers tested for the primary halo'),
              ('table', ['Buffer (m)', 'Area %', 'Occurrences inside', '%', 'C', 'Cs'],
               [[_f(r['buffer_m'], 0), _f(r['area_pct'], 2), str(r['occ_in']), _f(r['occ_pct'], 1), _f(r['C'], 2), _f(r['Cs'], 2)]
                for r in hl['buffers']])]
    if A.get('lithology'):
        B += [('h2', 'Per lithology'),
              ('table', ['Lithology', 'Area (km2)', 'Area %', 'Occurrences', 'Concordant %', 'Mean confidence', 'Halo (km2)'],
               [[r['lithology'], _f(r['area_km2'], 3), _f(r['area_pct'], 1), str(r['occurrences']), _f(r['concordant_pct'], 1),
                 _f(r['mean_confidence'], 2), _f(r['halo_km2'], 3)] for r in A['lithology'][:20]])]
    ev = A.get('evidence') or []
    if ev:
        B += [('h2', 'Evidence classes (weights of evidence and belief)'),
              ('table', ['Layer', 'Class', 'Area (km2)', 'Occurrences', 'W', 'Bel', 'Dis', 'Unc'],
               [[r['layer'], r['cls'], _f(r['area_km2'], 3), str(r['occurrences']), _f(r['W'], 2), _f(r['Bel'], 3), _f(r['Dis'], 3),
                 _f(r['Unc'], 3)] for r in ev if r['area_km2'] > 0][:40])]
    PB = A.get('probability') or {}
    B += [('h2', 'Confidence as a ranking and as a probability'),
          ('p', 'Two separate maps. The confidence ranking (agg_confidence_rank.tif, 0-1) is the percentile of the ground: 0.95 '
                'ranks above 95% of the area; use it to order ground. The probability (agg_probability.tif) is the chance that a '
                'cell holds a known-type occurrence, from a logistic (Platt) calibration of the weights-of-evidence posterior on '
                'the occurrences: P = 1 / (1 + exp(-(a + b logit(posterior)))), a and b by binomial maximum likelihood.')]
    if PB.get('method'):
        t = (f'a = {PB["a"]:.3f}, b = {PB["b"]:.3f}. Base rate {100 * PB["base_rate"]:.3f}% per cell; highest probability '
             f'{100 * PB["p_max"]:.2f}%, median {100 * PB["p_median"]:.2g}%. Expected {PB["expected"]:.1f} occurrence cells against '
             f'{PB["observed"]} observed (equal by construction).')
        ho = PB.get('heldout')
        if ho:
            t += (f' Held out by spatial group ({ho["n"]} occurrences): median lift {ho["median_lift"]:.1f} times the base rate; '
                  f'{ho["share_above_base"]:.0f}% above the base rate, {ho["share_10x"]:.0f}% at ten times it or more.')
        B += [('p', t)]
        if PB.get('reliability'):
            B += [('table', ['Ground ranked by probability', 'Area (km2)', 'P min %', 'P max %', 'Expected', 'Observed'],
                   [[r['band'], _f(r['area_km2'], 3), f"{100 * r['p_min']:.2g}", f"{100 * r['p_max']:.2g}", _f(r['expected'], 2),
                     str(r['observed'])] for r in PB['reliability']])]
    else:
        B += [('p', PB.get('note') or 'No probability was calibrated; only the ranking is mapped.')]
    for k in ('st_agg_map.png', 'st_agg_confidence.png', 'st_agg_probability.png', 'st_agg_probability_calibration.png',
              'st_agg_belief.png', 'st_agg_uncertainty.png', 'st_agg_analytics.png'):
        if k in figs:
            B += [('img', M(k), figs[k])]
    B += [('p', 'Outputs: aggregator.tif (14 bands), agg_class.tif, agg_confidence_rank.tif (ranking), agg_probability.tif '
                '(calibrated probability), agg_probability_calibration.csv, agg_tiles.shp (every tile with its class, ranking '
                'and probability), agg_zones.shp (ranked concordant zones), agg_haloes.shp (inferred primary haloes), all in the '
                'run CRS. The classes and ranking order ground for ground truthing; the probability refers to known-type '
                'occurrences in the training data and does not prove a deposit.')]
    return B


def T_out(res):
    from pathlib import Path
    return Path(res['_maps_dir'])


def _glance(res, LR):
    out = []
    for L in res['layers']:
        m, b = L['cv']['rmse_log10'], L['idw']['rmse_log10']
        p = L['idw'].get('p_vs_model')
        cmp_ = ('better than' if m < b and p is not None and p < 0.05 else
                'worse than' if m > b and p is not None and p < 0.05 else 'not significantly different from')
        out.append(f'{L["name"]} ({L["data_type"]}): model "{L["chosen_label"]}"; held-out error {cmp_} inverse-distance '
                   f'interpolation (RMSE log10 {m:.3f} vs {b:.3f}); {L["units_above"]} of {L["units"]} source units more likely '
                   f'than not above {L["threshold"]:.4g}.')
    z = res['zones']
    out.append(f'{len(z)} source zone(s)' + (f'; the first: {z[0]["AREA_HA"]} ha at E {z[0]["CENT_X"]:.0f}, N {z[0]["CENT_Y"]:.0f} '
                                              f'(mean likelihood {z[0]["MEAN_SL"]:.2f}).' if z else '.'))
    out.append(f'{len(res["followup"])} follow-up sample site(s) proposed.')
    h = res.get('hybrid') or {}
    if h.get('cv'):
        out.append(f'Hybrid model (weights of evidence + belief functions + metaheuristics): held-out score '
                   f'{h["cv"]["hybrid"]["pooled"]:.2f} against {h["cv"]["data"]["pooled"]:.2f} for the unmixing alone and '
                   f'{h["cv"]["idw"]["pooled"]:.2f} for inverse distance ({h["verdict"]}); {h["final"]["optimiser"]} chosen, '
                   f'blocks {_bl(h["final"]["blocks"])}.')
    elif h.get('skipped'):
        out.append(f'Hybrid model: {h["skipped"]}')
    v = res.get('validation') or {}
    if v.get('combined'):
        out.append(f'Known occurrences: source likelihood ROC-AUC {v["combined"]["auc"]:.2f} (prior alone '
                   f'{v["prior"]["auc"]:.2f}, samples alone {v["data"]["auc"]:.2f}).')
    return out


def _cv_text(L):
    m, b, md = L['cv']['rmse_log10'], L['idw']['rmse_log10'], L['median']['rmse_log10']
    p = L['idw'].get('p_vs_model')
    if p is not None and p < 0.05 and m < b:
        s = (f'The unmixing predicts held-out samples better than inverse-distance interpolation (RMSE {m:.3f} against '
             f'{b:.3f}, paired p = {p:.3f}).')
    elif p is not None and p < 0.05 and m > b:
        s = (f'Inverse-distance interpolation predicts held-out samples better than the unmixing (RMSE {b:.3f} against '
             f'{m:.3f}, p = {p:.3f}): the drainage or slope physics does not explain these values better than their '
             f'neighbours do. Treat the source zones from this layer with caution.')
    else:
        s = (f'The unmixing and inverse-distance interpolation predict held-out samples about equally well (RMSE {m:.3f} '
             f'against {b:.3f}, p = {"-" if p is None else f"{p:.2f}"}). Interpolation can match sample values but cannot '
             f'say which ground supplied them; the unmixing does, so its value lies in the source attribution, checked '
             f'by the resolution and recovery tests and the known occurrences.')
    s += f' Against the geometric median (no spatial information) its RMSE is {m:.3f} against {md:.3f}.'
    if L['chosen'] not in ('conservative', 'insitu'):
        s += f' The data adopted the variant "{L["chosen_label"]}" over the default.'
    else:
        s += ' No variant improved on the default enough to be adopted.'
    return s
