"""Run report: one content model rendered to PDF (reportlab) and DOCX (python-docx)."""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

from . import catalog


def _f(v, n=3):
    try:
        return '-' if v is None else f'{float(v):.{n}f}'
    except (TypeError, ValueError):
        return str(v)


def content(results, run, out_dir: Path):
    """Return a list of blocks: ('h1'|'h2'|'p'|'bullets'|'table'|'img'|'pagebreak', ...)."""
    R = results; dg = R['diagnostics']; st = R['stack']; da = R['data']; P = R['params']
    maps = Path(out_dir) / 'maps'; B = []
    win = next(r for r in R['leaderboard'] if r['cand'] == R['winner'])
    name = catalog.view(P.get('mode', 'alluvial')).MODULE_NAME
    B += [('title', f'{name}: {R["project"]}'),
          ('p', f'Run {run.get("id", "")} completed {_dt.datetime.now():%d %B %Y %H:%M}. Module: {name}.'),
          ('h1', '1  Summary'),
          ('p', f'The selected model is <b>{R["winner_label"]}</b>, chosen by the data from {len(R["leaderboard"])} candidates '
                f'on mean out-of-fold {R["selection_metric"]} over {da["block_rule"]["outer_folds"]} spatial folds'
                f'{" x " + str(P["repeats"]) + " repeats" if int(P["repeats"]) > 1 else ""}. Its out-of-fold PR-AUC is '
                f'{_f(win["PR-AUC"])} ± {_f(win["PR-AUC sd"])}, ROC-AUC {_f(win["ROC-AUC"])}, and the top 10% of the area '
                f'captures {_f(100 * (win["Capture@10%"] or 0), 0)}% of held-out positives.'),
          ('bullets', [f'{st["property_cells"]:,} grid cells of {st["grid"]["cell"]:g} m ({st["property_ha"]:,.1f} ha), EPSG:{st["grid"]["epsg"]}.',
                       f'{len(st["features"])} input layers; {da["positives"]} positive, {da["negatives"]} true-negative and '
                       f'{da["pseudo_absences"]} pseudo-absence cells.',
                       f'Spatial blocks of {da["block_rule"]["block_m"]:g} m: {da["block_rule"]["why"]}.',
                       *[f'{k.capitalize()} target cells declustered for training from {v["before"]:,} to {v["after"]:,} '
                         f'(one per {v["block_m"]:g} m block); the map covers every cell.'
                         for k, v in (da.get('thinning') or {}).items()],
                       f'Sentinel test (fill {st["fill"]:g} vs {dg["sentinel"]["alternative_fill"]:g}): '
                       f'{"passed" if dg["sentinel"]["passed"] else "FAILED"}.',
                       f'{R["outputs"].get("targets", 0) if R.get("outputs") else 0} priority target polygons (High and Very High).'])]
    if (maps / 'map_prospectivity_classes.png').exists():
        B.append(('img', maps / 'map_prospectivity_classes.png', 'Prospectivity classes of the selected model.'))
    # data
    B += [('pagebreak',), ('h1', '2  Data and layer stack'),
          ('table', ['Item', 'Source / value'], [[k, str(v)] for k, v in st['sources'].items()]),
          ('h2', 'Targets'),
          ('table', ['Layer', 'Slot', 'Attribute', 'Cutoff', 'Records', 'Positive cells', 'Negative pts', 'Duplicates'],
           [[t['layer'], t['slot'], t.get('attribute') or '-', _f(t.get('cutoff'), 4), t.get('records', '-'),
             t.get('positive_cells', '-'), t.get('negative_points', '-'), t.get('duplicate_locations', '-')] for t in st['targets']]),
          ('h2', 'Blank cells and gap filling'),
          ('table', ['Layer', 'Blank cells before fill', 'Gap-filled'],
           [[k, f'{v:,}', f'{st["gapfilled_cells"].get(k, 0):,}'] for k, v in st['blank_cells_before_fill'].items()]),
          ('h2', 'Input layers'),
          ('table', ['Layer', 'Group', 'Meaning'], [[n, *st['feature_doc'][n]] for n in st['features']])]
    if st.get('notes'):
        B.append(('bullets', st['notes']))
    tr = st.get('terrain')
    if tr:
        tt = tr.get('targets') or {}
        B += [('h2', 'Hard-rock terrain domain'),
              ('p', f'Only {tr["modelled"].lower()} terrain is modelled. The terrain index (mean of the elevation rank and '
                    f'the height-above-drainage rank) is split at its {tr["low_pct"]:g}th and {tr["high_pct"]:g}th '
                    f'percentiles; cells less than {tr["valley_hand_m"]:g} m above their drainage are valley floor (low).'),
              ('table', ['Terrain', 'Area (ha)', 'Modelled'],
               [['Low (valley floors, alluvial domain)', f'{tr["low_ha"]:,.1f}', 'no'],
                ['Medium', f'{tr["medium_ha"]:,.1f}', 'yes' if tr['modelled'] != 'High only' else 'no'],
                ['High', f'{tr["high_ha"]:,.1f}', 'yes'],
                ['Modelled domain', f'{tr["modelled_ha"]:,.1f}', f'{100 * tr["modelled_ha"] / max(tr["property_ha"], 1e-9):.0f}% of the property']]),
              ('p', f'Target results on low terrain: {tt.get("low_positive_cells", 0)} positive cells, '
                    f'{tt.get("projected", 0)} moved to the nearest medium/high-terrain cell upslope within '
                    f'{_f(tt.get("max_distance_m"), 0)} m, {tt.get("dropped", 0)} dropped; '
                    f'{tt.get("low_negative_cells", 0)} low-terrain negatives dropped (tables/projected_targets.csv).')]
    if (maps / 'map_input_layers.png').exists():
        B.append(('img', maps / 'map_input_layers.png', 'Input layers on the model grid.'))
    B += contact_zone_blocks(R, maps)
    # validation design
    B += [('pagebreak',), ('h1', '3  Validation design'),
          ('p', 'Every candidate is trained and scored inside a nested spatial cross-validation. Outer folds hold out whole '
                'spatial blocks; inside each outer training set the optimisers tune the genome (algorithm, hyper-parameters, '
                'input layers, autoencoder and weights-of-evidence features) with an inner spatial cross-validation whose '
                'fitness is mean inner PR-AUC minus a parsimony penalty per input. Untuned baselines of every algorithm, '
                'weights of evidence, a one-class autoencoder and ensembles are scored on the same outer folds.'),
          ('table', ['Setting', 'Value'],
           [['Outer folds x repeats', f'{da["block_rule"]["outer_folds"]} x {P["repeats"]}'], ['Inner folds', P['inner_folds']],
            ['Block size', f'{da["block_rule"]["block_m"]:g} m'], ['Evaluations per optimiser run', P['budget']],
            ['Population / kennel', P['population']], ['Parsimony penalty', P['parsimony']],
            ['Algorithms on offer', ', '.join(P['algorithms'])], ['Optimisers', ', '.join(P['optimisers'])],
            ['Selection metric', P['selection_metric']], ['XGBoost', 'native' if R.get('xgboost_native') else 'HistGradientBoosting fallback']])]
    if (maps / 'val_fold_map.png').exists():
        B.append(('img', maps / 'val_fold_map.png', 'Spatial blocks and fold assignment.'))
    # leaderboard
    B += [('pagebreak',), ('h1', '4  Leaderboard'),
          ('table', ['#', 'Candidate', 'PR-AUC', 'ROC-AUC', 'Capt@10%', 'Inner', 'Gap', 'Fit', 'Algorithms'],
           [[r['rank'], r['label'], f'{_f(r["PR-AUC"])}±{_f(r["PR-AUC sd"], 2)}', _f(r['ROC-AUC']), _f(r['Capture@10%'], 2),
             _f(r['inner']), _f(r['gap'], 2), r.get('fit') or '', ', '.join(r['algorithms'])[:40]] for r in R['leaderboard']])]
    RC = (R.get('diagnostics') or {}).get('race')
    if RC:
        B += [('h2', 'Fair race: every algorithm tuned with the same effort'),
              ('p', f'Each algorithm had its own {RC["sampler"]} study of {RC["trials"]} trials on the same inner spatial folds, '
                    f'with median pruning after the first fold and the library defaults always tried; the least flexible setting '
                    f'within one standard error of the best, and no worse than the defaults, was kept. The {RC["finalists"]} algorithms with the best lower bound '
                    f'in each outer fold were refined by the evolutionary optimisers for {RC["refine_budget"]} evaluations, '
                    f'warm-started from their tuned settings. Held-out scores come from outer folds that no tuning saw.'),
              ('table', ['Algorithm', 'Held-out PR-AUC', 'Rank', 'Inner defaults / chosen / best', 'Trials (pruned)', 's / study', 'Finalist', 'Fit'],
               [[q['algo'], f'{_f(q["outer"])}±{_f(q["outer_sd"], 2)}', str(q.get('rank') or ''), f'{_f(q.get("default_inner"))} / {_f(q["inner"])} / {_f(q["best_inner"])}',
                 f'{q["trials"]:.0f} ({q["pruned"]:.0f})', f'{q["seconds"]:.0f}', str(q['finalist_folds']), q.get('fit') or '']
                for q in RC['rows']])]
    s = R['stats']
    if s.get('friedman'):
        B.append(('p', f'Friedman test across candidates ({s["blocks"]} folds): chi² = {s["friedman"]["statistic"]:.2f}, '
                       f'p = {s["friedman"]["p"]:.4f}. Wilcoxon signed-rank tests of the winner against each other candidate '
                       f'with Holm correction follow.'))
    if s.get('pairwise'):
        B.append(('table', ['Winner vs', 'Mean difference', 'Wins', 'Losses', 'p', 'p (Holm)'],
                  [[next((r['label'] for r in R['leaderboard'] if r['cand'] == x['other']), x['other']), _f(x['mean_diff']),
                    x['wins'], x['losses'], _f(x['p'], 4), _f(x['p_holm'], 4)] for x in s['pairwise']]))
    for fn, cap in (('val_leaderboard.png', 'Candidate leaderboard.'), ('val_curves.png', 'Out-of-fold validation curves of the winner.')):
        if (maps / fn).exists():
            B.append(('img', maps / fn, cap))
    # selected model
    fin = R['finals'].get(R['winner'], {})
    B += [('pagebreak',), ('h1', '5  Selected model'),
          ('p', f'<b>{R["winner_label"]}</b>' + (f': {fin["cfg"]["algo"]}, input set {fin["cfg"]["inp"]}, '
                                                f'{fin["cfg"]["ncomp"]} inputs, WofE features {"on" if fin["cfg"]["wofe"] else "off"}.'
                                                if fin.get('cfg') else (f'; members: {", ".join(fin.get("members") or [])}.' if fin.get('members') else '.')))]
    if fin.get('hyper'):
        B.append(('table', ['Hyper-parameter', 'Value'], [[k, str(v)] for k, v in fin['hyper'].items()]))
    if fin.get('columns'):
        B.append(('p', 'Inputs: ' + ', '.join(fin['columns'])))
    cf = dg['confusion_oof']
    B += [('h2', 'Confusion matrix (out-of-fold, High + Very High called prospective)'),
          ('table', ['', 'Predicted prospective', 'Predicted not'],
           [['Positive', cf['TP'], cf['FN']], ['Negative / pseudo', cf['FP'], cf['TN']]]),
          ('p', f'Sensitivity {_f(cf["sensitivity"])}, specificity {_f(cf["specificity"])}, precision {_f(cf["precision"])}, '
                f'kappa {_f(cf["kappa"])}, F1 {_f(cf["f1"])} at {cf["threshold_area"] * 100:.0f}% of the area.'),
          ('h2', 'Class areas'),
          ('table', ['Class', 'Area %', 'Positives', 'Negatives', 'Pseudo-absences'],
           [[n, _f(dg['class_area'][n], 1), dg['labels_by_class']['positive'][i], dg['labels_by_class']['negative'][i],
             dg['labels_by_class']['pseudo'][i]] for i, n in enumerate(['Low', 'Moderate', 'High', 'Very High'])])]
    for fn, cap in (('val_importance.png', 'Permutation importance.'), ('val_response_curves.png', 'Response curves.'),
                    ('val_dynamic_search.png', 'Choices made by the searches.'), ('val_convergence.png', 'Optimiser convergence.'),
                    ('map_uncertainty.png', 'Uncertainty layers.'), ('map_top_candidates.png', 'Top candidates.'),
                    ('val_wofe_contacts.png', 'WofE contrast of contact buffers.')):
        if (maps / fn).exists():
            B.append(('img', maps / fn, cap))
    # explainable AI
    B += xai_blocks(R, maps)
    # targets
    tp = Path(out_dir) / 'tables' / 'priority_targets.csv'
    if tp.exists() and tp.stat().st_size:
        import csv
        rows = list(csv.DictReader(open(tp, encoding='utf-8')))[:25]
        B += [('pagebreak',), ('h1', '7  Priority targets'),
              ('p', 'Untested targets (no positive cell inside) are ranked first, by priority = mean percentile x sqrt(area) x (1 - '
                    'model disagreement).'),
              ('table', ['ID', 'Rank', 'Area ha', 'Mean P', 'Max P', 'Unc.', 'Tested', 'Dist. sample m', 'Easting', 'Northing'],
               [[r['TGT_ID'], r['RANK'], r['AREA_HA'], r['MEAN_P'], r['MAX_P'], r['UNC'], r['TESTED'], r['DIST_SAMP'],
                 r['CENT_X'], r['CENT_Y']] for r in rows])]
        if rows and rows[0].get('DRIVER1'):
            B += [('h2', 'What drives each target (SHAP at its peak cell)'),
                  ('table', ['ID', 'Driver 1', 'SHAP', 'Driver 2', 'SHAP', 'Driver 3', 'SHAP'],
                   [[r['TGT_ID'], r['DRIVER1'], _f(r['SHAP1']), r['DRIVER2'], _f(r['SHAP2']), r['DRIVER3'], _f(r['SHAP3'])]
                    for r in rows if r.get('DRIVER1')])]
    # methods
    B += [('pagebreak',), ('h1', '8  Methods reference'), ('h2', 'Base algorithms')]
    B.append(('table', ['Algorithm', 'Family', 'Tuned hyper-parameters'],
              [[v['label'], v['family'], v['hyper']] for k, v in catalog.ALGORITHMS.items()]))
    B.append(('h2', 'Metaheuristic optimisers'))
    B.append(('table', ['Optimiser', 'How it searches'], [[v['label'], v['how']] for v in catalog.OPTIMISERS.values()]))
    B.append(('p', 'Dog-mating optimisation is this module\'s own canine-breeding metaheuristic (kennel hierarchy, oestrus, '
                   'dominance mating, litters, hybrid vigour, inbreeding control by outcrossing, retirement); it is inspired by, '
                   'but is not, the published Dingo and Dhole optimisation algorithms.'))
    B.append(('h2', 'Outputs'))
    B.append(('bullets', ['rasters/: prospectivity_stack.tif and single-band GeoTIFFs (prospectivity, classes with colour table, '
                          'uncertainty, novelty, extrapolation, WofE posterior), candidate_maps.tif, input and target stacks.',
                          'vectors/: prospectivity_grid, prospect_classes, priority_targets, training_cells, cv_blocks, contacts '
                          '(shapefiles and one GeoPackage).',
                          'tables/: leaderboard, outer-fold metrics, priority targets, importance, WofE weights, contact buffers, '
                          'model configurations and statistics.', 'maps/: PNG maps and validation figures.',
                          'Explainable AI: rasters/conformal_set.tif, conformal_p_prospective.tif, conformal_p_background.tif '
                          '(and grade_predicted.tif, grade_interval.tif, grade_exceedance.tif with graded targets); '
                          'vectors/xai_shap_points; tables/xai_*.csv and grade_*.csv; maps/xai_*.png.']))
    return B


XAI_METHODS = [
    ['SHAP (Kernel SHAP)', 'Shapley values: the fair share of each layer in moving a cell from the property average (base '
                           'value) to its prediction. Contributions add up exactly to the prediction. Absent layers take '
                           'their values from 16 weighted background cells (k-means medoids of the property).'],
    ['LIME', 'A local surrogate: the layers of one cell are re-sampled from the property, the selected model predicts every '
             'sample, and a kernel-weighted ridge regression on "same quartile as this cell" gives readable conditions '
             'and their weights; R² shows how well the surrogate fits locally.'],
    ['Counterfactuals', 'The fewest layer changes that move a cell across a class edge (or a grade across the cutoff). '
                        'The new values come from a real analogue cell nearby in layer space, so each counterfactual is '
                        'a combination the property actually contains.'],
    ['Conformal prediction', 'Classification: Mondrian (class-conditional) cross-conformal p-values calibrated on the '
                             'out-of-fold percentiles of the labelled cells, giving a prediction set for every cell. '
                             'Regression: cross-validation conformal intervals on the grade. Coverage is checked fold by '
                             'fold on held-out spatial blocks.'],
]


def contact_zone_blocks(R, maps, heading='h2'):
    """The evidence-tested lithological-contact influence zone (hard rock)."""
    cz = R.get('contact_zone')
    if not cz:
        return []
    B = [(heading, 'Lithological-contact influence zone (evidence-tested)'),
         ('p', 'The default hard-rock heuristics use contact proximity as one rank-based part of the hard-rock score and '
               'fixed distance bands in the weights of evidence. This step asks the training data whether a zone of '
               'mineralising influence around the lithological contacts is supported, how wide it is, and what including '
               'it would do to the prediction. ' + f'<b>Decision ({cz.get("mode")}):</b> ' + str(cz.get('decision', '')))]
    if not cz.get('tested'):
        return B
    if cz.get('width_m') is None:
        # tested, but no buffer width held more positives than its area share: no zone, so show the scan itself
        scan = cz.get('scan') or []
        if scan:
            B.append(('table', ['Buffer width (m)', 'Area %', 'Positives inside', 'Contrast C', 'Studentised C'],
                      [[_f(r['width_m'], 0), _f(r['area_pct'], 1), f'{r["positives_in"]} of {r["positives"]}',
                        _f(r['C'], 2), _f(r['studC'], 2)] for r in scan]))
        if cz.get('reasons'):
            B.append(('bullets', cz['reasons']))
        return B
    o = cz.get('oof') or {}
    rows = [['Zone width chosen by the data', f'{_f(cz["width_m"], 0)} m (halo to {_f(cz["halo_m"], 0)} m), '
                                               f'{_f(cz["area_pct"], 1)}% of the domain'],
            ['Positives inside (whole data)', f'{cz["positives_in"]}'],
            ['Studentised WofE contrast', f'{_f(cz["studC"], 2)} (needs {_f(cz["studC_needed"], 2)})']]
    if o:
        rows += [['Held-out positives inside the training-chosen zone', f'{_f(o["inside"], 0)} of {o["held_out_positives"]}, '
                                                                        f'{_f(o["expected"], 1)} expected by area'],
                 ['Block-adjusted one-sided test', f'z = {_f(o["z_adjusted"], 2)}, p = {_f(o["p"], 4)} (design effect '
                                                   f'{_f(o["design_effect"], 2)}, alpha {cz["rules"]["alpha"]})'],
                 ['Folds with lift above 1', f'{o["folds_with_lift"]} of {o["folds_total"]}']]
    rows.append(['Supported by the evidence', 'yes' if cz.get('supported') else 'no'])
    B.append(('table', ['Test', 'Result'], rows))
    if cz.get('classes'):
        B.append(('table', ['Zone class', 'Area %', 'Positives', 'W+', 'Membership in the score'],
                  [[c['zone'], _f(c['area_pct'], 1), c['positives'], _f(c['Wplus'], 2), _f(c['membership'], 2)]
                   for c in cz['classes']]))
    if cz.get('impact'):
        B.append(('p', 'Impact, out of fold on the same spatial folds as the model search (the zone refitted on each '
                       'training set): default heuristics against the heuristics with the contact zone. '
                       f'A loss above {cz["rules"]["tolerance"]:g} in PR-AUC or ROC-AUC, or above '
                       f'{cz["rules"].get("capture_tolerance", 5 * cz["rules"]["tolerance"]):g} in top-10% capture, counts as very '
                       f'negative; a zone holding more than {100 * cz["rules"]["exaggeration"]:.0f} points more of the top decile '
                       f'than of the held-out positives, or a heuristic map with rank correlation below '
                       f'{cz["rules"]["min_map_corr"]} to the default, counts as exaggerated.'))
        B.append(('table', ['Lens', 'Metric', 'Default', 'With contact zone', 'Change'],
                  [[i['lens'], i['metric'], _f(i['default']), _f(i['contact_zone']), f'{i["delta"]:+.3f}'] for i in cz['impact']]))
    mp = cz.get('map')
    if mp:
        B.append(('table', ['Map change (zone fitted on all positives)', 'Value'],
                  [['Rank correlation of the hard-rock score with the default', _f(mp['spearman'])],
                   ['Mean absolute change in percentile', _f(mp['mean_abs_change'])],
                   ['Cells changing class: hard-rock score / WofE', f'{_f(mp["class_change_pct"], 1)}% / {_f(mp["wofe_class_change_pct"], 1)}%'],
                   ['Top decile inside the zone: default -> with zone (score)',
                    f'{_f(100 * mp["top10_in_zone_default"], 0)}% -> {_f(100 * mp["top10_in_zone_contact"], 0)}%'],
                   ['Top decile inside the zone: default -> with zone (WofE)',
                    f'{_f(100 * mp["wofe_top10_in_zone_default"], 0)}% -> {_f(100 * mp["wofe_top10_in_zone_contact"], 0)}%'],
                   ['Held-out positives inside the zone', f'{_f(100 * (mp["positives_in_zone_oof"] or 0), 0)}%']]))
    fn = cz.get('final')
    if fn:
        B.append(('p', f'Final prediction against the zone: {_f(fn["high_in_zone_pct"], 1)}% of the High + Very High area lies '
                       f'in the zone, which covers {_f(fn["zone_area_pct"], 1)}% of the domain; {_f(fn["zone_high_pct"], 1)}% '
                       f'of the zone and {_f(fn["outside_high_pct"], 1)}% of the ground outside it are High or Very High '
                       f'(mean percentile {_f(fn["mean_pct_zone"])} inside, {_f(fn["mean_pct_outside"])} outside).'))
    if cz.get('reasons'):
        B.append(('bullets', cz['reasons']))
    if (maps / 'val_contact_zone.png').exists():
        B.append(('img', maps / 'val_contact_zone.png', 'Contact influence zone: evidence, out-of-fold test, impact and maps.'))
    return B


def xai_blocks(R, maps):
    X = R.get('xai') or {}
    if not X.get('tasks'):
        return [('pagebreak',), ('h1', '6  Explainable AI'),
                ('p', X.get('error') and f'The explanations could not be computed: {X["error"]}.' or
                 'Explanations were switched off for this run.')]
    B = [('pagebreak',), ('h1', '6  Explainable AI'),
         ('p', 'How the input layers drive the selected model. The target data decides the prediction type: '
               + ('the targets are positive / background cells, so the prospectivity model is a <b>classification</b>'
                  if 'classification' in X['tasks'] else '')
               + (' and the target layers also carry measured values, so a grade <b>regression</b> is modelled and '
                  'explained as well.' if 'regression' in X['tasks'] else '.')
               + (' ' + X['regression_note'] if X.get('regression_note') else '')),
         ('table', ['Method', 'What it tells you'], XAI_METHODS)]
    pl = X.get('players') or []
    grouped = [p for p in pl if p['kind'] != 'layer']
    if grouped:
        B += [('h2', 'Explanation units'),
              ('p', 'Most layers are explained one by one. These are explained together (lithology one-hot layers as one '
                    'unit; near-copies of each other as one; evidence classes with no layer of their own):'),
              ('table', ['Unit', 'Kind', 'Layers'], [[p['player'], p['kind'], p['layers']] for p in grouped])]
    C = X.get('classification')
    if C:
        win = R['winner_label']
        B += [('h2', f'Classification: {win}'),
              ('p', f'Explained output: the prospectivity percentile (0-1) of the map. Base value (property average over '
                    f'the background) {_f(C["base_value"])}; {C["global_cells"]} cells explained for the global picture, '
                    f'{C["coalitions"]} coalitions per cell ({"exact Shapley values" if C["exact"] else "kernel-weighted sample"}). '
                    f'The rebuilt predictor reproduces the map to within {C["fidelity_max_diff"]:.1e}.'),
              ('table', ['Layer / unit', 'Mean |SHAP|', 'Direction', 'Layers'],
               [[r['player'], _f(r['mean_abs_shap'], 4), _dir(r.get('direction')), r['layers']] for r in C['importance'][:15]])]
        B += _xai_imgs(maps, [('xai_shap_importance.png', 'Global SHAP importance.'), ('xai_shap_beeswarm.png', 'SHAP summary.'),
                              ('xai_shap_dependence.png', 'SHAP dependence.'), ('xai_shap_map.png', 'Strongest driver of each explained cell.'),
                              ('xai_ensemble_members.png', 'How each ensemble member uses the layers.')])
        B += _cases_blocks(C, 'percentile')
        B += _xai_imgs(maps, [('xai_shap_waterfalls.png', 'SHAP waterfalls of the explained cells.'),
                              ('xai_shap_decision.png', 'SHAP decision plot.'), ('xai_lime.png', 'LIME explanations.'),
                              ('xai_counterfactuals.png', 'Counterfactuals.')])
        cf = C['conformal']
        B += [('h2', f'Conformal prediction ({cf["confidence"] * 100:.0f}% confidence)'),
              ('p', f'Calibrated on the out-of-fold percentiles of {cf["calibration_positive"]} positive and '
                    f'{cf["calibration_background"]} background cells. A cell\'s set holds "prospective" when it scores at '
                    f'least as high as a share of known positives larger than {100 - cf["confidence"] * 100:.0f}%, and '
                    f'"background" likewise against the background cells. Background includes pseudo-absences, so it means '
                    f'"like random ground away from the samples", not "proven barren".'),
              ('table', ['Prediction set', '% of the property'], [[k, _f(v, 1)] for k, v in cf['set_area_pct'].items()]),
              ('table', ['Nominal', 'Coverage: positives', 'Coverage: background', 'Mean set size', 'Single-class sets'],
               [[f'{r["confidence"] * 100:.0f}%', _f(r['coverage_positive'], 3), _f(r['coverage_background'], 3),
                 _f(r['mean_set_size'], 2), _f(r['singleton_share'], 2)] for r in cf['coverage']])]
        B += _xai_imgs(maps, [('xai_conformal.png', 'Conformal coverage and set efficiency.'),
                              ('xai_conformal_map.png', 'Conformal prediction sets and p-values.')])
    G = X.get('regression')
    if G:
        unit = G.get('unit') or 'grade'
        b = G['leaderboard'][0]
        B += [('pagebreak',), ('h2', f'Regression: predicted {unit}'),
              ('p', f'{G["cells"]:,} cells carry a measured {unit} (median {_f(G["measured"]["median"])}, maximum '
                    f'{_f(G["measured"]["max"])}). {"Values were modelled as log(1 + grade) because they are skewed. " if G["transform"] != "none" else ""}'
                    f'The regressor with the lowest spatial-CV error is <b>{G["model"]}</b> (R² {_f(b["r2"])}, RMSE {_f(b["rmse"])}'
                    f'{" log units" if G["transform"] != "none" else ""}, Spearman {_f(b["spearman"])}). Conformal intervals at '
                    f'{G["confidence"] * 100:.0f}%' + (f'; exceedance probabilities for the cutoff {_f(G["cutoff"], 4)}.' if G.get('cutoff') is not None else '.')),
              ('table', ['Model', 'R²', 'RMSE', 'MAE', 'Spearman', f'RMSE ({unit})'],
               [[r['model'], _f(r['r2']), _f(r['rmse']), _f(r['mae']), _f(r['spearman']), _f(r['rmse_units'])] for r in G['leaderboard']]),
              ('table', ['Nominal', 'Coverage on held-out folds'], [[f'{r["confidence"] * 100:.0f}%', _f(r['coverage'])] for r in G['coverage']]),
              ('table', ['Layer / unit', 'Mean |SHAP|', 'Direction'],
               [[r['player'], _f(r['mean_abs_shap'], 4), _dir(r.get('direction'))] for r in G['importance'][:15]])]
        B += _xai_imgs(maps, [('xai_grade_model.png', 'Grade model.'), ('xai_grade_maps.png', 'Grade maps.'),
                              ('xai_grade_shap_importance.png', 'Grade SHAP importance.'),
                              ('xai_grade_shap_beeswarm.png', 'Grade SHAP summary.'),
                              ('xai_grade_shap_dependence.png', 'Grade SHAP dependence.')])
        B += _cases_blocks(G, unit)
        B += _xai_imgs(maps, [('xai_grade_shap_waterfalls.png', 'Grade SHAP waterfalls.'), ('xai_grade_lime.png', 'Grade LIME.'),
                              ('xai_grade_counterfactuals.png', 'Grade counterfactuals.')])
    return B


def _dir(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 'categorical / mixed'
    if v != v:
        return 'categorical / mixed'
    return 'higher raises it' if v >= .3 else ('lower raises it' if v <= -.3 else 'mixed (non-monotonic)')


def _xai_imgs(maps, items):
    return [('img', maps / f, c) for f, c in items if (maps / f).exists()]


def _cases_blocks(S, unit):
    rows = []
    for c in S.get('cases') or []:
        if 'shap' not in c:
            continue
        o = sorted(range(len(c['shap'])), key=lambda j: -abs(c['shap'][j]))[:3]
        names = [p for p in (S.get('player_names') or [])]
        cf = c.get('counterfactual') or {}
        sol = (cf.get('found') or [None])[0]
        cft = ('; '.join(f'{ch["before"]} -> {ch["after"].split(" = ", 1)[-1]}' for ch in sol['changes'])
               + f' => {_f(sol["f_after"])}') if sol else 'not reached within 5 changes'
        lime_top = ', '.join(r['condition'] for r in (c.get('lime') or {}).get('rows', [])[:2])
        rows.append([c['case'], f'{c["x"]:.0f}, {c["y"]:.0f}', _f(c['f']) + (f' ({c["class"]})' if c.get('class') else ''),
                     ', '.join(f'{(names[j] if j < len(names) else j)} {c["shap"][j]:+.3f}' for j in o), lime_top, cft])
    if not rows:
        return []
    return [('h2', 'Cells explained one by one'),
            ('table', ['Case', 'E, N', f'Prediction ({unit})', 'Top SHAP drivers', 'LIME top conditions', 'Counterfactual'], rows)]


_TAGS = r'</?(?:b|i)>|<br\s*/?>'


def _markup(s):
    """Text for a reportlab Paragraph: escape everything (layer conditions such as 'd <= 108' are text, not markup)
    except the few formatting tags the content model uses."""
    import html
    import re
    s = str(s); out, pos = [], 0
    for m in re.finditer(_TAGS, s):
        out += [html.escape(s[pos:m.start()], quote=False), m.group(0)]; pos = m.end()
    return ''.join(out + [html.escape(s[pos:], quote=False)])


def _plain(s):
    """Text for Word: drop only the formatting tags."""
    import re
    return re.sub(_TAGS, '', str(s))


def write_pdf(blocks, path, name=catalog.MODULE_NAME):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)
    ss = getSampleStyleSheet()
    body = ParagraphStyle('b', parent=ss['BodyText'], fontSize=9, leading=12)
    cellst = ParagraphStyle('c', parent=body, fontSize=7, leading=8.5)
    head = ParagraphStyle('hc', parent=cellst, textColor=colors.white, fontName='Helvetica-Bold')
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title=f'{name} run report')
    W = A4[0] - 3.2 * cm; story = []

    def footer(c, d):
        c.saveState(); c.setFont('Helvetica', 7); c.setFillColor(colors.grey)
        c.drawString(1.6 * cm, 0.9 * cm, name); c.drawRightString(A4[0] - 1.6 * cm, 0.9 * cm, f'Page {d.page}')
        c.restoreState()
    for b in blocks:
        k = b[0]
        if k == 'title':
            story += [Paragraph(_markup(b[1]), ss['Title'])]
        elif k == 'h1':
            story += [Paragraph(_markup(b[1]), ss['Heading1'])]
        elif k == 'h2':
            story += [Paragraph(_markup(b[1]), ss['Heading2'])]
        elif k == 'p':
            story += [Paragraph(_markup(b[1]), body), Spacer(1, 4)]
        elif k == 'bullets':
            story.append(ListFlowable([ListItem(Paragraph(_markup(t), body)) for t in b[1]], bulletType='bullet', start='•'))
        elif k == 'table':
            data = [[Paragraph(_markup(h), head) for h in b[1]]] + [[Paragraph(_markup(c), cellst) for c in r] for r in b[2]]
            t = Table(data, repeatRows=1, colWidths=None)
            t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3b4a5a')),
                                   ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f2f4f6')]),
                                   ('GRID', (0, 0), (-1, -1), .25, colors.HexColor('#c8cdd2')), ('VALIGN', (0, 0), (-1, -1), 'TOP')]))
            t._argW = [W / len(b[1])] * len(b[1])
            story += [t, Spacer(1, 6)]
        elif k == 'img':
            from PIL import Image as PI
            w, h = PI.open(b[1]).size; iw = W; ih = iw * h / w
            if ih > 19 * cm:
                ih = 19 * cm; iw = ih * w / h
            story.append(KeepTogether([Image(str(b[1]), iw, ih), Paragraph('<i>' + _markup(b[2]) + '</i>', cellst), Spacer(1, 8)]))
        elif k == 'pagebreak':
            story.append(PageBreak())
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def write_docx(blocks, path, name=catalog.MODULE_NAME):
    import re
    from docx import Document
    from docx.shared import Cm, Pt
    doc = Document()
    st = doc.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(10)
    sec = doc.sections[0]; sec.left_margin = sec.right_margin = Cm(1.8)
    strip = _plain
    for b in blocks:
        k = b[0]
        if k == 'title':
            doc.add_heading(b[1], 0)
        elif k == 'h1':
            doc.add_heading(b[1], 1)
        elif k == 'h2':
            doc.add_heading(b[1], 2)
        elif k == 'p':
            p = doc.add_paragraph()
            for part in re.split(r'(<b>.*?</b>)', str(b[1])):
                run = p.add_run(strip(part)); run.bold = part.startswith('<b>')
        elif k == 'bullets':
            for t in b[1]:
                doc.add_paragraph(strip(t), style='List Bullet')
        elif k == 'table':
            t = doc.add_table(rows=1, cols=len(b[1])); t.style = 'Light Grid Accent 1'
            for c, h in zip(t.rows[0].cells, b[1]):
                c.text = strip(h)
            for r in b[2]:
                cells = t.add_row().cells
                for c, v in zip(cells, r):
                    c.text = strip(v)
            for row in t.rows:
                for c in row.cells:
                    for p in c.paragraphs:
                        for run in p.runs:
                            run.font.size = Pt(7.5)
            doc.add_paragraph()
        elif k == 'img':
            doc.add_picture(str(b[1]), width=Cm(16.5))
            cp = doc.add_paragraph(b[2]); cp.runs[0].italic = True
        elif k == 'pagebreak':
            doc.add_page_break()
    doc.save(str(path))


def write(results, run, out_dir, log=print):
    out_dir = Path(out_dir); rd = out_dir / 'report'; rd.mkdir(parents=True, exist_ok=True)
    blocks = content(results, run, out_dir)
    made = []
    mode = (results.get('params') or {}).get('mode', 'alluvial')
    slug = catalog.view(mode).MODULE_SLUG
    for fn, w in ((f'{slug}_report.pdf', write_pdf), (f'{slug}_report.docx', write_docx)):
        try:
            w(blocks, rd / fn, catalog.view(mode).MODULE_NAME); made.append(fn)
        except Exception as e:
            log(f'Report {fn} failed: {type(e).__name__}: {e}')
    return made
