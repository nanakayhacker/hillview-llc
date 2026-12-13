"""The explainable-AI report as a Word document: how every input layer drives the selected model's prediction,
written out in plain language from the explanation results, with the tables and figures of the run.

It reuses the block model and the DOCX writer of the run report (report.write_docx); the narrative is generated
from results['xai'] (SHAP importance and effect profiles, the explained cells with their LIME rules and
counterfactuals, conformal sets and the grade model) and, in hard-rock runs, the contact-zone decision.
"""
from __future__ import annotations

import csv
import datetime as _dt
from pathlib import Path

from . import catalog
from .report import XAI_METHODS, _dir, _f, _xai_imgs, contact_zone_blocks, write_docx


def _num(v):
    """A layer value for prose: 3 significant figures, no exponent for ordinary magnitudes."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if v != v:
        return '-'
    a = abs(v)
    if a < 1e-9:
        return '0'
    if a >= 1e5 or a < 1e-3:
        return f'{v:.2e}'
    if a >= 100:
        return f'{v:,.0f}'
    return f'{v:.3g}'


def _xy(x, y):
    try:
        return f'{float(x):.0f}, {float(y):.0f}'
    except (TypeError, ValueError):
        return '-'


def _push(v, unit):
    """A SHAP value for prose."""
    if unit == 'percentile':
        return f'{v:+.3f} ({100 * v:+.1f} percentile points)'
    return f'{v:+.3g} {unit}'


def effect_text(row, unit):
    """One sentence on how a unit moves the prediction along its range."""
    e = row.get('effect') or {}
    name = row['player']
    if e.get('kind') == 'categorical':
        cats = e['categories']
        if not cats:
            return ''
        up, dn = cats[0], cats[-1]
        t = f'{name} acts by class: it raises the prediction most where it is {up["label"]} ({_push(up["mean_shap"], unit)} on average)'
        if len(cats) > 1 and dn['mean_shap'] < 0:
            t += f' and lowers it most where it is {dn["label"]} ({_push(dn["mean_shap"], unit)})'
        return t + '.'
    bins = e.get('bins') or []
    if not bins:
        return f'{name}: {_dir(row.get("direction"))}.'
    hi = max(bins, key=lambda b: b['mean_shap']); lo = min(bins, key=lambda b: b['mean_shap'])
    d = _dir(row.get('direction'))
    lead = {'higher raises it': f'Higher {name} raises the prediction',
            'lower raises it': f'Lower {name} raises the prediction'}.get(d, f'{name} acts non-monotonically')
    t = (f'{lead}: the strongest push up ({_push(hi["mean_shap"], unit)} on average) comes from values '
         f'{_num(hi["lo"])} to {_num(hi["hi"])}')
    if lo['mean_shap'] < 0:
        t += f', the strongest pull down ({_push(lo["mean_shap"], unit)}) from values {_num(lo["lo"])} to {_num(lo["hi"])}'
    cr = e.get('crossovers') or []
    if cr:
        t += f'; the effect changes sign near {", ".join(_num(c) for c in cr[:2])}'
    return t + '.'


def _share(imp):
    tot = sum(r['mean_abs_shap'] for r in imp) or 1.0
    return [100 * r['mean_abs_shap'] / tot for r in imp]


def _change(x):
    """One counterfactual change as prose: 'dem from 219 to 232' or 'Lithology from Granite to Greenstone'."""
    b_txt = x['before'].split(' = ', 1)[-1]; a_txt = x['after'].split(' = ', 1)[-1]
    try:
        float(b_txt.replace(',', ''))
        return f'{x["player"]} from {_num(x.get("before_value", b_txt))} to {_num(x.get("after_value", a_txt))}'
    except ValueError:                                           # a class (lithology, evidence class)
        return f'{x["player"]} from {b_txt} to {a_txt}'


def _case_text(c, S, unit):
    names = S.get('player_names') or []
    sh = c.get('shap') or []
    nm = lambda j: names[j] if j < len(names) else str(j)
    ups = sorted([j for j in range(len(sh)) if sh[j] > 0], key=lambda j: -sh[j])[:3]
    dns = sorted([j for j in range(len(sh)) if sh[j] < 0], key=lambda j: sh[j])[:2]
    t = (f'At E {c["x"]:.0f}, N {c["y"]:.0f} the model predicts {_f(c["f"])}'
         + (f' ({c["class"]})' if c.get('class') else '') + f', against the property average of {_f(S["base_value"])}. ')
    if ups:
        t += 'It is pushed up mainly by ' + ', '.join(f'{nm(j)} ({_push(sh[j], unit)})' for j in ups)
    if dns:
        t += ('; ' if ups else 'It is ') + 'held down by ' + ', '.join(f'{nm(j)} ({_push(sh[j], unit)})' for j in dns)
    t += '.'
    L = c.get('lime') or {}
    if L.get('rows'):
        t += (' LIME, fitting a simple local model around the cell (local R² ' + _f(L.get('r2'), 2) + '), reads it as: '
              + '; '.join(f'{r["condition"]} ({r["weight"]:+.3f})' for r in L['rows'][:3]) + '.')
    cf = c.get('counterfactual') or {}
    sol = (cf.get('found') or [None])[0]
    verb = 'reach' if cf.get('direction') == 'raise' else 'fall below'
    if sol:
        ch = '; '.join(_change(x) for x in sol['changes'])
        t += (f' Counterfactual: to {verb} {_f(cf.get("target"))} the cell would need {ch} '
              f'(as at a real analogue cell {sol.get("distance", 0):.2g} standardised units away), giving {_f(sol["f_after"])}'
              + (f' ({sol["class_after"]})' if sol.get('class_after') else '') + '.')
    elif cf:
        t += f' No combination of up to five layer changes taken from nearby analogue cells made it {verb} {_f(cf.get("target"))}: the prediction is robust.'
    return t


def blocks(results, run, out_dir):
    R = results; X = R.get('xai') or {}; P = R.get('params') or {}
    maps = Path(out_dir) / 'maps'
    mode = P.get('mode', 'alluvial'); name = catalog.view(mode).MODULE_NAME
    C, G = X.get('classification'), X.get('regression')
    B = [('title', f'Explainable AI report: {R.get("project", "")}'),
         ('p', f'{name}, run {run.get("id", "")}, written {_dt.datetime.now():%d %B %Y %H:%M}. Selected model: '
               f'<b>{R.get("winner_label", "")}</b> (chosen by out-of-fold {R.get("selection_metric", "")}).'),
         ('h1', '1  At a glance')]
    bl = []
    tasks = X.get('tasks') or []
    bl.append('Prediction type: ' + (' and '.join(
        {'classification': 'classification (prospective vs background: the prospectivity map)',
         'regression': 'regression (the measured grade at the target cells)'}[t] for t in tasks) or 'none') + '.')
    if C:
        imp = C['importance']; sh = _share(imp)
        top = ', '.join(f'{r["player"]} ({s:.0f}%)' for r, s in zip(imp[:3], sh[:3]))
        bl.append(f'The prospectivity map is driven mostly by {top} of the total explanation; the top five layers carry '
                  f'{sum(sh[:5]):.0f}%.')
        bl += [effect_text(r, 'percentile') for r in imp[:3]]
        bl.append(f'The explainer rebuilds the selected model and reproduces its map to within {C["fidelity_max_diff"]:.1e} of a '
                  f'percentile, so every explanation is of the real map.')
        cf = C.get('conformal') or {}
        if cf:
            sa = cf.get('set_area_pct') or {}
            bl.append(f'At {cf["confidence"] * 100:.0f}% confidence {_f(sa.get("Prospective only"), 1)}% of the domain is confidently '
                      f'prospective, {_f(sa.get("Uncertain (both)"), 1)}% uncertain, {_f(sa.get("Background only"), 1)}% confidently '
                      f'background and {_f(sa.get("Empty (unlike both)"), 1)}% unlike both (new ground for the model).')
    if G:
        b0 = G['leaderboard'][0]
        top = ', '.join(r['player'] for r in G['importance'][:3])
        bl.append(f'The grade ({G.get("unit")}) is modelled by {G["model"]} (spatial-CV R² {_f(b0["r2"])}); its strongest drivers are {top}.')
    cz = R.get('contact_zone')
    if cz:
        bl.append('Contact influence zone: ' + ('adopted. ' if cz.get('adopted') else 'not adopted. ') + str(cz.get('decision', '')))
    B.append(('bullets', [b for b in bl if b]))

    B += [('h1', '2  How to read this report'),
          ('p', 'Each explanation is about the selected model, not about geology in general: it shows which inputs the model '
                'relies on and how. A layer that ranks high because of where the samples happen to be (for example near access) '
                'is a reason to question the model, not a geological discovery.'),
          ('table', ['Method', 'What it tells you'], XAI_METHODS)]
    if C:
        B.append(('p', 'Classification explanations are in percentile units: a SHAP value of +0.10 moves a cell 10 percentile '
                       'points up the map relative to the property average (the base value).'))
    grouped = [p for p in (X.get('players') or []) if p['kind'] != 'layer']
    if grouped:
        B += [('p', 'Layers that carry the same information are explained as one unit, so credit is not split arbitrarily '
                    'between them:'),
              ('table', ['Unit', 'Kind', 'Layers'], [[p['player'], p['kind'], p['layers']] for p in grouped])]

    if C:
        imp = C['importance']; sh = _share(imp)
        B += [('pagebreak',), ('h1', '3  What drives the prospectivity map'),
              ('p', f'{C["global_cells"]} cells spread over the domain (random cells, known positives and the top of the map) '
                    f'were explained with Kernel SHAP ({C["coalitions"]} coalitions per cell, '
                    f'{"exact" if C["exact"] else "kernel-weighted sample"}; base value {_f(C["base_value"])}). '
                    'The table ranks the layers by their mean absolute contribution.'),
              ('table', ['#', 'Layer / unit', 'Share %', 'Mean |SHAP|', 'Direction'],
               [[i + 1, r['player'], _f(s, 1), _f(r['mean_abs_shap'], 4), _dir(r.get('direction'))]
                for i, (r, s) in enumerate(zip(imp[:15], sh[:15]))]),
              ('h2', 'How each layer acts'),
              ('bullets', [effect_text(r, 'percentile') for r in imp[:8] if r.get('effect')])]
        B += _xai_imgs(maps, [('xai_shap_importance.png', 'Mean |SHAP| per layer; colour shows the direction.'),
                              ('xai_shap_beeswarm.png', 'Every explained cell: SHAP value (x) and layer value (colour).'),
                              ('xai_shap_dependence.png', 'How the push changes along each of the top layers.'),
                              ('xai_shap_map.png', 'The strongest driver of each explained cell.'),
                              ('xai_ensemble_members.png', 'How each ensemble member uses the layers.')])
        B += [('pagebreak',), ('h1', '4  Cells explained one by one')]
        for c in C.get('cases') or []:
            if 'shap' in c:
                B += [('h2', c['case']), ('p', _case_text(c, C, 'percentile'))]
        B += _xai_imgs(maps, [('xai_shap_waterfalls.png', 'SHAP waterfalls: from the property average to each cell\'s prediction.'),
                              ('xai_shap_decision.png', 'Decision plot: every case climbing layer by layer.'),
                              ('xai_lime.png', 'LIME rules around each cell.'),
                              ('xai_counterfactuals.png', 'Counterfactuals: the smallest real changes that cross the class boundary.')])
        cf = C.get('conformal')
        if cf:
            B += [('pagebreak',), ('h1', '5  How confident is the map (conformal prediction)'),
                  ('p', f'Each cell gets a prediction set at {cf["confidence"] * 100:.0f}% confidence, calibrated on the out-of-fold '
                        f'scores of {cf["calibration_positive"]} positive and {cf["calibration_background"]} background cells. '
                        '"Prospective only" cells are the ones the evidence calls prospective with that confidence; "uncertain" '
                        'cells could be either; "empty" cells resemble neither the positives nor the background, so the model '
                        'is extrapolating there. Coverage is checked on held-out folds: the observed rate should be close to the '
                        'nominal one.'),
                  ('table', ['Prediction set', '% of the domain'], [[k, _f(v, 1)] for k, v in cf['set_area_pct'].items()]),
                  ('table', ['Nominal', 'Coverage: positives', 'Coverage: background', 'Mean set size', 'Single-class sets'],
                   [[f'{r["confidence"] * 100:.0f}%', _f(r['coverage_positive']), _f(r['coverage_background']),
                     _f(r['mean_set_size'], 2), _f(r['singleton_share'], 2)] for r in cf['coverage']])]
            B += _xai_imgs(maps, [('xai_conformal.png', 'Coverage, efficiency and sets by prospectivity class.'),
                                  ('xai_conformal_map.png', 'Conformal prediction sets and p-values.')])
    sec = 6
    if G:
        unit = G.get('unit') or 'grade'
        b0 = G['leaderboard'][0]
        B += [('pagebreak',), ('h1', f'{sec}  What drives the grade ({unit})'),
              ('p', f'{G["cells"]:,} cells carry a measured {unit} (median {_f(G["measured"]["median"])}, maximum '
                    f'{_f(G["measured"]["max"])}). The regressor with the lowest spatial cross-validation error is <b>{G["model"]}</b> '
                    f'(R² {_f(b0["r2"])}, Spearman {_f(b0["spearman"])}). '
                    + ('The grade was modelled as log(1 + grade) because it is skewed; predictions are back-transformed. '
                       if G.get('transform') not in (None, 'none') else '')
                    + f'Conformal intervals at {G["confidence"] * 100:.0f}% are given for every cell.'),
              ('table', ['Model', 'R²', 'RMSE', 'Spearman'],
               [[r['model'], _f(r['r2']), _f(r['rmse']), _f(r['spearman'])] for r in G['leaderboard']]),
              ('table', ['#', 'Layer / unit', 'Share %', 'Mean |SHAP|', 'Direction'],
               [[i + 1, r['player'], _f(s, 1), _f(r['mean_abs_shap'], 4), _dir(r.get('direction'))]
                for i, (r, s) in enumerate(zip(G['importance'][:12], _share(G['importance'])[:12]))]),
              ('bullets', [effect_text(r, unit) for r in G['importance'][:6] if r.get('effect')])]
        for c in G.get('cases') or []:
            if 'shap' in c:
                B += [('h2', c['case']), ('p', _case_text(c, G, unit))]
        B += _xai_imgs(maps, [('xai_grade_model.png', 'Grade model: leaderboard, observed vs predicted, coverage.'),
                              ('xai_grade_maps.png', 'Predicted grade, interval and exceedance.'),
                              ('xai_grade_shap_importance.png', 'Grade SHAP importance.'),
                              ('xai_grade_shap_beeswarm.png', 'Grade SHAP summary.'),
                              ('xai_grade_shap_dependence.png', 'Grade SHAP dependence.'),
                              ('xai_grade_shap_waterfalls.png', 'Grade SHAP waterfalls.'),
                              ('xai_grade_counterfactuals.png', 'Grade counterfactuals.')])
        sec += 1
    if cz:
        cb = contact_zone_blocks(R, maps, heading='h1')
        if cb:
            cb[0] = ('h1', f'{sec}  Geological plausibility: lithological-contact influence zone')
            B += [('pagebreak',)] + cb
            sec += 1
    tp = Path(out_dir) / 'tables' / 'priority_targets.csv'
    if tp.exists() and tp.stat().st_size:
        rows = list(csv.DictReader(open(tp, encoding='utf-8')))[:20]
        if rows and 'DRIVER1' in rows[0]:
            B += [('pagebreak',), ('h1', f'{sec}  What drives each priority target'),
                  ('p', 'SHAP at the peak cell of each target polygon: the three layers that push it up most.'),
                  ('table', ['Target', 'Rank', 'Max percentile', 'Peak E, N', 'Driver 1', 'Driver 2', 'Driver 3'],
                   [[r.get('TGT_ID', ''), r.get('RANK', ''), _f(r.get('MAX_P')), _xy(r.get('PEAK_X'), r.get('PEAK_Y')),
                     *[f'{r.get(f"DRIVER{k}", "")} ({_f(r.get(f"SHAP{k}"), 3)})' if r.get(f'DRIVER{k}') else '-' for k in (1, 2, 3)]]
                    for r in rows])]
    B += [('h1', 'Files with the full results'),
          ('bullets', ['tables/xai_shap_importance.csv, xai_effects.csv, xai_cases_shap.csv, xai_lime.csv, xai_counterfactuals.csv, '
                       'xai_shap_values.csv, xai_conformal_coverage.csv, xai_summary.json (and the xai_grade_ versions for the grade).',
                       'rasters/conformal_set.tif, conformal_p_prospective.tif, conformal_p_background.tif'
                       + (', grade_interval.tif, grade_predicted.tif, grade_exceedance.tif' if G else '') + '.',
                       'vectors/xai_shap_points (strongest driver of every explained cell); priority_targets (DRIVER1-3, SHAP1-3).'])]
    return B


def write(results, run, out_dir, log=print):
    """Write report/<module>_xai_explanation.docx; returns the file name or None."""
    if not (results.get('xai') or {}).get('tasks'):
        return None
    mode = (results.get('params') or {}).get('mode', 'alluvial')
    v = catalog.view(mode)
    rd = Path(out_dir) / 'report'; rd.mkdir(parents=True, exist_ok=True)
    fn = f'{v.MODULE_SLUG}_xai_explanation.docx'
    try:
        write_docx(blocks(results, run, out_dir), rd / fn, v.MODULE_NAME)
        return fn
    except Exception as e:                                    # the explanation report never blocks the run
        log(f'XAI Word report failed: {type(e).__name__}: {e}')
        return None
