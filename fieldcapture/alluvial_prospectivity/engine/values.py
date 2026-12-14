"""Reading assay values from attribute tables.

Survey tables often store results as text: censored results ("<0.005", "< 5"), over-range results (">10"),
decimal commas ("0,012") and non-results ("NS", "n.a.", "-", "IS", an element name such as "Au" left from a header
row). A plain conversion to float stops a whole run on the first such entry. These helpers read every entry that is
a number, mark censored ones, and count (with examples) the ones that are not results, so the run can say what it
skipped instead of failing.
"""
from __future__ import annotations

import re

import numpy as np

_NUM = re.compile(r'^\s*([<>]?)\s*=?\s*([-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][-+]?\d+)?)\s*'
                  r'(?:ppb|ppm|g/t|%)?\s*$', re.I)


def parse_values(values):
    """Return (v, censored, info).

    v         float array; NaN where the entry is not a number. A censored entry "<x" gives x (its detection
              limit) with censored=True, so the caller decides the substitution (usually x / 2).
    censored  bool array.
    info      dict(text=<count of non-numeric entries>, examples=[up to 5 distinct ones], over=<count of ">x">).
    """
    a = np.asarray(values, dtype=object)
    n = len(a)
    v = np.full(n, np.nan); cens = np.zeros(n, bool); over = 0
    bad = {}
    for i, x in enumerate(a):
        if x is None:
            continue
        if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
            v[i] = float(x)
            continue
        s = str(x).strip()
        if s == '' or s.lower() in ('nan', 'none', 'null'):
            continue
        m = _NUM.match(s)
        if not m:
            bad[s] = bad.get(s, 0) + 1
            continue
        num = m.group(2)
        if re.fullmatch(r'[-+]?\d{1,3}(?:,\d{3})+(?:\.\d*)?(?:[eE][-+]?\d+)?', num):
            num = num.replace(',', '')                                  # thousands separators: 1,234.5
        elif ',' in num and '.' not in num:
            num = num.replace(',', '.')                                 # decimal comma: 0,7
        else:
            num = num.replace(',', '')
        try:
            f = float(num)
        except ValueError:
            bad[s] = bad.get(s, 0) + 1
            continue
        if m.group(1) == '<':
            cens[i] = True; f = abs(f)
        elif m.group(1) == '>':
            over += 1
        v[i] = f
    return v, cens, dict(text=int(sum(bad.values())), examples=list(bad)[:5], over=over)


def no_numbers_message(layer, attr, info, numeric_fields=()):
    ex = ', '.join(repr(e) for e in info['examples'][:4])
    msg = (f'{layer}: attribute "{attr}" holds no numeric values (it has, for example, {ex}). Choose the column '
           f'that holds the assay results on the Data page')
    if numeric_fields:
        msg += f'; numeric columns in this layer: {", ".join(numeric_fields)}'
    return msg + '.'
