"""What kind of values a target attribute holds, and how each kind becomes positive / negative cells.

Known-mineralisation tables are not always assays. The same column can hold
  numeric      continuous results (grade, ppb, g/t), possibly stored as text with "<DL" entries;
  integer      counts or codes (number of workings, a 1-5 score);
  ordinal      ranked words: trace < low < moderate < high < very high (also weak / strong, minor / major ...);
  categorical  one label per record: "Au", "Cu", "gold", "yes" / "no", a deposit type;
  multi-categorical  several labels per record: "Au, Cu", "Au, Cu Zn", "Au/Ag", "Au + Cu".
`profile` reads a column and says which it is (with the classes and their counts); `to_target` turns a column into
positive records with a rule that fits its kind:
  numeric / integer   value >= cutoff (censored "<DL" read as half the limit);
  ordinal             rank >= rank of the lowest class chosen (default: every class above the lowest present);
  categorical / multi a record is positive when any of its labels is a chosen class (default: the gold labels
                      when the column has any, Au / gold / auriferous; otherwise a yes-like label for a yes / no
                      column; otherwise every labelled record).
Records with no label (empty cells) are unknown, never negative.
"""
from __future__ import annotations

import re

import numpy as np

from .values import parse_values

KINDS = ('auto', 'numeric', 'integer', 'ordinal', 'categorical', 'multi-categorical')
TYPE_LABEL = {'numeric': 'numeric (continuous)', 'integer': 'numeric (integer)', 'ordinal': 'ordinal (ranked words)',
              'categorical': 'categorical (one label per record)', 'multi-categorical': 'multi-categorical (several labels per record)',
              'empty': 'empty'}

ELEMENTS = set('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr '
               'Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W '
               'Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu REE PGE PGM'.split())
_ELEM_LOWER = {e.lower(): e for e in ELEMENTS}
ELEMENT_NAMES = {'gold': 'Au', 'silver': 'Ag', 'copper': 'Cu', 'zinc': 'Zn', 'lead': 'Pb', 'nickel': 'Ni', 'cobalt': 'Co',
                 'iron': 'Fe', 'manganese': 'Mn', 'tin': 'Sn', 'tungsten': 'W', 'molybdenum': 'Mo', 'platinum': 'Pt',
                 'arsenic': 'As', 'antimony': 'Sb', 'bismuth': 'Bi', 'uranium': 'U', 'chromium': 'Cr', 'tantalum': 'Ta',
                 'niobium': 'Nb', 'lithium': 'Li', 'diamond': 'Diamond', 'diamonds': 'Diamond'}
GOLD = {'au', 'gold', 'auriferous', 'au-bearing', 'gold-bearing'}
YES = {'yes', 'y', 'true', 't', 'present', 'positive', 'pos', 'mineralised', 'mineralized', 'anomalous', 'anomaly', 'x'}
# ranked words (rank) -- several vocabularies share a scale so mixed tables still order
ORDINAL = {'nil': 0, 'none': 0, 'absent': 0, 'barren': 0, 'not detected': 0, 'nd': 0,
           'trace': 1, 'traces': 1, 'very low': 1, 'very weak': 1, 'rare': 1,
           'low': 2, 'weak': 2, 'minor': 2, 'poor': 2, 'slight': 2,
           'moderate': 3, 'medium': 3, 'intermediate': 3, 'mod': 3, 'med': 3, 'fair': 3, 'common': 3,
           'high': 4, 'strong': 4, 'major': 4, 'good': 4, 'abundant': 4, 'rich': 4,
           'very high': 5, 'very strong': 5, 'intense': 5, 'very good': 5, 'very rich': 5, 'extreme': 5}
# entries that mean "no result" in assay tables; they do not count against a numeric column
NO_RESULT = {'ns', 'n.s.', 'na', 'n.a.', 'n/a', '-', '--', '---', 'is', 'i.s.', 'lnr', 'nr', 'nss', 'not sampled',
             'no sample', 'insufficient sample', 'missing', 'tbd', '?'}
_SPLIT = re.compile(r'\s*(?:[,;/|+&]|\band\b|\bwith\b)\s*', re.I)


def _norm(s):
    return re.sub(r'\s+', ' ', str(s).strip()).lower()


def canonical(tok):
    """'gold' -> 'Au', 'au' -> 'Au', ' Cu ' -> 'Cu'; other labels keep their spelling (trimmed)."""
    t = re.sub(r'\s+', ' ', str(tok).strip())
    lo = t.lower()
    if lo in ELEMENT_NAMES:
        return ELEMENT_NAMES[lo]
    if lo in _ELEM_LOWER and (len(t) <= 2 or t.upper() in ('REE', 'PGE', 'PGM')):
        return _ELEM_LOWER[lo]
    return t


def tokens(x):
    """Labels of one entry: 'Au, Cu Zn' -> ['Au', 'Cu', 'Zn']; 'Au/Ag' -> ['Au', 'Ag']; 'gold' -> ['Au']."""
    if x is None:
        return []
    if isinstance(x, float) and not np.isfinite(x):
        return []
    s = str(x).strip()
    if s == '' or s.lower() in ('nan', 'none', 'null', '<null>'):
        return []
    out = []
    for part in _SPLIT.split(s):
        part = part.strip().strip('()[]{}"\'').strip()
        if not part:
            continue
        words = part.split()
        # 'Cu Zn' / 'Au Ag Cu': a run of element symbols separated by spaces is several labels
        if len(words) > 1 and all(w.lower() in _ELEM_LOWER or w.lower() in ELEMENT_NAMES for w in words):
            out.extend(canonical(w) for w in words)
        else:
            out.append(canonical(part))
    seen, res = set(), []
    for t in out:
        if t.lower() not in seen:
            seen.add(t.lower()); res.append(t)
    return res


def profile(values, max_classes=40):
    """Detect the kind of a column. Returns dict(kind, label, n, n_empty, numeric_share, classes [[name, count]],
    order (ordinal classes, low to high), multi (share of records with several labels), suggested (default positive
    classes for a label column), examples)."""
    a = np.asarray(values, dtype=object)
    n = len(a)
    v, cens, info = parse_values(a)
    toks = [tokens(x) for x in a]
    filled = np.array([bool(t) for t in toks])
    nf = int(filled.sum())
    out = dict(n=int(n), n_empty=int(n - nf), numeric_share=0.0, classes=[], order=[], multi=0.0, suggested=[],
               examples=[])
    if nf == 0:
        return dict(out, kind='empty', label=TYPE_LABEL['empty'])
    noresult = sum(1 for x in a if str(x).strip().lower() in NO_RESULT)
    num_share = float(np.isfinite(v).sum()) / max(nf - noresult, 1)
    out['numeric_share'] = round(num_share, 3)
    if num_share >= 0.5:                 # mostly numbers: a results column with some text entries (skipped, counted)
        fv = v[np.isfinite(v)]
        integer = bool(np.all(np.abs(fv - np.round(fv)) < 1e-9)) and not cens.any()
        kind = 'integer' if integer else 'numeric'
        out.update(kind=kind, label=TYPE_LABEL[kind], min=float(fv.min()), max=float(fv.max()),
                   median=float(np.median(fv)), distinct=int(len(np.unique(fv))), censored=int(cens.sum()),
                   not_numeric=info['text'], examples=info['examples'])
        return out
    counts = {}
    for t in toks:
        for x in t:
            counts[x] = counts.get(x, 0) + 1
    multi = float(np.mean([len(t) > 1 for t in toks if t]))
    cls = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    out['classes'] = [[k, int(c)] for k, c in cls[:max_classes]]
    out['n_classes'] = len(cls)
    out['multi'] = round(multi, 3)
    low = {k.lower() for k in counts}
    if multi == 0 and low and all(k in ORDINAL for k in low) and len(low) >= 2:
        order = sorted(counts, key=lambda k: (ORDINAL[k.lower()], k.lower()))
        kind = 'ordinal'
        out['order'] = order
        out['suggested'] = [order[1]] if len(order) > 1 else order
    else:
        kind = 'multi-categorical' if multi > 0 else 'categorical'
        out['suggested'] = default_positive([k for k, _ in cls])
    out.update(kind=kind, label=TYPE_LABEL[kind], examples=[str(x) for x in a[filled][:5]])
    return out


def default_positive(classes):
    gold = [c for c in classes if c.lower() in GOLD or c == 'Au']
    if gold:
        return gold
    yes = [c for c in classes if c.lower() in YES]
    if yes:
        return yes
    return list(classes)


def parse_classes(text):
    """'Au; Cu' / 'Au, gold' -> canonical labels; empty -> []."""
    if not text:
        return []
    if isinstance(text, (list, tuple)):
        parts = text
    else:
        parts = re.split(r'\s*[,;|\n]\s*', str(text))
    out = []
    for p in parts:
        out.extend(tokens(p) or [])
    return out


def to_target(values, kind='auto', positive=None, cutoff=None):
    """Turn a column into records with a value and a positive flag.

    Returns dict(kind, value (float: grade, rank or NaN), has (record carries information), pos (positive),
    censored, positive_classes (labels used), rule (plain words), profile)."""
    a = np.asarray(values, dtype=object)
    prof = profile(a)
    k = prof['kind'] if kind in (None, '', 'auto') else kind
    if k == 'empty':
        k = prof['kind']
    n = len(a)
    res = dict(kind=k, profile=prof, censored=np.zeros(n, bool), positive_classes=[])
    if k in ('numeric', 'integer'):
        v, cens, info = parse_values(a)
        v = np.where(cens, v / 2.0, v)
        has = np.isfinite(v)
        cut = float(cutoff) if cutoff not in (None, '') else float(np.nanmedian(v)) if has.any() else 0.0
        res.update(value=v, has=has, pos=has & (v >= cut), censored=cens, cutoff=cut, numeric_info=info,
                   rule=f'value >= {cut:g}')
        return res
    toks = [tokens(x) for x in a]
    has = np.array([bool(t) for t in toks])
    chosen = parse_classes(positive)
    if k == 'ordinal':
        order = prof.get('order') or sorted({x for t in toks for x in t}, key=lambda s: ORDINAL.get(s.lower(), 99))
        rank_of = {c.lower(): ORDINAL.get(c.lower(), i) for i, c in enumerate(order)}
        rank = np.array([max((rank_of.get(x.lower(), np.nan) for x in t), default=np.nan) if t else np.nan for t in toks],
                        float)
        valid = [c for c in chosen if c.lower() in rank_of]
        if valid:
            thr = min(rank_of[c.lower()] for c in valid)
        else:
            present = sorted({rank_of[c.lower()] for c in order})
            thr = present[1] if len(present) > 1 else present[0]
        used = [c for c in order if rank_of[c.lower()] >= thr]
        res.update(value=rank, has=has & np.isfinite(rank), pos=np.isfinite(rank) & (rank >= thr), positive_classes=used,
                   rule=f'rank >= {thr:g} ({", ".join(used)})')
        return res
    classes = [c for c, _ in prof['classes']] if prof['classes'] else sorted({x for t in toks for x in t})
    if not chosen:
        chosen = prof.get('suggested') or default_positive(classes)
    want = {c.lower() for c in chosen}
    pos = np.array([any(x.lower() in want for x in t) for t in toks])
    res.update(value=np.where(pos, 1.0, np.where(has, 0.0, np.nan)), has=has, pos=pos, positive_classes=list(chosen),
               rule=('label is one of ' if k == 'categorical' else 'any label is one of ') + ', '.join(chosen))
    return res


def describe(prof):
    """One line for the Data page."""
    k = prof.get('kind')
    if k in ('numeric', 'integer'):
        s = (f'{TYPE_LABEL[k]}: {prof["n"] - prof["n_empty"]} values, {prof["min"]:g} to {prof["max"]:g} '
             f'(median {prof["median"]:g})')
        if prof.get('censored'):
            s += f', {prof["censored"]} below detection'
        if prof.get('not_numeric'):
            s += f', {prof["not_numeric"]} not numbers (skipped, e.g. {", ".join(map(repr, prof["examples"][:3]))})'
        return s
    if k == 'empty':
        return 'empty column'
    cl = ', '.join(f'{c} ({n})' for c, n in prof['classes'][:8])
    more = f' and {prof["n_classes"] - 8} more' if prof.get('n_classes', 0) > 8 else ''
    s = f'{TYPE_LABEL[k]}: {cl}{more}'
    if k == 'ordinal':
        s += f'; order {" < ".join(prof["order"])}'
    return s
