"""Localisation: the results of a finished regional run, clipped to a local area of interest and interpreted there.

A regional model is trained on a wide area so it sees enough positives, samples and contrast; the decision is usually
about a smaller ground inside it (a concession, a licence block). Localisation takes that local polygon and reads
every result of the finished run(s) at the places it covers, without refitting anything:

  * every output raster (GeoTIFF, all bands) clipped to the polygon, cells outside it set to no-data;
  * every output vector (targets, zones, samples, training cells, contacts, tiles...) clipped to the polygon;
  * every output table with coordinates (targets, zones, samples, explained cells, counterfactuals...) filtered to
    the rows inside it, with the nearest rows outside listed when none is inside;
  * for each result layer: the local values against the regional ones (mean, median, the regional percentile the
    local ground sits at, the share of the local ground in the regional top 1/5/10/25%, and its enrichment over the
    regional share); class layers by class, local share against regional share;
  * local hotspots: connected patches of regional top-10% ground inside the polygon, ranked, with their uncertainty
    and the distance to the nearest training point or sample (how well the data support them);
  * how the local ground differs from the region in the input evidence (z-score of the local mean), the local
    drivers of the model (SHAP values of the explained cells inside, or of the nearest ones), the training data and
    samples inside (data support), and the share of the local ground the model extrapolates to;
  * maps in the style of the regional maps, zoomed to the polygon with the surrounding ground faded for context, with
    the regional class limits, so a colour means the same as on the regional maps; diagrams; a Word and PDF report;
    a zip of everything; the polygon on the run's web map.

A hard-rock run that was sent to Source-Pathway-Trap is localised together with its tracing run (hybrid and
aggregator included), and a tracing run together with the hard-rock run it came from.

The regional run is only read: nothing of it is changed. Each localisation lives in runs/<rid>/local/<lid>/.
"""
from __future__ import annotations

import csv
import datetime as _dt
import re
import threading
import time
import traceback
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import catalog
from .storage import read_json, write_json

LID_RE = r'l[0-9]{8}-[0-9]{6}-[0-9a-f]{4}'
AOI_SUFFIXES = ('.shp', '.gpkg', '.geojson', '.json', '.kml', '.tab', '.mif')
SHARES = (.01, .05, .10, .25)
SHARE_NAMES = ['top 1%', '1-5%', '5-10%', '10-25%', 'rest (lower 75%)']
_ACTIVE: dict[str, threading.Thread] = {}

# what a layer says, so the text reads it the right way round
#   score        higher = more prospective / more likely source
#   uncertainty  higher = less certain (or further from the training data)
#   support      higher = better resolved by the data
#   context      terrain and geology indices: described, not ranked
ROLE = {
    'prospectivity': 'score', 'wofe_posterior': 'score', 'conformal_p_prospective': 'score', 'grade_pred': 'score',
    'grade_upper': 'score', 'grade_exceed': 'score', 'agreement_sd': 'uncertainty', 'cv_sd': 'uncertainty',
    'novelty': 'uncertainty', 'extrapolation': 'uncertainty', 'source_likelihood': 'score', 'source_probability': 'score',
    'placer_potential': 'score', 'trap_efficiency': 'context', 'dispersion': 'score', 'prior': 'score',
    'hybrid_score': 'score', 'ebf_belief': 'score', 'ebf_uncertainty': 'uncertainty', 'agg_confidence': 'score',
    'agg_probability': 'score', 'agg_hr_pct': 'score', 'agg_st_pct': 'score', 'agg_uncertainty': 'uncertainty',
}
MAIN = {'hardrock': ['prospectivity'], 'alluvial': ['prospectivity'],
        'sourcetrap': ['agg_confidence', 'hybrid_score', 'source_likelihood']}
UNC_MAIN = {'hardrock': ['agreement_sd', 'cv_sd'], 'alluvial': ['agreement_sd', 'cv_sd'],
            'sourcetrap': ['agg_uncertainty', 'ebf_uncertainty']}
# class layers: value -> label (the legend of the web map lists them in another order for some)
CLASS_SPECS = {
    'prospect_class': ({1: 'Low', 2: 'Moderate', 3: 'High', 4: 'Very High'}, (4, 3)),
    'hybrid_class': ({5: 'Very high (top 2%)', 4: 'High (top 2-5%)', 3: 'Moderate (top 5-10%)', 2: 'Low (top 10-25%)',
                      1: 'Background (lower 75%)'}, (5, 4)),
    'agg_class': ({5: 'Concordant high', 4: 'Concordant medium-high', 3: 'Hard-rock only', 2: 'Tracing only', 1: 'Neither'}, (5, 4)),
    'conformal_set': ({3: 'Prospective only', 2: 'Uncertain (both)', 1: 'Background only', 0: 'Empty (unlike both)'}, (3,)),
    'contact_zone': ({1: 'Core', 2: 'Halo', 3: 'Outside'}, (1,)),
    'terrain_domain': ({1: 'Low terrain (not modelled)', 2: 'Medium terrain', 3: 'High terrain'}, ()),
}
HOT = ['#7f0000', '#e34a33', '#fc8d59', '#fdd49e', '#e0e0e0']
PURPLE = ['#3f007d', '#6a51a3', '#9e9ac8', '#dadaeb', '#e0e0e0']
GREEN = ['#00441b', '#238b45', '#74c476', '#c7e9c0', '#e0e0e0']
COOL = ['#08306b', '#2171b5', '#6baed6', '#c6dbef', '#e0e0e0']
MODULE = {'hardrock': catalog.HR_MODULE_NAME, 'alluvial': catalog.MODULE_NAME, 'sourcetrap': catalog.ST_MODULE_NAME}
SHORT = {'hardrock': 'Hard-rock prospectivity', 'alluvial': 'Alluvial prospectivity', 'sourcetrap': 'Source-Pathway-Trap tracing'}
TAG = {'hardrock': 'hr', 'alluvial': 'ap', 'sourcetrap': 'st'}


class LocalError(ValueError):
    pass


# ============================================================================================ storage and jobs
def new_id():
    return time.strftime('l%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:4]


def ldir(rdir, lid):
    if not re.fullmatch(LID_RE, lid or ''):
        raise KeyError(lid)
    return Path(rdir) / 'local' / lid


def list_local(rdir):
    out = []
    for p in sorted((Path(rdir) / 'local').glob('l*/local.json'), reverse=True):
        j = read_json(p)
        if j:
            if j.get('status') in ('queued', 'running') and j['id'] not in _ACTIVE:
                j.update(status='interrupted', error='The application closed while the localisation was running.')
                write_json(p, j)
            out.append(j)
    return out


def save_upload(files, dest: Path):
    """Store the uploaded polygon (a zipped shapefile, a .gpkg / .geojson / .kml, or the parts of a shapefile) and
    return the path of the vector to read."""
    from .ingest import IngestError, safe_extract
    dest.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        name = Path(f.filename).name
        if not name:
            continue
        p = dest / name
        f.save(str(p)); saved.append(p)
    if not saved:
        raise LocalError('Choose the polygon of the local area (a zipped shapefile, .gpkg, .geojson or .kml).')
    for p in saved:
        if p.suffix.lower() == '.zip':
            try:
                safe_extract(p, dest / p.stem)
            except (IngestError, Exception) as e:  # noqa: BLE001
                raise LocalError(f'{p.name} could not be opened as a zip: {e}')
    cand = sorted(q for q in dest.rglob('*') if q.suffix.lower() in AOI_SUFFIXES and '__MACOSX' not in q.parts
                  and not q.name.startswith('._'))
    if not cand:
        raise LocalError('No vector file in the upload (expected .shp with its .shx/.dbf/.prj, .gpkg, .geojson or .kml).')
    shp = [q for q in cand if q.suffix.lower() == '.shp']
    return shp[0] if shp else cand[0]


def start(job: dict, out: Path, log_name='log.txt'):
    """Run a localisation in a background thread; its state is out/local.json."""
    meta = dict(id=job['id'], name=job['name'], status='queued', progress=0.0, stage='Queued', error=None,
                created=time.strftime('%Y-%m-%d %H:%M:%S'), finished=None, aoi=job['aoi_name'],
                sources=[dict(label=s['label'], mode=s['mode'], pid=s['pid'], rid=s['rid'], project=s['project'])
                         for s in job['sources']], summary=None)
    write_json(out / 'local.json', meta)

    def go():
        logf = open(out / log_name, 'a', encoding='utf-8')

        def log(*a):
            logf.write(time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a) + '\n'); logf.flush()

        def progress(stage, frac):
            j = read_json(out / 'local.json', {}); j.update(stage=stage, progress=round(float(frac), 3), status='running')
            write_json(out / 'local.json', j)
        try:
            summary = run(job, out, log=log, progress=progress)
            j = read_json(out / 'local.json', {})
            j.update(status='done', progress=1.0, stage='Finished', summary=summary, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
            write_json(out / 'local.json', j)
            log('Finished.')
        except Exception as e:  # noqa: BLE001
            log('ERROR: ' + ''.join(traceback.format_exception(e)))
            j = read_json(out / 'local.json', {})
            j.update(status='failed', stage='Failed', error=f'{type(e).__name__}: {e}' if not isinstance(e, LocalError) else str(e),
                     finished=time.strftime('%Y-%m-%d %H:%M:%S'))
            write_json(out / 'local.json', j)
        finally:
            logf.close()
            _ACTIVE.pop(job['id'], None)
    t = threading.Thread(target=go, name=f'local-{job["id"]}', daemon=True)
    _ACTIVE[job['id']] = t
    t.start()
    return meta


# ============================================================================================ reading the run
def _manifest(rdir):
    return read_json(Path(rdir) / 'web' / 'layers.json', {}) or {}


def _band_index(rdir):
    """{band description: (tif path, band number)} over the run's output rasters (first file wins)."""
    import rasterio
    idx = {}
    files = sorted((Path(rdir) / 'outputs' / 'rasters').glob('*.tif'))
    # single-band files first: their description is the layer itself
    files.sort(key=lambda f: (0 if f.stem in ('prospectivity', 'prospect_class') else 1, f.name))
    for f in files:
        try:
            with rasterio.open(f) as s:
                for i, d in enumerate(s.descriptions, 1):
                    if d and d not in idx:
                        idx[d] = (f, i)
        except Exception:  # noqa: BLE001
            continue
    return idx


_LSUFFIX = {'concentration': 'source_concentration', 'p_above': 'p_above_threshold', 'p95': 'concentration_p95',
            'resolution': 'resolution', 'recovery': 'recovery'}


def _resolve(entry, idx, rdir):
    """The (tif, band) of a web-map raster entry, or None."""
    import rasterio
    k = entry['key']
    for c in (k, k[3:] if k.startswith('in_') else None, k[2:] if k.startswith('g_') else None):
        if c and c in idx:
            return idx[c]
    if k == 'contact_zone':
        f = Path(rdir) / 'outputs' / 'rasters' / 'contact_influence_zone.tif'
        return (f, 1) if f.exists() else None
    if k == 'terrain_domain':
        f = Path(rdir) / 'outputs' / 'rasters' / 'terrain_domain.tif'
        return (f, 1) if f.exists() else None
    m = re.fullmatch(r'L\d+_(\w+)', k)
    if m and ':' in entry.get('title', ''):
        stem = Path(entry['title'].split(':')[0].strip()).stem
        f = Path(rdir) / 'outputs' / 'rasters' / f'{stem}_unmixing.tif'
        want = _LSUFFIX.get(m.group(1))
        if f.exists() and want:
            with rasterio.open(f) as s:
                if want in s.descriptions:
                    return f, s.descriptions.index(want) + 1
    return None


def _ref_grid(rdir):
    """Transform, shape and CRS of the run's grid (from its main raster)."""
    import rasterio
    R = Path(rdir) / 'outputs' / 'rasters'
    for n in ('prospectivity.tif', 'source_tracing.tif', 'hybrid_prospectivity.tif', 'prospectivity_stack.tif'):
        if (R / n).exists():
            f = R / n; break
    else:
        tifs = sorted(R.glob('*.tif'))
        if not tifs:
            raise LocalError(f'The run {Path(rdir).name} has no output rasters to localise.')
        f = tifs[0]
    with rasterio.open(f) as s:
        epsg = s.crs.to_epsg() if s.crs else None
        return SimpleNamespace(transform=s.transform, H=s.height, W=s.width, epsg=epsg, crs=s.crs,
                               x0=s.transform.c, y1=s.transform.f, cell=abs(s.transform.a))


def _read_band(path, band, shape):
    import rasterio
    with rasterio.open(path) as s:
        if (s.height, s.width) != shape:
            return None
        a = s.read(band).astype(float)
        nd = s.nodata
    if nd is not None:
        a[a == nd] = np.nan
    a[~np.isfinite(a)] = np.nan
    return a


# ============================================================================================ the polygon
def read_aoi(path, G, log):
    """The local polygon in the run CRS (realigned when its CRS is wrong or missing), dissolved, plus its parts."""
    import shapely
    from .engine import crsfit
    box = (G.x0, G.y1 - G.H * G.cell, G.x0 + G.W * G.cell, G.y1)
    try:
        g, info = crsfit.fit(path, G.epsg, box, min_overlap=1e-6)
    except Exception as e:  # noqa: BLE001
        raise LocalError(f'The local polygon could not be read: {type(e).__name__}: {e}')
    if info['status'] == 'realigned':
        log(f'The local polygon did not reach the regional grid in its declared CRS ({info["declared"]}); its coordinates fit '
            f'{info["used"]}, so it was realigned to EPSG:{G.epsg}.')
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    g = g[g.geometry.geom_type.isin(['Polygon', 'MultiPolygon'])]
    if not len(g):
        raise LocalError('The local area must be a polygon layer (the upload has no polygon).')
    g['geometry'] = shapely.make_valid(g.geometry.values)
    geom = shapely.make_valid(g.geometry.union_all())
    if geom.is_empty or not shapely.box(*box).intersects(geom):
        b = g.total_bounds
        raise LocalError(f'The local polygon (E {b[0]:,.0f}-{b[2]:,.0f}, N {b[1]:,.0f}-{b[3]:,.0f}) does not overlap the '
                         f'regional grid (E {box[0]:,.0f}-{box[2]:,.0f}, N {box[1]:,.0f}-{box[3]:,.0f}, EPSG:{G.epsg}).')
    import pandas as pd
    name_col = next((c for c in g.columns if c != 'geometry' and (pd.api.types.is_string_dtype(g[c]) or g[c].dtype == object)
                     and g[c].notna().all() and g[c].astype(str).str.len().between(1, 60).all()), None)
    parts = [dict(name=str(r[name_col]) if name_col else f'Part {i + 1}', geometry=r.geometry)
             for i, (_, r) in enumerate(g.iterrows())]
    return geom, parts, info


def _mask(geom, G, all_touched=False):
    from rasterio.features import rasterize
    return rasterize([(geom, 1)], out_shape=(G.H, G.W), transform=G.transform, fill=0, all_touched=all_touched,
                     dtype='uint8').astype(bool)


def _window(m, G, margin=.18):
    r, c = np.nonzero(m)
    r0, r1, c0, c1 = r.min(), r.max() + 1, c.min(), c.max() + 1
    pad = int(max(3, margin * max(r1 - r0, c1 - c0)))
    return max(0, r0 - pad), min(G.H, r1 + pad), max(0, c0 - pad), min(G.W, c1 + pad)


# ============================================================================================ statistics
def _share_classes(v, ok):
    """Regional share classes 1..5 (top 1%, 1-5%, 5-10%, 10-25%, rest); ties are never split."""
    out = np.full(v.shape, np.nan)
    w = v[ok]
    if not w.size:
        return out
    srt = np.sort(w)
    share = (w.size - np.searchsorted(srt, w, side='left')) / w.size
    k = np.full(w.size, 5.0)
    for i in range(len(SHARES) - 1, -1, -1):
        k[share <= SHARES[i] + 1e-12] = i + 1
    out[ok] = k
    return out


def _pctile(v, ok, sel):
    """Regional percentile (0-1) of the values at `sel`: the mid-rank of each value in the regional ground, so ground
    tied at one value (e.g. a background of zeros) sits in the middle of its tie, not at its top."""
    srt = np.sort(v[ok]); x = v[sel]
    return (np.searchsorted(srt, x, side='left') + np.searchsorted(srt, x, side='right')) / (2.0 * max(srt.size, 1))


def layer_stats(key, title, a, m, role, unit=''):
    ok = np.isfinite(a)
    loc = ok & m
    if not loc.any():
        return None
    reg_v, loc_v = a[ok], a[loc]
    s = dict(key=key, title=title, role=role, unit=unit, cells=int(loc.sum()), coverage=float(loc.sum() / max(m.sum(), 1)),
             local_mean=float(loc_v.mean()), local_median=float(np.median(loc_v)), local_p90=float(np.percentile(loc_v, 90)),
             local_min=float(loc_v.min()), local_max=float(loc_v.max()), regional_mean=float(reg_v.mean()),
             regional_median=float(np.median(reg_v)), regional_p90=float(np.percentile(reg_v, 90)),
             regional_min=float(reg_v.min()), regional_max=float(reg_v.max()))
    if key in CLASS_SPECS or role == 'class':
        names, best = CLASS_SPECS.get(key, ({}, ()))
        vals = sorted(set(np.unique(reg_v).astype(int).tolist()))
        rows = []
        for v in vals:
            rs, ls = float((reg_v == v).mean()), float((loc_v == v).mean())
            rows.append(dict(value=v, label=names.get(v, str(v)), regional=rs, local=ls,
                             enrichment=(ls / rs) if rs > 0 else None, local_km2=None))
        s.update(kind='class', classes=rows, best=list(best))
        if best:
            rb = float(np.isin(reg_v, best).mean()); lb = float(np.isin(loc_v, best).mean())
            s.update(best_regional=rb, best_local=lb, best_enrichment=(lb / rb) if rb > 0 else None)
        return s
    p = _pctile(a, ok, loc)
    cls = _share_classes(a, ok)
    reg_c, loc_c = cls[ok], cls[loc]
    shares = []
    for k, nm in enumerate(SHARE_NAMES, 1):
        rs, ls = float((reg_c == k).mean()), float((loc_c == k).mean())
        shares.append(dict(cls=k, label=nm, regional=rs, local=ls, enrichment=(ls / rs) if rs > 0 else None))
    rs10 = float((reg_c <= 3).mean()); ls10 = float((loc_c <= 3).mean())
    lo = float(reg_v.min())
    s.update(background_regional=float((reg_v == lo).mean()), background_local=float((loc_v == lo).mean()))
    s.update(kind='continuous', pct_mean=float(p.mean()), pct_median=float(np.median(p)), pct_p10=float(np.percentile(p, 10)),
             pct_p90=float(np.percentile(p, 90)), shares=shares, top10_regional=rs10, top10_local=ls10,
             top10_enrichment=(ls10 / rs10) if rs10 > 0 else None)
    return s


def verdict(s):
    """One sentence on where the local ground sits in the region, read the right way round for the layer."""
    if s is None:
        return ''
    if s['kind'] == 'class':
        if not s.get('best'):
            return ''
        e = s.get('best_enrichment')
        top = ' and '.join(next(c['label'] for c in s['classes'] if c['value'] == b) for b in s['best']
                           if any(c['value'] == b for c in s['classes']))
        txt = (f'{100 * s["best_local"]:.1f}% of the local ground is {top}, against {100 * s["best_regional"]:.1f}% of the '
               f'region')
        return txt + (f' ({_enrich_words(e)}).' if e is not None else '.')
    e = s.get('top10_enrichment'); pm = s['pct_mean']
    if s['role'] == 'uncertainty':
        how = ('less certain than most of the region' if pm > .6 else 'more certain than most of the region' if pm < .4
               else 'about as certain as the region on average')
        return (f'The local ground sits on average at the {_ord(100 * pm)} regional percentile of "{s["title"]}": the '
                f'predictions here are {how}; {100 * s["top10_local"]:.1f}% of it is among the regional 10% least certain.')
    if s['role'] == 'context':
        return (f'Local mean {_num(s["local_mean"])} against a regional mean of {_num(s["regional_mean"])} '
                f'({_ord(100 * pm)} regional percentile on average).')
    bg = ''
    if s.get('background_regional', 0) > .25:
        bg = (f' {100 * s["background_local"]:.0f}% of the local ground (and {100 * s["background_regional"]:.0f}% of the region) '
              f'is at the regional background value ({_num(s["regional_min"])}), so the percentiles are coarse here.')
    return (f'On average the local ground sits at the {_ord(100 * pm)} regional percentile (median {_ord(100 * s["pct_median"])}); '
            f'{100 * s["top10_local"]:.1f}% of it is in the regional top 10%' +
            (f' ({_enrich_words(e)}).' if e is not None else '.') + bg)


def _ord(v):
    n = int(round(float(v)))
    suf = 'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')
    return f'{n}{suf}'


def _enrich_words(e):
    if e is None:
        return ''
    if e >= 2:
        return f'{e:.1f} times the regional share: markedly more prospective than the region'
    if e >= 1.25:
        return f'{e:.1f} times the regional share: more prospective than the regional average'
    if e >= .8:
        return f'{e:.2f} times the regional share: about as prospective as the region'
    if e > 0:
        return f'{e:.2f} times the regional share: less prospective than the region at large'
    return 'none of it: the local ground is not among the regionally strongest'


def _num(v, nd=3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return '-'
    if not np.isfinite(v):
        return '-'
    a = abs(v)
    if a >= 1000:
        return f'{v:,.0f}'
    if a >= 100:
        return f'{v:.1f}'
    return f'{v:.{nd}g}' if a < 1 else f'{v:.{nd}f}'.rstrip('0').rstrip('.')


# ============================================================================================ clipping
def clip_rasters(rdir, geom, out, tag, log):
    """Every output GeoTIFF clipped to the polygon (all bands, band names kept, outside = no-data)."""
    import rasterio
    from rasterio.mask import mask as rmask
    made = []
    for f in sorted((Path(rdir) / 'outputs' / 'rasters').glob('*.tif')):
        try:
            with rasterio.open(f) as s:
                nd = s.nodata
                if nd is None:
                    nd = 0 if s.dtypes[0] in ('uint8', 'uint16') else -9999
                try:
                    arr, tr = rmask(s, [geom], crop=True, nodata=nd, filled=True)
                except ValueError:                         # the polygon misses this raster
                    try:
                        arr, tr = rmask(s, [geom], crop=True, nodata=nd, filled=True, all_touched=True)
                    except ValueError:
                        continue
                prof = s.profile.copy()
                prof.update(height=arr.shape[1], width=arr.shape[2], transform=tr, nodata=nd, compress='deflate',
                            tiled=arr.shape[1] >= 256 and arr.shape[2] >= 256)
                prof.pop('blockxsize', None); prof.pop('blockysize', None)
                if not prof.get('tiled'):
                    prof.pop('tiled', None)
                dst = out / f'{tag}_{f.name}'
                with rasterio.open(dst, 'w', **prof) as d:
                    d.write(arr)
                    for i, desc in enumerate(s.descriptions, 1):
                        if desc:
                            d.set_band_description(i, desc)
                    if s.tags():
                        d.update_tags(**s.tags())
            made.append(dst.name)
        except Exception as e:  # noqa: BLE001 -- one raster never stops the others
            log(f'Raster {f.name} not clipped: {type(e).__name__}: {e}')
    return made


def _vector_sources(rdir):
    """(name, path, layer) of every output vector: shapefiles, and GeoPackage layers that are not also a shapefile."""
    import pyogrio
    V = Path(rdir) / 'outputs' / 'vectors'
    out, seen = [], set()
    for f in sorted(V.glob('*.shp')):
        out.append((f.stem, f, None)); seen.add(f.stem)
    for f in sorted(V.glob('*.gpkg')):
        try:
            for lname, _ in pyogrio.list_layers(f):
                if lname not in seen:
                    out.append((lname, f, lname)); seen.add(lname)
        except Exception:  # noqa: BLE001
            continue
    return out


def clip_vectors(rdir, geom, epsg, out_dir, gpkg, tag, log):
    """Every output vector clipped to the polygon. Returns {name: GeoDataFrame (in the run CRS)}."""
    import geopandas as gpd
    import shapely
    res = {}
    bb = tuple(geom.bounds)
    for name, path, layer in _vector_sources(rdir):
        try:
            g = gpd.read_file(path, layer=layer, bbox=bb) if layer else gpd.read_file(path, bbox=bb)
        except Exception:  # noqa: BLE001 -- drivers without bbox support
            try:
                g = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
            except Exception as e:  # noqa: BLE001
                log(f'Vector {name} not read: {type(e).__name__}: {e}'); continue
        if g.crs is None:
            g = g.set_crs(epsg)
        elif g.crs.to_epsg() != epsg:
            g = g.to_crs(epsg)
        g = g[g.geometry.notna() & ~g.geometry.is_empty]
        if not len(g):
            res[name] = g; continue
        try:
            inside = g.intersects(geom)
            g = g[inside].copy()
            if len(g):
                kinds = set(g.geometry.geom_type)
                if not kinds <= {'Point', 'MultiPoint'}:
                    whole = g.geometry.area if kinds <= {'Polygon', 'MultiPolygon'} else None
                    g['geometry'] = shapely.intersection(g.geometry.values, geom)
                    # a feature that only touches the boundary leaves a line, a point or a sliver: not inside
                    if whole is not None:
                        ar = g.geometry.area
                        g = g[(ar >= 100.0) | (ar >= .01 * whole)].copy()
                        whole = whole.loc[g.index]
                        a = g.geometry.area
                        g['LOC_HA'] = np.round(a.values / 1e4, 3)
                        g['LOC_PCT'] = np.round(100 * a.values / np.maximum(whole.values, 1e-9), 1)
                    else:
                        g = g[g.geometry.length > 0]
                    g = g[~g.geometry.is_empty]
        except Exception as e:  # noqa: BLE001
            log(f'Vector {name} not clipped: {type(e).__name__}: {e}'); continue
        res[name] = g
        if len(g):
            try:
                g.to_file(out_dir / f'{tag}_{name}.shp')
            except Exception:  # noqa: BLE001 -- shapefile limits (mixed geometry, long fields): the GeoPackage has it
                pass
            try:
                g.to_file(gpkg, layer=f'{tag}_{name}', driver='GPKG')
            except Exception as e:  # noqa: BLE001
                log(f'Vector {name} not written to the GeoPackage: {type(e).__name__}: {e}')
    return res


XY_PAIRS = (('x', 'y'), ('X', 'Y'), ('CENT_X', 'CENT_Y'), ('PEAK_X', 'PEAK_Y'), ('from_x', 'from_y'), ('TRAP_X', 'TRAP_Y'),
            ('easting', 'northing'), ('EASTING', 'NORTHING'))


def _xy_cols(cols):
    for a, b in XY_PAIRS:
        if a in cols and b in cols:
            return a, b
    return None


def clip_tables(rdir, geom, out_dir, tag, log):
    """Output tables with coordinates, filtered to the rows inside the polygon; the nearest rows outside when none is.
    Returns {name: dict(columns, inside=[rows], nearest=[(distance, row)], total)}."""
    import shapely
    res = {}
    for f in sorted((Path(rdir) / 'outputs' / 'tables').glob('*.csv')):
        try:
            with open(f, newline='', encoding='utf-8') as fh:
                rd = csv.DictReader(fh)
                cols = rd.fieldnames or []
                xy = _xy_cols(cols)
                if not xy:
                    continue
                rows = list(rd)
        except Exception:  # noqa: BLE001
            continue
        if not rows:
            continue
        X = np.array([_float(r.get(xy[0])) for r in rows]); Y = np.array([_float(r.get(xy[1])) for r in rows])
        ok = np.isfinite(X) & np.isfinite(Y)
        pts = shapely.points(np.where(ok, X, 0), np.where(ok, Y, 0))
        ins = ok & shapely.contains_xy(geom, np.where(ok, X, 0), np.where(ok, Y, 0))
        inside = [rows[i] for i in np.flatnonzero(ins)]
        near = []
        if not inside and ok.any():
            d = shapely.distance(pts, geom); d[~ok] = np.inf
            for i in np.argsort(d)[:3]:
                if np.isfinite(d[i]):
                    near.append((float(d[i]), rows[i]))
        res[f.stem] = dict(columns=cols, inside=inside, nearest=near, total=len(rows), xy=xy)
        if inside:
            with open(out_dir / f'{tag}_{f.name}', 'w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(inside)
    return res


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


# ============================================================================================ one run
def localise_source(src, geom, parts, out, log, progress):
    """Clip and interpret one regional run. Returns its section of the summary."""
    rdir = Path(src['rdir']); mode = src['mode']; tag = TAG[mode]
    G = _ref_grid(rdir)
    if G.epsg is None:
        raise LocalError(f'The rasters of run {src["rid"]} have no CRS.')
    m = _mask(geom, G)
    if not m.any():
        m = _mask(geom, G, all_touched=True)
    if not m.any():
        raise LocalError('The local polygon covers no cell of the regional grid.')
    for sub in ('rasters', 'vectors', 'tables', 'maps'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    progress(.05)
    rasters = clip_rasters(rdir, geom, out / 'rasters', tag, log)
    log(f'{src["label"]}: {len(rasters)} rasters clipped.')
    progress(.2)
    gpkg = out / 'vectors' / f'local_{tag}.gpkg'
    vecs = clip_vectors(rdir, geom, G.epsg, out / 'vectors', gpkg, tag, log)
    log(f'{src["label"]}: {sum(1 for g in vecs.values() if len(g))} of {len(vecs)} vector layers reach the local area.')
    tabs = clip_tables(rdir, geom, out / 'tables', tag, log)
    progress(.35)

    man = _manifest(rdir)
    idx = _band_index(rdir)
    cell_km2 = G.cell ** 2 / 1e6
    # the modelled ground of this run: cells with a value of the main layer
    layers, arrays = [], {}
    for e in man.get('rasters', []):
        if e.get('group') in ('Input layers',):
            continue
        rb = _resolve(e, idx, rdir)
        if not rb:
            continue
        a = _read_band(rb[0], rb[1], (G.H, G.W))
        if a is None:
            continue
        legend = e.get('legend')
        role = 'class' if (isinstance(legend, list) or e['key'] in CLASS_SPECS) else ROLE.get(e['key'])
        if role is None:
            role = {'Uncertainty': 'uncertainty', 'Geomorphology': 'context', 'Inputs': 'context'}.get(e.get('group'), 'score')
            if e['key'].endswith('_resolution'):
                role = 'support'
        st = layer_stats(e['key'], e['title'], a, m, role, e.get('unit', ''))
        if st is None:
            continue
        st.update(group=e.get('group'), source=rb[0].name, band=rb[1], legend=legend if isinstance(legend, list) else None)
        layers.append(st); arrays[e['key']] = a
    progress(.5)
    main = next((k for k in MAIN[mode] if k in arrays), None)
    unc = next((k for k in UNC_MAIN[mode] if k in arrays), None)
    dom = np.isfinite(arrays[main]) if main else np.ones((G.H, G.W), bool)
    area = dict(local_km2=float(m.sum() * cell_km2), polygon_km2=float(geom.area / 1e6),
                regional_km2=float(dom.sum() * cell_km2), modelled_local_km2=float((m & dom).sum() * cell_km2),
                share_of_region=float((m & dom).sum() / max(dom.sum(), 1)), cells=int(m.sum()), cell_m=float(G.cell))

    # data support: training cells / samples / occurrences inside against the regional density
    support = _support(vecs, tabs, rdir, geom, area, mode, G)
    # hotspots on the main layer
    hot, hot_gdf = (_hotspots(arrays[main], dom, m, G, arrays.get(unc), _data_points(rdir, tabs)) if main else ([], None))
    if hot_gdf is not None and len(hot_gdf):
        hot_gdf.to_file(out / 'vectors' / f'{tag}_local_hotspots.shp')
        hot_gdf.to_file(gpkg, layer=f'{tag}_local_hotspots', driver='GPKG')
    # parts of a multi-polygon upload
    part_rows = []
    if main and len(parts) > 1:
        for p in parts:
            pm = _mask(p['geometry'], G)
            if not pm.any():
                pm = _mask(p['geometry'], G, all_touched=True)
            sp = layer_stats(main, main, arrays[main], pm, 'score') if pm.any() else None
            if sp:
                part_rows.append(dict(name=p['name'], km2=float(pm.sum() * cell_km2), pct_mean=sp['pct_mean'],
                                      top10=sp['top10_local'], enrichment=sp['top10_enrichment']))
    # input evidence: how the local ground differs from the region
    contrast = _contrast(idx, rdir, G, m, dom, mode)
    # explanations
    xai = _local_xai(tabs, vecs)
    progress(.6)
    W = _window(m, G)
    figs = []
    try:
        figs = _figures(src, G, m, W, geom, layers, arrays, main, unc, hot, vecs, contrast, xai, part_rows, out / 'maps', tag,
                        lambda f: progress(.6 + .35 * f))
    except Exception as e:  # noqa: BLE001
        log(f'{src["label"]}: figures failed: {type(e).__name__}: {e}')
    sec = dict(label=src['label'], mode=mode, tag=tag, pid=src['pid'], rid=src['rid'], project=src['project'],
               module=MODULE[mode], epsg=G.epsg, area=area, layers=layers, main=main, unc=unc, hotspots=hot,
               parts=part_rows, support=support, contrast=contrast, xai=xai, figures=figs, rasters=rasters,
               vectors={k: dict(n=int(len(g)), geom=(sorted(set(g.geometry.geom_type))[0] if len(g) else None))
                        for k, g in vecs.items()},
               tables={k: dict(n=len(v['inside']), total=v['total']) for k, v in tabs.items()},
               items=_items(vecs, tabs, mode))
    sec['text'] = interpret(sec)
    progress(1.0)
    return sec


def _support(vecs, tabs, rdir, geom, area, mode, G):
    """Training data / samples / occurrences inside the local area against what the regional density would put there."""
    out = []
    reg_km2 = max(area['regional_km2'], 1e-9); loc_km2 = max(area['modelled_local_km2'], 1e-9)

    def add(what, n_in, n_all):
        exp = n_all * loc_km2 / reg_km2
        out.append(dict(what=what, inside=int(n_in), regional=int(n_all), expected=float(exp),
                        ratio=(n_in / exp) if exp > 0 else None))
    tc = _all_rows(rdir, 'training_cells', 'KIND')
    if tc is not None:
        g = vecs.get('training_cells')
        for kind, label in (('positive', 'training positives'), ('negative', 'true negatives')):
            n_all = int((tc == kind).sum())
            if n_all:
                n_in = int((g['KIND'] == kind).sum()) if g is not None and len(g) and 'KIND' in g else 0
                add(label, n_in, n_all)
    for name, t in tabs.items():
        if name.startswith('samples_'):
            add(f'{name[8:].replace("_", " ")} samples', len(t['inside']), t['total'])
    return out


def _all_rows(rdir, name, col):
    import pyogrio
    f = Path(rdir) / 'outputs' / 'vectors' / f'{name}.shp'
    if not f.exists():
        return None
    try:
        df = pyogrio.read_dataframe(f, columns=[col], read_geometry=False)
        return df[col].astype(str).str.lower().values
    except Exception:  # noqa: BLE001
        return None


def _hotspots(a, dom, m, G, unc, pts):
    """Connected patches of regional top-10% ground inside the polygon (8-connected), ranked by area x mean percentile;
    when there is none, the local top 5% (relative highs, said so)."""
    import geopandas as gpd
    import shapely
    from rasterio.features import shapes
    from scipy import ndimage
    ok = np.isfinite(a) & dom
    cls = _share_classes(a, ok)
    sel = m & ok & (cls <= 3)
    relative = False
    if not sel.any():
        loc = m & ok
        if not loc.any():
            return [], None
        thr = np.quantile(a[loc], .95)
        sel = loc & (a >= thr); relative = True
    lab, n = ndimage.label(sel, structure=np.ones((3, 3)))
    if not n:
        return [], None
    pct = np.zeros(a.shape); pct[ok] = _pctile(a, ok, ok)
    upct = None
    if unc is not None:
        uok = np.isfinite(unc); upct = np.full(a.shape, np.nan); upct[uok] = _pctile(unc, uok, uok)
    rows = []
    idx = ndimage.find_objects(lab)
    for k in range(1, n + 1):
        sl = idx[k - 1]
        mk = lab[sl] == k
        cells = int(mk.sum())
        rr, cc = np.nonzero(mk); rr = rr + sl[0].start; cc = cc + sl[1].start
        vals = pct[rr, cc]
        j = int(np.argmax(a[rr, cc]))
        x = G.x0 + (cc + .5) * G.cell; y = G.y1 - (rr + .5) * G.cell
        rows.append(dict(cells=cells, area_ha=cells * G.cell ** 2 / 1e4, pct_mean=float(vals.mean()), pct_max=float(vals.max()),
                         peak_x=float(x[j]), peak_y=float(y[j]), cent_x=float(x.mean()), cent_y=float(y.mean()),
                         unc_pct=(float(np.nanmean(upct[rr, cc])) if upct is not None else None),
                         top1=bool((cls[rr, cc] == 1).any()), label=k, relative=relative))
    rows.sort(key=lambda r: -(r['area_ha'] * r['pct_mean']))
    rows = rows[:12]
    keep = {r['label']: i + 1 for i, r in enumerate(rows)}
    polys = []
    sub = np.where(np.isin(lab, list(keep)), lab, 0).astype('int32')
    for gj, v in shapes(sub, mask=sub > 0, transform=G.transform):
        polys.append((keep[int(v)], shapely.geometry.shape(gj)))
    # distance from each hotspot peak to the nearest training positive or sample (inside or outside the local area)
    tree = None
    if pts is not None and len(pts):
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
    for i, r in enumerate(rows, 1):
        r['id'] = f'H{i}'
        r['dist_data_m'] = float(tree.query([r['peak_x'], r['peak_y']])[0]) if tree is not None else None
    recs = []
    for i, r in enumerate(rows, 1):
        gm = shapely.union_all([p for j, p in polys if j == i])
        recs.append(dict(HOT_ID=r['id'], AREA_HA=round(r['area_ha'], 2), PCT_MEAN=round(r['pct_mean'], 4),
                         PCT_MAX=round(r['pct_max'], 4), PEAK_X=round(r['peak_x'], 1), PEAK_Y=round(r['peak_y'], 1),
                         UNC_PCT=None if r['unc_pct'] is None else round(r['unc_pct'], 3), TOP1=int(r['top1']),
                         DIST_DATA=None if r['dist_data_m'] is None else round(r['dist_data_m'], 1),
                         RELATIVE=int(relative), geometry=gm))
    gdf = gpd.GeoDataFrame(recs, geometry='geometry', crs=G.epsg) if recs else None
    for r in rows:
        r.pop('label', None)
    return rows, gdf


def _data_points(rdir, tabs):
    """Regional training positives and samples (x, y): what the predictions near a hotspot rest on."""
    import pyogrio
    xy = []
    f = Path(rdir) / 'outputs' / 'vectors' / 'training_cells.shp'
    if f.exists():
        try:
            g = pyogrio.read_dataframe(f, columns=['KIND'])
            g = g[g['KIND'].astype(str).str.lower() == 'positive']
            c = g.geometry.centroid
            xy.append(np.column_stack([c.x.values, c.y.values]))
        except Exception:  # noqa: BLE001
            pass
    for name in sorted((Path(rdir) / 'outputs' / 'tables').glob('samples_*.csv')):
        try:
            with open(name, newline='', encoding='utf-8') as fh:
                rows = list(csv.DictReader(fh))
            a = np.array([[_float(r.get('X')), _float(r.get('Y'))] for r in rows])
            if len(a):
                xy.append(a[np.isfinite(a).all(1)])
        except Exception:  # noqa: BLE001
            continue
    return np.vstack(xy) if xy else None


def _contrast(idx, rdir, G, m, dom, mode):
    """z-score of the local mean of each input layer (inputs of the prospectivity model, or the tracing's
    geomorphology) against the regional mean and SD."""
    import rasterio
    from .engine.stack import feature_doc
    doc = feature_doc('hardrock' if mode == 'hardrock' else 'alluvial')
    R = Path(rdir) / 'outputs' / 'rasters'
    f = R / 'input_stack.tif' if (R / 'input_stack.tif').exists() else R / 'geomorphology.tif'
    if not f.exists():
        return []
    rows = []
    with rasterio.open(f) as s:
        if (s.height, s.width) != (G.H, G.W):
            return []
        nd = s.nodata
        for i, name in enumerate(s.descriptions, 1):
            a = s.read(i).astype(float)
            if nd is not None:
                a[a == nd] = np.nan
            ok = np.isfinite(a) & dom
            loc = ok & m
            if loc.sum() < 1 or ok.sum() < 3:
                continue
            sd = float(np.std(a[ok]))
            if not sd > 0:
                continue
            z = (float(a[loc].mean()) - float(a[ok].mean())) / sd
            d = doc.get(name)
            rows.append(dict(name=name, label=(d[1] if d else name.replace('_', ' ')), local=float(a[loc].mean()),
                             regional=float(a[ok].mean()), sd=sd, z=z))
    rows.sort(key=lambda r: -abs(r['z']))
    return rows


def _local_xai(tabs, vecs):
    """Local SHAP drivers: mean SHAP of the explained cells inside (or the nearest ones) against all explained cells."""
    out = dict()
    for key, task in (('xai_shap_values', 'prospectivity'), ('xai_grade_shap_values', 'grade')):
        t = tabs.get(key)
        if not t:
            continue
        cols = t['columns']
        if 'base' not in cols:
            continue
        players = cols[cols.index('base') + 1:]
        rows = t['inside']; where = f'the {len(rows)} explained cell{"s" if len(rows) != 1 else ""} inside the area'
        if not rows and t['nearest']:
            rows = [r for _, r in t['nearest']]
            where = (f'the {len(rows)} nearest explained cell{"s" if len(rows) != 1 else ""} (none is inside; they lie up to '
                     f'{t["nearest"][-1][0]:,.0f} m outside)')
        if not rows:
            continue
        loc = {p: float(np.nanmean([_float(r.get(p)) for r in rows])) for p in players}
        out[task] = dict(where=where, n=len(rows), total=t['total'], players=sorted(
            [dict(player=p, local=v) for p, v in loc.items() if np.isfinite(v)], key=lambda d: -abs(d['local']))[:10])
    tg = tabs.get('priority_targets')
    if tg and tg['inside']:
        drv = {}
        for r in tg['inside']:
            for k in ('DRIVER1', 'DRIVER2', 'DRIVER3'):
                if r.get(k):
                    drv[r[k]] = drv.get(r[k], 0) + 1
        out['target_drivers'] = sorted(drv.items(), key=lambda kv: -kv[1])[:6]
    return out


def _items(vecs, tabs, mode):
    """The named features inside the local area: targets, zones, sites, hotspots of the run itself."""
    out = {}

    def rows(name, cols, sort=None):
        g = vecs.get(name)
        if g is None or not len(g):
            return None
        c = [x for x in cols if x in g.columns]
        df = g[c].copy()
        if sort and sort in df.columns:
            df = df.sort_values(sort)
        return dict(columns=c, rows=df.head(25).astype(object).where(df.head(25).notna(), None).values.tolist(), n=int(len(g)))
    for name, cols, s in (('priority_targets', ['TGT_ID', 'RANK', 'AREA_HA', 'LOC_HA', 'LOC_PCT', 'MEAN_P', 'MAX_P', 'UNC',
                                                 'TESTED', 'DRIVER1', 'CENT_X', 'CENT_Y'], 'RANK'),
                          ('agg_zones', ['RANK', 'CLS_NAME', 'AREA_HA', 'LOC_HA', 'LOC_PCT', 'CONF_MEAN', 'PROB_MEAN', 'OCC',
                                         'HALO_PCT', 'LITH', 'X', 'Y'], 'RANK'),
                          ('source_zones', ['ZONE', 'AREA_HA', 'LOC_HA', 'LOC_PCT', 'MEAN_L', 'MAX_P', 'PRIOR', 'LAYER', 'KNOWN'], None),
                          ('followup_sites', ['SITE', 'ZONE', 'KIND', 'SHARE', 'WHY'], None),
                          ('hybrid_subzones', ['SUBZONE', 'ROLE', 'KIND', 'AREA_HA', 'LOC_HA', 'SCORE_MEAN', 'HIGH_PCT', 'SAMPLES'], None),
                          ('agg_haloes', ['RANK', 'AREA_HA', 'LOC_HA', 'CONF_MEAN', 'JUNC_PCT', 'OCC', 'LITH'], 'RANK'),
                          ('contact_influence_zone', ['ZONE', 'LOC_HA'], None)):
        r = rows(name, cols, s)
        if r:
            out[name] = r
    near = {}
    for name in ('priority_targets', 'agg_zones', 'followup_sites', 'source_zones'):
        t = tabs.get(name)
        if t and not t['inside'] and t['nearest']:
            near[name] = [dict(distance_m=d, row=r) for d, r in t['nearest']]
    if near:
        out['nearest'] = near
    return out


# ============================================================================================ interpretation
def interpret(sec):
    """Plain-language reading of the local results of one run (bullets), honest about what clipping can and cannot say."""
    L = {s['key']: s for s in sec['layers']}
    a = sec['area']; b = []
    b.append(f'The local area covers {a["polygon_km2"]:,.2f} km2 ({a["cells"]:,} cells of {a["cell_m"]:g} m); '
             f'{a["modelled_local_km2"]:,.2f} km2 of it is modelled ground, {100 * a["share_of_region"]:.2f}% of the '
             f'regional {a["regional_km2"]:,.1f} km2.')
    main = L.get(sec['main'])
    if main:
        b.append(f'<b>{main["title"]}</b>: ' + verdict(main))
    for k in ('prospect_class', 'hybrid_class', 'agg_class', 'conformal_set'):
        if k in L and L[k].get('best'):
            b.append(f'<b>{L[k]["title"]}</b>: ' + verdict(L[k]))
    if sec['mode'] == 'sourcetrap':
        for k in ('agg_probability', 'source_likelihood', 'source_probability', 'placer_potential'):
            if k in L and k != sec['main']:
                b.append(f'<b>{L[k]["title"]}</b>: ' + verdict(L[k]))
    else:
        for k in ('wofe_posterior', 'grade_pred'):
            if k in L:
                b.append(f'<b>{L[k]["title"]}</b>: ' + verdict(L[k]))
    unc = L.get(sec['unc'])
    if unc:
        b.append('<b>Uncertainty</b>: ' + verdict(unc))
    for k in ('novelty', 'extrapolation'):
        if k in L:
            s = L[k]
            b.append(f'<b>{s["title"]}</b>: {100 * s["top10_local"]:.1f}% of the local ground is among the regional 10% '
                     f'least like the training data (regional share 10%); the local ground sits on average at the '
                     f'{_ord(100 * s["pct_mean"])} percentile.' + (' The model extrapolates here: weigh its predictions '
                     'with field checks.' if s['top10_local'] > .3 else ''))
    hot = sec['hotspots']
    if hot:
        h = hot[0]
        if h.get('relative'):
            b.append(f'No local cell reaches the regional top 10% of {main["title"].lower() if main else "the main layer"}; the '
                     f'strongest local ground (local top 5%, a relative high only) is {h["id"]}, {h["area_ha"]:.1f} ha around '
                     f'E {h["peak_x"]:,.0f}, N {h["peak_y"]:,.0f}.')
        else:
            b.append(f'{len(hot)} hotspot{"s" if len(hot) > 1 else ""} of regional top-10% ground inside the local area; the '
                     f'strongest, {h["id"]}, covers {h["area_ha"]:.1f} ha around E {h["peak_x"]:,.0f}, N {h["peak_y"]:,.0f} '
                     f'(mean regional percentile {100 * h["pct_mean"]:.1f}' + (', reaching the top 1%' if h['top1'] else '') +
                     (f'; uncertainty at the {_ord(100 * h["unc_pct"])} percentile' if h.get('unc_pct') is not None else '') +
                     (f'; nearest training positive or sample {h["dist_data_m"]:,.0f} m away' if h.get('dist_data_m') is not None
                      else '') + ').')
    for s in sec['support']:
        if s['inside'] == 0 and s['expected'] < 1:
            b.append(f'No {s["what"]} inside (at the regional density an area this size would hold {s["expected"]:.1f}, so none '
                     f'is expected): the local predictions carry the relations learned in the rest of the region.')
        elif s['inside'] == 0:
            b.append(f'No {s["what"]} inside (the regional density would put {s["expected"]:.1f} here): the local predictions '
                     f'carry the relations learned elsewhere in the region to this ground; that is what the regional model is '
                     f'for, but they rest on no local {s["what"]} and need field checks.')
        else:
            b.append(f'{s["inside"]} of the {s["regional"]} {s["what"]} lie inside (the regional density would put '
                     f'{s["expected"]:.1f} here' + (f': {s["ratio"]:.1f} times as many' if s['ratio'] and s['ratio'] >= 1.25 else
                                                    f': {s["ratio"]:.2f} times as many' if s['ratio'] else '') + ').')
    it = sec['items']
    for name, noun in (('priority_targets', 'priority target'), ('agg_zones', 'concordant zone'), ('source_zones', 'source zone'),
                       ('followup_sites', 'proposed follow-up site')):
        if name in it:
            n = it[name]['n']
            b.append(f'{n} {noun}{"s" if n != 1 else ""} of the regional run fall{"s" if n == 1 else ""} (wholly or partly) '
                     f'inside: see the table.')
        elif name in (it.get('nearest') or {}):
            d = it['nearest'][name][0]
            ident = next((d['row'].get(k) for k in ('TGT_ID', 'RANK', 'ZONE', 'SITE') if d['row'].get(k)), '')
            b.append(f'No {noun} of the regional run lies inside; the nearest ({ident}) is {d["distance_m"]:,.0f} m from the '
                     f'local boundary.')
    c = [r for r in sec['contrast'] if abs(r['z']) >= .5][:5]
    if c:
        b.append('Compared with the region the local ground has ' + '; '.join(
            f'{"higher" if r["z"] > 0 else "lower"} {r["label"][0].lower() + r["label"][1:]} (z {r["z"]:+.2f})' for r in c) + '.')
    x = sec['xai']
    for task, nm in (('prospectivity', 'prospectivity'), ('grade', 'grade')):
        if task in x and x[task]['players']:
            top = x[task]['players'][:3]
            b.append(f'Model drivers ({nm}, SHAP of {x[task]["where"]}): ' + ', '.join(f'{p["player"]} ({p["local"]:+.3f})' for p in top) +
                     ' (positive raises the local prediction, negative lowers it).')
    if 'target_drivers' in x:
        b.append('The targets inside are driven mostly by ' + ', '.join(f'{k} ({v})' for k, v in x['target_drivers'][:3]) + '.')
    if sec['parts']:
        best = max(sec['parts'], key=lambda p: p['pct_mean'])
        b.append(f'Of the {len(sec["parts"])} parts of the local polygon, {best["name"]} ranks highest (mean regional percentile '
                 f'{100 * best["pct_mean"]:.0f}, {100 * best["top10"]:.1f}% in the regional top 10%).')
    return b


# ============================================================================================ figures
def _T(G, W):
    r0, r1, c0, c1 = W
    return SimpleNamespace(grid=SimpleNamespace(x0=G.x0 + c0 * G.cell, y1=G.y1 - r0 * G.cell, epsg=G.epsg),
                           W=c1 - c0, H=r1 - r0, cell=G.cell)


def _figures(src, G, m, W, geom, layers, arrays, main, unc, hot, vecs, contrast, xai, parts, M, tag, cb):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from .sourcetrap.hybrid_out import decorate
    from .sourcetrap.mapstyle import class_map
    r0, r1, c0, c1 = W
    T = _T(G, W)
    ext = [T.grid.x0, T.grid.x0 + T.W * T.cell, T.grid.y1 - T.H * T.cell, T.grid.y1]
    mw = m[r0:r1, c0:c1]
    figs = []

    def save(fig, name, caption):
        fig.savefig(M / name, dpi=150, bbox_inches='tight'); plt.close(fig); figs.append(dict(file=name, caption=caption))

    def overlay_fn(full_cls, cols):
        def ov(ax):
            out = np.where(mw, np.nan, full_cls)
            n = len(cols)
            ax.imshow(np.ma.masked_invalid(out), extent=ext, cmap=ListedColormap(cols), norm=BoundaryNorm(np.arange(.5, n + 1), n),
                      interpolation='nearest', alpha=.32, zorder=0.5)
            return _draw_vectors(ax, geom, vecs, hot, src['mode'])
        return ov

    shown = [s for s in layers if s['group'] not in ('Input layers',)]
    order = {'class': 0, 'score': 1, 'uncertainty': 2, 'support': 3, 'context': 4}
    shown.sort(key=lambda s: (0 if s['key'] == main else 1, order.get(s['role'], 5)))
    for i, s in enumerate(shown):
        a = arrays[s['key']][r0:r1, c0:c1]
        if s['kind'] == 'class':
            names, _ = CLASS_SPECS.get(s['key'], ({}, ()))
            vals = [c['value'] for c in s['classes']]
            leg = {}
            for e in (s.get('legend') or []):
                leg[e['label']] = e['color']
            # order the classes best first, as the regional maps do
            best_first = sorted(vals, reverse=s['key'] not in ('contact_zone', 'terrain_domain'))
            labels = [names.get(v, str(v)) for v in best_first]
            cols = [leg.get(l) or next((e['color'] for e in (s.get('legend') or []) if e['label'].startswith(l.split(' (')[0])), None)
                    or plt.cm.tab10(j % 10) for j, l in enumerate(labels)]
            cols = [c if isinstance(c, str) else matplotlib.colors.to_hex(c) for c in cols]
            code = np.full(a.shape, np.nan)
            for j, v in enumerate(best_first, 1):
                code[a == v] = j
            fig = class_map(T, np.where(mw, code, np.nan), None, cols, labels,
                            f'{s["title"]}: local area ({src["label"]})\n{src["project"]}, run {src["rid"]}; regional classes, '
                            f'surrounding ground faded', overlay=overlay_fn(code, cols),
                            legend_title='Class (area inside the local polygon)')
            save(fig, f'{tag}_local_{s["key"]}.png', f'{s["title"]} inside the local area (regional classes); faded: the ground around it.')
        else:
            ok = np.isfinite(arrays[s['key']])
            full = _share_classes(arrays[s['key']], ok)[r0:r1, c0:c1]
            cols = {'uncertainty': PURPLE, 'support': GREEN, 'context': COOL}.get(s['role'], HOT)
            pre = {'uncertainty': 'most uncertain ', 'support': 'best resolved '}.get(s['role'], '')
            names = [f'Regional {pre}top 1%', f'Regional {pre}1-5%', f'Regional {pre}5-10%', f'Regional {pre}10-25%', 'Rest (75%)']
            fig = class_map(T, np.where(mw, full, np.nan), np.where(mw, a, np.nan), cols, names,
                            f'{s["title"]}: local area ({src["label"]})\n{src["project"]}, run {src["rid"]}; classes are '
                            f'shares of the regional ground, surrounding ground faded', overlay=overlay_fn(full, cols),
                            legend_title='Regional class: local range (local area)', fmt=lambda x, d: _fmtv(x, d))
            save(fig, f'{tag}_local_{s["key"]}.png',
                 f'{s["title"]} inside the local area, classed by share of the regional ground ({verdict(s)})')
        cb((i + 1) / (len(shown) + 6))
    # locator: the local area in the regional map
    if main:
        Tf = SimpleNamespace(grid=SimpleNamespace(x0=G.x0, y1=G.y1, epsg=G.epsg), W=G.W, H=G.H, cell=G.cell)
        ok = np.isfinite(arrays[main])
        full = _share_classes(arrays[main], ok)
        ms = next(s for s in layers if s['key'] == main)

        def ov(ax):
            _outline(ax, geom, 'k', 1.8)
            x0, x1, y0, y1 = ext
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color='#1f78b4', lw=1, ls='--')
            return [Line2D([], [], color='k', lw=1.8, label='Local area'), Line2D([], [], color='#1f78b4', lw=1, ls='--',
                                                                                   label='Extent of the local maps')]
        fig = class_map(Tf, full, arrays[main], HOT, ['Top 1%', '1-5%', '5-10%', '10-25%', 'Rest (75%)'],
                        f'Where the local area sits in the regional map: {ms["title"]}\n{src["project"]}, run {src["rid"]} '
                        f'({src["label"]})', overlay=ov, legend_title='Share of the regional ground', fmt=lambda x, d: _fmtv(x, d))
        save(fig, f'{tag}_local_locator.png', f'The local area (black outline) in the regional {ms["title"].lower()} map.')
    cb((len(shown) + 2) / (len(shown) + 6))
    # position diagram: where the local ground sits in each regional distribution
    cont = [s for s in layers if s['kind'] == 'continuous' and s['role'] in ('score', 'uncertainty', 'support')]
    if cont:
        fig, ax = plt.subplots(figsize=(9, .42 * len(cont) + 1.6))
        y = np.arange(len(cont))[::-1]
        for yy, s in zip(y, cont):
            col = {'uncertainty': '#6a51a3', 'support': '#238b45'}.get(s['role'], '#b30000')
            ax.plot([s['pct_p10'], s['pct_p90']], [yy, yy], color=col, lw=3, alpha=.35, solid_capstyle='round')
            ax.plot(s['pct_median'], yy, 'o', color=col, ms=6)
            ax.plot(s['pct_mean'], yy, '|', color='k', ms=12)
        ax.axvline(.5, color='#999', ls='--', lw=.8); ax.axvline(.9, color='#e34a33', ls=':', lw=.8)
        ax.set_yticks(y); ax.set_yticklabels([s['title'][:58] for s in cont], fontsize=7)
        ax.set_xlim(0, 1); ax.set_xlabel('Regional percentile of the local ground (0 = regional minimum, 1 = maximum)', fontsize=8)
        ax.set_title(f'Where the local ground sits in each regional distribution ({src["label"]})\nbar: local 10th-90th '
                     f'percentile, dot: median, tick: mean; dashed: regional median, dotted: regional top 10%', fontsize=8.5, loc='left')
        ax.grid(axis='x', alpha=.2)
        save(fig, f'{tag}_local_position.png', 'Where the local ground sits in the regional distribution of each result layer.')
    # class shares: local against regional
    cl = [s for s in layers if s['kind'] == 'class' and len(s['classes']) > 1]
    if cl:
        fig, axes = plt.subplots(1, len(cl), figsize=(min(4.2 * len(cl), 16), 3.6), squeeze=False)
        for ax, s in zip(axes[0], cl):
            lab = [c['label'][:22] for c in s['classes']]
            x = np.arange(len(lab))
            ax.bar(x - .2, [100 * c['regional'] for c in s['classes']], .4, color='#bdbdbd', label='Region')
            ax.bar(x + .2, [100 * c['local'] for c in s['classes']], .4, color='#b30000', label='Local area')
            ax.set_xticks(x); ax.set_xticklabels(lab, rotation=35, ha='right', fontsize=6.5)
            ax.set_ylabel('% of the ground', fontsize=7.5); ax.set_title(s['title'][:48], fontsize=8, loc='left')
            ax.spines[['top', 'right']].set_visible(False)
        axes[0][0].legend(fontsize=7, frameon=False)
        fig.suptitle(f'Class shares: local area against the region ({src["label"]})', fontsize=9, x=.01, ha='left')
        fig.tight_layout()
        save(fig, f'{tag}_local_class_shares.png', 'Share of each class in the local area against the region.')
    # distribution of the main layer
    if main:
        a = arrays[main]; ok = np.isfinite(a)
        fig, ax = plt.subplots(figsize=(8, 3.4))
        bins = np.linspace(np.nanmin(a[ok]), np.nanmax(a[ok]), 41) if np.nanmax(a[ok]) > np.nanmin(a[ok]) else 10
        ax.hist(a[ok], bins=bins, density=True, color='#bdbdbd', label='Region')
        ax.hist(a[ok & m], bins=bins, density=True, histtype='step', lw=2, color='#b30000', label='Local area')
        q = np.quantile(a[ok], .9)
        ax.axvline(q, color='#e34a33', ls=':', lw=1, label='Regional top-10% limit')
        ms = next(s for s in layers if s['key'] == main)
        ax.set_xlabel(f'{ms["title"]} ({ms["unit"]})' if ms.get('unit') else ms['title'], fontsize=8)
        ax.set_ylabel('Density', fontsize=8); ax.legend(fontsize=7, frameon=False)
        ax.set_title(f'{ms["title"]}: distribution in the local area against the region', fontsize=8.5, loc='left')
        ax.spines[['top', 'right']].set_visible(False)
        save(fig, f'{tag}_local_distribution.png', f'Distribution of {ms["title"].lower()} in the local area against the region.')
    # input contrast
    if contrast:
        top = contrast[:14]
        fig, ax = plt.subplots(figsize=(8.5, .36 * len(top) + 1.4))
        y = np.arange(len(top))[::-1]
        ax.barh(y, [r['z'] for r in top], color=['#b30000' if r['z'] > 0 else '#2171b5' for r in top])
        ax.set_yticks(y); ax.set_yticklabels([f'{r["name"]}' for r in top], fontsize=7)
        ax.axvline(0, color='k', lw=.8)
        ax.set_xlabel('Local mean minus regional mean, in regional standard deviations (z)', fontsize=8)
        ax.set_title(f'How the local ground differs from the region in the input evidence ({src["label"]})', fontsize=8.5, loc='left')
        ax.spines[['top', 'right']].set_visible(False)
        save(fig, f'{tag}_local_inputs.png', 'Input evidence: the local mean against the regional mean (z-score).')
        # the most distinctive inputs as maps (continuous, regional limits)
        import rasterio
        R = Path(src['rdir']) / 'outputs' / 'rasters'
        f = R / 'input_stack.tif' if (R / 'input_stack.tif').exists() else R / 'geomorphology.tif'
        with rasterio.open(f) as s:
            names = list(s.descriptions); nd = s.nodata
            for r in contrast[:4]:
                a = s.read(names.index(r['name']) + 1, window=((r0, r1), (c0, c1))).astype(float)
                if nd is not None:
                    a[a == nd] = np.nan
                full = s.read(names.index(r['name']) + 1).astype(float)
                if nd is not None:
                    full[full == nd] = np.nan
                lo, hi = np.nanpercentile(full, [2, 98])
                fig, ax = plt.subplots(figsize=(10.5, max(4.5, 8.2 * T.H / max(T.W, 1) + .6)))
                ax.imshow(np.ma.masked_invalid(np.where(mw, a, np.nan)), extent=ext, cmap='viridis', vmin=lo, vmax=hi,
                          interpolation='nearest')
                im = ax.imshow(np.ma.masked_invalid(np.where(mw, np.nan, a)), extent=ext, cmap='viridis', vmin=lo, vmax=hi,
                               interpolation='nearest', alpha=.32)
                hd = _draw_vectors(ax, geom, vecs, hot, src['mode'])
                decorate(ax, T)
                cbar = fig.colorbar(im, ax=ax, fraction=.035, pad=.02); cbar.set_alpha(1); cbar.ax.tick_params(labelsize=7)
                cbar.set_label(f'{r["name"]} (colour limits: regional 2nd-98th percentile)', fontsize=7)
                ax.legend(handles=hd, loc='upper left', bbox_to_anchor=(1.12, 1), fontsize=7.5, frameon=False)
                ax.set_title(f'Input evidence: {r["label"]}\nlocal mean {_num(r["local"])} against regional {_num(r["regional"])} '
                             f'(z {r["z"]:+.2f}); {src["label"]}', fontsize=9, loc='left')
                save(fig, f'{tag}_local_input_{r["name"]}.png', f'{r["label"]} in the local area (z {r["z"]:+.2f} against the region).')
    cb((len(shown) + 4) / (len(shown) + 6))
    # local drivers
    for task in ('prospectivity', 'grade'):
        if task in xai and xai[task]['players']:
            P = xai[task]['players'][:10]
            fig, ax = plt.subplots(figsize=(8.5, .38 * len(P) + 1.4))
            y = np.arange(len(P))[::-1]
            ax.barh(y, [p['local'] for p in P], color=['#b30000' if p['local'] > 0 else '#2171b5' for p in P])
            ax.set_yticks(y); ax.set_yticklabels([p['player'][:40] for p in P], fontsize=7); ax.axvline(0, color='k', lw=.8)
            ax.set_xlabel('Mean SHAP value (contribution to the prediction)', fontsize=8)
            ax.set_title(f'Local drivers of the {task} model: SHAP of {xai[task]["where"]}',
                         fontsize=8.5, loc='left')
            ax.spines[['top', 'right']].set_visible(False)
            save(fig, f'{tag}_local_drivers_{task}.png', f'Local drivers of the {task} model: SHAP of {xai[task]["where"]}.')
    if parts:
        fig, ax = plt.subplots(figsize=(8, .45 * len(parts) + 1.4))
        y = np.arange(len(parts))[::-1]
        ax.barh(y, [100 * p['pct_mean'] for p in parts], color='#e34a33')
        ax.set_yticks(y); ax.set_yticklabels([p['name'][:30] for p in parts], fontsize=7.5)
        ax.axvline(50, color='#999', ls='--', lw=.8); ax.set_xlim(0, 100)
        ax.set_xlabel('Mean regional percentile of the main result layer', fontsize=8)
        ax.set_title('Parts of the local polygon', fontsize=8.5, loc='left'); ax.spines[['top', 'right']].set_visible(False)
        save(fig, f'{tag}_local_parts.png', 'Mean regional percentile of the main result layer in each part of the local polygon.')
    cb(1.0)
    return figs


def _fmtv(x, d=2):
    a = abs(x)
    if a >= 1000:
        return f'{x:,.0f}'
    if a >= 10:
        return f'{x:.{max(d - 1, 0)}f}'
    return f'{x:.{d + 1}g}'


def _outline(ax, geom, color, lw):
    for poly in getattr(geom, 'geoms', [geom]):
        if poly.geom_type == 'Polygon':
            x, y = poly.exterior.xy; ax.plot(x, y, color=color, lw=lw, zorder=6)
            for r in poly.interiors:
                x, y = r.xy; ax.plot(x, y, color=color, lw=lw * .7, zorder=6)
        elif hasattr(poly, 'geoms'):
            _outline(ax, poly, color, lw)


def _draw_vectors(ax, geom, vecs, hot, mode):
    """The local polygon, the run's targets / zones, hotspots and data points; returns legend handles."""
    from matplotlib.lines import Line2D
    hd = []
    _outline(ax, geom, 'k', 1.8); hd.append(Line2D([], [], color='k', lw=1.8, label='Local area'))
    for name, col, lab in (('priority_targets', '#000000', 'Priority target'), ('agg_zones', '#7f0000', 'Concordant zone'),
                           ('source_zones', '#000000', 'Source zone')):
        g = vecs.get(name)
        if g is not None and len(g):
            g.boundary.plot(ax=ax, color=col, lw=.9, zorder=7)
            idc = next((c for c in ('TGT_ID', 'RANK', 'ZONE') if c in g.columns), None)
            if idc:
                for _, r in g.head(20).iterrows():
                    p = r.geometry.representative_point()
                    ax.annotate(str(r[idc]), (p.x, p.y), fontsize=6, ha='center', fontweight='bold', zorder=8)
            hd.append(Line2D([], [], color=col, lw=.9, label=lab))
    if hot:
        for h in hot[:8]:
            ax.plot(h['peak_x'], h['peak_y'], marker='*', ms=9, color='#ffd700', mec='k', mew=.6, zorder=9)
            ax.annotate(h['id'], (h['peak_x'], h['peak_y']), xytext=(4, 4), textcoords='offset points', fontsize=6.5,
                        fontweight='bold', zorder=9)
        hd.append(Line2D([], [], marker='*', ls='', ms=9, color='#ffd700', mec='k', label='Local hotspot peak'))
    tc = vecs.get('training_cells')
    if tc is not None and len(tc) and 'KIND' in tc.columns:
        pos = tc[tc['KIND'].astype(str).str.lower() == 'positive']
        if len(pos):
            c = pos.geometry.centroid
            ax.scatter(c.x, c.y, s=14, c='white', edgecolors='k', lw=.6, zorder=8)
            hd.append(Line2D([], [], marker='o', ls='', mfc='white', mec='k', label=f'Training positive ({len(pos)})'))
    marks = iter([('o', 9), ('^', 12), ('s', 9), ('D', 9), ('v', 12)])
    for name, g in vecs.items():
        if name.startswith('samples_') and len(g):
            mk, sz = next(marks, ('o', 9))
            ax.scatter(g.geometry.x, g.geometry.y, s=sz, c='k', marker=mk, lw=0, zorder=8)
            hd.append(Line2D([], [], marker=mk, ls='', color='k', ms=3.5, label=f'{name[8:].replace("_", " ")} sample ({len(g)})'))
    return hd


# ============================================================================================ the whole job
def run(job, out, log=print, progress=lambda s, f: None):
    import geopandas as gpd
    out = Path(out)
    t0 = time.time()
    srcs = job['sources']
    G0 = _ref_grid(srcs[0]['rdir'])
    progress('Reading the local polygon', .02)
    geom, parts, info = read_aoi(job['aoi_path'], G0, log)
    log(f'Local polygon "{job["name"]}": {geom.area / 1e6:,.3f} km2, {len(parts)} part(s); CRS {info["declared"]}'
        + (f', realigned from {info["used"]}' if info['status'] == 'realigned' else '') + '.')
    (out / 'web').mkdir(parents=True, exist_ok=True)
    aoi = gpd.GeoDataFrame([dict(NAME=p['name'], AREA_HA=round(p['geometry'].area / 1e4, 3)) for p in parts],
                           geometry=[p['geometry'] for p in parts], crs=G0.epsg)
    (out / 'vectors').mkdir(parents=True, exist_ok=True)
    aoi.to_file(out / 'vectors' / 'local_area.shp')
    aoi.to_crs(4326).to_file(out / 'web' / 'aoi.geojson', driver='GeoJSON')
    sections = []
    for i, s in enumerate(srcs):
        G = _ref_grid(s['rdir'])
        g = geom
        if G.epsg != G0.epsg:
            g = gpd.GeoSeries([geom], crs=G0.epsg).to_crs(G.epsg).iloc[0]
        lo, hi = .05 + .85 * i / len(srcs), .05 + .85 * (i + 1) / len(srcs)
        progress(f'Localising: {s["label"]}', lo)
        try:
            sec = localise_source(s, g, parts, out, log,
                                  lambda f, lo=lo, hi=hi, s=s: progress(f'Localising: {s["label"]}', lo + (hi - lo) * f))
            sections.append(sec)
        except LocalError as e:
            log(f'{s["label"]}: {e}')
            sections.append(dict(label=s['label'], mode=s['mode'], rid=s['rid'], pid=s['pid'], project=s['project'], error=str(e)))
    ok = [s for s in sections if not s.get('error')]
    if not ok:
        raise LocalError('; '.join(s['error'] for s in sections))
    for s in ok:
        hg = out / 'vectors' / f'{s["tag"]}_local_hotspots.shp'
        if hg.exists():
            try:
                gpd.read_file(hg).to_crs(4326).to_file(out / 'web' / f'{s["tag"]}_hotspots.geojson', driver='GeoJSON')
            except Exception:  # noqa: BLE001
                pass
    combined = _combined(ok)
    summary = dict(name=job['name'], aoi=job['aoi_name'], created=time.strftime('%Y-%m-%d %H:%M:%S'),
                   crs=dict(declared=info['declared'], status=info['status'], used=info.get('used')),
                   polygon_km2=float(geom.area / 1e6), parts=[p['name'] for p in parts], sections=sections,
                   combined=combined, minutes=round((time.time() - t0) / 60, 2))
    write_json(out / 'tables' / 'local_summary.json', summary)
    _write_csvs(out, ok)
    progress('Writing the report', .93)
    try:
        from .report import write_docx, write_pdf
        B = report_blocks(summary, out)
        for fn, w in (('local_interpretation.docx', write_docx), ('local_interpretation.pdf', write_pdf)):
            try:
                (out / 'report').mkdir(exist_ok=True)
                w(B, out / 'report' / fn, 'Localisation')
            except Exception as e:  # noqa: BLE001
                log(f'Report {fn} failed: {type(e).__name__}: {e}')
    except Exception as e:  # noqa: BLE001
        log(f'Report failed: {type(e).__name__}: {e}')
    progress('Packing the bundle', .97)
    _bundle(out, job['name'])
    log(f'Localisation done in {summary["minutes"]} min.')
    return dict(polygon_km2=summary['polygon_km2'], parts=len(parts), crs=summary['crs'],
                headline=[dict(label=s['label'], text=(s['text'][1] if len(s['text']) > 1 else ''),
                               hotspots=len(s['hotspots'])) for s in ok],
                errors=[s['error'] for s in sections if s.get('error')], minutes=summary['minutes'])


def _combined(secs):
    """When both a hard-rock and a tracing run are localised: what they say together about the local ground."""
    if len(secs) < 2:
        return []
    out = []
    for s in secs:
        L = {x['key']: x for x in s['layers']}
        m = L.get(s['main'])
        if m and m['kind'] == 'continuous':
            out.append(f'{s["label"]}: mean regional percentile {100 * m["pct_mean"]:.0f}, {100 * m["top10_local"]:.1f}% in the '
                       f'regional top 10% ({m["title"].lower()}).')
    st = next((s for s in secs if s['mode'] == 'sourcetrap'), None)
    if st:
        L = {x['key']: x for x in st['layers']}
        ac = L.get('agg_class')
        if ac:
            c = {x['label']: x for x in ac['classes']}
            conc = sum(c[k]['local'] for k in ('Concordant high', 'Concordant medium-high') if k in c)
            hro = c.get('Hard-rock only', {}).get('local', 0); sto = c.get('Tracing only', {}).get('local', 0)
            out.append(f'Aggregator: {100 * conc:.1f}% of the local ground is concordant (both lines of evidence high), '
                       f'{100 * hro:.1f}% hard-rock only and {100 * sto:.1f}% tracing only. ' +
                       ('Where both agree, the case for follow-up is strongest.' if conc > 0 else
                        'No local ground is backed by both: the hard-rock map and the tracing point to different places, '
                        'or one of them sees nothing here.'))
    return out


def _write_csvs(out, secs):
    with open(out / 'tables' / 'local_layer_statistics.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['run', 'layer', 'title', 'role', 'local_mean', 'local_median', 'local_p90', 'regional_mean', 'regional_median',
                    'mean_regional_percentile', 'local_share_top10', 'enrichment_top10', 'best_class_local', 'best_class_regional'])
        for s in secs:
            for L in s['layers']:
                w.writerow([s['label'], L['key'], L['title'], L['role'], L['local_mean'], L['local_median'], L['local_p90'],
                            L['regional_mean'], L['regional_median'], L.get('pct_mean'), L.get('top10_local'),
                            L.get('top10_enrichment'), L.get('best_local'), L.get('best_regional')])
    with open(out / 'tables' / 'local_class_shares.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['run', 'layer', 'class', 'local_share', 'regional_share', 'enrichment'])
        for s in secs:
            for L in s['layers']:
                for c in (L.get('classes') or L.get('shares') or []):
                    w.writerow([s['label'], L['key'], c['label'], c['local'], c['regional'], c['enrichment']])
    with open(out / 'tables' / 'local_hotspots.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['run', 'id', 'area_ha', 'mean_regional_percentile', 'max_regional_percentile', 'peak_x', 'peak_y',
                    'centroid_x', 'centroid_y', 'uncertainty_percentile', 'nearest_data_m', 'reaches_top1', 'relative_only'])
        for s in secs:
            for h in s['hotspots']:
                w.writerow([s['label'], h['id'], h['area_ha'], h['pct_mean'], h['pct_max'], h['peak_x'], h['peak_y'],
                            h['cent_x'], h['cent_y'], h.get('unc_pct'), h.get('dist_data_m'), h['top1'], h.get('relative')])
    with open(out / 'tables' / 'local_input_contrast.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['run', 'input', 'description', 'local_mean', 'regional_mean', 'regional_sd', 'z'])
        for s in secs:
            for r in s['contrast']:
                w.writerow([s['label'], r['name'], r['label'], r['local'], r['regional'], r['sd'], r['z']])


def _bundle(out, name):
    import zipfile
    slug = re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')[:40] or 'local'
    z = out / f'local_{slug}.zip'
    for old in out.glob('local_*.zip'):
        old.unlink()
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix != '.zip' and 'upload' not in f.relative_to(out).parts and f.name not in ('local.json',):
                zf.write(f, f.relative_to(out).as_posix())
    return z.name


# ============================================================================================ report
def report_blocks(summary, out):
    S = summary
    secs = [s for s in S['sections'] if not s.get('error')]
    B = [('title', f'Local interpretation: {S["name"]}'),
         ('p', f'Written {_dt.datetime.now():%d %B %Y %H:%M}. Local polygon {S["aoi"]} ({S["polygon_km2"]:,.3f} km2'
               + (f', {len(S["parts"])} parts' if len(S['parts']) > 1 else '') + '), read in the regional results of: '
               + '; '.join(f'<b>{s["module"]}</b>, project {s["project"]}, run {s["rid"]}' for s in secs) + '.'),
         ('p', 'The regional models were trained on the wide area, where there are enough positives and samples to learn from; '
               'this report reads their results at the places the local polygon covers. Nothing is refitted: every local value '
               'is the regional prediction at that place, and the class limits are the regional ones, so a colour or a class '
               'means the same here as on the regional maps. Percentiles are of the regional ground (0.9 = higher than 90% of '
               'it). Enrichment is the local share of a class divided by its regional share: above 1 the local ground has '
               'more of it than the region at large.')]
    if S['crs']['status'] == 'realigned':
        B.append(('p', f'The polygon\'s CRS ({S["crs"]["declared"]}) did not put it on the regional grid; its coordinates fit '
                       f'{S["crs"]["used"]} and it was realigned. Check the .prj of the polygon.'))
    if S['combined']:
        B += [('h1', 'At a glance: all lines of evidence'), ('bullets', S['combined'])]
    for n, s in enumerate(secs, 1):
        B.append(('pagebreak',))
        B.append(('h1', f'{n}  {s["label"]}: {s["module"]}'))
        B.append(('bullets', s['text']))
        loc = next((f for f in s['figures'] if f['file'].endswith('_locator.png')), None)
        if loc:
            B.append(('img', out / 'maps' / loc['file'], loc['caption']))
        B.append(('h2', 'Result layers: local against regional'))
        rows = []
        for L in s['layers']:
            if L['kind'] == 'continuous':
                rows.append([L['title'], L['role'], _num(L['local_mean']), _num(L['regional_mean']), f'{100 * L["pct_mean"]:.0f}',
                             f'{100 * L["top10_local"]:.1f}%', _num(L['top10_enrichment'], 2)])
            elif L.get('best'):
                rows.append([L['title'], 'class', '-', '-', '-', f'{100 * L["best_local"]:.1f}% (best classes)',
                             _num(L.get('best_enrichment'), 2)])
        B.append(('table', ['Layer', 'Reads as', 'Local mean', 'Regional mean', 'Mean regional percentile', 'Local share top 10%',
                            'Enrichment'], rows))
        if s['hotspots']:
            B.append(('h2', 'Local hotspots'))
            B.append(('p', 'Connected patches of regional top-10% ground inside the local polygon, largest and strongest first '
                           '(peak = the cell with the highest value; uncertainty as a regional percentile: high = less certain).'
                      if not s['hotspots'][0].get('relative') else
                      'No local cell is in the regional top 10%: these are the local top 5% (relative highs only).'))
            B.append(('table', ['Hotspot', 'Area ha', 'Mean percentile', 'Max percentile', 'Peak E', 'Peak N', 'Uncertainty pct',
                                'Nearest data m', 'Top 1%'],
                      [[h['id'], f'{h["area_ha"]:.2f}', f'{100 * h["pct_mean"]:.1f}', f'{100 * h["pct_max"]:.1f}',
                        f'{h["peak_x"]:,.0f}', f'{h["peak_y"]:,.0f}',
                        '-' if h.get('unc_pct') is None else f'{100 * h["unc_pct"]:.0f}',
                        '-' if h.get('dist_data_m') is None else f'{h["dist_data_m"]:,.0f}', 'yes' if h['top1'] else '']
                       for h in s['hotspots']]))
        for name, it in s['items'].items():
            if name == 'nearest':
                continue
            B.append(('h2', {'priority_targets': 'Priority targets inside', 'agg_zones': 'Concordant zones inside',
                             'source_zones': 'Source zones inside', 'followup_sites': 'Follow-up sites inside',
                             'hybrid_subzones': 'Hybrid subzones inside', 'agg_haloes': 'Inferred haloes inside',
                             'contact_influence_zone': 'Contact influence zone inside'}.get(name, name)))
            B.append(('table', it['columns'], [[_cell(v) for v in r] for r in it['rows']]))
        if s['support']:
            B.append(('h2', 'Data support'))
            B.append(('table', ['Data', 'Inside', 'Regional', 'Expected from the regional density'],
                      [[x['what'], str(x['inside']), str(x['regional']), f'{x["expected"]:.1f}'] for x in s['support']]))
        if s['parts']:
            B.append(('h2', 'Parts of the local polygon'))
            B.append(('table', ['Part', 'km2', 'Mean regional percentile', 'Share in regional top 10%', 'Enrichment'],
                      [[p['name'], f'{p["km2"]:.3f}', f'{100 * p["pct_mean"]:.0f}', f'{100 * p["top10"]:.1f}%',
                        _num(p['enrichment'], 2)] for p in s['parts']]))
        B.append(('h2', 'Maps and diagrams'))
        for f in s['figures']:
            if not f['file'].endswith('_locator.png'):
                B.append(('img', out / 'maps' / f['file'], f['caption']))
        B.append(('h2', 'Clipped files'))
        B.append(('p', f'{len(s["rasters"])} rasters (all bands, outside the polygon = no-data), '
                       f'{sum(1 for v in s["vectors"].values() if v["n"])} vector layers and '
                       f'{sum(1 for v in s["tables"].values() if v["n"])} tables with rows inside, in rasters/, vectors/ '
                       f'(also local_{s["tag"]}.gpkg) and tables/, prefixed {s["tag"]}_.'))
    B += [('pagebreak',), ('h1', 'How to read this report and its limits'),
          ('bullets', ['Clipping does not make a local model: the predictions are the regional ones. A local polygon with few or '
                       'no training points or samples is predicted from relations learned elsewhere in the region, which is the '
                       'purpose of a regional model, but deserves field checks before money is spent.',
                       'Percentiles and enrichments compare the local ground with the regional ground; a high enrichment says the '
                       'local area holds more of the regionally strongest ground than an average area of its size.',
                       'Class layers keep their regional meaning (e.g. Very High = the regional Very High class).',
                       'Uncertainty layers read the other way round: a high percentile means less certain.',
                       'Hotspots are patches of regional top-10% ground inside the polygon; their peaks are where to look first.',
                       'The regional results are unchanged; this localisation can be deleted and redone with another polygon.'])]
    return B


def _cell(v):
    if v is None:
        return ''
    if isinstance(v, float):
        return _num(v)
    return str(v)[:60]
