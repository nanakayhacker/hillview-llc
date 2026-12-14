"""Assay values stored as text must not stop a run.

Regression: a hard-rock run failed with "ValueError: could not convert string to float: 'Au'" because the
geochemistry value column held a text entry (an element name left from a header row). Numeric entries are now read,
"<DL" entries are censored (half the detection limit), and the rest are skipped and reported."""
import numpy as np
import pytest

from alluvial_prospectivity.engine.stack import Grid, StackError, build_target
from alluvial_prospectivity.engine.values import parse_values


def test_parse_values_reads_numbers_censored_and_skips_text():
    v, c, info = parse_values(['Au', '0.012', '<0.005', '>10', '0,7', 'NS', 3, None, '', '1.2e-3', '12 ppb', '1,234.5'])
    assert np.allclose(v[[1, 2, 3, 4, 6, 9, 10, 11]], [0.012, 0.005, 10, 0.7, 3, 0.0012, 12, 1234.5])
    assert np.isnan(v[[0, 5, 7, 8]]).all()
    assert c.tolist() == [False, False, True] + [False] * 9
    assert info['text'] == 2 and set(info['examples']) == {'Au', 'NS'} and info['over'] == 1


def _geochem(tmp_path, values):
    import geopandas as gpd
    n = len(values)
    xs = 500000 + 50 + 100 * np.arange(n) % 1000
    ys = 800000 - 50 - 100 * (np.arange(n) // 10)
    g = gpd.GeoDataFrame(dict(Element=['Au'] * n, Au_ppb=values), geometry=gpd.points_from_xy(xs, ys), crs=32621)
    g.to_file(tmp_path / 'geochem.gpkg')
    return dict(id='g', role='target', slot='geochem', name='geochem', path='geochem.gpkg',
                settings=dict(value_attr='Au_ppb', cutoff=10.0, below_is_negative=True))


def test_text_entries_in_the_value_column_are_skipped_not_fatal(tmp_path):
    vals = ['Au'] + [str(x) for x in np.linspace(1, 40, 18)] + ['<0.5']       # what crashed the hard-rock run
    l = _geochem(tmp_path, vals)
    grid = Grid(500000.0, 800000.0, 10, 10, 100.0, 32621)
    prop = np.ones((10, 10), bool)
    pos, src, info, grade = build_target([l], grid, prop, tmp_path, 32621, 9999.0)
    t = info[0]
    assert t['not_numeric'] == 1 and t['not_numeric_examples'] == ['Au'] and t['censored'] == 1
    assert t['used'] == 19 and pos.sum() > 0


def test_a_column_without_numbers_gives_a_clear_message(tmp_path):
    l = _geochem(tmp_path, ['1', '2', '3'])
    l['settings']['value_attr'] = 'Element'
    l['settings']['value_type'] = 'numeric'            # forced numeric: auto would read the labels (see test_target_types)
    grid = Grid(500000.0, 800000.0, 10, 10, 100.0, 32621)
    with pytest.raises(StackError, match=r'"Element" holds no numeric values.*Au_ppb'):
        build_target([l], grid, np.ones((10, 10), bool), tmp_path, 32621, 9999.0)
