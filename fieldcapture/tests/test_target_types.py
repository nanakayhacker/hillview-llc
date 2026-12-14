"""Target attributes of every kind: numeric, integer, ordinal, categorical and multi-categorical labels.

The hard-rock run stopped on a "Known Mineralization" layer whose Label column holds 'Au', 'Au, Cu', 'Au, Cu Zn',
'Cu': labels, not assays. Such columns are now detected and read as labels.
"""
import numpy as np
import pytest

from alluvial_prospectivity.engine.attrtypes import profile, to_target, tokens
from alluvial_prospectivity.engine.stack import Grid, StackError, build_target


def test_tokens_split_labels_and_element_runs():
    assert tokens('Au, Cu Zn') == ['Au', 'Cu', 'Zn']
    assert tokens('gold/copper') == ['Au', 'Cu']
    assert tokens('Au + Ag') == ['Au', 'Ag']
    assert tokens('Quartz vein') == ['Quartz vein']
    assert tokens(None) == [] and tokens('') == [] and tokens(float('nan')) == []


@pytest.mark.parametrize('col,kind', [
    (['Au', 'Au, Cu', 'Au, Cu Zn', 'Cu'], 'multi-categorical'),
    (['Au', 'Cu', 'Ag', 'Au'], 'categorical'),
    (['yes', 'no', 'yes'], 'categorical'),
    (['trace', 'low', 'moderate', 'high'], 'ordinal'),
    ([1, 2, 3, 5], 'integer'),
    (['0.12', '<0.005', 'NS', '1.5'], 'numeric'),
    ([0.1, 0.25, 3.0], 'numeric'),
])
def test_profile_detects_the_kind(col, kind):
    assert profile(col)['kind'] == kind


def test_default_positive_classes():
    t = to_target(['Au', 'Au, Cu', 'Au, Cu Zn', 'Cu', None])
    assert t['positive_classes'] == ['Au'] and t['pos'].tolist() == [True, True, True, False, False]
    assert t['has'].tolist() == [True, True, True, True, False]            # an empty label is unknown, not negative
    t = to_target(['yes', 'no', 'yes'])
    assert t['pos'].tolist() == [True, False, True]
    t = to_target(['Cu', 'Zn', 'Cu'])                                     # no gold label: every labelled record
    assert t['pos'].all()
    t = to_target(['Au', 'Au, Cu', 'Cu'], positive='Cu')
    assert t['pos'].tolist() == [False, True, True]
    t = to_target(['trace', 'low', 'high', 'moderate'])                    # ordinal: above the lowest present class
    assert t['pos'].tolist() == [False, True, True, True]
    t = to_target(['trace', 'low', 'high', 'moderate'], positive='moderate')
    assert t['pos'].tolist() == [False, False, True, True]
    t = to_target(['0.5', '<0.01', 'NS', '2'], cutoff=1.0)
    assert t['pos'].tolist() == [False, False, False, True] and t['censored'].tolist() == [False, True, False, False]


def _layer(tmp_path, labels, **settings):
    import geopandas as gpd
    n = len(labels)
    xs = 500050 + 100 * (np.arange(n) % 10)
    ys = 799950 - 100 * (np.arange(n) // 10)
    g = gpd.GeoDataFrame(dict(Label=labels), geometry=gpd.points_from_xy(xs, ys), crs=32621)
    g.to_file(tmp_path / 'km.gpkg')
    return dict(id='k', role='target', slot='pits', name='Known Mineralization', path='km.gpkg',
                settings=dict(value_attr='Label', cutoff=0.007, below_is_negative=False, **settings))


def test_label_column_runs_instead_of_stopping(tmp_path):
    labels = ['Au', 'Au, Cu', 'Au, Cu Zn', 'Cu'] * 5
    grid = Grid(500000.0, 800000.0, 10, 10, 100.0, 32621)
    pos, src, info, grade = build_target([_layer(tmp_path, labels)], grid, np.ones((10, 10), bool), tmp_path, 32621, 9999.0)
    t = info[0]
    assert t['value_type'] == 'multi-categorical' and t['positive_classes'] == ['Au']
    assert t['positive_points'] == 15 and (pos == 1).sum() == 15 and (pos == 0).sum() == 0
    assert not np.isfinite(grade).any()                      # labels are not grades (no grade regression)


def test_other_classes_become_negatives_when_asked(tmp_path):
    labels = ['Au', 'Au, Cu', 'Au, Cu Zn', 'Cu'] * 5
    grid = Grid(500000.0, 800000.0, 10, 10, 100.0, 32621)
    l = _layer(tmp_path, labels, positive_classes='Au')
    l['settings']['below_is_negative'] = True
    pos, *_ = build_target([l], grid, np.ones((10, 10), bool), tmp_path, 32621, 9999.0)
    assert (pos == 1).sum() == 15 and (pos == 0).sum() == 5


def test_no_positive_class_gives_a_clear_message(tmp_path):
    grid = Grid(500000.0, 800000.0, 10, 10, 100.0, 32621)
    l = _layer(tmp_path, ['Au', 'Cu'] * 5, positive_classes='Ni')
    with pytest.raises(StackError, match='Positive classes'):
        build_target([l], grid, np.ones((10, 10), bool), tmp_path, 32621, 9999.0)


def test_ordinal_labels_rank(tmp_path):
    grid = Grid(500000.0, 800000.0, 10, 10, 100.0, 32621)
    l = _layer(tmp_path, ['trace', 'low', 'moderate', 'high'] * 5, positive_classes='moderate')
    pos, src, info, grade = build_target([l], grid, np.ones((10, 10), bool), tmp_path, 32621, 9999.0)
    assert info[0]['value_type'] == 'ordinal' and (pos == 1).sum() == 10 and np.nanmax(grade) == 4


def test_field_types_on_upload(tmp_path):
    from alluvial_prospectivity import ingest
    _layer(tmp_path, ['Au', 'Au, Cu', 'Cu'] * 4)
    info = ingest.inspect_vector(tmp_path / 'km.gpkg')
    ft = info['field_types']['Label']
    assert ft['kind'] == 'multi-categorical' and ft['suggested'] == ['Au'] and 'Au (8)' in ft['text']
