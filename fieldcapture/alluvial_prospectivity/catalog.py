"""The module's specification: every input and target layer it accepts (with its GIS format), every
parameter (with defaults and presets), every algorithm and every optimiser.

Everything the user interface shows about the data and the settings is generated from these tables, so
the documentation, the upload forms, the validation checks and the engine can never disagree.
"""
from __future__ import annotations

MODULE_NAME = 'Alluvial Prospectivity Mapping'
MODULE_SLUG = 'alluvial_prospectivity'

# ----------------------------------------------------------------------------------------------------
# GIS formats
# ----------------------------------------------------------------------------------------------------
VECTOR_FORMATS = ['Zipped ESRI shapefile (.shp + .shx + .dbf + .prj)', 'GeoPackage (.gpkg)', 'GeoJSON (.geojson/.json)',
                  'Zipped MapInfo (.tab + .dat/.map/.id, or .mif + .mid)']
RASTER_FORMATS = ['GeoTIFF (.tif/.tiff), single band, with a CRS', 'Zipped GeoTIFF']
VECTOR_EXT = ('.zip', '.gpkg', '.geojson', '.json')
RASTER_EXT = ('.tif', '.tiff', '.zip')

# geometry families accepted by a slot
POLYGON, LINE, POINT, RASTER = 'Polygon', 'Line', 'Point', 'Raster'

# ----------------------------------------------------------------------------------------------------
# Input (evidence) layers
# ----------------------------------------------------------------------------------------------------
# Each slot: key, label, kind ('vector'|'raster'), geometry, required, attributes it needs, what the engine
# derives from it, and the fallback when it is absent.  'multi': the slot accepts any number of layers.
INPUT_SLOTS = [
    dict(key='boundary', label='Property boundary', kind='vector', geometry=POLYGON, required=False,
         attributes=[],
         derives='Defines the model extent and the 20 m grid; every output is clipped to it.',
         fallback='The outline of the geology polygons (or of the DEM/contours) is used.'),
    dict(key='geology', label='Geology / lithology', kind='vector', geometry=POLYGON, required=True,
         attributes=[dict(key='lith_attr', label='Lithology attribute (e.g. Group)', type='field', required=True)],
         derives='One-hot lithology layers; lithological contacts (boundaries between different units); distance '
                 'to any contact and to each contact type; contact proximity exp(-d/scale); flow distance downslope '
                 'of contacts; weights-of-evidence classes for lithology and contact-distance bands.',
         fallback='Required.'),
    dict(key='contours', label='Topographic contours', kind='vector', geometry=LINE, required=False, one_of='terrain',
         attributes=[dict(key='elev_attr', label='Elevation attribute (e.g. ELEV)', type='field', required=True)],
         derives='DEM (linear interpolation of contour vertices), slope, curvature, topographic position, D8 flow '
                 'direction (high to low), flow accumulation, height above drainage, stream burning.',
         fallback='Supply a DEM raster instead (one of contours or DEM is required).'),
    dict(key='dem', label='Digital elevation model', kind='raster', geometry=RASTER, required=False, one_of='terrain',
         attributes=[],
         derives='Same as contours: the DEM is resampled to the grid and used directly.',
         fallback='Supply contours instead (one of contours or DEM is required).'),
    dict(key='streams', label='Drainage / streams', kind='vector', geometry=LINE, required=False,
         attributes=[],
         derives='Stream mask, distance to stream, stream burning (forces flow along mapped streams), height above stream.',
         fallback='Streams are derived from flow accumulation above the stream threshold.'),
    dict(key='spi', label='Stream power index (SPI)', kind='raster', geometry=RASTER, required=False,
         attributes=[],
         derives='Stream-energy weighting: log SPI and the drop in SPI from the main upstream donor (energy loss = trap).',
         fallback='SPI is computed from the DEM: SPI = A x tan(slope).'),
    dict(key='sti', label='Sediment transport index (STI)', kind='raster', geometry=RASTER, required=False,
         attributes=[],
         derives='Material-flow index: log STI, deposition (drop in transport capacity from the donor), contact-sourced '
                 'load routed downslope, and the trap score.',
         fallback='STI is computed from the DEM: STI = (A/22.13)^0.6 x (sin(slope)/0.0896)^1.3.'),
    dict(key='structures', label='Faults / lineaments', kind='vector', geometry=LINE, required=False,
         attributes=[],
         derives='Distance to the nearest structure.', fallback='Skipped.'),
    dict(key='extra', label='Additional evidence layers', kind='any', geometry='Any', required=False, multi=True,
         attributes=[dict(key='treatment', label='How to use it', type='choice', required=True,
                          choices=['continuous', 'categorical', 'distance', 'density']),
                     dict(key='value_attr', label='Attribute (categorical polygons)', type='field', required=False)],
         derives='Raster: continuous values (resampled) or categories (one-hot). Polygon: one-hot by attribute. '
                 'Line/point: distance to the nearest feature; point: kernel density.',
         fallback='Optional; add as many as needed.'),
]

# ----------------------------------------------------------------------------------------------------
# Target (truth) layers
# ----------------------------------------------------------------------------------------------------
TARGET_SLOTS = [
    dict(key='pits', label='Alluvial pits / prospecting results', kind='vector', geometry=POINT, required=False, multi=True,
         attributes=[dict(key='value_attr', label='Grade attribute (e.g. F4)', type='field', required=True),
                     dict(key='cutoff', label='Anomaly cutoff (>= is positive)', type='number', required=True, default=0.007),
                     dict(key='below_is_negative', label='Below-cutoff points are true negatives', type='bool', default=True)],
         derives='Positive cells (grade >= cutoff) and true-negative cells (grade < cutoff).',
         fallback='At least one target layer is required.'),
    dict(key='geochem', label='Geochemistry samples', kind='vector', geometry=POINT, required=False, multi=True,
         attributes=[dict(key='value_attr', label='Value attribute (e.g. Au_ppb_INA)', type='field', required=True),
                     dict(key='cutoff', label='Anomaly cutoff (>= is positive)', type='number', required=True, default=0.007),
                     dict(key='below_is_negative', label='Below-cutoff samples are true negatives', type='bool', default=False)],
         derives='Positive cells where the value is >= the cutoff (duplicate sample locations are counted once).',
         fallback='Optional.'),
    dict(key='zones', label='Known mineralised / mined zones', kind='vector', geometry=POLYGON, required=False, multi=True,
         attributes=[dict(key='value_attr', label='Filter attribute (optional)', type='field', required=False),
                     dict(key='filter_value', label='Keep features where attribute equals', type='text', required=False)],
         derives='Every grid cell inside a zone is positive.', fallback='Optional.'),
    dict(key='raster_target', label='Target raster', kind='raster', geometry=RASTER, required=False, multi=True,
         attributes=[dict(key='cutoff', label='Threshold (>= is positive)', type='number', required=True, default=1.0),
                     dict(key='below_is_negative', label='Valid cells below threshold are negatives', type='bool', default=False)],
         derives='Positive cells where the raster is >= the threshold; nodata cells are unknown.', fallback='Optional.'),
]

# ----------------------------------------------------------------------------------------------------
# Supervised algorithms (base learners).  h1..h4 are the four genes the optimisers tune (0..1).
# ----------------------------------------------------------------------------------------------------
ALGORITHMS = {
    'RandomForest': dict(label='Random forest', family='Tree ensemble', default=True,
                         hyper='trees 50-300, max depth 2-12, min leaf 1-10, max features 20-100%; balanced classes'),
    'ExtraTrees': dict(label='Extremely randomised trees', family='Tree ensemble', default=True,
                       hyper='trees 50-300, max depth 2-12, min leaf 1-10, max features 20-100%; balanced classes'),
    'GradBoost': dict(label='Gradient boosting', family='Boosting', default=True,
                      hyper='trees 50-300, learning rate 0.01-0.32, depth 1-5, subsample 50-100%; balanced weights'),
    'XGBoost': dict(label='XGBoost (extreme gradient boosting)', family='Boosting', default=True,
                    hyper='trees 50-400, learning rate 0.01-0.32, depth 1-7, row and column sample 50-100%, '
                          'scale_pos_weight = negatives/positives (HistGradientBoosting if xgboost is absent)'),
    'DecisionTree': dict(label='Decision tree (CART)', family='Tree', default=True,
                         hyper='max depth 2-12, min leaf 1-15, criterion gini/entropy, cost-complexity pruning 0-0.02'),
    'AdaBoost': dict(label='AdaBoost (shallow trees)', family='Boosting', default=False,
                     hyper='rounds 30-300, learning rate 0.01-1, base tree depth 1-4'),
    'SVM': dict(label='Support vector machine (RBF)', family='Kernel', default=True,
                hyper='C 0.01-1000, gamma 0.001-10; balanced classes'),
    'LogReg': dict(label='Logistic regression', family='Linear', default=True,
                   hyper='C 0.001-100, L2 or L1 penalty; balanced classes'),
    'kNN': dict(label='k-nearest neighbours', family='Instance-based', default=False,
                hyper='k 3-30, uniform or distance weights, Manhattan or Euclidean distance'),
    'NaiveBayes': dict(label='Gaussian naive Bayes', family='Probabilistic', default=False,
                       hyper='variance smoothing 1e-12 to 1e-3'),
    'MLP': dict(label='Shallow neural network (1 hidden layer)', family='Neural network', default=True,
                hyper='4-64 hidden units, L2 alpha 1e-5 to 1, learning rate 3e-4 to 0.03 (Adam, back-propagation)'),
    'DNN': dict(label='Deep neural network (back-propagation, 3-5 hidden layers)', family='Neural network', default=True,
                hyper='3-5 tapering ReLU layers starting at 16-128 units, L2 alpha 1e-5 to 1, learning rate 3e-4 to 0.03 (Adam)'),
    'GMDH': dict(label='Group method of data handling (polynomial network)', family='Self-organising', default=True,
                 hyper='1-3 layers, 4-16 neurons kept per layer, ridge 1e-4 to 0.1, 8-32 preselected inputs; '
                       'quadratic Ivakhnenko neurons selected by an external criterion'),
    'CNN': dict(label='Convolutional neural network (spatial patches)', family='Neural network', default=True,
                hyper='4-16 filters, 3x3/5x5/7x7 patches of the selected layers, learning rate 3e-4 to 0.01, '
                      'L2 1e-6 to 1e-3; two 3x3 conv layers, pooled + centre features, dense 16, early stopping'),
}

# ----------------------------------------------------------------------------------------------------
# Metaheuristic optimisers
# ----------------------------------------------------------------------------------------------------
OPTIMISERS = {
    'DE': dict(label='Differential evolution', default=True,
               how='rand/1/bin mutation with dithered F 0.5-1.0 and crossover 0.7; greedy one-to-one replacement.'),
    'PSO': dict(label='Particle swarm optimisation', default=True,
                how='Global-best swarm, inertia 0.7, cognitive and social weights 1.5, velocity clamp 0.25, reflecting walls.'),
    'GA': dict(label='Genetic algorithm', default=True,
               how='Tournament selection (3), blend crossover (BLX-0.5), Gaussian mutation, 2 elites.'),
    'Wildcat': dict(label='Wildcatting', default=True,
                    how='Random exploration wells; step-out drilling with a shrinking radius around discoveries; '
                        'exhausted prospects are abandoned and new wildcats drilled.'),
    'DogMating': dict(label='Dog-mating optimisation', default=True,
                      how='Kennel of male and female dogs; pack hierarchy (alpha and stud males); females in oestrus '
                          'choose a stud by fitness or mate freely; litters of 1-3 puppies inherit genes by '
                          'fitness-weighted dominance with hybrid vigour and mutation; inbreeding is detected from '
                          'kennel diversity and countered with outcross dogs; old dogs retire.'),
}

# ----------------------------------------------------------------------------------------------------
# Parameters.  type: int|float|choice|bool|text|multi.  group: the section of the parameters page.
# ----------------------------------------------------------------------------------------------------
PARAMETERS = [
    # grid
    dict(key='epsg', group='Grid and CRS', label='Projected CRS (EPSG code, metres)', type='int', default=0,
         help='0 = take it from the layers. Every layer is reprojected to this CRS for modelling; originals are not changed.'),
    dict(key='cell', group='Grid and CRS', label='Cell size (m)', type='float', default=20.0, min=2, max=500,
         help='Output polygons and raster cells are cell x cell metres.'),
    dict(key='fill', group='Grid and CRS', label='Blank-cell fill value', type='float', default=9999.0,
         help='Blank cells are written with this value and masked before any calculation; it can never reach a model.'),
    dict(key='gapfill_m', group='Grid and CRS', label='Raster gap-fill distance (m)', type='float', default=100.0, min=0,
         help='Blank raster cells inside the property are filled from neighbours up to this distance.'),
    # terrain and heuristics
    dict(key='stream_burn_m', group='Terrain and heuristics', label='Stream burning depth (m)', type='float', default=2.0, min=0),
    dict(key='stream_threshold_ha', group='Terrain and heuristics', label='Derived-stream threshold (ha)', type='float',
         default=6.0, min=0.1, help='Only used when no stream layer is supplied.'),
    dict(key='contact_scale_m', group='Terrain and heuristics', label='Contact proximity scale (m)', type='float',
         default=200.0, min=10, help='Proximity weight = exp(-distance / scale).'),
    dict(key='contact_bands', group='Terrain and heuristics', label='Contact distance bands for WofE (m)', type='text',
         default='50,100,200,500,1000'),
    dict(key='tpi_window_m', group='Terrain and heuristics', label='Topographic position window (m)', type='float', default=220.0),
    dict(key='wofe_classes', group='Terrain and heuristics', label='Quantile classes for continuous WofE evidence',
         type='int', default=5, min=3, max=10),
    # target and sampling
    dict(key='pseudo_ratio', group='Target and sampling', label='Pseudo-absences per positive cell', type='float',
         default=2.0, min=0, max=10),
    dict(key='pseudo_min_m', group='Target and sampling', label='Pseudo-absence minimum distance from any sample (m)',
         type='float', default=300.0),
    dict(key='pseudo_local_max_m', group='Target and sampling', label='Local background ring outer edge (m)', type='float',
         default=1500.0),
    dict(key='pseudo_local_share', group='Target and sampling', label='Share of pseudo-absences in the local ring',
         type='float', default=0.5, min=0, max=1),
    dict(key='max_positive_cells', group='Target and sampling', label='Maximum positive training cells', type='int',
         default=3000, min=0, max=100000,
         help='Target zones and rasters can give hundreds of thousands of positive cells, and every model fit slows with '
              'them. Above this number they are declustered (one per spatial block, so their spread is kept). The map '
              'still covers every cell. 0 = no limit (can take days on large properties).'),
    dict(key='max_negative_cells', group='Target and sampling', label='Maximum true-negative training cells', type='int',
         default=3000, min=0, max=100000, help='As above, for below-cutoff results. 0 = no limit.'),
    # models
    dict(key='algorithms', group='Models', label='Base supervised algorithms', type='multi',
         choices=list(ALGORITHMS), default=[k for k, v in ALGORITHMS.items() if v['default']]),
    dict(key='optimisers', group='Models', label='Metaheuristic optimisers', type='multi',
         choices=list(OPTIMISERS), default=[k for k, v in OPTIMISERS.items() if v['default']]),
    dict(key='baselines', group='Models', label='Score every algorithm untuned as a baseline', type='bool', default=True),
    dict(key='use_autoencoders', group='Models', label='Blend autoencoder features into the search', type='bool', default=True),
    dict(key='n_autoencoders', group='Models', label='Number of autoencoder variants', type='int', default=8, min=1, max=12),
    dict(key='use_wofe_features', group='Models', label='Offer weights-of-evidence features to the search', type='bool', default=True),
    dict(key='budget', group='Models', label='Evaluations per optimiser run', type='int', default=60, min=10, max=2000),
    dict(key='population', group='Models', label='Population / swarm / kennel size', type='int', default=12, min=4, max=60),
    dict(key='parsimony', group='Models', label='Parsimony penalty per input feature', type='float', default=0.002, min=0),
    dict(key='search_minutes', group='Models', label='Time limit per optimiser search (minutes)', type='float',
         default=10.0, min=0,
         help='A search that has not used its evaluations by then keeps the best configuration found so far and the '
              'run moves on. 0 = no limit.'),
    # validation
    dict(key='outer_folds', group='Validation', label='Outer spatial folds (0 = automatic)', type='int', default=0, min=0, max=10),
    dict(key='repeats', group='Validation', label='Repeats of the outer cross-validation', type='int', default=1, min=1, max=10),
    dict(key='inner_folds', group='Validation', label='Inner folds for tuning', type='int', default=3, min=2, max=5),
    dict(key='block_m', group='Validation', label='Spatial block size (m, 0 = automatic)', type='float', default=0.0, min=0),
    dict(key='selection_metric', group='Validation', label='Selection metric', type='choice', default='PR-AUC',
         choices=['PR-AUC', 'ROC-AUC', 'Capture@10%']),
    dict(key='ensembles', group='Validation', label='Consider ensembles of the candidates', type='bool', default=True),
    # outputs
    dict(key='class_shares', group='Outputs', label='Class area shares: Very High, High, Moderate (%)', type='text',
         default='5,10,15', help='The rest is Low.'),
    dict(key='target_min_ha', group='Outputs', label='Minimum target polygon area (ha)', type='float', default=0.08),
    dict(key='write_report', group='Outputs', label='Write PDF and DOCX run reports', type='bool', default=True),
    # explainable AI
    dict(key='xai', group='Explainable AI (XAI)', label='Explain the selected model (SHAP, LIME, counterfactuals, conformal prediction)',
         type='bool', default=True,
         help='After the model is chosen, explain how every input layer drives its prediction, cell by cell and over the '
              'property, and give conformal confidence sets. Adds a few minutes (see the time limit below).'),
    dict(key='xai_task', group='Explainable AI (XAI)', label='Prediction type to explain', type='choice', default='auto',
         choices=['auto', 'classification', 'regression'],
         help='auto: the prospectivity classification always, plus a grade regression when the target layers carry '
              'measured values (pits, geochemistry, target rasters). classification: the prospectivity model only. '
              'regression: put most of the time into the grade model (the map is still explained briefly).'),
    dict(key='xai_minutes', group='Explainable AI (XAI)', label='Time limit for the explanations (minutes)', type='float',
         default=10.0, min=1, max=240,
         help='SHAP is fitted to this budget from the measured cost of the selected model: slow models (SVM, kNN, CNN) '
              'explain fewer cells.'),
    dict(key='xai_samples', group='Explainable AI (XAI)', label='Cells explained for the global SHAP picture', type='int',
         default=200, min=20, max=3000),
    dict(key='xai_cases', group='Explainable AI (XAI)', label='Cells explained one by one (waterfall, LIME, counterfactual)',
         type='int', default=6, min=1, max=12),
    dict(key='xai_lime_samples', group='Explainable AI (XAI)', label='LIME perturbations per cell', type='int',
         default=1000, min=200, max=10000),
    dict(key='xai_confidence', group='Explainable AI (XAI)', label='Conformal confidence level (%)', type='float',
         default=90.0, min=50, max=99.5),
    dict(key='xai_group_corr', group='Explainable AI (XAI)', label='Group layers that are near-copies (|Spearman| at least)',
         type='float', default=0.9, min=0, max=1,
         help='Such layers (for example a distance and its exponential proximity) are explained as one, so credit is '
              'not split arbitrarily between them. 0 or 1 = never group.'),
    # execution
    dict(key='workers', group='Execution', label='Parallel workers (0 = automatic)', type='int', default=0, min=0, max=32,
         help='0 uses the processor cores minus one (at most 8). Each worker runs one model search at a time.'),
    dict(key='seed', group='Execution', label='Random seed', type='int', default=2026),
]

PRESETS = {
    'Quick': dict(budget=24, population=8, repeats=1, inner_folds=2, n_autoencoders=4, xai_minutes=3, xai_samples=100,
                  help='A few minutes: checks the data and gives a first map.'),
    'Standard': dict(budget=60, population=12, repeats=1, inner_folds=3, n_autoencoders=8,
                     help='A sound model for most properties.'),
    'Thorough': dict(budget=240, population=20, repeats=3, inner_folds=3, n_autoencoders=8,
                     help='Publication-grade: 3 repeats of the outer cross-validation (can take hours).'),
}


def default_params(mode: str = 'alluvial') -> dict:
    return {p['key']: (list(p['default']) if isinstance(p['default'], list) else p['default'])
            for p in parameters(mode)}


def coerce_params(raw: dict, base: dict | None = None, mode: str = 'alluvial') -> dict:
    """Turn submitted form values into typed parameters, keeping unknown keys out."""
    out = dict(default_params(mode)); out.update(base or {})
    for p in parameters(mode):
        k = p['key']
        if p['type'] == 'multi':
            if k in raw:
                v = raw[k] if isinstance(raw[k], list) else [raw[k]]
                out[k] = [x for x in v if x in p['choices']]
            continue
        if p['type'] == 'bool':
            if k in raw:
                out[k] = str(raw[k]).lower() in ('1', 'true', 'on', 'yes')
            continue
        if k not in raw or raw[k] in (None, ''):
            continue
        v = raw[k]
        try:
            if p['type'] == 'int':
                v = int(float(v))
            elif p['type'] == 'float':
                v = float(v)
            elif p['type'] == 'choice' and v not in p['choices']:
                continue
        except (TypeError, ValueError):
            continue
        if 'min' in p and isinstance(v, (int, float)): v = max(p['min'], v)
        if 'max' in p and isinstance(v, (int, float)): v = min(p['max'], v)
        out[k] = v
    if mode == HARDROCK and out.get('terrain_high_pct', 0) <= out.get('terrain_low_pct', 0):
        raise ValueError('The high-terrain percentile must be above the low-terrain percentile.')
    return out


def parse_number_list(text: str) -> list[float]:
    return [float(x) for x in str(text).replace(';', ',').split(',') if x.strip()]


# ====================================================================================================
# Hard Rock Gold Prospectivity Mapping: the same engine, inputs and targets, with hard-rock heuristics and a
# terrain domain (only medium and high terrain is modelled; valley floors belong to the alluvial module).
# ====================================================================================================
ALLUVIAL, HARDROCK = 'alluvial', 'hardrock'
MODES = (ALLUVIAL, HARDROCK)
HR_MODULE_NAME = 'Hard Rock Gold Prospectivity Mapping'
HR_MODULE_SLUG = 'hardrock_prospectivity'

_HR_INPUT = {
    'boundary': dict(derives='Defines the model extent and the grid; the model is then restricted to the medium- and '
                             'high-terrain part of the property (the hard-rock domain). Low terrain is shown as excluded.'),
    'geology': dict(derives='One-hot lithology layers; lithological contacts and the distance to any contact and to each '
                            'contact type; contact proximity exp(-d/scale); contact density and lithological diversity '
                            'within the structural radius (geological complexity); distance to points where structures '
                            'cross contacts (rheological / chemical traps); weights-of-evidence classes for lithology and '
                            'contact-distance bands.'),
    'contours': dict(derives='DEM (linear interpolation of contour vertices), slope, curvature, local and regional '
                             'topographic position, ruggedness and relative relief; D8 flow and height above drainage. '
                             'Elevation rank and height above drainage classify the terrain into low, medium and high: '
                             'only medium and high terrain is modelled.'),
    'dem': dict(derives='Same as contours: the DEM is resampled to the grid, then used for the terrain classes and the '
                        'terrain evidence (resistant, silicified or veined rock tends to stand high).'),
    'streams': dict(derives='Stream mask, distance to stream and height above drainage: valley floors are excluded from '
                            'the hard-rock domain; drainage density measures dissection and exposure.'),
    'spi': dict(derives='Erosive power: log SPI (dissection and bedrock exposure on the slopes). Not used as a trap.'),
    'sti': dict(derives='Erosion and transport: log STI separates residual from transported regolith on the slopes.'),
    'structures': dict(derives='Distance to the nearest fault / lineament, structural proximity exp(-d/scale), structural '
                               'density (km per km2), distance to structure intersections, distance to structure-contact '
                               'intersections, and structural-distance bands for weights of evidence. Strongly recommended: '
                               'structures are the main pathway and trap of hard-rock (lode) gold.',
                       fallback='Skipped: the model then relies on lithology, contacts and terrain only.'),
}
_HR_TARGET = {
    'pits': dict(label='Pits / trenches / prospecting results',
                 derives='Positive cells (grade >= cutoff) and true-negative cells (grade < cutoff). Results on low terrain '
                         '(valley floors) are re-assigned to the nearest medium- or high-terrain cell upslope within the '
                         'projection distance (the slope they were shed from), or dropped when none is that close.'),
    'geochem': dict(label='Geochemistry samples (soil / rock chip / stream sediment)',
                    derives='Positive cells where the value is >= the cutoff. Low-terrain samples are re-assigned upslope '
                            'as for pits.'),
    'zones': dict(label='Known mineralised zones / workings / reefs',
                  derives='Every grid cell inside a zone and inside the hard-rock domain is positive; zone cells on low '
                          'terrain are re-assigned upslope as for pits.'),
    'raster_target': dict(derives='Positive cells where the raster is >= the threshold, within the hard-rock domain.'),
}

HR_PARAMETERS = [
    dict(key='terrain_low_pct', group='Hard-rock terrain domain', label='Low-terrain limit (terrain-index percentile)',
         type='float', default=33.0, min=0, max=90,
         help='Terrain index = mean of the elevation rank and the height-above-drainage rank inside the property. '
              'Cells below this percentile are low terrain and are not modelled.'),
    dict(key='terrain_high_pct', group='Hard-rock terrain domain', label='High-terrain limit (terrain-index percentile)',
         type='float', default=67.0, min=5, max=99, help='Cells at or above this percentile are high terrain.'),
    dict(key='terrain_domain', group='Hard-rock terrain domain', label='Terrain modelled', type='choice',
         default='Medium and high', choices=['Medium and high', 'High only']),
    dict(key='valley_hand_m', group='Hard-rock terrain domain', label='Valley-floor height above drainage (m)',
         type='float', default=3.0, min=0,
         help='Cells less than this high above the stream they drain to are valley floor (low terrain), whatever '
              'their elevation.'),
    dict(key='low_target_projection_m', group='Hard-rock terrain domain',
         label='Low-terrain target projection distance (m)', type='float', default=250.0, min=0,
         help='Target results on low terrain are moved to the nearest medium/high-terrain cell upslope within this '
              'distance; 0 drops them.'),
    dict(key='regional_window_m', group='Hard-rock heuristics', label='Regional topographic position window (m)',
         type='float', default=1000.0, min=100),
    dict(key='structure_scale_m', group='Hard-rock heuristics', label='Structure proximity scale (m)', type='float',
         default=250.0, min=10, help='Proximity weight = exp(-distance / scale).'),
    dict(key='complexity_radius_m', group='Hard-rock heuristics',
         label='Radius for structural density, contact density and diversity (m)', type='float', default=500.0, min=50),
    dict(key='structure_bands', group='Hard-rock heuristics', label='Structure distance bands for WofE (m)', type='text',
         default='50,100,250,500,1000'),
    dict(key='contact_zone', group='Contact influence zone (evidence-tested)',
         label='Lithological-contact influence zone', type='choice', default='auto', choices=['auto', 'off', 'always'],
         help='auto: test against the training data whether the ground near lithological contacts holds more '
              'mineralisation than its area share (width chosen by the data, tested out of fold on the spatial blocks), '
              'measure its impact on the heuristic score, weights of evidence and a reference model, and add it to the '
              'hard-rock score and the weights of evidence only if it is supported and its impact is neither very '
              'negative nor exaggerated; otherwise the default heuristics stay. off: default heuristics only. '
              'always: add it whatever the test says (the test is still reported).'),
    dict(key='contact_zone_alpha', group='Contact influence zone (evidence-tested)',
         label='Significance level of the evidence test', type='float', default=0.05, min=0.001, max=0.5),
    dict(key='contact_zone_tolerance', group='Contact influence zone (evidence-tested)',
         label='Largest acceptable loss of cross-validated PR-AUC / ROC-AUC', type='float', default=0.02, min=0, max=0.5,
         help='A larger loss on any of the three lenses (heuristic score, weights of evidence, reference model) counts '
              'as a very negative impact and keeps the default heuristics.'),
    dict(key='contact_zone_exaggeration', group='Contact influence zone (evidence-tested)',
         label='Largest acceptable excess of the zone in the top decile (share points)', type='float', default=0.25,
         min=0, max=1,
         help='The zone may hold more of the top 10% of the map than of the held-out positives by at most this much '
              '(0.25 = 25 percentage points); more counts as exaggerated and keeps the default heuristics.'),
]


def parameters(mode: str = ALLUVIAL) -> list[dict]:
    if mode != HARDROCK:
        return PARAMETERS
    out = []
    for p in PARAMETERS:
        out.append(p)
        if p['key'] == 'wofe_classes':          # the hard-rock groups follow the shared terrain group
            out.extend(HR_PARAMETERS)
    return out


def _merged(slots, over):
    return [dict(s, **over.get(s['key'], {})) for s in slots]


class _View:
    """The catalogue as one module sees it: templates use it exactly like the catalog module."""

    def __init__(self, mode):
        self.mode = mode if mode in MODES else ALLUVIAL
        hr = self.mode == HARDROCK
        self.MODULE_NAME = HR_MODULE_NAME if hr else MODULE_NAME
        self.MODULE_SLUG = HR_MODULE_SLUG if hr else MODULE_SLUG
        self.INPUT_SLOTS = _merged(INPUT_SLOTS, _HR_INPUT) if hr else INPUT_SLOTS
        self.TARGET_SLOTS = _merged(TARGET_SLOTS, _HR_TARGET) if hr else TARGET_SLOTS
        self.PARAMETERS = parameters(self.mode)
        self.PRESETS, self.ALGORITHMS, self.OPTIMISERS = PRESETS, ALGORITHMS, OPTIMISERS
        self.VECTOR_FORMATS, self.RASTER_FORMATS = VECTOR_FORMATS, RASTER_FORMATS
        self.POLYGON, self.LINE, self.POINT, self.RASTER = POLYGON, LINE, POINT, RASTER

    def default_params(self):
        return default_params(self.mode)

    def coerce_params(self, raw, base=None):
        return coerce_params(raw, base, self.mode)


_VIEWS = {}


def view(mode: str = ALLUVIAL) -> _View:
    if mode not in _VIEWS:
        _VIEWS[mode] = _View(mode)
    return _VIEWS[mode]
