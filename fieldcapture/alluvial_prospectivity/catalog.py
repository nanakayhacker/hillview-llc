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
         attributes=[dict(key='value_attr', label='Grade or label attribute (e.g. F4, Au_ppb, Label)', type='field', required=True),
                     dict(key='cutoff', label='Anomaly cutoff for numbers (>= is positive)', type='number', required=True, default=0.007),
                     dict(key='below_is_negative', label='Below-cutoff (or other-class) points are true negatives', type='bool', default=True),
                     dict(key='value_type', label='Type of values (auto = detected from the column)', type='choice',
                          required=False, default='auto',
                          choices=['auto', 'numeric', 'integer', 'ordinal', 'categorical', 'multi-categorical']),
                     dict(key='positive_classes', label='Positive classes for labels (e.g. Au; empty = gold labels, else all)',
                          type='text', required=False)],
         derives='Positive cells (grade >= cutoff) and true-negative cells (grade < cutoff). A label column (e.g. Au; '
                 'Au, Cu; Cu) is read as categorical: records with a positive class are positive.',
         fallback='At least one target layer is required.'),
    dict(key='geochem', label='Geochemistry samples', kind='vector', geometry=POINT, required=False, multi=True,
         attributes=[dict(key='value_attr', label='Value or label attribute (e.g. Au_ppb_INA, Label)', type='field', required=True),
                     dict(key='cutoff', label='Anomaly cutoff for numbers (>= is positive)', type='number', required=True, default=0.007),
                     dict(key='below_is_negative', label='Below-cutoff (or other-class) samples are true negatives', type='bool', default=False),
                     dict(key='value_type', label='Type of values (auto = detected from the column)', type='choice',
                          required=False, default='auto',
                          choices=['auto', 'numeric', 'integer', 'ordinal', 'categorical', 'multi-categorical']),
                     dict(key='positive_classes', label='Positive classes for labels (e.g. Au; empty = gold labels, else all)',
                          type='text', required=False)],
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
    dict(key='tuning', group='Models', label='How the algorithms compete', type='choice', default='joint',
         choices=['race', 'joint'],
         help='race = fair race: every algorithm gets the same number of Optuna (TPE) tuning trials on the same inner '
              'folds, then the evolutionary optimisers refine the best few, warm-started from their tuned settings; both '
              'stages keep the least flexible setting within one standard error of the best. joint = one genome search '
              'in which the algorithm is a searched gene (the evaluations an algorithm gets depend on its first results).'),
    dict(key='race_trials', group='Models', label='Fair race: tuning trials per algorithm', type='int', default=20,
         min=4, max=500, help='The same for every algorithm. Trials below the median after the first inner fold are '
                              'stopped early (pruned).'),
    dict(key='race_finalists', group='Models', label='Fair race: finalists refined by the evolutionary optimisers',
         type='int', default=3, min=1, max=14),
    dict(key='refine_budget', group='Models', label='Fair race: evaluations per evolutionary refinement', type='int',
         default=30, min=6, max=2000, help='Fewer than a cold search needs: the optimisers start from tuned settings.'),
    dict(key='race_minutes', group='Models', label='Fair race: time limit per algorithm study (minutes)', type='float',
         default=0.0, min=0, help='The same cap for every algorithm; 0 = no cap (the trial count bounds the work).'),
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
    'Quick': dict(budget=24, population=8, repeats=1, inner_folds=2, n_autoencoders=4, race_trials=8, refine_budget=12, xai_minutes=3, xai_samples=100,
                  help='A few minutes: checks the data and gives a first map.'),
    'Standard': dict(budget=60, population=12, repeats=1, inner_folds=3, n_autoencoders=8, race_trials=20, refine_budget=30,
                     help='A sound model for most properties.'),
    'Thorough': dict(budget=240, population=20, repeats=3, inner_folds=3, n_autoencoders=8, race_trials=50, refine_budget=80,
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
MODES = (ALLUVIAL, HARDROCK, 'sourcetrap')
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
                 derives='Positive cells (grade >= cutoff, or a positive label such as Au in a label column like '
                         '"Au, Cu") and true-negative cells (grade < cutoff). Results on low terrain '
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
    dict(key='st_transfer', group='Link to Source-Pathway-Trap', label='When the run finishes',
         type='choice', default='ask', choices=['ask', 'transfer', 'transfer and run'],
         help='ask: the finished run page offers "Send to Source-Pathway-Trap". transfer: the inputs, targets and the '
              'prospectivity map are copied into a linked tracing project automatically. transfer and run: copied and '
              'the tracing run (with the Boolean aggregator) starts at once, when the targets include gold samples.'),
    dict(key='contact_zone_exaggeration', group='Contact influence zone (evidence-tested)',
         label='Largest acceptable excess of the zone in the top decile (share points)', type='float', default=0.25,
         min=0, max=1,
         help='The zone may hold more of the top 10% of the map than of the held-out positives by at most this much '
              '(0.25 = 25 percentage points); more counts as exaggerated and keeps the default heuristics.'),
]


def parameters(mode: str = ALLUVIAL) -> list[dict]:
    if mode == 'sourcetrap':
        return ST_PARAMETERS
    if mode != HARDROCK:
        return PARAMETERS
    out = []
    for p in PARAMETERS:
        out.append(dict(p, default='race') if p['key'] == 'tuning' else p)   # hard rock: the fair race by default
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
        self.DATA_TYPES = {}
        if self.mode == 'sourcetrap':
            _st_view(self)

    def default_params(self):
        return default_params(self.mode)

    def coerce_params(self, raw, base=None):
        return coerce_params(raw, base, self.mode)


_VIEWS = {}


def view(mode: str = ALLUVIAL) -> _View:
    if mode not in _VIEWS:
        _VIEWS[mode] = _View(mode)
    return _VIEWS[mode]


# ====================================================================================================
# Source -> Pathway -> Trap gold tracing (sink-to-source).  The same input layers as the two prospectivity
# modules (a project of either can be imported), with point evidence of gold enrichment instead of targets.
# ====================================================================================================
SOURCETRAP = 'sourcetrap'
MODES = (ALLUVIAL, HARDROCK, SOURCETRAP)
ST_MODULE_NAME = 'Source-Pathway-Trap Gold Tracing'
ST_MODULE_SLUG = 'source_pathway_trap'

# How each kind of point evidence reached the place it was sampled (its pathway), which fixes the forward model:
#   drainage  the value is a mixture of everything eroded upstream of the sample (sample-delimited sub-catchments)
#   slope     the value is a mixture of the sample site and the ground upslope of it along the flow path (soil creep,
#             wash and colluvium), within a transport length tested against the data
#   insitu    the value describes the ground where it was taken
# particulate: gold carried as grains (placer, heavy-mineral concentrates) drops out along the way, so a
# downstream loss length and the local trap efficiency are tested as well.
DATA_TYPES = {
    'Stream sediment': dict(transport='drainage', particulate=False,
                            note='Fine active-channel sediment (e.g. -80 mesh, BLEG): a mixture of every sub-catchment upstream.'),
    'Heavy-mineral / pan concentrate': dict(transport='drainage', particulate=True,
                                            note='Gold grains or grade in concentrates: mixed upstream and lost to traps along the way.'),
    'Alluvial placer grade (pits, auger, drill)': dict(transport='drainage', particulate=True,
                                                       note='Placer grade: supply from upstream sources times the local trap.'),
    'Soil': dict(transport='slope', particulate=False,
                 note='Residual or colluvial soil: the site itself plus the ground upslope along the flow path.'),
    'Rock chip / outcrop': dict(transport='insitu', particulate=False, note='In place: the source is where it was taken.'),
    'Other: transported by streams': dict(transport='drainage', particulate=False,
                                          note='Any quantitative point evidence of gold carried by the drainage.'),
    'Other: transported downslope': dict(transport='slope', particulate=False,
                                         note='Any quantitative point evidence of gold carried downslope.'),
    'Other: in place': dict(transport='insitu', particulate=False, note='Any quantitative point evidence of gold in place.'),
}

_ST_INPUT = {
    'boundary': dict(derives='The area of interest. The grid extends beyond it (catchment buffer) so the catchments of '
                             'the samples are complete; every result is reported inside and outside it.',
                     fallback='The geology outline, else the extent of the samples, is used.'),
    'geology': dict(required=False,
                    derives='Lithological contacts, contact density and lithological diversity, structure-contact '
                            'crossings: the hard-rock plausibility prior that places a source inside a catchment.',
                    fallback='The prior then uses structures and terrain only (or a supplied prior raster).'),
    'contours': dict(derives='DEM -> depression filling -> D8 flow, flow distance, sub-catchments of every sample, '
                             'stream power, channel steepness (ksn), chi, slope breaks, valley floors.'),
    'dem': dict(derives='As contours. Use a DEM that covers the whole catchment of every sample.'),
    'streams': dict(derives='Burnt into the DEM so the flow follows the mapped drainage; drainage samples are snapped '
                            'to it.'),
    'spi': dict(derives='Not needed (stream power is derived from the DEM); kept for compatibility with imported projects.'),
    'sti': dict(derives='Not needed (sediment transport is derived from the DEM); kept for compatibility with imported projects.'),
    'structures': dict(derives='Structural proximity, density and intersections in the hard-rock plausibility prior.'),
    'extra': dict(derives='Not used by this module (kept for compatibility with imported projects).'),
}
ST_PRIOR_SLOT = dict(key='prior', label='Source favourability raster (optional)', kind='raster', geometry=RASTER,
                     required=False, attributes=[],
                     derives='Used as the geological plausibility prior instead of the knowledge-driven hard-rock score, '
                             'e.g. the prospectivity raster of a Hard Rock Gold Prospectivity run (higher = more favourable). '
                             'Importing a hard-rock project with a finished run fills this slot.',
                     fallback='The knowledge-driven hard-rock score (structures, contacts, complexity, terrain) is used.')

ST_TARGET_SLOTS = [
    dict(key='samples', label='Gold evidence samples (points)', kind='vector', geometry=POINT, required=True, multi=True,
         attributes=[dict(key='value_attr', label='Value attribute (e.g. Au_ppb)', type='field', required=True),
                     dict(key='data_type', label='Type of data (how the gold reached the sample)', type='choice',
                          required=True, choices=list(DATA_TYPES), default='Stream sediment'),
                     dict(key='detection_limit', label='Lower detection limit (values below it become half of it; 0 = none)',
                          type='number', required=False, default=0.0),
                     dict(key='cutoff', label='Anomalous source threshold (0 = from the data, exploratory boxplot fence)',
                          type='number', required=False, default=0.0),
                     dict(key='flatness_attr', label='Gold grain flatness index (optional, concentrates / placer)',
                          type='field', required=False)],
         derives='The observations the model explains. Each layer is unmixed on its own (its data type fixes the '
                 'pathway), then the layers are combined. Duplicates in one cell are averaged geometrically.',
         fallback='At least one sample layer is required.'),
    dict(key='occurrences', label='Known primary gold occurrences / workings / reefs (points, optional)', kind='vector',
         geometry=POINT, required=False, multi=True,
         attributes=[dict(key='value_attr', label='Label or value attribute (optional, e.g. Label = Au; Au, Cu)', type='field', required=False),
                     dict(key='positive_classes', label='Keep records with these labels (empty = gold labels, else all)',
                          type='text', required=False),
                     dict(key='value_type', label='Type of values (auto = detected)', type='choice', required=False,
                          default='auto', choices=['auto', 'numeric', 'integer', 'ordinal', 'categorical', 'multi-categorical']),
                     dict(key='cutoff', label='Cutoff for numeric values (0 = keep all)', type='number', required=False, default=0.0)],
         derives='Never used to fit: an independent check of whether the inferred source zones and the plausibility '
                 'prior find known hard-rock gold.', fallback='The source zones are then checked only against the samples.'),
    dict(key='zones', label='Known mineralised zones (polygons, optional)', kind='vector', geometry=POLYGON,
         required=False, multi=True, attributes=[dict(key='value_attr', label='Filter attribute (optional)', type='field', required=False),
                                                  dict(key='filter_value', label='Keep features where attribute equals', type='text', required=False)],
         derives='As known occurrences: an independent check only.', fallback='Optional.'),
]

ST_PARAMETERS = [
    dict(key='epsg', group='Grid and CRS', label='Projected CRS (EPSG code, metres)', type='int', default=0,
         help='0 = take it from the layers.'),
    dict(key='cell', group='Grid and CRS', label='Cell size (m)', type='float', default=25.0, min=2, max=500),
    dict(key='fill', group='Grid and CRS', label='Blank-cell fill value', type='float', default=9999.0),
    dict(key='catchment_buffer_m', group='Grid and CRS', label='Catchment buffer around the area of interest (m)',
         type='float', default=2000.0, min=0,
         help='The grid reaches this far beyond the boundary and the samples (within the terrain layer) so the catchment of '
              'every drainage sample is complete. Samples whose catchment reaches the edge of the terrain are flagged.'),
    dict(key='stream_burn_m', group='Terrain and drainage', label='Stream burning depth (m)', type='float', default=2.0, min=0),
    dict(key='stream_threshold_ha', group='Terrain and drainage', label='Channel threshold (contributing area, ha)',
         type='float', default=10.0, min=0.1),
    dict(key='snap_m', group='Terrain and drainage', label='Snap drainage samples to the channel within (m)', type='float',
         default=75.0, min=0,
         help='A stream-sediment, concentrate or placer sample that is not on a derived channel is moved to the nearest '
              'channel cell within this distance (ties go to the larger catchment), so it drains the catchment it was '
              'taken from. Samples already on a channel stay where they are.'),
    dict(key='theta_ref', group='Terrain and drainage', label='Reference concavity for ksn and chi', type='float',
         default=0.45, min=0.1, max=1.0,
         help='Normalised channel steepness ksn = S x A^theta (Wobus et al. 2006); published central values are about '
              '0.42-0.5.'),
    dict(key='ksn_smooth_m', group='Terrain and drainage', label='Channel smoothing length for slope and ksn (m)',
         type='float', default=300.0, min=0),
    dict(key='valley_hand_m', group='Terrain and drainage', label='Valley-floor height above drainage (m)', type='float',
         default=3.0, min=0),
    dict(key='valley_radius_m', group='Terrain and drainage', label='Radius for valley-floor width (m)', type='float',
         default=150.0, min=10),
    dict(key='test_variants', group='Unmixing model', label='Test transport and erosion variants against the data',
         type='bool', default=True,
         help='The conservative-mixing model with uniform erosion (Hawkes 1976; Lipp et al. 2021) is the default. '
              'Grain loss along the way (particulate gold), erosion weighted by slope, trap efficiency at the sample '
              'and soil transport lengths are adopted only when they predict held-out samples significantly better.'),
    dict(key='transport_km', group='Unmixing model', label='Grain-loss lengths tested for particulate gold (km)', type='text',
         default='1,3,10'),
    dict(key='soil_transport_m', group='Unmixing model', label='Downslope transport lengths tested for soil (m)',
         type='text', default='50,100,200,400'),
    dict(key='adopt_alpha', group='Unmixing model', label='Significance level for adopting a variant', type='float',
         default=0.05, min=0.001, max=0.5),
    dict(key='adopt_gain', group='Unmixing model', label='Smallest error reduction for adopting a variant', type='float',
         default=0.05, min=0, max=0.9, help='0.05 = the median held-out error must fall by at least 5%.'),
    dict(key='cv_folds', group='Unmixing model', label='Cross-validation folds (0 = leave-one-out up to 60 samples, else 10)',
         type='int', default=0, min=0, max=50),
    dict(key='max_units', group='Unmixing model', label='Largest number of soil source blocks', type='int', default=1200,
         min=50, max=4000, help='Soil and in-place data are unmixed on blocks of cells; the block size is chosen to stay under this.'),
    dict(key='bootstrap', group='Uncertainty', label='Bootstrap inversions', type='int', default=100, min=10, max=1000,
         help='The samples are perturbed by the held-out error and unmixed again: the spread gives the 5-95% range and '
              'the probability that each source unit exceeds the anomalous threshold.'),
    dict(key='recovery_tests', group='Uncertainty', label='Point-spread recovery tests (source units)', type='int',
         default=150, min=0, max=2000,
         help='A synthetic source is placed in a unit, the samples it would produce are computed with the model and the '
              'measured noise, and the inversion is asked to find it again: the hit rate shows which units the sampling '
              'can resolve.'),
    dict(key='prior_use', group='Geological plausibility', label='Use the hard-rock plausibility to place sources',
         type='choice', default='auto', choices=['auto', 'on', 'off'],
         help='auto: on, unless the known occurrences (at least 3) show it makes the source-likelihood map worse. The '
              'samples decide which catchment holds a source; the plausibility decides where in it.'),
    dict(key='complexity_radius_m', group='Geological plausibility', label='Radius for structural density, contact density and diversity (m)',
         type='float', default=500.0, min=50),
    dict(key='regional_window_m', group='Geological plausibility', label='Regional topographic position window (m)',
         type='float', default=1000.0, min=100),
    dict(key='structure_scale_m', group='Geological plausibility', label='Structure proximity scale (m)', type='float',
         default=250.0, min=10),
    dict(key='structure_bands', group='Geological plausibility', label='Structure distance bands (m)', type='text',
         default='50,100,250,500,1000'),
    dict(key='terrain_low_pct', group='Geological plausibility', label='Low-terrain limit (terrain-index percentile)',
         type='float', default=33.0, min=0, max=90),
    dict(key='terrain_high_pct', group='Geological plausibility', label='High-terrain limit (terrain-index percentile)',
         type='float', default=67.0, min=5, max=99),
    dict(key='gold_transport_km', group='Pathway and trap', label='Placer supply decay length (km)', type='float',
         default=3.0, min=0.1,
         help='Gold supplied by an inferred source is routed downstream and attenuated as exp(-distance / length) to '
              'give the placer supply, unless the data chose a grain-loss length. Checked against placer samples when '
              'there are any.'),
    dict(key='zone_share', group='Pathway and trap', label='Source zones: share of the sampled area (%)', type='float',
         default=5.0, min=0.5, max=30),
    dict(key='followup_zones', group='Follow-up sampling', label='Source zones to plan follow-up for', type='int',
         default=10, min=1, max=50),
    dict(key='followup_sites', group='Follow-up sampling', label='New sites per zone', type='int', default=2, min=1, max=6),
    dict(key='hybrid', group='Hybrid model', label='Hybrid: weights of evidence + evidential belief + metaheuristics',
         type='bool', default=True,
         help='Learns from the ground the samples see how the gold relates to the geology (weights of evidence and '
              'Dempster-Shafer belief functions, trained on the unmixing\'s probabilities), combines it with the unmixing '
              'and the plausibility, and lets metaheuristic optimisers tune the weights, the reliability of every '
              'evidence layer and the block size on held-out samples (nested spatial-block cross-validation).'),
    dict(key='hybrid_optimisers', group='Hybrid model', label='Optimisers that compete', type='text',
         default='DE,PSO,GA,Wildcat,DogMating',
         help='DE differential evolution, PSO particle swarm, GA genetic algorithm, Wildcat, DogMating. The one with the '
              'best cross-validated correlation is used, fold by fold and for the final map.'),
    dict(key='hybrid_objective', group='Hybrid model', label='What the optimiser maximises on held-out samples',
         type='choice', default='blend', choices=['blend', 'anomaly', 'spearman'],
         help='spearman: rank correlation with every measured value (rewards explaining the background too); anomaly: '
              'rank-biserial correlation with the anomalous samples (above the threshold), the ones that point to a '
              'source; blend (default): the mean of the two.'),
    dict(key='hybrid_budget', group='Hybrid model', label='Evaluations per optimiser run', type='int', default=120,
         min=20, max=3000),
    dict(key='hybrid_folds', group='Hybrid model', label='Spatial-block folds (outer cross-validation)', type='int',
         default=5, min=3, max=10),
    dict(key='hybrid_blocks', group='Hybrid model', label='Block counts the optimiser may choose (n x n blocks)', type='text',
         default='auto',
         help='auto = 1, 2, 3, 4 or 6 square blocks along the longer side of the area (a long area gets fewer squares '
              'across its short side; every block and subzone is a square, also at the edge). Each block learns its own '
              'evidence weights, pulled to the whole area\'s where it has few samples. 1 = one model for the whole area. '
              'The optimiser picks the count.'),
    dict(key='hybrid_min_block_samples', group='Hybrid model', label='Samples a block needs to count as informed',
         type='int', default=12, min=3, max=200,
         help='A split into n x n blocks is offered only if at least two blocks hold this many samples. The same '
              'number decides where an adaptive subzone may split again.'),
    dict(key='hybrid_adaptive_depth', group='Hybrid model', label='Adaptive subzones: deepest split (0 = off)',
         type='int', default=4, min=0, max=6,
         help='Besides the n x n grids, the optimiser may choose adaptive subzones: the area is cut into quarters, '
              'and a quarter is cut again only where at least two of its quarters hold enough samples (above), or one holds twice that. Dense '
              'ground gets small subzones, sparse ground stays in larger ones. Each subzone learns its own evidence '
              'weights, pulled first to its parent zone, then to the whole area. Depth 4 allows subzones 1/16 of the '
              'area side.'),
    dict(key='hybrid_minutes', group='Hybrid model', label='Time limit for the optimisation (minutes)', type='float',
         default=10.0, min=0.5, max=240),
    dict(key='hybrid_tile_m', group='Hybrid model', label='Shapefile tile size (m, 0 = automatic)', type='float',
         default=0.0, min=0,
         help='The hybrid map is also written as square polygon tiles (shapefile). Automatic: the cell size, or a '
              'multiple of it that keeps the file under the tile limit.'),
    dict(key='hybrid_max_tiles', group='Hybrid model', label='Largest number of shapefile tiles (automatic size)',
         type='int', default=60000, min=1000, max=500000),
    dict(key='aggregator', group='Boolean aggregator (hard-rock x tracing)',
         label='Boolean aggregator: overlay the hard-rock prospectivity with the tracing result', type='bool', default=True,
         help='Runs when the project has a "Hard-rock result" layer (send a finished hard-rock run here, or upload its '
              'prospectivity.tif). Cells where the hard-rock map is medium-high AND the tracing gives medium-high '
              'source confidence are concordant; their confidence (weights of evidence + belief functions with the '
              'contact-proximity halo) is written to GeoTIFF and shapefile.'),
    dict(key='agg_thresholds', group='Boolean aggregator (hard-rock x tracing)', label='Medium / high limits',
         type='choice', default='optimise', choices=['optimise', 'fixed'],
         help='optimise: the percentile limits of both maps are searched (every pair on a 5-percentile grid) for the '
              'largest studentised contrast of the concordant zone against the known occurrences, checked by '
              'leave-one-out; fixed (or fewer than 3 occurrences): the limits below.'),
    dict(key='agg_medium_pct', group='Boolean aggregator (hard-rock x tracing)', label='Fixed medium limit (percentile of each map)',
         type='float', default=75.0, min=1, max=99),
    dict(key='agg_high_pct', group='Boolean aggregator (hard-rock x tracing)', label='Fixed high limit (percentile of each map)',
         type='float', default=90.0, min=1, max=99.9),
    dict(key='agg_min_pct', group='Boolean aggregator (hard-rock x tracing)', label='Lowest medium limit the search may choose',
         type='float', default=50.0, min=1, max=95),
    dict(key='agg_halo_buffers', group='Boolean aggregator (hard-rock x tracing)',
         label='Contact-proximity buffers tested for primary haloes (m)', type='text', default='50,100,150,250,400,600,1000',
         help='Each width is scored by the weights-of-evidence contrast of the occurrences inside it; the best supported '
              'width becomes the halo buffer around lithological contacts.'),
    dict(key='agg_halo_default_m', group='Boolean aggregator (hard-rock x tracing)',
         label='Halo buffer when the occurrences cannot choose (m)', type='float', default=250.0, min=10),
    dict(key='agg_max_tiles', group='Boolean aggregator (hard-rock x tracing)',
         label='Largest number of shapefile tiles (automatic size)', type='int', default=60000, min=1000, max=500000),
    dict(key='write_report', group='Outputs', label='Write PDF and Word reports', type='bool', default=True),
    dict(key='seed', group='Execution', label='Random seed', type='int', default=2026),
]

ST_HR_SLOT = dict(key='hr_result', label='Hard-rock result (prospectivity raster, for the Boolean aggregator)', kind='raster',
                  geometry=RASTER, required=False, attributes=[],
                  derives='The prospectivity percentile map of a Hard Rock Gold Prospectivity run. The Boolean aggregator '
                          'overlays it with the tracing result: cells where both are medium-high are concordant. Filled by '
                          '"Send to Source-Pathway-Trap" on a finished hard-rock run (which also brings its out-of-fold '
                          'training cells, so the hard-rock map is not scored on the points it was trained on).',
                  fallback='The Boolean aggregator is skipped.')

ST_PRESETS = {
    'Quick': dict(bootstrap=30, recovery_tests=40, hybrid_budget=50, hybrid_minutes=3, help='A first look in a few minutes.'),
    'Standard': dict(bootstrap=100, recovery_tests=150, hybrid_budget=120, hybrid_minutes=10,
                     help='Sound uncertainty and resolution for most surveys.'),
    'Thorough': dict(bootstrap=400, recovery_tests=600, hybrid_budget=400, hybrid_minutes=45,
                     help='Tighter uncertainty bands, a full resolution test and a longer optimiser search.'),
}


def _st_view(v):
    v.MODULE_NAME, v.MODULE_SLUG = ST_MODULE_NAME, ST_MODULE_SLUG
    v.INPUT_SLOTS = _merged(INPUT_SLOTS, _ST_INPUT) + [ST_PRIOR_SLOT, ST_HR_SLOT]
    v.TARGET_SLOTS = ST_TARGET_SLOTS
    v.PARAMETERS = ST_PARAMETERS
    v.PRESETS = ST_PRESETS
    v.DATA_TYPES = DATA_TYPES
