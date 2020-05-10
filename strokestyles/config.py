''' Global strokestyles paramters
'''

import autograff.utils as utils

cfg = lambda : None

# Global
cfg.debug_draw = False

# Outline analysis
cfg.shape_size = 150
cfg.vma_thresh = 1
cfg.smoothing = 0.5
cfg.max_radius_height_ratio = 2.
cfg.feature_saliency_thresh = 5e-3 
cfg.compute_CSF_axes = False
cfg.num_sym_passes = 2

# Feature skeleton
cfg.concavity_influence_k = 0.9 #0.5 # <- concavity influence curve spread
                                     # Determines minimum influence of a concavity on a fork. 0.5 is quite low, and misdetects some Y-junctions
                                     # 0.9 maybe better? (Setting for Adobe Bengali Bold)
# Note, the following is NOT robust to scaling. See for example cola.svg vs loop-1.svg (data/svg folder)
# Need to find a better solution, probably a multiple of the sampling distance? although that would also vary with scale
cfg.tangent_sleeve_tolerance = 0.5

# Stroke decomposition
cfg.morpho_ball_threshold = 0.2 #0.2     # <- branch saliency histogram 'ball' term, under which a junction must be morphological
cfg.branch_saliency_thresh = 0.5
cfg.branch_saliency_lambda = 0.5 
cfg.nested_branch_saliency = False  # <- If true, saliency takes into consideration separation of T-junctions
cfg.T_junction_thresh = 0.2 
cfg.blunt_tip_thresh = 0.5 
cfg.shortcut_weight = 2.
cfg.locally_convex_thresh = 15    # <- Degrees, allowed tolerance for bisectors in corner Gestalt comp. and local convexity pruning
cfg.max_radius_multiplier = 3       # <- maximum allowed distance between forks to construct a split, as a multiple of max MA radius
cfg.min_split_concavity_saliency = 1e-8     # REMOVE ME
cfg.min_crossing_concavity_saliency = 0.001 # REMOVE ME
cfg.crossing_association = 0.11 #0.15 # 0.11 #15     # 
cfg.max_crossing_angle = 70.        # <- Maximum allowed angle between two splits to construct a crossing
cfg.Y_junction_saliency_thresh = 0.05 # <- Minnimum saliency of a concavity to create a Y-junction
cfg.allow_nested_elbows = False     # <- If true, elbows can be nested (e.g. in a letter K)

# Junction parsing
cfg.ligature_intersection_reg = 0.2
cfg.elbow_intersection_reg = 0.1 #01

cfg.loaded = False

def setup_cfg(args_cfg, json_input=None):
    """Sets up configuration given parsed arguments and optional json input
    """    
    for key, val in args_cfg.__dict__.items():
        cfg.__dict__[key] = val

    cfg.items = []
    cfg.chars = ''
    cfg.char_map = {}

    if json_input is None and '.json' in cfg.input:
        json_input = cfg.input
    
    if json_input is not None: #'.json' in cfg.input:
        print('Loading json input')
        jdata = utils.load_json(json_input )
        # Read font list if present
        if 'input_path' in jdata:
            cfg.input_path = jdata['input_path']
            
        if 'params' in jdata:
            for key, val in jdata['params'].items():
                if key in cfg.__dict__:
                    cfg.__dict__[key] = val

        if 'chars' in jdata:
            cfg.chars = jdata['chars']

        if 'items' in jdata: 
            cfg.items = jdata['items']

        if 'char_map' in jdata:
            cfg.char_map = jdata['char_map']
    else:
        cfg.input_path = cfg.input
        
    if 'only' in cfg.__dict__ and cfg.only:
        cfg.items = [cfg.only]
    if 'with_chars' in cfg.__dict__ and cfg.with_chars:
        cfg.chars = cfg.with_chars
#endf

