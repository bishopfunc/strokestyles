''' Global strokestyles paramters
'''
import os
import autograff.utils as utils
import csfs.config as csfconfig
import numpy as np
import pdb

cfg = lambda : None

# Global
cfg.debug_draw = False
cfg.verbose = False

# Reference input height, assuming a sampling interval of length 1
cfg.shape_size = 150

cfg.use_ag_planar = False # If true, uses cautograff planar map. CGAL otherwise (one breaks in some cases, the other in other cases)

cfg.voronoi_thresh = 0.03 #0.06 # 0.5/1000

# Feature skeleton
cfg.concavity_influence_k = 0.9 #0.5 # <- concavity influence curve spread
                                     # Determines minimum influence of a concavity on a fork. 0.5 is quite low, and misdetects some Y-junctions
                                     # 0.9 maybe better? (Setting for Adobe Bengali Bold)
# Note, the following is NOT robust to scaling. See for example cola.svg vs loop-1.svg (data/svg folder)
# Need to find a better solution, probably a multiple of the sampling distance? although that would also vary with scale
#cfg.tangent_sleeve_tolerance = 0.5
cfg.tangent_sleeve_tolerance = 0.1 # 0.3 #0.1 #1 #3 # 0.15 #2

# cfg.junction_priors = [ 0.95, # null
#                         1.,   # blunt
#                         1.,   # Y
#                         1.1,  # L,
#                         1.2]  # T # Hanzi

# cfg.junction_priors = [ 0.95, # null
#                         1.,   # blunt
#                         1.,   # Y
#                         1.15,  # L,
#                         1.2]  # T # Hanzi

# cfg.junction_priors = [ 0.95, # null
#                         1.,   # blunt
#                         1.,   # Y
#                         1.15,  # L,
#                         1.1]  # T # Hanzi

cfg.junction_priors = [ 0.95, # null
                        1.,   # blunt
                        1.,   # Y
                        1.0,  # L,
                        1.1]  # T

cfg.casa_has_flexures = False

# Stroke decomposition
cfg.branch_saliency_thresh = 2.7 #2.0 #0.65 #7 #<- was 0.5
cfg.lower_branch_saliency_bound = 1.4 #1.5 #1.5 #1.6 #cfg.branch_saliency_thresh #0.2 #5 #2 #1 #0.2 #2 #1 #2

cfg.shortcut_weight = 2. #1. #1 #0.5 # 1 #2.
cfg.locally_convex_thresh = 15 #15    # <- Degrees, allowed tolerance for bisectors in corner Gestalt comp. and local convexity pruning
cfg.max_radius_multiplier = 4       # <- maximum allowed distance between forks to construct a split, as a multiple of max MA radius
cfg.min_crossing_concavity_saliency = 0.001 # REMOVE ME
#
cfg.crossing_association = 0.15 #0.2 #0.2 #0.2 #5 # 0.12 # 0.15 #0.11 #0.15 # 0.11 #15     #
cfg.max_crossing_angle = 70.        # <- Maximum allowed angle between two splits to construct a crossing

# Stroke path smothing
cfg.path_sample_smooth = 0 #50 # 0.1 #2 #100 #50 #50 # spline smoothing coefficient for constructing paths
cfg.adjusted_weight = 0.1 # weight for adjusted spine positions

cfg.junction_association_weight = 1 #1 #0.75 # 1 #0.2 #4 #0.3 #3 #0.5 # 0.25 # Weight of the the smoothing term when detecting topological junctions
cfg.distance_falloff = 20 # Distance falloff term for exponential chamfer distance

# branching curvature radius weights (Host, protruding)
cfg.branching_junction_weights = [0.7, 0.3]

# Concavity term
cfg.concavity_simplex_alpha = 1.3 # Highest value for Dirichlet parameters

#cfg.T_junction_saliency_thresh = 0.0 # Optional saliency threshold for T-junctions (DISABLED)
cfg.branch_saliency_weight = 1 #0.75 # Test deprecated
cfg.combined_alpha_func = np.min #np.mean #min does not work, see Kazuraki test chars

# Data term
cfg.junction_model = 'random_forest'
cfg.model_path = ''
cfg.predict_weight = 1.75

# Junction type weights (lower value reduces likelihood of match)
cfg.T_junction_weight = 1.0
cfg.Y_junction_weight = 1.0
cfg.null_junction_weight = 0.95 #0.95 # Check Regensburg F,R, for examples where the weight is useful.

cfg.remove_terms = {} # Remove terms from other junction score, for ablation

# Join elbows into single stroke
cfg.join_elbows = False

cfg.loaded = False


cfg.stored_params = {}
cfg.csf_stored_params = {}
cfg.font_params = {}

def params_from_entry(entry):
    print('Setting font specific params')
    for key, val in entry.items():
        # if not key in cfg.__dict__:
        #     print(f'{key} not in params')
        #     continue
        if key in cfg.__dict__:

            if not key in cfg.stored_params:
                cfg.stored_params[key] = cfg.__dict__[key]
            cfg.__dict__[key] = val
            print(f'setting: {key}={val}')
        if key in csfconfig.cfg.__dict__:
            if not key in cfg.csf_stored_params:
                cfg.csf_stored_params[key] = csfconfig.cfg.__dict__[key]
            csfconfig.cfg.__dict__[key] = val
            print(f'csfs: setting: {key}={val}')

def restore_params():
    if cfg.stored_params:
        print('Restoring parameters')
    for key, val in cfg.stored_params.items():
        print(f'{key}={val}')
        cfg.__dict__[key] = val
    cfg.stored_params = {}


def setup_cfg_params(params):
    #pdb.set_trace()
    for key, val in params.items():
        if key in cfg.__dict__:
            cfg.__dict__[key] = val
        if key in csfconfig.cfg.__dict__:
            #pdb.set_trace()
            csfconfig.cfg.__dict__[key] = val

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
        if 'output_path' in jdata:
            cfg.output = os.path.expanduser(jdata['output_path'])
        if 'input_path' in jdata:
            cfg.input_path = os.path.expanduser(jdata['input_path'])
        if 'params' in jdata:
            setup_cfg_params(jdata['params'])
            # for key, val in jdata['params'].items():
            #     if key in cfg.__dict__:
            #         cfg.__dict__[key] = val

        if 'chars' in jdata:
            cfg.chars = jdata['chars']

        if 'items' in jdata: 
            cfg.items = jdata['items']

        if 'char_map' in jdata:
            cfg.char_map = jdata['char_map']

        if 'font_params' in jdata:
            cfg.font_params = jdata['font_params']
    else:
        path = os.path.expanduser(cfg.input)
        cfg.save_figures = False
        if '.svg' in path:
            cfg.type = 'svg'
            cfg.input_path = utils.dirname(path)
            cfg.items = [utils.filename_without_ext(utils.filename(path))]


    if 'only' in cfg.__dict__ and cfg.only:
        cfg.items = [cfg.only]
    if 'with_chars' in cfg.__dict__ and cfg.with_chars:
        cfg.chars = cfg.with_chars

#endf

