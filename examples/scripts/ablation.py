#%%
from importlib import reload
import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt

import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geomn
import autograff.utils as utils
import autograff.ttf as ttf
reload(ttf)

import strokestyles.config as config
reload(config)

import strokestyles.common as cmn
reload(cmn)
from strokestyles.common import *

import csfs.path_sym as sym

import csfs.casa as casa
import strokestyles.feature_skeleton as fs
import strokestyles.stroke_decomposition as sd
import strokestyles.stroke_areas as sa
import strokestyles.glyph_export as ge

reload(ge)
reload(sa)
reload(utils)
reload(sym)
reload(casa)
reload(fs)
reload(sd)
reload(plut)

# Common argument parsing
import global_args
reload(global_args)

plut.set_theme()

def save_datastore(path):
    sd.datastore_train.save(path)

def run(remove_terms=[]):
    cfg = config.cfg
    # cfg.stop_at_junctions = False
    casa.cfg.feature_saliency_thresh = 0 #1e-20
    casa.cfg.max_radius_height_ratio = 0.15 #3
    cfg.join_elbows = False
    cfg.remove_terms = remove_terms
    # cfg.start_from = "BSTHebrew" #InputSerif Light"
    cfg.debug_area_faces = False
    # cfg.T_junction_weight = 1.1
    # cfg.Y_junction_weight = 0.95
    # cfg.null_junction_weight = 1
    # junction labelling data
    sd_data = FontDataSource(os.path.join(cfg.output, 'data/labelling'), 'sd')
    # output images
    img_output_dir = utils.create_dir(os.path.join(cfg.output, 'images/labelling')) 
    # glyph (json) directory
    glyph_dir = utils.create_dir(os.path.join(cfg.output, 'data/glyphs'))

    if cfg.type == 'svg':
        src = SvgIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    elif cfg.type == 'struct':
        src = ShapeStructureIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    else:
        src = FontIterator(cfg.input_path)
        iterator = src.iterate(fonts=cfg.items, chars=cfg.chars,
                               char_map=cfg.char_map, size=cfg.shape_size)


    if False: #sd.cfg.training_path:
        print('Using model: ' + sd.cfg.junction_model)
        print('model path: ' + sd.cfg.training_path)
        sd.datastore.load(sd.cfg.training_path, sd.cfg.junction_model)

    def junction_labelling(gp, S, name, char, glyph_data):
        ''' Callback from GridPlot'''


        config.restore_params()
        if name in cfg.font_params:
            config.params_from_entry(cfg.font_params[name])

        # CSFs
        with perf_timer('Skeletonization and features') as tt:
            MA, exterior_MA, features = casa.compute_skeleton_and_features(S)
        gp.add_timing(tt.name, tt.elapsed)

        # FeatureSkeleton
        with perf_timer('Computing feature skeleton:')  as tt:
            fskel = fs.FeatureSkeleton(S, MA, exterior_MA, glyph_data)
        gp.add_timing(tt.name, tt.elapsed)
        
        # Labelling
        with perf_timer('Junction labelling:') as tt:
            Sd = sd.StrokeDecomposition(fskel)

            Sd.label_junctions()
        gp.add_timing(tt.name, tt.elapsed)


        # # Draw Strokes
        gp.begin_draw('Sd')
        title = ''
        for term in remove_terms:
            title += term + ' '
        plt.title(title)
        #plt.title(name + ' ' + char)
        #Sd.draw_shape_and_skeleton(draw_forks=False, draw_spokes=False, draw_features=False, skel_alpha=0.25)
        #Sd.paths.draw_paths(Sd, alpha=0.5, linewidth=0.5, path_smooth=4)

        plut.fill_shape(Sd.shape, plut.colors.cyan)
        Sd.paths.draw_paths(Sd, alpha=0.4, linewidth=0.5, path_smooth=4, color=np.zeros(3), strokecolor='w')

        gp.end_draw()
    #endf
    #
    # Kegger B - null, Kegger M - null, Impact M, HeavyHeap-Regular R is a mess
    #
    print("Running label junctions")
    gp = GridPlot(iterator, junction_labelling, figsize=(1.5,1.5), max_cols=3)
    save_path = ''
    if cfg.save_figures:
        save_path = img_output_dir
    gp.run(save_path, cfg.start_from)

if __name__ == '__main__':
    # global_args.parse('./hanzi_debug_test.json')
    # global_args.parse('./hanzi_train.json')
    # global_args.parse('./svg_test.json')
    global_args.parse('./fonts_ablation.json')
    # global_args.parse('./fonts_train.json')
    # global_args.parse('./fonts.json')
    # global_args.parse('./silhouettes.json')
    # global_args.parse('./fonts_test.json')
    # KEGGER B : CT,CY + SHAPE
    term_list = [[],
                 ['cover'],
             ['shape'],
             ['alpha'],
             ['split_gc'],
             ['CT', 'CY']]

    term_list = [[],['CT', 'CY']] # Impact R
    term_list = [['shape']] # Impact R


    for remove_terms in term_list:
        run(remove_terms)
    print('---done')
#%%
