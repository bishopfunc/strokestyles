#%%
from importlib import reload
import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt

# Add module paths, modify module_paths.py to adjust 
import module_paths

import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
reload(utils)


import strokestyles.config as config
reload(config)

import strokestyles.common as cmn
reload(cmn)
from strokestyles.common import *
import autograff.symmetry.path_sym as sym
reload(sym)
import strokestyles.outline_analysis as oa
reload(oa)
import strokestyles.feature_skeleton as fs
reload(fs)
import strokestyles.stroke_decomposition as sd
reload(sd)
import strokestyles.junction_parsing as jp
reload(jp)

# Common argument parsing
import global_args
reload(global_args)

def run():
    cfg = config.cfg

    # junction labelling data
    sd_data = FontDataSource(os.path.join(cfg.output, 'data/labelling'), 'sd')
    # output images
    img_output_dir = utils.create_dir(os.path.join(cfg.output, 'images/labelling')) 

    if cfg.type == 'svg':
        src = SvgIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    elif cfg.type == 'struct':
        src = ShapeStructureIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    else:
        src = FontIterator(cfg.input_path)
        iterator = src.iterate(fonts=cfg.items, chars=cfg.chars, char_map=cfg.char_map, size=cfg.shape_size)
        
    def junction_labelling(gp, S, name, char, glyph_data):
        ''' Callback from GridPlot'''
        
        # # Draw CSFs
        # gp.begin_draw('CSFs')
        # plut.stroke_shape(S, 'k')
        # #fs.draw_forks_and_bisectors(fskel)
        # gp.end_draw()
        # return
    
        # CSFs
        with perf_timer('Skeletonization and features') as tt:
            MA, exterior_MA = oa.compute_skeleton_and_features(S)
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

        # # Draw CSFs
        gp.begin_draw('CSFs')
        oa.draw_shape_and_skeleton(MA, draw_spokes=False, convexities=True)
        fs.draw_forks_and_bisectors(fskel)
        gp.end_draw()

        # Draw splits
        gp.begin_draw('splits')
        Sd.draw_shape_and_skeleton(draw_forks=False)
        sd.plot_edges(Sd.fskel, Sd.selected_splits)
        gp.end_draw()

        # # Draw labelling
        gp.begin_draw('Sd')
        Sd.draw_shape_and_skeleton(draw_forks=False)
        Sd.grouper.draw_groups(Sd, alpha=0.5)
        Sd.draw_junctions()
        gp.end_draw()

        # Save
        if cfg.save_data:
            sd_data.add_entry(Sd, name, char)
    #endf

    print("Running label junctions")
    gp = GridPlot(iterator, junction_labelling)
    save_path = ''
    if cfg.save_figures:
        save_path = img_output_dir
    gp.run(save_path, cfg.start_from)

if __name__ == '__main__':
    global_args.parse()
    run()


# %%
