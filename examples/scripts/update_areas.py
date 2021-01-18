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

reload(sa)
reload(utils)
reload(sym)
reload(casa)
reload(fs)
reload(sd)
reload(jp)
# Common argument parsing
import global_args
reload(global_args)

plut.set_theme()

def run():
    cfg = config.cfg
    #cfg.crossing_association = 10

    # junction labelling data
    sd_data = FontDataSource(os.path.join(cfg.output, 'data/labelling'), 'sd')
    img_output_dir = utils.create_dir(os.path.join(cfg.output, 'images/parsing'))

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

    def process(gp, S, name, char, glyph_data):
        ''' Callback from GridPlot'''
        
        # # Draw CSFs
        # gp.begin_draw('CSFs')
        # plut.stroke_shape(S, 'k')
        # #fs.draw_forks_and_bisectors(fskel)
        # gp.end_draw()
        # return
        Sd = sd_data.load_entry(name, char)

        config.restore_params()
        if name in cfg.font_params:
            config.params_from_entry(cfg.font_params[name])



        gp.begin_draw('Areas')

        plt.title(name + ' ' + char)
        plut.stroke_shape(S, 'k')

        with perf_timer('Areas computation') as tt:
            areas = sa.compute_stroke_areas(Sd)
        Sd.stroke_areas = areas

        for i, area in enumerate(areas):
            #t = np.random.uniform(size=2)*10
            #area = [geom.affine_mul(geom.trans_2d(t), P) for P in area]
            plut.fill_stroke_shape(area, plut.default_color(i), 'b', alpha=0.75)
        gp.end_draw()
        # Save
        if cfg.save_data and areas:
            #pdb.set_trace()
            sd_data.add_entry(Sd, name, char)
    #endfq
    #

    print("Recomputing stroke areas")
    gp = GridPlot(iterator, process, figsize=(2.5,2.5), max_cols=3)
    save_path = '' 
    if cfg.save_figures:
        save_path = img_output_dir
    gp.run(save_path, cfg.start_from)

if __name__ == '__main__':
    global_args.parse('hanzi_debug.json')
    run()

