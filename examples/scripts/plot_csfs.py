#%%
from importlib import reload
import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt

import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
import csfs.voronoi_skeleton as vma
reload(utils)

import strokestyles.config as config
reload(config)

import strokestyles.common as cmn
reload(cmn)
from strokestyles.common import *
import csfs.path_sym as sym
reload(sym)
import csfs.casa as casa
reload(casa)
import strokestyles.feature_skeleton as fs
reload(fs)
import strokestyles.stroke_decomposition as sd
reload(sd)



# Common argument parsing
import global_args
reload(global_args)

only_concave = False

def draw_CSFs(features, closed=True, only=[], draw_axis=False):
    signs = [-1, 1]
    for i, f in enumerate(features): #f in features:
        #vma.draw_skeleton(CSF['MA'])
        if only and i not in only:
            continue

        if only_concave and f.sign >= 0:
            continue

        offset = signs[i%2]*14.
        clr_ind = i
        if only:
            clr_ind = [0,2,1][i]
        clr = plut.default_color(clr_ind)

        casa.draw_CSF(f, clr, offset=offset, linewidth=1, draw_axis=False, draw_area=False)

def draw_saliencies(features, closed=True, only=[], draw_axis=False):
    signs = [-1, 1]
    for i, f in enumerate(features): #f in features:
        #vma.draw_skeleton(CSF['MA'])
        if only and i not in only:
            continue

        if only_concave and f.sign >= 0:
            continue

        plut.fill_poly(f.area, plut.cmap(f.saliency), alpha=0.25)
        plut.fill_circle(f.pos, 10, plut.cmap(f.saliency)) #, alpha=alpha)
        plt.text(*(f.pos+[20,-6]), '$%.4f$'%(f.saliency), fontsize=4, color='k')

def run():
    cfg = config.cfg
    casa.cfg.compute_CSF_axes = False
    casa.cfg.anchor_expansion_tol = 0
    casa.cfg.vma_thresh = 0.5
    casa.cfg.merge_thresh = 0.98
    casa.cfg.feature_saliency_thresh = 0 #1e-20


    # junction labelling data
    sd_data = FontDataSource(os.path.join(cfg.output, 'data/labelling'), 'sd')
    # output images
    img_output_dir = utils.create_dir(os.path.join(cfg.output, 'images/csfs')) 

    if cfg.type == 'svg':
        src = SvgIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    elif cfg.type == 'struct':
        src = ShapeStructureIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    else:
        src = FontIterator(cfg.input_path)
        iterator = src.iterate(fonts=cfg.items, chars=cfg.chars, char_map=cfg.char_map, size=cfg.shape_size)
        
    def plot_csfs(gp, S, name, char, glyph_data):
        ''' Callback from GridPlot'''
        
        # casa.cfg.feature_saliency_thresh = 0.00
        # # Draw CSFs
        # gp.begin_draw('MA')
        # casa.draw_shape(S)
        # gp.add_timing(tt.name, tt.elapsed)

        # casa.draw_skeleton(MA, 'b', linewidth=0.5)
        # casa.draw_skeleton(exterior_MA, 'r', linewidth=0.5)
        # gp.end_draw()
        with perf_timer('Skeletonization and features') as tt:
            MA, exterior_MA = fs.compute_skeleton_and_features(S)

        with perf_timer('Computing feature skeleton:')  as tt:
            fskel = fs.FeatureSkeleton(S, MA, exterior_MA, glyph_data)
        gp.add_timing(tt.name, tt.elapsed)

        # gp.begin_draw('CSFs')
        # casa.draw_shape(S)
        # casa.draw_skeleton(fskel.MA, 'b', linewidth=0.5)
        # if not only_concave:
        #     casa.draw_skeleton(fskel.exterior_MA, 'r', linewidth=0.5)
        # draw_CSFs(fskel.features)
        # gp.end_draw()           #

        gp.begin_draw('CSF saliency')
        casa.draw_shape(S)
        casa.draw_skeleton(fskel.MA, 'b', linewidth=0.5)
        #if not only_concave:
        #    casa.draw_skeleton(fskel.exterior_MA, 'r', linewidth=0.5)
        #draw_saliencies(fskel.features)
        draw_CSFs(fskel.features)
        gp.end_draw()
    #endf

    print("Running draw csfs")
    gp = GridPlot(iterator, plot_csfs, figsize=(2,2), single_figure=True)
    save_path = ''
    if cfg.save_figures:
        save_path = img_output_dir
    gp.run(save_path, cfg.start_from)

if __name__ == '__main__':
    # global_args.parse('./svg_test.json')
    global_args.parse('./fonts_debug.json')
    # global_args.parse('./silhouettes.json')
    run()
    

# %%
