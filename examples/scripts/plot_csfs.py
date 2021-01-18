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
import strokestyles.junction_parsing as jp
reload(jp)

from autograff.geom.shapely_wrap import parallel_offset


# Common argument parsing
import global_args
reload(global_args)

def draw_CSFs(features, closed=True, only=[], draw_axis=False):
    signs = [-1, 1]
    for i, f in enumerate(features): #f in features:
        #vma.draw_skeleton(CSF['MA'])
        if only and i not in only:
            continue
        

        contact = f.contact
        offset = signs[i%2]*14.
        clr_ind = i
        if only:
            clr_ind = [0,2,1][i]
            
        clr = plut.default_color(clr_ind)
        
        if draw_axis:
            vma.draw_skeleton(f.MA, clr=clr)
            if not only:
                plut.draw_line(f.center, f.pos, clr, linewidth=0.5, linestyle=':')
        
        if not only or i in only: #only < 0 or i == only:
            plut.fill_circle(f.center, f.r, clr, alpha=0.15)
            plut.stroke_circle(f.center, f.r, clr, linewidth=0.25)
            if draw_axis:
                plut.draw_line(f.center, contact[:,0], np.ones(3)*0.5, linewidth=0.5, linestyle=':')
                plut.draw_line(f.center, contact[:,-1], np.ones(3)*0.5, linewidth=0.5, linestyle=':')
            plut.fill_circle(f.center, 2, 'k')
            
            left = parallel_offset(f.support[0], offset)
            #pdb.set_trace()
            right = parallel_offset(f.support[1], offset)
            contact = parallel_offset(f.contact, offset)
            plut.fill_circle(f.pos, 10, 'r', zorder=1000)
            if type(left)==list:
                left = np.hstack(left)
            if type(right)==list:
                right = np.hstack(right)
            if type(contact)==list:
                contact = np.hstack(contact)
                
            if i == 2 and not only:
                left = left[:,:-2] #:-3]
                right = right[:,2
                              :]
            plut.stroke_poly(left, clr, closed=False, linewidth=1.5, alpha=0.5)
            plut.stroke_poly(right, clr, closed=False, linewidth=1.5, alpha=0.5)
            plut.stroke_poly(contact, clr, closed=False, linewidth=1., linestyle=':')
            
        plut.stroke_poly(contact, 'k', closed=False, linewidth=2.)
    
    
def run():
    cfg = config.cfg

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
        
        with perf_timer('Skeletonization and features') as tt:
            MA, exterior_MA, features = casa.compute_skeleton_and_features(S)
        gp.add_timing(tt.name, tt.elapsed)
        
        # # Draw CSFs
        gp.begin_draw('MA')
        casa.draw_shape(S)
        casa.draw_skeleton(MA, 'b', linewidth=0.5)
        casa.draw_skeleton(exterior_MA, 'r', linewidth=0.5)
        gp.end_draw()

        with perf_timer('Computing feature skeleton:')  as tt:
            fskel = fs.FeatureSkeleton(S, MA, exterior_MA, glyph_data)
        gp.add_timing(tt.name, tt.elapsed)

        gp.begin_draw('CSFs')
        casa.draw_shape(S)
        casa.draw_skeleton(fskel.MA, 'b', linewidth=0.5)
        casa.draw_skeleton(fskel.exterior_MA, 'r', linewidth=0.5)
        draw_CSFs(fskel.features)
        gp.end_draw()
    #endf

    print("Running draw csfs")
    gp = GridPlot(iterator, plot_csfs, figsize=(4,4))
    save_path = ''
    if cfg.save_figures:
        save_path = img_output_dir
    gp.run(save_path, cfg.start_from)

if __name__ == '__main__':
    global_args.parse('./fonts_debug.json')
    run()
    

# %%
