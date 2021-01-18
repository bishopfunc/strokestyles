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

reload(sa)
reload(utils)
reload(sym)
reload(casa)
reload(fs)
reload(sd)

# Common argument parsing
import global_args
reload(global_args)

plut.set_theme()

def save_datastore(path):
    sd.datastore_gt.save(path)
    
def run():
    cfg = config.cfg
    # cfg.stop_at_junctions = True
    # cfg.crossing_association = 10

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
        iterator = src.iterate(fonts=cfg.items, chars=cfg.chars,
                               char_map=cfg.char_map, size=cfg.shape_size)
        
    def junction_labelling(gp, S, name, char, glyph_data):
        ''' Callback from GridPlot'''
        
        # # Draw CSFs
        # gp.begin_draw('CSFs')
        # plut.stroke_shape(S, 'k')
        # #fs.draw_forks_and_bisectors(fskel)
        # gp.end_draw()
        # return

        config.restore_params()
        if name in cfg.font_params:
            config.params_from_entry(cfg.font_params[name])
        
        
        #sd.datastore.load('./training_data/datastore_histo_sort_5.json', sd.cfg.junction_model)
        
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

        # # Draw CSFs
        gp.begin_draw('CSFs')
        casa.draw_shape_and_skeleton(MA, draw_spokes=False, convexities=True, draw_areas=True)
        fs.draw_forks_and_bisectors(fskel)
        gp.end_draw()
        #pdb.set_trace()
        # Drawq splits
        gp.begin_draw('splits')
        Sd.draw_shape_and_skeleton(draw_forks=False)
        sd.plot_edges(Sd.fskel, Sd.selected_splits)

        # # Draw labelling
        gp.begin_draw('scaffold')
        Sd.draw_shape_and_skeleton(draw_forks=False, draw_spokes=False, draw_features=False, skel_alpha=0.9)
        Sd.paths.draw_scaffold(alpha=0.5, linewidth=1.5)
        fs.draw_forks(Sd.fskel, draw_ids=True)
        #Sd.draw_junctions()
        gp.end_draw()

        # # Draw labelling
        gp.begin_draw('Sd')
        plt.title(name + ' ' + char)
        Sd.draw_shape_and_skeleton(draw_forks=False, draw_spokes=False, draw_features=False, skel_alpha=0.25)
        #Sd.grouper.draw_groups(Sd, alpha=0.5)
        #Sd.paths.draw_scaffold()
        Sd.paths.draw_paths(alpha=0.5, linewidth=1.5, path_smooth=2000)
        Sd.draw_junctions()
        gp.end_draw()
        
        gp.begin_draw('Areas')
        plt.title(name + ' ' + char)
        areas = sa.compute_stroke_areas(Sd)
        Sd.stroke_areas = areas
        plut.stroke_shape(S, 'k')
        for i, area in enumerate(areas):
            plut.fill_shape(area, plut.default_color(i), alpha=0.75)
        gp.end_draw()
        # Save
        if cfg.save_data:

            #pdb.set_trace()
            sd_data.add_entry(Sd, name, char)
    #endfq
    #
    # Kegger B - null, Kegger M - null, Impact M, HeavyHeap-Regular R is a mess
    #
    print("Running label junctions")
    gp = GridPlot(iterator, junction_labelling, figsize=(2.5,2.5), max_cols=3)
    save_path = '' 
    if cfg.save_figures:
        save_path = img_output_dir
    gp.run(save_path, cfg.start_from)

if __name__ == '__main__':
    global_args.parse('./hanzi_debug.json')
    #global_args.parse('./fonts_test.json')
    run()



# %%
reload(plut)
from palettable.colorbrewer.qualitative import Paired_12
from palettable.tableau import ColorBlind_10, BlueRed_12
from palettable.cartocolors.qualitative import Prism_10

default_colors = plt.get_cmap('tab20').colors #+ plt.get_cmap('tab20b').colors + plt.get_cmap('tab20c').colors

def print_palette(name, clrs):
    print(f'\'{name}\':[')
    for i, clr in enumerate(clrs):
        if i < len(clrs)-1:
            print(f'{clr},')
        else:
            print(f'{clr}')
    print(']')
    plut.figure(3,0.5)
    for i, clr in enumerate(clrs):
        plut.fill_rect(geom.make_rect(i,0,1,1), clr)
    plut.show()
print_palette('Tabular', default_colors) #plut.categorical['Custom']) #BlueRed_12.mpl_colors)

#print(Dark2_8.mpl_colors)

#%%
def oriented_mask(pos, side, down, half_w, half_h):
    a = pos - side*half_w
    b = pos + side*half_w
    c = b + down*half_h
    d = a + down*half_h
    return np.array([a, b, c, d]).T

cenp = np.zeros(2) + [100,10]
side = geom.direction(0.3)
down = geom.perp(side)
plut.figure(3,3)
fs.draw_tangent(cenp, side)
plut.stroke_poly(oriented_mask(cenp, side, down, 100, 30), 'k')
plut.show()
#%%

from matplotlib.colors import ListedColormap

cmap = ListedColormap([(0.9,0.2,0.), (0,0,0.2)])
plt.imshow(np.random.uniform(0, 1, size=(256,256)), cmap=cmap)
plt.show()
