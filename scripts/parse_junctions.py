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
reload(plut)

from autograff.skeletal_strokes import piecewise_parallel_offset
    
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

import strokestyles.config as config

# Common argument parsing
import global_args
reload(global_args)

#jp.cfg.debug_faces = True

def run():
    cfg = config.cfg

    # junction labelling and parsing data
    sd_data = FontDataSource(os.path.join(cfg.output, 'data/labelling'), 'sd')
    jp_data = FontDataSource(os.path.join(cfg.output, 'data/parsing'), 'jp')
    # output images
    img_output_dir = utils.create_dir(os.path.join(cfg.output, 'images/parsing')) 
    # glyphs for external import
    glyph_dir = utils.create_dir(os.path.join(cfg.output, 'data/glyphs')) 

    if cfg.type == 'svg':
        src = SvgIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    elif cfg.type == 'struct':
        src = ShapeStructureIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    else:
        src = FontIterator(cfg.input_path)
        iterator = src.iterate(fonts=cfg.items, chars=cfg.chars, char_map=cfg.char_map, size=cfg.shape_size)
        
    # Helper for non-case-sensitive OS (OSX is ambiguous)
    def lower_name(char):
        if char.islower():
            return 'lower_' + char
        return char
            
    def junction_parsing(gp, S, name, char, glyph_data):
        ''' Callback from GridPlot'''
        Sd = sd_data.load_entry(name, char)
        #brk()
        # gp.begin_draw('Holes')
        # #S = Sd.shape
        # plut.stroke_shape(S, 'k')
        # holes = geom.get_holes(S)    
        # for i, P in enumerate(S):
        #     plut.draw_arrow(P[:,0], P[:,4], 'r', scale=4)
        #     if holes[i]:
        #         plut.fill_poly(P, 'r')
        #         print(geom.polygon_area(P))
        # gp.end_draw()
        # return
        
        if not Sd:
            print("Invalid glyph: " + char + " " + name)
            return
        
        with perf_timer('Junction parsing') as tt:
            Jp = jp.JunctionParsing(Sd)
            Jp.rectify() 
        gp.add_timing(tt.name, tt.elapsed)

        # Draw Parsing
        gp.begin_draw('Parsing')
        Sd.draw_shape_and_skeleton(False)
        Jp.draw_paths(linewidth=2) #simpl=0.0) #6)
        Jp.draw_ligatures()
        #plt.title(name + ' ' + char)
        gp.end_draw()

        # Compute/draw stroke areas
        gp.begin_draw('Stroke Areas')
        with perf_timer('Stroke areas')  as tt:
            Jp.compute_stroke_areas()
        gp.add_timing(tt.name, tt.elapsed)
        if not jp.cfg.debug_faces:
            Jp.draw_stroke_areas()
        #plt.title(name + ' ' + char)
        gp.end_draw()

        # Save
        if cfg.save_data and not jp.cfg.debug_faces:
            jp_data.add_entry(Jp, name, char)
            
            print('Building glyph')
            glyph = Jp.build_glyph(name, char)
            glyph['info']['lod_weight'] = 0
            utils.save_json(glyph, os.path.join(glyph_dir, '%s_%s.json'%(name,lower_name(char))))
                
        # Simplified 
        gp.begin_draw('Paramteric Strokes')
        plut.stroke_shape(Sd.shape, 'k', linewidth=0.5)
        with perf_timer('Simplification: ') as tt:
            Jpr = copy.deepcopy(Jp)
            Jpr.straighten(0.5)
            #Jpr.paths = [path.simplified(Sd, 0.1) for path in Jpr.paths]
            Jpr.rectify()
        gp.add_timing(tt.name, tt.elapsed)
        #Jpr.draw_segment_radii()
        #Jpr.draw_radii()
        #Jpr.draw_paths(linewidth=2) #simpl=0.0) #6)        
        #Jpr.draw_corner_radii()
        degree=3
        centripetal_alpha=0.
        
        smooth_k = 100 #1000 #10000
        #Jpr.draw_sweep_strokes(10, alpha=0.06, clr='k', degree=degree, smooth_k=smooth_k, centripetal_alpha=centripetal_alpha)
        #Jpr.draw_sweep_strokes(30, alpha=1., linewidth=2., clr='k', degree=degree, smooth_k=smooth_k, centripetal_alpha=centripetal_alpha)
        max_error = 200
        # Jpr.draw_bezier_strokes(30, alpha=0.2, clr='k', max_error=max_error, radius_smooth=None)
        # Jpr.draw_bezier_strokes(30, alpha=1., linewidth=2., clr='k', max_error=max_error)
        strokes = Jpr.rasterize_strokes(10, smooth=0.1, clamp_end_segments=True) 
        #for stroke in strokes:
        #    plut.fill_shape(stroke, 'k', alpha=0.5)
        #    plut.stroke_shape(stroke, 'k', linewidth=0.25, alpha=0.8)
            
        #Jpr.paths = [path.simplified(Sd, 0.1) for path in Jpr.paths]
        Jpr.rectify()
        for i, path in enumerate(Jpr.paths):
            #pieces = path.piecewise_bezier(10, max_error, radius_smooth=None)
            pieces = path.piecewise_sampled(10, merge=False)
            Sb = [np.array(bp[:2,:]) for bp in pieces]
            Ws = [np.array(bp[2,:]) for bp in pieces] 
            L, R = piecewise_parallel_offset(Sb, Ws, 2.0)
            P = np.hstack([L, R[:,::-1]])
            Sbs = clip.union(P, P)
            Sbs = [P]
            plut.fill_shape(Sbs, plut.default_color(i), alpha=0.5)
            plut.stroke_poly(np.hstack(Sb), 'k', closed=False, linewidth=1.)
        #plt.title(name + ' ' + char)
        gp.end_draw()
    #endf


    print("Running parse junctions")
    gp = GridPlot(iterator, junction_parsing, max_cols=4)
    save_path = ''
    if cfg.save_figures:
        save_path = img_output_dir
    gp.run(save_path, cfg.start_from)


if __name__ == '__main__':
    global_args.parse()
    run()



# %%


# %%
