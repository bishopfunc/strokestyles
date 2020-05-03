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
import strokestyles.defaults as defaults


import argparse
args = argparse.ArgumentParser(description='''Run all for paramter tuning''')
# hanzi_test_params_refined
args.add_argument('-i', '--input', type=str, default='./fonts_test_params.json', 
                 help='''Determines the input directory for ttf or svg parsing, 
                 if a json file is specified instead the directory will be parsed from the json file using the `input path` entry (this works only with fonts)''')
args.add_argument('-o', '--output', type=str, default='/Users/colormotor/data/graffitype/hanzi_tuning', 
                 help='''Determines the output directory for generted stroke database and images, 
                 this will create a 'data' and 'images' directory at the specified location''')
args.add_argument('--shape_size', type=float, default=150, #200., 
                  help='''Default glyph size (for sampling)''')
args.add_argument('--type', type=str, default='svg', 
                 help='''Input type''')
args.add_argument('--flip_y', type=bool, default=False,
                  help='''Flips y axis''')

args.add_argument('--vma_thresh', type=float, default=defaults.vma_thresh, 
                  help='''Voronoi medial axis regularization threshold''')
args.add_argument('--smoothing', type=float, default=defaults.smoothing, 
                  help='''Gaussian smoothing kernel standard deviation''')
args.add_argument('--crossing_association', type=float, default=defaults.crossing_association, 
                  help='''Minimum association value to detect a crossing''')
args.add_argument('--max_radius_height_ratio', type=float, default=defaults.max_radius_height_ratio, 
                  help='''Maximum feature radius as a ratio of bounding box height''')
args.add_argument('--feature_saliency_thresh', type=float, default=defaults.feature_saliency_thresh, 
                  help='''Minimum CSF saliency''')
args.add_argument('--branch_saliency_thresh', type=float, default=defaults.branch_saliency_thresh, 
                  help='''Minimum branch saliency''')

args.add_argument('--num_sym_passes', type=int, default=2, 
                  help='''Number  of nested CSF passes''')


args.add_argument('--save_figures', type=bool, default=True, 
                  help='''If true saves figures''')
args.add_argument('--start_from', type=str, default='', 
                 help='''Start from a given font''')
args.add_argument('--max_count', type=int, default='1000000', 
                 help='''Maximum number of items''')
args.add_argument('--only_last', type=bool, default=False, 
                 help='''Only parse last item''')
# VSCODE...
args.add_argument("-f", "--fff", help="a dummy argument to fool ipython", default="1")
cfg = args.parse_args()

##
reload(sd)
import json
from sklearn.model_selection import ParameterGrid

test_params = utils.load_json(cfg.input)
setup_cfg_json(cfg, test_params['input']) #

if cfg.only_last and cfg.items:
    cfg.items = [cfg.items[-1]]
        
# Default params
oa.cfg.max_radius_height_ratio = cfg.max_radius_height_ratio
oa.cfg.num_sym_passes = cfg.num_sym_passes
oa.cfg.smoothing = cfg.smoothing 
oa.cfg.vma_thresh = cfg.vma_thresh
oa.cfg.feature_saliency_thresh = cfg.feature_saliency_thresh
     
sd.cfg.plot_fork_ids = True  
sd.cfg.debug_flow = True
##
# if cfg.items:
#     cfg.save_figures = False
## 

grid_entries = {}
entry_ids = {}
for key, entry in test_params['sd_params'].items():
    grid_entries[key] = entry['vals']
    entry_ids[key] = entry['id']
grid = ParameterGrid(grid_entries)

def make_grid_entry_path(entry):
    name = 'params'
    for k, v in entry.items():
        name += '_' + entry_ids[k] + '_'
        if type(v) == bool:
            tf = ['f','t']
            name += tf[int(v)]
        else:
            name += str(v)
    return name

stats_file = os.path.join(test_params['output_dir'], 'stats.json')
print('%d parameter combinations'%(len(list(grid))))

def run_all(grid):
    for entry in list(grid):
        print('##################  Running test for:')
        print(entry)
        if os.path.exists(stats_file):
            stats = utils.load_json(stats_file)
        else:
            stats = {}
            
        name = make_grid_entry_path(entry)
        path = utils.ensure_abspath(os.path.join(test_params['output_dir'], name))
        setup_params(entry)
        run_junction_labelling(entry, path)
        run_junction_parsing(entry, path, False)
        if cfg.type == 'svg':
            entry_stats = run_comparison(entry, path)
            stats[name] = {}
            stats[name]['params'] = entry
            stats[name]['stats'] = entry_stats
            utils.save_json(stats, stats_file)
        
def setup_params(entry):
    for key, val in entry.items():
        if key in sd.cfg.__dict__:
            sd.cfg.__dict__[key] = val
        else:
            print('Could not find parameter %s in sd', key)
            pdb.set_trace()

def run_junction_labelling(entry, path):    
    sd_data = FontDataSource(os.path.join(path, 'data/stroke_decompositions'), 'sd')
    output_dir = utils.create_dir(os.path.join(path, 'images/labelling')) 
        
    passes = {'CSF':plut.MultiFigure(), 
              'label_junctions':plut.MultiFigure()}
    skip_passes = [] 
    passes = {k:v for k,v in passes.items() if k not in skip_passes}
    
    if cfg.type == 'svg':
        src = SvgIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    elif cfg.type == 'struct':
        src = ShapeStructureIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    else:
        src = FontIterator(cfg.input_path)
        iterator = src.iterate(fonts=cfg.items, chars=cfg.chars, char_map=cfg.char_map, size=cfg.shape_size)
        
    k = 0
    cur_name = ''
     
    figsize=(2.3,2.3) 
    if not cfg.save_figures:
        figsize=(4.3,4.3)
        
    skel_t = 0.
    segment_t = 0.
    count = 0
    
    start_from = cfg.start_from
    save_data = True
    
    sd.cfg.draw_histogram = False
    sd.cfg.debug_crossings = False
    
    # Uncomment for local debugging
    with_nested_CSFs = []
    
    for S, name, char, glyph_data in iterator: 
        if name=='Origins':
            print('skipping %s: %s'%(name, char))
            continue
        if start_from:
            if name != start_from:
                continue
            else:
                start_from = ''
        bail = False 
    
        def new_fig_cond():
            if cfg.type == 'ttf':
                return name != cur_name
            else:
                return k > 25 or cur_name == ''
        k += 1
        
        if new_fig_cond(): 
            for suffix, mfig in list(passes.items()):
                if cur_name:
                    if count >= cfg.max_count:
                        bail = True
                        break
                    else:
                        if cfg.save_figures:
                            mfig.end(os.path.join(output_dir, cur_name + '_' + suffix + '.pdf'))
                        else:
                            mfig.end()                
                if not bail:
                    passes[suffix] = plut.MultiFigure()
                    passes[suffix].begin(max_cols=5, title=name + ' ' + suffix + ' ' + make_grid_entry_path(entry), size=figsize, id=suffix)
            #endfor
                    
            k = 1
            
            if cur_name:
                print(cur_name)
                
            cur_name = name        
        #endif
        if bail:
            break
        
        count += 1
    
        print('%d Computing %s: %s'%(count, name, char))
        if not S:
            print('--- No shape')
            continue
        
        #brk()
        
        if 'CSF' in passes:
            ax = passes['CSF'].add_subplot(char)
            with perf_timer('Skeletonization and features') as tt:
                size = None #size=glyph_data['height']
                MA, exterior_MA = oa.compute_skeleton_and_features(S, size=size)            
            skel_t += tt.elapsed
            
            if 'nested_CSFs' in MA.graph:
                print('Has nested CSFs')
                with_nested_CSFs.append((name, char))
    
            oa.draw_shape_and_skeleton(MA, draw_spokes=False, convexities=True)
            with perf_timer('Computing feature skeleton:')  as tt:
                fskel = fs.FeatureSkeleton(S, MA, exterior_MA, glyph_data)
                fs.draw_forks_and_bisectors(fskel)
            plut.setup(axis=True, axis_limits=geom.bounding_box(S, 30), ax=ax)
                
        if 'label_junctions' in passes:
            ax = passes['label_junctions'].add_subplot(char)
            with perf_timer('Initializing stroke decomposition:') as tt:
                Sd = sd.StrokeDecomposition(fskel)
            segment_t += tt.elapsed
            Sd.draw_shape_and_skeleton(draw_forks=False)
    
            with perf_timer('labelling: ') as tt:
                Sd.label_junctions()
                
            segment_t += tt.elapsed
    
            Sd.grouper.draw_groups(Sd, alpha=0.5)
            Sd.draw_junctions()
            
            if save_data:
                sd_data.add_entry(Sd, name, char)
            plut.setup(axis=False, axis_limits=geom.bounding_box(Sd.shape, 30), ax=ax)
            
    for suffix, mfig in list(passes.items()):
        if cfg.save_figures:
            mfig.end(os.path.join(output_dir, name + '_' + suffix + '.pdf'))
        else:
            mfig.end() #'eights.pdf') #'circles.pdf')
    
    print('Finished segmentation')
    print('Average skeletonization and feature time: %.3f'%(skel_t / count))
    print('Average segmentation time: %.3f'%(segment_t / count))
    stats = {'average_out_analysis_time':skel_t / count,
             'average_segmentation_time':segment_t / count}
    utils.save_json(stats, os.path.join(path, 'segmentation_stats.json'))
#endf


def run_junction_parsing(entry, path, debug_faces=False):   
    from autograff.skeletal_strokes import piecewise_parallel_offset
    # Create databases
    sd_data = FontDataSource(os.path.join(path, 'data/stroke_decompositions'), 'sd')
    jp_data = FontDataSource(os.path.join(path, 'data/junction_parsing'), 'jp')
    glyph_dir = utils.create_dir(os.path.join(path, 'data/glyphs')) 
    output_dir = utils.create_dir(os.path.join(path, 'images/parsing')) 
    stats_path = os.path.join(path, 'parsing_stats.json')
    
    passes = {'parse_junctions':plut.MultiFigure(), 
              'shape_segmentation':plut.MultiFigure(),
              'simplification':plut.MultiFigure()}
    skip_passes = [] 
    passes = {k:v for k,v in passes.items() if k not in skip_passes}
    
    if cfg.type == 'svg':
        src = SvgIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    elif cfg.type == 'struct':
        src = ShapeStructureIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    else:
        src = FontIterator(cfg.input_path)
        iterator = src.iterate(fonts=cfg.items, chars=cfg.chars, char_map=cfg.char_map, size=cfg.shape_size)
        
    k = 0
    cur_name = ''
     
    figsize=(4.3,4.3)
        
    count = 0
    
    start_from = cfg.start_from
    save_data = True
    
    parse_t = 0.
    shape_segment_t = 0.
    
    jp.cfg.planar_offset_amt = 0.5 #cfg.planar_offset_amt 
    jp.cfg.debug_faces = debug_faces
    
    for S, name, char, glyph_data in iterator: 
        if name=='Origins':
            print('skipping %s: %s'%(name, char))
            continue
        if start_from:
            if name != start_from:
                continue
            else:
                start_from = ''
        
        bail = False 
        
        def new_fig_cond():
            if cfg.type == 'ttf':
                return name != cur_name
            else:
                return k > 25 or cur_name == ''
        k += 1
        
        if new_fig_cond(): 
            for suffix, mfig in list(passes.items()):
                if cur_name:
                    if count >= cfg.max_count:
                        bail = True
                        break
                    else:
                        if cfg.save_figures:
                            mfig.end(os.path.join(output_dir, cur_name + '_' + suffix + '.pdf'))
                        else:
                            mfig.end() 
                if not bail:
                    passes[suffix] = plut.MultiFigure()
                    passes[suffix].begin(max_cols=5, title=name + ' ' + suffix  + ' ' + make_grid_entry_path(entry), size=figsize, id=suffix)
            #endfor
                    
            k = 1
            
            if count:
                print('Finished junction parsing')
                print('Average parsing time: %.3f'%(parse_t / count))
                print('Average shape segmentation time: %.3f'%(shape_segment_t / count))
    
            if cur_name:
                print(cur_name)
            
            cur_name = name        
        #endif
        if bail:
            break
        
        count += 1
    
        print('%d Computing %s: %s'%(count, name, char))
        if not S:
            print('--- No shape')
            continue
        
        Sd = sd_data.load_entry(name, char)
        if not Sd:
            Sd = sd_data.load_entry(name, char)
            
        if 'parse_junctions' in passes:
            ax = passes['parse_junctions'].add_subplot(char)
            Sd.draw_shape_and_skeleton(False)
            with perf_timer('Parsing: ') as tt:
                Jp = jp.JunctionParsing(Sd)
                Jp.rectify()    
            parse_t += tt.elapsed
            
            Jp.draw_paths(linewidth=2) #simpl=0.0) #6)
            Jp.draw_ligatures()
            plut.setup(axis=False, axis_limits=geom.bounding_box(Sd.shape, 30), ax=ax)
            
        def lower_name(char):
            if char.islower():
                return 'lower_' + char
            return char
        
        if 'shape_segmentation' in passes:
            ax = passes['shape_segmentation'].add_subplot(char)
            plt.title(name)
            plut.stroke_shape(Sd.shape, 'k')
            with perf_timer('Shape segmentation: ') as tt:
                Jp.shape_segmentation()
            shape_segment_t += tt.elapsed
            if not jp.cfg.debug_faces:
                Jp.draw_stroke_areas()
    
                if save_data:
                    jp_data.add_entry(Jp, name, char)
                    
                print('Building glyph')
                glyph = Jp.build_glyph(name, char)
                glyph['info']['lod_weight'] = 0
                
                if save_data:
                    utils.save_json(glyph, os.path.join(glyph_dir, '%s_%s.json'%(name,lower_name(char))))
            
            plut.setup(axis=False, axis_limits=geom.bounding_box(Sd.shape, 30), ax=ax)
            
        if 'simplification' in passes:
            ax = passes['simplification'].add_subplot(char)
            plt.title(name)
            #plut.stroke_shape(Sd.shape, 'k')
            plut.fill_shape(Sd.shape, 'r')
            with perf_timer('Simplification: ') as tt:
                Jpr = copy.deepcopy(Jp)
                #Jpr.straighten(1.)
                #Jpr.paths = [path.simplified(Sd, 0.1) for path in Jpr.paths]
                Jpr.rectify()
            #Jpr.draw_segment_radii()
            #Jpr.draw_radii()
            #Jpr.draw_paths(linewidth=2) #simpl=0.0) #6)        
            #Jpr.draw_corner_radii()
            degree=3
            centripetal_alpha=0.
            
            smooth_k = 100 #1000 #10000
            #Jpr.draw_sweep_strokes(10, alpha=0.06, clr='k', degree=degree, smooth_k=smooth_k, centripetal_alpha=centripetal_alpha)
            #Jpr.draw_sweep_strokes(30, alpha=1., linewidth=2., clr='k', degree=degree, smooth_k=smooth_k, centripetal_alpha=centripetal_alpha)
            max_error = 10
            # Jpr.draw_bezier_strokes(30, alpha=0.2, clr='k', max_error=max_error, radius_smooth=None)
            # Jpr.draw_bezier_strokes(30, alpha=1., linewidth=2., clr='k', max_error=max_error)
            strokes = Jpr.rasterize_strokes(10, smooth=0.1, clamp_end_segments=True) 
            #for stroke in strokes:
            #    plut.fill_shape(stroke, 'k', alpha=0.5)
            #    plut.stroke_shape(stroke, 'k', linewidth=0.25, alpha=0.8)
                
            #Jpr.paths = [path.simplified(Sd, 0.1) for path in Jpr.paths]
            Jpr.rectify()
            for path in Jpr.paths:
                #pieces = path.piecewise_bezier(10, max_error, radius_smooth=None)
                pieces = path.piecewise_sampled(10, merge=False)
                Sb = [np.array(bp[:2,:]) for bp in pieces]
                Ws = [np.array(bp[2,:]) for bp in pieces] 
                L, R = piecewise_parallel_offset(Sb, Ws, 2.0)
                #plut.stroke_poly(L, 'k', closed=False)
                #plut.stroke_poly(R, 'k', closed=False)
                P = np.hstack([L, R[:,::-1]])
                Sbs = clip.union(P, P)
                Sbs = [P]
                plut.fill_shape(Sbs, 'k', alpha=0.5)
                plut.stroke_poly(np.hstack(Sb), [1.,0.5,0.], closed=False, linewidth=1.)
            #Jpr.draw_bezier_strokes(10, alpha=1., linewidth=1, clr=[1.,0.5,0.], max_error=max_error, end_radius=3)
            #Jpr.draw_sampled_strokes(10, alpha=0.1, clr='k')
            #Jpr.draw_sampled_strokes(10, alpha=1., linewidth=0.5, clr=[1.,0.5,0.]) #, max_error=max_error, end_radius=3)
            #Jpr.draw_sampled_strokes(10, alpha=1., linewidth=2., clr='k')
            
            #Jpr.draw_stroke_orders()
    #        Jp.draw_stroke_areas()
            #brk()
            plut.setup(axis=False) #axis_limits=geom.bounding_box(Sd.shape, 30), ax=ax)
            
            
    for suffix, mfig in list(passes.items()):
        if cfg.save_figures:
            mfig.end(os.path.join(output_dir, name + '_' + suffix + '.pdf'))
        else:
            mfig.end() #'london-r' + suffix + '.pdf')#'jap-x' + suffix + '.pdf') #'gid.pdf') #'prx.pdf') #'signpainter.pdf') #'prx.pdf')
    
    print('Finished junction parsing')
    print('Average parsing time: %.3f'%(parse_t / count))
    print('Average shape segmentation time: %.3f'%(shape_segment_t / count))
    
    stats = {'average_parsing_time':parse_t / count,
             'average_shape_segmentation_time':shape_segment_t / count}
    utils.save_json(stats, stats_path)
    
#endf

def run_comparison(entry, path):   
    jp_data = FontDataSource(os.path.join(path, 'data/junction_parsing'), 'jp')
    output_dir = utils.create_dir(os.path.join(path, 'images/comparisons')) 
     
    def flip_poly(P):
        P = np.array(P)
        P[1,:] *= -1
        return P
    
    k = 0
    cur_name = ''
    raster_size = 512
    
    def rasterize_stroke(S, rect, outline_shape=[]):
        if type(S) != list:
            S = [S]
        if type(outline_shape) != list:
            outline_shape = [outline_shape]
        im = to_bmp(rasterize_shape(S, raster_size, rect, get_im_and_mat=False, outline_shape=outline_shape))
        return im
    #end
        
    def bmp_intersection(a, b):
        return a*b
    
    def map_bmps(src_bmps, dst_bmps):
        mapping = {}
        for i, src in enumerate(src_bmps):
            covers = [np.sum(bmp_intersection(src, dst)) for dst in dst_bmps]
            mapping[i] = np.argmax(covers)
        return mapping
    
    def jaccard_index(src, dst):
        union = np.clip(src + dst, 0, 1)
        intersection = src*dst
        return np.sum(intersection)/np.sum(union)
    
    def jaccard_index_binary(src, dst):
        jac = jaccard_index(src, dst)
        if jac > 0.9:
            return 1.
        #print('low: %.3f'%jac)
        return 0.
    
    def preprocess_stroke_shape(S, rect, size=100):
        S, ratio = geom.rescale_and_sample_vertical(S, closed=True, height=geom.rect_h(rect), dest_height=size, get_ratio=True)
        S = [P/ratio for P in S]
        return S
        
    def debug_image(im):
        plt.cla()
        plut.figure(4,4)
        plt.imshow(im)
        plut.show()
        
    count = 0
    
    iou_total = 0
    iou_stroke_total = 0
    num_strokes = 0
    num_wrong = 0
    num_perfect = 0
    # test diff
    test_diff = False 
    
    num_entries = jp_data.size()
    
    for name, char in jp_data.iterate_entries(font_subset=cfg.items, only_chars=''):
        count += 1
        utils.print_same_line('Processing %d of %d: %s, %s'%(count, num_entries, name, char))
        k += 1
        if k > 25 or cur_name=='':
            if cur_name:
                #print(cur_name)
                if cfg.save_figures:
                    mfig.end(os.path.join(output_dir, cur_name + '.pdf'))
                else:
                    mfig.end()
                    
            mfig = plut.MultiFigure()
            mfig.begin(max_cols=5, size=(2.5,2), title=make_grid_entry_path(entry))
            k = 1
            cur_name = name #utils.filename_without_ext(path)
        #continue
        mfig.add_subplot()
        
        
        Jp = jp_data.load_entry(name, char)
        rect = geom.bounding_box(Jp.Sd.shape, padding=30)
        
        segmented_strokes = [clip.offset(S, 0) for S in Jp.stroke_areas]
        offset_amt = 1 #4
        ground_truth_strokes = [clip.offset(preprocess_stroke_shape([flip_poly(P)], rect), offset_amt) for P in Jp.Sd.fskel.glyph_data['original_shapes']]
        
        def do_outline_shape(S):
            #return []
            return S
        
        segmented_bmps = [rasterize_stroke(shape, rect) for shape in segmented_strokes]
        ground_truth_bmps = [rasterize_stroke(shape, rect, outline_shape=do_outline_shape(shape)) for shape in ground_truth_strokes]
        
        mapping = map_bmps(segmented_bmps, ground_truth_bmps)
        
        segmented_bmps = [rasterize_stroke(shape, rect, outline_shape=do_outline_shape(ground_truth_strokes[mapping[i]])) for i, shape in enumerate(segmented_strokes)]
        #    for i, j in mapping.items():
    #        plut.fill_shape(segmented_strokes[i], plut.default_color(i), alpha=0.6)
    #        plut.fill_shape([P for P in ground_truth_strokes[j]], plut.default_color(i), alpha=0.6)
    #        plut.stroke_shape(ground_truth_strokes[j], plut.default_color(i), alpha=1)
            
        if test_diff:
            diff = np.zeros((raster_size, raster_size))
            for i, j in mapping.items():
                diff += np.abs(segmented_bmps[i] - ground_truth_bmps[j])
            plt.imshow(diff)
        else:
            for i, shape in enumerate(segmented_strokes):
                plut.fill_shape(shape, plut.default_color(i), alpha=0.8)
                
            w = geom.rect_w(rect)
            A = geom.trans_2d([w, 0])
            for i, shape in enumerate(ground_truth_strokes):
                plut.fill_shape([geom.affine_mul(A, P) for P in shape], plut.default_color(i), alpha=0.8)
            
        
        iou = 0
        iou_stroke = 0
        ns = 0
        nw = 0
        for i, j in mapping.items():
            jac = jaccard_index(segmented_bmps[i], ground_truth_bmps[j])
            iou += jac
            jac_b = jaccard_index_binary(segmented_bmps[i], ground_truth_bmps[j])
            iou_stroke += jac_b
            num_strokes += 1
            ns += 1
            #brk()
            #print(jac)
            if jac < 0.8:
                #brk()
                plut.stroke_shape(ground_truth_strokes[j], 'r', linewidth=0.5)
                plut.stroke_shape(segmented_strokes[i], 'b', linewidth=0.5)
                num_wrong += 1
                nw += 1
        if nw < 1:
            num_perfect += 1
            
        iou /= len(segmented_bmps)
        iou_stroke /= len(segmented_bmps)
        iou_total += iou
        iou_stroke_total += iou_stroke
        if nw:
            plut.stroke_rect(geom.bounding_box(Jp.Sd.shape), 'r')
        plt.title('%s - IoU=%.3f IoUs=%.3f accuracy=%.3f'%(name, iou, iou_stroke, 1 - nw/ns))
    #    for i, P in enumerate(original_strokes):
    #        plut.fill_poly(flip_poly(P), plut.default_color(i), alpha=0.9)
        #S = svg.load_svg(path)
        #S = geom.fix_shape_winding(S)
        # Su = ag.shape_offset(S, 1)
        # Su = ag.shape_union(Su, Su)
        # plut.stroke_shape(Su, 'k')
        #for i,P in enumerate(S):
        #    plut.fill_poly(P, plut.default_color(i), alpha=0.5)
        plut.setup(axis=False, ydown=True)
        
    if cfg.save_figures:
        mfig.end(os.path.join(output_dir, cur_name + '.pdf'))
    else:
        mfig.end()
    
    print('### STATS')
    iou_av = iou_total / count
    print('Average IOU: %.3f'%iou_av)
    iou_av_stroke = iou_stroke_total / count
    print('Average stroke IOU: %.3f'%iou_av_stroke)
    accuracy = 1. - num_wrong/num_strokes
    print('Accuracy: %.3f'%accuracy)
    glyph_accuracy = num_perfect / count
    print('Glyph Accuracy: %.3f'%glyph_accuracy)
    print('%d perfect glyphs, %d wrong'%(num_perfect, count-num_perfect))
    return {'iou_av':iou_av, 'iou_av_stroke':iou_av_stroke, 'accuracy':accuracy, 'glyph_accuracy':glyph_accuracy}
#endf

run_all(grid)



# %%
