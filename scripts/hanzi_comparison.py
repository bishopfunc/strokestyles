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

def run():
    cfg = config.cfg

    jp_data = FontDataSource(os.path.join(cfg.output, 'data/parsing'), 'jp')
    img_output_dir = utils.create_dir(os.path.join(cfg.output, 'images/comparisons')) 
     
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
                    mfig.end(os.path.join(img_output_dir, cur_name + '.pdf'))
                else:
                    mfig.end()
                    
            mfig = plut.MultiFigure()
            mfig.begin(max_cols=5, size=(2.5,2)) #, title='%d - %make_grid_entry_path(entry))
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
    
        plut.setup(axis=False, ydown=True)
        
    if cfg.save_figures:
        mfig.end(os.path.join(img_output_dir, cur_name + '.pdf'))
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
    
if __name__ == '__main__':
    global_args.parse()
    run()
    