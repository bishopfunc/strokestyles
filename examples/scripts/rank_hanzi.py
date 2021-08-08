#%%
'''
Runs segmentation and comparison on different combinations of parameters for the Hanzi dataset
Select input JSON file with parameters at end of file.
'''

from importlib import reload
import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt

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
from strokestyles.stroke_areas import compute_stroke_areas
reload(utils)
reload(sym)
reload(casa)
reload(fs)
reload(sd)

# Common argument parsing
import global_args
reload(global_args)


##
reload(sd)
import json
from sklearn.model_selection import ParameterGrid

entry_ids = {}

def make_grid_entry_path(entry):
    name = 'params'
    for k, v in entry.items():
        if k not in entry_ids:
            continue
        name += '_' + entry_ids[k] + '_'
        if type(v) == bool:
            tf = ['f','t']
            name += tf[int(v)]
        else:
            name += str(v)
    return name


def setup_params(entry):
    cfg = config.cfg
    for key, val in entry.items():
        if key in sd.cfg.__dict__:
            cfg.__dict__[key] = val
        if key in casa.cfg.__dict__:
            print('Setting CSF parameter:' + key + '=' + str(val))
            casa.cfg.__[key] = val
        else:
            print('Could not find parameter %s in sd', key)
            pdb.set_trace()

def run(grid_path):
    cfg = config.cfg

    test_params = utils.load_json(grid_path)
    test_params['output_dir'] = os.path.expanduser(test_params['output_dir'])

    if cfg.only_last and cfg.items:
        cfg.items = [cfg.items[-1]]

    if not cfg.items:
        print('Will save stats')

    grid_entries = {}

    for key, entry in test_params['params'].items():
        grid_entries[key] = entry['vals']
        if 'id' in entry:
            entry_ids[key] = entry['id']
    grid = ParameterGrid(grid_entries)

    stats_file = os.path.join(test_params['output_dir'], 'stats.json')
    wrong_file = os.path.join(test_params['output_dir'], 'wrong.json')
    wrong= {}
    if os.path.exists(wrong_file):
        wrong = utils.load_json(wrong_file)
    else:
        wrong = {}

    print('%d parameter combinations'%(len(list(grid))))

    for entry in list(grid):
        print('##################  Running test for:')
        print(entry)
        if os.path.exists(stats_file):
            stats = utils.load_json(stats_file)
        else:
            stats = {}


        name = make_grid_entry_path(entry)
        path = utils.ensure_abspath(os.path.join(test_params['output_dir'], name))

        config.setup_cfg_params(entry)
        utils.save_json(cfg.__dict__, os.path.join(path, 'cfg.json'))

        run_labelling(entry, path)
        if cfg.type == 'svg':
            entry_stats, wrong_entries = run_comparison(entry, path)
            utils.save_json(entry_stats, os.path.join(path, 'stats.json'))
            stats[name] = {}
            stats[name]['params'] = entry
            stats[name]['stats'] = entry_stats

            wrong.update(wrong_entries)
            utils.save_json(wrong, wrong_file)

            if not cfg.items:
                utils.save_json(stats, stats_file)
            else:
                print('Not saving stats since items have been specified')

def run_labelling(entry, path):
    cfg = config.cfg
    #cfg.crossing_association = 10

    # junction labelling data
    sd_data = FontDataSource(os.path.join(path, 'data/labelling'), 'sd')

    sd_data_pre = FontDataSource(os.path.join(path, '../pre_labelling'), 'sd')

    # output images
    img_output_dir = utils.create_dir(os.path.join(path, 'images/labelling'))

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

        # if sd.cfg.training_path:
        #     print('Using model: ' + sd.cfg.junction_model)
        #     print('model path: ' + sd.cfg.training_path)
        #     sd.datastore.load(sd.cfg.training_path, sd.cfg.junction_model)

        Sd = [] #sd_data_pre.load_entry(name, char)
        if Sd:
            print('Preloading features')
        else:
            # CSFs
            with perf_timer('Skeletonization and features') as tt:
                MA, exterior_MA = fs.compute_skeleton_and_features(S)
            gp.add_timing(tt.name, tt.elapsed)

            # FeatureSkeleton
            with perf_timer('Computing feature skeleton and initializing stroke decomposition:')  as tt:
                fskel = fs.FeatureSkeleton(S, MA, exterior_MA, glyph_data)
                # Init stroke decomp
                Sd = sd.StrokeDecomposition(fskel)

            gp.add_timing(tt.name, tt.elapsed)

        #Sd.fskel.clear_planar_map()
        #sd_data_pre.add_entry(Sd, name, char)

        with perf_timer('Junction labelling:') as tt:
            Sd.label_junctions()
        gp.add_timing(tt.name, tt.elapsed)

        # # Draw labelling
        gp.begin_draw('Sd')
        plt.title(name + ' ' + char)
        Sd.draw_shape_and_skeleton(draw_forks=False, draw_spokes=False, draw_features=False, skel_alpha=0.25)
        #Sd.grouper.draw_groups(Sd, alpha=0.5)
        #Sd.paths.draw_scaffold(Sd)
        Sd.paths.draw_paths(Sd, alpha=0.5, linewidth=1.5, path_smooth=2)
        #Sd.draw_junctions()
        gp.end_draw()

        # Compute and draw areas
        gp.begin_draw('Areas')
        plt.title(name + ' ' + char)
        areas = compute_stroke_areas(Sd)
        Sd.stroke_areas = areas
        plut.stroke_shape(S, 'k')
        for i, area in enumerate(areas):
            plut.fill_shape(area, plut.default_color(i), alpha=0.75)
        gp.end_draw()

        # Save
        Sd.fskel.clear_planar_map()
        # utils.save_pkl(Sd.fskel, 'cc.pkl')
        sd_data.add_entry(Sd, name, char)
    #endfq

    print("Running label junctions")
    gp = GridPlot(iterator, junction_labelling, figsize=(2.5,2.5), max_cols=3)
    save_path = ''
    if cfg.save_figures:
        save_path = img_output_dir
    gp.run(save_path, cfg.start_from)
    print('----- Parameter iteration finished')
    
def run_comparison(entry, path):   
    cfg = config.cfg

    sd_data = FontDataSource(os.path.join(path, 'data/labelling'), 'sd')
    img_output_dir = utils.create_dir(os.path.join(path, 'images/comparisons'))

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

    num_entries = sd_data.size()

    wrong_items = {}
    for name, char in sd_data.iterate_entries(font_subset=cfg.items, only_chars=''):
        count += 1
        utils.print_same_line('Processing %d of %d: %s, %s'%(count, num_entries, name, char))
        k += 1
        if k > 25 or cur_name=='':
            if cur_name:
                #print(cur_name)
                if cfg.save_figures:
                    mfig.end(os.path.join(img_output_dir, cur_name + '.pdf'), show=False)
                else:
                    mfig.end()

            mfig = plut.MultiFigure()
            mfig.begin(max_cols=5, size=(2.5,2), title=make_grid_entry_path(entry))
            k = 1
            cur_name = name #utils.filename_without_ext(path)
        #continue

        mfig.add_subplot()


        Sd = sd_data.load_entry(name, char)
        rect = geom.bounding_box(Sd.shape, padding=30)

        segmented_strokes = Sd.stroke_areas #[clip.offset(S, 0) for S in Sd.stroke_areas]

        offset_amt = 1 #4
        ground_truth_strokes = [clip.offset(preprocess_stroke_shape([flip_poly(P)], rect), offset_amt) for P in Sd.fskel.glyph_data['original_shapes']]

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
                #plut.stroke_shape(ground_truth_strokes[j], 'r', linewidth=1.5)
                plut.stroke_shape(segmented_strokes[i], 'b', linewidth=1.5)
                num_wrong += 1

                nw += 1
        if nw < 1:
            num_perfect += 1
        else:
            wrong_items[name] = nw

        # iou /= len(segmented_bmps) # This does not really make sense
        iou_stroke /= len(segmented_bmps)
        iou_total += iou
        iou_stroke_total += iou_stroke
        if nw:
            plut.stroke_rect(geom.bounding_box(Sd.shape), 'r')
        plt.title('%s - IoU=%.3f IoUs=%.3f accuracy=%.3f'%(name, iou/ns, iou_stroke, 1 - nw/ns))
        #print('%d strokes'%len(segmented_bmps))
        plut.setup(axis=False, ydown=True)

    if cfg.save_figures:
        mfig.end(os.path.join(img_output_dir, cur_name + '.pdf'), show=False)
    else:
        mfig.end()

    print('### STATS')
    iou_av = iou_total / num_strokes #count
    print('Average IOU: %.3f'%iou_av)
    iou_av_stroke = iou_stroke_total / count
    print('Average stroke IOU: %.3f'%iou_av_stroke)
    accuracy = 1. - num_wrong/num_strokes
    print('Accuracy: %.3f'%accuracy)
    glyph_accuracy = num_perfect / count
    print('Glyph Accuracy: %.3f'%glyph_accuracy)
    print('%d perfect glyphs, %d wrong'%(num_perfect, count-num_perfect))

    return ({'iou_av':iou_av, 'iou_av_stroke':iou_av_stroke, 'accuracy':accuracy, 'glyph_accuracy':glyph_accuracy},
       wrong_items)
#endf


if __name__ == '__main__':
    global_args.parse('hanzi.json')
    run('./hanzi_rank_grid.json')
