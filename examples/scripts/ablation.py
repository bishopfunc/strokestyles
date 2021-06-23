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
    cfg.stop_at_junctions = False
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
        title = name
        for term in remove_terms:
            title += ' ' + term + ' '
        plt.title(title, fontsize=4)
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
    gp = GridPlot(iterator, junction_labelling, figsize=(1.5,1.5), max_cols=3, single_figure=True)
    save_path = ''
    if cfg.save_figures:
        save_path = img_output_dir
    gp.run(save_path, cfg.start_from)

if __name__ == '__main__':
    # global_args.parse('./hanzi_debug_test.json')
    # global_args.parse('./hanzi_train.json')
    # global_args.parse('./svg_test.json')
    global_args.parse('./fonts_ablation.json')
    # global_args.parse('./fonts_tqrain.json')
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

    #term_list = [[],['CT', 'CY']] # Impact R
    term_list = [['shape']] #['pLnull']] #['shape']] #, ['shape']] # College Semi condensed B R, Ultra Regular R
    term_list = [[], ['radius']]
    #term_list = [['split_gc']] # College Semi condensed B R


    for remove_terms in term_list:
        run(remove_terms)
    print('---done')
#%%

'''
Loading json input
0: b'Kadwa Bold'
1: b'Sanvito Pro Light'
2: b'Georgia'
3: b'HeavyHeap-Regular'
4: b'Andes'
5: b'Talon'
6: b'Bickham Script Pro 3'
7: b'InputSerif Light'
8: b'Valken Regular'
9: b'HanWangMingBlack'
10: b'Bickham Script Pro 3 Bold'
11: b'Arial Bold'
12: b'Adobe Gothic Std B'
13: b'Old London'
14: b'Cyberdyne Italic'
15: b'Melinda art design'
16: b'Doctor Fibes DEL'
17: b'Discourse Wide Light Fill'
18: b'Ginchiest'
19: b'Eckmann'
20: b'Myriad Hebrew Bold'
21: b'Luminari'
22: b'PACL'
23: b'Regensburg Regular'
24: b'Bistro Script'
25: b'Hobeaux Rococeaux Sherman'
26: b'Naftalene-Regular'
27: b'Neo-Navy Bold'
28: b'Quake Std'
29: b'Noam Text Bold'
30: b'Adobe Kaiti Std R'
31: b'Friday Vibes'
32: b'Japanese 3017'
33: b'SlabTallX'
34: b'GimletDisplay Medium'
35: b'Un Yetgul'
36: b'Hobeaux Rococeaux Background'
37: b'Kazuraki SP2N L'
38: b'Cholo Letters Demo'
39: b'Sloop ScriptThree'
40: b'Juniper Std Medium'
41: b'Manicotti Regular'
42: b'SignPainter-HouseScript Semibold'
43: b'Rasa SemiBold'
44: b'BodoniXT'
45: b'Mattoa Demo'
46: b'Japanese'
47: b'Impact'
48: b'Postino Std Italic'
49: b'Adobe Naskh Medium'
50: b'Amador'
51: b'BSTHebrew'
52: b'Blacklisted'
53: b'Sidaan'
54: b"Keep on Truckin'FW"
55: b'Givry-Regular'
56: b'Moderne Fraktur'
57: b'IBM Plex Arabic'
58: b'REVERENT REG'
59: b'Adobe Gothic Std B'
60: b'College Semi condensed'
61: b'Adobe Hebrew Bold'
62: b'Banco'
63: b'Blackbird'
64: b'Giddyup Std'
65: b'Comic Sans MS'
66: b'Apollo ASM'
67: b'Gin'
68: b'Vracter_Work'
69: b'HWT Geometric'
70: b'Times New Roman Bold'
71: b'Adobe Bengali Bold'
72: b'Army Expanded'
73: b'Sanvito Pro Bold'
74: b'Athelas Arabic Book'
75: b'Origins'
76: b'Eccentric'
77: b'Elektrix OT Bold'
78: b'HanWangFangSongMedium'
79: b'Balloon D Extra Bold'
80: b'Balloon URW Bold'
81: b'Ultra Regular'
82: b'ArabicNaskhSSK'
83: b'HanWangYenHeavy'
84: b'Kegger'
85: b'Articulate'
86: b'Russian Regular'
87: b'Orbe Pro'
88: b'Parkside Regular'
'''
