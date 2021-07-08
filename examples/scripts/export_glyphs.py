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

def run():
    cfg = config.cfg
    # cfg.stop_at_junctions = False
    casa.cfg.feature_saliency_thresh = 0 #1e-20
    casa.cfg.max_radius_height_ratio = 0.15 #3
    cfg.join_elbows = False

    # cfg.start_from = "Hobeaux Rococeaux Sherman" #InputSerif Light"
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
        src = FontIterator(cfg.input_path, list_fonts=True)
        iterator = src.iterate(fonts=cfg.items, chars=cfg.chars,
                               char_map=cfg.char_map, size=cfg.shape_size)


    def export(gp, S, name, char, glyph_data):
        ''' Callback from GridPlot'''


        config.restore_params()
        if name in cfg.font_params:
            config.params_from_entry(cfg.font_params[name])
            Sd = sd.StrokeDecomposition(fskel)

        print('Exporting ' + name + ', ' + char)
        Sd = sd_data.load_entry(name, char)
        if type(Sd)==dict:
            print('cannot find stroke decomposition for ' + name + ', ' + char)
            return

        areas = Sd.stroke_areas
        glyph, glyph_name = ge.create_glyph(Sd, areas, name, char)
        utils.save_json(glyph, os.path.join(glyph_dir, glyph_name + '.json'))
        print('done')

    print("Exporting glyphs")
    gp = GridPlot(iterator, export, figsize=(1.5,1.5), max_cols=3)
    save_path = ''
    gp.run(save_path, cfg.start_from)

if __name__ == '__main__':
    # global_args.parse('./hanzi_debug_test.json')
    # global_args.parse('./hanzi_train.json')
    # global_args.parse('./svg_test.json')
    # global_args.parse('./fonts_debug.json')
    # global_args.parse('./fonts_train.json')
    global_args.parse('./fonts_single.json')
    # global_args.parse('./silhouettes.json')
    # global_args.parse('./fonts_test.json')


    run()

#%%
#
def save_datastore(path):
    sd.datastore_train.save(path + ".json")
    sd.datastore_test.save(path + "_test.json")


save_datastore('./training_data/datastore_histo_sort_1')

#%%

from copy import deepcopy
import networkx as nx

class Dummy:
    def __init__(self):
        self.G = nx.Graph()
        self.G.add_edge(0, 1)
