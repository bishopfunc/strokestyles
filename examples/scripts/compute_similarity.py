#%%
from __future__ import division
from importlib import reload
import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

import autograff.geom as geom
import autograff.utils as utils
import autograff.svg as svg
import autograff.plut as plut
import autograff.geom.clipper_wrap as clip
import strokestyles.common as cmn
reload(cmn)
from strokestyles.common import *
import strokestyles.stroke_similarity as ss
import strokestyles.glyph_export as ge
import strokestyles.config as config
reload(config)

reload(ge)
reload(ss)

# Common argument parsing
import global_args
reload(global_args)

# Discourse Wide Light Fill
import argparse
args = argparse.ArgumentParser(description='''Similarity computer''')
args.add_argument('-i', '--input', type=str, default='../../output/default/data/glyphs',
                     help='''Determines the input directory for the glyphs''')
args.add_argument('-o', '--output', type=str, default='../../output/default/data',
                     help='''Determines the parent directory for for stroke similarity data directory''')
args.add_argument('-n', '--name', type=str, default='Kegger',
                     help='''Determines font or svg group name''')
args.add_argument('-c', '--chars', type=str, default='REPLAC',
                     help='''Determines characters for which similarities are computed''')
args.add_argument('-d', '--dist', type=str, default='jaccard',
                     help='''Determines stroke distance type, one of [cos, jaccard, corr, overlap, sided] ''')
args.add_argument('--debug_draw', type=bool, default=False,
                      help='''debug draw''')
args.add_argument("-f", "--fff", help="a dummy argument to fool ipython", default="1")

args = args.parse_args()

plut.set_theme()

similarity_data = FontDataSource(os.path.join(args.output, 'stroke_similarities'), 'sim')
image_output_dir = utils.create_dir(os.path.join(args.output, 'stroke_similarities_images'))

skip_fonts = set([])

c = 0
cur_name = ''
plot = False
stroke_clusters = {}

if not args.debug_draw:
    ss.cfg.n_debug_dists = 0

if args.debug_draw:
    mfig = plut.MultiFigure()
    mfig.begin(size=(3,3))
name = args.name
print('Adding strokes')
for char in args.chars:
    if not name in stroke_clusters:
        stroke_clusters[name] = ss.create_stroke_clusters(name)

    #try:
    #Sd = sd_data.load_entry(name, char)
    #glyph = utils.load_json(os.path.join(glyph_dir, ge.glyph_name(name, char) + '.json'))
    glyph = ge.load_glyph(args.input, name, char)

    ss.add_strokes(stroke_clusters[name], glyph)
    if args.debug_draw:
        mfig.add_subplot()
        plt.title(name + ' ' + char)
        plut.stroke_shape(glyph['shape'], 'k')
        for i, stroke in enumerate(glyph['strokes']):
            plut.fill_shape(stroke['shape'], plut.default_color(i), alpha=0.75)
        plut.setup()
if args.debug_draw:
    mfig.end()

json_path = utils.create_dir(os.path.join(args.output, 'stroke_distances'))
n_entries = len(stroke_clusters)
start_from = '' #Quake Std'
for i, (name, clust) in enumerate(stroke_clusters.items()): 
    if start_from:
        if name != start_from:
            continue
        else:
            start_from = ''
    
    print('\n%d of %d. Computing distances for %s'%(i, n_entries, name))
    #dist = compute_distances(clust, sigma=1., use_sr=True)
    ss.compute_and_save_distances(clust, os.path.join(json_path, name + '.json'), 'overlap')
    similarity_data.add_entry(clust, name)
#%%
