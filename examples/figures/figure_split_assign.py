#%%
from __future__ import division
from importlib import reload
import time
import math
import pdb
import copy
import numpy as np
import os, sys
import matplotlib.pyplot as plt
import networkx as nx

import module_paths

from scipy.ndimage.filters import gaussian_filter1d
import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
reload(geom)
import pdb

import strokestyles.common as cmn
reload(cmn)
from strokestyles.common import *
import csfs.path_sym as sym
reload(sym)
import strokestyles.outline_analysis as oa
reload(oa)
import strokestyles.feature_skeleton as fs
reload(fs)
import strokestyles.stroke_decomposition as sd
reload(sd)
import strokestyles.junction_parsing as jp
reload(jp)

from autograff.gauss import *


svgs = SvgIterator('/Users/colormotor/develop/autograff/python/projects/graffitype/data/svg', flip_y=False)
#cfg.input = '/Users/colormotor/Dropbox/data/databases/makemehanzi_kim/svg'

#for S, name, char in fonts.iterate(fonts=['Times New Roman Bold', 'Army Expanded', 'Japanese 3017', 'Old London'], chars='ARM'):

reload(plut)
save_figs = False

svg_subset = ['split_assign_comp_rounded_2'] #['split_assign_T1', 'split_assign_T2', 'split_assign_T_double', 'split_assign_T2_lim', 'split_assign_comp_rounded_2'] #, 'y-parse-01', 'elbow-parse-01', 't-parse-01'] #, 'crossing-01', 'crossing-01', 'crossing-01'] #'cola'] #'a-cursive'] #'milk'] #'japan_r'] #'3y_01'] #'flow_test_01'] #'roof-4'] #'cross_02'] #, 'Y_01', 'cross_01', 'elbow_01', 'blunt_01', 'null_01'] #['tthin'] #'3cross'] #'crossing-weird-01'] #['a-cursive'] # monkey is interesting case

save_figs = False
figsize=(7, 7)

sd.cfg.debug_faces = False
skip_passes = [] #'shape_segmentation'] #, 'gmms']
if sd.cfg.debug_faces:
    skip_passes += ['gmms']
    
iterator = svgs.iterate(paths=svg_subset, union=True, size=200) #, size=100)
   
oa.cfg.smoothing = 0.2
oa.cfg.vma_thresh = 0.2
sd.cfg.draw_features = False
sd.cfg.draw_histogram = False


plut.figure_inches(3.9,1.3,dpi=300)
import matplotlib.gridspec as gridspec
gs = gridspec.GridSpec(1,5) # width_ratios=[1.6,1,1])

titles = ['(a)', '(b)', '(c)', '(d)', '(e)'] 
#branch_inds = [(5,-1),(5,-1)]
for i, (S, name, char, glyph_data) in enumerate(iterator): #svgs.iterate(paths=svg_subset):

    ind = i #[1, 3, 0, 2][i]
    ax = plt.subplot(gs[0,i])
    #plt.subplot(1, len(svg_subset), i+1)
    #plut.boldtitle(titles[i])
    MA, exterior_MA = oa.compute_skeleton_and_features(S)
    #fs.debug_plot.active = False
    fskel = fs.FeatureSkeleton(S, MA, exterior_MA, glyph_data)
    sd.cfg.debug_flow = True
    Sd = sd.StrokeDecomposition(fskel)
    Sd.label_junctions()
    Sd.draw_shape_and_skeleton(draw_spokes=False)
    
    for i, j in enumerate(Sd.junctions):
        if len(j.C) == 2:
            a, b = j.C
            if sd.pair(a, b) in Sd.splits:
                #pdb.set_trace()
                clr = plut.default_color(i)
                split = Sd.splits[sd.pair(a,b)]
                sd.plot_edges(Sd, [(a,b)], clr=clr, linewidth=3)
                for branch in split.branches:
                    sd.draw_branch(Sd, branch, color=clr, linewidth=3)
        else:
            print(j.kind)
            print(j.C)
    plut.setup()
    plut.set_axis_limits(geom.make_rect(0, 0, 300, 300), ax=ax, invert=True)    

#plt.tight_layout()
plt.savefig('split_assign.pdf')
plt.show()
#%%
import matplotlib

[i for i in matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
if 'times' in i.lower()]