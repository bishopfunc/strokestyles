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


np.set_printoptions(precision=5, suppress=True)  # suppress scientific float notation

# https://joernhees.de/blog/2015/08/26/scipy-hierarchical-clustering-and-dendrogram-tutorial/#Selecting-a-Distance-Cut-Off-aka-Determining-the-Number-of-Clusters

path = '../../output/default'
fontname = 'Kegger' #Discourse Wide Light Fill'
chars = 'REPLACE'
save_figs = False
groups = ss.group_similar_strokes(path, chars, fontname, thresh=0.42, debug_draw=True)
gglyphs = ss.create_grouped_glyphs(path, chars, fontname, groups)

#def rasterize_glyph(name, groups):

#%%
import cv2
import gaugan
reload(gaugan)
import random
#random.seed(10)

gglyphs = ss.create_grouped_glyphs(path, 'R', fontname, groups)
mfig = plut.MultiFigure()
mfig.begin(size=(1.5,1.5), max_cols=len(gglyphs))
# colors = gaugan.RandomColorMap(selection=set(['skyscraper',
#                                               'dirt',
#                                               'flower',
#                                               'rock',
#                                               'truck',
#                                               'carrot',
#                                               'fruit',
#                                               'metal',
#                                               'laptop',
#                                               'moss'
#                                               ]
#                                               ))
# colors = gaugan.RandomColorMap(selection=set(['skyscraper',
#                                               'rock',
#                                               'refrigerator',
#                                               'rock',
#                                               'truck',
#                                               'railroad',
#                                               'motorcycle',
#                                               'metal',
#                                               'laptop',
#                                               'clock'
#                                               ]
#                                               ))
colors = gaugan.RandomColorMap(selection=set(['rock',
                                              'bush',
                                              'broccoli',
                                              'elephant',
                                              'giraffe',
                                              'leaves',
                                              'moss',
                                              'person',
                                              'salad',
                                              'fruit'
                                              ]
                                              ))
#colors = gaugan.RandomColorMap()
colors = {7:'rock',
          3:'giraffe',
          4:'leaves',
          6:'person',
          1:'sandwich',
          2:'salad',
          8:'zebra',
          9:'motorcycle',
          5:'kite'}

for g in gglyphs:
    rect = geom.bounding_box(g['shape'])
    rast = cmn.ShapeRasterizer(rect, raster_size=512, format='RGB', clearcolor=gaugan.color('sky'))
    for cluster_id, shapes in g['clusters'].items():
        clr = gaugan.color(colors[cluster_id]) #colors.color(cluster_id) #plut.default_color(cluster_id)
        #clr = tuple((np.array(clr)*255).astype(int))
        for shape in shapes:
           rast.fill(shape, clr)
        #rast.fill(g['shape'], clr)
    mfig.add_subplot()
    im = np.array(rast.im) #
    im = gaugan.get_image(np.array(rast.im), '5')
    #cv2.imwrite('cc.png', im[:,:,::-1])
    #im = cv2.imread('cc.png')
    plt.imshow(im[:,:,::-1])
    plut.setup(ydown=False)
mfig.end(padding=-0.6)
#%%

