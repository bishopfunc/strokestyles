#%%
from importlib import reload
_r = reload
import os, sys, json
import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
import autograff.geom.euler_spiral as es
import autograff.ttf as ttf
import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt

import csfs.casa as casa
import strokestyles.feature_skeleton as fs
import strokestyles.stroke_decomposition as sd
import strokestyles.common as cmn
import strokestyles.config as config
import strokestyles.debug_plot as dp
import strokestyles.draw as dd
from matplotlib.gridspec import GridSpec
reload(config)
reload(fs)
reload(dd)
_r(casa); _r(fs); _r(sd); _r(dp)
data_path = lambda f: os.path.join(os.path.expanduser("~/Dropbox/fontdata/svg"), f)
db = ttf.FontDatabase(os.path.expanduser("~/Dropbox/fontdata/fonts"))

#casa.cfg.max_radius_height_ratio = 0.4
casa.cfg.feature_saliency_thresh = 0 #1e-20
casa.cfg.max_radius_height_ratio = 0.3
sd.cfg.crossing_association = 0.2 #5 #5 #0.2 #14
# sd.cfg.stop_at_junctions = True
sd.cfg.distance_falloff = 100

save_steps = []
Sd = sd.create_stroke_decomposition((db, "Times New Roman", 'B'), label_junctions=False)
Sd.compute_splits()

#Sd = sd.create_stroke_decomposition((db, 'Impact', 'A'), save_steps=save_steps)
#Sd = sd.create_stroke_decomposition(data_path('test_svgs/a-assignment-1.svg'), save_steps=save_steps)
# Sd = sd.create_stroke_decomposition(data_path('test_svgs/k-example.svg'), save_steps=save_steps)
# Sd = sd.create_stroke_decomposition(data_path('test_svgs/Atest3.svg'), save_steps=save_steps)
#Sd = sd.create_stroke_decomposition(data_path('test_svgs/fixed-corner-2.svg'), save_steps=save_steps) # Misdetected elbow
#
# Sd = sd.create_stroke_decomposition(data_path('silhouettes/letter-B.svg'), save_steps=save_steps) # Misdetected elbow
print('done')
#%%
reload(plut)
import strokestyles.splits as spl
box = geom.bounding_box(Sd.shape, 10)
gs = GridSpec(1, 4, width_ratios=[1, 1, 1, 0.3])
plut.figure_points(237,70, dpi=300)
plt.subplot(gs[0])
Sd.draw_shape_and_skeleton(draw_features=False)
spl.plot_edges(Sd.fskel, Sd.geometrically_valid_splits)
plut.setup(axis_limits=box)
plt.subplot(gs[1])
Sd.draw_shape_and_skeleton(draw_features=False)
spl.plot_edges(Sd.fskel, Sd.structurally_valid_splits)
plut.setup(axis_limits=box)
plt.subplot(gs[2])

W = [spl.split_score(Sd, Sd.splits[sd.pair(a,b)]) for a, b in Sd.H.edges()]
cbar = plut.ColorBar(W)
Sd.draw_shape_and_skeleton(draw_features=False)
for w, (a, b) in zip(W, Sd.H.edges()):
    plut.draw_line(Sd.fskel.feature_point(a), Sd.fskel.feature_point(b), cbar.color(w), linewidth=1.)
#spl.plot_edges(Sd.fskel, Sd.H.edges())
plut.setup(axis_limits=box)
plt.subplot(gs[3])
cbar.draw(shrink=2, drawedges=True)
plut.setup(axis_limits=geom.scale_rect(box, [0.3,1]))
plt.savefig('split_selection.pdf')
plt.show()
