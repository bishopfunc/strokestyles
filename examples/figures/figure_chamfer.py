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
import strokestyles.draw as ddn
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
#Sd = sd.create_stroke_decomposition((db, "Times New Roman Bold", 'B'), label_junctions=False)
Sd = sd.create_stroke_decomposition(data_path('test_svgs/k-example.svg'), label_junctions=False)
output = {}
Sd.label_junctions(output=output)

outputs=[]
outputs.append((Sd, output))
#%%
mfig = plut.MultiFigure()
mfig.begin()
for Sd, o in outputs:
    mfig.add_subplot()
    Sd.draw_shape_and_skeleton()
    dd.draw_forks(Sd.fskel, [], draw_ids=True, fontsize=5, offset=[10, 0])
    plut.setup()
mfig.end()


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
#box = geom.bounding_box(Sd.shape, 10)
#gs = GridSpec(1, 4, width_ratios=[1, 1, 1, 0.3])
# o = output['junctions'][fork]['other'][1]
fork = 331
disk = Sd.disks[fork]
rast = sd.DiskRasterizer(Sd)
# X = geom.affine_mul(rast.mat, o['concave_outline'])
MA = geom.affine_mul(rast.mat,[fs.branch_contour(branch, Sd.vpos) for branch in Sd.branches])
rect = geom.make_centered_rect(disk.center-[10,0], np.ones(2)*disk.r*6)
S = geom.affine_mul(rast.mat, Sd.shape)
plut.figure_points(237,70, dpi=300)
# plt.imshow(o['chamfer_im'], cmap='turbo')
plut.stroke_shape(MA, 'r', closed=False, linewidth=0.25)
# plut.stroke_shape(X, 'w', closed=False)
plut.stroke_shape(S, 'k', alpha=0.5, linewidth=0.25) #closed=False)
plut.setup(ydown=False)
plt.savefig('chamfer.pdf')
plt.show()
