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
Sd = sd.create_stroke_decomposition((db, "Times New Roman Bold", 'B'), label_junctions=False)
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
fork = 924
disk = Sd.disks[fork]
rect = geom.make_centered_rect(disk.center-[10,0], np.ones(2)*disk.r*6)
o = output['junctions'][fork]['other'][1]
plut.figure_points(237,70, dpi=300)
Sd.draw_shape_and_skeleton(draw_features=False)
l = 150
plut.draw_line(o['pl'], o['ins'], 'k', linewidth=0.5)
plut.draw_arrow(o['pl'], o['pl'] + o['tl']*l, 'r', head_width=3, linewidth=1)
plut.draw_arrow(o['ins'], o['ins'] + o['ttl']*l, 'r', head_width=3, linewidth=1)
plut.draw_line(o['pr'], o['ins'], 'k', linewidth=0.5)
plut.draw_arrow(o['pr'], o['pr'] + o['tr']*l, 'b', head_width=3, linewidth=1)
plut.draw_arrow(o['ins'], o['ins'] + o['ttr']*l, 'b', head_width=3, linewidth=1)
#plut.draw_arrow(o['pr'], o['pr'] + o['tr']*l, 'r', head_width=3, linewidth=1)
plut.setup(axis_limits=rect)
plt.savefig('elbowbad.pdf')
plt.show()
