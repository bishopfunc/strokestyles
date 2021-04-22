#%%
from importlib import reload
_r = reload
import os, sys, json, copy
import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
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

from common import paper_figure_path

reload(config)
_r(casa); _r(fs); _r(sd); _r(dp)

data_path = lambda f: os.path.join(os.path.expanduser("~/Dropbox/fontdata/"), f)
font_db = ttf.FontDatabase(data_path('fonts'))
#Sd = sd.create_stroke_decomposition((font_db, 'Old London', 'X'), label_junctions=False)
Sd = sd.create_stroke_decomposition((font_db, 'HeavyHeap-Regular', 'X'), label_junctions=False)

#%%
import strokestyles.draw as draw
reload(draw)
plut.figure(3,3)
Sd.draw_shape_and_skeleton(draw_features=False)
draw.draw_forks(Sd.fskel, draw_ids=True, offset=[10,10], fontsize=4.5)
plut.show()

#%%
from matplotlib.gridspec import GridSpec
reload(dp)
sd.cfg.tangent_sleeve_tolerance = 0.3

# fi = 362
# fj = 9
# branch_i = Sd.fork_incident_branch(fi, 0)
# branch_j = Sd.fork_incident_branch(fj, 2)

# fi = 361
# fj = 51
# branch_i = Sd.fork_incident_branch(fi, 1)
# branch_j = Sd.fork_incident_branch(fj, 1)

fi = 22
fj = 226
branch_i = Sd.fork_incident_branch(fi, 2)
branch_j = Sd.fork_incident_branch(fj, 1)
dp.style.tangent_len = 50
dp.style.lw_thick = 2

disks = Sd.MA.graph['disks']
p = (disks[fi].center + disks[fj].center)/2
#box = geom.make_centered_rect(p + [-10,0], [280, 190])
box = geom.make_centered_rect(p + [0,-10], [390, 280])

gs = GridSpec(2, 3)
plut.figure_points(237, 140, dpi=200)

plt.subplot(gs[0,0])
plut.boldtitle('(a)')
Sd.draw_shape_and_skeleton(draw_features=False)
Sd.paths.draw_scaffold(Sd)
plut.setup(axis_limits=box)

plt.subplot(gs[0,1])
plut.boldtitle('(b)')
Sd.draw_shape_and_skeleton(draw_features=False)
Sd.paths.draw_scaffold(Sd)
plut.setup(axis_limits=box)

plt.subplot(gs[0,2])
plut.boldtitle('(c)')
Sd.draw_shape_and_skeleton(draw_features=False)
Sd.paths.draw_scaffold(Sd)
plut.setup(axis_limits=box)

plt.subplot(gs[1,0])

Sd.draw_shape_and_skeleton(draw_features=False)
dp.draw_adjusted_branch_path(Sd, branch_i, branch_j, adjust=False)
plut.setup(axis_limits=box)

plt.subplot(gs[1,1])
plut.boldtitle('(d)')
Sd.draw_shape_and_skeleton(draw_features=False)
dp.draw_path_ligatures(Sd, branch_i, branch_j, draw_radii=True)
plut.setup(axis_limits=box)

plt.subplot(gs[1,2])
Sd.draw_shape_and_skeleton(draw_features=False)
dp.draw_adjusted_branch_path(Sd, branch_i, branch_j)
plut.setup(axis_limits=box)
plt.tight_layout()
plut.save_tight('adjustments.pdf')
plt.show()
#%%
