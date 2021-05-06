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

# from common import paper_figure_path

reload(config)
_r(casa); _r(fs); _r(sd); _r(dp)

data_path = lambda f: os.path.join(os.path.expanduser("~/Dropbox/fontdata/"), f)
font_db = ttf.FontDatabase(data_path('fonts'))
#Sd = sd.create_stroke_decomposition((font_db, 'Old London', 'X'), label_junctions=False)
#Sd = sd.create_stroke_decomposition((font_db, 'HeavyHeap-Regular', 'X'), label_junctions=False)
Sd = sd.create_stroke_decomposition(data_path('svg/test_svgs/transitions.svg'), label_junctions=False)
print('done')
#%%
import strokestyles.draw as draw
import strokestyles.stroke_graph as sg
reload(draw)
plut.figure(3,3)
Sd.draw_shape_and_skeleton(draw_features=False)
draw.draw_forks(Sd.fskel, draw_ids=True, offset=[10,10], fontsize=4.5)
#draw.draw_forks(Sd.fskel, [n for n in Sd.MA if Sd.MA.degree(n)==1], draw_ids=True, offset=[10,10], fontsize=4.5)

plut.show()

#%%
#
from matplotlib.gridspec import GridSpec
reload(dp)
reload(sg)
sd.cfg.tangent_sleeve_tolerance = 0.3

# fi = 362
# fj = 9
# branch_i = Sd.fork_incident_branch(fi, 0)
# branch_j = Sd.fork_incident_branch(fj, 2)

# fi = 361
# fj = 51
# branch_i = Sd.fork_incident_branch(fi, 1)
# branch_j = Sd.fork_incident_branch(fj, 1)

def find_branch(Sd, fork, to):
    branches = Sd.fork_incident_branches(fork)
    for b in branches:
        if b[-1] == to:
            return b
    return None

def draw_straight_adjusted_branch(Sd, branch, endp, adjust=True, C=[]):
    ''' Draws the (optionally: adjust) path connecting branch_i to branch_j'''
    import strokestyles.junctions as jn

    seg = Sd.paths.get_branch_segment(Sd, branch)
    if not C:
        C = Sd.fork_concavities(branch[0])
    lig, nlig, p, t = Sd.paths.get_ligature_and_hermite_point(Sd, seg, C)

    if adjust:
        #seg =
        seg[0].p = endp
        seg[0].r = nlig[0].r
        seg[:len(lig)] = jn.straighten_segment(seg[:len(lig)])

    sg.draw_path_segment(Sd, seg, plut.default_color(0), linewidth=0, alpha=1, disk_color=dp.style.color_disk, disk_alpha=0.15, sample=False)
    sg.draw_path_segment(Sd, seg, plut.default_color(0), linewidth=dp.style.lw_thick, alpha=1, disk_alpha=0.0, sample=False)
#endf


#branch_j = Sd.fork_incident_branch(fj, 1)
dp.style.tangent_len = 50
dp.style.lw_thick = 2

disks = Sd.MA.graph['disks']

branch_i = find_branch(Sd, 1284, 1745)
branch_j = find_branch(Sd, 1284, 2023)
p = (disks[branch_i[0]].center + disks[branch_j[0]].center)/2
#box = geom.make_centered_rect(p + [-10,0], [280, 190])
box = geom.make_centered_rect(p + [0,-10], [390, 280])

gs = GridSpec(2, 3)
plut.figure_points(237, 140, dpi=200)

def draw_branch_ligature(Sd, branch, endp, draw_radii=False):
    ''' Draws the ligatures for branch_i and branch_j, together with tangents
    and the intermediate connecting (branch) path'''
    seg = Sd.paths.get_branch_segment(Sd, branch)
    C = Sd.fork_concavities(branch[0])

    lig_i, nlig_i, pi, ti = Sd.paths.get_ligature_and_hermite_point(Sd, seg, C)
    #plut.stroke_poly(sd.segment_to_poly(seg), 'r', closed=False, linewidth=dp.style.lw_thick, linestyle=':')
    plut.stroke_poly(sd.segment_to_poly(lig_i), 'r', closed=False, linewidth=dp.style.lw_thick)
    plut.stroke_circle(lig_i[-1].p, lig_i[-1].r, dp.style.color_disk, linewidth=0.5, alpha=0.5)
    plut.draw_line(lig_i[-1].p, endp, 'k', linestyle=':', linewidth=0.25)
    plut.fill_circle(endp, 5, 'k')

plt.subplot(gs[0,0])

Sd.draw_shape_and_skeleton(draw_features=False)
sg.draw_adjusted_branch_path(Sd, branch_i, branch_j, adjust=False)
plut.setup(axis_limits=box)

plt.subplot(gs[0,1])
Sd.draw_shape_and_skeleton(draw_features=False)
dp.draw_path_ligatures(Sd, branch_i, branch_j, draw_radii=True)
plut.setup(axis_limits=box)

plt.subplot(gs[0,2])
Sd.draw_shape_and_skeleton(draw_features=False)
sg.draw_adjusted_branch_path(Sd, branch_i, branch_j)
plut.setup(axis_limits=box)

branch = find_branch(Sd, 638, 2503)
root = find_branch(Sd, 638, 1189)
p = disks[branch[0]].center
#box = geom.make_centered_rect(p + [-10,0], [280, 190])
box = geom.make_centered_rect(p + [0,-10], [390, 280])
c, = Sd.fork_concavities(branch[0])
pc = Sd.fskel.feature_point(c)
pr = disks[root[-1]].center
endp = (pc + pr)/2

plt.subplot(gs[1,0])

Sd.draw_shape_and_skeleton(draw_features=False)
draw_straight_adjusted_branch(Sd, branch, endp, adjust=False)
plut.setup(axis_limits=box)

plt.subplot(gs[1,1])
Sd.draw_shape_and_skeleton(draw_features=False)
draw_branch_ligature(Sd, branch, endp)
plut.setup(axis_limits=box)

plt.subplot(gs[1,2])
Sd.draw_shape_and_skeleton(draw_features=False)
draw_straight_adjusted_branch(Sd, branch, endp, adjust=True)
plut.setup(axis_limits=box)

plt.tight_layout()
plut.save_tight('adjustments.pdf')
plt.show()
#%%
