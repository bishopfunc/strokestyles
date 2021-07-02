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

reload(casa)
reload(fs)

data_path = lambda f: os.path.join(os.path.expanduser("~/Dropbox/fontdata/svg"), f)
db = ttf.FontDatabase(os.path.expanduser("~/Dropbox/fontdata/fonts"))
fskel = fs.create_feature_skeleton((db, 'Old London', 'R')) #ligature-l.svg'))
#fskel = fs.create_feature_skeleton(data_path('test_svgs/lig-test.svg')) #ligature-l.svg'))
print('done')
#%%
def draw_ligature(fskel, c, clr):
    segment, ribs = fskel.compute_ligature_segment(c)
    contact = fskel.features[c].contact
    P = fs.branch_contour(segment, fskel.vpos)
    if (geom.distance(contact[:,0], P[:,0]) <
        geom.distance(contact[:,-1], P[:,0])):
        contact = contact[:,::-1]

    #for n in segment:
    #    plut.stroke_circle(fskel.disks[n].center, fskel.disks[n].r, plut.colors.cyan, linewidth=0.25, alpha=0.25)
    plut.fill_poly(np.hstack([P, contact]), 'k', alpha=0.2)
    fs.draw_branch(fskel.MA, segment, clr, linewidth=1.5)
    plut.stroke_poly(contact, 'k', closed=False, linewidth=1.5, zorder=1000)
    plut.draw_line(fskel.disks[segment[0]].center, fskel.points[ribs[0]], 'c', linewidth=1) #0.75)
    plut.draw_line(fskel.disks[segment[-1]].center, fskel.points[ribs[1]], 'c', linewidth=1) #0.75)

plut.figure(3, 3)
fskel.draw_shape_and_skeleton()
for c in fskel.C:
    draw_ligature(fskel, c, 'r')
plut.setup()
#plt.savefig('ligature.pdf')
plt.show()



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
data_path = lambda f: os.path.join(os.path.expanduser("~/Dropbox/fontdata/svg/test_svgs"), f)
db = ttf.FontDatabase(os.path.expanduser("~/Dropbox/fontdata/fonts"))

casa.cfg.max_radius_height_ratio = 0.4
# fskel = fs.create_feature_skeleton(data_path("old-london-1.svg"))
# fskel = fs.create_feature_skeleton(data_path("amador-1.svg"))
#fskel = fs.create_feature_skeleton(data_path("old-london-2.svg"))
#fskel = fs.create_feature_skeleton(data_path("h-map.svg"))
fskel = fs.create_feature_skeleton(data_path("ligature-l.svg"))
name = db.find_font_name('Arial')
# fskel = fs.create_feature_skeleton((db, name, 'a'))
#%%
mfig = plut.MultiFigure()
mfig.begin()
mfig.add_subplot()
fskel.draw_shape_and_skeleton()
fs.draw_forks(fskel, draw_ids=True)
plut.setup()
mfig.end()
#%%

gs = GridSpec(1, 3)
plut.figure_points(237,100)

box = geom.bounding_box(fskel.branch_planar_map_shape(), 10)
plt.subplot(gs[0])
plut.figure_label('a')
# casa.draw_shape(fskel.shape)
# for branch in fskel.branches:
#     clr = 'k'
#     if casa.is_casa_only_branch(fskel.MA, branch):
#         clr = 'r'
#     plut.stroke_poly(fs.branch_contour(branch, fskel.vpos), clr, closed=False)
# #fskel.draw_shape_and_skeleton()
# for f in fskel.features:
#     if f.sign <= 0:
#         continue
#     plut.fill_circle(f.pos, 25, 'r', zorder=1000)
# plut.setup(axis_limits=box)

# plt.subplot(gs[1])
# plut.figure_label('b')
fskel.draw_shape_and_skeleton()
#plut.stroke_shape(fskel.branch_planar_map_shape()[:-1], 'r', closed=False, linewidth=0.5)

def stroke_circular_sector(center, r, theta1, theta2, clr, n=100, linewidth=1.5):
    dth = theta2 - theta1
    if dth < 0:
        dth = dth + np.pi*2

    #P = [center]
    P = [[center[0] + np.cos(th)*r, center[1] + np.sin(th)*r] for th in fs.mod_2pi(theta1 + np.linspace(0, dth, n))]
    plut.stroke_poly(np.array(P).T, clr, linewidth=linewidth, closed=False)

def sector_arc(pie, id, clr):
    th1, th2 = pie.sectors[id]
    r = min(np.linalg.norm(pie.spokes[id]),
            np.linalg.norm(pie.spokes[(id+1)%3]))
    stroke_circular_sector(pie.center, r, th1, th2, np.array(clr)*0.9)
    mid = fs.sector_arc_midpoint(pie.center, r, th1, th2)
    plut.fill_circle(mid, 15, 'k', zorder=100)

def draw_sector(pie, i):
    clr = plut.default_color(i)
    plut.stroke_circle(pie.center, pie.r, 'k', alpha=0.4, linewidth=0.25)
    plut.fill_poly(pie.sector_polygons[i], clr, alpha=0.25)
    sector_arc(pie, i, clr)

reffork = 11 #60
pie = fs.ForkPie(fskel, reffork)


for i in range(3):
    draw_sector(pie, i)

def branch_ligature_segments(fskel, branch):
    segs = [[]]
    for n in branch:
        if n in fskel.vertex_to_ligature_region:
            segs[-1].append(n)
        else:
            if segs[-1]:
                segs.append([])
    return [seg for seg in segs if seg]

def ligature_segments(fskel):
    segs = []
    for branch in fskel.branches:
        segs += branch_ligature_segments(fskel, branch)
    return segs

plut.setup(axis_limits=box)

plt.subplot(gs[1])
plut.figure_label('b')
fskel.draw_shape_and_skeleton()
ligs = ligature_segments(fskel)
for lig in ligs:
    plut.stroke_poly(fs.branch_contour(lig, fskel.vpos), 'r', closed=False, linewidth=1.5)
lig_endpts = set(sum([[lig[0], lig[-1]] for lig in ligs], []))
for i, c in enumerate(fskel.C):
    if c in fskel.contact_to_ribs:
        inds = fskel.features[c].contact_inds
        for i, n in fskel.contact_to_ribs[c]:
            if i != inds[0] and i != inds[-1]:
                continue
            #if i == inds[1] or i == inds[-2]:
            #    continue
            #if n not in lig_endpts:
            #    continue
            plut.draw_line(fskel.points[i], fskel.vpos[n], plut.colors.cyan, linewidth=0.25)
        plut.stroke_poly(fskel.features[c].contact, 'k', closed=False, linewidth=1.5)

plut.setup(axis_limits=box)

plt.subplot(gs[2])
plut.figure_label('c')
fskel.draw_shape_and_skeleton()
C = fskel.fork_concavities[reffork]
for c in C:
    i = pie.get_feature_sector(c)
    clr = plut.default_color(i)
    f = fskel.features[c]
    if f.r > 200:
        continue
    plut.fill_circle(f.pos, 25, clr)
plut.fill_circle(pie.center, 25, 'k')
plut.stroke_circle(pie.center, pie.r, 'k', alpha=0.5, linewidth=0.25)

def find_gmm_disk(fskel, branch):
    flexures = fskel.MA.graph['flexures']
    for v in branch[1:]:
        if v in flexures:
            m = flexures[v]
            plut.draw_line(fskel.disks[v].center, fskel.feature_point(m), 'r', linestyle=':')
            break
    return v


for branch in pie.incident_branches:
    a = find_gmm_disk(fskel, branch)
    disk = fskel.disks[a] #branch[-1]]
    plut.stroke_circle(disk.center, disk.r, 'k', alpha=0.5, linewidth=0.25)

plut.setup(axis_limits=box)

path = os.path.expanduser('~/Dropbox/research_2019/papers/strokestyles_paper/figures/drafts/localization.pdf')
plut.save_tight(path)
plt.show()
