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
sd.cfg.stop_at_junctions = False
sd.cfg.distance_falloff = 100

save_steps = []
# Sd = sd.create_stroke_decomposition((db, 'Ultra Regular', 'R'), save_steps=save_steps)
#Sd = sd.create_stroke_decomposition((db, 'Impact', 'A'), save_steps=save_steps)
#Sd = sd.create_stroke_decomposition(data_path('test_svgs/a-assignment-1.svg'), save_steps=save_steps)
#Sd = sd.create_stroke_decomposition(data_path('test_svgs/k-example.svg'), save_steps=save_steps)
#Sd = sd.create_stroke_decomposition(data_path('test_svgs/A-bold-1.svg'), save_steps=save_steps)
Sd = sd.create_stroke_decomposition(data_path('test_svgs/A-bold-6.svg'), save_steps=save_steps)
#Sd = sd.create_stroke_decomposition(data_path('test_svgs/fixed-corner-2.svg'), save_steps=save_steps) # Misdetected elbow
#
# Sd = sd.create_stroke_decomposition(data_path('silhouettes/letter-B.svg'), save_steps=save_steps) # Misdetected elbow
print('done')
#%%

def branch_contour_and_node_pos(Sd, branch):
    P = fs.branch_contour(branch, Sd.vpos)
    f = geom.chord_interpolation(P)
    return P, f(0.5)

def draw_arc(a, b, theta):
    arc = geom.arc_points(a, b, theta)
    plut.stroke_poly(arc, 'r', linewidth=0.5, closed=False)

def draw_stroke_graph(self, Sd):
    G = self.G
    sid_pos = {}
    center = geom.rect_center(geom.bounding_box(Sd.shape))

    for sid in G.nodes():
        bid = self.segment_to_branch[sid]
        branch = Sd.fskel.bid_to_branch[bid]
        P, p = branch_contour_and_node_pos(Sd, branch)
        sid_pos[sid] = p
        plut.stroke_poly(P, np.ones(3)*0.5, closed=False, linewidth=0.25)
        plut.fill_circle(p, 20, 'k')

    for a, b in G.edges():
        pa, pb = sid_pos[a], sid_pos[b]
        if geom.left_of(center, pa, pb):
            ang = -1.8
        else:
            ang = 1.8
        # hack
        if pa[1] < center[1] and pb[1] < center[1]:
            ang = -ang
        draw_arc(sid_pos[a], sid_pos[b], ang)

def draw_paths(self, Sd, linewidth=1.0, alpha=0.8, smooth=0, path_smooth=None, ioffset=0, color=None, fill=True):
    from strokestyles.disk_rasterizer import DiskRasterizer
    import strokestyles.stroke_graph as sg
    rast = DiskRasterizer(Sd, raster_size=1024)
    inv_mat = np.linalg.inv(rast.mat)
    comps = list(sg.connected_component_subgraphs(self.G))
    k = 0

    for i, comp in enumerate(comps):
        if color is None:
            clr = np.array(plut.default_color(i + ioffset))
        else:
            clr = color
            #white = np.ones(3)
            #clr = np.clip(clr + (white - clr) * (-0.4), 0, 1)
            #alpha = 1
        path = self.find_path(Sd, comp)
        pieces = self.get_piecewise_segments(Sd, path)
        Ps = []
        lclr = 'k'


        for i, segs in enumerate(pieces):
            if sg.segment_to_bid(segs[0]) in self.grouped:
                a = 0.7
                lclr = 'w'
                clr = 'k'
                lw = 1
                zorder = 500
            else:
                a = 0.2 #alpha
                clr = plut.colors.cyan
                lw = 0.5
                zorder = 100
                #clr = plut.defualt_color(i)
            # clr = plut.default_color(k)
            # k += 1
            # dp.draw_path_segments(self.Sd, segs, clr, linewidth=linewidth, alpha=alpha)
            # continue

            imd = rast.create_image()
            stroke_info = rast.draw_path_segment(
                    imd, sg.segments_to_path(segs), smooth=path_smooth
                )
            Ps.append(np.array([p.p for p in stroke_info['path']]).T)

            im = np.array(imd[0])
            ctrs = sg.imaging.find_contours(im)
            if ctrs:
                ctrs = geom.affine_mul(inv_mat, ctrs)
            if smooth > 0:
                ctrs = [geom.gaussian_smooth_contour(P, smooth) for P in ctrs]
                # ctrs = [geom.uniform_sample_spline(P, self.Sd.ds, smooth_k=smooth) for P in ctrs]
            plut.fill_shape(ctrs, clr, alpha=a, zorder=zorder)
            #plut.stroke_shape(ctrs, 'k', linewidth=0.25)
        
        plut.stroke_shape(
            Ps, lclr, closed=False, linewidth=lw, zorder=zorder+100
        ) #np.array(clr) * 0.5

steps = [0, 1, 2, 4, -1]
gs = GridSpec(2, len(steps))
plut.figure_points(237, 100)
s = 0.95
for j,i in enumerate(steps): # [-3,-2,-1]: #[0, 1, 2, 3, -1]:
    step = save_steps[i]
    plt.subplot(gs[0, j])
    plut.stroke_shape(Sd.shape, 'k', alpha=0.5, linewidth=0.25)
    #draw_paths(step, Sd, alpha=a, linewidth=3.0, path_smooth=2, fill=False)
    draw_stroke_graph(step, Sd)

    plut.setup(axis_limits=geom.scale_rect(Sd.rect, s))
    a = 0.2
    if i==0:
        a = 0.4
    
    plt.subplot(gs[1, j])
    plut.stroke_shape(Sd.shape, 'k', alpha=0.5, linewidth=0.25)
    draw_paths(step, Sd, alpha=a, linewidth=1.0, path_smooth=2) #, color='k') #plut.colors.cyan)
    plut.setup(axis_limits=geom.scale_rect(Sd.rect, s))
#Sd.paths.draw_paths(Sd, alpha=0.5, linewidth=0.5, path_smooth=2)
##dd.draw_forks(fskel, [], draw_ids=True, fontsize=5, offset=[10, 0])
plt.gcf().subplots_adjust(wspace=0, hspace=0)
plt.savefig('a_steps.pdf')
plt.show()
#mfig.end('k_steps.pdf') #padding=-0.1)

