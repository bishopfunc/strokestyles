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
    for sid in G.nodes():
        bid = self.segment_to_branch[sid]
        branch = Sd.fskel.bid_to_branch[bid]
        P, p = branch_contour_and_node_pos(Sd, branch)
        sid_pos[sid] = p
        plut.stroke_poly(P, np.ones(3)*0.5, closed=False, linewidth=0.25)
        plut.fill_circle(p, 20, 'k')

    for a, b in G.edges():
        draw_arc(sid_pos[a], sid_pos[b], -1.8)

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

steps = [0, 1, 2, 3, -1]
gs = GridSpec(2, len(steps))
plut.figure_points(237, 100)
s = 0.95
for i in steps: # [-3,-2,-1]: #[0, 1, 2, 3, -1]:
    step = save_steps[i]
    plt.subplot(gs[0, i])
    plut.stroke_shape(Sd.shape, 'k', alpha=0.5, linewidth=0.25)
    #draw_paths(step, Sd, alpha=a, linewidth=3.0, path_smooth=2, fill=False)
    draw_stroke_graph(step, Sd)

    plut.setup(axis_limits=geom.scale_rect(Sd.rect, s))
    a = 0.2
    if i==0:
        a = 0.4
    
    plt.subplot(gs[1, i])
    plut.stroke_shape(Sd.shape, 'k', alpha=0.5, linewidth=0.25)
    draw_paths(step, Sd, alpha=a, linewidth=1.0, path_smooth=2) #, color='k') #plut.colors.cyan)
    plut.setup(axis_limits=geom.scale_rect(Sd.rect, s))
#Sd.paths.draw_paths(Sd, alpha=0.5, linewidth=0.5, path_smooth=2)
##dd.draw_forks(fskel, [], draw_ids=True, fontsize=5, offset=[10, 0])
plt.gcf().subplots_adjust(wspace=0, hspace=0)
plt.savefig('a_steps.pdf')
plt.show()
#mfig.end('k_steps.pdf') #padding=-0.1)


#%%
import autograff.gauss.gmm as gmm
from scipy.stats import multivariate_normal

def disk_to_covariance(r, scale_fac=4):
    ''' Create spherical covariance given a radius'''
    return np.eye(2) * ((r * r)/(scale_fac**2))


from scipy.stats import multivariate_normal
def gmm_likelihood(mog, X):
    Mu, Sigma, W = mog
    m = len(W)
    resp = np.zeros((len(X), m))
    for k in range(m):
        prior = W[k]
        likelihood = multivariate_normal(Mu[k], Sigma[k]).pdf(X)
        resp[:, k] = prior * likelihood
    return resp

def find_gmm_disk(fskel, branch):
    flexures = fskel.MA.graph['flexures']
    for v in branch[1:]:
        if v in flexures:
            m = flexures[v]
            plut.draw_line(disks[v].center, fskel.feature_point(m), 'r', linestyle=':')
            plut.draw_marker(fskel.feature_point(m), 'b', marker='s', markersize=4)
            break
    return v

def draw_concavity_ribs(fskel, C, color_map={}):
    MA = fskel.MA
    features = MA.graph['features']
    disks = MA.graph['disks']
    points = MA.graph['points']
    vpos = MA.graph['vpos']

    for i, fi in enumerate(C):
        if fi is None:
            continue

        f = features[fi]

        #plut.fill_circle(f.center, max(f.r, 1), clr, alpha=0.5)

        ribs = fskel.contact_to_ribs[fi]
        for i, n in ribs:
            clr = 'k'
            if n in color_map:
                clr = plut.default_color(color_map[n])
            plut.draw_line(points[i], vpos[n], clr, alpha=0.75, linewidth=0.5)

def sector_concavities(fskel, pie, sector, debug_draw=True):
    # branches on the side of this sector
    branches = pie.get_sector_adjacent_branches(sector)
    if debug_draw:
        for branch in branches:
            fs.draw_branch(fskel.MA, branch, 'k', linewidth=1.5)

    # Concavities that are in sector and are part of an ligature region overlapping the branches
    C = set()
    invalid = set()
    for v in sum(branches, []):
        Cv = fskel.get_ligature_region_concavities_for_vertex(v)
        for c in Cv:
            if c in invalid:
                continue
            if not pie.is_feature_in_sector(c, j):
                invalid.add(c)
                continue
            C.add(c)

    # Construct GMM
    a = find_gmm_disk(fskel, branches[0])
    b = find_gmm_disk(fskel, branches[1])

    Mu = np.array([disks[fork].center,
                       disks[a].center,
                       disks[b].center])

    R = [disks[fork].r, disks[a].r, disks[b].r]

    cscale = 10 #max(R)/c_separation(Mu, 0.5) #2 # max(R)/c_separation(Mu, 3)
    Sigma = np.array([disk_to_covariance(r, cscale) for r in R])
    weights = np.ones(3)/3
    mog = (Mu, Sigma, weights)

    for i, n in enumerate([fork, a, b]):
        plut.plot_gauss(Mu[i], disk_to_covariance(R[i], 2), color=plut.default_color(i), alpha=0.3)

    C = list(C)
    if not C:
        return -1

    # Ligature points and corresponding concavities
    def ligature_points(c):
        lig = fskel.ligature_vertices[c]
        pts = [vpos[n] for n in lig]
        return pts

    X, Xc, Xn = [], [], []
    for c in C:
        lig = list(fskel.ligature_vertices[c])
        pts = [vpos[n] for n in lig]
        X += pts
        Xn += lig
        Xc += [c for _ in lig]

    if debug_draw:
        nc = 150
        xx, yy = np.meshgrid(np.linspace(rect[0][0], rect[1][0], nc),
                             np.linspace(rect[0][1], rect[1][1], nc))
        xxx = np.array([xx.ravel(), yy.ravel()]).T
        zz = gmm.gmm_sample_logprobabilities(mog, xxx)
        zz = zz.reshape((nc,nc))
        plt.contour(xx, yy, zz, 14, linewidths=0.15, alpha=0.5)

    X = np.array(X)
    P = gmm_likelihood(mog, X)
    labels = gmm.gmm_predict(mog, X)

    color_map = {}
    for l, n in zip(labels, Xn):
        color_map[n] = l

    if debug_draw:
        bar = plut.ColorBar(P)
        for p, i in zip(X, labels):
            plut.fill_circle(p, 7, plut.default_color(i), zorder=1000) #bar.color(d)) #
        draw_concavity_ribs(fskel, C, color_map)

    # Single point selection
    Pfork = []
    Cfork = []
    pts = []
    lik = []
    # for p, label, c, x in zip(P, labels, Xc, X):
    #     if label==0:
    #         Pfork.append(((p[0]+1)/(np.sum(p)+3))) # Add-one (Laplace) smoothing
    #         #Pfork.append(((p[0]))) #/(np.sum(p)+1e-15))) # Add-one (Laplace) smoothing
    #         lik.append(p[0])
    #         Cfork.append(c)
    #         pts.append(x)

    # multiple point
    Cfork = set()
    for label, c in zip(labels, Xc):
        if label==0:
            Cfork.add(c)
    Cfork = list(Cfork)
    for c in Cfork:
        Xl = np.array(ligature_points(c))
        L = gmm_likelihood(mog, Xl)[:,0]
        Pfork.append(np.sum(np.log(L)))

        #Cfork.append(c)
    print(Pfork)
    # Select best
    best = -1
    if Pfork:
        ind = np.argmax(Pfork)
        best = Cfork[ind]
        #if debug_draw:
        #    plut.fill_circle(pts[ind], 30, 'r')
        #best = Cs[np.argmax(Cprob)]
    for c in C:
        if c==best:
            clr = 'r'
        else:
            clr = np.ones(3)*0.5
        if debug_draw:
            plut.fill_circle(fskel.feature_point(c), 19, clr, zorder=2000)
    return best




disks = fskel.disks
vpos = fskel.vpos

gs = GridSpec(1, 2, width_ratios=[0.5, 1])
plut.figure_points(237,70)

forks = [803, 387]
sectors = [1, 0]
rects = [geom.make_rect(800, 400, 730, 630),
         geom.make_rect(150, 400, 1400, 650)]
for i in range(2):
    plt.subplot(gs[i])
    plut.figure_label(['a','b'][i], loc='left')
    fork = forks[i]
    j = sectors[i]

    disk = disks[fork]
    rect = rects[i] #geom.make_centered_rect(disk.center-[100,0], np.ones(2)*disk.r*6)
    pie = fs.ForkPie(fskel, fork)

    fskel.draw_shape_and_skeleton()
    plut.fill_poly(pie.sector_polygons[j], plut.colors.cyan, alpha=0.2)
    sector_concavities(fskel, pie, j)
    plut.setup(axis_limits=rect)

path = os.path.expanduser('~/Dropbox/research_2019/papers/strokestyles_paper/figures/drafts/assignment_gmm.pdf')
plut.save_tight(path)
plt.show()
