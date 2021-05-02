from importlib import reload
import matplotlib.pyplot as plt
import autograff.plut as plut
import autograff.geom as geom
from autograff.graph import graph_branches, branch_contour
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import csfs.casa as casa

reload(plut)

def draw_all_feature_tangents(fskel, clr='r', signs=[-1]):
    points = fskel.MA.graph['points']
    features = fskel.features
    feature_tangents = fskel.feature_tangents
    feature_tangent_origins = fskel.feature_tangent_origins
    

    features = fskel.features
    for i in range(len(features)):
        f = features[i]
        if not f.sign in signs:
            continue        
        bisector = np.zeros(2)
        for side in range(2):
            p = feature_tangent_origins[i][side]
            v = feature_tangents[i][side]
            bisector += v
            plut.draw_arrow(p, p + v*70, clr)
            
        bisector = geom.normalize(bisector)
        draw_tangent(points[features[i].i], bisector, clr=np.ones(3)*0.5)
    #endfor
#endf
        
def draw_branch(MA, branch, clr='r', linewidth=1.):
    if type(MA) != nx.Graph:
        MA = MA.MA
    vpos = MA.graph['vpos']
    P = branch_contour(branch, vpos)
    plut.stroke_poly(P, clr, closed=False, linewidth=linewidth)
    

##############################################################################
## Debug-draw utils, useful for plotting while in PDB

def debug_branches(MA, branch):
    plt.cla()
    plt.figure(figsize=(4,4))
    shape = MA.graph['shape']
    plut.stroke_shape(shape, 'k')
    casa.draw_skeleton(MA, alpha=0.5)


    vpos = MA.graph['vpos']
    
    if len(branch):
        if type(branch[0]) != list:
            branches = [branch]
        else:
            branches = branch
    else:
        branches = []
        
    for branch in branches:
        P = branch_contour(branch, vpos)
        plut.stroke_poly(P, 'r', closed=False, linewidth=2.)

    plut.show(axis_limits=geom.bounding_box(shape, 100))
#endf

def draw_forks_and_bisectors(fskel, forks=[]):
    MA = fskel.MA
    points_to_nodes = fskel.points_to_nodes
    flat = fskel.flat_shape
    disks = MA.graph['disks']
    if not forks:
        forks = [n for n in MA.nodes() if MA.degree(n) > 2]
    
    for fork in forks:
        plut.stroke_circle(disks[fork].center, disks[fork].r, 'c', alpha=0.3)
    for i, f in enumerate(fskel.features):
        if f.sign >= 0:
            continue
        p = fskel.feature_point(i)
        b = fskel.feature_bisector(i)
        draw_tangent(p, b, 'c')

        a, b = f.anchors
        if a in points_to_nodes:
            plut.draw_line(flat.flat[:,a], disks[points_to_nodes[a]].center, 'r')
        if b in points_to_nodes:
            plut.draw_line(flat.flat[:,b], disks[points_to_nodes[b]].center, 'r')
                
        #plut.draw_line(disks[])
#endf

def draw_forks(fskel_or_MA, forks=[], draw_ids=False, offset=[30,30], fontsize=6):
    if type(fskel_or_MA) == nx.Graph:
        MA = fskel_or_MA
    else:
        MA = fskel_or_MA.MA

    disks = MA.graph['disks']
    if not forks:
        forks = [n for n in MA.nodes() if MA.degree(n) > 2]

    for fork in forks:
        plut.fill_circle(disks[fork].center, disks[fork].r, 'c', alpha=0.3)
        if draw_ids:
            plt.text(*disks[fork].center+offset, '%d'%(fork), color='k', fontsize=fontsize, va=np.random.choice(['center', 'top', 'bottom']))

def debug_forks(fskel_or_MA, forks=[], figsize=(6,6), offset=[30,30], fontsize=6):
    if type(fskel_or_MA) == nx.Graph:
        MA = fskel_or_MA
    else:
        MA = fskel_or_MA.MA

    disks = MA.graph['disks']
    
    plt.clf()
    plt.figure(figsize=figsize)
    plut.stroke_shape(MA.graph['shape'], 'k')
    casa.draw_skeleton(MA)
    draw_forks(MA, forks, True, offset=offset, fontsize=fontsize)
    plut.show(axis_limits=geom.bounding_box(MA.graph['shape'], 100))
#endf
    

def debug_ligatures(fskel, F=[], draw_labels=False):
    import strokestyles.feature_skeleton as fs
    if type(fskel) != fs.FeatureSkeleton:
        fskel = fskel.fskel
    MA = fskel.MA

    plt.clf()
    plt.figure(figsize=(5,5))
    plut.stroke_shape(MA.graph['shape'], 'k')
    casa.draw_skeleton(MA)
    draw_ligatures(fskel, F, draw_labels)
    plut.show(axis_limits=geom.bounding_box(MA.graph['shape'], 100))

def draw_ligatures(fskel, F=[], draw_labels=False, color='k'):
    import strokestyles.feature_skeleton as fs
    if type(fskel) != fs.FeatureSkeleton:
        fskel = fskel.fskel
    MA = fskel.MA
    features = MA.graph['features']
    disks = MA.graph['disks']
    points = MA.graph['points']

    vpos = MA.graph['vpos']
    if not F:
        F = list(range(len(fskel.features)))

    for i, fi in enumerate(F):
        if fi is None:
            continue
        f = features[fi]
        s = f.sign
        r = f.r
        if s >= 0:
            continue

        clr = 'r'
        #plut.fill_circle(f.center, max(f.r, 1), clr, alpha=0.5)
        if draw_labels:
            plt.text(*f.center+[20,20], '%d'%(fi), color='k')
        ribs = fskel.contact_to_ribs[fi]
        for i, n in ribs:
            plut.draw_line(points[i], vpos[n], color, alpha=0.5, linewidth=0.25)
#endf


def debug_skeleton(MA):
    plt.clf()
    plt.figure(figsize=(4,4))
    plut.stroke_shape(MA.graph['shape'], 'k', alpha=0.5, linestyle=':')
    vpos = MA.graph['vpos']    
    SMA = [branch_contour(branch, vpos) for branch in graph_branches(MA)]
    plut.stroke_shape(SMA, 'k', closed=False, alpha=0.7)
    plut.show(axis_limits=geom.bounding_box(MA.graph['shape'], 100))
    #casa.draw_skeleton(fskel.MA_full, clr='m', alpha=0.2)
    #casa.draw_skeleton(fskel.MA, 'r', alpha=1.)
#endf

def debug_hermite_pair(fskel, hermite_pair, l=200, figsize=(4,4)):
    plt.clf()
    plt.figure(figsize=figsize)
    fskel.draw_shape_and_skeleton()
    draw_tangent(*hermite_pair[0], 'r', l)
    draw_tangent(*hermite_pair[1], 'b', l)
            
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))
#endf

            
def draw_tangent(p, v, clr='#009FE3', len=80, alpha=1., scale=5, linewidth=2., zorder=None):
    plut.draw_arrow(p, p + v*len, clr, alpha=alpha, linewidth=linewidth, zorder=zorder)
    #plut.fancy_arrow(p, p + v*len, clr, alpha=alpha, linewidth=linewidth)
    #plut.draw_line(p, p + v*len, clr, alpha=alpha, linewidth=linewidth)
    

def debug_tangent(fskel, p, v, l=200):
    plt.clf()
    plt.figure(figsize=(3,3))
    fskel.draw_shape_and_skeleton()
    draw_tangent(p, v, 'r', l)
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))
#endf


def debug_tangents(fskel, clr='r', signs=[-1]):
    plt.clf()
    plt.figure(figsize=(3,3))
    fskel.draw_shape_and_skeleton()
    draw_all_feature_tangents(fskel, clr, signs)        
    plut.show()
#endf
