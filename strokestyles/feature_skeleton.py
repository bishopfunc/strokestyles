''' Feature skeleton,
    maps MA to CSFs, computes CSF tangents, ligatures
    Still needs some cleanup, redunndant code from previous versions
    '''

from importlib import reload
import time, math, pdb, copy, os, sys
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from scipy.ndimage.filters import gaussian_filter1d

from collections import defaultdict, namedtuple
from itertools import (combinations,
                       permutations,
                       product,
                       groupby)

import autograff.graph as graph
reload(graph)
from autograff.graph import (graph_branches,
                             incident_branches,
                             branch_contour,
                             remove_node_safe,
    connected_component_subgraphs,
                             remove_edge_safe,
                             traverse_directed_nodes)
import autograff.geom.comp_geom as cgeom
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
#from autograff.gauss import *
from autograff.algorithms import UnionFind, dtw

import csfs.casa as casa
import csfs.voronoi_skeleton as vma
import strokestyles.common as cmn
reload(cmn)
from strokestyles.common import *

import strokestyles.draw as drw
from strokestyles.draw import *

import strokestyles.config as config

import csfs.path_sym as sym
from autograff.geom.simplify import dce
from autograff.geom.tangent_cover import tangent_cover

from strokestyles.cocircularity import ernst_association

cfg = config.cfg #lambda: None

# Debug flags
cfg.plot_fork_ids = False
cfg.debug_branch_stability = False
cfg.debug_fork_assignements = True
cfg.multi_pass_draw = True

cfg.fork_subset = set() # <- debug only
cfg.use_planar_sectors = True

pair = lambda a, b: frozenset([a, b])

# Branch indexing (directed and undirected)
def branch_key(branch):
    ''' identifier for a branch (directed)'''
    return tuple(branch[:2])
#end

def BID(branch):
    ''' Identifier for a branch (undirected)'''
    if len(branch)<=3:
        return frozenset(branch)
    return frozenset([branch[0], branch[1], branch[-2], branch[-1]])

# Main helper function
def create_feature_skeleton(input, size=150, flip_y=False, union=False):
    if type(input) == tuple:
        db, name, char = input
        shape, glyph_data = cmn.load_glyph(db, name, char, size)
    elif '.svg' in input:
        shape, glyph_data = cmn.load_svg(input, size=size, flip_y=flip_y, union=union)
    MA, exterior_MA, features = casa.compute_skeleton_and_features(shape)
    fskel = FeatureSkeleton(shape, MA, exterior_MA, glyph_data)
    return fskel

def compute_feature_skeleton(shape, glyph_data):
    MA, exterior_MA = casa.compute_skeleton_and_features(shape, fork_merge_thresh=0, size=glyph_data['height'])
    fskel = FeatureSkeleton(shape, MA, exterior_MA, glyph_data)
    return fskel

# Helper to call some functions with StrokeSkeleton also
def fskel_or_sd(v):
    if type(v) == FeatureSkeleton:
        return v
    return v.fskel

class OutlinePoint:
    ''' Outline point: maps an outline point to corresponding support segments or contact disk arc'''
    def __init__(self):
        self.support_segs = []
        self.contact = None

    #end

    @property
    def has_contact(self):
        return self.contact is not None

    @property
    def feature_index(self):
        if self.has_contact:
            return self.contact
        if self.support_segs:
            return self.support_segs[0].feature_index
        return None

    #end
#endcls

class ForkPie:
    ''' A "pie" constructs three sectors from branch intersections with a fork,
        sectors are delimited by "spokes" going from the fork center
        to the branch intersections with the disk outline
    '''

    def __init__(self, fskel, fork, branches=None, incident=[]):
        MA = fskel.MA
        disks = MA.graph['disks']

        self.fork = fork

        ##if fork==935:
        #    brk()
        self.sorted_angles, spokes, I, incident = get_incident_radial_angles_sorted(fskel, fork, branches=branches, incident=incident)

        # Sectors opposite to a branch (key)
        self.opposite_sectors = {branch_key(incident[I[i]]): (i+1)%len(I) for i in range(len(I))}

        # Sectors adjacent to a branch (left, right)
        self.adjacent_sectors = [{branch_key(incident[I[i]]): (i-1)%len(I) for i in range(len(I))},
                                 {branch_key(incident[I[i]]): (i)%len(I) for i in range(len(I))}]

        # Map from branch key to spokes
        self.spokes = spokes
        self.sectors = [(self.sorted_angles[i], self.sorted_angles[(i+1)%len(I)]) for i in range(len(I))]
        self.sector_angle = [sector_angle(th1, th2) for th1, th2 in self.sectors]

        self.data = {branch_key(branch): {} for branch in incident}

        self.center = disks[fork].center
        self.r = disks[fork].r
        self.fskel = fskel

        self.I = I

        self.sector_opposite_branches = [[] for i in range(len(I))]
        for i in range(len(I)):
            self.sector_opposite_branches[(i+1)%len(I)] = incident[I[i]]

        self.branches = {i: incident[I[i]] for i in range(len(I))}
        self.key_to_branch = {branch_key(branch):branch for branch in incident}
        self.incident_branches = [incident[I[i]] for i in range(len(I))]
        self.sector_indices = {branch_key(incident[I[i]]):i for i in range(len(I))}

        if cfg.use_planar_sectors:
            self.sector_polygons = [self.sector_visibility_polygon(i) for i in range(3)]
            self.sector_rasters = []
            for P in self.sector_polygons:
                im, mat = rasterize_shape([P], 512, src_rect=fskel.rect)
                self.sector_rasters.append(im)
            self.sector_mat = mat

    #endf

    def sector_visibility_polygon(self, i):
        p = self.sector_arc_midpoint(i, 0.5)
        P = cgeom.visibility_polygon_vertices(p, self.fskel.planar_map)
        if P:
            return np.array(P).T
        return np.zeros((2,0))

    def spoke(self, branch):
        return self.spokes[branch_key(branch)]
    #endf

    def get_other_branches(self, branch):
        ''' Get other branches incident to fork that are not branch'''
        key = branch_key(branch)
        return [b for k, b in self.key_to_branch.items() if k != key]

    def is_feature_in_sector(self, f, index):
        p = self.fskel.feature_point(f)
        return self.is_point_in_sector(p, index)

    def is_point_in_sector(self, p, index):
        if cfg.use_planar_sectors:
            im = self.sector_rasters[index]
            p = geom.affine_mul(self.sector_mat, p).astype(int)
            return im[p[1], p[0]] > 0

            P = self.sector_polygons[index]
            if not P.shape[1]:
                return False
            return geom.point_in_poly(p, P)
        else:
            th1, th2 = self.sectors[index]
            return point_in_circular_sector(p, self.center, th1, th2)
    #endf

    def get_feature_sector(self, f):
        for i in range(3):
            if self.is_feature_in_sector(f, i):
                return i
        return None
    #endf

    def are_all_branches_incident(self, branches):
        ''' Returns True if all the branches are incident to the fork'''
        incident_bids = set([BID(b) for b in self.incident_branches])
        bids = set([BID(b) for b in branches])
        return not (bids - incident_bids)
    #endf

    def get_common_adjacent_branch(self, a, b):
        if a==b:
            return None
        ba1, ba2 = self.get_sector_adjacent_branch_keys(a)
        bb1, bb2 = self.get_sector_adjacent_branch_keys(b)
        bk = set([ba1, ba2])&set([bb1, bb2])
        if len(bk) != 1:
            brk()
            raise ValueError
        bk, = bk
        return self.key_to_branch[bk]

    def get_sector_adjacent_branches(self, i):
        return self.incident_branches[i], self.incident_branches[(i+1)%3]
    #endf

    def get_sector_adjacent_branch_keys(self, i):
        return branch_key(self.incident_branches[i]), branch_key(self.incident_branches[(i+1)%3])
    #endf

    def is_point_in_adjacent_sector(self, p, branch, side=1): # 1 is default for adjacent in order of traversal
        if side > 1:
            return self.is_point_in_sector(p, self.opposite_sectors[branch_key(branch)])
            #th1, th2 = self.sectors[self.opposite_sectors[branch_key(branch)]]
        else:
            return self.is_point_in_sector(p, self.adjacent_sectors[side][branch_key(branch)])
            #th1, th2 = self.sectors[self.adjacent_sectors[side][branch_key(branch)]]
        #return point_in_circular_sector(p, self.center, th1, th2)
    #endf

    def is_point_in_opposite_sector(self, p, branch):
        return self.is_point_in_sector(p, self.opposite_sectors[branch_key(branch)])
        #th1, th2 = self.sectors[self.opposite_sectors[branch_key(branch)]]
       # return point_in_circular_sector(p, self.center, th1, th2)
    #endf

    def is_feature_in_opposite_sector(self, c, branch, use_center=True):
        if use_center and not cfg.use_planar_sectors:
            p = self.fskel.features[c].center
        else:
            p = self.fskel.feature_point(c)
        return self.is_point_in_opposite_sector(p, branch)
    #endf
    #
    def get_feature_opposite_branch(self, c):
        B = [b for b in self.incident_branches if self.is_feature_in_opposite_sector(c, b)]
        if not B:
            return None
        return B[0]
    #endf

    def get_opposite_sector_angle(self, branch):
        return self.sector_angle[self.opposite_sectors[branch_key(branch)]]
    #endf

    def get_adjacent_sector_angle(self, branch, side):
        return self.sector_angle[self.adjacent_sectors[side][branch_key(branch)]]
    #endf

    def intersect_spokes(self, segment, scale=2.):
        spoke_segments = {key: (self.center, self.center + spoke*self.r*scale) for key, spoke in self.spokes.items()}
        intersecting_branches = []
        for key, seg in spoke_segments.items():
            res, ins = geom.segment_intersection(*seg, *segment)
            #plut.fill_circle(ins, 20, 'g')
            if res:
                intersecting_branches.append(key)
        return intersecting_branches
    #endf

    def draw_opposite_sector(self, branch, clr):
        id = self.opposite_sectors[branch_key(branch)]
        th1, th2 = self.sectors[id]
        fill_circular_sector(self.center, self.r, th1, th2, clr, alpha=0.5)
        stroke_circular_sector(self.center, self.r, th1, th2, 'k', linewidth=2.) #plut.default_color(i))
    #endf

    def sector_arc_midpoint(self, id, amt=1.):
        th1, th2 = self.sectors[id]
        r = min(np.linalg.norm(self.spokes[id]),
                np.linalg.norm(self.spokes[(id+1)%3]))
        return sector_arc_midpoint(self.center, r, th1, th2)

    def draw_sector(self, id, amt, clr, alpha=1., linewidth=0.75):
        if type(id) == list:
            id = self.adjacent_sectors[1][branch_key(id)]
        th1, th2 = self.sectors[id]
        fill_circular_sector(self.center, amt*self.r, th1, th2, clr, alpha=alpha)
        stroke_circular_sector(self.center, amt*self.r, th1, th2, 'k', linewidth=linewidth) #plut.default_color(i))
    #endf

    def draw(self, amts=[0.5,0.5,0.5]):
        for i, (th1, th2) in enumerate(self.sectors):
            fill_circular_sector(self.center, self.r, th1, th2, plut.default_color(i), alpha=amts[i])
            stroke_circular_sector(self.center, self.r, th1, th2, 'k', linewidth=3.) #plut.default_color(i))
        #endfor
    #endf

    def debug_draw(self, amts=[0.5,0.5,0.5]):
        plt.clf()
        plt.figure(figsize=(6,6))
        self.fskel.draw_shape_and_skeleton()
        for i, (th1, th2) in enumerate(self.sectors):
            fill_circular_sector(self.center, self.r, th1, th2, plut.default_color(i), alpha=amts[i])
            stroke_circular_sector(self.center, self.r, th1, th2, 'k', linewidth=3.) #plut.default_color(i))
        #endfor
        plut.show(axis_limits=geom.bounding_box(self.fskel.shape, 100))
    #endf

    def debug_sector(self, id):
        plt.clf()
        plt.figure(figsize=(6,6))
        self.draw_shape_and_skeleton()
        self.draw_sector(id, 1., 'r')
        plut.show(axis_limits=geom.bounding_box(self.fskel.shape, 100))
    #endf
#endcls


def debug_branch_saliency(MA, branch):
    plt.clf()
    plut.figure(6,6)

    plut.stroke_shape(MA.graph['shape'], 'k')
    casa.draw_skeleton(MA)
    vpos = MA.graph['vpos']

    P = branch_contour(branch, vpos)
    plut.stroke_poly(P, 'r', closed=False, linewidth=2.)

    s = branch_saliency(MA, branch, debug_draw=True)

    plt.title('$s=%.3f$'%(s))
    plut.show()


def mod_2pi(th):
    u = th / (2 * np.pi)
    return 2 * np.pi * (u - np.floor(u + 0.5))
#end


def sector_arc_midpoint(center, r, theta1, theta2):
    dth = theta2 - theta1
    if dth < 0:
        dth = dth + np.pi*2
    th = mod_2pi(theta1 + 0.5*dth)
    return center + [np.cos(th)*r, np.sin(th)*r]

def fill_circular_sector(center, r, theta1, theta2, clr, alpha=1., n=100):
    ''' Fill a circular sector, assumes positive offset between angles'''

    dth = theta2 - theta1
    if dth < 0:
        dth = dth + np.pi*2

    P = [center]
    P += [[center[0] + np.cos(th)*r, center[1] + np.sin(th)*r] for th in mod_2pi(theta1 + np.linspace(0, dth, n))]
    plut.fill_poly(np.array(P).T, clr, alpha=alpha)
#end

def stroke_circular_sector(center, r, theta1, theta2, clr, n=100, linewidth=1.):
    ''' stroke a circular sector, assumes positive offset between angles'''

    dth = theta2 - theta1
    if dth < 0:
        dth = dth + np.pi*2

    P = [center]
    P += [[center[0] + np.cos(th)*r, center[1] + np.sin(th)*r] for th in mod_2pi(theta1 + np.linspace(0, dth, n))]
    plut.stroke_poly(np.array(P).T, clr, linewidth=linewidth)
#end

def sector_angle(theta1, theta2):
    ''' Return angle of a 'pie' sector'''
    dth = theta2 - theta1
    if dth < 0:
        dth = dth + np.pi*2
    return dth
#end

def point_in_circular_sector(p, center, theta1, theta2):
    ''' Returns if a point is in the (smallest) circular sector defined between theta1 and theta2
        assumes positive offset between angles'''
    d = p - center
    th = np.arctan2(d[1], d[0])
    if th < 0:
        th = th + np.pi*2
    if theta1 <= theta2:
        return th >= theta1 and th <= theta2
    return th >= theta1 or th <= theta2
#end

def get_incident_radial_angles_sorted(fskel, fork, sign=1, branches=None, incident=[]):
    ''' Returns angles formed by incident branches to a fork sorted along the circle
        as well sa the index in the ordering given by Nx of the branches
        The angle is given by the intersection of the branch with the fork disk'''

    if branches is None:
        branches = fskel.branches
    MA = fskel.MA
    disks = MA.graph['disks']
    if incident:
        center = np.mean([disks[b[0]].center for b in incident], axis=0)
    else:
        center = disks[fork].center
    r = disks[fork].r

    if not incident:
        incident = incident_branches_with_loops(MA, fork, branches) # Note that we assume that this has oriented the branches starting at given fork

    radial_angles = []
    spokes = []

    for branch in incident:
        for n in branch:
            pos = disks[n].center
            if geom.distance(pos, center) >= r:
                break
        if cfg.use_planar_sectors:
            spokes.append(pos - center)
        else:
            spokes.append(geom.normalize(pos - center))
        d = pos - center
        theta = np.arctan2(d[1], d[0])
        if theta < 0:
            theta = np.pi*2 + theta
        radial_angles.append(theta*sign) #np.arctan2(d[1], d[0]))
    #endfor

    I = np.argsort(radial_angles) # branch indices also, sorted by angle
    spokes = [spokes[i] for i in I]
    radial_angles = [radial_angles[i] for i in I]
    assert(len(radial_angles)>=3)

    return radial_angles, spokes, I, incident
#endf

def branch_direction_naive(MA, branch):
    ''' Branch protrusion direction d, simple version not considering ligatures'''
    fork = branch[0]
    disks = MA.graph['disks']
    center = disks[fork].center
    r = disks[fork].r
    for n in branch:
        pos = disks[n].center
        if geom.distance(pos, center) >= r:
            break
    return geom.normalize(pos - center)
#endf

def branch_length(fskel, branch):
    vpos = fskel.MA.graph['vpos']
    P = branch_contour(branch, vpos)
    return geom.chord_length(P)
#endf

def debug_error(msg):
    print(msg)
    pdb.set_trace()
#endf


def stick_out_delaunay(MA, branch, avoid_nodes=set(), avoid_edges=set(), debug_draw=False):
    ''' Stick out measure
        De Winter, Joeri, and Johan Wagemans. (2006) ‘Segmentation of Object Outlines into Parts: A Large-Scale Integrative Study’.
        this version computes the perimeter using Delaunay triangles for the hierarchy of MA branches traversed from the branch
        Seems to be more robust, and we can ignore specific branches that have been separated by T-junctions.
        so stickout is (perimeter - chord_lenght)/chord_length
    '''
    points = MA.graph['points']
    disks = MA.graph['disks']
    tris = MA.graph['delu'].simplices
    delu_edge_lengths = MA.graph['delu_edge_lengths']

    #edge = data[(branch[0], branch[1])]
    #ia, ib = edge.anchors
    ia, ib = disks[branch[1]].anchors
    pa, pb = points[ia], points[ib]
    l = geom.distance(pa, pb)
    if debug_draw:
        plut.draw_line(pa, pb, 'b', linestyle=':')
        plut.draw_line(disks[branch[0]].center, pa, 'r', linestyle=':')
        plut.draw_line(disks[branch[0]].center, pb, 'r', linestyle=':')

    if branch[0] in avoid_nodes or branch[1] in avoid_nodes:
        return 1 #Japanese 3017: K
    if (branch[0], branch[1]) in avoid_edges:
        return 1

    nodes = traverse_directed_nodes(MA, branch[0], branch[1], avoid_nodes, avoid_edges)
    edges = defaultdict(lambda: 0)
    for n in nodes:
        if n==branch[0]:
            continue
        if disks[n].r == 0.:
            continue

        tri = tris[n]
        for i in range(3):
            ab = pair(tri[i], tri[(i+1)%3])
            edges[ab] += 1

    peri_edges = set()
    for ab, count in edges.items():
        if count==1:
            peri_edges.add(ab)

    peri = 0.
    for ab in peri_edges:
        if debug_draw:
            a, b = ab
            plut.draw_line(points[a], points[b], 'r')
        #peri += geom.distance(points[a], points[b])
        peri += delu_edge_lengths[ab]

    shrinkage = 2*disks[branch[-1]].r/l
    peri = max(0, peri-l)
    return (peri / l) #*shrinkage
#endf

def branch_saliency_stickout(fskel_or_MA, branch, support=None, endpoints=None,
                  get_base_distance=False, debug_draw=False, avoid_nodes=set(), avoid_edges=set()):
    ''' Branch saliency '''
    if type(fskel_or_MA) == nx.Graph:
        MA = fskel_or_MA
        assert(endpoints is None)
    else:
        MA = fskel_or_MA.MA

    # make sure branch is always ends with a terminal if present
    if MA.degree(branch[0]) == 1:
        branch = branch[::-1]

    disks = MA.graph['disks']
    points = MA.graph['points']

    ia, ib = disks[branch[1]].anchors
    if support is not None:
        ia, ib = support
    pa, pb = points[ia], points[ib]
    base_distance = geom.distance(pa, pb)

    def ret(v):
        if get_base_distance:
            return v, base_distance
        return v

    # a loop is always salient
    if branch[0] == branch[-1]:
        return ret(100)

    # Flexure case, radius will be zero, maybe better to mark this for visualization purposes
    if casa.is_casa_only_branch(MA, branch):
#        geom.distance(disks[branch[-1]].center, disks[branch[0]].center) <= disks[branch[0]].r):
        return ret(1.)

    if endpoints is not None:
        branch_anchors = fskel_or_MA.branch_anchors
    else:
        branch_anchors = None

    if debug_draw:
        plut.stroke_circle(disks[branch[0]].center, disks[branch[0]].r, plut.colors.cyan, linewidth=0.5)
    #return ret(stick_out(MA, branch, support, endpoints, branch_anchors, debug_draw=debug_draw))
    return ret(stick_out_delaunay(MA, branch, avoid_nodes=avoid_nodes, avoid_edges=avoid_edges, debug_draw=debug_draw))
#endf


def exp_rise_max(x, mu):
    return 1 - np.exp(mu * (1 - x))

def branch_saliency(
    Sd,
    branch,
    support=None,
    endpoints=None,
    mu=None,
    debug_draw=False,
    get_stickout=False,
    avoid_nodes=set(),
    avoid_edges=set(),
    vinv_in=None,
):
    MA = Sd.MA
    s = branch_saliency_stickout(
        MA,
        branch,
        support=None,
        endpoints=None,
        debug_draw=debug_draw,
        avoid_nodes=avoid_nodes,
        avoid_edges=avoid_edges,
    )
    vinv = 1.0  # inv_axis_speed_ratio(Sd, branch)
    if vinv_in is not None:
        vinv = vinv_in
    beta = exp_rise_max(
        s, cfg.branch_saliency_lambda * vinv
    )  # *fs.radius_slope_measure(fskel_or_MA, branch)
    if get_stickout:
        return beta, s
    return beta
#endf



def shortest_path_safe(MA, a, b):
    try:
        path = nx.shortest_path(MA, a, b)
        return path
    except nx.NetworkXNoPath:
        pdb.set_trace()
        print("Could not create path")

    return []

def debug_branch(fskel, branch, MA=None):
    plt.clf()
    plut.figure(3, 3)
    fskel.draw_shape_and_skeleton()
    if MA is None:
        MA = fskel.MA
    disks = MA.graph['disks']
    points = MA.graph['points']
    for n in branch:
        plut.fill_circle(disks[n].center, disks[n].r, "r", alpha=0.5)
        for p in disks[n].anchors:
            plut.draw_line(disks[n].center, points[p], 'k')
    plut.stroke_poly(np.array([disks[n].center for n in branch]).T, "b", closed=False)
    plut.show()


def debug_weighted_distance(fskel, branch, dif=False):
    if type(fskel) != FeatureSkeleton:
        fskel = fskel.fskel

    plt.clf()
    plut.figure(3, 3)
    fskel.draw_shape_and_skeleton()
    MA = fskel.MA
    disks = MA.graph['disks']
    points = MA.graph['points']
    P = np.array([disks[n].center for n in branch]).T
    La = geom.cum_chord_lengths(P)
    Lb = geom.cum_chord_lengths(P[:,::-1])[::-1]
    va = branch[0]
    vb = branch[-1]
    for i, n in enumerate(branch):
        if dif:
            da = La[i] - disks[va].r
            db = Lb[i] - disks[vb].r
        else:
            da = (La[i] / disks[va].r)**2
            db = (Lb[i] / disks[vb].r)**2
        if da < db:
            clr = 'r'
        else:
            clr = 'b'

        plut.fill_circle(disks[n].center, 10, clr, alpha=0.5, zorder=1000)

    plut.stroke_poly(np.array([disks[n].center for n in branch]).T, "b", closed=False)
    plut.show()



def disks_overlap(MA, v1, v2):
    disks = MA.graph['disks']
    return geom.distance(disks[v1].center, disks[v2].center) <= (disks[v1].r + disks[v2].r)


def debug_features(fskel, F=[]):
    if type(fskel) != FeatureSkeleton:
        fskel = fskel.fskel
    MA = fskel.MA
    features = MA.graph['features']
    disks = MA.graph['disks']
    points = MA.graph['points']
    plt.clf()
    plt.figure(figsize=(5,5))
    plut.stroke_shape(MA.graph['shape'], 'k')
    casa.draw_skeleton(MA)

    vpos = MA.graph['vpos']

    for i, fi in enumerate(F):
        if fi is None:
            continue

        f = features[fi]
        s = f.sign
        r = f.r
        if s < 0:
            clr = 'r'
        elif s==0:
            clr = 'k'
            r = 20
        else:
            clr = 'b'
        plut.fill_circle(f.center, max(f.r, 1), clr, alpha=0.5)
        plt.text(*f.center+[20,20], '%d'%(fi), color='k')

        ribs = fskel.contact_to_ribs[fi]
        for i, n in ribs:
            plut.draw_line(points[i], vpos[n], 'k', alpha=0.5, linewidth=0.25)

    plut.show(axis_limits=geom.bounding_box(MA.graph['shape'], 100))
#endf


# 8""""8 8"""88 8"""8  8""""
# 8    " 8    8 8   8  8
# 8e     8    8 8eee8e 8eeee
# 88     8    8 88   8 88
# 88   e 8    8 88   8 88
# 88eee8 8eeee8 88   8 88eee

def concavity_significance(fskel, c, fork, center, lmult=1, p=None):
    features = fskel.features
    #L0 = fskel.disks[fork].r*2 #features[c].r
    A = max(fskel.features[c].contact_length, fskel.ds)
    p = fskel.feature_point(c)
    h  = 0
    for i in fskel.features[c].contact_inds:
        p = fskel.points[i]
        b = fskel.feature_bisector(c)
        d = geom.distance(center, p)
        theta = abs(geom.angle_between(geom.normalize(center - p), -b))
        #f = max(0, np.cos(theta))/(A*d)
        f = np.cos(theta)/(A*d)
        h += f


    # Strain energy (potential) version
    # f = max(0.0, np.dot(geom.normalize(center - p), -b))/A
    # h = f * (max(0, L0-d) / L0)
    return h #/(len(fskel.features[c].contact_inds))

class HasMA(object):
    @property
    def disks(self):
        return self.MA.graph['disks']

    @property
    def points(self):
        return self.MA.graph['points']

    @property
    def vpos(self):
        return self.MA.graph['vpos']

    @property
    def features(self):
        return self.MA.graph['features']

    @property
    def C(self):
        return [i for i, f in enumerate(self.features) if f.sign < 0]


class FeatureSkeleton(HasMA):
    ''' Abstracts skeletal graph, CSFs and mapping between CSFs and outline/forks'''
    def __init__(self, shape, MA, exterior_MA, glyph_data):
        self.glyph_data = glyph_data
        self.rect = geom.bounding_box(shape)
        self.shape = shape

        self.flat_shape = casa.FlatShape(shape) # Flattened outline points

        # approx arc lenth increment
        self.ds = MA.graph['ds'] #np.mean(geom.chord_lengths(shape[0]))

        # TODO sort out MA/pruned MA nomenclature
        # what is denoted as MA is actually the CASA (extended sym ax)
        self.MA_non_ext = MA
        self.exterior_MA_no_ext = exterior_MA

        # Extend MA to CSF tips,
        # this can results in additional forks that map to either flexures or NULL junctions
        casaf = casa.compute_casa
        if False: #not cfg.casa_has_flexures:
            casaf = casa.compute_casa_null

        #self.MA = casa.compute_casa(MA, MA.graph['features'], include_terminals=False)
        #self.exterior_MA = casa.compute_casa_null(exterior_MA, MA.graph['features'], sign=-1)
        self.MA = casa.compute_flexures(MA, MA.graph['features'])
        self.exterior_MA = exterior_MA

        disks = self.MA.graph['disks']
        # Stats
        self.max_radius = np.max([disks[n].r for n in self.MA.nodes()])
        self.mean_radius = np.mean([disks[n].r for n in self.MA.nodes()])
        self.mean_radius = np.mean([disks[n].r for n in self.MA.nodes()])
        self.std_radius = np.std([disks[n].r for n in self.MA.nodes()])
        self.median_radius = np.median([disks[n].r for n in self.MA.nodes()])
        self.CoM = np.mean([disks[n].center for n in self.MA.nodes()], axis=0)
        self.perimeter = np.max([geom.chord_length(P, closed=True) for P in shape])

        self.normals = np.hstack([geom.normals_2d(P, closed=True) for P in self.shape])
        # Precompute delaunay edge lengths (for stick_out_delaunay function)
        delu_edge_lengths = {}
        delu = MA.graph['delu']
        points = MA.graph['points']
        for tri in delu.simplices:
            for i in range(3):
                a, b = tri[i], tri[(i+1)%3]
                d = geom.distance(points[a], points[b])
                delu_edge_lengths[pair(a,b)] = d
        self.MA.graph['delu_edge_lengths'] = delu_edge_lengths

        # Precompute branches
        self.branches = graph_branches(self.MA)
        # brk()
        # Planar map of interior medial axis
        # This will be recomputed once we merge forks due to compound splits
        self.compute_branch_planar_map(self.branches)

        # Compute features and assignments
        self.compute_closest_branch_endpoints()
        self.assign_outline_features()
        self.assign_branch_features()
        self.compute_ligatures_and_assignments()
        #self.assign_fork_concavities()

        # precomputed protruding directions
        self.protruding_directions = {}

        if cfg.debug_draw:
            #brk()
            draw_outline_features(self, overlay=not cfg.multi_pass_draw) #cfg.multi_pass_draw)
            draw_concavity_assignment(self, merge=False, overlay=True) #not cfg.multi_pass_draw)
            #draw_all_feature_tangents(self)
    #endf

    def get_sleeve_tolerance(self):
        return self.ds * cfg.tangent_sleeve_tolerance #geom.rect_h(self.rect) * cfg.tangent_sleeve_tolerance

    def is_extended_fork(self, f):
        ''' Returns True if the given fork is in MA_ext and not in MA'''
        return self.MA.degree(f) > 2 and self.MA_non_ext.degree(f) <= 2

    def feature_point(self, f):
        return self.features[f].pos

    def feature_hermite_pairs(self, i):
        ''' get hermite pairs (point, tangent) on each side of feature assigned to outline point i'''
        return ((self.feature_tangent_origins[i][0], self.feature_tangents[i][0]),
                (self.feature_tangent_origins[i][1], self.feature_tangents[i][1]))
    #endf

    def feature_tangent_angle(self, c):
        ''' Feature bisector is the normalized sum of the tangents incident to a concavity'''
        t1, t2 = self.feature_tangents[c]
        return abs(geom.angle_between(t1, t2))
    #endf

    def feature_bisector(self, c):
        ''' Feature bisector is the normalized sum of the tangents incident to a concavity'''
        t1, t2 = self.feature_tangents[c]
        features = self.features
        if np.dot(t1, t2) < -0.95:
            # Nasty case when both tangents are almost opposing,
            # let's assume this happen if the concavity radius is large so use center
            return geom.normalize(features[c].center - self.feature_point(c))
        return geom.normalize(t1 + t2)
    #endf

    def feature_saliency(self, c):
        return self.features[c].saliency
    #endf

    def vertex_incident_concavities(self, v):
        MA = self.MA
        disks = MA.graph['disks']
        C = set()
        for i in disks[v].anchors:
            if not self.outline_map[i].has_contact:
                continue
            fi = self.outline_map[i].contact
            f = self.features[fi]
            if f.sign < 0:
                C.add(fi)
        return C
    #endf

    def vertex_incident_convexities(self, v):
        MA = self.MA
        disks = MA.graph['disks']
        C = set()
        for i in disks[v].anchors:
            if not self.outline_map[i].has_contact:
                continue
            fi = self.outline_map[i].contact
            f = self.features[fi]
            if f.sign > 0:
                C.add(fi)
        return C
    #endf

    def concavity_branch_ids(self, forks=[]):
        ''' Get set of unique branch ids to which c is incident'''
        MA = self.MA
        if not forks:
            forks = [n for n in MA.nodes() if MA.degree(n) > 2]

        concavity_branch_ids = defaultdict(set)
        for fork in forks:
            incident = incident_branches(MA, fork)
            for branch in incident:
                Cb = self.fork_branch_concavities[branch_key(branch)]
                for c in Cb:
                    if c is not None:
                        concavity_branch_ids[c].add(BID(branch))
                #endfor
            #endfor
        #endfor
        return concavity_branch_ids
    #endf

    def branch_concavities(self, branch, side=-1):
        if side < 0:
            # negative (default) gives two sided concavities
            return self.branch_concavities(branch, 0) | self.branch_concavities(branch, 1)
        F = self.branch_features[branch_key(branch)][side]
        C = set()
        for f in F:
            if self.features[f].sign < 0:
                C.add(f)
        return C
    #endf

    def assign_branch_features(self):
        ''' Compute mapping between each brannch (in both traversal direction)
            and corresponding features ordered along the branch
            a branch is indexed by its first two MA vertices
        '''
        self.branch_features = {}
        self.branch_feature_nodes = {}
        self.branch_anchors = {}
        self.branch_directions = {}

        self.branches_for_key = {}

        branches = graph_branches(self.MA)

        for branch in branches:
            left_right_features, left_right_anchors = branch_features_and_anchors(self, branch) #, signs=[-1])

            # Default direction
            self.branch_features[branch_key(branch)] = left_right_features
            self.branch_anchors[branch_key(branch)] = left_right_anchors

            # Make opposite direction
            flipped_branch = branch[::-1]
            right_left_features, right_left_anchors = branch_features_and_anchors(self, flipped_branch) #, signs=[-1]) #left_right_concavities[::-1]
            self.branch_features[branch_key(flipped_branch )] = right_left_features
            self.branch_anchors[branch_key(flipped_branch )] = right_left_anchors
        #endfor
    #end

    def closest_branch_subsegment(self, branch):
        ''' Returns branch subsegment closest to its initial vertex '''
        bsub = [branch[0]]
        vmap = self.closest_branch_endpoints
        for v in branch[1:]:
            if vmap[v] != branch[0]:
                break
            bsub.append(v)
        return bsub
    #endf

    def branch_has_fork_concavity(self, branch, side):
        ''' Returns wether a branch directed according to a fork has a concavity assigned on the given side'''
        key = branch_key(branch)
        return self.fork_branch_concavities[key][side] is not None
    #endf

    def branch_planar_map_shape(self, branches=[]):
        if not branches:
            branches = self.branches
        vpos = self.MA.graph['vpos']
        branch_shape = [branch_contour(branch, vpos) for branch in branches]
        return branch_shape +  [geom.rect_polyline(geom.scale_rect(self.rect, 1.1), close=True)]

    def compute_branch_planar_map(self, branches):
        vpos = self.MA.graph['vpos']
        self.planar_map = cgeom.compute_planar_map(self.branch_planar_map_shape(branches))


    def influence_func(self, cos_theta):
        k = cfg.concavity_influence_k
        return np.exp(k*cos_theta-k)
    #endf

    def concavity_influence(self, c, pos):
        disks = self.MA.graph['disks']
        b = self.feature_bisector(c)
        p = self.feature_point(c)
        cos_theta = np.dot(geom.normalize(pos - p), -b)
        return self.influence_func(cos_theta)
    #endf

    def concavity_vertex_influence(self, c, v):
        disks = self.MA.graph['disks']
        return self.concavity_influence(c, disks[v].center)
    #endf

    def has_ligature(self, branch, C):
        bk = branch_key(branch)
        for c in C:
            if not (bk, c) in self.ligatures:
                return False
        return True

    def compute_closest_branch_endpoints(self):
        MA = self.MA
        disks = MA.graph['disks']
        vpos = MA.graph['vpos']

        vmap = {}
        vdist = {}
        for branch in self.branches:
            va = branch[0]
            vb = branch[-1]

            P = branch_contour(branch, vpos)
            La = geom.cum_chord_lengths(P)
            Lb = geom.cum_chord_lengths(P[:,::-1])[::-1]

            vmap[va] = va
            vmap[vb] = vb
            vdist[va] = 0
            vdist[vb] = 0

            for i, n in enumerate(branch[1:-1]):
                da = La[i] / (disks[va].r + 1e-10)
                db = Lb[i] / (disks[vb].r + 1e-10)
                # eps necessary beceause of CASA terminals...

                if da < db:
                    vmap[n] = va
                    vdist[n] = da
                else:
                    vmap[n] = vb
                    vdist[n] = db
        self.closest_branch_endpoints = vmap
        self.closest_branch_endpoint_dist = vdist

    def relative_distance(self, branch, index):
        MA = self.MA
        disks = MA.graph['disks']
        vpos = MA.graph['vpos']

        P = branch_contour(branch, vpos)
        La = geom.cum_chord_lengths(P)
        Lb = geom.cum_chord_lengths(P[:,::-1])[::-1]
        va = branch[0]
        vb = branch[-1]

        da = La[index] / disks[va].r
        db = Lb[index] / disks[vb].r
        return da / (db + 1e-10)

    def compute_ligature_regions(self, debug_draw=False):
        uf = UnionFind()

        Gl = nx.Graph()
        # disconnect non ligature nodes
        forks = [n for n in self.MA.nodes() if self.MA.degree(n) > 2]

        self.ligature_vertices = defaultdict(set)

        for fork in forks:
            branches = fork_incident_branches(self, fork, self.branches)
            for branch in branches:
                if casa.is_casa_only_branch(self.MA, branch):
                    continue
                for a, b in zip(branch, branch[1:]):
                    Ca = self.vertex_incident_concavities(a)
                    Cb = self.vertex_incident_concavities(b)
                    if Ca and Cb:
                        Gl.add_edge(a, b)

                    for c in Ca:
                        self.ligature_vertices[c].add(a)
                    for c in Cb:
                        self.ligature_vertices[c].add(b)


        if debug_draw:
            plt.clf()
            plut.figure(3, 3)
            self.draw_shape_and_skeleton()
            vpos = self.MA.graph['vpos']

        comps = list(connected_component_subgraphs(Gl))

        self.ligature_region_concavities = []
        self.vertex_to_ligature_region = {}
        self.concavity_to_ligature_region = {}

        for i, comp in enumerate(comps):
            C = set()
            for n in comp.nodes():
                C |= self.vertex_incident_concavities(n)

            branches = graph_branches(comp)
            clr = plut.default_color(i)

            self.ligature_region_concavities.append(C)
            for c in C:
                self.concavity_to_ligature_region[c] = i

            for branch in branches:
                for n in branch:
                    self.vertex_to_ligature_region[n] = i
                if debug_draw:
                    plut.stroke_poly(branch_contour(branch, vpos), clr, closed=False, linewidth=2)
            if debug_draw:
                for c in C:
                    plut.fill_circle(self.feature_point(c), 9, clr)
        # branches = graph_branches(Gl)
        # for branch in branches:
        #     plut.stroke_poly(branch_contour(branch, vpos), 'r', closed=False, linewidth=1)
        if debug_draw:
            plut.show()

    def get_ligature_region_concavities_for_vertex(self, v):
        if not v in self.vertex_to_ligature_region:
            return set()
        return self.ligature_region_concavities[self.vertex_to_ligature_region[v]]

    def select_concavity_for_sector(self, branches, C, debug_draw=False, scale=1):
        #from sklearn.mixture import GaussianMixture
        from autograff.gauss import gmm
        # C = list(C)
        # fork = branches[0][0]
        # W = [concavity_significance(self, c, fork, self.vpos[fork]) for c in C]
        # return C[np.argmax(W)]

        def disk_to_covariance(r):
            ''' Create isotropic covariance given a radius'''
            #r = max(r, 1e-3) # Hack for CASA terminals
            return np.eye(2) * ((r * r))

        if debug_draw:
            plt.clf()
            plut.figure(3, 3)
            self.draw_shape_and_skeleton()

        disks = self.MA.graph['disks']
        vpos = self.MA.graph['vpos']

        fork = branches[0][0]
        a, b = branches[0][-1], branches[1][-1]
        if self.MA.degree(a) == 1:
            ra = disks[branches[0][-2]].r
        else:
            ra = disks[a].r
        if self.MA.degree(b) == 1:
            rb = disks[branches[0][-2]].r
        else:
            rb = disks[b].r


        Mu = np.array([disks[fork].center,
                       disks[a].center,
                       disks[b].center])

        # Scale because of numerical precision issues
        #scale = 1. / (np.max(np.std(Mu, axis=0))*100)
        Mu = Mu*scale
        R = [disks[fork].r, ra, rb]
        Sigma = np.array([disk_to_covariance(r) for r in R])
        #Lambda = np.array([np.linalg.inv(S) for S in Sigma])

        Sigma = Sigma*(scale**2)
        weights = np.ones(3)/3
        mog = (Mu, Sigma, weights)
        merged = branches[0][::-1] + branches[1]
        #labels = gmm.gmm_predict(mog, pts)
        if debug_draw:
            for i, n in enumerate([fork, a, b]):
                plut.plot_gauss(Mu[i]/scale, Sigma[i]/((scale*1)**2), color=plut.default_color(i), alpha=0.3)

        from scipy.stats import multivariate_normal

        pC = []
        dC = []
        C = list(C)
        #C = C[::-1]
        for c in C:
            lig = self.ligature_vertices[c]
            pts = np.array([vpos[n] for n in lig])

            D = np.array([[(geom.distance(p, mu)**2)/(r**2) for mu, r in zip(Mu, R)]
                          for p in pts])
            D0 = D[:,0]/np.sum(D, axis=1)
            #brk()
            P = gmm.gmm_probabilities(mog, pts*scale)
            #print(D0)
            #print(P)
            pC.append(np.max(P[:,0]))
            dC.append(np.min(D0))
            if debug_draw:
                bar = plut.ColorBar(D0)

                labels = gmm.gmm_predict(mog, pts*scale)
                for p, i, d in zip(pts, labels, D0):
                    plut.fill_circle(p, 6, bar.color(d)) #plut.default_color(i))

        #i = np.argmax(pC)
        i = np.argmin(dC)
        if debug_draw:
            plut.fill_circle(self.feature_point(C[i]), 10, plut.default_color(0))
            # for p, i in zip(pts, labels):
            #     plut.fill_circle(p, 6, plut.default_color(i))

            plut.show()

        return C[i]

    def draw_concavity_ribs(self, C, color_map={}):
        MA = self.MA
        features = MA.graph['features']
        disks = MA.graph['disks']
        points = MA.graph['points']
        vpos = MA.graph['vpos']

        for i, fi in enumerate(C):
            if fi is None:
                continue

            f = features[fi]

            ribs = self.contact_to_ribs[fi]
            for i, n in ribs:
                clr = 'k'
                if n in color_map:
                    clr = plut.default_color(color_map[n])
                plut.draw_line(points[i], vpos[n], clr, alpha=0.75, linewidth=0.5)


    def sector_concavities(self, pie, sector, debug_draw=False):
        ''' Returns concavity assigned to a given sector, -1 if none'''
        from scipy.stats import multivariate_normal
        from autograff.gauss import gmm

        def gmm_likelihood(mog, X):
            Mu, Sigma, W = mog
            m = len(W)
            resp = np.zeros((len(X), m))
            for k in range(m):
                prior = W[k]
                likelihood = multivariate_normal(Mu[k], Sigma[k]).pdf(X)
                resp[:, k] = prior * likelihood
            return resp

        def find_gmm_disk(branch):
            flexures = self.MA.graph['flexures']
            for v in branch[1:]:
                if v in flexures:
                    m = flexures[v]
                    #plut.draw_line(disks[v].center, self.feature_point(m), 'r', linestyle=':')
                    break
            return v

        def disk_to_covariance(r, s):
            ''' Create spherical covariance given a radius'''
            return np.eye(2) * ((r * r)/(s*s))

        # branches on the side of this sector
        branches = pie.get_sector_adjacent_branches(sector)
        if debug_draw:
            for branch in branches:
                fs.draw_branch(self.MA, branch, 'k', linewidth=1.5)

        disks = self.disks
        vpos = self.vpos
        fork = pie.fork

        # Concavities that are in sector and are part of an ligature region overlapping the branches
        C = set()
        invalid = set()
        for v in sum(branches, []):
            Cv = self.get_ligature_region_concavities_for_vertex(v)
            for c in Cv:
                if c in invalid:
                    continue
                if not pie.is_feature_in_sector(c, sector):
                    invalid.add(c)
                    continue
                C.add(c)

        # Construct GMM
        a = find_gmm_disk(branches[0])
        b = find_gmm_disk(branches[1])

        Mu = np.array([ disks[fork].center,
                        disks[a].center,
                        disks[b].center])

        R = [disks[fork].r, disks[a].r, disks[b].r]

        cscale = 10 #max(R)/c_separation(Mu, 0.5) #2 # max(R)/c_separation(Mu, 3)
        Sigma = np.array([disk_to_covariance(r, cscale) for r in R])
        weights = np.ones(3)/3
        mog = (Mu, Sigma, weights)

        if debug_draw:
            for i, n in enumerate([fork, a, b]):
                plut.plot_gauss(Mu[i], disk_to_covariance(R[i], 2), color=plut.default_color(i), alpha=0.3)

        C = list(C)
        if not C:
            return -1

        # Ligature points and corresponding concavities
        def ligature_points(c):
            lig = self.ligature_vertices[c]
            pts = [vpos[n] for n in lig]
            return pts

        X, Xc, Xn = [], [], []
        for c in C:
            lig = list(self.ligature_vertices[c])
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
            self.draw_concavity_ribs(C, color_map)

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
                plut.fill_circle(self.feature_point(c), 19, clr, zorder=2000)
        return best

    def compute_ligatures_and_assignments(self):
        '''A ligature L(b, c, f) along a branch b with respect to a fork c and a concavity c
            Is the branch region going from the fork to any vertex that has a rib terminating in the concavity's
            contact region and is closer to f than to the other end-vertex of the branch.

        Ligature segment. Connected segment along MA consisting of vertices that
        have ribs terminating in the contact region of a given concavity. The
        ligature regions of MA are the connected regions of MA that are covered
        by one or more ligature segment. Each ligature region is associated with
        one or more concavities. To analyise the branching structure of MA and
        drive the stroke segmentation procedure, it iseful to define a ligature
        subsegment with respect to a branch, an originating fork and a concavity
        c. It is a contiguous subsegment of the branch connecting the fork to
        any branch vertex falling inside the fork's disk and any vertex that is
        part of the ligature segment for the given concavity. A ligature
        subsegment with respect to multiple concavities C is the union of the
        ligature subsegments for all concavities in C.

        '''

        MA = self.MA

        features = self.features
        disks = self.disks
        vpos = self.vpos
        forks = [n for n in MA.nodes() if MA.degree(n) > 2]

        C = [fi for fi in range(len(features)) if features[fi].sign < 0]

        # Compute ligatures
        self.compute_ligature_regions()

        # Compute ligature segments and assignments
        self.ligatures = {}
        self.fork_concavities = defaultdict(set)
        self.concavity_forks = defaultdict(set)

        pies = [ForkPie(self, fork, self.branches) for fork in forks]

        for i, (pie, fork) in enumerate(zip(pies, forks)):
            # Concavities that are in sector and are part of an ligature region overlapping the branches
            for j in range(3):
                c = self.sector_concavities(pie, j)
                if c < 0:
                    continue

                # Set ligature segments for branches (starting at fork)
                lig = self.ligature_vertices[c]
                if not lig:
                    continue

                self.fork_concavities[fork].add(c)
                self.concavity_forks[c].add(fork)

                # Compute ligature segments from fork (if present)
                branches = pie.get_sector_adjacent_branches(j)
                for branch in branches:
                    found = False

                    for iv, n in enumerate(branch):
                        if n in lig:
                            found = True
                            continue
                        if found:
                            break
                    if not found:
                        continue
                    ligature_segment = set(branch[:iv])
                    bk = branch_key(branch)
                    self.ligatures[(bk, c)] = ligature_segment


    def compute_ligatures(self):
        '''A ligature L(b, c, f) along a branch b with respect to a fork c and a concavity c
            Is the branch region going from the fork to any vertex that has a rib terminating in the concavity's
            contact region and is closer to f than to the other end-vertex of the branch.

        Ligature segment. Connected segment along MA consisting of vertices that
        have ribs terminating in the contact region of a given concavity. The
        ligature regions of MA are the connected regions of MA that are covered
        by one or more ligature segment. Each ligature region is associated with
        one or more concavities. To analyise the branching structure of MA and
        drive the stroke segmentation procedure, it iseful to define a ligature
        subsegment with respect to a branch, an originating fork and a concavity
        c. It is a contiguous subsegment of the branch connecting the fork to
        any branch vertex falling inside the fork's disk and any vertex that is
        part of the ligature segment for the given concavity. A ligature
        subsegment with respect to multiple concavities C is the union of the
        ligature subsegments for all concavities in C.

        '''

        MA = self.MA

        features = self.features
        disks = MA.graph['disks']
        vpos = MA.graph['vpos']
        points = MA.graph['points']
        forks = [n for n in MA.nodes() if MA.degree(n) > 2]
        terminals = set([n for n in MA.nodes() if MA.degree(n) == 1])
        # we also compute ligatures for terminal vertices, which is only used for fork assigment
        forks_and_terminals = set(forks) | terminals

        C = [fi for fi in range(len(features)) if features[fi].sign < 0]
        assignements = {c:[] for c in C}


        pies = [ForkPie(self, fork, self.branches) for fork in forks]

        # Assign to each branch vertex the closest branch end-point
        vmap = self.closest_branch_endpoints
        vdist = self.closest_branch_endpoint_dist

        # Compute ligatures
        self.compute_ligature_regions()

        #double_concavities = set()
        single_branch_ligatures = set()
        double_branch_concavities = set()

        ligatures = {}

        sector_assignments = []
        C_to_sector = defaultdict(set)

        for i, (pie, f) in enumerate(zip(pies, forks)):
            incident = pie.incident_branches #incident_branches(MA, v, branches=branches)
            sector = []
            #if f == 1010:
            #    brk()

            for j in range(3):
                # branches on the side of this sector
                branches = pie.get_sector_adjacent_branches(j)

                #brk()
                # A CASA only branch does not create a valid sector
                if (casa.is_casa_only_branch(self.MA, branches[0]) or
                    casa.is_casa_only_branch(self.MA, branches[1])):
                    sector.append({'C':set(),
                                   'C_vertex_index':0,
                                   'adjacent_branches':branches})

                    continue

                # Find concavities that fall in this sector and have a rib ending in either branches
                Cb = set()
                # also store the index along branches
                C_vertex_index = [{},{}]
                invalid = set()
                C = set()

                for k in range(2):
                    overlap = disks_overlap(MA, branches[k][0], branches[k][-1])

                    # # Find closest ligature region to fork
                    # lr_close = None
                    # lr_dist = np.inf
                    # for v in branches[k]:
                    #     Cvr = self.get_ligature_region_concavities_for_vertex(v)
                    #     if f == vmap[v] and v in self.vertex_to_ligature_region:
                    #         lr = self.vertex_to_ligature_region[v]
                    #         d = vdist[v]
                    #         if d < lr_dist:
                    #             lr = lr
                    #             lr_dist = d

                    # if lr_close is None:
                    #     continue

                    lr_dist = np.inf

                    for iv, v in enumerate(branches[k]): #[1:]): #-1]):
                        closer = (vmap[v] == f)
                        if not closer:
                           continue

                        Cv = self.vertex_incident_concavities(v)
                        Cvr = self.get_ligature_region_concavities_for_vertex(v)

                        # if v not in self.vertex_to_ligature_region:
                        #     continue

                        # lr = self.vertex_to_ligature_region[v]

                        # if lr != lr_close :
                        #     continue

                        for c in Cvr: #r:
                            if c in invalid:
                                continue
                            if not pie.is_feature_in_sector(c, j):
                                invalid.add(c)
                                continue

                            if True: #vdist[v] < lr_dist:
                                lr_dist = vdist[v]
                                C.add(c)
                                if c in Cv:
                                    C_vertex_index[k][c] = iv
                        #endfor
                    #endfor
                #endfor

                sector.append({'C':C,
                                'C_vertex_index':C_vertex_index,
                                'adjacent_branches':branches})
                for c in C:
                    C_to_sector[c].add((i,j))

            sector_assignments.append(sector)

        for i, s in enumerate(sector_assignments):
            for j in range(3):
                C = s[j]['C']
                C_vertex_index = s[j]['C_vertex_index']
                # if forks[i] == 335:
                    # pdb.set_trace()

                if len(C) < 2:
                    continue

                branches = s[j]['adjacent_branches']
                #brk()


                c = self.select_concavity_for_sector(branches, C)
                s[j]['C'] = set([c])

                # self.debug_assignment(branches, C)
                # brk()
                # C_dist = {c:1000000 for c in C}
                # for k in range(2):
                #     for c in C:
                #         if c in C_vertex_index[k]:
                #             iv = C_vertex_index[k][c]
                #             C_dist[c] = min(C_dist[c], self.relative_distance(branches[k], iv))
                # C = [c for c in C]
                # D = [C_dist[c] for c in C]
                # s[j]['C'] = set([C[np.argmin(D)]])


        # for i, s in enumerate(sector_assignments):
        #     for j in range(3):
        #         C = s[j]['C']
        #         C_vertex_index = s[j]['C_vertex_index']
        #         if len(C) < 2:
        #             continue
        #         C = list(C)
        #         D = [geom.distance(disks[forks[i]].center, self.feature_point(c))
        #              for c in C]
        #         s[j]['C'] = set([C[np.argmin(D)]])
        # Make sure we have one concavity per sector
        # from networkx.algorithms.bipartite.matching import minimum_weight_full_matching

        # # def dummy(n):
        # #     return frozenset([-1, n])

        # dummy = len(features)
        # G = nx.Graph()
        # bottom_C = set()
        # sector_nodes = set()
        # for i, s in enumerate(sector_assignments):
        #     for j in range(3):
        #         C = s[j]['C']
        #         if len(C) > 1:
        #             G.add_node((i,j), bipartite=0)
        #             #G.add_node(dummy((i,j)), bipartite=1)
        #             sector_nodes.add((i,j))
        #             for c in C:
        #                 bottom_C.add(c)
        #                 G.add_node(c, bipartite=1)
        #                 w = 100-self.concavity_vertex_influence(c, forks[i])
        #                 G.add_edge((i, j), c, weight=w)
        #                 #G.add_node(dummy(c), bipartite=0)
        #                 #G.add_edge(dummy(c), dummy((i,j)), weight=w)
        #                 #G.add_edge((i,j), dummy((i,j)), weight=0)

        #                 if c in C_to_sector:
        #                     #if c == 13:
        #                     #    brk()
        #                     if len(C_to_sector[c]) > 1:
        #                         for i2, j2 in C_to_sector[c]:
        #                             if i2 == i:
        #                                 continue
        #                             sector_nodes.add((i2,j2))
        #                             G.add_node((i2, j2), bipartite=0)
        #                             w = 100-self.concavity_vertex_influence(c, forks[i2])
        #                             G.add_edge((i2, j2), c,
        #                                        weight=w)

        #                             #G.add_node(dummy((i2, j2)), bipartite=1)
        #                             #G.add_edge(dummy((i2, j2)), dummy(c), weight=w)
        #                             #G.add_edge((i2,j2), dummy((i2, j2)), weight=0)

        #                             G.add_edge((i2, j2), dummy, weight=200)
        #             # Add a dummy concavity for null assignments (see for example Old London S)
        #             G.add_node(dummy, bipartite=1)
        #             G.add_edge((i,j), dummy, weight=200)
        #             dummy += 1

        # # Try balancing
        # top_nodes = set([n for n, d in G.nodes(data=True) if d["bipartite"] == 0])

        # #top_forks = [forks[n[0]] for n in top_nodes]
        # matches = minimum_weight_full_matching(G, top_nodes=top_nodes)
        # #brk()

        # itl = list(matches.items())

        # #for i, j in sector_nodes:
        # #    sector_assignments[i][j]['C'] = set()

        # for a, b in matches.items():
        #     if type(a) == frozenset or type(b) == frozenset:
        #         continue
        #     if type(a) == tuple: # Wtf nx...
        #         (i, j), c = a, b
        #     else:
        #         c, (i, j) = a, b
        #     if not (i,j) in sector_nodes:
        #         continue
        #     s = sector_assignments[i][j]
        #     if c < len(self.features):
        #         s['C'] = set([c])
        #     else:
        #         s['C'] = set()

        self.ligatures = {}
        self.fork_concavities = defaultdict(set)
        self.concavity_forks = defaultdict(set)

        for i, sector in enumerate(sector_assignments):
            fork = forks[i]
            for j in range(3):
                s = sector[j]
                C = s['C']
                if not C:
                    continue

                self.fork_concavities[forks[i]] |= C
                for c in C:
                    self.concavity_forks[c].add(fork)

                C_vertex_index = s['C_vertex_index']
                branches = s['adjacent_branches']

                # infl = [self.concavity_vertex_influence(c, f) for c in C]
                # # If multiple concavities are assigned to this sector
                # # select the one that has highest influence
                # if len(C) > 1:
                #     C = [c for c in C]
                #     i = np.argmax([self.concavity_vertex_influence(c, f) for c in C])
                #     C = set([C[i]])

                # Create ligatures
                for k in range(2):
                    branch = branches[k]
                    for c in C:
                        if c in C_vertex_index[k]:
                            iv = C_vertex_index[k][c]
                        else:
                            #continue
                            iv = 0
                        # for idisk, n in enumerate(branch):
                        #     if (geom.distance(disks[n].center, disks[fork].center) >
                        #         disks[fork].r):
                        #         break
                        # iv = max(iv, idisk)
                        lig = set(branches[k][:iv+1])
                        bk = branch_key(branches[k])
                        self.ligatures[(bk, c)] = lig
        #brk()

        # self.concavity_forks_and_ligatures = defaultdict(list)

        # for (bk, c), lig in ligatures.items():
        #     # if (bk, c) in single_branch_ligatures and c in double_branch_concavities:
        #     #     continue
        #     self.ligatures[(bk, c)] = lig
        #     fork = bk[0]
        #     #if fork==222:
        #     #    brk()
        #     self.concavity_forks_and_ligatures[c].append((fork, lig))
        #     self.fork_concavities[fork].add(c)
        #     self.concavity_forks[c].add(fork)

        #brk()
    #endf

    def ligature_region(self, branches, C):
        ligature = set()
        for branch in branches:
            bk = branch_key(branch)
            for c in C:
                if (bk, c) in self.ligatures:
                    ligature |= self.ligatures[(bk, c)]
        return ligature

    def ligature_and_non_ligature_segments(self, branch, C, consider_fork=False, get_indices=False):
        ''' Union of ligature segments for a set of concavities'''
        # Accept also a branch_key
        if type(branch) == list:
            bk = branch_key(branch)
        else:
            bk = branch

        is_fork = self.MA.degree(branch[0]) > 2

        # ligature = self.ligature_region(C) & set(branch)
        ligature = set()
        for c in C:
            if (bk, c) in self.ligatures:
                ligature |= self.ligatures[(bk, c)]

        # Considering fork only if there is no ligature seems
        # to fix some thick cases such as Impact R
        if consider_fork and is_fork: # and not ligature:
            disks = self.MA.graph['disks']
            fd = disks[branch[0]]
            for n in branch:
                if geom.distance(disks[n].center, fd.center) < fd.r:
                    ligature.add(n)

        if not ligature:
            if get_indices:
                return [], list(range(len(branch)))
            return [], branch

        lig = []
        non_lig = []
        if get_indices:
            for i in range(len(branch)):
                if branch[i] in ligature:
                    lig.append(i)
                else:
                    non_lig.append(i)
        else:
            for n in branch:
                if n in ligature:
                    lig.append(n)
                else:
                    non_lig.append(n)
        return lig, non_lig
    #endf

    def csf_segment(self, i):
        # sanity check, should not happen
        if self.outline_to_csf_segments[i] is None:
            pdb.set_trace()
            return None

        fi, name = self.outline_to_csf_segments[i]
        return self.csf_segments[fi][name]
    #endf

    def csf_key_and_segment(self, i):
        # sanity check, should not happen
        if self.outline_to_csf_segments[i] is None:
            # pdb.set_trace()
            return 0, None

        fi, name = self.outline_to_csf_segments[i]
        return (fi, name), self.csf_segments[fi][name]
    #endf

    def csf_key_and_segment_indices(self, i):
        # sanity check, should not happen
        if self.outline_to_csf_segments[i] is None:
            # pdb.set_trace()
            return 0, []

        fi, name = self.outline_to_csf_segments[i]
        return (fi, name), self.csf_segment_indices[fi][name]
    #endf

    def assign_outline_features(self):
        ''' Assign CSFs to outline
            for each feature, we compute approximate tangent directions on each side of the contact arc (defined by two anchor points)
            for each (flattened) outline point we store if is covered by a support segment or a contact arc,
            each of these maps to a feature, and support segments map to the corresponding tangent direction

            Output:
                dict:
                    outline_map: maps each flattened outline index to a number of support segments and contact arc (should be one)
                    feature_tangents: maps each feature (concavity/convexity) to a pair of tangents
                    feature_segments: maps each feature to a pair of outline segments supporting it
                    features: concavities/convexities
                    contact_to_ribs: maps each feature to the ribs connecting points along its contact region to MA vertices

        '''
        # Note we are using "sleeve fitting" to approximate tangents
        # Ideally, this should be done with maximally blurred segments,
        # but in practice sleeve fitting is very similar and easier to implement
        sleeve_tol = self.get_sleeve_tolerance()

        MA = self.MA
        S = self.shape
        flat = self.flat_shape
        disks = MA.graph['disks']

        features = self.features #MA.graph['features']

        # mark all features for each subshape
        feature_indices = defaultdict(set)
        for f in features:
            for a in f.anchors:
                i, j = flat.shape_index(a)
                feature_indices[i].add(j)
            #endfor
        #endfor

        # Assign contact regions to CSFs (TODO change name)
        outline_map = [OutlinePoint() for i in range(flat.size)] # flattened outline index -> OutlinePoint
        # and support segments
        self.outline_to_support_segments = [[] for i in range(flat.size)]
        self.outline_to_csf_segments = [None for i in range(flat.size)]

        points_to_nodes = {}
        for n in MA.nodes():
            a, b = disks[n].anchors
            points_to_nodes[a] = n
            points_to_nodes[b] = n

        self.points_to_nodes = points_to_nodes


        self.csf_segments = []
        self.csf_segment_indices = []

        for feature_index, f in enumerate(features):
            a, b = f.anchors
            i, ja = flat.shape_index(a)
            i, jb = flat.shape_index(b)
            n = S[i].shape[1]
            #brk()
            m = (jb - ja)%n + 1
            P = []
            contact_inds = []

            # Store CSF segments
            self.csf_segments.append(dict(contact=f.contact,
                                          support_left=f.support[0],
                                          support_right=f.support[1]))
            # And indices (for normals)
            self.csf_segment_indices.append(dict(contact=f.contact_inds,
                                          support_left=f.support_inds[0],
                                          support_right=f.support_inds[1]))
            for j in range(m):
                k = (ja + j)%n
                contact_inds.append(flat.flat_index(i, k))
                ind = flat.flat_index(i, k)
                # There are cases (e.g. Kegger B) where a large convex feature overlaps
                # with a small concave one and replaces the assignment, thus disqualifying it
                # This is due to a bug here or in path_sym, this is a workaround to prioritize concavities
                if (outline_map[ind].contact is None or
                    features[outline_map[ind].contact].sign >= 0):
                    outline_map[ind].contact = feature_index

            # TODO (maybe obsolete) support segments
            for seg_inds, seg in zip(f.support_inds, f.support):
                for j in seg_inds:
                    self.outline_to_support_segments[j].append(seg)
            #endfor

            if True: # f.sign < 0:
                for seg_inds, name in [(f.contact_inds, 'contact'),
                                    (f.support_inds[0], 'support_left'),
                                    (f.support_inds[1], 'support_right')]:
                    for j in seg_inds:
                        if self.outline_to_csf_segments[j] is None:
                            self.outline_to_csf_segments[j] = (feature_index, name)
            #endfor

        #endfor
        self.outline_map = outline_map

        # Compute feature tangents
        sleeve_tol = self.get_sleeve_tolerance()
        self.feature_tangents = []
        self.feature_tangent_origins = []

        cur = 0
        for i, f in enumerate(features):
            L = f.support[0]
            R = f.support[1]

            # if i==76:
            #     brk()
            tl = tangent_cover(L, sleeve_tol)[0]
            tr = tangent_cover(R, sleeve_tol)[0]

            if f.sign < 0. and cfg.debug_draw:
                draw_tangent(L[:,0], tl)
                draw_tangent(R[:,0], tr)

            self.feature_tangents.append([tl, tr]) #Tl[0], Tr[0]])
            self.feature_tangent_origins.append([L[:,0], R[:,0]]) #Tl[0], Tr[0]])
        #endfor features

        # Map contact regions to MA vertices
        self.contact_to_ribs = defaultdict(set)
        for n in MA.nodes():
            for i in disks[n].anchors:
                if outline_map[i].has_contact:
                    self.contact_to_ribs[outline_map[i].contact].add((i, n))


    #end

    def draw_shape_and_skeleton(self, draw_features=False):
        # Works for both FeatureSkeleton and StrokeDecomposition
        #plut.stroke_shape(self.shape, 'k', alpha=0.5, linestyle=':')
        casa.draw_shape_and_skeleton(self.MA, features=False)
        vpos = self.MA.graph['vpos']
        if draw_features:
            casa.draw_features(self.MA)
        #SMA = [branch_contour(branch, vpos) for branch in self.branches]
        #plut.stroke_shape(SMA, 'k', closed=False, alpha=0.7)
    #endf
#end cls

def branch_segments(fskel, branch):
    ''' get segments of a branch, used to orient anchors along a branch'''
    segs = []

    MA = fskel.MA
    vpos = MA.graph['vpos']

    for a, b in zip(branch, branch[1:]):
        seg = vpos[a], vpos[b]
        segs.append(seg)
    #endfor

    if not segs:
        return [],[]

    segs.append(segs[-1])

    # Make sure there are no 0 length segments
    m = len(segs)
    too_short = [i for i in range(len(segs)) if geom.distance(*segs[i]) < 1e-5]

    for i in too_short:
        fixed = False
        # backtrack
        j = i-1
        while j >= 0:
            if not j in too_short:
                segs[i] = segs[j]
                fixed = True
            j = j-1
            break
        # otherwise forward
        if not fixed:
            j = i+1
            while j < m:
                if not j in too_short:
                    segs[i] = segs[j]
                    fixed = True
                j = j+1
                break
        if not fixed:
            #assert(False)
            print('Warning corrupt short branch segment, was not able to fix!')
    #endfor fix short segs

    return segs
#end

def branch_features_and_anchors(fskel, branch, signs=[-1,0,1], debug_draw=True):
    ''' Get all CSFs and vertex anchors ordered along a branch'''
    # if branch[0] == 549 and branch[-1] == 758:
    #     pdb.set_trace()

    visited = set()

    MA = fskel.MA
    disks = MA.graph['disks']
    points = MA.graph['points']

    features = fskel.features

    segs = branch_segments(fskel, branch)

    # all anchors along sides
    left_right_anchors = [[], []]
    left_right_nodes = [[], []]

    for n, seg in zip(branch, segs):
        if not seg:
            continue
        for p in disks[n].anchors:
            if geom.left_of(points[p], *seg):
                left_right_anchors[0].append(p)
                left_right_nodes[0].append(n)
            else:
                left_right_anchors[1].append(p)
                left_right_nodes[1].append(n)
            #endif
        #endfor anchors
    #endfor

    left_right_features = [[], []]

    for side in range(2):
        anchors = left_right_anchors[side]
        nodes = left_right_nodes[side]

        for n, p in zip(nodes, anchors):
            # Need to skip first and last nodes, because these might be forks
            # and be assigned to concavities that are not relevant to this branch
            if n == branch[0] or n == branch[-1]:
                continue # Skip first node

            opoint = fskel.outline_map[p]
            fi = opoint.feature_index
            if fi is None:
                continue

            if fi in visited:
                continue

            if features[fi].sign == 0:
                left_right_features[side].append(fi)
                visited.add(fi)
                continue

            if not opoint.has_contact:
                continue
            # if np.dot(d, geom.normalize(points[p] - disks[n].center)) < -1e-1:
            #     continue
            fi = opoint.contact

            if features[fi].sign < 0 and cfg.debug_draw:
                plut.draw_line(points[p], disks[n].center, 'r', alpha=0.9)

            visited.add(fi)
            left_right_features[side].append(fi)
        #endfor
    #endfor

    return left_right_features, left_right_anchors
#end

def incident_branches_with_loops(MA, fork, branches=[]):
    ''' Computes incident branches to a fork considering loops,
        if a loop is found, the branch is added a second time in a reversed direction'''
    if not branches:
        branches = graph_branches(MA)

    incident = incident_branches(MA, fork, branches) # Note that we assume that this has oriented the branches starting at given fork

    # loop case
    for branch in list(incident):
        if branch[0] == branch[-1]:
            incident.append(branch[::-1])
        #endfor
    #endif

    return incident
#end

# Branch ligatures, can be called with StrokeDecomposition object

def ligature_and_non_ligature_segments(
    Sd, branch, C=set(), consider_fork=False, only_fork=False, get_indices=False
):
    """Ligature and non ligature segments of a branch

    Args:
        Sd (StrokeDecomposition): StrokeDecomposition
        branch (list): branch
        C (set, optional): Subset of concavities to consider. Defaults to set().
        consider_fork (bool, optional): If True consider branch points in fork as ligature. Defaults to True.

    Returns:
        (list, list): ligature and non ligature branch segments
    """
    fskel = fskel_or_sd(Sd)
    return fskel.ligature_and_non_ligature_segments(
        branch, C, consider_fork, get_indices=get_indices
    )


def branch_without_ligature(
    Sd, branch, max_len=100, C=set(), consider_fork=False, safe=True
):
    """Branch without ligature region
    DEPRECATE
    Args:
        Sd (StrokeDecomposition): StrokeDecomposition or FeatureSkeleton
        branch (list): branch
        C (set, optional): Subset of concavities to consider. Defaults to set().
        max_len (int, optional): Maximum branch length
        consider_fork (bool, optional): If True consider branch points in fork as ligature. Defaults to False.

    Returns:
        list: non ligature branch segment
    """
    fskel = fskel_or_sd(Sd)
    lig, non_lig = ligature_and_non_ligature_segments(fskel, branch, C, consider_fork)
    if non_lig:
        return non_lig[:max_len]
    else:
        if safe:
            print("branch_without_ligature: found ligature only branch")
            return lig[-max_len:]
    return []
# endf


def branch_first_non_ligature_point(Sd, branch, C=set(), consider_fork=False):
    fskel = fskel_or_sd(Sd)
    disks = fskel.MA.graph["disks"]
    lig, non_lig = ligature_and_non_ligature_segments(fskel, branch, C, consider_fork)
    if non_lig:
        return disks[non_lig[0]].center
    return disks[lig[-1]].center


def branch_protruding_hermite_point(
    Sd, branch, C=set(), debug_draw=False, get_non_ligature=False, consider_fork=False
):
    """ Return point and tangent to branch at limit of ligature region"""
    fskel = fskel_or_sd(Sd)
    MA = fskel.MA
    vpos = MA.graph["vpos"]
    branch_ligature, branch_non_ligature = ligature_and_non_ligature_segments(
        fskel, branch, C, consider_fork=consider_fork
    )

    ind = 0
    if len(branch_non_ligature) < 2:
        #branch_non_ligature  = branch[-2:]
        branch_non_ligature = branch[:2]

    P = branch_contour(branch_non_ligature, vpos)
    T = tangent_cover(P, fskel.get_sleeve_tolerance(), False)

    if debug_draw and cfg.debug_draw:
        # Plig = branch_contour(branch_ligature, vpos)
        # plut.stroke_poly(Plig, 'r', closed=False)
        # fs.draw_tangent(P[:,0], T[0], len=130)
        pass

    if get_non_ligature:
        return branch_non_ligature, P[:, 0], T[ind]

    return P[:, 0], T[ind]
# endf

def branch_protruding_direction(Sd, branch, C=set(), debug_draw=False):
    """ Return protruding direction of a branch"""
    fskel = fskel_or_sd(Sd)

    # If no concavities have been specified, assume we consider the ones assigned
    # to the originating fork and cache the protruding direction for later use
    if not C:
        # default_C = True
        C = fskel.fork_concavities[branch[0]] #Sd.fork_concavities(branch[0])

    # compute once
    bk = frozenset([branch_key(branch), frozenset(C)])

    if bk in fskel.protruding_directions and not debug_draw:
        return fskel.protruding_directions[bk]

    d = branch_protruding_hermite_point(Sd, branch, C, debug_draw)[1]
    # if default_C:
    fskel.protruding_directions[bk] = d
    return d
# endf


def bisector_offset(p1, t1, p2, t2):
    th1 = np.arctan2(t1[1], t1[0])
    th2 = np.arctan2(t2[1], t1[0])
    th = th1 + geom.angle_between(t1, t2)/2
    x = geom.perp(geom.direction(th))
    if np.dot(t2, x) < 0:
        x = -x
    return x

def hermite_association(Sd, pl, tl, pr, tr, d=None, use_exp_dist=False):
    if d is None:
        d = geom.distance(pl, pr)
        # See Amador A (1116) as an example
        # With no ligature, the tangents have the same origin,
        # which will always result in an arbitrarily small association.
        # As a workaround, shift the origins along the tangents by an arbitrarily small amount.
        # This will increase association, and will result in a small degree of smoothing with
        # the presence of a corner
        if d < Sd.ds*2:
            pr = pr + bisector_offset(pl, tl, pr, tr)*Sd.ds*2
            #th = geom.angle_between(tl, tr)/
            #pl = pl + tl * Sd.ds * 0.5
            #pr = pr + tr * Sd.ds * 0.5
        d = geom.distance(pl, pr)
    a = ernst_association(pl, tl, pr, tr, d, flip_first=True, use_exp_dist=use_exp_dist)
    return a  # first=True)


def fork_group_incident_branches(Sd , forks, skip_glue=False, branches=None):
    """Compute MA branches incident to a fork group,
        assumes glue nodes have been computed

    Args:
        Sd ([StrokeDecomposition]): [stroke decomposition object]
        group ([ForkGroup or fork ID]): list of forks
        skip_glue (bool, optional): [skip "Glue" region, connecting forks]. Defaults to False.
        branches ([list], optional): [subset of branches to consider]. Defaults to None.

    Returns:
        [list]: [branches incident to fork group]
    """

    fskel = fskel_or_sd(Sd)
    MA = fskel.MA

    if branches is None:
        branches = fskel.branches  # Sd.flexure_branches #Sd.branches

    incident = []
    visited = set()

    def is_glue_branch(branch):
        return branch[0] != branch[-1] and branch[0] in forks and branch[-1] in forks

    for fork in forks:
        fork_incident = incident_branches_with_loops(MA, fork, branches)
        for branch in fork_incident:
            if BID(branch) in visited and is_glue_branch(
                branch
            ):  # fs.is_glue_branch(branch, glue)): # and Need to test visited for loops
                continue
            incident.append(branch)
            visited.add(BID(branch))

    return incident
# endf


def fork_incident_branches(Sd, fork, branches=None):
    """Compute MA branches incident to a fork

    Args:
        Sd ([StrokeDecomposition]): [stroke decomposition object]
        fork ([int]): [fork ID]
        branches ([list], optional): [branches to consider]. Defaults to None.

    Returns:
        [type]: [description]
    """
    return fork_group_incident_branches(Sd, [fork], branches=branches)
# endf

##############################################################################
## Drawing utils
#
def draw_outline_features(fskel, tangent_length=70, overlay=False):
    if not overlay:
        fskel.draw_shape_and_skeleton()

    features = fskel.features

    MA = fskel.MA

    for i in range(len(features)):
        f = features[i]
        clr = 'r'
        if f.sign > 0:
            clr = 'b'

        if f.sign != 0:
            plut.stroke_circle(f.center, f.r, clr, alpha=0.2)

        for j in range(2):
            clr = 'b'

            if f.sign < 0:
                clr = 'r'
            elif f.sign > 0:
                clr = 'b'
            else:
                clr = 'y'

            plut.stroke_poly(f.contact, clr, closed=False, linewidth=3., alpha=1)
        #endfor
    #endfor
#endf

def draw_contact_segments(fskel, clr='r', concave_only=True, linewidth=2):
    features = fskel.features

    MA = fskel.MA

    for i in range(len(features)):
        f = features[i]
        if f.sign >= 0:
            if concave_only:
                continue
        plut.stroke_poly(f.contact, clr, closed=False, linewidth=linewidth, alpha=1)
    #endfor
#endf

def draw_concavity_assignment(fskel, merge=True, overlay=False):
    features = fskel.features

    MA = fskel.MA
    forks = [n for n in MA.nodes() if MA.degree(n) > 2]

    for i, fork in enumerate(forks):
        clr = plut.default_color(i)
        C = fskel.fork_concavities[fork]

        for c in C:
            f = features[c]
            r = max(20, f.r)
            plut.fill_circle(f.center, r, clr, alpha=0.5)
            plut.stroke_circle(f.center, r, clr, alpha=1., linewidth=2.)
        #endfor
    #endfor
#endf

#### Deprecated utils
def branch_elongation(fskel, branch):
    ''' Peripheral branch elongation criterion as defined by Blum and Nagel (1978)
        ratio between branch_length - fork radius + tip radius and max chord length
        Currently using stick-out instead
    '''
    #if branch[0] in [689]:
    #    pdb.set_trace()
    MA = fskel.MA
    vpos = MA.graph['vpos']
    points = MA.graph['points']
    disks = MA.graph['disks']
    # points along branch except for junction
    P = branch_contour(branch, vpos)
    # max internal edge width

    c_f = disks[branch[0]].center
    r_f = disks[branch[0]].r
    branch_without_junction = branch[1:] #:-1]
    chord_max = 1
    for i, v in enumerate(branch_without_junction):
        a, b = disks[v].anchors
        w = np.linalg.norm(points[a] - points[b])
        if w > chord_max:
            chord_max, i_max = w, i+1

    c1, c2 = points[list(disks[branch[i_max]].anchors)]
    m = (c1 + c2)/2
    l_b = geom.chord_length(P)
    r_t = disks[branch[-1]].r #geom.distance(disks[branch[-1]].center, fskel.flat_shape.wrapped_midpoint(*disks[branch[-1]].anchors))
    c_t = disks[branch[-1]].center
    s = (l_b + r_t - r_f) / chord_max
    return s
#endf

def get_branch_contour(MA, branch, support=None, endpoints=None, branch_anchors=None, debug_draw=False):
    """Get supporting contour segment for a branch (directed)

    Args:
        MA (nx.Graph): Medial Axis
        branch (list): branch
        support ([type], optional): [description]. Defaults to None.
        endpoints (tuple (2 ints), optional): termination points for contour traveral. Defaults to None.
        branch_anchors (dict, optional): If provided returns a map from branch nodes to MA anchor pairs. Defaults to None.

    Returns:
        2xn ndarray: contour
    """
    disks = MA.graph['disks']
    flat = MA.graph['flat']
    # See if we find the desired contour region if requestd
    if endpoints is not None and branch_anchors is not None:
        Al, Ar = branch_anchors[branch_key(branch)]
        # Due to sampling artefacts and MA regularization it may happen that one or more points are missing
        # not robust but it works for the moment.
        if endpoints[0] in Al or endpoints[1] in Ar:
            l, r = endpoints
            Pl = flat.wrapped_contour_shortest(Al[1], l)
            Pr = flat.wrapped_contour_shortest(Ar[1], r)
            return np.hstack([Pl, Pr]) # note. wrapped_contour_shortest already orients segments
        elif endpoints[1] in Al or endpoints[0] in Ar:
            l, r = endpoints[::-1]
            Pl = flat.wrapped_contour_shortest(Al[1], l)
            Pr = flat.wrapped_contour_shortest(Ar[1], r)
            return np.hstack([Pl, Pr])
        else:
            pass #print('whatup')
    #endif

    # short branch case
    if len(branch) == 2:
        a, b = disks[branch[-1]].anchors
        return flat.wrapped_contour(a, b, safe=True)

    # Unless specified start traversal from second branch point
    # first point is likely a fork, and its anchor points will not be well defined in MA
    if support is not None:
        ia, ib = support
    else:
        ia, ib = disks[branch[1]].anchors

    if debug_draw:
        plut.draw_line(flat.flat[:,ia], flat.flat[:,ib], plut.colors.cyan,  linestyle=':', linewidth=1.)

    # Test both segments
    Ia, Ib = flat.wrapped_range_bidirectional(ia, ib, safe=True)

    # get points along branch for finding the right contour segment
    # again hacky, because of sampling issues
    anchor_nodes = branch[:-1]

    if MA.degree(branch[-1])==1 or len(branch)<3:
        anchor_nodes = branch[1:]
    else:
        anchor_nodes = branch[1:-1]

    anchor_p = set(sum([list(disks[n].anchors) for n in anchor_nodes], []))
    ca = anchor_p & set(Ia)
    cb = anchor_p & set(Ib)

    if ca > cb:
        return flat.flat[:,Ia]
    elif ca < cb:
        return flat.flat[:,Ib]
    else:
        if len(Ia) < len(Ib):
            return flat.flat[:,Ia]
        else:
            return flat.flat[:,Ib]
#endf


def stick_out(MA, branch, support=None, endpoints=None, branch_anchors=None, debug_draw=False):
    ''' Stick out measure
        De Winter, Joeri, and Johan Wagemans. (2006) ‘Segmentation of Object Outlines into Parts: A Large-Scale Integrative Study’.
    '''
    points = MA.graph['points']
    disks = MA.graph['disks']
    #edge = data[(branch[0], branch[1])]
    #ia, ib = edge.anchors
    ia, ib = disks[branch[1]].anchors
    if support is not None:
        ia, ib = support
    pa, pb = points[ia], points[ib]
    #brk()
    # Note, still use branch, just support for base chord length
    try:
        P = get_branch_contour(MA, branch, support, endpoints, branch_anchors, debug_draw=debug_draw) #P = flat.wrapped_contour(edge.anchors[0], edge.anchors[1], safe=True)
    except ValueError:
        return 10000. # If we are here, we reached another sub-shape so consider stick-out aribitrarily high

    if debug_draw:
        plut.stroke_poly(P, 'r', closed=False, linewidth=1.)

    w = geom.chord_length(P)
    return  w / geom.distance(pa, pb)
#endf
