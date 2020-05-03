from importlib import reload
import time, math, pdb, copy, os, sys
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import random

from scipy.ndimage.filters import gaussian_filter1d
import autograff.plut as plut
import autograff.geom as geom

#from autograff.gauss import *

from autograff.algorithms import UnionFind, dtw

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
                             remove_edge_safe,
                             sort_nodes_deepest_first,
                             traverse_directed_nodes)

from autograff.geom.tangent_cover import tangent_cover
import autograff.symmetry.voronoi_skeleton as vma
from autograff.geom.simplify import dce
import autograff.geom.clipper_wrap as clip

import strokestyles.outline_analysis as oa
reload(oa)
import strokestyles.cocircularity as ccc
reload(ccc)
from strokestyles.cocircularity import cocircularity, interior_angle, ernst_association

import strokestyles.feature_skeleton as fs
reload(fs)
import strokestyles.common as cmn
reload(cmn)
from strokestyles.common import *

import strokestyles.defaults as defaults

import cautograff as ag # <- required for shape unions etc.

glob = {} # globals for debug

# Configuration
cfg = lambda: None
cfg.debug_draw = True
cfg.plot_fork_ids = False
cfg.debug_faces = False
cfg.draw_histogram = False
cfg.draw_features = True

cfg.fast_intersections = True

cfg.morpho_ball_threshold = defaults.morpho_ball_threshold #0.4 #0.1 # <- branch saliency histogram 'ball' term, under which a junction must be morphological
cfg.branch_saliency_thresh = defaults.branch_saliency_thresh #0.5 #0.2 #0.1
cfg.branch_saliency_lambda = defaults.branch_saliency_lambda 
cfg.nested_branch_saliency = defaults.nested_branch_saliency
cfg.T_junction_thresh = defaults.T_junction_thresh #0.5 #2
cfg.blunt_tip_thresh = defaults.blunt_tip_thresh
cfg.shortcut_weight = 2.
cfg.gestalt_angle_tolerance = 15 #5 #5 #40 # Degrees, allowed tolerance for bisectors in corner Gestalt comp.
cfg.max_radius_multiplier = 3 # <- maximum allowed distannce between forks to construct a split, as a multiple of max MA radius
cfg.min_split_concavity_saliency = 1e-8 #0.00001 #0.001
cfg.min_crossing_concavity_saliency = 0.001
cfg.crossing_association = defaults.crossing_association #  0.25 #0.3
cfg.max_crossing_angle = 70. # <- Maximum allowed angle between two splits to construct a crossing
cfg.Y_junction_saliency_thresh = 0.05 # <- Minnimum saliency of a concavity to create a Y-junction

cfg.use_gestalt = True
cfg.concavity_influence_multiplicative = True # < Optionally can consider
# split influence on significance histogram.
# however no benefit that justifies added complexity
cfg.consider_splits_in_histogram = False

cfg.debug_flow = False
cfg.debug_branch_dir = False
#fs.cfg.straightness_tolerance = 9

cfg.fork_overlap_eps = 1.

cfg.locally_convex_thresh = cfg.gestalt_angle_tolerance #geom.radians(15) #np.sin(geom.radians(10)) #np.sin(geom.radians(20)) #45))
cfg.allow_nested_elbows = False

cfg.debug_crossings = False
#class Junction:
#    def __init__(self, kind, forks, glue_nodes, ):
#        Junction = namedtuple('Junction', 'forks kind glue_nodes salient')
#
#
#        self.kind
def compute_stroke_decomposition(fskel):
    Sd = StrokeDecomposition(fskel)
    Sd.label_junctions()
    return Sd

def debug_error(msg):
    print(msg)
    #pdb.set_trace()
#endf
    
pair = lambda a, b: frozenset([a, b])

#BID = lambda branch: fs.branch_unique_id(branch)
BID = fs.BID

Split = namedtuple('Split', 'branches features hermite_pair hermite_pair_split flow_dir protruding fork a b num_intersecting_branches C intersection_verts gestalt') # protruding')

Connection = namedtuple('Connection', 'A B hermite_a hermite_b')
ForkGroup = namedtuple('ForkGroup', 'forks glue_nodes')
Junction = namedtuple('Junction', 'forks kind glue_nodes branch C data')

def is_topological(jun):
    return jun.kind=='T' or jun.kind=='Y' or jun.kind=='crossing'

def is_t_type(jun):
    return jun.kind == 'T' or (jun.kind=='Y' and jun.data['subtype']=='T')

def get_MA(fskel_or_MA):
    if type(fskel_or_MA) == nx.Graph:
        MA = fskel_or_MA
        assert(endpoints is None)
    else:
        MA = fskel_or_MA.MA
    return MA

from scipy.special import erf

def algebraic_sigmoid(x, mu, k):
    x = (x-mu)*k
    v = x / np.sqrt(1 + x**2)
    return 0.5 + 0.5*v

def exp_rise_max(x, mu):
    return 1 - np.exp(mu * (1 - x))

def inv_axis_speed_factor(theta):
    return np.sqrt(2)*np.sin(theta/2)

def inv_axis_speed_ratio(Sd, branch, debug_draw=False):
    MA = Sd.MA
    speed_ratio = 1
    if MA.degree(branch[0])>2:
        fork = branch[0]
        opposite_branches = [b for b in fs.incident_branches_with_loops(MA, fork)
                             if fs.branch_key(b) != fs.branch_key(branch)]
        d1, d2 = [branch_protruding_direction(Sd, b, debug_draw=debug_draw) for b in opposite_branches]
        
        theta = abs(geom.angle_between(d1, d2))
        #defprint(geom.degrees(theta))
        if theta < np.pi/2:
            speed_ratio  = np.sqrt(2)*np.sin(theta/2)
    return speed_ratio 

def branch_saliency(Sd, branch, support=None, endpoints=None, mu=None, debug_draw=False, get_stickout=False, avoid_nodes=set(), vinv_in=None):
    MA = Sd.MA
    s = fs.branch_saliency(MA, branch, support=None, endpoints=None, debug_draw=debug_draw, avoid_nodes=avoid_nodes)
    vinv = 1. #inv_axis_speed_ratio(Sd, branch)
    if vinv_in is not None:
        vinv = vinv_in
    beta = exp_rise_max(s, cfg.branch_saliency_lambda*vinv) #*fs.radius_slope_measure(fskel_or_MA, branch)
    if get_stickout:
        return beta, s
    return beta

def branch_saliency_threshold_for_angle(ang):
    ang = max(ang, geom.radians(30))
    return max(cfg.branch_saliency_thresh,  exp_rise_max(1. / abs(np.sin(ang/2)))) #, geom.radians(60)))) + 0.5)

def find_tip_T_junction(Sd, branch):
    tip_junction_types = Sd.junction_types_for_fork(branch[-1])
    endpoints = None
    if branch[-1] in Sd.junction_map:
        for jun in Sd.junction_map[branch[-1]]:
            if is_t_type(jun) and fs.branch_key(branch[::-1]) == fs.branch_key(jun.data['protruding_branch']):
                return jun
    return None

# def branch_saliency_segmentation(Sd, branch, mu=None, support=None, debug_draw=False, get_stickout=False):
#     features = Sd.fskel.features
#     jun = find_tip_T_junction(Sd, branch)
#     endpoints = None
#     if jun is not None:
#         a, b = jun.C
#         endpoints = [features[a].i, features[b].i]                
#     beta, s = branch_saliency(Sd.fskel, branch, support, endpoints=endpoints, mu=mu, debug_draw=debug_draw, get_stickout=True)
#     if get_stickout:
#         return beta, s, endpoints is not None
#     return beta, endpoints is not None
# #endf

def traverse_without_T_junctions(Sd, branch):
    avoid_nodes = set()
    fork = branch[0]
    for jun in Sd.junctions:
        if fork in jun.forks or not is_t_type(jun):
            continue
        pr = jun.data['protruding_branch']
        avoid_nodes.add(pr[1])
    return traverse_directed_nodes(Sd.MA, branch[0], branch[1], avoid_nodes)
    
# def traverse_without_T_junctions(Sd, branch):
#     avoid_nodes = set()
#     fork = branch[0]
#     for jun in Sd.junctions:
#         if fork in jun.forks or not is_t_type(jun):
#             continue
#         pr = jun.data['protruding_branch']
#         avoid_nodes.add(pr[1])
#     return traverse_directed_nodes(Sd.MA, branch[0], branch[1], avoid_nodes)
def traverse_disqualified_branches(Sd, branch, branches):
    nodes = set(traverse_without_T_junctions(Sd, branch))
    bids = set()
    for branch in branches:
        if not set(branch) - nodes:
            bids.add(BID(branch))
    return bids

def branch_saliency_segmentation(Sd, branch, mu=None, support=None, debug_draw=False, get_stickout=False, vinv_in=None, force_segmentation=False):
    # ##### NO SEGMENTATION SAL.
    if not cfg.nested_branch_saliency and not force_segmentation:
        beta, s = branch_saliency(Sd, branch, get_stickout=True, debug_draw=debug_draw, vinv_in=vinv_in)
        if get_stickout:
            return beta, s, False 
        return beta, False
    # #####

    features = Sd.fskel.features
    fork = branch[0]
    avoid_nodes = set()
    for jun in Sd.junctions:
        if fork in jun.forks or not is_t_type(jun):
            continue
        pr = jun.data['protruding_branch']
        if len(pr) < 3:
            # a branch with 2 vertices is tricky, as setting the second vertex to avoid,
            # will affect any branch incident to the same fork
            avoid_nodes.add(pr[0]) # Japanese 3017: K
        else:
            avoid_nodes.add(pr[1]) 
    beta, s = branch_saliency(Sd, branch, support, mu=mu, debug_draw=debug_draw, get_stickout=True, avoid_nodes=avoid_nodes, vinv_in=vinv_in)
    if get_stickout:
        return beta, s, False 
    return beta, False
#endf


def is_branch_stable(Sd, branch, thresh, debug_draw=False, vinv_in=None, saliency_out={}):
    fskel = Sd.fskel
    saliency_out['beta'] = 1
    if cfg.allow_nested_elbows:
        s, _ = branch_saliency_segmentation(Sd, branch, debug_draw=debug_draw, vinv_in=vinv_in)
    else:        
        if find_tip_T_junction(Sd, branch) is not None:
            return True
        s, _ = branch_saliency_segmentation(Sd, branch, debug_draw=debug_draw, vinv_in=vinv_in)
    saliency_out['beta'] = s
    if s > thresh:
        return True
    #if set(branch[1:]) & fskel.ligature_regions:
    #    return True
    return False
#endf
    
######################################################################
## fork groups 

def forks_overlap(MA, a, b):
    disks = MA.graph['disks']
    return geom.distance(disks[a].center, disks[b].center) < (disks[a].r + disks[b].r + cfg.fork_overlap_eps)
#endf

def compute_fork_groups(Sd, merge=True, debug_draw=False, skip_forks=set()):
    ''' Compute groups of overlapping forks
    
    Args:
        Sd ([StrokeDecomposition]): [stroke decomposition object]
        merge (bool, optional): [actually group or not]. Defaults to True.
        debug_draw (bool, optional): [draw group assignments]. Defaults to False.
        skip_forks ([set], optional): [skip given forks]. Defaults to set().
    
    Returns:
        [list of ForkGroups, set]: [ForkGroups and forks of MA (set)]
    '''

    MA = Sd.MA #_pruned
    disks = MA.graph['disks']
    
    all_forks = [n for n in MA.nodes() if MA.degree(n) > 2 and n not in skip_forks]

    # Connected forks    
    forkG = nx.Graph()
    for f in all_forks:
        forkG.add_node(f)
    for f in forkG.nodes():
        branches = fork_incident_branches(Sd, f)
        for b in branches:
            if forkG.has_node(b[-1]):
                forkG.add_edge(f, b[-1])

    # iterate all forks and add to disjoint set (for eventual merging)
    uf = UnionFind()
    for fork in all_forks:
        uf[fork]

    #pdb.set_trace()

    # simply merge overlapping forks
    if merge:
        combs = combinations(all_forks, 2)
        for a, b in combs:
            if forks_overlap(MA, a, b) and forkG.has_edge(a, b): 
                uf.union(a, b)    
            #endfor
        #endif
    #endif
    
    fork_groups = []
    
    for forks in uf.get_sets().values():
        # compute glue nodes
        glue_nodes = set()
        if len(forks) < 2:
            glue_nodes.add(forks[0])
        else:
            for fa, fb in combinations(forks, 2):
                glue_nodes = glue_nodes | set(nx.shortest_path(MA, fa, fb))
                
        fork_groups.append(ForkGroup(forks=forks, glue_nodes=glue_nodes))
    #endif
    
    if debug_draw:
        for i, group in enumerate(fork_groups):
            clr = plut.default_color(i)
            for n in group.forks: #junction.glue_nodes:
                plut.fill_circle(disks[n].center, disks[n].r, clr, alpha=0.3)
                # uncomment to figure node numbers
                if cfg.plot_fork_ids:
                    plt.text(*disks[n].center + np.random.uniform(-50,50,2), '%d'%(n), fontsize=6, color='k')
            for f in group.forks:
                plut.stroke_circle(disks[f].center, disks[f].r, clr, linewidth=2.)
    # End naive
    return fork_groups, set(all_forks)
#end
   
def fork_group_concavities(Sd, group):
    fskel = Sd.fskel
    if type(group)==ForkGroup:
        forks = group.forks
    else:
        forks = [group]
        
    concavities = set()
    
    for fork in forks:
        concavities |= fskel.fork_concavities[fork]
        
    return concavities
#endf

def fork_concavities(Sd, fork):
    return fork_group_concavities(Sd, fork)
#endf
 
def fork_group_incident_branches(Sd, group, skip_glue=False, branches = None):
    """Compute MA branches incident to a fork group,
        assumes glue nodes have been computed
    
    Args:
        Sd ([StrokeDecomposition]): [stroke decomposition object]
        group ([ForkGroup or fork ID]): [fork group or fork ID]
        skip_glue (bool, optional): [skip "Glue" region, connecting forks]. Defaults to False.
        branches ([list], optional): [subset of branches to consider]. Defaults to None.
    
    Returns:
        [list]: [branches incident to fork group]
    """
    if type(Sd)==fs.FeatureSkeleton:
        fskel = Sd
    else:
        fskel = Sd.fskel
    MA = Sd.MA

    if branches is None:
        branches = Sd.branches # Sd.flexure_branches #Sd.branches
    
    if type(group) == ForkGroup:
        forks = group.forks
        #glue = group.glue_nodes
    elif type(group) == list:
        forks = group
        #glue = Sd.glue_nodes
    else:
        forks = [group]
        #glue = set() #Sd.glue_nodes

    incident = []
    visited = set()
    def is_glue_branch(branch):
        return branch[0] != branch[-1] and branch[0] in forks and branch[-1] in forks
    
    for fork in forks:
        fork_incident = fs.incident_branches_with_loops(MA, fork, branches)
        for branch in fork_incident:
            if (BID(branch) in visited and is_glue_branch(branch)): # fs.is_glue_branch(branch, glue)): # and Need to test visited for loops
                continue
            incident.append(branch)
            visited.add(BID(branch))

    # if this is a multiway junction, remove branches that are part of the glue region
    # if skip_glue:
    #     if len(forks) > 1:
    #         incident = [branch for branch in incident if not fs.is_glue_branch(branch, glue)]

    return incident
#endf
    
def fork_incident_branches(Sd, fork, branches=None):
    """Compute MA branches incident to a fork
    
    Args:
        Sd ([StrokeDecomposition]): [stroke decomposition object]
        fork ([int]): [fork ID]
        branches ([list], optional): [branches to consider]. Defaults to None.
    
    Returns:
        [type]: [description]
    """
    return fork_group_incident_branches(Sd, fork, branches=branches)
#endf

######################################################################
## Splits core

def find_concavity_pair_side_hermite_pairs(fskel, a, b, f=None):
    if f is None:
        f = split_flow_direction(fskel, a, b)
    # hermite pairs for concavities
    hpa = fskel.feature_hermite_pairs(a)
    hpb = fskel.feature_hermite_pairs(b)
    ha = hpa[0]
    if abs(np.dot(f, hpa[1][1])) < abs(np.dot(f, hpa[0][1])):
        ha = hpa[1]
    hb = hpb[0]
    if abs(np.dot(f, hpb[1][1])) < abs(np.dot(f, hpb[0][1])):
        hb = hpb[1]

    return [ha, hb]
#endf


def find_concavity_pair_flow_hermite_pairs(fskel, a, b, f=None):
    if f is None:
        f = split_flow_direction(fskel, a, b)
    # hermite pairs for concavities
    hpa = fskel.feature_hermite_pairs(a)
    hpb = fskel.feature_hermite_pairs(b)
    ha = hpa[0]
    if abs(np.dot(f, hpa[1][1])) > abs(np.dot(f, hpa[0][1])):
        ha = hpa[1]
    hb = hpb[0]
    if abs(np.dot(f, hpb[1][1])) > abs(np.dot(f, hpb[0][1])):
        hb = hpb[1]

    return ha, hb
#endf

def expand_segment(a, b, amt=-1, use_ratio=False):
    d = b - a
    if not use_ratio:
        d = geom.normalize(d)
    return a - d*amt, b + d*amt
#endf
    
def splits_intersect(c1, c2, features, points):
    if c1 == c2:
        return False
    
    a1, b1 = c1
    a2, b2 = c2
    pa1, pb1 = points[features[a1].i], points[features[b1].i]
    pa2, pb2 = points[features[a2].i], points[features[b2].i]
    res, ins = geom.segment_intersection(*expand_segment(pa1, pb1), *expand_segment(pa2, pb2))
    return res
#endf
        
def intersects_other_splits(fskel, a, b, all_splits):
    MA = fskel.MA
    points = MA.graph['points']
    features = MA.graph['features']
    c1 = frozenset([a, b])
    for c2 in all_splits:
        if splits_intersect(c1, c2, features, points):
            return True
    return False
#endf
   
def split_branch_intersections(fskel, branch, a, b, do_endpoint=True):
    ''' Returns intersections (positions, indices) between a branch and a split
        do_endpoint flag also includes the segment going from eventual terminal disk to outline
    '''
    return segment_branch_intersections(fskel, branch, fskel.feature_point(a), fskel.feature_point(b), do_endpoint)
#endf

def get_branch_endpoint(fskel, branch):
    MA = fskel.MA
    vpos = MA.graph['vpos']
    disks = MA.graph['disks']
    return fskel.flat_shape.wrapped_midpoint(*disks[branch[-1]].anchors)
#endf

def segment_branch_intersections(fskel, branch, pa, pb, do_endpoint=False):
    ''' Returns intersections (positions, indices) between a branch and a split
        do_endpoint flag also includes the segment going from eventual terminal disk to outline
    '''
    MA = fskel.MA
    vpos = MA.graph['vpos']
    disks = MA.graph['disks']

    P = list(branch_contour(branch, vpos).T)
    if do_endpoint and MA.degree(branch[-1])==1:
        P.append(fskel.flat_shape.wrapped_midpoint(*disks[branch[-1]].anchors))
    
    segments = []
    segments.append((pa, pb))    
    segments += [(pa, pb) for pa, pb in zip(P, P[1:])]
    
    intersections = ag.segment_intersections(segments)
    ins = [i.pos for i in intersections]
    
    ins_indices = [i.seg[0] if i.seg[0]!=0 else i.seg[1] for i in intersections]
    
    return ins, ins_indices
#endf

def segments_branches_intersections(fskel, MA, segments, branches=[], endpoint=False):
    ''' Returns intersections (positions, indices) between a branch and a split
        do_endpoint flag also includes the segment going from eventual terminal disk to outline
    '''
    vpos = MA.graph['vpos']
    disks = MA.graph['disks']
    
    if not branches:
        branches = graph_branches(MA)
        
    all_segments = [(pa, pb) for pa, pb in segments]
    nsegs = len(segments)
    index_to_branch = {}

    k = nsegs
    for i, branch in enumerate(branches):
        P = list(branch_contour(branch, vpos).T)
        # # endpoint and 
        # for a,b in [(-1,-2), (0,1)]:
        #     if MA.degree(branch[a])==1 and not disks[branch[a]].inf: 
        #         # anchors = fskel.flat_shape.sort_wrapped(*disks[branch[-1]].anchors)
        #         # endp = fskel.flat_shape.wrapped_midpoint(*anchors)
        #         # d = geom.normalize(endp - P[-1])
        #         # P.append(endp - d*fskel.ds)
        #         # brk()
                
        #         endp = P[a] 
        #         d = geom.normalize(endp - P[b])
        #         P[a] = endp - d*fskel.ds
        #         #P.append(fskel.flat_shape.wrapped_midpoint(*disks[branch[-1]].anchors))

        for j, (pa, pb) in enumerate(zip(P, P[1:])):
            all_segments.append((pa, pb))
            index_to_branch[k] = (i,j)
            k += 1

    all_intersections = ag.segment_intersections(all_segments)
    intersections = []
    intersecting_branches_and_indices = []

    for ins in all_intersections:
        if ((ins.seg[0] < nsegs and ins.seg[1] >= nsegs) or
            (ins.seg[1] < nsegs and ins.seg[0] >= nsegs)):
            intersections.append((min(ins.seg[0], ins.seg[1]), ins.pos))
            i, j = index_to_branch[max(ins.seg[0], ins.seg[1])]
            intersecting_branches_and_indices.append((branches[i], j))

    return intersections, intersecting_branches_and_indices
#endf

def shrink_segment(pa, pb, amt):
    d = geom.normalize(pb - pa)
    l = geom.distance(pa, pb)
    # Make sure that the segment is not shorter than the shrinkage amt
    # which can happen for very thin strokes
    if amt*2 >= l:
        amt = l*0.25
    #d = d / l    
    return pa + d*amt, pb - d*amt
#endf

def segments_shape_intersections(segments, shape, shrink_amt=0):
    ''' Returns intersections (positions, indices) between a branch and a split
        do_endpoint flag also includes the segment going from eventual terminal disk to outline
    '''
        
    all_segments = [shrink_segment(pa, pb, shrink_amt) for pa, pb in segments]
    nsegs = len(segments)

    k = nsegs
    for P in shape:
        P = P.T        
        for j, (pa, pb) in enumerate(zip(P, P[1:])):
            all_segments.append((pa, pb))
            k += 1

    all_intersections = ag.segment_intersections(all_segments)
    intersections = []

    for ins in all_intersections:
        if ((ins.seg[0] < nsegs and ins.seg[1] >= nsegs) or
            (ins.seg[1] < nsegs and ins.seg[0] >= nsegs)):
            intersections.append(min(ins.seg[0], ins.seg[1])) 
            
    return intersections
#endf


def shape_without_contact_region(Sd, a, b):
    ''' Returns shape without the contact region defined over (flat) indices a, b
        avoid ambiguous intersections with it'''
    fskel = Sd.fskel
    features = fskel.features
    shape = fskel.shape
    flat = fskel.flat_shape
    
    fa = features[a]
    fb = features[b]
    contact_a = set(flat.wrapped_range(*fa.anchors, extend=2))
    contact_b = set(flat.wrapped_range(*fb.anchors, extend=2))
    
    S = []
    
    def new_contour():
        if not S or S[-1]:
            S.append([])
    #endf

    skipping = False
    
    for i, P in enumerate(shape):
        new_contour()
        skipping = False
        for j, p in enumerate(P.T):
            k = flat.flat_index(i, j)
            if k in contact_a or k in contact_b:
                if not skipping:
                    new_contour()
                skipping = True
            else:
                S[-1].append(p)
                skipping = False
            #endif
        #endfor

        S[-1].append(P[:,0])
    #endfor

    S = [np.array(P).T for P in S if P]
    return S
#endf

def shape_without_contact_regions(Sd, C):
    ''' Returns shape without the contact region defined over (flat) indices a, b
        avoid ambiguous intersections with it'''
    fskel = Sd.fskel
    features = fskel.features
    shape = fskel.shape
    flat = fskel.flat_shape
    
    contact = set()
    for c in C:
        f = features[c]
        contact |= set(flat.wrapped_range(*f.anchors, extend=2))
        
    S = []
    
    def new_contour():
        if not S or S[-1]:
            S.append([])
    #endf

    skipping = False
    
    for i, P in enumerate(shape):
        new_contour()
        skipping = False
        for j, p in enumerate(P.T):
            k = flat.flat_index(i, j)
            if k in contact: #contact_a or k in contact_b:
                if not skipping:
                    new_contour()
                skipping = True
            else:
                S[-1].append(p)
                skipping = False
            #endif
        #endfor

        S[-1].append(P[:,0])
    #endfor

    S = [np.array(P).T for P in S if P]
    return S
#endf

def split_shape_intersections(Sd, a, b, without_contact=True, shape=[]):
    fskel = Sd.fskel
    features = fskel.features
    MA = Sd.MA
    points = MA.graph['points']
    
    fa = features[a]
    fb = features[b]
    
    i, j = fa.i, fb.i
    pa, pb = expand_segment(points[i], points[j], -2) # -10)
    if without_contact and not shape:
        shape = shape_without_contact_region(Sd, a, b)
    else:
        if not shape:
            shape = fskel.shape
        
    #insects = ag.shape_segment_intersections([ag.Polyline(P, True) for P in shape], pa, pb)
    #return [np.array(i.pos) for i in insects]
    ins, ins_indices =  geom.segment_shape_intersections(pa, pb, shape, closed=False, get_indices=True)
    return ins
#endf

def is_split_iternal(Sd, a, b, shape=[]):
    ins = split_shape_intersections(Sd, a, b, without_contact=True, shape=shape)
    if ins:
        return False
    fskel = Sd.fskel
    pa = fskel.feature_point(a)
    pb = fskel.feature_point(b)
    # This is dodgy! but splits can exist that are totally external to the shape
    # One better way here is to intersect the split with the exterior MA
    if not shape and geom.distance(pa, pb) > fskel.ds:
        offset_shape = clip.offset(Sd.shape, -0.5) #fskel.ds)
        for t in np.linspace(0.3, 0.7, 5):
            p = pa + t*(pb - pa)
            if not geom.point_in_shape(p, offset_shape):
                return False
    return True
#endf

def split_length(Sd, a, b):
    fskel = Sd.fskel
    features = fskel.features
    MA = Sd.MA
    points = MA.graph['points']
    
    fa = features[a]
    fb = features[b]
    return geom.distance(fskel.feature_point(a), fskel.feature_point(b))
#endf

def split_branches_intersections(fskel, a, b, branches, get_indices=False):
    ''' intersectionn between a set of branches and a split'''
    
    # Need to take precautions here because looping branches may be counted twice (in each direction of traversal)
    # so just store the direction with intersection index that is smaller (meaning shorter traversal distance)
    branches_and_intersections = {}

    intersecting_branches = []
    intersections = []
    intersection_indices = []

    none = [], []
    if get_indices:
        none = [], [], []

    for br in branches:
        ins, ins_indices = split_branch_intersections(fskel, br, a, b, do_endpoint=False) # to endpoint or not?

        if ins:
            if len(ins) == 2:
                if br[0] == br[-1]:
                    I = np.argsort(ins_indices)
                    ins = [ins[i] for i in I]
                    ins_indices = [ins_indices[i] for i in I]
                    ins_indices[-1] = len(br)-1-ins_indices[-1] # flip
                    intersections += ins
                    intersection_indices += ins_indices
                    intersecting_branches.append(br)
                    intersecting_branches.append(br[::-1])
            elif len(ins) == 1:
                intersections += ins
                intersection_indices += ins_indices
                intersecting_branches.append(br)
            else:
                return none # <- we return none in case that a split intersects a branch more than once
                              #    since this  will be handled as a non-valid case
    if get_indices:
        return intersecting_branches, intersections, intersection_indices

    return intersecting_branches, intersections
#endf


def shape_segments(shape):
    segs = []
    for P in shape:
        for a, b in zip(P.T, P.T[1:]):
            segs.append((a, b))
        segs.append((P[:,-1], P[:,0]))
    return segs 
#endf

def feature_bisector(fskel, c):
    ''' Feature bisector is the normalized sum of the tangents incident to a concavity'''
    t1, t2 = fskel.feature_tangents[c]
    if np.dot(t1, t2) < -0.95:
        # Nasty case when both tangents are almost opposing, 
        # let's assume this happen if the concavity radius is large so use center 
        features = fskel.features
        return geom.normalize(features[c].center - fskel.feature_point(c))
    return geom.normalize(t1 + t2)
#endf


def split_flow_direction(fskel, a, b, forks=[]):
    ''' Get split 'flow' orientation by summing the tangent directions at each concavity
        This should be more reliable than taking the perpendicular direction to the split
        will not work properly for very diagonal splits.
        The orientation is then used choose the branch for the split and the tangent directionns on 
        each side of the concavities
    '''
    forks = list(forks)
    ba= feature_bisector(fskel, a)
    bb = feature_bisector(fskel, b)
    # TODO Need to explicitly handle perfectly opposing bisectors
    # return geom.normalize(fskel.feature_tangents[a][0] + fskel.feature_tangents[a][1] 
    #                     + fskel.feature_tangents[b][0] + fskel.feature_tangents[b][1])
    return geom.normalize(ba + bb)

    # Old version
    #if np.dot(ba, bb) < -np.cos(geom.radians(5)): #$cfg.gestalt_angle_tolerance)): # -np.cos-0.95: # and forks:
        #ba = geom.rotate_vector(ba, geom.radians(1))

        # #brk()
        # forks = set()
        # for c in [a, b]:
    #     forks |= fskel.concavity_forks[c] #split_flow_direction
        # forks = list(forks) 
        # disks = fskel.MA.graph['disks']
        # midp = split_midpoint(fskel, a, b)
        # dists = [oa.weighted_distance(MA, midp, f) for f in forks]
        # #dists = [geom.distance(pa, disks[f].center) for f in forks] + [geom.distance(pb, disks[f].center) for f in forks]
        # #forks = forks + forks
        # f = forks[np.argmin(dists)]
        # return geom.normalize(midp - disks[f].center)

    # if np.dot(ba, bb) < -np.cos(geom.radians(cfg.gestalt_angle_tolerance)): # -np.cos-0.95: # and forks:
    #     #brk()
    #     forks = set()
    #     for c in [a, b]:
    #         forks |= fskel.concavity_forks[c] #split_flow_direction
    #     forks = list(forks) 
    #     disks = fskel.MA.graph['disks']
    #     midp = split_midpoint(fskel, a, b)
    #     dists = [oa.weighted_distance(MA, midp, f) for f in forks]
    #     #dists = [geom.distance(pa, disks[f].center) for f in forks] + [geom.distance(pb, disks[f].center) for f in forks]
    #     #forks = forks + forks
    #     f = forks[np.argmin(dists)]

    #     n = geom.perp(geom.normalize(pa - pb))
    #     incident = fork_incident_branches(fskel, f)
    #     D = [branch_protruding_direction(fskel, branch) for branch in incident]
    #     align = [abs(np.dot(d, n)) for d in D]
    #     return D[np.argmax(align)]
    #     #return geom.normalize(midp - disks[f].center)

    
    return geom.normalize(feature_bisector(fskel, a) + feature_bisector(fskel, b))
#endf
    

def split_midpoint(fskel, a, b):
    features = fskel.features
    points = fskel.MA.graph['points']
    return (points[features[a].i] + points[features[b].i])/2
#endf
    
def are_splits_opposing(fskel, split_i, split_j):
    ''' Returns wether two splits are flowing in opposing directions'''
    di = split_i.flow_dir # split_flow_direction(fskel, *ci)
    dj = split_j.flow_dir #split_flow_direction(fskel, *cj)

    return np.dot(di, dj) < -0.5
#endf
    
def is_split_backwards(fskel, a, b):
    features = fskel.features
    points = fskel.MA.graph['points']
    
    pa = points[features[a].i]
    pb = points[features[b].i]
    
    split_dirs = [geom.normalize(pb - pa), 
                geom.normalize(pa - pb)]
    
    for c, d in zip([a, b], split_dirs):
        t1, t2 = fskel.feature_tangents[c]
        td = -(t1 + t2)
        #draw_tangent(points[features[a].i], -td)
        if np.dot(td, d) < 0.:
            return True
    return False
#endf
  
def split_collinearity(Sd, si, sj):
    fskel = Sd.fskel
    si = list(si)
    sj = list(sj)
    pi1, pi2 = fskel.feature_point(si[0]), fskel.feature_point(si[1])
    pj1, pj2 = fskel.feature_point(sj[0]), fskel.feature_point(sj[1])
    col = abs(np.dot(geom.normalize(pi1 - pi2), geom.normalize(pj1 - pj2)))
    return col
#endf

def are_splits_aligned(Sd, si, sj):
    fskel = Sd.fskel
    si = list(si)
    sj = list(sj)
    col = split_collinearity(Sd, si, sj)
    li = split_length(Sd, *si)
    lj = split_length(Sd, *sj)

    mi = split_midpoint(fskel, *si)
    mj = split_midpoint(fskel, *sj)
    dm = geom.normalize(mj - mi)
    fi = split_flow_direction(fskel, *si)
    fj = split_flow_direction(fskel, *sj)
    col_thresh = 0.8
    if (col > col_thresh and (max(li, lj) / min(li, lj) < 2)):
        return true
    return False
#endf

def branch_length(Sd, branch):
    fskel = Sd.fskel
    vpos = fskel.MA.graph['vpos']
    P = branch_contour(branch, vpos)
    return geom.chord_length(P)
#endf

def power_distance(MA, p, n):
    ''' Power distance (Edelsbrunner) to a disk  (seems that weighted distance works best for our usecase)'''
    disks = MA.graph['disks']
    return geom.distance(p, disks[n].center)**2 - disks[n].r**2
#endf

def weighted_distance(MA, p, n):
    ''' Weighted distance to a disk  (seems that weighted distance works best for our usecase)'''
    disks = MA.graph['disks']
    return geom.distance(p, disks[n].center) - disks[n].r
#endf

def branch_contour_until(MA, branch, pos):
    # UGLY
    vpos = MA.graph['vpos']
    distances = []
    # find closest segment
    for a, b in zip(branch, branch[1:]):
        pa, pb = vpos[a], vpos[b]
        distances.append(geom.point_segment_distance(pos, pa, pb))
    # Add points up to segment
    until = np.argmin(distances)
    P = [vpos[branch[0]]]

    for i, (a,b) in enumerate(zip(branch, branch[1:])):
        pa, pb = vpos[a], vpos[b]
        d = pb - pa
        if i == until:
            
            t = np.dot( pos - pa, d ) / np.dot(d, d)
            if t > 0. and t <= 1:
                P.append(pa + d*t)
            else:
                P.append(pb)
            break
        
    return np.array(P).T

def weighted_geodesic_branch_distance(Sd, branch, pos):
    """ Geodesic distance along branch, weighted by its first disk radius"""
    MA = Sd.MA
    disks = MA.graph['disks']
    vpos = MA.graph['vpos']
    # Note it is important to get the precise intersection point 
    # for ambiguous cases, see for example Regensburg Regular 'R' (right)
    P = branch_contour_until(MA, branch, pos)
    if P.shape[1] < 2:
        return -disks[branch[0]].r

    l = geom.chord_length(P)
    return l - disks[branch[0]].r
#endf

def edge_side(p, a, b):
    """ On which side of segment a,b is point p"""
    d = geom.normalize(p - b)
    n = geom.perp(geom.normalize(b - a))
    return np.sign(np.dot(n, d))
#end

def ligature_and_non_ligature_segments(Sd, branch, C=set(), consider_fork=False, only_fork=False):
    """Ligature and non ligature segments of a branch
    
    Args:
        Sd (StrokeDecomposition): StrokeDecomposition
        branch (list): branch 
        C (set, optional): Subset of concavities to consider. Defaults to set().
        consider_fork (bool, optional): If True consider branch points in fork as ligature. Defaults to True.
    
    Returns:
        (list, list): ligature and non ligature branch segments
    """
    
    return Sd.fskel.ligature_and_non_ligature_segments(branch, C, consider_fork)


def branch_without_ligature(Sd, branch, max_len=100, C=set(), consider_fork=False, safe=True):
    """Branch without ligature region
    
    Args:
        Sd (StrokeDecomposition): StrokeDecomposition
        branch (list): branch 
        C (set, optional): Subset of concavities to consider. Defaults to set().
        max_len (int, optional): Maximum branch length
        consider_fork (bool, optional): If True consider branch points in fork as ligature. Defaults to False.
    
    Returns:
        list: non ligature branch segment
    """
    lig, non_lig = ligature_and_non_ligature_segments(Sd, branch, C, consider_fork)
    if non_lig:
        return non_lig[:max_len]
    else:
        if safe:
            print('branch_without_ligature: found ligature only branch')
            return lig[-max_len:]
    return []
#endf    

def branch_protruding_hermite_point(Sd, branch, C=set(), debug_draw=False):
    ''' Return point and tangent to branch at limit of ligature region'''
    if type(Sd)==fs.FeatureSkeleton:
        fskel = Sd
    else:
        fskel = Sd.fskel
    MA = fskel.MA
    vpos = MA.graph['vpos'] 
    branch_ligature, branch_non_ligature = ligature_and_non_ligature_segments(Sd, branch, C)
    
    if len(branch_non_ligature) < 2:
        #branch_non_ligature  = branch[-2:]
        branch_non_ligature = branch
    P = branch_contour(branch_non_ligature, vpos)
    T = tangent_cover(P, fskel.get_sleeve_tolerance(), False)
    
    if debug_draw:
        #Plig = branch_contour(branch_ligature, vpos)
        #plut.stroke_poly(Plig, 'r', closed=False)
        fs.draw_tangent(P[:,0], T[0], len=130)
        
    return P[:,0], T[0]
#endf

def branch_protruding_direction(Sd, branch, C=set(), debug_draw=False):
    ''' Return protruding direction of a branch'''
    bk = frozenset([fs.branch_key(branch), frozenset(C)])
    fskel = Sd.fskel
    # If no concavities have been specified, assume we consider the ones assigned
    # to the originating fork and cache the protruding direction for later use
    if not C:
        #default_C = True
        if branch[0] in fskel.fork_concavities:
            C = fskel.fork_concavities[branch[0]]
    #else:
    #    default_C = False

    if bk in Sd.protruding_directions and not debug_draw:
        return Sd.protruding_directions[bk]

    d = branch_protruding_hermite_point(Sd, branch, C, debug_draw)[1]
    #if default_C:
    Sd.protruding_directions[bk] = d
    return d
#endf

def compute_split(Sd, intersecting_branches, intersections, intersection_indices, a, b):
    """Create a split if possible
    
    Args:
        Sd (object): StrokeDecomposition
        intersecting_branches (list): branches intersecting the split a,b
        intersections (intersecti): intersection points
        intersection_indices (list): intersection indices
        a (int): feature index
        b (int): feature index
    
    Returns:
        object or None: Split if valid, None otherwise
    """
    MA = Sd.MA
    fskel = Sd.fskel
    
    points = MA.graph['points']
    flexures = MA.graph['flexures']
    flexures = set(flexures.keys())
    features = fskel.features

    flow_dir = split_flow_direction(fskel, a, b)
    split_midp = (points[features[a].i] + points[features[b].i])/2
    
    if cfg.debug_flow:
        plut.draw_line(fskel.feature_point(a),  fskel.feature_point(b), 'c', linestyle=':')
        fs.draw_tangent(split_midp, flow_dir,
                        plut.colors.cyan)
        fs.draw_tangent(fskel.feature_point(a), fskel.feature_bisector(a), 'm')
        fs.draw_tangent(fskel.feature_point(b), fskel.feature_bisector(b), 'm')
        for c in [a,b]:
            for pt in fskel.feature_hermite_pairs(c):
                fs.draw_tangent(*pt, 'c')
                
    if cfg.debug_branch_dir and pair(a, b)==pair(2,11): #<- hack for protruding direction figure generation
        debug_dir = True
    else:
        debug_dir = False


    intersecting_ids = [BID(branch) for branch in intersecting_branches]
    # Bug when same branch is added twice (see Hanzi 30928)
    visited = set()
    I = []
    for i, br in enumerate(intersecting_branches):
        k = fs.branch_key(br)
        if k in visited:
            continue
        I.append(i)
        visited.add(k)
    intersecting_branches = [intersecting_branches[i] for i in I]
    intersecting_ids = set([intersecting_ids[i] for i in I])
    intersections = [intersections[i] for i in I]
    intersection_indices = [intersection_indices[i] for i in I]
    
    # if pair(a,b) == pair(57,55):
    #     brk()
        
    FC = fskel.concavity_forks[a] | fskel.concavity_forks[b]
    FC -= flexures
    
    FB = set()
    branch_forks = []
    for branch in intersecting_branches:
        branch_forks.append(set())
        for n in [branch[0], branch[-1]]:
            if MA.degree(n) > 2 and not n in flexures:
                FB.add(n)
                branch_forks[-1].add(n)
                
    # Common forks for intersecting branches
    FI = FC & FB
    
    if not FI:
        return None
    
    # Find configuration type 
    configuration = 1
    # Test if this is a potentially compound split
    potentially_compound = False
    if len(intersecting_branches)>1:
        common_forks = branch_forks[0]
        for forks, branch in zip(branch_forks[1:],intersecting_branches[1:]):
            common_forks &= forks
        common_forks = common_forks&FI
        if common_forks:
            if len(intersecting_branches) == 3:
                configuration = 3
            else:
                configuration = 2
        else:
            potentially_compound = True 
            configuration = 4

    # Check protruding directions     
    B_phidm = []
    B_dm = []
    B = []
    
    for f in FI:
        incident = fork_incident_branches(Sd, f)
        if configuration == 1:
            incident = [branch for branch in incident if BID(branch) in intersecting_ids]
        elif configuration == 2:
            incident = [branch for branch in incident if BID(branch) not in intersecting_ids]    
        
        if not incident:
            continue

        phidm = []
        considered_branches = []
        dms = []
        for i, branch in enumerate(incident):
            dm = branch_protruding_direction(Sd, branch, set([a,b]), debug_draw=debug_dir and i==0) #,- hack for figure generation
            dms.append(dm)
            considered_branches.append(branch)
            phidm.append(np.dot(flow_dir, dm))
            # If branch is not intersected and it has a fork in FI also consider opposing dir
            # Note that for the case of single branch intersections, 
            # with the branch connecting two forks in FI, this will be called twice
            if (#not BID(branch) in intersecting_ids and
                #not compound and # <-  NB, bidirectional would break with  nested cases such as Regensburg Regular F
                branch[-1] in FC):
                #brk()
                branch = branch[::-1]
                dm = branch_protruding_direction(Sd, branch, set([a,b]))
                dms.append(dm)
                considered_branches.append(branch)
                phidm.append(np.dot(flow_dir, dm))
        ind = np.argmax(phidm)
        B_phidm.append(phidm[ind])
        B_dm.append(dms[ind])
        B.append(considered_branches[ind])
        
    if not B:
        return None

    if cfg.use_gestalt:        
        phi_dm_thresh = 0.
    else:
        phi_dm_thresh = np.cos(geom.radians(45))

    if not potentially_compound:
        ind = np.argmax(B_phidm)
        phidm = B_phidm[ind]
        if phidm > phi_dm_thresh:
            protruding_branch = B[ind]
            protruding = [protruding_branch]
        else:
            return None
    else:
        # Compound split
        # dm = geom.normalize(np.sum(FI_dm, axis=0))
        # phidm = np.dot(flow_dir, dm) # << WHY?
        # if phidm < phi_dm_thresh:
        #     return None

        if np.any(np.array(B_phidm) <= phi_dm_thresh): #phi_dm_thresh):
            return None
        saliency = np.array([branch_saliency(Sd, branch) for branch in B])
        if np.any(saliency > cfg.branch_saliency_thresh):
            return None
        protruding = B
        protruding_branch = protruding[0]

    # sort concavities on sides of flow dir
    C = [None, None]
    for c in [a, b]:
        cp = points[features[c].i]
        # Note left_of is flipped as we are considering Y coordinate pointing down
        if not geom.left_of(cp, split_midp, split_midp + flow_dir): # geompie.is_point_in_adjacent_sector(cp, split_branches[0], 0):
            C[0] = c
        else:
            C[1] = c
    
    if C[0] is None and C[1] is None:
        pass
    if C[0] is None:
        C[0] = a if C[1] == b else b
    if C[1] is None:
        C[1] = a if C[0] == b else b

    a, b = C
    hermite_pair = find_concavity_pair_flow_hermite_pairs(fskel, a, b, flow_dir)
    hermite_pair_split = find_concavity_pair_side_hermite_pairs(fskel, a, b, flow_dir)

    intersection_verts = set()
   
    return Split(branches=protruding,
                  features=C,
                  hermite_pair=hermite_pair,
                  hermite_pair_split=hermite_pair_split,
                  flow_dir=flow_dir,
                  protruding=protruding[0],
                  fork=protruding[0][0],
                  a=features[a].i, b=features[a].i,
                  num_intersecting_branches=len(intersecting_branches),
                  C=C,
                  intersection_verts=intersection_verts,
                  gestalt=split_gestalt(Sd, a,b))
#endf

def discard_intersecting_splits(Sd, Z):
    """Discard from graph Z intersecting splits
    
    Args:
        Sd (object): StrokeDecomposition
        Z (nx.Graph): Split graph
    """
    fskel = Sd.fskel
    
    features = fskel.features
    points = fskel.MA.graph['points']
    
    discarded = set()
    
    splits_a = [pair(*s) for s in Z.edges()]
    splits_b = [pair(*s) for s in splits_a]
    
    for sa in splits_a: #Z.edges():
        for sb in splits_b:
            if sa == sb:
                continue
            if splits_intersect(sa, sb, features, points):
                if split_score(Sd, Sd.splits[sa]) < split_score(Sd, Sd.splits[sb]):
                    discarded.add(sa)
                else:
                    discarded.add(sb)
                #endif
            #endif
        #endfor
    #endfor

    for a, b in discarded:
        remove_edge_safe(Z, a, b)
#endf
    
def split_stats(Sd, split, mult=1):
    """Statistics and score for a split, based on:
        - association (limbs)
        - minima saliency: saliency proportional to curvature of concavities (minima rule)
        - shortcut saliency: saliency inversely proportional to cut length (short cut rule)

    Args:
        Sd ([StrokeDecomposition]): [stroke decomposition object]
        split ([Split]): [split]
    
    Returns: [dict]: [score factors and score]

    """
    fskel = Sd.fskel
    MA = Sd.MA
    disks = MA.graph['disks']
    features = Sd.fskel.features
    a, b = split.features
    hermite_pair = split.hermite_pair_split
    features = fskel.features
    
    d = geom.distance(fskel.feature_point(a), fskel.feature_point(b)) 
    d = min(disks[split.fork].r*2, d)
    d = Sd.max_radius*2
    
    association = ernst_association(*hermite_pair[0], *hermite_pair[1], d, flip_first=True)
    
    minima_saliency = (features[a].saliency + features[b].saliency)/2 
    
    if len(split.branches) > 1:
        beta = 0. # compound split, consider maximally unnsalient - TODO not sure if this is actually necessary
    else:
        beta = branch_saliency(Sd, split.protruding)
        
    l = split_length(Sd, a, b)
    shortcut_saliency = cfg.shortcut_weight*np.exp(-l/(Sd.mean_radius)) # / (2*Sd.max_radius**2)) #Sd.av_split_length**2))
    score_no_minima = association + shortcut_saliency + beta 
    score = minima_saliency + score_no_minima
    stickout = 1.
    
    return {'association':association,
            'minima_saliency':minima_saliency,
            'shortcut_saliency':shortcut_saliency,
            'branch_saliency':beta,
            'stickout':stickout,
            'score':score,
            'score_no_minima':(association+shortcut_saliency)}
#endf
    
def split_score(Sd, split):
    return split_stats(Sd, split)['score']
#endf

def keep_best_branch_splits(Sd, Z, splits):
    branch_splits = defaultdict(set)
    for a, b in Z.edges():
        key = pair(a,b)
        split = splits[key]
        for branch in split.branches:
            branch_splits[fs.branch_key(branch)].add(key)
        #endfor
    #endfor
    
    discarded = set()
    
    for branch, split_keys in branch_splits.items():
        if len(split_keys) == 1:
            continue
        #brk()
        split_keys = sorted(list([key for key in split_keys if key not in discarded]), key=lambda key: -split_score(Sd, splits[key]))
        for key in split_keys[1:]:
            discarded.add(key)
        #endfor
    #endfor
    
    for a, b in discarded:
        remove_edge_safe(Z, a, b)
    #endfor
#endf

# LOCAL CONDITIONS 
def proximity(Sd, a, b):
    fskel = Sd.fskel
    forks_a = fskel.concavity_forks[a] # | fskel.concavity_forks[b
    forks_b = fskel.concavity_forks[b]
    disks = Sd.MA.graph['disks']
    if forks_a & forks_b:
        return True
    for fa in forks_a:
        for fb in forks_b:
            if geom.distance(disks[fa].center, disks[fb].center) < fskel.max_radius*cfg.max_radius_multiplier:
                return 1
            # if geom.distance(disks[fa].center, disks[fb].center) < disks[fa].r + disks[fb].r: # geom.distance(Sd. Sd.fork_group_indices[fa] == Sd.fork_group_indices[fb]:
            #     return 1
            # if Sd.forkG.has_edge(fa, fb):
            #     return 1
    return 0
#endf

# LOCAL CONVEXITY
def sidedness(p, q, b1, b2):
    d = geom.normalize(p-q)
    theta = np.arctan2(d[1], d[0])
    b1 = np.arctan2(b1[1], b1[0])
    b2 = np.arctan2(b2[1], b2[0])
    return np.sin(b1 - theta)*np.sin(b2 - theta)
#endf

def split_gestalt(Sd, a, b):
    fskel = Sd.fskel

    p1 = fskel.feature_point(a)
    p2 = fskel.feature_point(b)
    b1 = feature_bisector(fskel, a)
    b2 = feature_bisector(fskel, b)
    mid = split_midpoint(fskel, a, b)

    # This method works but could be refined, there are rare (need to list concrete examples)
    # in which the bisectors point 'inwards' towards the split, which still results in a positive value
    # Maybe a better solution is along the lines of calculating a Von-Mises like distribution
    # centered at 45degrees with the split...
    # Note that not checking all the contact region, but only the extrema, will cause desired splits to be discarded,
    # as an example see Adobe Hebrew Bold 'מ'
    P = fskel.features[a].contact.T #contact_segments[a].T
    Q = fskel.features[b].contact.T #contact_segments[b].T

    scores = []
    for p in P:
        for q in Q:
            scores.append(sidedness(p, q, b1, b2))
    x = np.max(scores)
    return x
#endf

def local_convexity(Sd, a, b):
    # Simple variant, does not work well
    fskel = Sd.fskel
    
    TA = fskel.feature_tangents[a]
    TB = fskel.feature_tangents[b]
    pa = fskel.feature_point(a)
    pb = fskel.feature_point(b)
    d = geom.normalize(pb - pa)
    n = geom.perp(d)
    #brk()
    c = [[np.dot(n, ta)*np.dot(n, tb) for tb in TB] for ta in TA]
    return np.max(c)
#endf

def separation(Sd, split):
    ''' Deprecated'''
    assert(False)
    fskel = Sd.fskel
    disks = Sd.MA.graph['disks']
    a, b = split.C
    pa, pb = fskel.feature_point(a), fskel.feature_point(b)
    flow_dir = split_flow_direction(fskel, a, b)
    mid = split_midpoint(fskel, a, b)
    fork = split.fork
    C = fork_concavities(Sd, fork)
    C = C - set([a,b])
    if not C or len(C) > 1:
        return True
    for c in C:
        #brk()
        bs = fskel.feature_bisector(c)
        if np.dot(-bs, flow_dir) < 0.5:
            continue
        p = fskel.feature_point(c)
        pp = geom.project(p, pa, pb)
        if geom.distance(pp, mid) > disks[fork].r * 0.6:
            continue
        if geom.distance(pp, p) > disks[fork].r * 0.6:
             continue
        
        #d = geom.distance(p, mid)
        #if (d > geom.distance(fskel.feature_point(a), mid) or 
        #    d > geom.distance(fskel.feature_point(b), mid)):
        #    continue
        if (fskel.feature_saliency(c) >= fskel.feature_saliency(a) and
            fskel.feature_saliency(c) >= fskel.feature_saliency(b)):
            return False
    #endfor
    return True
#endf
            
def create_split_and_concavity_graph(Sd, forks, callback=None):
    fskel = Sd.fskel
    MA = Sd.MA
    features = MA.graph['features']
    ds = fskel.ds

    C = [fi for fi, f in enumerate(features) if f.sign < 0]
    C_small = C 

    Z = nx.Graph()
    splits = {}
    Z.graph['splits'] = splits
    Z.graph['paired'] = set()
    Z.graph['connections'] = {}

    if not C_small:
        print('No concavities!')
        return Z

    Z.add_nodes_from(C_small)
    combs = list(combinations(C_small, 2))
        
    for a, b in combs:
        Z.add_edge(a, b)
        
    if callback is not None:
        callback(Sd, Z.edges(), 'all')
        
    discarded_edges = set()
    ns = len(Z.edges())

    # This one removes contact regions from shape. Does not seem to be sufficiently robust
    #preprocess_shape_fn = shape_without_contact_regions
    # passes same shape, with this it is necessary to shrink segments to avoid false intersections
    # This is problematic:
    # Heavy-Heap-Regular M. With higher threshold keeps a T-j
    preprocess_shape_fn = lambda Sd, C: clip.offset(Sd.shape, ds*0.5) 
    
    #plut.stroke_shape(preprocess_shape_fn(Sd, None), 'k')
    
    if cfg.fast_intersections:
        split_inside_intersections = defaultdict(list)
        split_outside_intersections = defaultdict(list)
        split_intersecting_branches = defaultdict(list)
    
        split_segments = [shrink_segment(fskel.feature_point(a), fskel.feature_point(b), ds*0.5) for a, b in Z.edges()]
        
        outside = set()
        # Intersections with exterior MA. discards exterior branches
        print('Computing exterior MA and outline intersections')
        ##brk()
        #segments_branches_intersections(fskel, MA.graph['exterior_MA'], [shrink_segment(fskel.feature_point(17), fskel.feature_point(0), ds*0.5)])
        
        intersections_out, _ = segments_branches_intersections(fskel, fskel.exterior_MA, split_segments)
        for (i, pos) in intersections_out:
            a, b = combs[i]
            outside.add(pair(a,b))
        
        zz = pair(6,10)
        #brk()
        
        intersections_outline = segments_shape_intersections(split_segments, preprocess_shape_fn(Sd, C_small), 0)
        for i in intersections_outline:
            a, b = combs[i]
            outside.add(pair(a,b))
            
        # Intersections with interior MA. special care needs to be taken for loops
        branches = Sd.branches
        key_to_branch = {fs.branch_key(branch):branch for branch in branches}
        #brk()
        
        print('Computing interior MA intersections')
        #brk()
        intersections_in, intersecting_branches_and_indices = segments_branches_intersections(fskel, MA, split_segments, branches=Sd.branches)
        inside = set()
        for (i, pos), (branch, k) in zip(intersections_in, intersecting_branches_and_indices):
            a, b = combs[i]
            if pair(a,b) in outside: #split_outside_intersections:
                continue
            split_inside_intersections[pair(a,b)].append((pos, k))
            split_intersecting_branches[pair(a,b)].append(branch)
            inside.add(pair(a,b))

        Sd.split_branch_intersections = {}
    
        # if not pair(1,15) in split_inside_intersections:
        #brk()
        # Check for loops
        for skey in split_inside_intersections.keys():
            intersections = split_inside_intersections[skey]
            branches = split_intersecting_branches[skey]
            assert(len(intersections)==len(branches))
            branch_keys = [fs.branch_key(branch) for branch in branches]
    
            intersection_data = {}
    
            if len(branch_keys) == 1:
                branch = key_to_branch[branch_keys[0]]
                # Two intersections (possible loop case)
                if len(intersections) == 2 and branch[0] == branch[-1]:
                    intersections = sorted(intersections, key=lambda pos_k: pos_k[1])
                    ins_indices = [pos_k[1] for pos_k in intersections]
                    positions = [pos_k[0] for pos_k in intersections]
                    ins_indices[-1] = len(branch)-1-ins_indices[-1] # flip second
                    branches[-1] = branches[-1][::-1]
                    intersection_data['positions'] = positions
                    intersection_data['indices'] = ins_indices
                    intersection_data['branches'] = branches
                elif len(intersections) == 1: # Single interssection
                    intersection_data['positions'] = [pos_k[0] for pos_k in intersections]
                    intersection_data['indices'] = [pos_k[1] for pos_k in intersections]
                    intersection_data['branches'] = branches
                else: # Invalid
                    continue
            elif len(branch_keys) == len(intersections): # Multiple intersections, may be valid
                intersection_data['positions'] = [pos_k[0] for pos_k in intersections]
                intersection_data['indices'] = [pos_k[1] for pos_k in intersections]
                intersection_data['branches'] = branches
            else:
                continue
            #endif
    
            Sd.split_branch_intersections[skey] = intersection_data
        #endfor
    #endif fast intersections
    not_internal = set()
    
    geometrically_valid_splits = set()
    perceptually_valid_splits = set()
    valid_splits = set()

    for c, (a,b) in enumerate(Z.edges()):
        
        utils.print_same_line('Processing split %d of %d'%(c, ns))
        
        key = pair(a,b)

        if cfg.fast_intersections:
            if not key in Sd.split_branch_intersections:
                not_internal.add((a,b))
                discarded_edges.add(key)
                continue
            
            intersection_data = Sd.split_branch_intersections[key]
            intersection_positions = intersection_data['positions']
            intersection_indices = intersection_data['indices']
            intersecting_branches = intersection_data['branches']
        else:
            if not is_split_iternal(Sd, a, b): # ins: #split_shape_intersections(fskel, a, b):
                discarded_edges.add((a,b))
                continue
                
            #brk()
            intersecting_branches, intersection_positions, intersection_indices = split_branches_intersections(fskel, a, b, Sd.branches, get_indices=True)
            if not intersecting_branches: # or len(intersecting_branches) > 2:
                discarded_edges.add((a,b))
                #brk()
                continue
        #endif
        
        geometrically_valid_splits.add((a,b))
            
        # Trying to deprecate split gestalt
        if cfg.use_gestalt:
            if not split_gestalt(Sd, a, b) > -(np.sin( geom.radians(cfg.gestalt_angle_tolerance) ))**2:
            #cc = local_convexity(Sd, a, b)
            #if cc < 0:
                #pdb.set_trace()
                discarded_edges.add((a,b))
                continue

        # make sure that split connects two compatible concavities
        # 1 - overlapping forks. 2 - connected by branch (this will be discarded, but available later for inferred edge splits)
        if not proximity(Sd, a, b):
            discarded_edges.add((a,b))
            continue

        perceptually_valid_splits.add((a,b))

        # Compute the split, more rules applied here should merge all into one func.
        split = compute_split(Sd, intersecting_branches, intersection_positions, intersection_indices, a, b)
        if split is None:
            discarded_edges.add((a,b))
            continue
        
        valid_splits.add((a,b))
        # Check if split is well separated from adjacennt forks, assumes fork has been assigned
        #brk()
        # if not separation(Sd, split):
        #     discarded_edges.add((a,b))
        #     continue
        splits[pair(a,b)] = split
    #endfor Z.edges
        
    #brk()
    Sd.splits = splits
    # discard 'mutex pairs'
    for a, b in discarded_edges:
        remove_edge_safe(Z, a, b)
        
    if callback is not None:
        callback(Sd, geometrically_valid_splits, 'geometrically_valid')
        callback(Sd, perceptually_valid_splits, 'perceptually_valid')
        callback(Sd, valid_splits, 'valid')
    
    #brk()
    keep_best_branch_splits(Sd, Z, splits)
    discard_intersecting_splits(Sd, Z)
    
    if callback is not None:
        callback(Sd, Z.edges(), 'candidate')

    return Z
#endf
    
######################################################################
## Junction parsing core
    
def label_T_junction(Sd, split):
    a, b = split.features
    forks = [branch[0] for branch in split.branches]
    #pdb.set_trace()
    glue = set([split.fork])
    
    if len(forks) > 1:
        branches = fork_group_incident_branches(Sd, forks, skip_glue=False)
        protruding_ids = set([BID(branch) for branch in split.branches])        
        host_branches = [branch for branch in branches if not BID(branch) in protruding_ids]
        disqualified = split.branches[1:]
        combs = combinations(forks, 2)
        for fa, fb in combs:
            path = nx.shortest_path(Sd.MA, fa, fb)
            for n in path:
                glue = glue | set(path)
    else:
        branches = fork_group_incident_branches(Sd, forks)
        protruding_ids = set([fs.branch_key(branch) for branch in split.branches])        
        host_branches = [branch for branch in branches if not fs.branch_key(branch) in protruding_ids]
        disqualified = []
        
    #pdb.set_trace()
    Sd.grouper.group(split.branches) #[0]])
    Sd.grouper.group(host_branches)
    
    #plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), plut.colors.cyan, linewidth=1.5, linestyle=':')
    return Junction(forks=[split.fork],
                    kind='T', 
                    glue_nodes=glue, #set([split.fork]), 
                    branch=split.branches[0],
                    C=set([a, b]), 
                    data={'branches':split.branches,
                          'host_branches':host_branches,
                          'protruding_branch':split.branches[0],
                          'disqualified':disqualified})
#endf
    
def branch_without_fork(Sd, branch, max_len=10):
    fork = branch[0]
    disks = Sd.MA.graph['disks']
    B = []
    max_len = min(len(branch), max_len)
    for n in branch[:max_len]:
        if geom.distance(disks[n].center, disks[fork].center) > disks[fork].r:
            B.append(n)
    if len(B) < 2:
        return branch
    return B
#endf

def label_elbow_or_flexure(Sd, fork, c, root_must_be, CF, CB):
    fskel = Sd.fskel
    features = fskel.features
    disks = Sd.MA.graph['disks']
    
    pie = fs.ForkPie(fskel, fork, branches=Sd.branches_for_incidence)

    # Identify no salient branches
    non_salient = []

    root_branch = None
    other_branches = []

    for branch in pie.incident_branches:
        if pie.is_point_in_opposite_sector(fskel.feature_point(c), branch):
            root_branch  = branch
        else:
            other_branches.append(branch)
    
    if Sd.grouper.is_grouped(root_branch):
        return None
    
    #ang = max(fskel.feature_tangent_angle(c),geom.radians(20)) #min(fskel.feature_tangent_angle(c), np.pi/2)
    #thresh = cfg.branch_saliency_thresh #branch_saliency_threshold_for_angle(ang) #1. / abs(np.sin(max(ang/2, 60))) + 0.5
    #vinv_in = np.sqrt(2)*np.sin(ang/2) #min(ang, np.pi/2)/2)
    vinv_in = compute_inv_speed_factor(fskel, c)
    
    if is_branch_stable(Sd, root_branch, cfg.branch_saliency_thresh, vinv_in=vinv_in): 
        return None
    
    
    # Test concavity alignment
    #brk()
    if True: #CF < CB:
        if fskel.concavity_influence(c, disks[root_branch[-1]].center) < fskel.influence_func(np.cos(geom.radians(60))):
            return None

    Sd.grouper.group([root_branch] + other_branches)
    
    kind = 'elbow'
    if oa.is_ext_only_branch(Sd.MA, root_branch):
        kind = 'flexure'
    jun = Junction(forks=[fork],
                    kind=kind, 
                    glue_nodes=set([fork]), 
                    branch=root_branch, 
                    C=set([c]),
                    data={'other_branches':other_branches,
                    'branches':[root_branch],
                    'disqualified':[root_branch]})
    # if kind=='elbow':
    #     draw_elbow(Sd, jun)
    # else:
    #     draw_flexure(Sd, jun)
    return jun
#endf

def debug_branch_saliency(Sd, branch, vinv=1, segmentation=False):
    plt.cla()
    plut.figure(6,6)
    
    plut.stroke_shape(Sd.shape, 'k')
    oa.draw_skeleton(Sd.MA)
    vpos = Sd.MA.graph['vpos']
            
    P = branch_contour(branch, vpos)
    plut.stroke_poly(P, 'r', closed=False, linewidth=2.)
    
    if segmentation:
        beta, s, _ = branch_saliency_segmentation(Sd, branch, debug_draw=True, get_stickout=True, vinv_in=vinv)
    else:
        beta, s = branch_saliency(Sd, branch, debug_draw=True, get_stickout=True)
    
    plt.title('$\\beta=%.3f, s=%.3f$'%(beta, s))
    plut.show()
    
def compute_inv_speed_factor(fskel, c):
    ang = min(max(fskel.feature_tangent_angle(c),geom.radians(20)), geom.radians(90)) #min(fskel.feature_tangent_angle(c), np.pi/2)
    thresh = cfg.branch_saliency_thresh #branch_saliency_threshold_for_angle(ang) #1. / abs(np.sin(max(ang/2, 60))) + 0.5
    vinv_in = np.sqrt(2)*np.sin(ang/2) #min(ang, np.pi/2)/2)
    return vinv_in

def label_Y_junction(Sd, fork, c, C, beta3):
    fskel = Sd.fskel
    disks = Sd.MA.graph['disks']

    pc = fskel.feature_point(c)
    
    pie = fs.ForkPie(fskel, fork, branches=Sd.branches_for_incidence)
    root_branch = None
    other_branches = []
    
    for branch in pie.incident_branches:
        if pie.is_point_in_opposite_sector(pc, branch):
            root_branch  = branch
        else:
            other_branches.append(branch)

    if root_branch  is None:
        #pdb.set_trace()
        return None
    
    if len(other_branches) != 2:
        #pdb.set_trace()
        return None

    #root_s = branch_saliency(fskel, root_branch)
    #root_s = branch_saliency_segmentation(Sd, root_branch)
    vinv_in = compute_inv_speed_factor(fskel, c)
    
    cp = fskel.feature_point(c)
    ct = fskel.feature_tangents[c]
    #brk()
    saliency_out = {}
    if not is_branch_stable(Sd, root_branch, cfg.branch_saliency_thresh, vinv_in=vinv_in, saliency_out=saliency_out): #cfg.branch_saliency_thresh):
        return None
    #brk()
    #if beta3 / saliency_out['beta'] < 0.6: # 34569 hanzi . Needs to ba a blunt tip
    #    return None
    plt.text(*disks[root_branch[0]].center, "Y", fontsize=7)
    return Junction(forks=[fork], 
                    kind='Y', 
                    glue_nodes=set([fork]), 
                    branch=root_branch, 
                    C=set([c]), 
                    data={'root':root_branch, 
                          'branches':[root_branch],
                          'other_branches':other_branches,
                          'subtype':None})
#endf


def interpret_Y_junctions(Sd):
    MA = Sd.MA
    disks = Sd.MA.graph['disks']
    vpos = Sd.MA.graph['vpos']
    
    Ys = [j for j in Sd.junctions if j.kind=='Y']

    for jun in Ys:
        root_branch = jun.branch
        other_branches = jun.data['other_branches']
        c, = jun.C
        
        tip = root_branch[-1]
        # check if root terminates into a T junction
        has_T = False
        is_elbow_or_null = False
        tip_junction = None
        is_blunt = False
        is_terminal = False
        for j in Sd.junctions:
            if j.kind=='T' and (fs.branch_key(j.branch) == fs.branch_key(root_branch[::-1])): #(j.branch[1] in root_branch):
                has_T = True
                break
            if tip in j.forks:
                if j.kind=='elbow' or j.kind=='null':
                    is_elbow_or_null = True
                    break
                if j.kind=='blunt':
                    is_blunt = True
        if MA.degree(tip)==1:
            is_terminal = True
            
                
        #brk()
        other_radii = [np.mean([disks[n].r for n in branch_without_ligature(Sd, branch, 2, C=[c])])  for branch in other_branches]
        root_radius = np.mean([disks[n].r for n in branch_without_ligature(Sd, root_branch, 2, C=fork_concavities(Sd, root_branch[0]))])
        connected, protruding = label_host_and_protruding_branches(Sd, c, root_branch, other_branches, root_radius, other_radii)


        connected_branch = other_branches[connected]
        protruding_branch = other_branches[protruding]
        # branch radii
        connected_radius = other_radii[connected] #np.mean([disks[n].r for n in branch_without_ligature(Sd, connected_branch, 2, C=[c])])
        protruding_radius = other_radii[protruding] #np.mean([disks[n].r for n in branch_without_ligature(Sd, protruding_branch, 2, C=[c])])
        root_radius = np.mean([disks[n].r for n in branch_without_ligature(Sd, root_branch, 2, C=[c])])

        Proot = branch_contour(root_branch, vpos);
        # branches incident to the root if any 
        opposite_length = 1.
        if Sd.MA.degree(root_branch[-1]) > 2:
            tip_incident  = [br for br in fork_incident_branches(Sd, root_branch[-1])
                                 if BID(br) != BID(root_branch)]
            opposite_length = np.max([geom.chord_length(branch_contour(br, vpos)) for br in tip_incident])
            
        root_length = max(0, geom.chord_length(Proot)-disks[root_branch[0]].r-disks[root_branch[-1]].r)
        root_length_ratio = root_length / opposite_length #disks[root_branch[0]].r
        
        #plt.text(*disks[fork].center, "Y")
        if ((has_T or is_blunt or is_terminal)
            and max(protruding_radius, connected_radius) / min(protruding_radius, connected_radius) < 1.3
            and root_length_ratio < 1.5): #root_length_ratio > 3.):    # False T junction
            Sd.grouper.multitrace(root_branch)
            Sd.grouper.group([root_branch, connected_branch])
            Sd.grouper.group([root_branch, protruding_branch])
            jun.data['subtype'] = 'multi'
        else:
            Sd.grouper.group([root_branch, connected_branch])
            Sd.grouper.group([protruding_branch])
            jun.data['subtype'] = 'T'
            jun.data['host_branches'] = [root_branch, connected_branch]
            jun.data['protruding_branch'] = protruding_branch

        #endif
        
        # if (is_elbow_or_null #has_T
        #     or max(protruding_radius, connected_radius) / min(protruding_radius, connected_radius) > 1.3
        #     or root_length_ratio > 1.5): #root_length_ratio > 3.):    # False T junction
        #     Sd.grouper.group([root_branch, connected_branch])
        #     Sd.grouper.group([protruding_branch])
        #     jun.data['subtype'] = 'T'
        #     jun.data['host_branches'] = [root_branch, connected_branch]
        #     jun.data['protruding_branch'] = protruding_branch
        # else:
        #     Sd.grouper.multitrace(root_branch)
        #     Sd.grouper.group([root_branch, connected_branch])
        #     Sd.grouper.group([root_branch, protruding_branch])
        #     jun.data['subtype'] = 'multi'
        # #endif
    #endfor Ys
#endf

def blunt_tipness(saliency):
    #inv_saliency = 1. / np.array(saliency)     #np.exp(-np.array(saliency))  #
    inv_saliency = 1. - np.array(saliency)
    spb = stick_plate_ball(inv_saliency) #np.exp(-np.array(saliency)))
    stick, plate, ball = stick_plate_ball_vals(inv_saliency) #np.exp(-np.array(saliency)))
    return plate / (stick + 1e-10)
#endf

def fork_branches_and_saliency(Sd, fork, pie=None, force_segmentation=False):
    # Find non salient branches
    unsalient = []
    saliency = []

    if pie is None:
        incident = fork_incident_branches(Sd, fork)
    else:
        incident = pie.sector_opposite_branches

    def is_t_type(jun):
        return jun.kind == 'T' or (jun.kind=='Y' and jun.data['subtype']=='T')
    
    #brk()
    branches = []
    for branch in incident:
        #pdb.set_trace()
        s, is_T = branch_saliency_segmentation(Sd, branch, force_segmentation=force_segmentation) #fs.branch_saliency(Sd.MA, branch)
        
        tip_junctions = Sd.junction_types_for_fork(branch[-1])
        #if set(['T','Y','crossing','flexure','elbow'])&tip_junctions: 
        salient_junctions = ['crossing','flexure','elbow', 'Y']
        if not is_T:
            salient_junctions.append('T')
            
        #if set(salient_junctions)&tip_junctions: 
        #    s = max(1, s) # only allow for nested blunt tips
        #s = min(10,s) # clamp saliency
        saliency.append(s)
        branches.append(branch)
    
    # # Check case of blunnt tips cutting out a branch and making it unsalient
    # # As examples see Sanvito Pro Light 'E' or Balloon Extra Bold 'R'
    # unsalient = [branch for i, branch in enumerate(branches) if saliency[i] < cfg.blunt_saliency_thresh]
    # if len(unsalient) == 3:
    #     # workaround. 3 unsalient branches may happen near a short square protrusion ending in a t-junction
    #     # see for example Japanese 3017 'A'
    #     # which will wrongly be detected as a NULL junction
    #     # so recompute saliency without connsiderinng T
    #     saliency = []
    #     for branch in incident:
    #         s = branch_saliency(Sd, branch) #fs.branch_saliency(Sd.MA, branch)
    #         saliency.append(s)
    return incident, saliency

# def branch_histogram(Sd, fork):
#     branches, saliency = fork_branches_and_saliency(Sd, fork)
#     spb = stick_plate_ball(saliency) 
#     stick, plate, ball = stick_plate_ball_vals(saliency) 
#     return stick, plate, ball


def label_morphological_junction(Sd, fork, c, CT, CY, pie, histogram_terms): 
    MA = Sd.MA
    
    incident, saliency = fork_branches_and_saliency(Sd, fork, pie=pie)

    CB, CF, ball = histogram_shape_factors(saliency)

    I = np.argsort(saliency)
    max_saliency = np.max([saliency[i] for i in I[:2]])

    #if c is not None and (CB / (CF+1e-10))<5 and not fork in Sd.morphological_tips: 
    if c is not None and (CT / (CY+1e-10)) <= cfg.T_junction_thresh and CF > 0 and not fork in Sd.morphological_tips: 
        #brk()
        jun = label_elbow_or_flexure(Sd, fork, c, root_must_be=incident[I[0]], CF=CF, CB=CB)
        if jun is not None:
            return jun
    
    fork_branches_and_saliency(Sd, fork)

    # Blunt tip
    if (CB/(CF + 1e-10) >= cfg.blunt_tip_thresh and 
        #not fork in flexures and 
        not Sd.grouper.is_grouped(incident[I[0]]) and
        not Sd.grouper.is_grouped(incident[I[1]])): 
        jun = Junction(forks=[fork],
                       kind='blunt',
                       glue_nodes=[fork],
                       branch=incident[I[-1]],
                       C=set(),
                       data={'branches':[incident[i] for i in I[:2]],
                              'disqualified':[incident[i] for i in I[:2]],
                              'max_saliency':max_saliency}) #len(unsalient)]]})
        #draw_blunt_tip(Sd, jun)
    else: 
        # This is either a flexure or a NULL junction
        other = I[1:]
        I = I[:1]
            
        disqualified = incident[I[0]]
        tip_features = MA.graph['tip_features']
         
        # Just discard least salient branch. 
        # However, never discard a connection branch, 
        # which may happen due to imprecisions in intersection testing when creating splits
        for i, branch in enumerate(incident):
            if not(set(branch) - Sd.crossing_glue):
                saliency[i] = 100.
                
        I = np.argsort(saliency)
        
        jun = Junction(forks=[fork],
                        kind='null',
                        glue_nodes=[fork],
                        branch=incident[I[0]],
                        C=set(),
                        data={'other_branches':[incident[i] for i in other],
                                'disqualified':[incident[I[0]]],
                                'max_saliency':max_saliency})
        #draw_null_junction(Sd, jun)

    Sd.grouper.group(incident)    
    return jun
#endf
    
def splits_association(Sd, Z, forkG, si, sj, offset_shape):
    """Computes association (good continuation) between a split pair
       using an association field 

    Args:
        Sd ([StrokeDecomposition]): [stroke decomposition object]
        Z ([Networkx graph]): [split graph]
        forkG ([list]): [fork group]
        si ([frozenset]): [split id, concavity pair]
        sj ([frozenset]): [split id, concavity pair]
    
    Returns:
        [float]: [association between splits]
    """
    fskel = Sd.fskel
    features = fskel.features
    splits = Z.graph['splits']
    MA = Sd.MA
    points = MA.graph['points']
    disks = MA.graph['disks']
    split_i = splits[si]
    split_j = splits[sj]

    not_associated = (0., 0.) # 0.
    
    if splits_intersect(si, sj, features, points):
        return not_associated

    if split_i.fork == split_j.fork:
        return not_associated

    # No splits with same protruding branch
    #if BID(splits[si].protruding) == BID(splits[sj].protruding):
    if fs.branch_key(splits[si].protruding) == fs.branch_key(splits[sj].protruding):
        return not_associated
    # due to ordering during split construction this is the configuration
    # a----i----b
    # |         |
    # b----j----a
    # splits, si, sj
    ai, bi = splits[si].C
    aj, bj = splits[sj].C
    # Edges, ssl, ssr (|)
    ssl = (ai, bj)
    ssr = (bi, aj)
    
    if not is_split_iternal(Sd, *ssl, shape=offset_shape):
        return not_associated
    if not is_split_iternal(Sd, *ssr, shape=offset_shape):
        return not_associated
          
    pair_l = find_concavity_pair_side_hermite_pairs(fskel, *ssl)
    pair_r = find_concavity_pair_side_hermite_pairs(fskel, *ssr)
    
    if not are_splits_opposing(fskel, split_i, split_j):
        return not_associated

    # No common concavity
    if si.intersection(sj):
        return not_associated
    
    # occluded edge alignment (vectors from j to i)
    dl = geom.normalize(pair_l[0][0] - pair_l[1][0])
    dr = geom.normalize(pair_r[0][0] - pair_r[1][0])

    if (abs(geom.angle_between(dl, dr)) > geom.radians(cfg.max_crossing_angle)):
        return not_associated
    
    sigma_d = (geom.distance(pair_l[1][0], pair_l[0][0]) + geom.distance(pair_r[1][0], pair_r[0][0]))/2
    sigma_d = max(sigma_d, max(disks[split_i.fork ].r, disks[split_j.fork].r)*2)
    
    sigma_d = Sd.max_radius*2 #av_split_length
    
    w_l = ernst_association(*pair_l[0], *pair_l[1], sigma_d, flip_first=True)
    w_r = ernst_association(*pair_r[0], *pair_r[1], sigma_d, flip_first=True)
        
    midp_i = (pair_l[0][0] + pair_r[0][0])/2
    midp_j = (pair_l[1][0] + pair_r[1][0])/2
    f_i = split_i.flow_dir
    f_j = split_j.flow_dir
    
    alpha = (w_l * w_r)
    
    # Special case, non salient tips
    if False: #alpha<cfg.crossing_association:
        # a----i----b
        # |         |
        # b----j----a
        # pair_l : (a,b)
        # pair_r : (b,a)
        sali = branch_saliency(Sd, split_i.protruding)
        salj = branch_saliency(Sd, split_j.protruding)
        unsalient = False
        if sali < cfg.branch_saliency_thresh:
            #pair_l[0] = (pair_l[0][0], dl)
            #pair_r[0] = (pair_r[0][0], dr)
            pair_l[0] = (pair_l[0][0], split_i.flow_dir)
            pair_r[0] = (pair_r[0][0], split_i.flow_dir)
            
            unsalient = True
        if salj < cfg.branch_saliency_thresh:
            # pair_l[1] = (pair_l[1][0], -dl)
            # pair_r[1] = (pair_r[1][0], -dr)
            pair_l[1] = (pair_l[1][0], split_j.flow_dir)
            pair_r[1] = (pair_r[1][0], split_j.flow_dir)
            
            unsalient = True
        if unsalient: #s1 < cfg.branch_saliency_thresh or s2 < cfg.branch_saliency_thresh
            # if si==pair(57,55) or sj==pair(57,55):
            #     brk()
            if are_splits_aligned(Sd, si, sj):
                w_l = ernst_association(*pair_l[0], *pair_l[1], sigma_d, flip_first=True)
                w_r = ernst_association(*pair_r[0], *pair_r[1], sigma_d, flip_first=True)
                alpha = w_l*w_r

    return w_l, w_r
#endf

def is_branch_crossing(Sd, branch):
    if fs.branch_key(branch) in Sd.crossing_connected_branch_keys:
        return True
    
    if not set(branch) - Sd.crossing_glue:
        return True
    
    return False

def label_crossings(Sd, Z, all_forks, debug_draw=False):
    fskel = Sd.fskel
    MA = Sd.MA
    
    points = MA.graph['points']
    disks = MA.graph['disks']
    features = MA.graph['features']
    
    paired = Z.graph['paired']
    add_pair = lambda p: paired.add(pair(*p))
    
    junctions = Sd.junctions # Z.graph['junctions']
    connections = Z.graph['connections']
    splits = Z.graph['splits']
    
    split_indices = [pair(*e) for e in Z.edges()]
    # Require at least one of the concavities to be higher than a set threshold
    split_indices = [pair(a,b) for a, b in split_indices 
                          if features[a].saliency > cfg.min_crossing_concavity_saliency 
                          or features[b].saliency > cfg.min_crossing_concavity_saliency]

    # Splits can be associated only withinn connected components of Z
    X = nx.Graph()
    for a, b in split_indices:
        X.add_edge(a, b)
    comps = nx.connected_component_subgraphs(X)
    split_groups = {}
    for i, comp in enumerate(comps):
        for a, b in comp.edges():
            split_groups[pair(a,b)] = i

    # evaluate of combination of incident branches
    combs = list(combinations(split_indices, 2)) #list(combinations(range(len(split_indices)), 2))
    W = []
    pair_scores = []
    
    # sort combinations by increasing average length
    # av_lengths = [(geom.distance(fskel.feature_point(ci0), fskel.feature_point(ci1)) + 
    #               geom.distance(fskel.feature_point(cj0), fskel.feature_point(cj1))) / 2 for (ci0, ci1), (cj0, cj1) in combs]
    # #av_lengths = [1 for (ci0, ci1), (cj0, cj1) in combs]
    #combs = [list(combs[i]) for i in np.argsort(av_lengths)]

    # graph of connected forks
    forkG = Sd.forkG

    # Graph of paired splits
    #Zlocal = nx.Graph()
    pairs = []
    W = []
    visited = set()
    
    crossing_graph = nx.Graph()
    
    offset_shape = clip.offset(Sd.shape, fskel.ds*2) # Magnificat -> ds is not sufficient
    
    glue_paths = []
    glue_paths_sets = []
    
    Sd.crossing_connected_branch_keys = set()
    
    #brk()
    for si, sj in combs:
        #brk()
        if split_groups[si] != split_groups[sj]:
            continue
        #brk()
        if set(si)&set(sj):
            continue
        
        a1, a2 = splits_association(Sd, Z, forkG, si, sj, offset_shape)
        w = a1*a2 # <- used for prioritization
        
        #if a1 >= cfg.crossing_association and a2 >= cfg.crossing_association:
        if w >= cfg.crossing_association: #a1 >= cfg.crossing_association and a2 >= cfg.crossing_association:
            #Zlocal.add_edge(*si)
            #Zlocal.add_edge(*sj)
            crossing_graph.add_edge(si, sj, weight=w)
            
            pairs.append((si, sj))
            W.append(w)
            visited.add(pair(si, sj))
            
            split_i = splits[si]
            split_j = splits[sj]
            
            try:
                path = nx.shortest_path(MA, split_i.fork, split_j.fork)
                glue_paths.append(path)
                glue_paths_sets.append(set(path))
            except nx.NetworkXNoPath:
                pdb.set_trace()
                print('Could not create path')
    
    #brk()
    # nested splits
    nested = set()
    for si in crossing_graph.nodes():
        split = splits[si]
        internal = False
        for path in glue_paths_sets:
            if not set(split.protruding) - path:
                internal = True
                nested.add(si)
                break
          
    if debug_draw:
        for a, b in crossing_graph.nodes():
            if pair(a,b) in nested:
                clr = 'c'
            else:
                clr = 'r'
            plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), clr)
            
    # connected components of crossing graph
    comps = nx.connected_component_subgraphs(crossing_graph)
    pairs = []
    weights = []
    paths = []
    for comp in comps:
        #brk()
        # all terminal pairs and compute global association
        term = [si for si in comp.nodes() if not si in nested] #comp.degree(n)==1]
        if len(term) < 2:
            continue
        combs = list(combinations(term, 2))
        for si, sj in combs:
            if set(si)&set(sj):
                continue
            try:
                path = nx.shortest_path(comp, si, sj)
            except nx.NetworkXNoPath:
                continue
            w = 1.
            for sa, sb in zip(path, path[1:]):
                w *= comp.get_edge_data(sa, sb)['weight']
            weights.append(w)
            pairs.append((si, sj))
            paths.append(path)
        
    #brk()
    # Sort by decreasing good continuation        
    I = np.argsort(weights)[::-1]
    pairs = [pairs[i] for i in I]
    
    discarded = set()
    parsed_forks = set()

    Sd.crossing_glue = set()
    Sd.crossing_branches = set()
    
    #brk()
    for si, sj in pairs:
        if si in paired or sj in paired:
            continue
        
        split_i = splits[si]
        split_j = splits[sj]
        #brk()
        hermite_i = split_i.hermite_pair 
        hermite_j = split_j.hermite_pair 

        add_pair(si)
        add_pair(sj)

        # Create crossing
        A = [branch for branch in splits[si].branches]
        B = [branch for branch in splits[sj].branches]

        glue = set()
        glue_paths = []
        
        branch_paths = []
        
        # Store branches covered by crossing
        # This will be used later to determine which forks might still need to be processed
        for branch in A + B:
            Sd.crossing_branches.add(fs.branch_key(branch))
            
        for branch_i in A:
            for branch_j in B:
                path = nx.shortest_path(MA, branch_i[0], branch_j[0])
                glue |= set(path)
                # for va in split_i.intersection_verts:
                #     for vb in split_j.intersection_verts:
                #         glue_paths.append(nx.shortest_path(MA, va, vb))
                glue_paths.append(path)
                #brk()
                branches = []
                for branch in Sd.branches:
                    if not (set(branch) - glue):
                        branches.append(branch)
                branch_paths.append(branches)
            #endfor
        #endfor
        
        
        branch_path_ids = set()
        for branch_path in branch_paths:
            for branch in branch_path:
                Sd.grouper.multitrace(branch)
                branch_path_ids.add(BID(branch))
                # Marke the branches along path also
                Sd.crossing_branches.add(fs.branch_key(branch))
                Sd.crossing_branches.add(fs.branch_key(branch[::-1]))
        #brk()        
        branch_path = [Sd.grouper.branches[bid] for bid in branch_path_ids]                               
        Sd.grouper.group(A + branch_path + B)
        
        Sd.crossing_glue |= glue
        
        connection = Connection(A=A, B=B,
                                  hermite_a=hermite_i,
                                  hermite_b=hermite_j)
                                  #glue_id=glue_id)
        connections[pair(si, sj)] = connection
        for br in A+B:
            Sd.crossing_connected_branch_keys.add(fs.branch_key(br))
            
        # discard any split (globally) in the way between a crossing pair
        for a, b in Z.edges():
            s = pair(a,b)
            # for path in glue_paths :
            #     ins, _ = split_branch_intersections(fskel, path, a, b, do_endpoint=False)
            #     if ins:
            #         discarded.add(s)
            #         break

            split = splits[s]
            if split.protruding[1] in glue:
                discarded.add(s)

        
        # this one is actually just used to mark the forks as parsed
        # connect in stroke graph and store glue and forks
        forks = set()
        
        for ba in A: 
            for bb in B: #splits[split_j].branches:
                forks.add(ba[0])
                forks.add(bb[0])

        disqualified_branches = []
        if len(A) > 1:
            disqualified_branches += A[1:]
        if len(B) > 1:
            disqualified_branches += B[1:]
            
        # Inferred edges
        inferred_1 = pair(splits[si].C[0], splits[sj].C[1]) # [hermite_i[0], hermite_j[1]]
        inferred_2 = pair(splits[si].C[1], splits[sj].C[0]) # pair2 = [hermite_i[1], hermite_j[0]]

        C = set(list(si) + list(sj))
        jun = Junction(forks=list(forks), 
                        kind='crossing',
                        glue_nodes=glue, 
                        branch=[], C=C, 
                        data={'splits':[si, sj], 
                              'inferred':pair(inferred_1, inferred_2), 
                              'key':pair(si, sj),
                              'disqualified':disqualified_branches,
                              'crossing_path':glue_paths[0]}) #[a, b])) #hack
        for b in disqualified_branches:
            Sd.disqualified_branches.add(BID(b)) #[BID(b)] = b
        Sd.junctions.append(jun)
    #endfor

    #endfor sorted connections
    #brk()
    # Discard 
    discarded |= paired
    for a, b in discarded:
        remove_edge_safe(Z, a, b)

        #remove_node_safe(H, a)
        #remove_node_safe(H, b)
    #endfor
#endf
        
        
        

def sort_forks_by_depth(Sd, forks):
    MA = Sd.MA
    return sort_nodes_deepest_first(MA, forks)
#endf

def get_locally_convex_concavities(Sd, split):
    fskel = Sd.fskel
    
    a, b = split.C
    H = find_concavity_pair_side_hermite_pairs(fskel, a, b)
    #
    #f = branch_protruding_direction(Sd, split.protruding, C=split.C)
    f = split.flow_dir
    n = geom.perp(geom.normalize(H[0][0] - H[1][0]))  #geom.normalize(fskel.feature_point(a) - fskel.feature_point(b)))
    convex = set()
    
    for i in range(2):
        v = (np.dot(H[i][1], n)*np.dot(n, f))/abs(np.dot(n, f))
        if v < np.sin(cfg.locally_convex_thresh): #abs(v)
            convex.add(split.C[i])
    return convex
#endf

def concavity_influence(fskel, c, pos):
    return fskel.concavity_influence(c, pos)
            
def get_fork_splits_and_priorities(Sd, Z, splits, locally_convex, elbow_C, visited, constrain_length=-1):
    MA = Sd.MA
    features = Sd.fskel.features

    forks = set([n for n in MA.nodes() if MA.degree(n) > 2 and n not in visited])

    fork_splits_all = {f:[] for f in forks if not f in visited} #defaultdict(list) #{fork:[] for fork in fork_group.forks}
    
    if not fork_splits_all:
        return {}, {}
    
    for a, b in Z.edges():
        split = splits[pair(a,b)]
        if split.fork in fork_splits_all:
            fork_splits_all[split.fork].append(pair(a,b))
    
    # Keep only best cut (if any)
    for fork in list(fork_splits_all.keys()):
        keys = fork_splits_all[fork]
        # for a, b in keys:
        #     if a in elbow_C or b in elbow_C:
        #         pdb.set_trace()
                
        keys = [pair(a,b) for a, b in keys if
                not a in locally_convex and
                not b in locally_convex and
                not a in elbow_C and
                not b in elbow_C]
        
        if keys:
            def test_stats(mul):
                print([split_stats(Sd, splits[pair(a,b)], mul) for a, b in keys])
            stats = [split_stats(Sd, splits[pair(a,b)]) for a, b in keys]
            #brk()
            scores = [s['score'] for s in stats] #split_score(Sd, splits[pair(a,b)]) for a, b in keys]
            I = np.argsort(scores)[::-1]
            a, b  = keys[np.argmax(scores)]
            #brk()
            fork_splits_all[fork] = [keys[i] for i in I] #[pair(a,b)] #keys #
        else:
            fork_splits_all[fork] = [] #pair(a,b)]
            
    # # We can optionally select forks with a given number of splits
    # if constrain_length > -1:
    #     fork_splits = {fork:keys for fork, keys in fork_splits.items() if len(keys)==constrain_length}

    # A fork is disqualified if it shared by two crossings
    all_crossing = set()
    separated_branches = set()
    
    for jun in Sd.junctions:
        if jun.kind == 'crossing':
            all_crossing  |= jun.glue_nodes
    for con in Sd.connections.values():
        for branch in con.A + con.B:
            separated_branches.add(fs.branch_key(branch))
            #all_crossing |= set(branch)

    discarded = set()
    for f in forks:
        branches = fork_incident_branches(Sd, f)
        c = 0
        for branch in branches:
            if fs.branch_key(branch) in Sd.crossing_branches:
                c += 1
        if c >= MA.degree(f): #-1:
            discarded.add(f)
            
    # T-junctions
    forks = forks - discarded

    fork_scores = {}
    fork_splits = {}
    for fork in forks:
        score = 0.
        #brk()
        if fork_splits_all[fork]:
            keys = fork_splits_all[fork]
            stats = [split_stats(Sd, splits[k]) for k in keys]
            scores = [split_score(Sd, splits[k]) for k in keys]
            score = np.max(scores)
            fork_splits[fork] = fork_splits_all[fork]
        else:
            forkC = list(set(fork_concavities(Sd, fork)) - locally_convex) #list(fork_concavities(Sd, fork))
            
            branches = branches = fork_incident_branches(Sd, fork)
            min_branch_saliency = np.min([branch_saliency(Sd, branch) for branch in branches])
            score = min_branch_saliency
            if forkC:
                #score = np.max([(features[c].saliency+concavity_alignment(fskel, c, disks[fork].center))/2 for c in forkC])
                # 
                score += np.max([features[c].saliency for c in forkC])
                #score += np.max([features[c].saliency*fskel.concavity_and_fork_alignment(c, fork) for c in forkC])
                
            fork_splits[fork] = []

        # for key in keys:
        #     split = splits[key]
        #     score += split_score(Sd, split)
        # if keys:
        #     score = score / len(keys)
        fork_scores[fork] = score


    return fork_splits, fork_scores
#endf

def label_host_and_protruding_branches(Sd, c, root, other_branches, root_radius, other_radii):
    fskel = Sd.fskel
    MA = fskel.MA
    vpos = MA.graph['vpos']
    disks = MA.graph['disks']
    
    features = fskel.features
    #C = fork_concavities(Sd, root[0]) #set([c]) #
    C = set([c]) #
    #C = [c for c in C if features[c].saliency > 0.1]
    #C = set([c]) #
    # consider no ligatures for all concavities in root 

    # Always check if we have a crossing, and never connect a branch connected by a crossing
    for i in range(2):
        if is_branch_crossing(Sd, other_branches[i]): #fs.branch_key(other_branches[i]) in Sd.crossing_connected_branch_keys:
            return i, int(not i)
        
    pr, tr = branch_protruding_hermite_point(Sd, root, fork_concavities(Sd, root[0])) #set([c]))
    other_tangents = []
    associations = []
    #brk()
    for branch in other_branches:
        p, t = branch_protruding_hermite_point(Sd, branch, C) #set([c]))
        other_tangents.append(t)

        d = geom.distance(p, pr)
        #d = min(disks[root[0]].r*2, d)
        #d = Sd.av_split_length
    
        a = ernst_association(pr, tr, p, t, d, flip_first=True)
        associations.append(a)

    #brk()
    #alignments = [-np.dot(t, tb)+0.5*min(r,root_radius)/max(r,root_radius) for r, t in zip(other_radii, other_tangents)]
    #alignments = [-np.dot(t, tb)+0.5*min(r,root_radius)/max(r,root_radius)
    #              for r, t in zip(other_radii, other_tangents)]
    associations = np.array(associations)
    radius_disparities = np.array([min(r,root_radius)/max(r,root_radius)
                  for r in other_radii])
    alignments = associations * radius_disparities #[a for r, a in zip(other_radii, associations)]
    i = np.argmax(alignments)
    return i, int(not i)
#endf

def stick_plate_ball(X):
    I = np.argsort(X)[::-1]
    stick = X[I[0]] - X[I[1]]
    plate = X[I[1]] - X[I[2]]
    ball = X[I[2]]
    res = ['stick', 'plate', 'ball']
    return res[np.argmax([stick, plate, ball])]
#endf

def stick_plate_ball_vals(X):
    I = np.argsort(X)[::-1]
    stick = X[I[0]] - X[I[1]]
    plate = X[I[1]] - X[I[2]]
    ball = X[I[2]]
    return stick, plate, ball
#endf

def split_histogram(Sd, fork, keys):
    splits = Sd.splits
    scores = {fs.branch_key(splits[key].protruding):split_stats(Sd, splits[key])['score'] for key in keys}
    incident_keys = [fs.branch_key(branch) for branch in fork_incident_branches(Sd, fork)]
    return np.array([scores[bkey] if bkey in scores else 0. for bkey in incident_keys])


def sector_histogram(Sd, fork, forkC, keys):
    ''' Given a set of fork cocavities, return one concavity for each sector at a fork'''
    #brk()
    fskel = Sd.fskel
    MA = Sd.MA
    disks = MA.graph['disks']
    pie = fs.ForkPie(fskel, fork)
    forkC_sector = []
    forkC = list(set(forkC))
    features = fskel.features
    splits = Sd.splits
    
    fork_center = disks[fork].center
    
    scores = {key:split_stats(Sd, splits[key])['score_no_minima'] for key in keys}
    histogram = [0., 0., 0.]
    histogram_terms = [{'saliency':0., 'alignment':0.} for i in range(3)]
    
    concavities = [None, None, None]
    
    for i in range(3):
        C = []
        #This breaks with Times new Roman Q - > two (large) concavities fall inside
        #one sector, and have two disjoint splits hangin in there
        # for ab in keys:
        #     for c in ab:
        #         if pie.is_feature_in_sector(c, i):
        #             histogram[i] += scores[ab] #*(1./3)
        #             C.append(c)
        #             has_split = True
        # if not C:
        #     for c in forkC:
        #         if pie.is_feature_in_sector(c, i):
        #             C.append(c)
        
        for c in forkC:
            if pie.is_feature_in_sector(c, i):
                C.append(c)
    
        #brk()
        if C:
            # Compute concavity terms
            alignment = np.array([concavity_influence(fskel, c, fork_center) for c in C])
            saliency = np.array([features[c].saliency for c in C])
            if cfg.concavity_influence_multiplicative:
                salign = alignment * saliency
            else:
                salign = alignment + saliency
            #
            
            I = np.argsort(salign)[::-1]
            c = C[I[0]]
                        
            histogram_terms[i]['saliency'] = saliency[I[0]]
            histogram_terms[i]['alignment'] = alignment[I[0]]
            #histogram[i] += salign[I[0]] #significance + concavity_alignment(fskel, c, fork_center)
            histogram[i] += np.sum(salign)
            concavities[i] = c
            
            

            # bin = []
            # testbin = 0.
            # for branch in pie.incident_branches:
            #     for n in branch:
            #         # Consider only closest branch nodes
            #         if n != fork:
            #             if (not n in fskel.closest_forks or
            #                 fskel.closest_forks[n] != fork):
            #                     break
                       
            #         Cbranch = fskel.vertex_incident_concavities(n) & set(C) #set(C) # set([c]) #set([c]) #C) #[c])
            #         v = 0
            #         for c in Cbranch:
            #             v += fskel.concavity_alignment(c, disks[n].center)*fskel.feature_saliency(c)
            #             bin.append(v)
                        
            #         if len(Cbranch):
            #             testbin += v/len(Cbranch)
            # if len(C):
            #     testbin /= len(C)
            # #brk()
            # if bin:
            #     meanvalue = np.mean(bin)
            #     #print('Mean: %.3f fork: %.3f'%(meanvalue, salign[I[0]]))
            #     histogram[i] += meanvalue
                
        # Add split term if a split is incident to the selected concavities
        if False: #cfg.consider_splits_in_histogram:
            for ab in keys:
                for c in ab:
                    if pie.is_feature_in_sector(c, i) and c == concavities[i]:
                        histogram[i] += scores[ab] 
                        C.append(c)
                        has_split = True
    
    #brk()
    return histogram, histogram_terms, concavities, pie
#endf

def sector_histogram_angle(Sd, fork, forkC, keys):
    ''' Given a set of fork cocavities, return one concavity for each sector at a fork'''
    #brk()
    fskel = Sd.fskel
    MA = Sd.MA
    disks = MA.graph['disks']
    pie = fs.ForkPie(fskel, fork)
    forkC_sector = []
    forkC = list(set(forkC))
    features = fskel.features
    splits = Sd.splits
    
    fork_center = disks[fork].center
    
    scores = {key:split_stats(Sd, splits[key])['score_no_minima'] for key in keys}
    histogram = [0., 0., 0.]
    histogram_terms = [{'saliency':0., 'alignment':0.} for i in range(3)]
    
    concavities = [None, None, None]
    
    for i in range(3):
        C = []
        #This breaks with Times new Roman Q - > two (large) concavities fall inside
        #one sector, and have two disjoint splits hangin in there
        # for ab in keys:
        #     for c in ab:
        #         if pie.is_feature_in_sector(c, i):
        #             histogram[i] += scores[ab] #*(1./3)
        #             C.append(c)
        #             has_split = True
        # if not C:
        #     for c in forkC:
        #         if pie.is_feature_in_sector(c, i):
        #             C.append(c)
        
        for c in forkC:
            if pie.is_feature_in_sector(c, i):
                C.append(c)
    
        #brk()
        if C:
            # Compute concavity terms
            saliency = [1. / np.sin(fskel.feature_tangent_angle(c)) for c in C]
            alignment = np.array([1 for c in C])
            #saliency = np.array([features[c].saliency for c in C])
            if cfg.concavity_influence_multiplicative:
                salign = alignment * saliency
            else:
                salign = alignment + saliency
            #
            
            I = np.argsort(salign)[::-1]
            c = C[I[0]]
                        
            histogram_terms[i]['saliency'] = saliency[I[0]]
            histogram_terms[i]['alignment'] = alignment[I[0]]
            #histogram[i] += salign[I[0]] #significance + concavity_alignment(fskel, c, fork_center)
            histogram[i] += np.sum(salign)
            concavities[i] = c
            
    #brk()
    return histogram, histogram_terms, concavities, pie
#endf


def sector_histogram_opposite(Sd, fork, forkC, keys):
    ''' Given a set of fork cocavities, return one concavity for each sector at a fork'''
    #brk()
    fskel = Sd.fskel
    MA = Sd.MA
    disks = MA.graph['disks']
    pie = fs.ForkPie(fskel, fork)
    forkC_sector = []
    forkC = list(set(forkC))
    features = fskel.features
    splits = Sd.splits
    
    fork_center = disks[fork].center
    
    scores = {key:split_stats(Sd, splits[key])['score_no_minima'] for key in keys}
    histogram = [0., 0., 0.]
    histogram_terms = [{'saliency':0., 'alignment':0.} for i in range(3)]
    
    concavities = [None, None, None]
    
    for i in range(3):
        C = []
        #This breaks with Times new Roman Q - > two (large) concavities fall inside
        #one sector, and have two disjoint splits hangin in there
        # for ab in keys:
        #     for c in ab:
        #         if pie.is_feature_in_sector(c, i):
        #             histogram[i] += scores[ab] #*(1./3)
        #             C.append(c)
        #             has_split = True
        # if not C:
        #     for c in forkC:
        #         if pie.is_feature_in_sector(c, i):
        #             C.append(c)
        
        for c in forkC:
            if pie.is_feature_in_sector(c, i):
                C.append(c)
    
        #brk()
        if C:
            # Compute concavity terms
            branch = pie.sector_opposite_branches[i]
            lig, nonlig = ligature_and_non_ligature_segments(Sd, branch, C, True)
            if nonlig:
                n = nonlig[0]
            else:
                n = branch[-1]

            ref_point = disks[n].center
            alignment = np.array([concavity_influence(fskel, c, ref_point) for c in C])
            saliency = np.array([fskel.feature_saliency(c) for c in C])
            salign = alignment * saliency
            
            I = np.argsort(salign)[::-1]
            c = C[I[0]]
            
            histogram_terms[i]['saliency'] = saliency[I[0]]
            histogram_terms[i]['alignment'] = alignment[I[0]]
            histogram[i] += salign[I[0]] 


        # Add split term if a split is incident to the selected concavities
        if cfg.consider_splits_in_histogram:
            for ab in keys:
                for c in ab:
                    if pie.is_feature_in_sector(c, i) and c == concavities[i]:
                        histogram[i] += scores[ab] #*(1./3)
                        C.append(c)
                        has_split = True
    
    #brk()
    return histogram, histogram_terms, concavities, pie
#endf

# normed version
def histogram_shape_factors(x):
    x = np.array(sorted(x)[::-1])
    s = np.sum(x)
    linearity = (x[0] - x[1]) / s
    planarity = (2*(x[1]-x[2])) / s
    sphericity = (3*x[2])/s
    return linearity, planarity, sphericity
#endf

def histogram_shape_factors_first(x):
    x = np.array(sorted(x)[::-1])
    s = x[0] #np.sqrt(np.sum(x**2))
    linearity = (x[0] - x[1]) / s
    planarity = ((x[1]-x[2])) / s
    sphericity = (x[2])/s
    return linearity, planarity, sphericity
#endf

def label_other_junctions(Sd, Z, all_forks):
    fskel = Sd.fskel
    MA = Sd.MA
    
    points = MA.graph['points']
    disks = MA.graph['disks']
    features = MA.graph['features']
    connections = Z.graph['connections']
    splits = Z.graph['splits']
    
    paired = Z.graph['paired']
    discarded = set()
    
    def add_pair(p): #Marks a split pair as processed and also discards it from Z
        paired.add(pair(*p))
        discarded.add(pair(*p))
    i = 0

    blunts = set()

    parsed_splits = set()
    parsed_forks = set()
    
    locally_convex = set()
    connection_forks = set()

    # Mark any concavity shared by two crossing splits as locally convex
    X = nx.Graph()
    for jun in Sd.junctions:
        if jun.kind == 'crossing':
            si, sj = jun.data['splits']
            X.add_edge(*si)
            X.add_edge(*sj)
            connection_forks |= set(jun.glue_nodes)
    for n in X.nodes():
        if X.degree(n) >= 2:
            locally_convex.add(n)

    # Y junction concavities
    Y_junction_C = set()
    elbow_and_Y_C = set()
    visited_forks = set()
    
    Sd.blunt = {}
    Sd.null_and_blunt = {}
    Sd.flexures = {}
    Sd.junction_map = defaultdict(list)
    Sd.morphological_tips = set()      

    # At each iteration re-sort un-visited forks
    def sorted_forks_and_keys():
        fork_splits, fork_scores = get_fork_splits_and_priorities(Sd, Z, splits, locally_convex, elbow_and_Y_C, visited_forks)
        forks_and_keys = sorted(fork_splits.items(), key=lambda item: -fork_scores[item[0]])
        #brk()
        #brk()
        return [(fork, keys) for fork, keys in forks_and_keys 
                if fork not in visited_forks] # and fork not in elbow_tips]
         # Note, tip of an elbow can only be blunt or NULL (see Japanse 3017 V)
    
    # Junction id loop
    while True:
        
        # Always re-sort as saliency may change due to disqualified splits/concavities
        forks_and_keys = sorted_forks_and_keys()
        
        if not forks_and_keys:
            break
        fork, keys = forks_and_keys[0]
        visited_forks.add(fork)        
        #print('labelling fork %d'%fork)
        forkC = fork_concavities(Sd, fork) 
        
        for a, b in keys:
            forkC.add(a)
            forkC.add(b)
        
        #if fork==978:
        #    brk()
        # Remove locally convex        
        forkC = forkC - locally_convex - Y_junction_C
        forkC = list(forkC)

        # Compute significance histogram
        histogram, histogram_terms, forkC_sector, pie = sector_histogram(Sd, fork, forkC, keys)
        shistogram = split_histogram(Sd, fork, keys)
        
        CY, CT, ball = histogram_shape_factors(histogram)
        CYf, CTf, ballf = histogram_shape_factors_first(histogram)
        ST, SY, sball = histogram_shape_factors(shistogram)
        
        #brk()
        
        I = np.argsort(histogram)[::-1]
        a, b = forkC_sector[I[0]], forkC_sector[I[1]]
        # indicator if most significant concavities are a split - see Heavy Heap M where this is def. necessary
        # I_chi = int(a is not None and
        #             b is not None and
        #             pair(a,b) in keys)
        
        I_chi = int(len(keys) > 0)
        
        def draw_histo(force=False):
            if cfg.draw_histogram or force:
                #brk()
                histonorm = np.array(histogram)/(np.max(histogram) + 1e-10)
                plut.stroke_circle(pie.center, pie.r, np.ones(3)*0.4, linewidth=0.5) # np.ones(3)) #*0.7)
                #plut.fill_circle(pie.center, pie.r, np.ones(3)) #*0.7)
                for a, b in keys:
                    plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), plut.colors.cyan, linestyle=':', linewidth=0.5)
                    
                v = np.zeros(2)
                for c in forkC:
                    t0, t1 = fskel.feature_tangents[c]
                    v += t0*fskel.feature_saliency(c)
                    v += t1*fskel.feature_saliency(c)
                v = geom.normalize(v)
                #fs.draw_tangent(disks[fork].center, v, len=180)
                
                
                #return
                for i in range(3):
                    pie.draw_sector(i, histonorm[i], plut.cmap(histonorm[i], 'turbo'))
                    c = forkC_sector[i]
                    if c is not None:
                        p = fskel.feature_point(c)
                        b = fskel.feature_bisector(c)
                        
                        #brk()
                        plut.draw_arrow(p + b*150, p + b*9, plut.cmap(histogram_terms[i]['alignment'], 'turbo'), linewidth=0.75, scale=7)
                        #plut.draw_line(p, disks[fork].center, np.ones(3)*0.5, linestyle=':', linewidth=0.5)
                        plut.fill_stroke_circle(p, 25, plut.cmap(histogram_terms[i]['saliency'], 'turbo'), np.ones(3), linewidth=0.5)
        
        def debug_histo():
            plt.cla()
            plut.figure(7,7)
            fskel.draw_shape_and_skeleton(False)
            draw_histo(True)
            plut.show()

        def add_junction(fork, jun):
            Sd.junctions.append(jun)
            Sd.junction_map[fork].append(jun)
            parsed_forks.add(fork)
            if 'branches' in jun.data: # There may be more than one branch if this is a compound split
                for branch in jun.data['branches']:
                    parsed_forks.add(branch[0])
        
        jun = None
        
        # Structural junctions can only occur for non-extended MA forks
        is_ext_fork = fork not in MA.graph['MA_forks']
        
        #saliency = [branch_saliency(Sd, branch) for branch in pie.incident_branches]                
        saliency = [branch_saliency_segmentation(Sd, branch)[0] for branch in pie.incident_branches]                
        CB, CF, morpho_ball = histogram_shape_factors(saliency)
        
        # if fork in [2299, 677, 768]:
        #     brk()
        # Possible T-junction
        # junction-debug
        # if fork in [464]:
        #     brk()
        #brk()
        #if (ST*CT) / (CY+1e-10) > 0.5 and not is_ext_fork: # (T_factor / Y_elbow_factor > 0.5): 
        #if (ST*CT) / (SY*CY+1e-10) > 0.5 and not is_ext_fork: # (T_factor / Y_elbow_factor > 0.5): 
        if fork in Sd.morphological_tips:
            morpho_ball = 0.
            
        if (I_chi*CT / (CY+1e-15)) > cfg.T_junction_thresh and not is_ext_fork and morpho_ball > cfg.morpho_ball_threshold: # (T_factor / Y_elbow_factor > 0.5): 
            #a, b = [forkC_sector[i] for i in I[:2]] 
            a, b = keys[0]
            if pair(a,b) in keys: #<- This is unnecessary, but here as a sanity check in case we change something. 
                if a in elbow_and_Y_C or b in elbow_and_Y_C:
                    brk()    
                draw_histo() # Draw histogram if required 
                split = Sd.splits[pair(a,b)]
                jun = label_T_junction(Sd, split)
                remove_edge_safe(Z, a, b)

                locally_convex |= get_locally_convex_concavities(Sd, splits[pair(a,b)])
    
                add_junction(fork, jun)
                continue
        
        # Possible Y-junction
        if cfg.concavity_influence_multiplicative:
            significance = [histogram_terms[i]['saliency'] * histogram_terms[i]['alignment'] for i in range(3)]
        else:
            significance = [histogram_terms[i]['saliency'] + histogram_terms[i]['alignment'] for i in range(3)]
        #
        
        c = forkC_sector[np.argmax(significance)] 

        #brk()
        # if fork == 1250:
        #     brk()
        
        if c is not None and not is_ext_fork and morpho_ball > cfg.morpho_ball_threshold: # only if we have a concavity and not an ext only fork
            if (features[c].saliency > cfg.Y_junction_saliency_thresh and 
                I_chi*CT / (CY+1e-10) <= cfg.T_junction_thresh):
                # NB 34233 Hanzi. Case for fork 785. A wrong  
                jun = label_Y_junction(Sd, fork, c, set([c]), beta3=np.min(saliency))
                if jun is not None:
                    draw_histo()
                    Y_junction_C.add(c)
                    elbow_and_Y_C.add(c)
                    add_junction(fork, jun)
                    continue
                #endif
            #endif
        # Check for morphological junctions

        # Possible morphological junction if we reached this point
        # Was IChiCT
        jun = label_morphological_junction(Sd, fork, c, I_chi*CT, CY, pie, histogram_terms) #, ball, np.max(significance))
        #if fork not in Sd.morphological_tips: # Don't add if nested
        if jun.kind == 'elbow':
            elbow_and_Y_C.add(c)    
        elif jun.kind == 'blunt':
            Sd.blunt[fork] = jun
            Sd.null_and_blunt[fork] = jun
        elif jun.kind == 'flexure':
            Sd.flexures[fork] = jun
        else:
            Sd.null_and_blunt[fork] = jun
            
        add_junction(fork, jun)
        if jun.kind == 'blunt':
            Sd.blunt_tips[fork] = jun
            
        for b in jun.data['disqualified']:
            Sd.morphological_tips.add(b[-1])
            #brk()
            bids = traverse_disqualified_branches(Sd, b, Sd.branches)
            for bid in bids:
                Sd.disqualified_branches.add(bid)
            Sd.disqualified_branches.add(BID(b))

        assert(jun is not None)
    #endwhile

    remaining_forks = set()
    return remaining_forks
#endf

def null_to_blunt_tips(Sd):
    for i, jun in enumerate(Sd.junctions):
        if jun.kind == 'null': # or jun.kind == 'blunt':
            fork, = jun.forks
            incident, saliency = fork_branches_and_saliency(Sd, fork, force_segmentation=True)
            CB, CF, ball = histogram_shape_factors(saliency)
            #brk()
            if CB/(CF + 1e-10) >= cfg.blunt_tip_thresh:
                I = np.argsort(saliency)
                max_saliency = np.max([saliency[i] for i in I[:2]])
                jun = Junction(forks=[fork],
                               kind='blunt',
                               glue_nodes=[fork],
                               branch=incident[I[-1]],
                               C=set(),
                               data={'branches':[incident[i] for i in I[:2]],
                                      'disqualified':[incident[i] for i in I[:2]],
                                      'max_saliency':max_saliency}) #len(unsalient)]]})
                Sd.junctions[i] = jun
                
                for b in jun.data['disqualified']:
                    Sd.morphological_tips.add(b[-1])
                    #brk()
                    bids = traverse_disqualified_branches(Sd, b, Sd.branches)
                    for bid in bids:
                        Sd.disqualified_branches.add(bid)
                    Sd.disqualified_branches.add(BID(b))
                    Sd.blunt[fork] = jun
                    Sd.blunt_tips[fork] = jun
            
def branch_midpoint(branch, vpos):
    P = branch_contour(branch, vpos)
    return geom.chord_interpolation(P)(0.5)
#ndf
    
def branch_point(branch, vpos, t):
    P = branch_contour(branch, vpos)
    return geom.chord_interpolation(P)(t)
#endf

def is_flexure_proper(Sd, n):
    fskel = Sd.fskel
    MA = fskel.MA
    vpos = MA.graph['vpos']
    disks = MA.graph['disks']
    r = disks[n].r
    branches = incident_branches(MA, n)
    has_short_branch = False
    for branch in branches:
        if MA.degree(branch[-1])==1:
            s = branch_saliency(Sd, branch)
            if s < cfg.branch_saliency_thresh and disks[branch[-1]].r / disks[n].r < 0.25:
                has_short_branch = True    
                
    if has_short_branch:
        return False
    return True

class BranchGrouper:
    """Performs stroke labelling by grouping branches
       branches are organized into a graph, indexed by an tuple (id, BID),
       where id is used to handle multitraced branches and BID is the unique branch ID
    """
    def __init__(self, Sd, branches):
        self.G = nx.Graph()
        
        self.multitraced = {}
        self.branches = {}
        #brk()
        for branch in branches:
            self.G.add_node(self.branch_id(branch))
            self.branches[BID(branch)] = branch
            
        self.fork_graph = nx.Graph()
        for branch in branches:
            self.fork_graph.add_node(BID(branch))
            for n in [branch[0], branch[-1]]:
                if Sd.MA.degree(n)>2:
                    self.fork_graph.add_edge(BID(branch), n)
                
        self.grouped_directed = set()
    #endf

    def multitrace(self, branch):
        #brk()
        if BID(branch) not in self.multitraced:
            self.multitraced[BID(branch)] = -1
    #endf

    def branch_id(self, branch):
        bid = BID(branch)
        if bid in self.multitraced:
            return (self.multitraced[bid], bid)
        else:
            return (0, bid)
    #endf

    def group(self, branches):
        if len(branches)==1:
            return
        
        for branch in branches:
            if BID(branch) in self.multitraced:
                self.multitraced[BID(branch)] += 1
         
        for a, b in zip(branches, branches[1:]):
            self.G.add_edge(self.branch_id(a), self.branch_id(b))
        
        for branch in branches:
            self.grouped_directed.add(fs.branch_key(branch))
    #endf

    def is_grouped(self, branch):
        return (fs.branch_key(branch) in self.grouped_directed or
                BID(branch) in self.multitraced)
    #endf

    def get_groups(self):
        groups = []
        comps = nx.connected_component_subgraphs(self.G)
        return [list(comp.nodes()) for comp in comps]
    #endf

    def get_group_branches(self):
        groups = []
        comps = nx.connected_component_subgraphs(self.G)
        for comp in comps:
            if len(comp)==1:
                bid = list(comp.nodes())[0][1]
                #brk()
                if bid in self.multitraced:
                    
                    continue
            branches = [self.branches[id[1]] for id in comp.nodes()]
            groups.append(branches)
        #endfor
        return groups
    #endf

    def remove_superfluous_groups(self, crossing_glue):
        # comps = list(nx.connected_component_subgraphs(self.G))
        # disqualified = set()
        # for comp in comps:
        #     nodes = set(sum([self.branches[id[1]] for id in comp.nodes()],[]))
        #     if not nodes - crossing_glue:
        #         disqualified |= set(comp.nodes())
        # for id in disqualified:
        #     remove_node_safe(self.G, id)
         
        comps = list(nx.connected_component_subgraphs(self.G))
        discarded = set()
        for i, comp_i in enumerate(comps):
            for j, comp_j in enumerate(comps):
                if i == j:
                    continue
                set_i = set([id[1] for id in comp_i.nodes()])
                set_j = set([id[1] for id in comp_j.nodes()])
                if not (set_i - set_j):
                    discarded |= set(comp_i.nodes())
        for id in discarded:
            remove_node_safe(self.G, id) 
    #endf
            
    def draw_groups(self, Sd, linewidth=3.0, alpha=1, only=set()):
        vpos = Sd.MA.graph['vpos']
        groups = self.get_group_branches()
        for i, branches in enumerate(groups):
            if only and i not in only:
                continue
            clr = plut.default_color(i)
            for branch in branches:
                linestyle='solid'
                if BID(branch) in Sd.disqualified_branches:
                    linestyle=':'
                P = branch_contour(branch, vpos)
                plut.stroke_poly(P, clr, alpha=alpha, linewidth=linewidth, linestyle=linestyle, closed=False)
    #endf
                
    def debug_groups(self, Sd, linewidth=1., alpha=1, only=set()):
        plt.cla()
        plut.figure(8,8)
        Sd.fskel.draw_shape_and_skeleton()
        self.draw_groups(Sd, linewidth=linewidth, alpha=alpha, only=only)
        plut.show()
    #endf
#endcls
        
class StrokeDecomposition:
    """Performs junction analyisis and stroke grouping.
    Splits are computed here also
    """
    def __init__(self, fskel):
        glob['Sd'] = self #<- debug

        self.glyph_data = fskel.glyph_data
        
        self.fskel = fskel

        self.flexures = {} #fskel.flexure_nodes
        #self.initial_flexures = fskel.flexure_nodes #<- Need to store this, since we might be adding flexures for
        self.flexure_nodes = {} #set(fskel.flexure_nodes.keys())
        #self.fskel.assign_fork_concavities() #<- hack need to recompute fskel again
        self.branches = graph_branches(self.MA) #, stop_nodes=self.flexure_nodes) #<- If this is necessary write why!
        #self.flexure_branches = graph_branches(self.MA, stop_nodes=self.flexures)
        self.branches_for_incidence = self.branches
        
        self.grouper = BranchGrouper(self, self.branches)

        # Branches disqualified by morphological junctions
        self.disqualified_branches = set()

        # Protruding direction cache
        self.protruding_directions = {}

        self.blunt_tips = {}
        self.elbows = {}
        self.elbow_concavities = set()
        
        self.concavity_radius_median = np.median([f.r for f in fskel.features if f.sign < 0.]) 
        self.concavity_radius_std = max(10., np.std([f.r for f in fskel.features if f.sign < 0.]))
        self.max_radius = fskel.max_radius
        self.mean_radius = fskel.mean_radius
    #endf

    @property
    def MA(self):
        return self.fskel.MA
    #endf

    @property
    def shape(self):
        return self.fskel.shape
    #endf
    
    def radius_zscore(self, r):
        return (r - self.concavity_radius_median)/self.concavity_radius_std
    #endf

    @property
    def shape(self):
        return self.fskel.shape
    #endf
    
    def junction_types_for_fork(self, f):
        ''' Return junction types for a given fork'''
        if not f in self.junction_map:
            return set()
        return set([jun.kind for jun in self.junction_map[f]])
    #endf

    def label_junctions(self, split_graph_callback=None):
        # Fork groups
        fork_groups, all_forks = compute_fork_groups(self, debug_draw=cfg.plot_fork_ids) #, skip_forks=set(self.elbows.keys()))

        # Fork graph, used to check if two forks are connected
        forkG = nx.Graph()
        for f in all_forks:
            forkG.add_node(f)
        for f in forkG.nodes():
            branches = fork_incident_branches(self, f)
            for b in branches:
                if forkG.has_node(b[-1]):
                    forkG.add_edge(f, b[-1])
        self.forkG = forkG

        # Build split graph (vertices are concavities)
        Z = create_split_and_concavity_graph(self, all_forks, callback=split_graph_callback)
        # Splits are indexed by concavity pairs
        self.splits = Z.graph['splits']

        # split length and concavity radius stats
        features = self.fskel.features 
        Cradii = np.array([f.r for f in features if f.sign < 0])
        max_concavity_radius = 1000.
        if len(Cradii):
            max_concavity_radius = np.max(Cradii)
        if len(Z.edges()):
            max_split_length = np.max([split_length(self, a, b) for a, b in Z.edges()])
            av_split_length = np.mean([split_length(self, a, b) for a, b in Z.edges()])
        else:
            max_split_length = self.fskel.max_radius*2
            av_split_length = self.fskel.mean_radius*2 #1.
        self.max_concavity_radius = max_concavity_radius
        self.max_split_length = max_split_length
        self.av_split_length = av_split_length

        # Compute junctions
        self.junctions = []
        label_crossings(self, Z, all_forks, cfg.debug_crossings)
        self.connections = Z.graph['connections']
        
        # Remaining junction types
        label_other_junctions(self, Z, all_forks)
        
        # Interpret Y-junction types
        interpret_Y_junctions(self)
        
        #null_to_blunt_tips(self)
        
        self.Z = Z
        
        # Mark elbows, Y-junctions and connection forks
        self.elbows = {}
        self.Y_junctions = {}
        self.connection_forks = set()

        disks = self.MA.graph['disks']
        for jun in self.junctions:
            if jun.kind == 'elbow':
                self.elbows[jun.forks[0]] = jun
            elif jun.kind == 'Y':
                self.Y_junctions[jun.forks[0]] = jun
            elif jun.kind == 'connection':
                self.connection_forks |= set(jun.forks)

            # if jun.kind == 'T' or jun.kind=='Y' or jun.kind=='elbow' or jun.kind=='blunt':
            #     if cfg.draw_features:
            #         plut.stroke_circle(disks[jun.forks[0]].center, disks[jun.forks[0]].r, 'c')

        # Mark multitraced nodes
        self.multitraced_nodes = set()
        for jun in self.junctions:
            if jun.kind == 'Y':
                self.multitraced_nodes |= set(jun.branch)

        # Remove groups that are remaining from crossing paths
        self.grouper.remove_superfluous_groups(self.crossing_glue)
    #endf

    def draw_shape(self):
        plut.fill_stroke_shape(self.fskel.shape, np.ones(3)*(0.95), np.ones(3)*0.25, zorder=0)

    def draw_shape_and_skeleton(self, draw_features=True, draw_forks=False, markersize=7):
        self.draw_shape()
        #plut.fill_stroke_shape(self.fskel.shape, np.ones(3)*(0.95), np.ones(3)*0.25, zorder=0)
        #plut.stroke_shape(self.fskel.shape, np.ones(3)*0.25, order=1)

        vpos = self.MA.graph['vpos']
        if draw_features:
            oa.draw_features(self.MA)
            
        if draw_forks:
            fs.draw_forks(self.fskel)
        SMA = [branch_contour(branch, vpos) for branch in self.branches]
        #plut.stroke_shape(self.MA, np.ones(3)*0.5, closed=False) #, linestyle=':', alpha=0.4)
        plut.stroke_shape(SMA, np.ones(3)*0.5, closed=False)
    #endf
    
    def draw_junctions(self, linewidth=1., radius=5.):
        self.draw_junction_splits_and_concavities(linewidth, radius)
        for jun in self.junctions:
            if jun.kind == 'flexure':
                draw_flexure(self, jun)
                #draw_elbow(self, jun, radius)
            elif jun.kind == 'elbow':
                draw_elbow(self, jun, radius)
            elif jun.kind == 'blunt':
                draw_blunt_tip(self, jun, radius)
            elif jun.kind == 'null':
                draw_null_junction(self, jun)

    def draw_junction_splits_and_concavities(self, linewidth=1., radius=5):
        fskel = self.fskel
        for jun in self.junctions:
            if jun.kind == 'T':
                a, b = jun.C
                plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), plut.colors.cyan, linewidth=linewidth, linestyle=':')
            elif jun.kind == 'crossing':
                a, b = jun.data['splits'][0]
                plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), 'r', linewidth=linewidth*0.5, linestyle=':')
                a, b = jun.data['splits'][1]
                plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), 'r', linewidth=linewidth*0.5, linestyle=':')
            for c in jun.C:
                plut.fill_circle(fskel.feature_point(c), radius, 'r')
                
    def draw_blunt_tips(self):
        for fork, blunt in self.blunt_tips.items():
            draw_blunt_tip(self, blunt)
    #endf
            
    def draw_elbows(self):
        for fork, elbow in self.elbows.items():
            draw_elbow(self, elbow)
    #endf
#endcls
    

def draw_elbow(Sd, elbow, r=10):
    if not cfg.draw_features:
        return
    disks = Sd.MA.graph['disks']
    #plut.draw_arrow(disks[elbow.branch[0]].center, disks[elbow.branch[-1]].center, colors.elbow, linewidth=1.)
    plut.fill_centered_rect(disks[elbow.branch[0]].center, r*2, colors.elbow, alpha=1., zorder=1000) #, label='Blunt tip' if i==0 else None)
#endf
    
def draw_branch(Sd, branch, color, linewidth=1., linestyle='-'):
    vpos = Sd.MA.graph['vpos']
    P = branch_contour(branch, vpos)
    plut.stroke_poly(P, color, linewidth=linewidth, linestyle=linestyle)
#endf

def draw_blunt_tip(Sd, blunt, r=10):
    if not cfg.draw_features:
        return
    disks = Sd.MA.graph['disks']
    fork = blunt.forks[0]
    w = r*2 #disks[fork].r * np.sqrt(2) * 0.5
    plut.fill_centered_rect(disks[fork].center, [w,w], colors.blunt, alpha=1., zorder=1000)
#endf
 
def draw_flexure(Sd, jun, radius=20):
    if not cfg.draw_features:
        return
    disks = Sd.MA.graph['disks']
    fork = jun.forks[0]
    w = radius*2
    plut.fill_centered_rect(disks[jun.branch[0]].center, w, colors.elbow, alpha=1., zorder=1000) #, label='Blunt tip' if i==0 else None)
    #plut.fill_circle(disks[fork].center, 15, plut.colors.cyan)
    features = Sd.fskel.features
    fi, = jun.C
    f = features[fi]
    plut.stroke_circle(f.center, f.r, plut.colors.magenta)
    #draw_branch(Sd, jun.branch, 'c', linewidth=0.5, linestyle=':')
#endf
    
def draw_null_junction(Sd, jun, r=15):
    if not cfg.draw_features:
        return
    disks = Sd.MA.graph['disks']
    fork = jun.forks[0]
    w = r*2 #disks[fork].r * np.sqrt(2) * 0.5
    plut.fill_centered_rect(disks[fork].center, [w,w], 'k') #, alpha=0.5)
    #draw_branch(Sd, jun.branch, 'y', linewidth=1.)
#endf


########### Debug plotting utils
def plot_edges(fskel, E, clr='r', linewidth=0.5):
    for a, b in E:
        plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), clr, linewidth=linewidth)
#endf
     
def debug_edges(fskel, E, draw_forks=False):
    plt.cla()
    plt.figure(figsize=(13,13))
    fskel.draw_shape_and_skeleton(False)
    if draw_forks:
        fs.draw_forks(fskel)
    plot_edges(fskel, E, 'r')
    #for a, b in E:
    #    plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), 'r')
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))
#endf

def debug_split_flow(Sd, a, b, forks, len=150):
    MA = Sd.MA
    vpos = MA.graph['vpos']
    points = MA.graph['points']
    fskel = Sd.fskel
    
    features = fskel.features
    plt.cla()
    plt.figure(figsize=(6,6))
    fskel.draw_shape_and_skeleton()
    
    
    pa, pb = fskel.feature_point(a), fskel.feature_point(b)
    flow_dir = split_flow_direction(fskel, a, b, forks)
    n = geom.perp(geom.normalize(pa - pb))
    split_midp = (pa + pb)/2
    ba = feature_bisector(fskel, a)
    bb = feature_bisector(fskel, b)
    plut.draw_line(pa, pb, 'c')
    draw_tangent(pa, ba, 'r', len=len)
    draw_tangent(pb, bb, 'r', len=len)
    draw_tangent(split_midp, flow_dir, 'm', len=len)
    draw_tangent(split_midp, n, 'c', len=len)
    
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))
#endf

def debug_edges_and_fork(fskel, E, fork):
    plt.cla()
    plt.figure(figsize=(9,9))
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, E, 'r')
    disks = fskel.MA.graph['disks']
    plut.stroke_circle(disks[fork].center, disks[fork].r, np.ones(3)*0.5, linewidth=0.5)
    #for a, b in E:
    #    plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), 'r')
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))
#endf

def debug_outline_edges(fskel, E):
    plt.cla()
    plt.figure(figsize=(6,6))
    fskel.draw_shape_and_skeleton()
    points = fskel.MA.graph['points']
    for a, b in E:
        plut.draw_line(points[a], points[b], 'r')
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))
#endf
   
def debug_cuts(fskel, cuts):
    points = fskel.MA.graph['points']
    plt.cla()
    plt.figure(figsize=(6,6))
    fskel.draw_shape_and_skeleton()
    for a, b in cuts:
        plut.draw_line(points[a], points[b], 'r')
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))
#endf
    
def debug_segment(Sd, pa, pb):
    plt.cla()
    plt.figure(figsize=(6,6))
    Sd.fskel.draw_shape_and_skeleton()
    plut.draw_line(pa, pb, 'r')
    plut.show(axis_limits=geom.bounding_box(Sd.fskel.shape, 100))
#endf
    
def figure_salient_split(Sd, keys, a, b, filename='salient_split.pdf'):
    fskel = Sd.fskel
    plt.cla()
    plut.figure(3, 3)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, keys)
    plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), 'k', linewidth=1.5)
    plut.setup()
    plt.savefig(filename)
    plt.show()
#endf

def debug_plot(y, ind=None):
    ''' Debug plot y(x)'''
    plt.cla()
    plt.plot(y)
    I = len(y)
    if ind is not None:
        plut.draw_marker([I[ind], y[ind]], 'ro')
    plt.show()

def debug_pie(fskel, fork, vals=[0.5,0.5,0.5], alpha=0.8, size=(4,4), cmap='jet', shrink=1, extend='both'):
    pie = fs.ForkPie(fskel, fork)
    plt.cla()
    plut.figure(*size)
    fskel.draw_shape_and_skeleton()
    bar = plut.ColorBar(vals, cmap=cmap) #, vmin=0., vmax=1.)
    for i, (th1, th2) in enumerate(pie.sectors):
        plut.fill_circular_sector(pie.center, pie.r*max(0.5, bar.norm(vals[i])), th1, th2, bar.color(vals[i]), alpha=alpha)
        plut.stroke_circular_sector(pie.center, pie.r, th1, th2, 'k')
    #endfor
    bar.draw(shrink=shrink, extend=extend)
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))
#endf


def grid_at_points(p1, p2, subd=21, expandx=0, expandy=0., both_sides=False):
    d = p2 - p1
    l = geom.distance(p2, p1)
    u = geom.normalize(d) #np.array([np.sign(d[0]),0])
    #geom.normalize(d) #geom.normalize(d)
    v = geom.perp(u)
    
    P = []
    T = []
    for y in np.linspace(-0.5-expandy, 0.5 + expandy, subd):
        a, b = 0, 1.5
        if both_sides:
            a, b =  -1.5, 1.5
        for x in np.linspace(a, b, subd):
            p = p1 + u*x*l + v*y*l
            t = geom.normalize(p - p1)
            P.append(p)
            T.append(t)
            
    return (p1, geom.normalize(p2 - p1)), np.array(P), np.array(T)

def debug_association(Sd, pi, pj, sigma_d=None, show_bar=False, scale=100, orient=True):
    from matplotlib.colors import Normalize
    import matplotlib.cm as cm


    plt.cla()
    plt.figure(figsize=(9,9))
    plut.stroke_shape(Sd.shape, 'k')
    
    (p1, t1), P, T = grid_at_points(pi[0], pj[0], both_sides=False)
    if sigma_d is None:
        sigma_d = geom.distance(pi[0], pj[0])
    if orient:
        sigma_d *= 0.35

    #plt.quiver(P, T)
    Tw = []
    W = []
    for p, t in zip(P, T):
        if not orient:
            t = pj[1]
            #t = geom.rotate_vector(t,-0.3)
        w = ernst_association(pi[0], pi[1],
                             p, 
                             t,
                             sigma_d, 
                             flip_first=True)
        if np.isnan(w):
            w = 0
        #if w < 0.1:
        #    w = 0
        W.append(w)
        Tw.append(t*w*scale)
#        
#        if w > 0.03:
#            plut.draw_line(p, p +  t*scale*w, 'k', alpha=1)
        #plut.fill_circle(p2, 13, 'r')
        
        
    
    W = np.array(W)
    #W = W/np.max(W)
    Tw = np.array(Tw)
    norm = Normalize()
    norm.autoscale(W)
    #norm = lambda x: x
    colormap = cm.jet
    scale = 700
    if orient:
        scale = 300
    quiv = plt.quiver(P[:,0], P[:,1], Tw[:,0], -Tw[:,1], color=colormap(norm(W)), scale=scale, minshaft=1, width=0.003, headwidth=0)
    
    p, t = pj
    #t = geom.rotate_vector(t,-0.3)
    w2 = ernst_association(*pi, *pj,                        
                             sigma_d,
                             flip_first=True)
    
    if show_bar:
        m = cm.ScalarMappable(cmap=colormap)
        m.set_array(W)
        plt.colorbar(m, shrink=1, extend='both')
    #pdb.set_trace()
    #CB = plt.colorbar(quiv, shrink=0.6, extend='both')
    
    fs.draw_tangent(*pi, 'k', 100, scale=5, linewidth=2.)
    fs.draw_tangent(*pj,  colormap(norm(w2)), 100, scale=5, linewidth=2.)

    if show_bar:
        m = cm.ScalarMappable(cmap=colormap)
        m.set_array(W)
        plt.colorbar(m, shrink=1, extend='both')

    plut.show(axis=True)
    
def figure_Y_junction(Sd, fork, c, filename='Y-j.pdf'):
    fskel = Sd.fskel
    features = fskel.features
    disks = fskel.MA.graph['disks']
    plt.cla()
    plut.figure(3, 3)
    fskel.draw_shape_and_skeleton(False)
    plut.stroke_circle(disks[fork].center, disks[fork].r, 'c')
    plut.fill_circle(features[c].center, 20, 'r')
    
    plut.setup()
    plt.savefig(filename)
    plt.show()
#endf
  
def figure_edges(fskel, edges, filename='edges.pdf'):
    plt.cla()
    plut.figure(6, 6)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, edges)
    plut.setup()    
    plt.savefig(filename)
    plt.show()
#endf
    
def figure_crossing_graph(Sd, Zlocal, Zpruned, filename='crossing_graph.pdf'):
    fskel = Sd.fskel
    plt.cla()
    plut.figure(6, 3)
    plt.subplot(131)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, Zlocal.edges())
    plut.setup()
    
    plt.subplot(132)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, Zlocal.edges())
    E = []
    comps = nx.connected_component_subgraphs(Zlocal)
    for comp in comps:
        cross = list(combinations([n for n in comp.nodes() if comp.degree(n)>1], 2))
        for a, b in cross:
            if not Zlocal.has_edge(a,b):
                E.append((a,b))
    plot_edges(fskel, E, 'c') 
    plut.setup()
    
    plt.subplot(133)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, Zpruned.edges())
    plut.setup()
    
    plt.savefig(filename)
    plt.show()
#endf
