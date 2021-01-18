""" Junction analisys and segmentation
"""

from importlib import reload
import time, math, pdb, copy, os, sys
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import random

from scipy.ndimage.filters import gaussian_filter1d
import autograff.plut as plut
import autograff.geom as geom
import autograff.geom.euler_spiral as es
from autograff.imaging import find_contours
from scipy.stats import dirichlet

# from autograff.gauss import *

from autograff.algorithms import UnionFind, dtw

from collections import defaultdict, namedtuple
from itertools import combinations, permutations, product, groupby

import autograff.graph as graph
from autograff.graph import (
    graph_branches,
    incident_branches,
    branch_contour,
    remove_node_safe,
    remove_edge_safe,
    sort_nodes_deepest_first,
    traverse_directed_nodes,
    connected_component_subgraphs,
)

from autograff.geom.tangent_cover import tangent_cover
import autograff.geom.clipper_wrap as clip

import csfs.casa as casa
import strokestyles.cocircularity as ccc
from strokestyles.cocircularity import ernst_association
import strokestyles.feature_skeleton as fs
import strokestyles.config as config
import strokestyles.common as cmn
import strokestyles.debug_plot as dp

reload(geom)
reload(graph)
reload(casa)
reload(ccc)
reload(fs)
reload(cmn)

from strokestyles.common import *
import cautograff as ag  # <- required for shape unions etc.



glob = {}  # globals for debug

#%cfg
# Configuration
# NB main areparamters are defined in config.py
cfg = config.cfg  # lambda: None

cfg.break_forks = []

# Debug draw
cfg.plot_fork_ids = False
cfg.draw_histogram = False
cfg.draw_features = True
cfg.debug_plot_level = 0
cfg.stop_at_junctions = False

def debug_plot(Sd, funcs, level, figsize=(4,4), fname='', features=False):
    cfg.debug_plot_level = level
    plt.clf()
    plut.figure(*figsize)
    Sd.draw_shape_and_skeleton(draw_features=False)
    funcs()
    if fname:
        plt.savefig(fname)
    plut.setup()
    plt.show()
    cfg.debug_plot_level = 0

# intersections
cfg.use_sweepline = (
    False  # For splits Bentley Ottman might turn out to be slower than brute force
)
# Because of a very high number of intersections for all possible split combinations
# An ad hoc procedure would be much faster

cfg.use_gestalt = True
cfg.use_proximity = True
cfg.use_ligature_influence_point = True
cfg.path_sample_smooth = 500 #500 #500 #1000 #500 #5000
# cfg.curv_score_weight = 0.25
cfg.morphological_beta = 4  # 10.
# cfg.null_alpha = 0.25
cfg.junction_association_weight = 0.25 #25 # 0.25  # 75
cfg.concavity_cover_weight = 0.5  # 0.35 #75 # Higher breaks M Impact
cfg.concavity_cover_radius_multiplier = 3
cfg.beta_cover = 5
cfg.T_junction_saliency_thresh = 0.0 #3
cfg.piecewise_elbows = True
cfg.predict_weight = 1.75
cfg.branch_saliency_weight = 0.75
cfg.combined_alpha_func = np.min #np.mean #min does not work, see Kazuraki test chars
cfg.junction_model = 'random_forest'
cfg.model_path = ''
cfg.kernel_size = 5
cfg.adjusted_weight = 0.1

cfg.distance_falloff = 30 #20 # 15 #25

cfg.T_junction_weight = 1.0 #5 #01
cfg.null_junction_weight = 0.95 # Check Regensburg F,R, for examples where the weight is useful.
cfg.global_junction_weight = False

# split influence on significance histogram.
# however no benefit that justifies added complexity
cfg.consider_splits_in_histogram = False

cfg.detect_necks = True  # Optionally, detect necks when computing morphological junctions (see label_morphological_junctions call)

cfg.debug_flow = False
cfg.debug_branch_dir = False

cfg.debug_crossings = False

datastore = DataStore()
datastore_gt = DataStore()

def debug_print(s):
    if cfg.verbose:
        print(s)

# Main helper function
def compute_stroke_decomposition(*args):
    if len(args) == 1:
        fskel = args[0]
    elif len(args) == 2:
        shape, glyph_data = args
        fskel = fs.compute_feature_skeleton(shape, glyph_data)
    Sd = StrokeDecomposition(fskel)
    Sd.label_junctions()
    return Sd


def debug_error(msg):
    print(msg)
    # pdb.set_trace()
# endf

pair = lambda a, b: frozenset([a, b])

# BID = lambda branch: fs.branch_unique_id(branch)
BID = fs.BID

Split = namedtuple(
    "Split",
    "branches features hermite_pair_flow hermite_pair_side flow_dir protruding host fork a b num_intersecting_branches C intersection_verts gestalt",
)  # protruding')
Connection = namedtuple("Connection", "A B hermite_a hermite_b glue")
ForkGroup = namedtuple("ForkGroup", "forks glue_nodes")
Junction = namedtuple("Junction", "forks kind glue_nodes branch C data")


def is_topological(jun):
    return jun.kind == "T" or jun.kind == "Y" or jun.kind == "crossing"


def is_t_type(jun):
    return jun.kind == "T"  # or (jun.kind=='Y' and jun.data['subtype']=='T')


def get_MA(fskel_or_MA):
    if type(fskel_or_MA) == nx.Graph:
        MA = fskel_or_MA
        assert endpoints is None
    else:
        MA = fskel_or_MA.MA
    return MA


from scipy.special import erf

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
    s = fs.branch_saliency(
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

def find_tip_T_junction(Sd, branch):
    '''Search for a T-junction that has a protruding branch emanating in the
       opposite direction of the specified branch
    '''
    if branch[-1] in Sd.junction_map:
        for jun in Sd.junction_map[branch[-1]]:
            if is_t_type(jun) and fs.branch_key(branch[::-1]) == fs.branch_key(
                jun.data["protruding_branch"]
            ):
                return jun
    return None
#endf

def is_protruding_branch(Sd, branch):
    """ Return true if protruding branch (in opposite direction) of a T or YT-junction"""
    return find_tip_T_junction(Sd, branch) is not None
#endf

def traverse_without_T_junctions(Sd, branch):
    avoid_nodes = set()
    fork = branch[0]
    for jun in Sd.crossings:
        if branch[-1] in jun.forks and not is_branch_crossing(Sd, branch[::-1]):
            avoid_nodes.add(branch[-1])
            break
    for jun in Sd.junctions:
        if not is_t_type(jun):
            continue
        if fork in jun.forks:  # or not is_t_type(jun):
            continue
        pr = jun.data["protruding_branch"]
        avoid_nodes.add(pr[1])
    return traverse_directed_nodes(Sd.MA, branch[0], branch[1], avoid_nodes)
#endf

def traverse_disqualified_branches(Sd, branch, branches):
    nodes = set(traverse_without_T_junctions(Sd, branch))
    bids = set()
    for branch in branches:
        if not set(branch) - nodes:
            bids.add(BID(branch))
    return bids
#endf

def get_disqualified_hierarchy(Sd, branches):
    disqualified = []
    visited = set()
    for b in branches:
        if not BID(b) in visited:
            disqualified.append(b)
        visited.add(BID(b))
        bids = traverse_disqualified_branches(Sd, b, Sd.branches)
        for bid in bids:
            if not bid in visited:
                disqualified.append(Sd.paths.branches[bid])
            visited.add(bid)
    return disqualified
#endf

def branch_saliency_segmentation(
    Sd,
    branch,
    mu=None,
    support=None,
    debug_draw=False,
    get_stickout=False,
    vinv_in=None,
    force_segmentation=False,
):
    # ##### NO SEGMENTATION SAL.
    if not cfg.nested_branch_saliency and not force_segmentation:
        beta, s = branch_saliency(
            Sd, branch, get_stickout=True, debug_draw=debug_draw, vinv_in=vinv_in
        )
        if get_stickout:
            return beta, s, False
        return beta, False
    # #####

    features = Sd.fskel.features
    fork = branch[-1]
    avoid_nodes = set()
    avoid_edges = set()
    branchset = set(branch)
    for jun in Sd.crossings:
        if branch[-1] in jun.forks and not is_branch_crossing(Sd, branch[::-1]):
            avoid_edges.add((branch[-2], branch[-1]))
            break
    if fork in Sd.junction_map:
        for jun in Sd.junction_map[fork]:
            if jun.kind == "T":  # is_t_type(jun):
                pr = jun.data["protruding_branch"]
                avoid_edges.add((pr[1], pr[0]))
                avoid_edges.add((pr[0], pr[1]))

        # if len(pr) < 3:

        #     # a branch with 2 vertices is tricky, as setting the second vertex to avoid,
        #     # will affect any branch incident to the same fork
        #     avoid_nodes.add(pr[0]) # Japanese 3017: K
        # else:
        #     avoid_nodes.add(pr[1])
    beta, s = branch_saliency(
        Sd,
        branch,
        support,
        mu=mu,
        debug_draw=debug_draw,
        get_stickout=True,
        avoid_nodes=avoid_nodes,
        avoid_edges=avoid_edges,
        vinv_in=vinv_in,
    )
    if get_stickout:
        return beta, s, False
    return beta, False


# endf


def is_branch_stable(
    Sd, branch, thresh, debug_draw=False, vinv_in=None, saliency_out={}
):
    saliency_out["beta"] = 1
    if cfg.allow_nested_elbows:
        s, _ = branch_saliency_segmentation(
            Sd, branch, debug_draw=debug_draw, vinv_in=vinv_in
        )
    else:
        if find_tip_T_junction(Sd, branch) is not None:
            return True
        s, _ = branch_saliency_segmentation(
            Sd, branch, debug_draw=debug_draw, vinv_in=vinv_in
        )
    saliency_out["beta"] = s
    if s > thresh:
        return True
    # if set(branch[1:]) & fskel.ligature_regions:
    #    return True
    return False


# endf

######################################################################
## fork incident branches and concavities


def fork_concavities(Sd, fork):
    return Sd.fskel.fork_concavities[fork]
# endf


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

    if type(Sd) == fs.FeatureSkeleton:
        fskel = Sd
    else:
        fskel = Sd.fskel
    MA = Sd.MA

    if branches is None:
        branches = Sd.branches  # Sd.flexure_branches #Sd.branches

    incident = []
    visited = set()

    def is_glue_branch(branch):
        return branch[0] != branch[-1] and branch[0] in forks and branch[-1] in forks

    for fork in forks:
        fork_incident = fs.incident_branches_with_loops(MA, fork, branches)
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
# endf


def find_concavity_pair_flow_hermite_pairs(fskel, a, b, f=None):
    if f is None:
        f = split_flow_direction(fskel, a, b)
    # hermite pairs for concavities
    hpa = fskel.feature_hermite_pairs(a)
    hpb = fskel.feature_hermite_pairs(b)
    ha = hpa[0]
    if abs(np.dot(f, hpa[1][1])) >= abs(np.dot(f, hpa[0][1])):
        ha = hpa[1]
    hb = hpb[0]
    if abs(np.dot(f, hpb[1][1])) >= abs(np.dot(f, hpb[0][1])):
        hb = hpb[1]

    return [ha, hb]
# endf


def expand_segment(a, b, amt=-1, use_ratio=False):
    d = b - a
    if not use_ratio:
        d = geom.normalize(d)
    return a - d * amt, b + d * amt
# endf


def splits_intersect(c1, c2, features, points):
    if c1 == c2:
        return False

    a1, b1 = c1
    a2, b2 = c2
    pa1, pb1 = points[features[a1].i], points[features[b1].i]
    pa2, pb2 = points[features[a2].i], points[features[b2].i]
    res, ins = geom.segment_intersection(
        *expand_segment(pa1, pb1), *expand_segment(pa2, pb2)
    )
    return res
# endf


def intersects_other_splits(fskel, a, b, all_splits):
    MA = fskel.MA
    points = MA.graph["points"]
    features = MA.graph["features"]
    c1 = frozenset([a, b])
    for c2 in all_splits:
        if splits_intersect(c1, c2, features, points):
            return True
    return False
# endf

def split_branch_intersections(fskel, branch, a, b, do_endpoint=True):
    """Returns intersections (positions, indices) between a branch and a split
    do_endpoint flag also includes the segment going from eventual terminal disk to outline
    """
    return segment_branch_intersections(
        fskel, branch, fskel.feature_point(a), fskel.feature_point(b), do_endpoint
    )
# endf

def get_branch_endpoint(fskel, branch):
    MA = fskel.MA
    vpos = MA.graph["vpos"]
    disks = MA.graph["disks"]
    return fskel.flat_shape.wrapped_midpoint(*disks[branch[-1]].anchors)
# endf

def segment_branch_intersections(fskel, branch, pa, pb, do_endpoint=False):
    """Returns intersections (positions, indices) between a branch and a split
    do_endpoint flag also includes the segment going from eventual terminal disk to outline
    """
    MA = fskel.MA
    vpos = MA.graph["vpos"]
    disks = MA.graph["disks"]

    P = list(branch_contour(branch, vpos).T)
    if do_endpoint and MA.degree(branch[-1]) == 1:
        P.append(fskel.flat_shape.wrapped_midpoint(*disks[branch[-1]].anchors))

    segments = []
    segments.append((pa, pb))
    segments += [(pa, pb) for pa, pb in zip(P, P[1:])]

    intersections = ag.segment_intersections(segments, cfg.use_sweepline)
    ins = [i.pos for i in intersections]

    ins_indices = [i.seg[0] if i.seg[0] != 0 else i.seg[1] for i in intersections]

    return ins, ins_indices
# endf

def segments_branches_intersections(fskel, MA, segments, branches=[], endpoint=False):
    """Returns intersections (positions, indices) between a branch and a split
    do_endpoint flag also includes the segment going from eventual terminal disk to outline
    """
    vpos = MA.graph["vpos"]
    disks = MA.graph["disks"]

    if not branches:
        branches = graph_branches(MA)

    all_segments = [(pa, pb) for pa, pb in segments]
    nsegs = len(segments)
    index_to_branch = {}

    k = nsegs
    for i, branch in enumerate(branches):
        P = list(branch_contour(branch, vpos).T)

        for j, (pa, pb) in enumerate(zip(P, P[1:])):
            all_segments.append((pa, pb))
            index_to_branch[k] = (i, j)
            k += 1

    all_intersections = ag.segment_intersections(all_segments, cfg.use_sweepline)
    intersections = []
    intersecting_branches_and_indices = []

    for ins in all_intersections:
        if (ins.seg[0] < nsegs and ins.seg[1] >= nsegs) or (
            ins.seg[1] < nsegs and ins.seg[0] >= nsegs
        ):
            intersections.append((min(ins.seg[0], ins.seg[1]), ins.pos))
            i, j = index_to_branch[max(ins.seg[0], ins.seg[1])]
            intersecting_branches_and_indices.append((branches[i], j))

    return intersections, intersecting_branches_and_indices
# endf

def shrink_segment(pa, pb, amt):
    if amt == 0:
        return pa, pb

    d = geom.normalize(pb - pa)
    l = geom.distance(pa, pb)
    # Make sure that the segment is not shorter than the shrinkage amt
    # which can happen for very thin strokes
    if amt * 2 >= l:
        amt = l * 0.25
    # d = d / l
    return pa + d * amt, pb - d * amt
# endf


def segments_shape_intersections(segments, shape, shrink_amt=0, debug_splits=[]):
    """Returns intersections (positions, indices) between a branch and a split
    do_endpoint flag also includes the segment going from eventual terminal disk to outline
    """
    scale = 1
    all_segments = [
        shrink_segment(pa * scale, pb * scale, shrink_amt) for pa, pb in segments
    ]

    nsegs = len(segments)

    # shape_segments = []
    k = nsegs
    for P in shape:
        P = P.T
        for j, (pa, pb) in enumerate(zip(P, P[1:])):
            all_segments.append((pa * scale, pb * scale))
            k += 1
        all_segments.append((P[-1] * scale, P[0] * scale))

    all_intersections = ag.segment_intersections(all_segments, cfg.use_sweepline)
    intersections = []

    for ins in all_intersections:
        seg = (ins.seg[0], ins.seg[1])
        ea = pair(-1, -1)
        eb = pair(-1, -1)
        if seg[0] < nsegs and debug_splits:
            ea = pair(*debug_splits[seg[0]])
        if seg[1] < nsegs and debug_splits:
            eb = pair(*debug_splits[seg[1]])
        # if 4 in pair(*seg) or 7 in pair(*seg):
        #     brk()
        # if debug_splits and (ea == pair(4,7) or eb == pair(4,7)):
        #     brk()

        if (ins.seg[0] < nsegs and ins.seg[1] >= nsegs) or (
            ins.seg[1] < nsegs and ins.seg[0] >= nsegs
        ):

            intersections.append(min(ins.seg[0], ins.seg[1]))

    return intersections
# endf


def shape_without_contact_region(Sd, a, b):
    """Returns shape without the contact region defined over (flat) indices a, b
    avoid ambiguous intersections with it"""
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

    # endf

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
            # endif
        # endfor

        S[-1].append(P[:, 0])
    # endfor

    S = [np.array(P).T for P in S if P]
    return S


# endf


def shape_without_contact_regions(Sd, C):
    """Returns shape without the contact region defined over (flat) indices a, b
    avoid ambiguous intersections with it"""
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

    # endf

    skipping = False

    for i, P in enumerate(shape):
        new_contour()
        skipping = False
        for j, p in enumerate(P.T):
            k = flat.flat_index(i, j)
            if k in contact:  # contact_a or k in contact_b:
                if not skipping:
                    new_contour()
                skipping = True
            else:
                S[-1].append(p)
                skipping = False
            # endif
        # endfor

        S[-1].append(P[:, 0])
    # endfor

    S = [np.array(P).T for P in S if P]
    return S
# endf

def is_split_internal(Sd, a, b, shape=[]):
    return pair(a, b) in Sd.internal_splits
# endf

def is_split_compound(split):
    return len(split.branches) > 1
# endf

def split_length(Sd, a, b):
    fskel = Sd.fskel
    features = fskel.features
    MA = Sd.MA
    points = MA.graph["points"]

    fa = features[a]
    fb = features[b]
    return geom.distance(fskel.feature_point(a), fskel.feature_point(b))
# endf


def split_branches_intersections(fskel, a, b, branches, get_indices=False):
    """ intersectionn between a set of branches and a split"""

    # Need to take precautions here because looping branches may be counted twice (in each direction of traversal)
    # so just store the direction with intersection index that is smaller (meaning shorter traversal distance)
    intersecting_branches = []
    intersections = []
    intersection_indices = []

    none = [], []
    if get_indices:
        none = [], [], []

    for br in branches:
        ins, ins_indices = split_branch_intersections(
            fskel, br, a, b, do_endpoint=False
        )  # to endpoint or not?

        if ins:
            if len(ins) == 2:
                if br[0] == br[-1]:
                    I = np.argsort(ins_indices)
                    ins = [ins[i] for i in I]
                    ins_indices = [ins_indices[i] for i in I]
                    ins_indices[-1] = len(br) - 1 - ins_indices[-1]  # flip
                    intersections += ins
                    intersection_indices += ins_indices
                    intersecting_branches.append(br)
                    intersecting_branches.append(br[::-1])
            elif len(ins) == 1:
                intersections += ins
                intersection_indices += ins_indices
                intersecting_branches.append(br)
            else:
                return none  # <- we return none in case that a split intersects a branch more than once
                #    since this  will be handled as a non-valid case
    if get_indices:
        return intersecting_branches, intersections, intersection_indices

    return intersecting_branches, intersections


# endf


def shape_segments(shape):
    segs = []
    for P in shape:
        for a, b in zip(P.T, P.T[1:]):
            segs.append((a, b))
        segs.append((P[:, -1], P[:, 0]))
    return segs


# endf


def feature_bisector(fskel, c):
    """ Feature bisector is the normalized sum of the tangents incident to a concavity"""
    t1, t2 = fskel.feature_tangents[c]
    if np.dot(t1, t2) < -0.95:
        # Nasty case when both tangents are almost opposing,
        # let's assume this happen if the concavity radius is large so use center
        features = fskel.features
        return geom.normalize(features[c].center - fskel.feature_point(c))
    return geom.normalize(t1 + t2)


# endf


def split_flow_direction(fskel, a, b, forks=[]):
    """Get split 'flow' orientation by summing the tangent directions at each concavity
    This should be more reliable than taking the perpendicular direction to the split
    will not work properly for very diagonal splits.
    The orientation is then used choose the branch for the split and the tangent directionns on
    each side of the concavities
    """
    forks = list(forks)
    ba = feature_bisector(fskel, a)
    bb = feature_bisector(fskel, b)
    # TODO Need to explicitly handle perfectly opposing bisectors
    # return geom.normalize(fskel.feature_tangents[a][0] + fskel.feature_tangents[a][1]
    #                     + fskel.feature_tangents[b][0] + fskel.feature_tangents[b][1])
    return geom.normalize(ba + bb)

    # Old version
    # if np.dot(ba, bb) < -np.cos(geom.radians(5)): #$cfg.locally_convex_thresh)): # -np.cos-0.95: # and forks:
    # ba = geom.rotate_vector(ba, geom.radians(1))

    # #brk()
    # forks = set()
    # for c in [a, b]:
    #     forks |= fskel.concavity_forks[c] #split_flow_direction
    # forks = list(forks)
    # disks = fskel.MA.graph['disks']
    # midp = split_midpoint(fskel, a, b)
    # dists = [casa.weighted_distance(MA, midp, f) for f in forks]
    # #dists = [geom.distance(pa, disks[f].center) for f in forks] + [geom.distance(pb, disks[f].center) for f in forks]
    # #forks = forks + forks
    # f = forks[np.argmin(dists)]
    # return geom.normalize(midp - disks[f].center)

    # if np.dot(ba, bb) < -np.cos(geom.radians(cfg.locally_convex_thresh)): # -np.cos-0.95: # and forks:
    #     #brk()
    #     forks = set()
    #     for c in [a, b]:
    #         forks |= fskel.concavity_forks[c] #split_flow_direction
    #     forks = list(forks)
    #     disks = fskel.MA.graph['disks']
    #     midp = split_midpoint(fskel, a, b)
    #     dists = [casa.weighted_distance(MA, midp, f) for f in forks]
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


# endf


def split_midpoint(fskel, a, b):
    features = fskel.features
    points = fskel.MA.graph["points"]
    return (points[features[a].i] + points[features[b].i]) / 2


# endf


def are_splits_opposing(fskel, split_i, split_j):
    """ Returns wether two splits are flowing in opposing directions"""
    di = split_i.flow_dir  # split_flow_direction(fskel, *ci)
    dj = split_j.flow_dir  # split_flow_direction(fskel, *cj)

    return np.dot(di, dj) < -0.5


# endf


def is_split_backwards(fskel, a, b):
    features = fskel.features
    points = fskel.MA.graph["points"]

    pa = points[features[a].i]
    pb = points[features[b].i]

    split_dirs = [geom.normalize(pb - pa), geom.normalize(pa - pb)]

    for c, d in zip([a, b], split_dirs):
        t1, t2 = fskel.feature_tangents[c]
        td = -(t1 + t2)
        # draw_tangent(points[features[a].i], -td)
        if np.dot(td, d) < 0.0:
            return True
    return False


# endf


def split_collinearity(Sd, si, sj):
    fskel = Sd.fskel
    si = list(si)
    sj = list(sj)
    pi1, pi2 = fskel.feature_point(si[0]), fskel.feature_point(si[1])
    pj1, pj2 = fskel.feature_point(sj[0]), fskel.feature_point(sj[1])
    col = abs(np.dot(geom.normalize(pi1 - pi2), geom.normalize(pj1 - pj2)))
    return col


# endf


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
    if col > col_thresh and (max(li, lj) / min(li, lj) < 2):
        return True
    return False


# endf


def branch_length(Sd, branch):
    fskel = Sd.fskel
    vpos = fskel.MA.graph["vpos"]
    P = branch_contour(branch, vpos)
    return geom.chord_length(P)
# endf


def power_distance(MA, p, n):
    """ Power distance (Edelsbrunner) to a disk  (seems that weighted distance works best for our usecase)"""
    disks = MA.graph["disks"]
    return geom.distance(p, disks[n].center) ** 2 - disks[n].r ** 2
# endf


def weighted_distance(MA, p, n):
    """ Weighted distance to a disk  (seems that weighted distance works best for our usecase)"""
    disks = MA.graph["disks"]
    return geom.distance(p, disks[n].center) - disks[n].r
# endf

def branch_contour_until(MA, branch, pos):
    # UGLY
    vpos = MA.graph["vpos"]
    distances = []
    # find closest segment
    for a, b in zip(branch, branch[1:]):
        pa, pb = vpos[a], vpos[b]
        distances.append(geom.point_segment_distance(pos, pa, pb))
    # Add points up to segment
    until = np.argmin(distances)
    P = [vpos[branch[0]]]

    for i, (a, b) in enumerate(zip(branch, branch[1:])):
        pa, pb = vpos[a], vpos[b]
        d = pb - pa
        if i == until:

            t = np.dot(pos - pa, d) / np.dot(d, d)
            if t > 0.0 and t <= 1:
                P.append(pa + d * t)
            else:
                P.append(pb)
            break

    return np.array(P).T


def weighted_geodesic_branch_distance(Sd, branch, pos):
    """ Geodesic distance along branch, weighted by its first disk radius"""
    MA = Sd.MA
    disks = MA.graph["disks"]
    vpos = MA.graph["vpos"]
    # Note it is important to get the precise intersection point
    # for ambiguous cases, see for example Regensburg Regular 'R' (right)
    P = branch_contour_until(MA, branch, pos)
    if P.shape[1] < 2:
        return -disks[branch[0]].r

    l = geom.chord_length(P)
    return l - disks[branch[0]].r
# endf


def edge_side(p, a, b):
    """ On which side of segment a,b is point p"""
    d = geom.normalize(p - b)
    n = geom.perp(geom.normalize(b - a))
    return np.sign(np.dot(n, d))
# end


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

    return Sd.fskel.ligature_and_non_ligature_segments(
        branch, C, consider_fork, get_indices=get_indices
    )


def branch_without_ligature(
    Sd, branch, max_len=100, C=set(), consider_fork=False, safe=True
):
    """Branch without ligature region
    DEPRECATE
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
            print("branch_without_ligature: found ligature only branch")
            return lig[-max_len:]
    return []


# endf


def branch_first_non_ligature_point(Sd, branch, C=set(), consider_fork=False):
    disks = Sd.MA.graph["disks"]
    lig, non_lig = ligature_and_non_ligature_segments(Sd, branch, C, consider_fork)
    if non_lig:
        return disks[non_lig[0]].center
    return disks[lig[-1]].center


def branch_protruding_hermite_point(
    Sd, branch, C=set(), debug_draw=False, get_non_ligature=False, consider_fork=False
):
    """ Return point and tangent to branch at limit of ligature region"""
    if type(Sd) == fs.FeatureSkeleton:
        fskel = Sd
    else:
        fskel = Sd.fskel
    MA = fskel.MA
    vpos = MA.graph["vpos"]
    branch_ligature, branch_non_ligature = ligature_and_non_ligature_segments(
        Sd, branch, C, consider_fork=consider_fork
    )

    if len(branch_non_ligature) < 2:
        # branch_non_ligature  = branch[-2:]
        branch_non_ligature = branch
    P = branch_contour(branch_non_ligature, vpos)
    T = tangent_cover(P, fskel.get_sleeve_tolerance(), False)

    if debug_draw and cfg.debug_draw:
        # Plig = branch_contour(branch_ligature, vpos)
        # plut.stroke_poly(Plig, 'r', closed=False)
        # fs.draw_tangent(P[:,0], T[0], len=130)
        pass

    if get_non_ligature:
        return branch_non_ligature, P[:, 0], T[0]

    return P[:, 0], T[0]


# endf


def branch_protruding_direction(Sd, branch, C=set(), debug_draw=False):
    """ Return protruding direction of a branch"""
    bk = frozenset([fs.branch_key(branch), frozenset(C)])
    fskel = Sd.fskel
    # If no concavities have been specified, assume we consider the ones assigned
    # to the originating fork and cache the protruding direction for later use
    if not C:
        # default_C = True
        C = Sd.fork_concavities(branch[0])
        # if branch[0] in fskel.fork_concavities:
        #    C = fskel.fork_concavities[branch[0]]
    # else:
    #    default_C = False

    if bk in Sd.protruding_directions and not debug_draw:
        return Sd.protruding_directions[bk]

    d = branch_protruding_hermite_point(Sd, branch, C, debug_draw)[1]
    # if default_C:
    Sd.protruding_directions[bk] = d
    return d
# endf


def compute_split(Sd, intersecting_branches, a, b):
    """Create a split if it is possible given the branch configuration

    Args:
        Sd (object): StrokeDecomposition
        intersecting_branches (list): branches intersecting the split a,b
        a (int): feature index
        b (int): feature index

    Returns:
        object or None: Split if valid, None otherwise
    """
    MA = Sd.MA
    fskel = Sd.fskel

    points = MA.graph["points"]
    flexures = MA.graph["flexures"]
    flexures = set(flexures.keys())
    features = fskel.features

    flow_dir = split_flow_direction(fskel, a, b)
    split_midp = (points[features[a].i] + points[features[b].i]) / 2

    if cfg.debug_flow:
        plut.draw_line(
            fskel.feature_point(a), fskel.feature_point(b), "c", linestyle=":"
        )
        fs.draw_tangent(split_midp, flow_dir, plut.colors.cyan)
        fs.draw_tangent(fskel.feature_point(a), fskel.feature_bisector(a), "m")
        fs.draw_tangent(fskel.feature_point(b), fskel.feature_bisector(b), "m")
        for c in [a, b]:
            for pt in fskel.feature_hermite_pairs(c):
                fs.draw_tangent(*pt, "c")

    if cfg.debug_branch_dir and pair(a, b) == pair(
        2, 11
    ):  # <- hack for protruding direction figure generation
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
    if len(intersecting_branches) > 1:
        common_forks = branch_forks[0]
        for forks, branch in zip(branch_forks[1:], intersecting_branches[1:]):
            common_forks &= forks
        common_forks = common_forks & FI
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
            incident = [
                branch for branch in incident if BID(branch) in intersecting_ids
            ]
        elif configuration == 2:
            incident = [
                branch for branch in incident if BID(branch) not in intersecting_ids
            ]

        if not incident:
            continue

        phidm = []
        considered_branches = []
        dms = []
        for i, branch in enumerate(incident):
            dm = branch_protruding_direction(
                Sd, branch, set([a, b]), debug_draw=debug_dir and i == 0
            )  # ,- hack for figure generation
            dms.append(dm)
            considered_branches.append(branch)

            fdm = np.dot(flow_dir, dm)
            # HACK prioritise compound split non salient branches
            # that intersect the split if dot is positive (see Graphite Std B)
            if (
                configuration == 4
                and fdm > 0
                and BID(branch) in intersecting_ids
                and branch_saliency(Sd, branch) < cfg.branch_saliency_thresh
            ):
                fdm = 1.0

            phidm.append(fdm)

            # If branch is not intersected and it has a fork in FI also consider opposing dir
            # Note that for the case of single branch intersections,
            # with the branch connecting two forks in FI, this will be called twice
            if (  # not BID(branch) in intersecting_ids and
                # not compound and # <-  NB, bidirectional would break with  nested cases such as Regensburg Regular F
                branch[-1]
                in FC
            ):
                # brk()
                branch = branch[::-1]
                dm = branch_protruding_direction(Sd, branch, set([a, b]))
                dms.append(dm)
                considered_branches.append(branch)
                phidm.append(np.dot(flow_dir, dm))
        ind = np.argmax(phidm)
        B_phidm.append(phidm[ind])
        B_dm.append(dms[ind])
        B.append(considered_branches[ind])

    if not B:
        return None

    if True:  # cfg.use_gestalt:
        phi_dm_thresh = 0.0

    # pdb.set_trace()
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

        if np.any(np.array(B_phidm) <= phi_dm_thresh):  # phi_dm_thresh):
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
        if not geom.left_of(
            cp, split_midp, split_midp + flow_dir
        ):  # geompie.is_point_in_adjacent_sector(cp, split_branches[0], 0):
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
    hermite_pair_flow = find_concavity_pair_flow_hermite_pairs(fskel, a, b, flow_dir)
    hermite_pair_side = find_concavity_pair_side_hermite_pairs(fskel, a, b, flow_dir)

    intersection_verts = set()

    # Compute "host" branches
    protruding_keys = [fs.branch_key(br) for br in protruding]
    forks = set([br[0] for br in protruding])
    host = []
    for f in forks:
        inc = fork_incident_branches(Sd, f)
        for br in inc:
            if len(forks) > 1 and br[0] in forks and br[1] in forks:
                continue
            if fs.branch_key(br) in protruding_keys:
                continue
            host.append(br)
    if len(host) != 2:
        # pdb.set_trace()
        print("did not identify 2 host branches??")
        host = host[:2]

    return Split(
        branches=protruding,
        features=C,
        hermite_pair_flow=hermite_pair_flow,
        hermite_pair_side=hermite_pair_side,
        flow_dir=flow_dir,
        protruding=protruding[0],
        host=host,
        fork=protruding[0][0],
        a=features[a].i,
        b=features[a].i,
        num_intersecting_branches=len(intersecting_branches),
        C=C,
        intersection_verts=intersection_verts,
        gestalt=split_gestalt(Sd, a, b),
    )
# endf

def hermite_association(Sd, pl, tl, pr, tr):
    d = geom.distance(pl, pr)
    # See Amador A as an example
    # With no ligature, the tangents have the same origin,
    # which will always result in an arbitrarily small association.
    # As a workaround, shift the origins along the tangents by an arbitrarily small amount.
    # This will increase association, and will result in a small degree of smoothing with
    # the presence of a corner
    if d < Sd.ds:
        pl = pl + tl * Sd.ds * 0.5
        pr = pr + tr * Sd.ds * 0.5
    d = geom.distance(pl, pr)
    # d = max(geom.distance(pl, pr), Sd.ds)
    # d = Sd.max_radius*2
    # d = Sd.mean_radius*2
    a = ernst_association(pl, tl, pr, tr, d, flip_first=True)
    return a  # first=True)


def split_score(Sd, split):
    fskel = Sd.fskel
    MA = Sd.MA
    disks = MA.graph["disks"]
    features = Sd.fskel.features
    a, b = split.features
    hermite_pair = split.hermite_pair_side

    beta, _ = branch_saliency_segmentation(Sd, split.protruding)
    l = split_length(Sd, a, b)
    shortcut_saliency = cfg.shortcut_weight * np.exp(
        -l / (2*Sd.max_radius) #(Sd.mean_radius) # See cross-tester for why we need 2 max radius
    )  # / (2*Sd.max_radius**2)) #Sd.av_split_length**2))
    #
    d = geom.distance(fskel.feature_point(a), fskel.feature_point(b))
    association = hermite_association(Sd, *hermite_pair[0], *hermite_pair[1])  #
    association *= features[a].saliency * features[b].saliency

    score = beta + features[a].saliency + features[b].saliency + shortcut_saliency + association

    #score = beta * features[a].saliency * features[b].saliency * shortcut_saliency
    return score
#endf

def keep_best_branch_splits(Sd, H, splits):
    branch_splits = defaultdict(set)
    for a, b in H.edges():
        key = pair(a, b)
        split = splits[key]
        for branch in split.branches:
            branch_splits[fs.branch_key(branch)].add(key)
        # endfor
    # endfor

    discarded = set()

    for branch, split_keys in branch_splits.items():
        if len(split_keys) == 1:
            continue
        # brk()
        split_keys = sorted(
            list([key for key in split_keys if key not in discarded]),
            key=lambda key: -split_score(Sd, splits[key]),
        )
        #brk()
        for key in split_keys[1:]:
            discarded.add(key)
        # endfor
    # endfor

    for a, b in discarded:
        remove_edge_safe(H, a, b)
    # endfor
# endf

def discard_intersecting_splits(Sd, H):
    """Disambiguate intersecting splits in H

    Args:
        Sd (object): StrokeDecomposition
        H (nx.Graph): Split graph
    """
    fskel = Sd.fskel

    features = fskel.features
    points = fskel.MA.graph["points"]

    discarded = set()

    splits = [pair(*s) for s in H.edges()]
    nsplits = len(splits)
    for i in range(nsplits):  # for sa in splits_a: #H.edges():
        for j in range(i + 1, nsplits):  # sb in splits_b:
            sa = splits[i]
            sb = splits[j]
            if sa == sb:
                continue
            if splits_intersect(sa, sb, features, points):
                if split_score(Sd, Sd.splits[sa]) < split_score(Sd, Sd.splits[sb]):
                    discarded.add(sa)
                else:
                    discarded.add(sb)
                # endif
            # endif
        # endfor
    # endfor

    for a, b in discarded:
        remove_edge_safe(H, a, b)


# endf

# def keep_shortest_branch_splits(Sd, H, splits):
#     branch_splits = defaultdict(set)
#     for a, b in H.edges():
#         key = pair(a, b)
#         split = splits[key]
#         for branch in split.branches:
#             branch_splits[fs.branch_key(branch)].add(key)
#         # endfor
#     # endfor

#     discarded = set()

#     for branch, split_keys in branch_splits.items():
#         if len(split_keys) == 1:
#             continue
#         # brk()
#         split_keys = sorted(
#             list([key for key in split_keys if key not in discarded]),
#             key=lambda key: split_length(Sd, *key)
#         )
#         #brk()
#         for key in split_keys[1:]:
#             discarded.add(key)
#         # endfor
#     # endfor

#     for a, b in discarded:
#         remove_edge_safe(H, a, b)
#     # endfor
# # endf


# LOCAL CONDITIONS
def proximity(Sd, a, b):
    fskel = Sd.fskel
    forks_a = fskel.concavity_forks[a]  # | fskel.concavity_forks[b
    forks_b = fskel.concavity_forks[b]
    disks = Sd.MA.graph["disks"]
    if forks_a & forks_b:
        return True
    for fa in forks_a:
        for fb in forks_b:
            if (
                geom.distance(disks[fa].center, disks[fb].center)
                < fskel.max_radius * cfg.max_radius_multiplier
            ):
                return 1
            # if geom.distance(disks[fa].center, disks[fb].center) < disks[fa].r + disks[fb].r: # geom.distance(Sd. Sd.fork_group_indices[fa] == Sd.fork_group_indices[fb]:
            #     return 1
            # if Sd.forkG.has_edge(fa, fb):
            #     return 1
    return 0
# endf

# LOCAL CONVEXITY
def sidedness(p, q, b1, b2):
    d = geom.normalize(p - q)
    theta = np.arctan2(d[1], d[0])
    b1 = np.arctan2(b1[1], b1[0])
    b2 = np.arctan2(b2[1], b2[0])
    return np.sin(b1 - theta) * np.sin(b2 - theta)
# endf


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
    P = fskel.features[a].contact.T  # contact_segments[a].T
    Q = fskel.features[b].contact.T  # contact_segments[b].T

    scores = []
    for p in P:
        for q in Q:
            scores.append(sidedness(p, q, b1, b2))
    x = np.max(scores)
    return x
# endf


def local_convexity(Sd, a, b):
    # Simple variant, does not work well
    fskel = Sd.fskel

    TA = fskel.feature_tangents[a]
    TB = fskel.feature_tangents[b]
    pa = fskel.feature_point(a)
    pb = fskel.feature_point(b)
    d = geom.normalize(pb - pa)
    n = geom.perp(d)
    # brk()
    c = [[np.dot(n, ta) * np.dot(n, tb) for tb in TB] for ta in TA]
    return np.max(c)
# endf


def separation(Sd, split):
    """ Deprecated"""
    assert False
    fskel = Sd.fskel
    disks = Sd.MA.graph["disks"]
    a, b = split.C
    pa, pb = fskel.feature_point(a), fskel.feature_point(b)
    flow_dir = split_flow_direction(fskel, a, b)
    mid = split_midpoint(fskel, a, b)
    fork = split.fork
    C = Sd.fork_concavities(fork)
    C = C - set([a, b])
    if not C or len(C) > 1:
        return True
    for c in C:
        # brk()
        bs = fskel.feature_bisector(c)
        if np.dot(-bs, flow_dir) < 0.5:
            continue
        p = fskel.feature_point(c)
        pp = geom.project(p, pa, pb)
        if geom.distance(pp, mid) > disks[fork].r * 0.6:
            continue
        if geom.distance(pp, p) > disks[fork].r * 0.6:
            continue

        # d = geom.distance(p, mid)
        # if (d > geom.distance(fskel.feature_point(a), mid) or
        #    d > geom.distance(fskel.feature_point(b), mid)):
        #    continue
        if fskel.feature_saliency(c) >= fskel.feature_saliency(
            a
        ) and fskel.feature_saliency(c) >= fskel.feature_saliency(b):
            return False
    # endfor
    return True
# endf


def create_split_and_concavity_graph(Sd, forks, callback=None, step_data={}):
    fskel = Sd.fskel
    MA = Sd.MA
    features = MA.graph["features"]
    ds = fskel.ds

    # Concavities
    C = [fi for fi, f in enumerate(features) if f.sign < 0]

    H = nx.Graph()
    splits = {}
    H.graph["splits"] = splits
    H.graph["paired"] = set()
    H.graph["connections"] = {}

    Sd.selected_splits = []

    if not C:
        print("No concavities!")
        return H

    H.add_nodes_from(C)
    combs = list(combinations(C, 2))

    for a, b in combs:
        H.add_edge(a, b)

    if callback is not None:
        callback(Sd, H.edges(), "all")

    geometrically_valid_splits = set()
    perceptually_valid_splits = set()
    valid_splits = set()

    discarded_edges = set()

    for a, b in H.edges():
        # Trying to deprecate split gestalt
        if cfg.use_gestalt:
            # if pair(a,b) == pair(76, 79): # CORNER CASE anchor expansion hanzi 37276
            #     brk()
            if not split_gestalt(Sd, a, b) > -(
                (np.sin(geom.radians(cfg.locally_convex_thresh))) ** 2
            ):
                discarded_edges.add((a, b))
                continue

        # make sure that split connects two compatible concavities
        # 1 - overlapping forks. 2 - connected by branch (this will be discarded, but available later for inferred edge splits)
        if cfg.use_proximity and not proximity(Sd, a, b):
            discarded_edges.add((a, b))
            continue
        perceptually_valid_splits.add(pair(a,b))

    for a, b in discarded_edges:
        remove_edge_safe(H, a, b)

    combs = list(H.edges())

    # Avoiding intersections with contact regions is tricky.
    # This one removes contact regions from shape. Does not seem to be sufficiently robust
    # preprocess_shape_fn = shape_without_contact_regions

    # This one offsets the shape to avoid false intersections
    # Heavy-Heap-Regular M. With higher threshold keeps a T-j
    preprocess_shape_fn = lambda Sd, C: clip.offset(Sd.shape, ds * 0.5)

    # Compute interections
    split_inside_intersections = defaultdict(list)
    split_outside_intersections = defaultdict(list)
    split_intersecting_branches = defaultdict(list)

    split_segments = [
        shrink_segment(fskel.feature_point(a), fskel.feature_point(b), ds * 0.5)
        for a, b in H.edges()
    ]

    outside = set()
    # Intersections with exterior MA. discards exterior branches
    debug_print("Computing exterior MA and outline intersections")
    # segments_branches_intersections(fskel, MA.graph['exterior_MA'], [shrink_segment(fskel.feature_point(17), fskel.feature_point(0), ds*0.5)])
    debug_intersections = set()
    intersections_out, _ = segments_branches_intersections(
        fskel, fskel.exterior_MA, split_segments
    )
    for (i, pos) in intersections_out:
        a, b = combs[i]
        outside.add(pair(a, b))
        debug_intersections.add(pair(a, b))
    zz = pair(7, 4)
    # if zz in debug_intersections:
    #     brk()

    debug_intersections = set()
    intersections_outline = segments_shape_intersections(
        split_segments, preprocess_shape_fn(Sd, C), 0, list(H.edges())
    )
    for i in intersections_outline:
        a, b = combs[i]
        # if pair(a,b) == pair(7,12):
        #     brk()

        outside.add(pair(a, b))
        debug_intersections.add(pair(a, b))

    # Intersections with interior MA. special care needs to be taken for loops
    branches = Sd.branches
    key_to_branch = {fs.branch_key(branch): branch for branch in branches}
    # if zz in debug_intersections:
    #     brk()

    debug_print("Computing interior MA intersections")

    debug_intersections = set()
    (
        intersections_in,
        intersecting_branches_and_indices,
    ) = segments_branches_intersections(
        fskel, MA, split_segments, branches=Sd.branches
    )
    inside = set()
    for (i, pos), (branch, k) in zip(
        intersections_in, intersecting_branches_and_indices
    ):
        a, b = combs[i]
        if pair(a, b) in outside:  # split_outside_intersections:
            continue
        split_inside_intersections[pair(a, b)].append((pos, k))
        split_intersecting_branches[pair(a, b)].append(branch)
        inside.add(pair(a, b))
        debug_intersections.add(pair(a, b))

    inside = inside - outside
    Sd.internal_splits = inside

    Sd.split_branch_intersections = {}

    # Check for loops
    for skey in inside:  # split_inside_intersections.keys():
        # if skey == pair(7,12):
        #     brk()

        intersections = split_inside_intersections[skey]
        branches = split_intersecting_branches[skey]
        assert len(intersections) == len(branches)
        branch_keys = [fs.branch_key(branch) for branch in branches]

        intersection_data = {}

        if len(branch_keys) == 1:
            branch = key_to_branch[branch_keys[0]]
            # Two intersections (possible loop case)
            if len(intersections) == 2 and branch[0] == branch[-1]:
                branches[-1] = branches[-1][::-1]
                intersection_data["branches"] = branches
            elif len(intersections) == 1:  # Single interssection
                intersection_data["branches"] = branches
            else:  # Invalid
                continue
        elif len(branch_keys) == len(
            intersections
        ):  # Multiple intersections, may be valid
            intersection_data["branches"] = branches
        else:
            continue
        # endif

        Sd.split_branch_intersections[skey] = intersection_data
    # endfor
    # end ugly intersections

    discarded_edges = set()
    not_internal = set()

    for a, b in H.edges():
        key = pair(a,b)

        if not key in Sd.split_branch_intersections:
            not_internal.add((a, b))
            discarded_edges.add(key)
            continue

        geometrically_valid_splits.add((a, b))

    for a, b in discarded_edges:
        remove_edge_safe(H, a, b)

    discarded_edges = set()

    for c, (a, b) in enumerate(H.edges()):
        if cfg.verbose:
            utils.print_same_line("Processing split %d of %d" % (c, ns))

        key = pair(a, b)

        # Compute the split, more rules applied here should merge all into one func.
        intersection_data = Sd.split_branch_intersections[key]
        intersecting_branches = intersection_data["branches"]

        split = compute_split(Sd, intersecting_branches, a, b)
        if split is None:
            discarded_edges.add((a, b))
            continue

        valid_splits.add((a, b))
        # Check if split is well separated from adjacennt forks, assumes fork has been assigned
        # brk()
        # if not separation(Sd, split):
        #     discarded_edges.add((a,b))
        #     continue
        splits[pair(a, b)] = split
    # endfor H.edges

    # brk()
    Sd.splits = splits

    Sd.geometrically_valid_splits = geometrically_valid_splits
    Sd.perceptually_valid_splits = perceptually_valid_splits

    # Sd.not_internal_splits = not_internal

    # discard 'mutex pairs'
    for a, b in discarded_edges:
        remove_edge_safe(H, a, b)

    if callback is not None:
        callback(Sd, geometrically_valid_splits, "geometrically_valid")
        callback(Sd, perceptually_valid_splits, "perceptually_valid")
        callback(Sd, valid_splits, "valid")

    keep_best_branch_splits(Sd, H, splits)
    #keep_shortest_branch_splits(Sd, H, splits)
    discard_intersecting_splits(Sd, H)

    if callback is not None:
        callback(Sd, H.edges(), "candidate")

    Sd.selected_splits = list(H.edges())
    return H
# endf

######################################################################
## Junction parsing core

def debug_branch_saliency(Sd, branch, vinv=1, segmentation=False):
    plt.cla()
    plut.figure(6, 6)

    plut.stroke_shape(Sd.shape, "k")
    casa.draw_skeleton(Sd.MA)
    vpos = Sd.MA.graph["vpos"]

    P = branch_contour(branch, vpos)
    plut.stroke_poly(P, "r", closed=False, linewidth=2.0)

    if segmentation:
        beta, s, _ = branch_saliency_segmentation(
            Sd, branch, debug_draw=True, get_stickout=True, vinv_in=vinv
        )
    else:
        beta, s = branch_saliency(Sd, branch, debug_draw=True, get_stickout=True)

    plt.title("$\\beta=%.3f, s=%.3f$" % (beta, s))
    plut.show()
# endf

def fork_branches_and_saliency(Sd, fork, pie=None, force_segmentation=False):
    # Find non salient branches
    unsalient = []
    saliency = []

    if pie is None:
        incident = Sd.fork_incident_branches(fork)
    else:
        incident = pie.sector_opposite_branches

    def is_t_type(jun):
        return jun.kind == "T" or (jun.kind == "Y" and jun.data["subtype"] == "T")

    branches = []
    for branch in incident:
        # pdb.set_trace()
        s, is_T = branch_saliency_segmentation(
            Sd, branch, force_segmentation=force_segmentation
        )  # fs.branch_saliency(Sd.MA, branch)

        tip_junctions = Sd.junction_types_for_fork(branch[-1])
        # if set(['T','Y','crossing','flexure','elbow'])&tip_junctions:
        salient_junctions = ["crossing", "flexure", "elbow", "Y"]
        if not is_T:
            salient_junctions.append("T")

        # if set(salient_junctions)&tip_junctions:
        #    s = max(1, s) # only allow for nested blunt tips
        # s = min(10,s) # clamp saliency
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
# endf


def splits_association(Sd, H, si, sj, offset_shape, debug_draw=False):
    """Computes association (good continuation) between a split pair
       using an association field

    Args:
        Sd ([StrokeDecomposition]): [stroke decomposition object]
        H ([Networkx graph]): [split graph]
        si ([frozenset]): [split id, concavity pair]
        sj ([frozenset]): [split id, concavity pair]

    Returns:
        [float]: [association between splits]
    """
    fskel = Sd.fskel
    features = fskel.features
    splits = H.graph["splits"]
    MA = Sd.MA
    points = MA.graph["points"]
    disks = MA.graph["disks"]
    split_i = splits[si]
    split_j = splits[sj]

    not_associated = (0.0, 0.0)  # 0.

    # brk()
    if splits_intersect(si, sj, features, points):
        return not_associated

    if split_i.fork == split_j.fork:
        return not_associated

    # No splits with same protruding branch
    # if BID(splits[si].protruding) == BID(splits[sj].protruding):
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

    if not is_split_internal(Sd, *ssl, shape=offset_shape):
        return not_associated
    if not is_split_internal(Sd, *ssr, shape=offset_shape):
        return not_associated

    pair_l = find_concavity_pair_side_hermite_pairs(fskel, *ssl)
    pair_r = find_concavity_pair_side_hermite_pairs(fskel, *ssr)

    pair_lp = find_concavity_pair_flow_hermite_pairs(fskel, *ssl)
    pair_rp = find_concavity_pair_flow_hermite_pairs(fskel, *ssr)


    if debug_draw:
        fs.debug_hermite_pair(fskel, pair_l)
        fs.debug_hermite_pair(fskel, pair_r)
        
    if not are_splits_opposing(fskel, split_i, split_j):
        return not_associated

    # No common concavity
    if si.intersection(sj):
        return not_associated

    # occluded edge alignment (vectors from j to i)
    dl = geom.normalize(pair_l[0][0] - pair_l[1][0])
    dr = geom.normalize(pair_r[0][0] - pair_r[1][0])


    if abs(geom.angle_between(dl, dr)) > geom.radians(cfg.max_crossing_angle):
        return not_associated

    # When a split separates a non-salient branch use the flow direction instead of the tangents
    sali = branch_saliency(Sd, split_i.protruding)
    salj = branch_saliency(Sd, split_j.protruding)
    if sali < cfg.branch_saliency_thresh:
        pair_l[0] = (pair_l[0][0], split_i.flow_dir)
        pair_r[0] = (pair_r[0][0], split_i.flow_dir)
    if salj < cfg.branch_saliency_thresh:
        pair_l[1] = (pair_l[1][0], split_j.flow_dir)
        pair_r[1] = (pair_r[1][0], split_j.flow_dir)

    # Same drill for inferred edges, if these represent a split
    if pair(*ssl) in Sd.splits:
        split = Sd.splits[pair(*ssl)]
        sal = branch_saliency(Sd, split.protruding)
        if sal < cfg.branch_saliency_thresh:
            pair_lp[0] = (pair_lp[0][0], split.flow_dir)
            pair_lp[1] = (pair_lp[1][0], split.flow_dir)

    if pair(*ssr) in Sd.splits:
        split = Sd.splits[pair(*ssr)]
        sal = branch_saliency(Sd, split.protruding)
        if sal < cfg.branch_saliency_thresh:
            pair_rp[0] = (pair_rp[0][0], split.flow_dir)
            pair_rp[1] = (pair_rp[1][0], split.flow_dir)

    # if si==pair(17,20) or sj==pair(17,20):
    #     brk()
    # Total angle of between tangents
    # See Apollo ASM, "R", and Kazuraki SP2N L "を", where 30deg is not sufficient
    # We need the inferred edges of crossing to separate a protrusion
    # one method to check for this is the angle _/ /_ ,
    # something like this is less likely to be a valid crossing _/ \_ unless the protrusion is not salient
    for p, pp in [(pair_l, pair_lp), (pair_r, pair_rp)]:
        total_angle = (abs(geom.angle_between(p[0][1], pp[0][1])) +
               abs(geom.angle_between(p[1][1], pp[1][1])))
        if geom.degrees(total_angle) > 180 + 45: #60: #45:
            return not_associated

    # Compute good continuation
    sigma_d = (
        geom.distance(pair_l[1][0], pair_l[0][0])
        + geom.distance(pair_r[1][0], pair_r[0][0])
    ) / 2
    sigma_d = max(sigma_d, max(disks[split_i.fork].r, disks[split_j.fork].r) * 2)

    sigma_d = Sd.max_radius * 2 * np.sqrt(2)

    alpha_l = ernst_association(*pair_l[0], *pair_l[1], sigma_d, flip_first=True)
    alpha_r = ernst_association(*pair_r[0], *pair_r[1], sigma_d, flip_first=True)

    return alpha_l, alpha_r
# endf


def is_branch_crossing(Sd, branch):
    if fs.branch_key(branch) in Sd.crossing_connected_branch_keys:
        return True

    if not set(branch) - Sd.crossing_glue:
        return True

    return False
# endf

def create_crossing_path(Sd, A, B, split_i, split_j, branch_path, output={}):
    crossing_path = [Sd.paths.get_branch_segment(b) for b in branch_path]
    seg_i = Sd.paths.get_branch_segment(A[0])
    seg_j = Sd.paths.get_branch_segment(B[0])
    seg_i, crossing_path, seg_j = adjust_crossing_path(
        Sd, seg_i, crossing_path, seg_j, split_i, split_j, output
    )
    for seg in crossing_path:
        Sd.paths.multitrace_segment(seg)
    path = [seg_i] + crossing_path + [seg_j]
    # pdb.set_trace()
    Sd.paths.connect_path(path)
    # Sd.paths.add_crossing(path)

    if len(A) > 1:
        Sd.paths.disqualify(seg_i, A[1:])
    if len(B) > 1:
        Sd.paths.disqualify(seg_i, B[1:])


def reorient_branch_sequence(branches, start):
    """ Makes sure a seqence of branches is oriented along a path beginning at start"""
    oriented = []
    for branch in branches:
        if branch[0] != start:
            branch = branch[::-1]
        oriented.append(branch)
        start = branch[-1]
    return oriented


def label_crossings(Sd, H, all_forks, debug_draw=False, step_data={}, output={}):
    fskel = Sd.fskel
    MA = Sd.MA

    if cfg.verbose:
        print("Labelling crossings")
    # pdb.set_trace()
    points = MA.graph["points"]
    disks = MA.graph["disks"]
    features = MA.graph["features"]

    paired = H.graph["paired"]
    add_pair = lambda p: paired.add(pair(*p))

    junctions = Sd.junctions  # H.graph['junctions']
    connections = H.graph["connections"]
    splits = H.graph["splits"]

    split_indices = [pair(*e) for e in H.edges()]
    # Require at least one of the concavities to be higher than a set threshold
    split_indices = [
        pair(a, b)
        for a, b in split_indices
        if features[a].saliency > cfg.min_crossing_concavity_saliency
        or features[b].saliency > cfg.min_crossing_concavity_saliency
    ]

    # Splits can be associated only withinn connected components of H
    uf = UnionFind()

    X = nx.Graph()
    for a, b in split_indices:
        X.add_edge(a, b)
    comps = connected_component_subgraphs(X)
    split_groups = {}
    for i, comp in enumerate(comps):
        for a, b in comp.edges():
            split_groups[pair(a, b)] = i
    
    # evaluate of combination of incident branches
    combs = list(
        combinations(split_indices, 2)
    )  # list(combinations(range(len(split_indices)), 2))
    W = []
    pair_scores = []

    # Graph of paired splits
    pairs = []
    W = []
    visited = set()

    crossing_graph = nx.Graph()

    offset_shape = clip.offset(
        Sd.shape, fskel.ds * 2
    )  # Magnificat -> ds is not sufficient

    glue_paths = []
    glue_paths_sets = []

    Sd.crossing_connected_branch_keys = set()

    debug_print("%d potential combinations" % len(combs))

    glue = set()
    
    for si, sj in combs:
        split_i = splits[si]
        split_j = splits[sj]
        
        # Must be same group
        if split_groups[si] != split_groups[sj]:  
            continue
        # Can't share concavity
        if set(si) & set(sj):
            continue

        a1, a2 = splits_association(Sd, H, si, sj, offset_shape)
        w = a1 * a2  # <- used for prioritization

        if w >= cfg.crossing_association:
            crossing_graph.add_edge(si, sj, weight=w)

            pairs.append((si, sj))
            W.append(w)
            visited.add(pair(si, sj))

            try:
                path = nx.shortest_path(MA, split_i.fork, split_j.fork)
                glue |= set(path)
            except nx.NetworkXNoPath:
                pdb.set_trace()
                print("Could not create path")
        # endif
    # endfor split combs
    
    # exterior splits, do not have a protruding branch covered by glue
    split_protruding = {}
    exterior_splits = set()
    for si in crossing_graph.nodes():
        split = splits[si]
        P = set(split.protruding)
        split_protruding[si] = P
        if P - glue:
            exterior_splits.add(si)
            
    # Test all combination of splits that have degree 1 in the crossing graph
    # or are exterior
    end_splits = [si for si in crossing_graph.nodes() 
                  if crossing_graph.degree(si)==1 or si in exterior_splits]
    weights = []
    paths = []
    pairs = []
    for si, sj in combinations(end_splits, 2):
        if si & sj:
            # Again, two end splits sharing a concavity are invalid
            # this can happen still, see for example hanzi 27071
            continue 
        if nx.has_path(crossing_graph, si, sj):
            path = nx.shortest_path(crossing_graph, si, sj)
            w = 1.0
            for sa, sb in zip(path, path[1:]):
                w *= crossing_graph.get_edge_data(sa, sb)["weight"]
            weights.append(w)
            pairs.append((si, sj))
            paths.append(path)

    # Sort by decreasing good continuation
    I = np.argsort(weights)[::-1]
    pairs = [pairs[i] for i in I]
    paths = [paths[i] for i in I]
    weights = [weights[i] for i in I]
    discarded = set()
    parsed_forks = set()

    Sd.crossing_glue = set()
    Sd.crossing_branches = set()

    debug_print("%d potential pairs" % len(pairs))

    crossings = []
    crossing_branch_paths = []

    for i, (si, sj) in enumerate(pairs):
        # Check if nested, that is if protruding branch is covered from
        # a previously identified crossing path
        if not split_protruding[si] - Sd.crossing_glue:
            continue
        if not split_protruding[sj] - Sd.crossing_glue:
            continue
        # Check if splits already part of a crossing
        passed = False
        for s in paths[i]:
            if s in paired:
                passed = True
                break
        if passed:
            continue

        # we have a crossing
        split_i = splits[si]
        split_j = splits[sj]
        hermite_i = split_i.hermite_pair_flow
        hermite_j = split_j.hermite_pair_flow
        
        for s in paths[i]:
            add_pair(s)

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

        for branch_i in A[:1]:
            for branch_j in B[:1]:
                branches = Sd.paths.branch_path(branch_i, branch_j)[1:-1]
                path = sum(branches, [])
                glue_paths.append(path)
                glue |= set(path)
                branches = reorient_branch_sequence(branches, branch_i[0])
                branch_paths.append(branches)

                # path = nx.shortest_path(MA, branch_i[0], branch_j[0])
                # glue |= set(path)
                # # for va in split_i.intersection_verts:
                # #     for vb in split_j.intersection_verts:
                # #         glue_paths.append(nx.shortest_path(MA, va, vb))
                # glue_paths.append(path)
                # branches = []
                # for branch in Sd.branches:
                #     if not (set(branch) - glue):
                #         branches.append(branch)
                # branch_paths.append(reorient_branch_sequence(branches, branch_i[0]))
            # endfor
        # endfor

        branch_path_ids = set()
        for branch_path in branch_paths:
            for branch in branch_path:
                # Sd.grouper.multitrace(branch)
                branch_path_ids.add(BID(branch))
                # Marke the branches along path also
                # Sd.crossing_branches.add(fs.branch_key(branch))
                # Sd.crossing_branches.add(fs.branch_key(branch[::-1]))
            # endfor
        # endfor

        branch_path = branch_paths[
            0
        ]  # [Sd.paths.branches[bid] for bid in branch_path_ids]
        crossing_branch_paths.append(branch_path)
        # Sd.grouper.group(A + branch_path + B)

        crossing_output = {}
        create_crossing_path(Sd, A, B, split_i, split_j, branch_path, crossing_output)

        # connect opposite branches

        Sd.crossing_glue |= glue

        connection = Connection(A=A, B=B, hermite_a=hermite_i, hermite_b=hermite_j, glue=glue)
        # glue_id=glue_id)
        connections[pair(si, sj)] = connection
        for br in A + B:
            Sd.crossing_connected_branch_keys.add(fs.branch_key(br))

        # discard any split (globally) in the way between a crossing pair
        for a, b in H.edges():
            s = pair(a, b)
            # for path in glue_paths :
            #     ins, _ = split_branch_intersections(fskel, path, a, b, do_endpoint=False)
            #     if ins:
            #         discarded.add(s)
            #         break

            split = splits[s]
            if split.protruding[1] in glue:
                discarded.add(s)
        # endfor

        # this one is actually just used to mark the forks as parsed
        # connect in stroke graph and store glue and forks
        forks = set()

        for ba in A:
            for bb in B:  # splits[split_j].branches:
                forks.add(ba[0])
                forks.add(bb[0])

        disqualified_branches = []
        if len(A) > 1:
            disqualified_branches += A[1:]
        if len(B) > 1:
            disqualified_branches += B[1:]

        # Inferred edges
        inferred_1 = pair(
            splits[si].C[0], splits[sj].C[1]
        )  # [hermite_i[0], hermite_j[1]]
        inferred_2 = pair(
            splits[si].C[1], splits[sj].C[0]
        )  # pair2 = [hermite_i[1], hermite_j[0]]

        # discarded.add(inferred_1)
        # discarded.add(inferred_2)

        C = set(list(si) + list(sj))
        jun = Junction(
            forks=list(forks),
            kind="crossing",
            glue_nodes=glue,
            branch=[],
            C=C,
            data={
                "splits": [si, sj],
                "inferred": pair(inferred_1, inferred_2),
                "key": pair(si, sj),
                "disqualified": disqualified_branches,
                "crossing_path": glue_paths[0],
            },
        )  # [a, b])) #hack
        #
        crossing_output['jun'] = jun
        output['junctions'][pair(A[0][0], B[0][0])] = dict(crossing=crossing_output)

        crossings.append(jun)
        for b in disqualified_branches:
            Sd.disqualified_branches.add(BID(b))  # [BID(b)] = b
        Sd.junctions.append(jun)

    # endfor split pairs
    Sd.crossings = crossings

    # Discard
    discarded |= paired
    for a, b in discarded:
        remove_edge_safe(H, a, b)
    # endfor

    # # # # Group opposite branches if only one split is present
    # for jun, branch_path in zip(crossings, branch_paths):
    #     sa, sb = jun.data['inferred']
    #     si, sj = jun.data['splits']
    #     con = connections[pair(si, sj)]

    #     has_a = H.has_edge(*sa)
    #     has_b = H.has_edge(*sb)
    #     if has_a != has_b:
    #         ids = set([BID(br) for br in branch_path])
    #         ids |= set([BID(br) for br in con.A])
    #         ids |= set([BID(br) for br in con.B])

    #         forks = jun.forks
    #         branches = []
    #         for f in forks:
    #             incident = fork_incident_branches(Sd, f)
    #             branches += [b for b in incident if BID(b) not in ids]
    #         if len(branches) > 1:
    #             combs = combinations(branches, 2)
    #             for ba, bb in combs:
    #                 Sd.grouper.group([ba] + branch_path + [bb])

    #             remove_edge_safe(H, *sa)
    #             remove_edge_safe(H, *sb)


# endf

def sort_forks_by_depth(Sd, forks):
    MA = Sd.MA
    return sort_nodes_deepest_first(MA, forks)
# endf

def get_locally_convex_concavities(Sd, split):
    fskel = Sd.fskel

    a, b = split.C
    hpair = split.hermite_pair_side # find_concavity_pair_side_hermite_pairs(fskel, a, b)
    midp = (hpair[0][0] + hpair[1][0])/2

    hpair_perp = split.hermite_pair_flow #find_concavity_pair_side_hermite_pairs(fskel, a, b)
    d = geom.perp(geom.normalize(fskel.feature_point(a) - fskel.feature_point(b)))
    f = split.flow_dir
    db = branch_protruding_direction(Sd, split.protruding, split.C)#!/usr/bin/env python
    
    if np.dot(f, d) < 0:
        d = -d
    convex = set()

    for i in range(2):
        d = hpair[i][1] #_perp[i][1]
        th = abs(geom.angle_between(d, db)) #hpair[i][1]))
        if th > geom.radians(90 - 30): #cfg.locally_convex_thresh):
            convex.add(split.C[i])
    return convex
# endf

# def get_locally_convex_concavities(Sd, split):
#     fskel = Sd.fskel

#     a, b = split.C
#     hpair = find_concavity_pair_side_hermite_pairs(fskel, a, b)
#     #
#     #f = branch_protruding_direction(Sd, split.protruding, C=split.C)
#     f = split.flow_dir
#     n = geom.perp(geom.normalize(hpair[0][0] - hpair[1][0]))  #geom.normalize(fskel.feature_point(a) - fskel.feature_point(b)))
#     convex = set()


#     for i in range(2):
#         v = (np.dot(hpair[i][1], n)*np.dot(n, f))/abs(np.dot(n, f))
#         if v < np.sin(cfg.locally_convex_thresh): #abs(v)
#             convex.add(split.C[i])
#     return convex
# #endf


def concavity_influence(Sd, c, pos):
    return Sd.fskel.concavity_influence(c, pos)

def get_prioritized_fork_data(Sd, H, visited):
    MA = Sd.MA
    fskel = Sd.fskel
    features = Sd.fskel.features
    disks = MA.graph["disks"]
    forks = [
        n
        for n in MA.nodes()
        if (MA.degree(n) > 2)
        and (n not in visited)
        and (not Sd.paths.is_fork_fully_grouped(Sd, n))
    ]
    splits = Sd.splits

    if not forks:
        return {}

    # Split saliencies
    fork_rec = set(forks)
    split_keys = {f: [] for f in forks}
    split_scores = {f: [] for f in forks}

    for a, b in H.edges():
        split = splits[pair(a, b)]
        if split.fork in fork_rec:
            split_keys[split.fork].append(pair(a, b))

    for f in forks:
        if split_keys[f]:
            # if f==607:
            #     brk()
            split_scores[f] = [
                split_score(Sd, splits[pair(a, b)]) for a, b in split_keys[f]
                #features[a].saliency + features[b].saliency for a, b in split_keys[f]
            ]

    # Fork pies and branch saliencies for each fork
    pies = {}
    branch_saliencies = {f: [] for f in forks}
    #with perf_timer('Fork pies and saliency') as tt:
    for f in forks:
        pie = Sd.fork_pies[f] #Sd.fork_pie(f)  # fs.ForkPie(Sd.fskel, f)
        pies[f] = pie
        for branch in pie.incident_branches:
            branch_saliencies[f].append(branch_saliency_segmentation(Sd, branch)[0])

    # Concavities for each fork and concavity significance (saliency*influence)
    concavities = {f: [] for f in forks}
    concavity_significances = {f: [] for f in forks}
    for f in forks:
        C = Sd.fork_concavities(f)
        if f in split_keys:
            for a, b in split_keys[f]:
                C.add(a)
                C.add(b)
        pie = pies[f]
        for c in C:
            if H.has_node(c):
                concavities[f].append(c)

                if cfg.use_ligature_influence_point:
                    branch = pie.get_feature_opposite_branch(c)
                    p = branch_first_non_ligature_point(Sd, branch, C)
                    concavity_significances[f].append(
                        concavity_influence(Sd, c, p) * features[c].saliency
                    )
                else:
                    concavity_significances[f].append(
                        concavity_influence(Sd, c, disks[f].center)
                        * features[c].saliency
                    )

    # Prioritization based on split saliency or concavity significance + branch saliency
    scores = []
    for f in forks:
        score = np.min(branch_saliencies[f])*cfg.branch_saliency_weight
        if split_scores[f]:
            score += np.max([s for s in split_scores[f]])
        elif concavities[f]:
            score += np.max([features[c].saliency for c in concavities[f]]) # concavity_significances[f])
            
        scores.append(score)
        # score = 0
        
        # score += np.sum(branch_saliencies[f])
        # score += np.sum([features[c].saliency for c in concavities[f]]) # concavity_significances[f])
        # scores.append(score)

    fork = forks[np.argmax(scores)]

    return {
        "fork": fork,
        "split_keys": split_keys[fork],
        "split_saliencies": [s for s in split_scores[fork]],
        "concavities": concavities[fork],
        "significances": concavity_significances[fork],
        "branch_saliencies": branch_saliencies[fork],
        "pie": pies[fork],
    }



def branch_to_path(Sd, branch):
    disks = Sd.MA.graph["disks"]
    return [[disks[n].center, disks[n].r, n] for n in branch]
# endf


def lerp(a, b, t):
    return a + t * (b - a)


def linear_path(p1, p2, T):
    return np.array([p1 + (p2 - p1) * t for t in T]).T


def straighten_segment(seg):
    n = len(seg)
    return [
        PathDisk(lerp(seg[0].p, seg[-1].p, t), lerp(seg[0].r, seg[-1].r, t), seg[i].n)
        for i, t in enumerate(np.linspace(0, 1, n))
    ]


def subdivide(X, subd_weight=0.5):
    X = X.T
    Y = [X[0]]
    w = [1.0]
    for a, b in zip(X, X[1:]):
        Y.append(a + (b - a) * 0.5)
        w.append(subd_weight)
        Y.append(b)
        w.append(1.0)

    return np.array(Y).T, np.array(w)


def sample_segment(seg, ds, smooth_k=0, weight_pow=1):
    X = np.array([p.p for p in seg]).T
    X = np.vstack([X, [p.r for p in seg]])
    # Uniform sampling is necessary to get decent smoothing
    X = geom.uniform_sample(X, ds)
    n = X.shape[1]  # int(geom.chord_length(X[:2,:])/ds) # #
    w = None
    # w = [p.w**weight_pow for p in seg]
    # n = int(geom.chord_length(X) / ds)
    if n > 3:
        X = geom.smoothing_spline(n, X, smooth_k=smooth_k, w=w)
    samples = [PathDisk(x[:2], x[2], None) for x in X.T]
    return samples


def adjust_compound_segment(Sd, protruding_seg, split):
    a, b = split.C
    pa, pb = Sd.fskel.feature_point(a), Sd.fskel.feature_point(b)
    protruding_seg[0].p = (pa + pb) / 2
    protruding_seg[0].r = geom.distance(pa, pb) / 2
    _, tip = get_tips(Sd, split.branches)
    protruding_seg[-1].p = tip
    protruding_seg[-1].r = protruding_seg[0].r
    protruding_seg = straighten_segment(protruding_seg)
    return protruding_seg


def adjust_crossing_path(Sd, seg_i, path, seg_j, split_i, split_j, output={}):
    disks = Sd.MA.graph["disks"]

    if len(split_i.branches) > 1:
        seg_i = adjust_compound_segment(Sd, seg_i, split_i)
    if len(split_j.branches) > 1:
        seg_j = adjust_compound_segment(Sd, seg_j, split_j)

    C = set(split_i.C) | set(split_j.C)
    seg_i, path, seg_j, _ = adjust_continuous_segments(
        Sd, seg_i, seg_j, C, C, intermediate_segments=path, output=output)

    return seg_i, path, seg_j

def reorient_anchor_pair(Sd, p1, p2):
    disks = Sd.MA.graph["disks"]
    points = Sd.MA.graph['points']
    midp = (points[p1[0]] +
            points[p1[1]] +
            points[p2[0]] +
            points[p2[1]])/4
    mid1 = (points[p1[0]] +
            points[p1[1]])/2
    mid2 = (points[p2[0]] +
            points[p2[1]])/2
    leftof1 = geom.left_of(points[p1[0]], mid1, midp)
    leftof2 = geom.left_of(points[p2[0]], midp, mid2)
    if leftof1 != leftof2:
        p2 = p2[::-1]
    return p1, p2


def add_adjustment(output, ligl, ligr, nonligl, nonligr, hpl, hpr, segs, Pgap, Rgap):
    if not 'adjustments' in output:
        output['adjustments'] = []
    output['adjustments'].append(dict(ligl=copy.deepcopy(ligl),
                                      ligr=copy.deepcopy(ligr),
                                      nonligl=copy.deepcopy(nonligl),
                                      nonligr=copy.deepcopy(nonligr),
                                      hpl=hpl, hpr=hpr,
                                      segs=copy.deepcopy(segs),
                                      Pgap=Pgap,
                                      Rgap=Rgap
    ))

def adjust_continuous_segments( Sd, seg_left, seg_right, C_left, C_right, subd=40,
                              straighten_end=False, intermediate_segments=[], concavity_tangents=[],
                              end_radius=None, debug_draw=False, consider_forks_l=False, consider_forks_r=False, output={}, output_tangents=[]):
    disks = Sd.MA.graph["disks"]
    points = Sd.MA.graph['points']

    ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(Sd, seg_left, C_left, consider_forks=consider_forks_l)
    ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(Sd, seg_right, C_right, consider_forks=consider_forks_r)
    output_tangents.append((tl, tr))

    # if concavity_tangents:
    #     if concavity_tangents[0] is not None:
    #         tl = concavity_tangents[0]
    #     if concavity_tangents[1] is not None:
    #         tr = concavity_tangents[1]
    # output['ligl'] = ligl
    # output['ligr'] = ligr
    # output['nonligl'] = nonligl
    # output['nonligr'] = nonligr
    # output['hpl'] = (pl, tl)
    # output['hpr'] = (pr, tr)

    #if debug_draw:
    if cfg.debug_plot_level==1:
        cycle = plut.ColorCycle(dp.style.alternate_colors)
        plut.stroke_poly(segment_to_poly(seg_left), cycle.next(), closed=False, linewidth=dp.style.lw_medium)
        for seg in intermediate_segments:
            plut.stroke_poly(segment_to_poly(seg), cycle.next(), closed=False, linewidth=dp.style.lw_medium)
        plut.stroke_poly(segment_to_poly(seg_right), cycle.next(), closed=False, linewidth=dp.style.lw_medium)

        plut.stroke_poly(segment_to_poly(ligl), dp.style.color_ligature, closed=False, linewidth=dp.style.lw_thick)
        plut.stroke_poly(segment_to_poly(ligr), dp.style.color_ligature, closed=False, linewidth=dp.style.lw_thick)
        for seg in intermediate_segments:
            plut.stroke_poly(segment_to_poly(seg), dp.style.color_ligature, closed=False, linewidth=dp.style.lw_medium, linestyle=':')
        plut.stroke_circle(disks[nonligl[0].n].center, disks[nonligl[0].n].r, dp.style.color_disk, linewidth=dp.style.lw_thin)
        plut.stroke_circle(disks[nonligr[0].n].center, disks[nonligr[0].n].r, dp.style.color_disk, linewidth=dp.style.lw_thin)
        fs.draw_tangent(pl, tl, plut.colors.cyan, dp.style.len_tangent, linewidth=dp.style.lw_medium)
        fs.draw_tangent(pr, tr, plut.colors.cyan, dp.style.len_tangent, linewidth=dp.style.lw_medium)


    branch_association = hermite_association(Sd, pl, tl, pr, tr)

    # always cosider first point of non ligature
    ligl.append(nonligl[0])
    ligr.append(nonligr[0])

    # nl, pl, tl = branch_protruding_hermite_point(Sd, branch_left, C, consider_fork=True, get_non_ligature=True)
    # nr, pr, tr = branch_protruding_hermite_point(Sd, branch_right, C, consider_fork=True, get_non_ligature=True)

    # fs.draw_tangent(pl, -tl, zorder=1000)
    # fs.draw_tangent(pr, tr, zorder=1000)

    path = [seg_left] + intermediate_segments + [seg_right]
    path = [Sd.paths.original_segment(seg) for seg in path]

    seg_left = copy.deepcopy(seg_left)
    seg_right = copy.deepcopy(seg_right)
    intermediate = [copy.deepcopy(seg) for seg in intermediate_segments]

    t = np.linspace(0, 1, subd)
    l = geom.distance(pl, pr)

    if len(intermediate):
        nlig = len(ligl) + len(ligr) + sum([len(seg) for seg in intermediate])
        nlig -= 1 + len(intermediate)
    else:
        nlig = len(ligl) + len(ligr) - 1  # Shared point

    if nlig > 2:

        # sample ligature
        t = np.linspace(0, 1, nlig)

        if len(nonligl) < 2 or len(nonligr) < 2:
            Pgap = [pl + (pr - pl) * t_i for t_i in t]
        else:
            #Pgap = list(geom.cubic_hermite(pl, -tl * l, pr, tr * l, t).T)
            Pgap = list(es.transition_clothoid(pl, -tl, pr, tr, nlig).T)


        Rgap = list(lerp(nonligl[0].r, nonligr[0].r, t))

        # output['Pgap'] = Pgap
        # output['Rgap'] = Rgap

        # adjust left segment (flipped with respect to gap)
        nl = len(ligl)
        Pl = Pgap[:nl][::-1]
        Rl = Rgap[:nl][::-1]
        for i in range(nl):
            seg_left[i].p = Pl[i]
            seg_left[i].r = Rl[i]
            seg_left[i].w = cfg.adjusted_weight

        # adjust intermediate segments
        k = nl - 1
        for seg in intermediate:
            for i in range(len(seg)):
                seg[i].p = Pgap[k + i]
                seg[i].r = Rgap[k + i]
                seg[i].w = cfg.adjusted_weight

            k += len(seg) - 1

        # adjust right segment (note that segments still share one vertex)
        nr = len(ligr)
        Pr = Pgap[-nr:]
        Rr = Rgap[-nr:]
        if len(Pr) != nr:
            pdb.set_trace()
        for i in range(nr):
            seg_right[i].p = Pr[i]
            seg_right[i].r = Rr[i]
    else:
        Pgap = []
        Rgap = []

    if straighten_end:
        a = len(ligr)
        seg_right[a:] = straighten_segment(seg_right[a:])

    # Add information to debug output record
    add_adjustment(output, ligl, ligr, nonligl, nonligr, (pl, tl), (pr, tr), path, Pgap, Rgap)

    if cfg.debug_plot_level==2:
        cycle = plut.ColorCycle(dp.style.alternate_colors)
        draw_path_segment(Sd, seg_left, cycle.next(), linewidth=dp.style.lw_thick, alpha=1, disk_color=dp.style.color_disk, disk_alpha=0.5, sample=False)
        for seg in intermediate:
            draw_path_segment(Sd, seg, cycle.next(), linewidth=dp.style.lw_thick, alpha=1, disk_color=dp.style.color_disk, disk_alpha=0.5, sample=False)
        draw_path_segment(Sd, seg_right, cycle.next(), linewidth=dp.style.lw_thick, alpha=1, disk_color=dp.style.color_disk, disk_alpha=0.5, sample=False)

        plut.stroke_poly(segment_to_poly(ligl), dp.style.color_ligature, closed=False, linewidth=dp.style.lw_thick)
        plut.stroke_poly(segment_to_poly(ligr), dp.style.color_ligature, closed=False, linewidth=dp.style.lw_thick)
        for seg in intermediate_segments:
            plut.stroke_poly(segment_to_poly(seg), dp.style.color_ligature, closed=False, linewidth=dp.style.lw_medium, linestyle=':')
        plut.stroke_circle(disks[nonligl[0].n].center, disks[nonligl[0].n].r, dp.style.color_disk, linewidth=dp.style.lw_thin)
        plut.stroke_circle(disks[nonligr[0].n].center, disks[nonligr[0].n].r, dp.style.color_disk, linewidth=dp.style.lw_thin)
        fs.draw_tangent(pl, tl, plut.colors.cyan, dp.style.len_tangent, linewidth=dp.style.lw_medium)
        fs.draw_tangent(pr, tr, plut.colors.cyan, dp.style.len_tangent, linewidth=dp.style.lw_medium)


    # Times New Roman Bold (Y-junction instead of T, well it is a corner case...)
    # p1, p2 = reorient_anchor_pair(Sd, disks[ligl[-1].n].anchors, disks[ligr[-1].n].anchors)
    # alpha1 = hermite_association(Sd, points[p1[0]], tl, points[p2[0]], tr)
    # alpha2 = hermite_association(Sd, points[p1[1]], tl, points[p2[1]], tr)
    # branch_association = alpha1*alpha2

    if intermediate:
        return seg_left, intermediate, seg_right, branch_association

    return seg_left, seg_right, branch_association

def adjust_incident_Y(
        Sd, seg_left, seg_right, C_left, C_right, end_radius=None, output={}):
    disks = Sd.MA.graph["disks"]
    points = Sd.MA.graph['points']

    ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(Sd, seg_left, C_left, consider_forks=True)
    ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(Sd, seg_right, C_right, consider_forks=True)
    # if concavity_tangents:
    #     if concavity_tangents[0] is not None:
    #         tl = concavity_tangents[0]
    #     if concavity_tangents[1] is not None:
    #         tr = concavity_tangents[1]
    if end_radius is not None:
        r = end_radius
    else:
        r = np.min([p.r for p in ligl])

    # output['ligl'] = ligl
    # output['ligr'] = ligr
    # output['nonligl'] = nonligl
    # output['nonligr'] = nonligr
    # output['hpl'] = (pl, tl)
    # output['hpr'] = (pr, tr)
    # output['r'] = r

    if cfg.debug_plot_level==1:
        cycle = plut.ColorCycle(dp.style.alternate_colors)
        plut.stroke_poly(segment_to_poly(seg_left), cycle.next(), closed=False, linewidth=dp.style.lw_medium)

        plut.stroke_poly(segment_to_poly(seg_left), dp.style.color_ligature, closed=False, linewidth=dp.style.lw_medium)
        plut.stroke_circle(disks[nonligl[0].n].center, disks[nonligl[0].n].r, dp.style.color_disk, linewidth=dp.style.lw_thin)
        plut.stroke_circle(disks[nonligr[0].n].center, r, dp.style.color_disk, linewidth=dp.style.lw_thin)
        fs.draw_tangent(pl, tl, plut.colors.cyan, dp.style.len_tangent, linewidth=dp.style.lw_medium)
        fs.draw_tangent(pr, tr, plut.colors.cyan, dp.style.len_tangent, linewidth=dp.style.lw_medium)


    branch_association = hermite_association(Sd, pl, tl, pr, tr)

    # always cosider first point of non ligature
    ligl.append(nonligl[0])
    ligr.append(nonligr[0])

    # nl, pl, tl = branch_protruding_hermite_point(Sd, branch_left, C, consider_fork=True, get_non_ligature=True)
    # nr, pr, tr = branch_protruding_hermite_point(Sd, branch_right, C, consider_fork=True, get_non_ligature=True)

    # fs.draw_tangent(pl, -tl, zorder=1000)
    # fs.draw_tangent(pr, tr, zorder=1000)
    path = [seg_left, seg_right]

    seg_left = copy.deepcopy(seg_left)
    seg_right = copy.deepcopy(seg_right)

    nlig = len(ligl)

    if nlig > 2:
        t = np.linspace(0, 1, nlig)

        Pgap = list(es.transition_clothoid(pl, -tl, pr, tr, nlig).T)
        Rgap = list(lerp(nonligl[0].r, r, t))

        # output['Pgap'] = Pgap
        # output['Rgap'] = Rgap

        Pl = Pgap[:nlig][::-1]
        Rl = Rgap[:nlig][::-1]
        for i in range(nlig):
            seg_left[i].p = Pl[i]
            seg_left[i].r = Rl[i]
            seg_left[i].w = cfg.adjusted_weight

    else:
        Pgap, Rgap = [], []
    add_adjustment(output, ligl, ligr, nonligl, nonligr, (pl, tl), (pr, tr), path, Pgap, Rgap)

    if cfg.debug_plot_level==2:
        cycle = plut.ColorCycle(dp.style.alternate_colors)
        draw_path_segment(Sd, seg, cycle.next(), linewidth=dp.style.lw_thick, alpha=1, disk_color=dp.style.color_disk, disk_alpha=0.5, sample=False)

    return seg_left, branch_association


def adjust_incident_segment(Sd, seg, C, opposite_seg, split=None, end_radius=None, output={}, output_tangent=[]):
    disks = Sd.MA.graph["disks"]

    lig, nonlig, p, t = Sd.paths.get_ligature_and_hermite_point(Sd, seg, C)
    output_tangent.append(t)

    if not lig:
        lig = nonlig[:2]

    # output['lig'] = lig
    # output['nonlig'] = nonlig
    # output['hp'] = (p, t)

    intersections = []
    for a, b in zip(opposite_seg, opposite_seg[1:]):
        res, ins = geom.ray_segment_intersection(p, p - t * 10, a.p, b.p)
        if res:
            intersections.append(ins)
    # workaround, find closest line intersection
    if not intersections:
        # print('No segment intersections')

        # return None

        debug_print("No segment intersections, searching for closest line intersection")
        dists = []
        for a, b in zip(opposite_seg, opposite_seg[1:]):
            res, ins = geom.ray_line_intersection(p, p - t * 10, a.p, b.p)
            if res:
                intersections.append(ins)
                dists.append(geom.point_segment_distance(ins, a.p, b.p))
        if intersections:
            intersections = [intersections[np.argmin(dists)]]

    path = [seg]
    seg = copy.deepcopy(seg)

    if intersections:
        d = [geom.distance(ins, p) for ins in intersections]
        ins = intersections[np.argmin(d)]
        r = nonlig[0].r
        r = np.min([p.r for p in lig] + [r])
        # if split is not None:
        #     ha, hb = split.hermite_pair_side
        #     a, b = split.C
        #     pa, pb = Sd.fskel.feature_point(a), Sd.fskel.feature_point(b)
        #     r = min(r, geom.distance(pa, pb) / 2) #ha[0], hb[0]
        seg[0].p = ins
        seg[0].r = r
        if end_radius is not None:
            seg[0].r = end_radius
        seg[: len(lig)] = straighten_segment(seg[: len(lig)])

        Pgap = [np.array(p.p) for p in seg[:len(lig)] ]
        Rgap = [p.r for p in seg[:len(lig)] ]
        # output['Pgap'] = Pgap
        # output['Rgap'] = Rgap
    else:
        Pgap = []
        Rgap = []

    add_adjustment(output, lig, [], nonlig, [], (p,t), (seg[0].p, t), path, Pgap, Rgap)

    output['r'] = seg[0].r

    return seg


def debug_path_segment_raw(Sd, path):
    plt.cla()
    plut.figure(3, 3)
    Sd.fskel.draw_shape_and_skeleton()
    for p in path:
        plut.fill_circle(p.p, p.r, "r", alpha=0.5)
    plut.stroke_poly(np.array([p.p for p in path]).T, "b", closed=False)
    plut.show()


def draw_disks(disks, branches, clr="c"):
    if type(branches) == set:
        branches = [branches]
    for br in branches:
        for n in br:
            plut.fill_circle(disks[n].center, disks[n].r, clr, alpha=0.25)


def draw_path_segment(Sd, seg, clr, smooth=None, linewidth=1.0, disks=True, alpha=1,
                    disk_alpha=0.5, disk_color=None, sample=True, weight_pow=1):
    if smooth is None:
        smooth = cfg.path_sample_smooth
    if sample:
        seg = sample_segment(seg, Sd.ds, smooth, weight_pow=weight_pow)
    if disk_color is None:
        disk_color = clr
    if disks and disk_alpha>0:
        for p in seg:
            plut.stroke_circle(p.p, p.r, disk_color, linewidth=0.5, alpha=disk_alpha)
    if alpha > 0:
        plut.stroke_poly(np.array([p.p for p in seg]).T, clr, closed=False, alpha=alpha, linewidth=linewidth)

def segment_to_poly(seg):
    return np.array([p.p for p in seg]).T

def debug_path_segment(Sd, path, clr="r", smooth=None, weight_pow=1):
    plt.clf()
    plut.figure(3, 3)
    Sd.fskel.draw_shape_and_skeleton()
    draw_path_segment(Sd, path, clr, smooth, weight_pow=weight_pow)
    plut.show()


def draw_path_segments(Sd, segs, clr, linewidth=1.0, disks=True, alpha=1):
    for seg in segs:
        draw_path_segment(Sd, seg, clr, linewidth, disks, alpha)


def draw_path_segments_replace(
    Sd, segs, replacements, clr, linewidth=1.0, disks=True, alpha=1
):
    ids = set([segment_to_bid(seg) for seg in replacements])
    for seg in segs:
        if not segment_to_bid(seg) in ids:
            draw_path_segment(Sd, seg, clr, linewidth, disks, alpha)
    for seg in replacements:
        draw_path_segment(Sd, seg, clr, linewidth, disks, alpha)
        # self.draw_path_segment(imdraw, seg)

def get_branch_hierarchy_tips(Sd, branch):
    MA = Sd.MA

    avoid_nodes = set()
    avoid_edges = set()
    fork = branch[0]
    endfork = branch[-1]
    
    for jun in Sd.junctions:
        if not is_t_type(jun):
            continue
        # if endfork in jun.forks:
        #     return branch

        # if fork in jun.forks:  # or not is_t_type(jun):
        #     return [endfork]

        pr = jun.data["protruding_branch"]
        avoid_nodes.add(pr[1])
        avoid_edges.add((pr[1], pr[0]))
        
    nodes = traverse_directed_nodes(Sd.MA, branch[0], branch[1], avoid_edges=avoid_edges)
    tips = [n for n in nodes if MA.degree(n) == 1 or n in avoid_nodes]
    return tips


def get_tips(Sd, branches):
    MA = Sd.MA
    disks = MA.graph["disks"]

    P = []
    for branch in branches:
        tips = get_branch_hierarchy_tips(Sd, branch)
        tips = sorted(
            tips, key=lambda n: -geom.distance(disks[n].center, disks[branch[0]].center)
        )
        if tips:
            ptip = np.mean([disks[t].center for t in tips], axis=0)
        else:
            ptip = disks[branch[-1]].center
        P.append(ptip)

    return P, np.mean(P, axis=0)


def sort_ccw(pts):
    cenp = np.mean(pts, axis=0)

    theta = np.zeros(len(pts))
    theta = [np.arctan2(*((p - cenp)[::-1])) + np.pi for p in pts]
    I = np.argsort(theta)
    return [pts[i] for i in I]

def disqualify_hierarchy(Sd, seg, branches, output={}):
    Sd.paths.disqualify(seg, branches)

    for b in branches:
        Sd.morphological_tips.add(b[-1])
        Sd.disqualified_branches.add(BID(b))


        # disqualified = [b]

        # # HANZI 28342 won't work with this, need to always disqualify hierarchy
        # # Other cases?
        # # if b[-1] in Sd.junction_map:
        # #     Sd.paths.disqualify(seg, disqualified)
        # #     continue

        # bids = traverse_disqualified_branches(Sd, b, Sd.branches)

        # for bid in bids:
        #     Sd.disqualified_branches.add(bid)
        #     br = Sd.paths.branches[bid]
        #     Sd.morphological_tips.add(br[0])
        #     Sd.morphological_tips.add(br[-1])  # HACK
        #     disqualified.append(Sd.paths.branches[bid])

        # Sd.paths.disqualify(seg, disqualified)
        # if 'disqualified' in output:
        #     output['disqualified'] += disqualified

ImScore = namedtuple("Score", "cover concave alpha")
# loscore = ImScore(-1, 0, 0)
loscore = ImScore(0, 0, 0)

def debug_image(im):
    plt.cla()
    plut.figure(4,4)
    plt.imshow(im, cmap='viridis')
    plut.show()

def distance_transform_exp(im, sigma):
    edgemap = 255 - cv2.Canny(im, 200, 255)
    dim = np.exp(-(1./sigma)*cv2.distanceTransform(edgemap, cv2.DIST_L2, 5))
    return dim

def compute_chamfer_score(rast, dist, segs):
    visited = np.zeros_like(dist).astype(int)
    n = 0
    d = 0.0
    if not segs:
        return 1
    for seg in segs:
        P = geom.affine_mul(rast.mat, seg).T
        for p in P:
            j, i = p.astype(int)
            if not visited[i,j]:
                #d += dist[i,j]
                d += dist[i,j]**2
                visited[i,j] = 1
                n += 1

    return (1./3) * np.sqrt(d/n)
    return d/n

def compute_shape_score(rast, im, segs):
    ''' This is based on the conventional chamfer distance, but oriented chamfer distance should be better,
    and possibly avoid the need for considering a good continuation score.
    '''
    dist = distance_transform_exp(im, cfg.distance_falloff)
    # brk()
    return compute_chamfer_score(rast, dist, segs)

def compute_score(rast, im1, im2, segs, alpha, weight=1):
    score_cover = rast.score(im1, im2, recall) * weight
    score_shape = compute_shape_score(rast, np.array(im2[0]), segs)

    return ImScore(score_cover, score_shape, alpha)

def update_segment_in_hierarchy(seg, segments_and_hierarchy):
    segments_and_hierarchy[0][0] = seg

def average_segment_radius(segs):
    # Not consistent across junctions
    R = sum([[p.r for p in seg] for seg in segs], [])
    return np.median(R) # Was mean

def average_branch_radius(Sd, incident_branches):
    # Not reliable for thin/thick combos
    # Note that fork is not reliable eiether for skewed elbows
    nodes = sum(incident_branches, [])
    disks = Sd.MA.graph['disks']
    return np.median([disks[n].r for n in nodes])

def average_concavity_distance(Sd, fork, C):
    if not C:
        return 0
    dists = []
    disks = Sd.MA.graph['disks']
    for c in C:
        dists.append(geom.distance(disks[fork].center, Sd.fskel.feature_point(c)))
    return np.mean(dists)


def blunt_tip(rast, fork, pie, saliency, c, forkC, splits, output={}):
    Sd = rast.Sd
    disks = Sd.MA.graph["disks"]
    points = Sd.MA.graph["points"]
    branches = pie.incident_branches
    I = np.argsort(saliency)[::-1]
    branches = [branches[i] for i in I]
    branch = branches[0]  # I[0]]
    disqualified = branches[1:]  # [branches[i] for i in I[1:]]

    tips, tip = get_tips(Sd, disqualified)

    segments_and_hierarchy = [
        Sd.paths.get_branch_segment_and_hierarchy(branch, output=output) for branch in branches
    ]
    nodes = set.union(*[s[-1] for s in segments_and_hierarchy])
    for b in disqualified:
        nodes |= set(traverse_without_T_junctions(Sd, b))

    seg = segments_and_hierarchy[0][0][0]  # Sd.paths.get_branch_segment(branch)
    _, _, pf, tf = Sd.paths.get_ligature_and_hermite_point(Sd, seg)


    pold = seg[0].p

    dists = []
    for p in tips:
        dists.append(geom.point_line_distance(p, seg[0].p, tip))

    seg[0].r = min(np.mean(dists), Sd.max_radius)
    seg[0].p = tip

    output['tips'] = tips
    output['tip'] = tip
    output['hp'] = (pf, tf)
    output['r'] = seg[0].r

    im1 = rast.create_image()
    im2 = rast.create_image()
    rast.draw_disks(im1, nodes)  # pie.incident_branches)

    path = Sd.paths.path_with_replacements(segments_and_hierarchy[0][0], [seg])
    rast.draw_path_segment(im2, path, output)

    alpha = hermite_association(Sd, pf, tf, tip, geom.normalize(tip - pf))

    if cfg.debug_plot_level == 1:
        for p in tips:
            plut.fill_circle(p, 15, plut.colors.cyan)
            q = geom.project(p, pold, tip)
            #plut.fill_circle(q, 15, 'r')
            plut.draw_line(p, q, 'r', linestyle=':')
        plut.stroke_circle(seg[0].p, seg[0].r, dp.style.color_disk, linewidth=dp.style.lw_thin)
        fs.draw_tangent(pf, tf, plut.colors.cyan, dp.style.len_tangent, linewidth=dp.style.lw_medium)
        fs.draw_tangent(tip, geom.normalize(tip - pf), plut.colors.cyan, dp.style.len_tangent, linewidth=dp.style.lw_medium)

    output['support'] = local_outline_segments(Sd, rast, im1, [branch], local_outline_concavities(Sd, forkC, fork)) # branches, forkC)

    score = compute_score(rast, im1, im2, output['support'], alpha, weight=1)
    # score = ImScore(rast.score(im1, im2, imc, fbeta_score(cfg.morphological_beta)), alpha*cfg.morpho_association_weight)

    if rast.debug_draw:
        plt.cla()
        plut.figure(3, 3)
        plt.title("blunt: %s" % str(score))
        Sd.draw_shape_and_skeleton()
        draw_disks(disks, nodes)  # branches)
        # draw_disks(disks, [branch], 'r')
        draw_path_segments(Sd, segments_and_hierarchy[0][0], "r")

        if not extend_blunt:
            plut.fill_poly(tips, "r")
        #
        plut.show()

    output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path], score=score, rast=rast)

    if rast.draw_errors:
        # plt.title('blunt: %.3f'%score)
        rast.draw_bitmap_sim(im1, im2, output['support'], [path])

    return (
        score,
        Junction(
            forks=[fork],
            kind="blunt",
            glue_nodes=[fork],
            branch=branch,
            C=set(),
            data={
                "branches": disqualified,
                "disqualified": get_disqualified_hierarchy(Sd, disqualified),
                "max_saliency": np.max(saliency),
            },
        ),
        {"seg": seg},
        "blunt",
    )


def null_junction(rast, fork, pie, saliency, c, forkC, splits, output={}):
    if type(rast) == StrokeDecomposition:
        Sd = rast
        rast = None
    else:
        Sd = rast.Sd
    disks = Sd.MA.graph["disks"]
    branches = pie.incident_branches
    I = np.argsort(saliency)
    branches = [branches[i] for i in I]
    other_branches = branches[1:]  # [branches[i] for i in I[1:]]

    segments_and_hierarchy = [
        Sd.paths.get_branch_segment_and_hierarchy(branch, output=output) for branch in branches
    ]
    segments = [copy.deepcopy(s[0][0]) for s in segments_and_hierarchy[1:]]

    nodes = set.union(*[s[-1] for s in segments_and_hierarchy])
    nodes |= set(traverse_without_T_junctions(Sd, branches[0]))

    ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(
        Sd, segments[0], forkC, consider_forks=True
    )

    ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(
        Sd, segments[1], forkC, consider_forks=True
    )

    for i, p in enumerate(ligl):
        segments[0][i].w = cfg.adjusted_weight
    for i, p in enumerate(ligr):
        segments[1][i].w = cfg.adjusted_weight

    merged = merge_segment_pair(*segments)

    # # For scoring
    # if c is not None:
    #     root_key = [fs.branch_key(br) for br in branches
    #             if pie.is_feature_in_opposite_sector(c, br)][0]
    #     if (fs.branch_key(branches[0]) != root_key):
    #         c = None


    path = Sd.paths.path_with_replacements(
        segments_and_hierarchy[1][0][::-1] + segments_and_hierarchy[2][0], segments
    )


    # for s in segments_and_hierarchy[1:]:
    #    rast.draw_path_segments(im2, s[0]) #merge_segment_pair(*segments))

    # bl = other_branches[0][1:]
    # if len(bl) > 2:
    #     bl = bl[1:]
    # pl, tl = branch_protruding_hermite_point(Sd, bl, forkC, consider_fork=True)  # , forkC, consider_fork=True)
    # br = other_branches[1][1:]
    # if len(br) > 2:
    #     br = br[1:]
    # pr, tr = branch_protruding_hermite_point(Sd, br, forkC, consider_fork=True)  # , forkC, consider_fork=True)
    #

    output['hpl'] = (pl, tl)
    output['hpr'] = (pr, tr)

    if rast is not None:
        im1 = rast.create_image()
        im2 = rast.create_image()
        rast.draw_disks(im1, nodes)  # pie.incident_branches)
        rast.draw_path_segment(im2, path, output)


        alpha = hermite_association(Sd, pl, tl, pr, tr)

        #output['support'] = local_outline_segments(Sd, rast, im1, branches, forkC)
        output['support'] = local_outline_segments(Sd, rast, im1, other_branches, local_outline_concavities(Sd, forkC, fork))

        score = compute_score(rast, im1, im2, output['support'], alpha, weight=1) #0.9)
        # score = ImScore(rast.score(im1, im2, imc, fbeta_score(cfg.morphological_beta)), alpha*cfg.morpho_association_weight) #cfg.null_alpha)
        if casa.is_casa_only_branch(Sd.MA, branches[0]):
            score = ImScore(10, 10, 0)
            name = "null_casa"
        else:
            name = "null"

        if rast.debug_draw:
            plt.cla()
            plut.figure(3, 3)
            plt.title("null: %s" % (str(score)))
            Sd.draw_shape_and_skeleton()
            draw_disks(disks, nodes)  # branches)
            for s in segments_and_hierarchy[1:]:
                draw_path_segments(Sd, s[0], "r")  # merge_segment_pair(*segments), 'r')
            plut.show()

        output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path], score=score, rast=rast)

        if rast.draw_errors:
            # plt.title('null: %.3f'%(score))
            rast.draw_bitmap_sim(im1, im2, output['support'], [path])
    else:
        score = ImScore(10, 10, 0)
        name = "null_casa"
    return (
        score,
        Junction(
            forks=[fork],
            kind="null",
            glue_nodes=[fork],
            branch=branches[0],
            C=set(),
            data={
                "other_branches": other_branches,
                "disqualified": get_disqualified_hierarchy(Sd, [branches[0]]),
                "max_saliency": np.max(saliency),
            },
        ),
        {"segs": segments},
        name,
    )


def merge_segment_pair(s1, s2):
    return s1[::-1][:-1] + s2


def flexure(rast, fork, pie, saliency, c, forkC, splits, output={}):
    Sd = rast.Sd
    MA = Sd.MA
    disks = MA.graph["disks"]
    points = MA.graph["points"]

    branches = pie.incident_branches
    iroot = [i for i in range(3) if pie.is_feature_in_opposite_sector(c, branches[i])][
        0
    ]
    root_branch = branches[iroot]
    other_branches = [branches[i] for i in range(3) if i != iroot]

    # Test concavity alignment
    if Sd.fskel.concavity_influence(
        c, disks[root_branch[-1]].center
    ) < Sd.fskel.influence_func(np.cos(geom.radians(60))):
        return (loscore, None, {}, "flx_align")

    if casa.is_casa_only_branch(Sd.MA, root_branch):
        return (loscore, None, {}, "flx_casa")

    segments_and_hierarchy = [
        Sd.paths.get_branch_segment_and_hierarchy(branch, output=output) for branch in branches
    ]
    nodes = set.union(*[s[-1] for s in segments_and_hierarchy])
    nodes |= set(traverse_without_T_junctions(Sd, root_branch))

    # segments = [Sd.paths.get_branch_segment(branch) for branch in other_branches]
    other_segments_and_hierarchy = [
        segments_and_hierarchy[i] for i in range(3) if i != iroot
    ]

    segments = [s[0][0] for s in other_segments_and_hierarchy]

    # TODO consider using only tip feature if present
    tip_node = root_branch[-1]

    ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(
        Sd, segments[0], [c]
    )

    ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(
        Sd, segments[1], [c]
    )

    output['ligl'] = copy.deepcopy(ligl)
    output['ligr'] = copy.deepcopy(ligr)
    output['nonligl'] = copy.deepcopy(nonligl)
    output['nonligr'] = copy.deepcopy(nonligr)

    cpos = Sd.fskel.feature_point(c)

    if not is_protruding_branch(Sd, root_branch):
        if MA.degree(root_branch[-1]) > 1:
            blunt_branches = [
                br
                for br in Sd.fork_incident_branches(root_branch[-1])
                if BID(br) != BID(root_branch)
            ]
            tips, _ = get_tips(Sd, blunt_branches)
            mid_points = [(cpos + p) / 2 for p in tips]
            if geom.distance(mid_points[1], pl) < geom.distance(mid_points[0], pl):
                mid_points = mid_points[::-1]
        else:
            mid_points = [(cpos + disks[root_branch[-1]].center) / 2] * 2
            tips = [disks[root_branch[-1]].center]
        if len(mid_points) != 2:
            brk()

        # The midpoints are not guaranteed to ge ordered alike the tangent origins
        mid = (mid_points[0] + mid_points[1])/2
        if geom.left_of(mid_points[0], cpos, mid) != geom.left_of(pl, cpos, mid):
            mid_points = mid_points[::-1]
        # Find ray intersection
        res, ins = geom.ray_intersection(pl, mid_points[0], pr, mid_points[1])
        r = None

        if res:
            output['hpl'] = (pl, tl)
            output['hpr'] = (pr, tr)
            output['tips'] = tips
            output['mid_points'] = mid_points
            output['ins'] = ins

        if cfg.debug_plot_level == 1 and res:

            plut.stroke_poly(segment_to_poly(ligl), dp.style.color_ligature, closed=False, linewidth=dp.style.lw_thick)
            plut.stroke_poly(segment_to_poly(ligr), dp.style.color_ligature, closed=False, linewidth=dp.style.lw_thick)

            for p in tips:
                plut.fill_circle(p, 15, plut.colors.cyan)
            for p in mid_points:
                plut.fill_circle(p, 15, 'r')
            plut.draw_line(pl, ins, np.ones(3)*0.5, linestyle=':')
            plut.draw_line(pr, ins, np.ones(3)*0.5, linestyle=':')
    else:
        # res, ins = geom.ray_intersection(pl, pl-tl*10, pr, pr-tr*10)
        r = np.min([disks[n].r for n in root_branch])

        res, ins = True, disks[root_branch[-1]].center
        tips = [disks[root_branch[-1]].center]
        mid_points = [ins, ins]
    # if not res and is_protruding_branch(Sd, root_branch):
    #     res, ins = True, disks[root_branch[-1]].center
    #     tips = [disks[root_branch[-1]].center]
    # res, ins = geom.ray_intersection(pl, pl-tl, pr, pr-tr)


    if res:
        tip = np.mean(tips, axis=0)

        # d = geom.normalize(tip - cpos)
        # if (np.dot(ins - tip, d) > disks[root_branch[-1]].r*2):
        #    ins = tip
        # if geom.distance(tip, ins) > disks[root_branch[-1]].r*2:
        #    ins = tip

        segments[0][0].p = ins
        segments[1][0].p = ins

        if r is None:
            if cfg.piecewise_elbows:
                segments[0][0].r = nonligl[0].r
                segments[1][0].r = nonligr[0].r
            else:
                r = max(nonligl[0].r, nonligr[0].r)
                segments[0][0].r = r
                segments[1][0].r = r
                
        else:
            segments[0][0].r = r
            segments[1][0].r = r

        output['rl'] = nonligl[0].r
        output['rr'] = nonligr[0].r

        # segments[1][0].n = fork
        if ligl:
            segments[0][: len(ligl)] = straighten_segment(segments[0][: len(ligl)])
        if ligr:
            segments[1][: len(ligr)] = straighten_segment(segments[1][: len(ligr)])

        # # Convex corner
        # dl = ins - pl
        # dr = ins - pr
        # Ql = [points[i] for i in disks[nl[0]].anchors]
        # Qr = [points[i] for i in disks[nr[0]].anchors]
        # cenp = disks[root_branch[-1]].center
        # ql = Ql[np.argmin([sidedness(pl, ins, q - pl, ins - cenp) for q in Ql])]
        # qr = Qr[np.argmin([sidedness(pr, ins, q - pr, ins - cenp) for q in Qr])]

        # res, qtip = geom.ray_intersection(ql, ql+dl, qr, qr+dr)
        # Pflex = [ql, qtip, qr, ]
        # Pflex = np.array(Pflex).T
        def create_stroke_mask(p, t, other_t, r, other_r):
            l = np.sin(geom.angle_between(t, other_t))
            a = p + t * other_r - other_t * (r / l)
            b = p + t * other_r + other_t * (r / l)
            c = b + t * r
            d = a + t * r
            return np.array([a, b, c, d]).T

        im1 = rast.create_image()
        im2 = rast.create_image()
        rast.draw_disks(im1, nodes)  # pie.incident_branches)

        path_1 = Sd.paths.path_with_replacements(
            other_segments_and_hierarchy[0][0], [segments[0]]
        )
        path_2 = Sd.paths.path_with_replacements(
            other_segments_and_hierarchy[1][0], [segments[1]]
        )

        t1 = geom.normalize(mid_points[0] - pl)
        t2 = geom.normalize(mid_points[1] - pr)
        r1 = nonligl[0].r
        r2 = nonligr[0].r

        mask = create_stroke_mask(ins, t1, t2, r1, r2)
        rast.draw_path_segment(im2, path_1, output, mask=mask)

        mask = create_stroke_mask(ins, t2, t1, r2, r1)
        rast.draw_path_segment(im2, path_2, output, mask=mask)

        alpha_l = hermite_association(
            Sd, pl, tl, ins, geom.normalize(ins - pl)
        )
        alpha_r = hermite_association(
            Sd, pr, tr, ins, geom.normalize(ins - pr)
        )

        output['ttl'] = geom.normalize(ins - pl)
        output['ttr'] = geom.normalize(ins - pr)

        if cfg.debug_plot_level == 1:
            fs.draw_tangent(pl, tl, plut.colors.cyan, dp.style.len_tangent, linewidth=dp.style.lw_medium)
            fs.draw_tangent(ins, ttl, plut.colors.cyan, dp.style.len_tangent, linewidth=dp.style.lw_medium)
            fs.draw_tangent(pr, tr, 'm', dp.style.len_tangent, linewidth=dp.style.lw_medium)
            fs.draw_tangent(ins, ttr, 'm', dp.style.len_tangent, linewidth=dp.style.lw_medium)
            plut.stroke_circle(nonligl[0].p, nonligl[0].r, dp.style.color_disk, linewidth=dp.style.lw_thin)
            plut.stroke_circle(nonligr[0].p, nonligr[0].r, dp.style.color_disk, linewidth=dp.style.lw_thin)
            

        #alpha = min(alpha_l, alpha_r)
        alpha = cfg.combined_alpha_func([alpha_l, alpha_r])

        #output['support'] = local_outline_segments(Sd, rast, im1, branches, forkC)
        output['support'] = local_outline_segments(Sd, rast, im1, pie.incident_branches, local_outline_concavities(Sd, forkC, fork))

        score = compute_score(rast, im1, im2, output['support'], alpha) #min(alpha_l, alpha_r))
        # score = ImScore(rast.score(im1, im2, imc, fbeta_score(cfg.morphological_beta)), alpha) #min(alpha_l, alpha_r)) #0)

        if rast.debug_draw:
            plt.cla()
            plut.figure(3, 3)
            plt.title("strong flexure: %s" % str(score))
            Sd.draw_shape_and_skeleton()
            draw_disks(disks, nodes)  # pie.incident_branches)
            draw_path_segments(
                Sd, other_segments_and_hierarchy[0][0], "r"
            )  # segments[0], 'r')
            draw_path_segments(
                Sd, other_segments_and_hierarchy[1][0], "b"
            )  # segments[1], 'b')
            # plut.stroke_poly(np.array([pl, ins, pr]).T, 'k', closed=False)
            # plut.fill_poly(Pflex, 'm', alpha=0.5)
            plut.show()

        output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path_1, path_2], score=score, rast=rast)

        if rast.draw_errors:
            # plt.title('strong flexure: %.3f'%score)
            rast.draw_bitmap_sim(im1, im2, output['support'], [path_1, path_2])

        return (
            score,
            Junction(
                forks=[fork],
                kind="elbow",
                glue_nodes=set([fork]),
                branch=root_branch,
                C=set([c]),
                data={
                    "other_branches": other_branches,
                    "branches": [root_branch],
                    "disqualified": get_disqualified_hierarchy(Sd, [root_branch]),
                },
            ),
            {"segs": segments},
            "elbow",
        )
    else:
        return (loscore, None, {}, "nof_i")


def any_concavity_assigned_to_sectors(pie, sectors, C):
    for i in sectors:
        for c in C:
            if pie.is_feature_in_sector(c, i):
                return True
    return False


def Y_junctions(rast, kind, fork, pie, saliency, c, forkC, splits, output={}):
    Sd = rast.Sd
    disks = Sd.MA.graph["disks"]

    branches = pie.incident_branches
    iroot = [i for i in range(3) if pie.is_feature_in_opposite_sector(c, branches[i])][
        0
    ]
    root_branch = branches[iroot]
    root_sector = pie.opposite_sectors[fs.branch_key(root_branch)]
    other_branches = [branches[i] for i in range(3) if i != iroot]
    other_sectors = [i for i in range(3) if i != root_sector]

    # root_branch = pie.incident_branches[i_root]
    # root_sector = pie.opposite_sectors[fs.branch_key(root_branch)]

    # Root must be salient
    if (branch_saliency(Sd, root_branch) < cfg.branch_saliency_thresh):
        return (loscore, None, {}, 'ny_sal')

    # Protruding direction of root, and concavity process direction must be pointing in same general direction
    if np.dot(branch_protruding_direction(Sd, root_branch, forkC), -Sd.fskel.feature_bisector(c)) < 0:
        return (loscore, None, {}, 'ny_align')

    if (
        False
        # not any_concavity_assigned_to_sectors(pie, other_sectors, forkC) and
        # not is_protruding_branch(Sd, root_branch) and
        # split is None):
    ):
        return (loscore, None, {}, "no_y_dunno")

    
    weight = 1
    # if not any_concavity_assigned_to_sectors(pie, other_sectors, forkC):
    #     weight = 0.9
    # if not any_concavity_assigned_to_sectors(pie, other_sectors, Ca):
    #    return (loscore, None, {}, 'no_y_C')
    segments_and_hierarchy = [
        Sd.paths.get_branch_segment_and_hierarchy(branch, output=output) for branch in branches
    ]
    nodes = set.union(*[s[-1] for s in segments_and_hierarchy])
    # segments = [Sd.paths.get_branch_segment(branch) for branch in other_branches]
    other_segments_and_hierarchy = [
        segments_and_hierarchy[i] for i in range(3) if i != iroot
    ]
    root_segments = segments_and_hierarchy[iroot][0]
    root_seg = segments_and_hierarchy[iroot][0][0]
    other_segs = [s[0][0] for s in other_segments_and_hierarchy]

    # root_seg = Sd.paths.get_branch_segment(root_branch)
    # other_segs = [Sd.paths.get_branch_segment(branch) for branch in other_branches]

    # Tangents for concavity
    tangents = [t for t in Sd.fskel.feature_tangents[c]]
    # order them according to branches
    dirs = [branch_protruding_direction(Sd, branch) for branch in other_branches]
    if np.dot(tangents[1], dirs[0]) > np.dot(tangents[0], dirs[0]):
        tangents = tangents[::-1]
        
    min_r = np.inf
    for branch in branches:
        min_r = min(min_r, np.min([disks[n].r for n in branch]))

    consider_fork = True

    if kind < 2:
        i = kind
        other = int(not i)

        # A branching Y-junction is never valid if the protruding branch is also separated by a split
        for split in splits:
            if (fs.branch_key(other_branches[other]) == fs.branch_key(
                split.protruding
            )):
                return (loscore, None, {}, "no_y_spl")

        # if Sd.paths.is_multitraced(root_seg):
        #   return (loscore, None, {}, 'no_y_prot_multi')

        # Still the question, only consider salient concavity?
        #output['host'] = {}
        host_seg, host_root, alpha1 = adjust_continuous_segments( Sd,
                                                                  other_segs[i], root_seg, [c], forkC,
                                                                  concavity_tangents=[tangents[i], None],
                                                                  consider_forks_r=consider_fork,
                                                                  output=output #['host']
        )  # forkC)
        host_merged = merge_segment_pair(host_seg, host_root)  # [::-1] + host_root[1:]

        if not Sd.is_crossing_branch(other_branches[other]):
            #output['prot'] = {}
            protruding_seg, alpha2 = adjust_incident_Y(Sd, other_segs[other],
                                                       root_seg, [c], forkC, end_radius=min_r,
                                                       output=output) #['prot'])
            # protruding_seg = adjust_incident_segment(
            #     Sd, other_segs[other], [c], host_merged, end_radius=min_r
            # )
        else:
            protruding_seg = other_segs[other]
            alpha2 = alpha1

        if protruding_seg is None:
            return (loscore, None, {}, "no_y_ins")

        # influence = Sd.fskel.concavity_influence(c, protruding_seg[0].p)
        # if influence < Sd.fskel.influence_func(np.cos(geom.radians(60))):
        #     return (loscore, None, {}, 'no_y_misalign')

        im1 = rast.create_image()
        im2 = rast.create_image()
        rast.draw_disks(im1, nodes)  # pie.incident_branches)
        #
        path_host = Sd.paths.path_with_replacements(
            other_segments_and_hierarchy[i][0][::-1] + root_segments,
            [host_seg, host_root],
        )
        path_prot = Sd.paths.path_with_replacements(
            other_segments_and_hierarchy[other][0], [protruding_seg]
        )

        rast.draw_path_segment(
            im2, path_host, output
        )  # sum([s[0] for s in host_segs_and_hierarchy],[]), [host_l, host_r])
        rast.draw_path_segment(im2, path_prot, output)

        output['support'] = local_outline_segments(Sd, rast, im1, branches, local_outline_concavities(Sd, forkC, fork))

        alpha = cfg.combined_alpha_func([alpha1, alpha2]) #mean
        #alpha = alpha1
        score = compute_score(rast, im1, im2, output['support'], alpha, weight=1)
        # score = ImScore(rast.score(im1, im2, imc), alpha)

        if rast.debug_draw:
            plt.cla()
            plut.figure(3, 3)
            plt.title("YT%d: %s" % (i + 1, str(score)))
            Sd.draw_shape_and_skeleton()
            draw_disks(disks, nodes)  # pie.incident_branches)
            draw_path_segments_replace(
                Sd, other_segments_and_hierarchy[i][0], [host_seg], "r"
            )  # [host_merged)
            draw_path_segments_replace(
                Sd, segments_and_hierarchy[iroot][0], [host_root], "r"
            )  # [host_merged)
            draw_path_segments_replace(
                Sd, other_segments_and_hierarchy[other][0], [protruding_seg], "b"
            )  # [host_merged)

            # draw_path_segment(Sd, host_merged, 'r')
            # draw_path_segment(Sd, protruding_seg, 'b')
            plut.show()

        output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path_host, path_prot], score=score, rast=rast)

        if rast.draw_errors:
            # plt.title('YT%d: %.3f'%(i+1, score))
            rast.draw_bitmap_sim(im1, im2, output['support'], [path_host, path_prot])

        return (
            score,
            Junction(
                forks=[fork],
                kind="Y",
                glue_nodes=set([fork]),
                branch=root_branch,
                C=set([c]),
                data={
                    "root": root_branch,
                    "branches": [root_branch],
                    "other_branches": other_branches,
                    "subtype": "T",
                    "host_branches": [other_branches[i], root_branch],
                    "protruding_branch": other_branches[other],
                },
            ),
            {"protruding": protruding_seg, "host": [host_seg, host_root]},
            "y" + str(i + 1),
        )
    else:
        # Multitraced (3)
        # Don't allow for the root to be a host branch of a T
        if Sd.paths.is_multitraced(root_seg):
            return (loscore, None, {}, 'no_y_rmulti')

        for branch in other_branches:
            if Sd.paths.is_branch_multitraced(branch):
                return (loscore, None, {}, "no_y_multi")

        is_T = is_protruding_branch(Sd, root_branch)
        if Sd.MA.degree(root_branch[-1]) == 1:
            non_salient = True
        else:
            incident = Sd.fork_incident_branches(root_branch[-1])
            non_salient = np.all(
                [
                    branch_saliency_segmentation(Sd, branch)[0]
                    < cfg.branch_saliency_thresh
                    for branch in incident
                    if fs.branch_key(branch) != fs.branch_key(root_branch[::-1])
                ]
            )

        if not is_T and not non_salient:
            return (loscore, None, {}, "no_y_mt")

        #     if root_branch[-1] in Sd.junction_map:

        # if root_branch[-1] in Sd.junction_map:
        #     if
        #     for jend in Sd.junction_map[root_branch[-1]]:
        #         if jend.kind == 'Y':
        #             return  (loscore, None, {}, 'no_y_multi_to_y')
        #         if jend.kind == 'T':
        #             if BID(root_branch) in [BID(b) for b in jend.data['host_branches']]:
        #                 return  (loscore, None, {}, 'no_y_multi_host_T')

        # Assume that the root is straight
        #output['cont'] = [{}, {}]
        sa1, sb1, alpha1 = adjust_continuous_segments( Sd, other_segs[0],
                                                       root_seg, [c], forkC, straighten_end=False,
                                                       concavity_tangents=[tangents[0], None], consider_forks_r=consider_fork,
                                                       output=output #['cont'][0]
        )

        output['cont2'] = {}
        sa2, sb2, alpha2 = adjust_continuous_segments( Sd, other_segs[1],
                                                       root_seg, [c], forkC, straighten_end=False,
                                                       concavity_tangents=[tangents[1], None], consider_forks_r=consider_fork,
                                                       output=output #['cont'][1]
        )
        segs_1 = (sa1, sb1)
        segs_2 = (sa2, sb2)
        im1 = rast.create_image()
        im2 = rast.create_image()
        rast.draw_disks(im1, nodes)  # pie.incident_branches)
        #
        path_1 = Sd.paths.path_with_replacements(
            other_segments_and_hierarchy[0][0][::-1] + root_segments, [sa1, sb1]
        )
        path_2 = Sd.paths.path_with_replacements(
            other_segments_and_hierarchy[1][0][::-1] + root_segments, [sa2, sb2]
        )
        rast.draw_path_segment(im2, path_1, output)
        rast.draw_path_segment(im2, path_2, output)

        #alpha = min(alpha1, alpha2)
        alpha = np.mean([alpha1, alpha2])
        # rast.draw_path_segments_replace(im2, other_segments_and_hierarchy[0][0] + root_segments, [sa1, sb1])
        # rast.draw_path_segments_replace(im2, other_segments_and_hierarchy[1][0] + root_segments, [sa2, sb2])

        # rast.draw_path_segments_replace(im2, other_segments_and_hierarchy[i], [host_seg]) # [host_merged)
        # rast.draw_path_segments_replace(im2, other_segments_and_hierarchy[iroot], [host_root]) # [host_merged)
        # rast.draw_path_segments_replace(im2, other_segments_and_hierarchy[other], [protruding_seg]) # [host_merged)
        output['support'] = local_outline_segments(Sd, rast, im1, branches, local_outline_concavities(Sd, forkC, fork))

        # rast.draw_path_segment(im2, merge_segment_pair(*segs_1))
        # rast.draw_path_segment(im2, merge_segment_pair(*segs_2))
        score = compute_score(rast, im1, im2, output['support'], alpha, weight=1)
        # score = ImScore(rast.score(im1, im2, imc), alpha) #min(alpha1, alpha2)) # (alpha1+alpha2)/2)

        if rast.debug_draw:
            plt.cla()
            plut.figure(3, 3)
            plt.title("Y multi: %s" % str(score))
            Sd.draw_shape_and_skeleton()
            draw_disks(disks, pie.incident_branches)
            draw_path_segments_replace(
                Sd, other_segments_and_hierarchy[0][0] + root_segments, [sa1, sb1], "r"
            )
            draw_path_segments_replace(
                Sd, other_segments_and_hierarchy[1][0] + root_segments, [sa2, sb2], "b"
            )

            # draw_path_segment(Sd, merge_segment_pair(*segs_1), 'r')
            # draw_path_segment(Sd, merge_segment_pair(*segs_2), 'b')
            plut.show()

        output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path_1, path_2], score=score, rast=rast)

        if rast.draw_errors:
            # plt.title('Y multi: %.3f'%score)
            rast.draw_bitmap_sim(im1, im2, output['support'], [path_1, path_2])

        return (
            score,
            Junction(
                forks=[fork],
                kind="Y",
                glue_nodes=set([fork]),
                branch=root_branch,
                C=set([c]),
                data={
                    "root": root_branch,
                    "branches": [root_branch],
                    "other_branches": other_branches,
                    "subtype": "multi",
                },
            ),
            {"segs": [segs_1, segs_2]},
            "y_multi",
        )
    # endif


# endf
def branch_fully_covered(branch, nodes):
    return not set(branch) - set(nodes)


def junction_concavities(Sd, branches, c, forkC, split, r):
    disks = Sd.MA.graph["disks"]
    cenp = disks[branches[0][0]].center
    # r = disks[branches[0][0]].r

    C = set()
    for branch in branches:
        # Cb = Sd.fskel.branch_concavities(branch)
        # for c in Cb:
        #     if geom.distance(
        #         Sd.features[c].pos, cenp
        #     ) <= r * cfg.concavity_cover_radius_multiplier and Sd.H.has_node(c):
        #         C.add(c)
        C |= Sd.fskel.branch_concavities(branch)
    return C


def debug_left_right_anchors(Sd, branch):
    fskel = Sd.fskel
    key = fs.branch_key(branch)
    lr_anchors = fskel.branch_anchors[key]
    disks = Sd.MA.graph['disks']
    points = Sd.MA.graph['points']

    plt.clf()
    plut.figure(4,4)
    Sd.draw_shape_and_skeleton()
    lr_anchors = fskel.branch_anchors[key]
    for j, anchors in enumerate(lr_anchors):
        # find first support segment
        for n, i in zip(branch[1:-1], anchors[1:-1]):
            plut.draw_line(disks[n].center, points[i], plut.default_color(j))

    plut.show()

def local_outline_concavities(Sd, C, fork):
    return set(C) | Sd.fork_concavities(fork)

def local_outline_segments(Sd, rast, mask_image, branches, C):
    mask_image = np.array(mask_image[0])
    mask_image = cv2.dilate(mask_image, kernel(), iterations=2)

    def debug_im_and_seg(seg):
        plt.clf()
        plut.figure(3,3)
        P = geom.affine_mul(rast.mat, seg).astype(int)
        plt.imshow(mask_image)
        plut.stroke_poly(P, 'r', closed=False)
        plut.show()
    
    segments = []
    def add_segment(seg):
        if not seg.size:
            return
        ij = geom.affine_mul(rast.mat, seg).T.astype(int)
        P2 = []
        for k, (j,i) in enumerate(ij):
            if mask_image[i,j]:
                P2.append(seg[:,k])
            else:
                if P2: # Only break if we started adding points
                    break
        if P2:
            segments.append(np.array(P2).T)

    fskel = Sd.fskel
    features = fskel.features

    visited = set()

    for branch in branches:
        key = fs.branch_key(branch)
        lr_anchors = fskel.branch_anchors[key]
        # brk()
        for anchors in lr_anchors:
            # find first support segment
            for i in anchors[1:-1]: #[1:-1]:
                key, seg = fskel.csf_key_and_segment(i)
                if seg is not None and not key in visited: # and not 'contact' in key:
                    add_segment(seg)
                    visited.add(key)

        # for side_features in fskel.branch_features[key]:
        #     for fi in side_features:
        #         add_segment(features[fi].support[0])
        #         add_segment(features[fi].support[1])
        #         add_segment(features[fi].contact)

    # Always consider also concavities if present
    for c in C:
        if not (c, 'support_left') in visited:
            add_segment(features[c].support[0])
        if not (c, 'support_right') in visited:
            add_segment(features[c].support[1])
        if not (c, 'contact') in visited:
           add_segment(features[c].contact)

    return segments

def oriented_mask(pos, side, down, half_w, half_h):
    a = pos - side*half_w
    b = pos + side*half_w
    c = b + down*half_h
    d = a + down*half_h
    return np.array([a, b, c, d]).T


def protruding_mask(pos, seg_left, seg_right, d, r):
    sides = []
    for seg in [seg_left, seg_right]:
        sides.append([])
        for disk in seg:
            sides[-1].append(disk.p)
            if geom.distance(pos, disk.p) > r:
                break

    P = sides[0][::-1] + sides[1]
    P.append(P[-1] + d*r)
    P.append(P[0] + d*r)
    return np.array(P).T


def T_junction(rast, fork, pie, saliency, c, forkC, split, output={}):  # split, pie):
    Sd = rast.Sd
    disks = Sd.MA.graph["disks"]
    points = Sd.MA.graph["points"]
    a, b = split.features
    forks = [branch[0] for branch in split.branches]
    # pdb.set_trace()
    glue = set([split.fork])

    protruding_branch = split.branches[0]

    branches = Sd.fork_incident_branches(
        split.fork
    )  # fork_group_incident_branches(Sd, forks)
    host_branches = [
        branch for branch in branches if BID(branch) != BID(split.protruding)
    ]

    for branch in host_branches:
        #sal = compute_inv_speed_factor(Sd.fskel, c)
        # if sal*branch_saliency(Sd, branch) < cfg.T_junction_saliency_thresh:
        #     return (loscore, None, {}, "no_T_sal")
        if branch_saliency(Sd, branch) < cfg.T_junction_saliency_thresh:
           return (loscore, None, {}, "no_T_sal")

    glue_branches = []
    disqualified = []

    protruding_seg_and_hierarchy = Sd.paths.get_branch_segment_and_hierarchy(
        protruding_branch, output=output
    )
    protruding_seg = protruding_seg_and_hierarchy[0][0]
    # if len(forks) > 1:
    #     # compound split adjustment
    #     protruding_seg = adjust_compound_segment(Sd, protruding_seg, split)

    host_segs_and_hierarchy = [
        Sd.paths.get_branch_segment_and_hierarchy(branch, output=output) for branch in
        host_branches ]
    host_segs = [s[0][0] for s in host_segs_and_hierarchy]
    if len(host_segs_and_hierarchy) != 2:
        pdb.set_trace()
    C = set([a, b])

    # Tangents for split
    tangents = [split.hermite_pair_side[0][1], split.hermite_pair_side[1][1]]
    # order them according to branches
    dirs = [branch_protruding_direction(Sd, branch) for branch in host_branches]
    if np.dot(tangents[1], dirs[0]) > np.dot(tangents[0], dirs[0]):
        tangents = tangents[::-1]

    host_tangents = []
    host_l, host_r, alpha = adjust_continuous_segments(Sd, *host_segs, C, C,
                                                       concavity_tangents=tangents,
                                                       output=output, output_tangents=host_tangents) #['host'])
    host_merged = merge_segment_pair(host_l, host_r)  # [::-1] + host_root[1:]
    # de
    #if fork==1125:
    #   brk()
    #output['prot'] = {}
    protruding_tangent = []
    protruding_seg = adjust_incident_segment(Sd, protruding_seg, C, host_merged, split, output=output, output_tangent=protruding_tangent) #['prot'])
    if protruding_seg is None:
        return (loscore, None, {}, "no_T_no_intersection")

    path_host = Sd.paths.path_with_replacements(
        host_segs_and_hierarchy[0][0][::-1] + host_segs_and_hierarchy[1][0],
        [host_l, host_r],
    )
    path_prot = Sd.paths.path_with_replacements(
        protruding_seg_and_hierarchy[0], [protruding_seg]
    )
    im1 = rast.create_image()
    im2 = rast.create_image()

    rast.draw_disks(
        im1,
        protruding_seg_and_hierarchy[-1]
        | host_segs_and_hierarchy[0][-1]
        | host_segs_and_hierarchy[1][-1],
    )  # pie.incident_branches)

    imc = rast.create_image()

    if forkC:
        cr = average_concavity_distance(Sd, fork, forkC)
    else:
        cr = 0

    # rasterize protruding segment
    rast.draw_path_segment(im2, path_prot, output)

    # And mask it's end so it does not "overshoot"
    tl, tr = host_tangents[0]
    direction = -protruding_tangent[0]
    mask = protruding_mask(path_prot[0].p, host_l, host_r, direction, path_prot[0].r)
    rast.draw_polygon(im2, mask, color=0)

    # Now rasterise the host branch. Note that this might still cover the concavities
    rast.draw_path_segment(
        im2, path_host, output
    )  # sum([s[0] for s in host_segs_and_hierarchy],[]), [host_l, host_r])

    # compute scores
    output['support'] = local_outline_segments(Sd, rast, im1, branches, forkC)

    pi, pj = split.hermite_pair_side

    score = compute_score(rast, im1, im2, output['support'], alpha, weight=1)

    if rast.debug_draw:
        plt.cla()
        plut.figure(3, 3)
        plt.title("T: %s" % (str(score)))
        Sd.draw_shape_and_skeleton()
        draw_disks(
            disks,
            protruding_seg_and_hierarchy[-1]
            | host_segs_and_hierarchy[0][-1]
            | host_segs_and_hierarchy[1][-1],
        )  # pie.incident_branches)
        draw_path_segments_replace(
            Sd, sum([s[0] for s in host_segs_and_hierarchy], []), [host_l, host_r], "r"
        )
        draw_path_segments_replace(
            Sd, protruding_seg_and_hierarchy[0], [protruding_seg], "b"
        )

        # draw_disks(disks, pie.incident_branches)
        # draw_path_segment(Sd, host_merged, 'r')
        # draw_path_segment(Sd, protruding_seg, 'b')
        plut.show()

    output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path_host, path_prot], score=score, rast=rast)

    if rast.draw_errors:
        rast.draw_bitmap_sim(im1, im2, output['support'], [path_host, path_prot])

    return (
        score,
        Junction(
            forks=[split.fork],
            kind="T",
            glue_nodes=glue,  # set([split.fork]),
            branch=split.branches[0],
            C=set([a, b]),
            data={
                "branches": split.branches,
                "host_branches": host_branches,
                "protruding_branch": split.protruding,  # branches[0],
                "disqualified": disqualified,
            },
        ),
        {"protruding": protruding_seg, "host": [host_l, host_r]},
        "T",
    )
# endf

# def curv_score(P):
#     phi = geom.turning_angles(P)
#     k = np.abs(np.sum(np.abs(phi)))
#     return np.cos(k / len(phi)) * cfg.curv_score_weight


def kernel():
    return np.ones((cfg.kernel_size, cfg.kernel_size),np.uint8)

def morpho_erode(im):
    if cfg.kernel_size <= 0:
        return im
    return cv2.erode(im, kernel(), iterations=1)
def morpho_dilate(im):
    if cfg.kernel_size <= 0:
        return im
    return cv2.dilate(im, kernel(), iterations=1)
def morpho_open(im):
    return morpho_dilate(morpho_erode(im))
def morpho_pass(im):
    return im

def jaccard_index(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src * dst
    return np.sum(intersection) / np.sum(union)

def mse(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    intersection = src * dst
    return np.sum(intersection) / (im_src.shape[0] * im_src.shape[1])  # np.sum(union)

def cover(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    intersection = src * dst
    return np.sum(intersection) / np.sum(src)
    # return np.sum(intersection)/(im_src.shape[0]*im_src.shape[1]) #np.sum(union)

def overlap_coefficient(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    intersection = src * dst
    return np.sum(intersection) / min(np.sum(src), np.sum(dst))


def normalized_symmetric_difference(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src * dst
    return (np.sum(union) - np.sum(intersection)) / np.sum(union)


def normalized_sided_difference(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src * dst
    return (np.sum(union) - np.sum(intersection)) / np.sum(src)


def normalized_sided_difference_inv(im_dst, im_src):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src * dst
    return (np.sum(union) - np.sum(intersection)) / np.sum(src)


def normalized_correlation(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    return np.sum(src * dst) / np.sqrt(np.sum(src) * np.sum(dst))


def cosine_similarity(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    return np.sum(src * dst) / (np.sqrt(np.sum(src)) * np.sqrt(np.sum(dst)))


def overlap_index(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    return np.sum(src * dst) / min(np.sum(src), np.sum(dst))


def f_score(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    intersection = src * dst
    precision = np.sum(intersection) / (
        np.sum(intersection) + np.sum(dst - intersection)
    )
    recall = np.sum(intersection) / np.sum(src)
    return 2 * (precision * recall) / (precision + recall)


def recall(im_src, im_dst):
    src = morpho_pass((im_src > 0).astype(float))
    dst = morpho_pass((im_dst > 0).astype(float))
    intersection = morpho_open(src * dst)
    #intersection = src*dst
    s = np.sum(src)
    if s > 0:
        return np.sum(intersection) / np.sum(src)
    else:
        return 0


#def recall(im_src, im_dst):
    # src = im_src / im_src.max() #morpho_pass((im_src > 0).astype(float))
    # dst = im_dst / im_dst.max() #morpho_pass((im_dst > 0).astype(float))
    # #intersection = morpho_open(src * dst)
    # intersection = src*dst
    # #intersection = src*dst
    # s = np.sum(src)
    # if s > 0:
    #     return np.sum(intersection) / np.sum(src)
    # else:
    #     return 0


def diff_score(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    diff = morpho_open(np.clip(src - dst, 0, 1))
    s = np.sum(src)
    if s > 0:
        return np.sum(diff) / s
    else:
        return 0

def fbeta_score(beta):
    def f(im_src, im_dst):
        b2 = beta ** 2
        src = (im_src > 0).astype(float)
        dst = (im_dst > 0).astype(float)
        intersection = morpho_open(src * dst)
        precision = np.sum(intersection) / (
            np.sum(intersection) + np.sum(dst - intersection)
        )
        recall = np.sum(intersection) / np.sum(src)
        return (1 + b2) * (precision * recall) / (b2 * precision + recall)

    return f

def segments_to_polylines(segs):
    return [np.array([p.p for p in seg]).T for seg in segs]

def shape_to_outline(S):
    s = ImageDraw.Outline()
    for P in S:
        P = P.T
        s.move(*P[0])
        for p in P[1:]:
            s.line(*p)
        s.close()
    return s
#end

def concavity_area_clip_polygon(Sd, fork, r):
    disks = Sd.MA.graph["disks"]
    cenp = disks[fork].center
    Pfork = []
    mul = cfg.concavity_cover_radius_multiplier
    for t in np.linspace(0, np.pi * 2, 51)[:-1]:
        Pfork.append(cenp + [np.cos(t) * r * mul, np.sin(t) * r * mul])
    Pfork = np.array(Pfork).T
    return Pfork
#endf

class DiskRasterizer:
    ''' Helper class to rasterise MA disks and stroke path segments'''
    def __init__(self, Sd, raster_size=512, debug_draw=False, draw_errors=False):

        dst_rect = geom.make_rect(0, 0, raster_size, raster_size)
        self.box = geom.scale_rect(dst_rect, 1)  # 1.2)

        self.mat = geom.rect_in_rect_transform(Sd.rect, dst_rect)
        self.inv_mat = np.linalg.inv(self.mat)
        self.scale = np.sqrt(np.linalg.det(self.mat))
        self.raster_size = raster_size
        self.Sd = Sd
        self.debug_draw = debug_draw
        # self.metric = metric
        self.draw_errors = draw_errors

    def create_image(self):
        im = Image.new("L", (self.raster_size, self.raster_size), (0))
        draw = ImageDraw.Draw(im)
        return im, draw

    def disk(self, imdraw, p, r, erode=0):
        im, draw = imdraw
        xy = geom.affine_mul(self.mat, p)
        r = r * self.scale
        if erode:
            r = max(1, r - erode)
        draw.ellipse([xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r], fill=255)

    def draw_disks(self, imdraw, nodes, disks=None):
        if disks is None:
            disks = self.Sd.MA.graph["disks"]
        if type(nodes) == list and type(nodes[0]) == list:
            nodes = sum(nodes, [])
        for n in nodes:
            self.disk(imdraw, disks[n].center, disks[n].r, erode=0) #1)

    def draw_shape(self, imdraw, S, color=255):
        im, draw = imdraw
        if type(S) != list:
            S = [S]
        S = [geom.affine_mul(self.mat, P) for P in S]
        draw.shape(shape_to_outline(S), color)

    def draw_polygon(self, imdraw, P, color=255):
        im, draw = imdraw
        P = geom.affine_mul(self.mat, P)
        P = [(float(p[0]), float(p[1])) for p in P.T]
        draw.polygon(P, fill=color)  # , outline=color)

    def sample_segment(self, seg, smooth=None):
        if smooth is None:
            smooth = cfg.path_sample_smooth
        seg = sample_segment(seg, self.Sd.ds, smooth)
        return seg

    def blit(self, imdraw, imdraw_src):
        im, draw = imdraw
        draw.bitmap((0,0), imdraw_src[0], 255)

    def draw_path_segment(self, imdraw, seg, output={}, smooth=None, mask=None):
        seg = self.sample_segment(
            seg, smooth
        )  # sample_segment(seg, self.Sd.ds, smooth, get_curvature=True)
        if mask is None:
            dst = imdraw
        else:
            dst = self.create_image() # Fix me, slow
        disks = self.Sd.MA.graph["disks"]
        for p in seg:
            self.disk(dst, p.p, p.r)

        if mask is not None:
            self.draw_polygon(dst, mask, 0)
            self.blit(imdraw, dst)

        if not 'rast_steps' in output:
            output['rast_steps'] = []
        output['rast_steps'].append(copy.deepcopy(imdraw[0]))
        return np.array([p.p for p in seg]).T

    def draw_path_segments(self, imdraw, segs, output={}, smooth=None):
        S = []
        for seg in segs:
            S.append(self.draw_path_segment(imdraw, seg, output, smooth))
        return S

    def draw_path_segments_replace(self, imdraw, segs, replacements, smooth=None):
        ids = set([segment_to_bid(seg) for seg in replacements])
        for seg in segs:
            if not segment_to_bid(seg) in ids:
                self.draw_path_segment(imdraw, seg, smooth)
        for seg in replacements:
            self.draw_path_segment(imdraw, seg, smooth)

    # def draw_concavity_areas(self, imdraw, fork, C, r, color=255, output={}):
    #     features = self.Sd.features

    #     disks = self.Sd.MA.graph["disks"]

    #     Pfork = concavity_area_clip_polygon(self.Sd, fork, r)

    #     for c in C:
    #         f = features[c]
    #         if color > 0:
    #             S = clip.intersection(Pfork, f.area)
    #             clr = int(features[c].saliency*255)
    #         else:
    #             S = [f.area]
    #             clr = color
    #         for P in S:
    #             self.draw_polygon(imdraw, P, color=clr)  # f.area)

    #         # self.draw_disks(imdraw, f.MA.nodes(), disks=f.MA.graph['disks'])

    def score(self, imdraw1, imdraw2, metric=recall): #fbeta_score(2)):
        # im_src = np.array(imdraw1[0])
        # im_dst = np.array(imdraw2[0])
        # src = (im_src > 0).astype(float)
        # dst = (im_dst > 0).astype(float)
        # intersection = src*dst
        # return np.sum(intersection)/(im_src.shape[0]*im_src.shape[1]) #np.sum(union)

        s = metric(np.array(imdraw1[0]), np.array(imdraw2[0]))
        if np.isnan(s):
            return 0
        return s
        # src = (np.array(imdraw1[0]) > 0).astype(float)
        # dst = (np.array(imdraw2[0]) > 0).astype(float)
        # union = np.clip(src + dst, 0, 1)
        # intersection = src*dst
        # return np.sum(intersection)/np.sum(union)

    def draw_bitmap_sim(self, imdraw1, imdraw2, support_segs, segs=[]):
        src = (np.array(imdraw1[0]) > 0).astype(float)
        dst = (np.array(imdraw2[0]) > 0).astype(float)

        from matplotlib.colors import ListedColormap

        clr1 = dp.style.bmp_clr_src #np.array([0, 0.75, 1.0])  # [1, 0, 1]) #0.165,0.427,1.0])
        clr2 = dp.style.bmp_clr_dst #np.array([0.0, 0.0, 0.0])

        cmap_orig = ListedColormap([clr1])
        cmap_ins = ListedColormap([clr1 + (clr2 - clr1) * 0.5])
        cmap_stroke = ListedColormap([np.ones(3) + (clr2 - np.ones(3)) * 0.5])

        msk = lambda im: np.ma.masked_where(im < 0.5, im)

        im_orig = msk(np.clip(src - dst, 0, 1))
        im_stroke = msk(np.clip(dst - src, 0, 1))
        im_ins = msk(np.clip(morpho_open(src * dst), 0, 1))

        imshow = lambda im, cmap: plt.imshow(im, cmap=cmap, interpolation="none")
        #imshow(im_c, cmap='viridis') #, cmap_c)
        imshow(im_orig, cmap_orig)
        imshow(im_stroke, cmap_stroke)
        imshow(im_ins, cmap_ins)

        S = [geom.affine_mul(self.mat, P) for P in self.Sd.shape]
        plut.stroke_shape(S, "k", closed=True, linewidth=0.25)

        if segs:
            for seg in segs:
                seg = self.sample_segment(seg)
                Sp = geom.affine_mul(self.mat, segments_to_polylines([seg]))
                plut.stroke_shape(Sp, "r", closed=False, linewidth=0.75)

        for seg in support_segs:
            P = geom.affine_mul(self.mat, seg)
            plut.plot(P, 'r', linewidth=0.5)

    def draw_shape_and_skeleton(self):
        pos = self.Sd.MA.graph['vpos']
        S = [geom.affine_mul(self.mat, P) for P in self.Sd.shape]
        plut.stroke_shape(S, "k", closed=True, linewidth=0.25)
        for branch in self.Sd.branches:
            P = fs.branch_contour(branch, pos)
            plut.stroke_poly(geom.affine_mul(self.mat, P), 'k', alpha=0.5, linewidth=0.25, closed=False)

    def debug(self, imdraw1, imdraw2):
        src = (np.array(imdraw1[0]) > 0).astype(float)
        dst = (np.array(imdraw2[0]) > 0).astype(float)
        plt.clf()
        plut.figure(3, 3)
        plt.imshow(src + dst)
        S = [geom.affine_mul(self.mat, P) for P in self.Sd.shape]
        plut.stroke_shape(S, "k", closed=True, linewidth=0.1)
        plut.show()


def other_junction_paths(Sd, score, jun, segments, _):
    if jun.kind == "T":
        Sd.paths.set_segment(segments["protruding"])
        host_l, host_r = segments["host"]
        # RULE: Re-joining the protruding branch of a crossing with another branch, will create an ambiguos branch
        # See 'old-london-A-1' in test_svgs
        if not Sd.is_crossing_branch(
            jun.data["host_branches"][0]
        ) and not Sd.is_crossing_branch(jun.data["host_branches"][1]):
            Sd.paths.connect_segments(host_l, host_r)
            Sd.paths.singletrace_segments([host_l, host_r])
        Sd.paths.disqualify(segments["protruding"], jun.data["disqualified"])

    elif jun.kind == "Y":
        if jun.data["subtype"] == "multi":
            # Sd.paths.multitrace_branch(jun.data['root'])
            Sd.paths.connect_segments(*segments["segs"][0])
            Sd.paths.multitrace_branch(jun.data["root"])
            Sd.paths.connect_segments(*segments["segs"][1])
            Sd.paths.singletrace_branches([jun.data["root"]])

        else:
            Sd.paths.set_segment(segments["protruding"])
            Sd.paths.connect_segments(*segments["host"])
            Sd.paths.singletrace_segments(segments["host"])
    elif jun.kind == "flexure" or jun.kind == "elbow":
        Sd.paths.connect_segments(*segments["segs"])
        # Sd.paths.disqualify(segments['segs'][0], jun.data['disqualified'])
        disqualify_hierarchy(Sd, segments["segs"][0], jun.data["disqualified"])
        Sd.paths.singletrace_segments(segments["segs"])

    elif jun.kind == "null":
        Sd.paths.connect_segments(*segments["segs"])
        # disqualify_hierarchy(Sd, segments['segs'][0], jun.data['disqualified'])
        Sd.paths.disqualify(segments["segs"][0], jun.data["disqualified"])
        Sd.paths.singletrace_segments(segments["segs"])
    elif jun.kind == "blunt":
        Sd.paths.set_segment(segments["seg"])
        disqualify_hierarchy(Sd, segments["seg"], jun.data["disqualified"])
        Sd.paths.singletrace_segments([segments["seg"]])


def preprocess_scores(x):
    x = np.array(x)
    return x

def junction_plot(Sd, *args):
    import strokestyles.debug_plot as dp

    reload(dp)
    dp.junction_plot(Sd, *args)


def T_junction_simplex(pie, histogram, split, forkC):
    '''Organize concavity significances as a vector [sa, sb, s] where sa, sb are
    the split concavities and s is either 0 or the significance of a concavity
    in the remaining sector.
    histogram has a concavity significance for each sector.
    '''
    d = np.zeros(3)
    C = split.C
    visited = set()
    for i, c in enumerate(C):
        sector = pie.get_feature_sector(c)
        visited.add(sector)
        d[i] = histogram[sector]
    for i in range(3):
        if not i in visited:
            d[2] = histogram[i]
            break
    return d/np.sum(d)

def Y_junction_simplex(pie, histogram, c):
    '''Organize concavity significances as a vector [sa, sb, sc] where sa is the
    significance of the representative concavity and sb, sc are the
    significances of the concavities for the other sectors.
    histogram has a concavity significance for each sector.
    '''
    d = np.zeros(3)
    sector = pie.get_feature_sector(c)
    d[0] = histogram[sector]
    k = 1
    for i in range(3):
        if i != sector:
            d[k] = histogram[i]
            k = k+1
    return d/np.sum(d)


def detect_other_junction(rast, fork, pie, saliency, c, forkC, split_keys, histogram, add_junctionf, output={}):
    '''
    Detects all junction types, with the exception of crossings that have been detected previously.
    This is done with a two-stage procedure, which first distinguishes between topological (either T or Y), elbow, blunt, null
    and eventually distinguishes the topological junction if the first stage has detected one.
    While the first stage is sufficient to distinguish simple cases, for the case of topological junctions it is useful to consider
    additional measures that do not apply easily to the morphological case.
    The method considers all candidate T-junctions that would be produced by a split assigned to the fork (if any),
    The three possible Y-junction configurations that can be produced by the most significant concavity (if any),
    One elbow configuration,
    And two types of blunt tips and null junctions.
    The latter configurations are computed by considering two variants of branch saliency. The first uses branch saliency computed for the whole outline.
    The second considers the outline with parts delimited by previously identified T-junctions removed.

    '''
    Sd = rast.Sd

    lo = loscore  # ImScore(-1,0)

    can_y = c is not None

    # For test least salient branch without considering T-junctions
    if cfg.nested_branch_saliency:
        saliency_alt = [branch_saliency(Sd, branch) for branch in pie.incident_branches]
    else:
        saliency_alt = [branch_saliency_segmentation(Sd, branch, force_segmentation=True)[0] for branch in pie.incident_branches]

    splits = [Sd.splits[k] for k in split_keys]

    # Junction callbacks
    def T(split, o={}):
        if split is None:
            return lambda: (lo, None, {}, "no_T")
        return lambda: T_junction(rast, fork, pie, saliency, c, forkC, split, output=o)

    def y(kind, o={}):
        if can_y:  # c is not None:
            return lambda: Y_junctions(rast, kind, fork, pie, saliency, c, forkC, splits, output=o)
        return lambda: (lo, None, {}, "y_no_c")

    def flex(o={}):
        if can_y:  # c is not None: # and split is None:
            return lambda: flexure(rast, fork, pie, saliency, c, forkC, splits, output=o)
        return lambda: (lo, None, {}, "no_flex")

    def blunt(sal, o={}):
        # if split is not None:
        #    return lambda: (lo, None, {}, 'no_blunt')
        return lambda: blunt_tip(rast, fork, pie, sal, c, forkC, splits, output=o)

    def null(sal, o={}):
        # if split is not None:
        #    return lambda: (lo, None, {}, 'no_blunt')
        return lambda: null_junction(rast, fork, pie, sal, c, forkC, splits, output=o)

    # Prepare junction detection callbacks and prepare debug output dicts (for debugging/visualisation)
    # All T-junctions combos
    keys = []
    funcs = []
    weights = []
    for i, split in enumerate(splits):
        # key and output
        keys.append('t%d'%i)
        output[keys[-1]] = {}
        output[keys[-1]]['support'] = []
        # callback
        funcs.append(T(split, output[keys[-1]]))
        # weight
        weights.append(cfg.T_junction_weight)

    # remaining junctions
    other_keys = ['y0', 'y1', 'y2', 'flex', 'blunt', 'null', 'blunt_seg', 'null_seg']
    for key in other_keys:
        output[key] = {}
        output[key]['support'] = []
    keys += other_keys

    funcs += [
        y(0, output['y0']),
        y(1, output['y1']),
        y(2, output['y2']),
        flex(output['flex']),
        blunt(saliency, output['blunt']),
        null(saliency, output['null']),
        blunt(saliency_alt, output['blunt_seg']),
        null(saliency_alt, output['null_seg']),
    ]

    weights += [1,
                1,
                1,
                1, # elbow
                1., # blunt
                cfg.null_junction_weight,
                1., # blunt
                cfg.null_junction_weight]

    # Index where morphological junctions start, this may vary depending on the number of splits
    start_morpho = len(splits) + 3

    # Compute score for each junction
    junctions_and_scores = [f() for f in funcs]
    # and store for debug output
    for i, key in enumerate(keys):
        output[key]['jun'] = junctions_and_scores[i][1]
        output[key]['segments'] = junctions_and_scores[i][2]

    # Terms
    pcover = preprocess_scores([j[0].cover for j in junctions_and_scores])
    pshape = preprocess_scores([j[0].concave for j in junctions_and_scores])
    psmoothness = preprocess_scores([j[0].alpha for j in junctions_and_scores])

    # Data-term if used
    sectors = [pie.opposite_sectors[fs.branch_key(pie.incident_branches[i])] for i in range(3)]
    I = np.argsort(saliency)
    feature_vec = np.concatenate([[saliency[i] for i in I], [histogram[sectors[i]] for i in I]])
    pred = datastore.predict(feature_vec)  #covers + conc + alpha)
    if pred > -1:
        prob = datastore.predict_proba(feature_vec) #covers + conc + alpha)
        # scores[:4] *= prob[0]
        # scores[4:] *= prob[1]
        #if prob[pred] >= 0.7:
        if pred==0:
            pcover[:start_morpho] *= cfg.predict_weight #1.5
        else:
            pcover[start_morpho] *= cfg.predict_weight #1.5

    # Compute scores considering topological junctions as a general class.
    scores = pcover * pshape * weights

    simplex_likelihoods = np.zeros(len(scores)) + 1e-10

    best = np.argmax(scores)
    # If best junction is topological, also consider smoothness term and update
    if best < start_morpho:
        # compute T-junction likelihoods, if any
        # This can be done by considering the likelihood of the normalised significances for each sector
        # given an "ideal" configuration. A Dirichlet distribution works well for this case.
        jval = 1.3
        alpha_T = [jval, jval, 1.]
        alpha_Y = [jval, 1., 1.]
        for i, split in enumerate(splits):
            d = T_junction_simplex(pie, histogram, split, forkC)
            simplex_likelihoods[i] = dirichlet.pdf(d, alpha_T)
        start_y = len(splits)
        d = Y_junction_simplex(pie, histogram, c)
        pY = dirichlet.pdf(d, alpha_Y)
        for i in range(3):
            simplex_likelihoods[start_y + i] = pY

        # Non-weighted (breaks for some cases, such as Impact Q, where influence of association is excessive)
        # scores = scores*simplex_likelihoods*psmoothness
        # Weighted version
        scores = np.exp(np.log(scores) + cfg.junction_association_weight*np.log(psmoothness) + np.log(simplex_likelihoods))
        best_prev = best
        best = np.argmax(scores[:start_morpho])

    cell_size = (2., 2.)

    def debug_scores():
        rast.draw_errors = True
        # if metric is not None:
        #    rast.metric = metric

        plt.clf()
        mfig = plut.MultiFigure()
        mfig.begin(size=cell_size, max_cols=4)
        plt.suptitle('fork=%d'%fork)
        for i, (f, score) in enumerate(zip(funcs, scores)):
            mfig.add_subplot()
            # plut.fill_circle(np.zeros(2), 3, 'r')
            res = f()
            if i == best:
                ss = " V"
            else:
                ss = " "
            # score = fbeta(res[0].concave, res[0].cover)
            if score < 0:
                plt.title(res[-1])
            else:
                if i < start_morpho:  # alignment_scores:
                    p = res[0].cover * res[0].concave * res[0].alpha
                    plt.title(
                        str(i)
                        +
                        ' '
                        +
                        res[-1]
                        + ss
                        + ": $%.2f * %.2f * %.2f=%.2f$"
                        % (res[0].cover,
                           res[0].concave,
                           simplex_likelihoods[i], #res[0].alpha,
                           score)
                    )  # score))
                else:
                    plt.title(
                        res[-1]
                        + ss
                        + ": $%.2f * %.2f=%.2f$"
                        % (res[0].cover, res[0].concave, score)
                    )  # score))
            plut.setup(ydown=True, axis_limits=rast.box)
        plt.tight_layout()
        mfig.end()

    def dbg(v=True):
        rast.debug_draw = v

    # hacky manual labelling for data term
    def store(ind):
        datastore_gt.add(feature_vec, ind)

    # For "24544", "35844", "34541", "23997", "38179"
    forks_topo = [1303, 85, 393, 1739, 1833, 2587, 1392]
    forks_morpho = [1503]
    if fork in forks_topo: #False: #fork in [1503, 1203, 2038, 85, 393, 1739]:
        store(0)
        #brk()
    elif fork in forks_morpho:
        store(1)
        #brk()
        #debug_scores()
    else:
        is_morpho = int(best >= start_morpho)
        store(is_morpho)
        #datastore_gt.add(np.concatenate([covers, conc, alpha, saliency_ordered]), is_morpho) #+ saliency_ordered, is_morpho)

    # if True:
    if cfg.stop_at_junctions or fork in cfg.break_forks:#495]: #1503, 1203, 2038, 85, 393, 1739]: #1344, 1710]:
        debug_scores()
        brk()

    _, jun, segments, _ = junctions_and_scores[best]

    add_junctionf(fork, jun)

    if jun.kind == "elbow":
        Sd.flexures[fork] = jun
        pass  # elbow_and_Y_C.add(c)
    elif jun.kind == "blunt":
        Sd.blunt[fork] = jun
        Sd.null_and_blunt[fork] = jun
        Sd.blunt_tips[fork] = jun  # TODO CLEANUP!
    elif jun.kind == "flexure":
        Sd.flexures[fork] = jun
    elif jun.kind == "null":
        Sd.null_and_blunt[fork] = jun
        Sd.null[fork] = jun
    other_junction_paths(Sd, *junctions_and_scores[best])

    # brk()

    return jun  # junctions_and_scores[0][1]

def concavity_histogram(Sd, pie, C, significances):
    ''' Organises concavity significance into a histogram, with a bin for each sector produced by the fork'''
    histogram = np.zeros(3)
    for i in range(3):
        for j, c in enumerate(C):
            if pie.is_feature_in_sector(c, i):
                histogram[i] = max(histogram[i], significances[j])
    return histogram

def label_other_junctions(Sd, H, all_forks, step_data={}, output={}):
    """Label all junctions other than crossings"""
    fskel = Sd.fskel
    MA = Sd.MA

    features = MA.graph["features"]
    splits = H.graph["splits"]
    paired = H.graph["paired"]
    discarded = set()

    def add_pair(p):  # Marks a split pair as processed and also discards it from H
        paired.add(pair(*p))
        discarded.add(pair(*p))

    i = 0

    parsed_forks = set()

    locally_convex = set()
    connection_forks = set()

    Sd.blunt = {}
    Sd.null_and_blunt = {}
    Sd.flexures = {}
    Sd.junction_map = defaultdict(list)
    Sd.morphological_tips = set()
    Sd.branch_key_to_T = {}
    Sd.null = {}
    Sd.H = H

    # Consider any concavity shared by two crossing splits and separating the same fork as locally convex
    X = nx.Graph()
    for jun in Sd.junctions:
        if jun.kind == "crossing":
            si, sj = jun.data["splits"]
            
            X.add_edge(*si)
            X.add_edge(*sj)
            connection_forks |= set(jun.glue_nodes)
    for n in X.nodes():
        if X.degree(n) >= 2:
            bors = X.neighbors(n)
            pairs = [pair(n, b) for b in bors]
            for a, b in combinations(pairs, 2):
                if Sd.splits[a].fork == Sd.splits[b].fork:
                    locally_convex.add(n)
                    break

    for n in locally_convex:
        remove_node_safe(H, n)

    # Local helpers
    def remove_visited_splits():
        edges = list(H.edges())
        for a, b in edges:
            f = splits[pair(a, b)].fork
            if Sd.paths.is_fork_fully_grouped(Sd, f):
                remove_edge_safe(H, a, b)

    def add_junction(fork, jun):
        Sd.junctions.append(jun)
        Sd.junction_map[fork].append(jun)
        parsed_forks.add(fork)
        if (
            "branches" in jun.data
        ):  # There may be more than one branch if this is a compound split
            for branch in jun.data["branches"]:
                parsed_forks.add(branch[0])

    # Immediately consider CASA only branches as null-junctions
    for fork, pie in Sd.fork_pies.items():
        other_branches = []
        saliency = []
        for b in pie.incident_branches:
            if casa.is_casa_only_branch(Sd.MA, b):
                branch = b
                saliency.append(0.1)
            else:
                other_branches.append(b)
                saliency.append(1)
        if len(other_branches)==2:
            _, jun, segs, _ = null_junction(Sd, fork, pie, saliency, None, fork_concavities(Sd, fork), None)

            other_junction_paths(Sd, 0, jun, segs, '')
            add_junction(fork, jun)
            Sd.null_and_blunt[fork] = jun
            Sd.null[fork] = jun

    # Stroke rasterisztion helper
    # TODO build window around hierarchy?
    rast = DiskRasterizer(Sd)

    # junction loop
    while True:
        remove_visited_splits()
        
        #with perf_timer('Prioritizing:') as tt:
        data = get_prioritized_fork_data(Sd, H, parsed_forks)
        if not data:
            break

        fork = data["fork"]
        forkC = data["concavities"]
        pie = data["pie"]
        branch_saliencies = data["branch_saliencies"]
        significances = data["significances"]
        split_saliencies = data["split_saliencies"]
        keys = data["split_keys"]

        # if keys:
        #     #brk()
        #     a, b = keys[np.argmax(split_saliencies)]
        #     split = splits[pair(a, b)]
        # else:
        #     split = None

        if forkC:
            c = forkC[np.argmax(significances)]
        else:
            c = None

        histogram = concavity_histogram(Sd, pie, forkC, significances)

        #with perf_timer('Testing junctions:') as tt:
        output['junctions'][fork] = {}
        jun = detect_other_junction(
                rast, fork, pie, branch_saliencies, c, forkC, keys, histogram, add_junction, output=output['junctions'][fork]
                )

        discard_C = set()
        if jun.kind == "T":
            Sd.branch_key_to_T[fs.branch_key(jun.branch)] = jun
            # Remove any split that is assigned to this fork
            #brk()
            a, b = jun.C
            discard_C |= get_locally_convex_concavities(Sd, splits[pair(a, b)])
            for key in keys:
                remove_edge_safe(H, *key)
            # brk()

        elif jun.kind == "Y":
            if c is not None:
                discard_C.add(c)
            pass  # group_Y_junction(Sd, jun)

        # Discard concavities
        for n in discard_C:
            remove_node_safe(H, n)

        parsed_forks.add(fork)
        parsed_forks = parsed_forks | Sd.paths.disqualified_nodes

    Sd.paths.discard_glue_paths()
    return set()
#endf

def branch_midpoint(branch, vpos):
    P = branch_contour(branch, vpos)
    return geom.chord_interpolation(P)(0.5)
#endf

def branch_point(branch, vpos, t):
    P = branch_contour(branch, vpos)
    return geom.chord_interpolation(P)(t)
#endf


class PathDisk:
    def __init__(self, p, r, n, w=1):
        self.p = p
        self.r = r
        self.n = n
        self.w = w

    def __repr__(self):
        return str((self.p, self.r, self.n, self.w))


def segment_to_branch_key(seg):
    return fs.branch_key([p.n for p in seg])


def segment_to_bid(seg):
    return BID([p.n for p in seg])


def segments_to_path(segs):
    if len(segs) == 1:
        return segs[0]
    path = segs[0]
    for seg in segs[1:]:
        path = path + seg[1:]
    return path


class PathBuilder:
    def __init__(self, Sd, branches):
        self.Sd = Sd

        self.branches = {}
        self.branch_colors = {}
        # brk()
        for i, branch in enumerate(branches):
            self.branches[BID(branch)] = branch
            self.branch_colors[BID(branch)] = plut.default_color(i)
        # Fork graph - to find paths along branches
        self.fork_graph = nx.Graph()
        for branch in branches:
            self.fork_graph.add_node(BID(branch))
            for n in [branch[0], branch[-1]]:
                if Sd.MA.degree(n) > 2:
                    self.fork_graph.add_edge(BID(branch), n)

        MA = Sd.MA
        disks = MA.graph["disks"]
        nodes = list(MA.nodes())
        self.cur_node = np.max(nodes)

        # segment graph
        self.G = nx.Graph()  # nodes are indices in self.segments
        # branch_id -> {segment_ids}
        self.branch_to_segments = defaultdict(set)
        # segment_id -> branch_id
        self.segment_to_branch = {}
        # segment_id -> segment
        self.segments = []

        # multitraced segments can have multiple entries in branch_to_segments
        self.multitraced = set()

        # Disqualified branches are linked to path segments
        self.disqualified = defaultdict(set)
        # grouped branches, directed to handle loops
        self.grouped_directed = set()

        # Create single segments (no forks no junctions)
        for n in self.fork_graph.nodes():
            if self.fork_graph.degree(n) == 0:
                branch = self.branches[n]
                self.set_segment(self.segment_from_branch(branch))

        self.disqualified_nodes = set()
        self.disqualified_branches = set()
    # endf

    def original_segment(self, seg):
        ''' Convert a segment to its original branch form'''
        branch = [p.n for p in seg]
        return self.segment_from_branch(branch)

    def branch_path(self, ba, bb):
        na = BID(ba)
        nb = BID(bb)
        if not self.fork_graph.has_node(na) or not self.fork_graph.has_node(nb):
            debug_print("No node in fork graph")
            return []

        path = nx.shortest_path(self.fork_graph, na, nb)
        return [self.branches[n] for n in path if type(n) == frozenset]

    def is_branch_grouped(self, branch):
        return (
            fs.branch_key(branch) in self.grouped_directed
            or BID(branch) in self.multitraced
            or BID(branch) in self.disqualified_branches
        )

    def is_fork_fully_grouped(self, Sd, fork):
        incident = Sd.fork_incident_branches(fork)
        for branch in incident:
            if not self.is_branch_grouped(branch):
                return False
        return True

    def is_branch_multitraced(self, branch):
        return BID(branch) in self.multitraced

    def is_multitraced(self, seg):
        return segment_to_bid(seg) in self.multitraced

    def is_branch_multitraced(self, branch):
        return BID(branch) in self.multitraced

    def branch_to_segment(self, bid):
        ids = list(self.branch_to_segments[bid])
        return max(ids)

    def set_segment(self, seg):
        """Adds or replaces a path segment"""
        self.grouped_directed.add(segment_to_branch_key(seg))
        # Branch id for segment
        bid = segment_to_bid(seg)
        # If the branch is multitraced
        # or if the segment does not exist yet
        # add it
        if bid in self.multitraced or not bid in self.branch_to_segments:
            sid = len(self.segments)
            self.segments.append(seg)
            self.branch_to_segments[bid].add(sid)
            self.G.add_node(sid)
        else:
            # Otherwise just set
            sid = self.branch_to_segment(bid)  # list(self.branch_to_segments[bid])[-1]
            self.segments[sid] = seg

        self.segment_to_branch[sid] = bid
        return sid

    def segment_from_branch(self, branch):
        disks = self.Sd.MA.graph["disks"]
        return [PathDisk(disks[n].center, disks[n].r, n) for n in branch]

    def get_branch_segment(self, branch):
        bid = BID(branch)
        # if bid in self.multitraced or not BID(branch) in self.branch_to_segments:
        if not BID(branch) in self.branch_to_segments:
            # Note we ignore any modification applied to multitraced segments
            return self.segment_from_branch(branch)

        seg = copy.deepcopy(self.segments[self.branch_to_segment(bid)])
        # reorient if necessary
        if segment_to_branch_key(seg) != fs.branch_key(branch):
            seg = seg[::-1]
        if segment_to_branch_key(seg) != fs.branch_key(branch):
            pdb.set_trace()  # sanity check
        return seg

    def get_segment_hierarchy_for_branch(self, branch):
        bid = BID(branch)
        a = self.branch_to_segment(bid)
        bors = list(self.G.neighbors(a))
        if not bors:
            return [a]
        found = False
        for b in bors:
            seg = self.segments[b]
            if seg[0].n == branch[-1] or seg[-1].n == branch[-1]:
                found = True
                break

        if not found or a == b:
            return [a]

        segs = traverse_directed_nodes(self.G, a, b)

        return segs

    def reorient_segments(self, segs, branch=None, stop_at_flexure=False):
        # First segment
        seg = segs[0]

        if branch is not None:
            if segment_to_branch_key(seg) != fs.branch_key(branch):
                seg = seg[::-1]

        if len(segs) < 2:
            return [seg]

        # If no reference branch is given, find a direction that is consistent with
        # the following segment
        if branch is None:
            a, b = seg[0].n, seg[-1].n
            next_ends = [segs[1][0].n, segs[1][-1].n]
            if not b in next_ends:
                seg = seg[::-1]

        oriented = [seg]
        for s1, s2 in zip(segs, segs[1:]):
            if s2[0].n != seg[-1].n:
                seg = s2[::-1]
            else:
                seg = s2
            if stop_at_flexure and (seg[0].n in self.Sd.flexures  or
                                  seg[0].n in self.Sd.null):
                break
            oriented.append(seg)
        return oriented

    def get_nodes_for_segment_ids(self, ids, disqualified=[]):
        nodes = set()
        visited = set()
        for s in ids:
            bid = self.segment_to_branch[s]
            nodes |= set(self.branches[bid])
            if s in self.disqualified:
                for bid in self.disqualified[s]:
                    if not bid in visited:
                        disqualified.append(self.branches[bid])
                        visited.add(bid)
                    nodes |= set(self.branches[bid])
        return nodes

    def get_branch_segment_and_hierarchy(self, branch, output={}):
        bid = BID(branch)

        if not 'hierarchy' in output:
            output['hierarchy'] = []

        if not bid in self.branch_to_segments:
            # Note we ignore any modification applied to multitraced segments
            seg = self.segment_from_branch(branch)
            output['hierarchy'].append({
            'segs':[copy.deepcopy(seg)],
                'branches':[branch],
                'disqualified':[]})

            return [seg], set(branch)

        sid = self.branch_to_segment(bid)

        seg_ids = self.get_segment_hierarchy_for_branch(branch)
        nodes = set()
        segs = []
        for s in seg_ids:
            segs.append(copy.deepcopy(self.segments[s]))


        # Usually we terminate the hierarchy at any elbow
        segs = self.reorient_segments(segs, branch, stop_at_flexure=False)

        # But in the case of loops, we need to terminate early, otherwise the stroke
        # will be repeated twice which can lead to problems.
        # (e.g. UnYetgul D, last blunt tip giving high cover)
        # A loop is esily detected once that path has been ordered, since it will begin and end with the same node
        if segs[0][0].n == segs[-1][-1].n:
            segs = self.reorient_segments(segs, branch, stop_at_flexure=True)

        disqualified = []
        nodes = self.get_nodes_for_segment_ids(seg_ids[: len(segs)], disqualified)

        # for s in seg_ids[:len(segs)]:
        #     nodes |= set(self.branches[self.segment_to_branch[s]])
        #     if s in self.disqualified:
        #         for bid in self.disqualified[s]:
        #             nodes |= set(self.branches[bid])


        output['hierarchy'].append({
            'segs':[copy.deepcopy(seg) for seg in segs],
            'branches':[self.branches[segment_to_bid(seg)] for seg in segs],
            'disqualified':disqualified})

        return segs, nodes

    def multitrace_segment(self, seg):
        self.multitraced.add(segment_to_bid(seg))

    def multitrace_branch(self, branch):
        self.multitraced.add(BID(branch))

    def singletrace_segments(self, segs):
        for seg in segs:
            bid = segment_to_bid(seg)
            if bid in self.multitraced:
                self.multitraced.remove(bid)

    def singletrace_branches(self, branches):
        for branch in branches:
            bid = BID(branch)
            if bid in self.multitraced:
                self.multitraced.remove(bid)

    def disqualify(self, seg, branches):
        for br in branches:
            self.grouped_directed.add(fs.branch_key(br))
            self.grouped_directed.add(fs.branch_key(br[::-1]))

        sid = self.branch_to_segment(
            segment_to_bid(seg)
        )  # list(self.branch_to_segments[segment_to_bid(seg)])[0]
        for br in branches:
            self.disqualified[sid].add(BID(br))
            self.disqualified_nodes |= set(br)
            self.disqualified_branches.add(BID(br))

        for br in branches:
            bid = BID(br)
            if bid in self.branch_to_segments:
                for sid in self.branch_to_segments[bid]:
                    self.discard_existing_segment(sid)

    def discard_existing_segment(self, sid):
        if not self.G.has_node(sid):
            debug_print("Trying to discard non-exisiting segment/node")
            # pdb.set_trace()
            return

        bors = list(self.G.neighbors(sid))
        remove_node_safe(self.G, sid)

        if bors:
            newsid = bors[0]
            self.disqualified[newsid] = (
                self.disqualified[newsid] | self.disqualified[sid]
            )

    def get_ligature_and_hermite_point(self, Sd, segment, C=set(), consider_forks=False):
        MA = self.Sd.MA
        vpos = MA.graph["vpos"]
        branch = [p.n for p in segment]
        ligature_inds, non_ligature_inds = ligature_and_non_ligature_segments(
            self.Sd, branch, C, consider_fork=consider_forks, get_indices=True
        )
        # if not ligature_inds:
        #    ligature_inds, non_ligature_inds = ligature_and_non_ligature_segments(self.Sd, branch, C, consider_fork=True, get_indices=True)

        # if len(non_ligature_inds) < 2:
        #     non_ligature_inds = list(range(len(branch)))
        #     ligature_inds = []

        if len(non_ligature_inds) <= 2:
            non_ligature_inds = [len(branch) - 1]  # list(range(1, len(branch)))
            ligature_inds = list(range(len(branch) - 1))
            # non_ligature_inds = list(range(len(branch))) #range(1, len(branch)))
            # ligature_inds = [0] #list(range(len(branch)-1))

        ligature_subsegment = [segment[i] for i in ligature_inds]
        subsegment = [segment[i] for i in non_ligature_inds]
        if len(subsegment) > 3:
            P = np.array([p.p for p in subsegment]).T
            T = tangent_cover(P, self.Sd.fskel.get_sleeve_tolerance(), False)
            p = P[:, 0]
            t = T[0]
        else:
            P = np.array([p.p for p in segment]).T
            T = tangent_cover(P, self.Sd.fskel.get_sleeve_tolerance(), False)
            p = segment[-1].p  # P[:,0]
            t = T[0]

        return ligature_subsegment, subsegment, p, t

    def connect_segments(self, seg1, seg2):
        s1 = self.set_segment(seg1)
        s2 = self.set_segment(seg2)
        self.G.add_edge(s1, s2)

    def connect_path(self, segs):
        sids = [self.set_segment(seg) for seg in segs]
        for s1, s2 in zip(sids, sids[1:]):
            self.G.add_edge(s1, s2)

    def draw_paths_plt(self, linewidth=3.0, alpha=1, only=set()):
        comps = list(connected_component_subgraphs(self.G))
        for i, comp in enumerate(comps):
            clr = plut.default_color(i)
            for si in comp.nodes():
                draw_path_segment(
                    self.Sd, self.segments[si], clr, linewidth=linewidth, alpha=alpha
                )

    def debug_paths_plt(self, linewidth=2.0, alpha=1, only=set()):
        plt.clf()
        plut.figure(3, 3)
        self.Sd.draw_shape_and_skeleton(skel_alpha=0.25)
        self.draw_paths(linewidth, alpha, only)
        plut.show()

    # endf

    def sort_nodes_top_left(self, candidate_nodes):
        MA = self.Sd.MA
        disks = MA.graph["disks"]
        pos = {n: disks[n].center for n in candidate_nodes}
        candidate_nodes = sorted(candidate_nodes, key=lambda n: pos[n][0] + pos[n][1])
        n = candidate_nodes[0]
        return n

    def find_path(self, comp):
        if len(comp) == 1:
            return [n for n in comp.nodes()]

        ends = [n for n in comp.nodes() if comp.degree(n) == 1]
        if not ends:
            nodes = defaultdict(list)
            for sid in comp.nodes():
                seg = self.segments[sid]
                nodes[seg[0].n].append(sid)
                nodes[seg[-1].n].append(sid)
            candidate_elbows = [
                n
                for n in nodes
                if n in self.Sd.flexures and self.Sd.flexures[n].kind == "elbow"
            ]
            if candidate_elbows:
                start_node = self.sort_nodes_top_left(candidate_elbows)
            else:
                candidate_flexures = [
                    n
                    for n in nodes
                    if n in self.Sd.flexures and self.Sd.flexures[n].kind == "flexure"
                ]
                if candidate_flexures:
                    start_node = self.sort_nodes_top_left(candidate_elbows)
                else:
                    start_node = self.sort_nodes_top_left(list(nodes.keys()))
            start = nodes[start_node][0]
        else:
            start = ends[0]

        next = list(comp.neighbors(start))[0]
        path = traverse_directed_nodes(comp, start, next)
        return path

    def path_with_replacements(self, segs, replacements=[]):
        ids = {segment_to_bid(seg): seg for seg in replacements}
        segs = [
            seg if not segment_to_bid(seg) in ids else ids[segment_to_bid(seg)]
            for seg in segs
        ]
        segs = self.reorient_segments(segs)
        return segments_to_path(segs)

    def get_piecewise_segments(self, path):
        segs = self.reorient_segments([self.segments[sid] for sid in path])
        pieces = [[segs[0]]]
        for seg in segs[1:]:
            if (
                seg[0].n in self.Sd.flexures
                and self.Sd.flexures[seg[0].n].kind == "elbow"
            ):
                pieces.append([seg])
            else:
                pieces[-1].append(seg)
        return pieces

    def discard_glue_paths(self):
        comps = list(connected_component_subgraphs(self.G))
        discarded = set()
        for comp in comps:
            ids = list(comp.nodes())
            nodes = self.get_nodes_for_segment_ids(ids)
            if not nodes - self.Sd.crossing_glue:
                discarded |= set(ids)
        debug_print("Discarding %d glue only segments" % (len(discarded)))
        for sid in discarded:
            remove_node_safe(self.G, sid)

    def get_scaffolds(self):
        comps = list(connected_component_subgraphs(self.G))
        scaffolds = []
        for i, comp in enumerate(comps):
            branches = []
            for s in comp.nodes():
                branch = self.branches[self.segment_to_branch[s]]
                branches.append(list(branch))
                if s in self.disqualified:
                    for bd in self.disqualified[s]:
                        branches.append(list(self.branches[bd]))
            scaffolds.append(branches)
        return scaffolds

    def draw_scaffold(self, linewidth=2.0, alpha=1, ioffset=1):
        comps = list(connected_component_subgraphs(self.G))
        for i, comp in enumerate(comps):
            clr = plut.default_color(i + ioffset)
            for s in comp.nodes():
                branch = self.branches[self.segment_to_branch[s]]
                draw_branch(self.Sd, branch, clr, linewidth=linewidth)
                if s in self.disqualified:
                    for bd in self.disqualified[s]:

                        draw_branch(
                            self.Sd,
                            self.branches[bd],
                            clr,
                            linewidth=linewidth,
                            linestyle=":",
                        )

    def draw_paths(self, linewidth=1.0, alpha=1, smooth=0, path_smooth=None, ioffset=1, color=None):
        rast = DiskRasterizer(self.Sd, raster_size=1024)
        inv_mat = np.linalg.inv(rast.mat)
        comps = list(connected_component_subgraphs(self.G))
        k = 0

        for i, comp in enumerate(comps):
            if color is None:
                clr = np.array(plut.default_color(i + ioffset))
            else:
                clr = color
            white = np.ones(3)
            clr = np.clip(clr + (white - clr) * (-0.4), 0, 1)
            path = self.find_path(comp)
            pieces = self.get_piecewise_segments(path)
            Ps = []
            for segs in pieces:
                # clr = plut.default_color(k)
                # k += 1
                # draw_path_segments(self.Sd, segs, clr, linewidth=linewidth, alpha=alpha)
                # continue

                imd = rast.create_image()
                Ps.append(
                    rast.draw_path_segment(
                        imd, segments_to_path(segs), smooth=path_smooth
                    )
                )
                im = np.array(imd[0])
                ctrs = find_contours(im)
                if ctrs:
                    ctrs = geom.affine_mul(inv_mat, ctrs)
                if smooth > 0:
                    ctrs = [geom.gaussian_smooth_contour(P, smooth) for P in ctrs]
                    # ctrs = [geom.uniform_sample_spline(P, self.Sd.ds, smooth_k=smooth) for P in ctrs]
                plut.fill_shape(ctrs, clr, alpha=alpha)

            plut.stroke_shape(
                Ps, np.array(clr) * 0.5, closed=False, linewidth=linewidth
            )

    def debug_paths(self, linewidth=2.0, alpha=1, smooth=0, only=set()):
        plt.clf()
        plut.figure(3, 3)
        self.Sd.draw_shape_and_skeleton(skel_alpha=0.25)
        self.draw_paths(linewidth, alpha, smooth)
        plut.show()
    # endf

# endcls


class Collapsed:
    ''' Takes care of "collapsing" multiple forks into one and
    keeping track of the concavitiy assignments and the incident branches.
    This is useful for compound splits, that separate more than one non-salient branch.
    It is used as a proxy in StrokeDecomposition to retrieve assignments and incident branches.
    Compound splits are computed in label_other_junctions'''
    def __init__(self, Sd):
        self.Sd = Sd
        # Maps from collapsed forks to all forks in group
        self.collapsed_groups = {}
        # Maps all collapsed forks to their representative fork
        self.collapsed_representatives = {}
        # Maps from a fork in a collapsed group to branches that are discarded
        self.collapsed_disqualified = {}

        self.collapsed_incident = {}

    def collapse_compound_split(self, split):
        Sd = self.Sd
        protruding = split.protruding
        group = set([branch[0] for branch in split.branches])

        # Compound split case
        branches = fork_group_incident_branches(Sd, group, skip_glue=False)
        protruding_ids = set([BID(branch) for branch in split.branches])
        combs = combinations(group, 2)
        glue = set()
        for fa, fb in combs:
            path = nx.shortest_path(Sd.MA, fa, fb)
            for n in path:
                glue = glue | set(path)

        disqualified_branches = [
            branch for branch in branches if branch_fully_covered(branch, glue)
        ]
        disqualified_branches += [branch for branch in split.branches[1:]]
        disqualified_ids = [BID(branch) for branch in disqualified_branches]

        incident = [
            branch for branch in branches if not BID(branch) in disqualified_ids
        ]

        if len(incident) != 3:
            pdb.set_trace()
            print("Houston, we have a problem")

        fork = protruding[0]
        for f in group:
            self.collapsed_representatives[f] = fork
        for f in group:
            self.collapsed_groups[f] = group
        for f in group:
            self.collapsed_incident[f] = incident

        # Adjust segment
        a, b = split.C
        pa, pb = Sd.fskel.feature_point(a), Sd.fskel.feature_point(b)
        protruding_seg = Sd.paths.get_branch_segment(protruding)
        protruding_seg[0].p = (pa + pb) / 2
        protruding_seg[0].r = geom.distance(pa, pb) / 2
        _, tip = get_tips(Sd, split.branches)
        protruding_seg[-1].p = tip
        protruding_seg[-1].r = protruding_seg[0].r
        protruding_seg = straighten_segment(protruding_seg)
        Sd.paths.set_segment(protruding_seg)

        # Disqualify
        Sd.paths.disqualify(protruding_seg, disqualified_branches)

    def get_fork_group(self, fork):
        if fork in self.collapsed_groups:
            return self.collapsed_groups[fork]
        return [fork]

    def get_incident_branches(self, fork):
        if fork in self.collapsed_incident:
            return self.collapsed_incident[fork]
        return fork_incident_branches(self.Sd, fork)

    def collapse_compound_splits(self):
        for a, b in self.Sd.H.edges():
            split = self.Sd.splits[pair(a, b)]
            if is_split_compound(split):
                self.collapse_compound_split(split)


class StrokeDecomposition:
    """Performs junction analyisis and stroke grouping.
    Splits are computed here also
    """

    def __init__(self, fskel):
        glob["Sd"] = self  # <- debug

        self.glyph_data = fskel.glyph_data

        self.fskel = fskel

        self.flexures = {}  # fskel.flexure_nodes
        # self.initial_flexures = fskel.flexure_nodes #<- Need to store this, since we might be adding flexures for
        self.flexure_nodes = {}  # set(fskel.flexure_nodes.keys())
        # self.fskel.assign_fork_concavities() #<- hack need to recompute fskel again
        self.branches = graph_branches(
            self.MA
        )  # , stop_nodes=self.flexure_nodes) #<- If this is necessary write why!
        # self.flexure_branches = graph_branches(self.MA, stop_nodes=self.flexures)
        self.branches_for_incidence = self.branches

        self.paths = PathBuilder(self, self.branches)

        self.disqualified_branches = set()

        self.protruding_directions = {}

        self.blunt_tips = {}
        self.elbows = {}
        self.elbow_concavities = set()

        self.concavity_radius_median = np.median(
            [f.r for f in fskel.features if f.sign < 0.0]
        )
        self.concavity_radius_std = max(
            10.0, np.std([f.r for f in fskel.features if f.sign < 0.0])
        )
        self.max_radius = fskel.max_radius
        self.mean_radius = fskel.mean_radius

        self.rect = geom.bounding_box(self.shape, padding=100)

        self.junctions = []
        self.junction_map = defaultdict(list)

        self.collapsed = Collapsed(self)

    # endf

    @property
    def ds(self):
        return self.fskel.ds

    @property
    def MA(self):
        return self.fskel.MA
    # endf

    @property
    def features(self):
        return self.fskel.features
    # endf

    @property
    def forks(self):
        return [n for n in self.MA if self.MA.degree(n) > 2]

    @property
    def shape(self):
        return self.fskel.shape
    # endf

    def radius_zscore(self, r):
        return (r - self.concavity_radius_median) / self.concavity_radius_std
    # endf

    @property
    def shape(self):
        return self.fskel.shape

    # endf

    def fork_pie(self, fork):
        incident = self.collapsed.get_incident_branches(fork)
        pie = fs.ForkPie(self.fskel, fork, branches=self.branches, incident=incident)
        return pie

    def fork_incident_branches(self, fork):
        return self.collapsed.get_incident_branches(fork)

    def fork_incident_branch(self, fork, i):
        branches = self.fork_incident_branches(fork)
        return branches[i]

    def fork_concavities(self, fork):
        C = set()
        group = self.collapsed.get_fork_group(fork)
        for f in group:
            C |= fork_concavities(self, f)
        return C

    def is_crossing_branch(self, branch):
        return fs.branch_key(branch) in self.crossing_branches

    def junction_types_for_fork(self, f):
        """ Return junction types for a given fork"""
        if not f in self.junction_map:
            return set()
        return set([jun.kind for jun in self.junction_map[f]])

    # endf

    def label_junctions(self, split_graph_callback=None, step_data={}, output={}):
        # Fork groups
        all_forks = [n for n in self.MA.nodes() if self.MA.degree(n) > 2]

        # # Fork graph, used to check if two forks are connected
        # forkG = nx.Graph()
        # for f in all_forks:
        #     forkG.add_node(f)
        # for f in forkG.nodes():
        #     branches = fork_incident_branches(self, f)
        #     for b in branches:
        #         if forkG.has_node(b[-1]):
        #             forkG.add_edge(f, b[-1])
        # self.forkG = forkG

        # Build split graph (vertices are concavities)
        H = create_split_and_concavity_graph(
            self, all_forks, callback=split_graph_callback, step_data=step_data
        )
        self.H = H

        # note actual splits are indexed by concavity pairs
        self.splits = H.graph["splits"]

        # split length and concavity radius stats
        features = self.fskel.features
        Cradii = np.array([f.r for f in features if f.sign < 0])
        max_concavity_radius = 1000.0
        if len(Cradii):
            max_concavity_radius = np.max(Cradii)
        if len(H.edges()):
            max_split_length = np.max([split_length(self, a, b) for a, b in H.edges()])
            av_split_length = np.mean([split_length(self, a, b) for a, b in H.edges()])
        else:
            max_split_length = self.fskel.max_radius * 2
            av_split_length = self.fskel.mean_radius * 2  # 1.
        self.max_concavity_radius = max_concavity_radius
        self.max_split_length = max_split_length
        self.av_split_length = av_split_length

        if 'steps' in step_data:
            step_data['steps'].append(copy.deepcopy(self))
        # Adjust compound splits
        self.collapsed.collapse_compound_splits()
        if 'steps' in step_data:
            step_data['steps'].append(copy.deepcopy(self))
            
        # TODO look at collapsed here...
        self.fork_pies = {}
        for f in all_forks:
            pie = self.fork_pie(f) #, branches=self.branches) 
            self.fork_pies[f] = pie

        output['junctions'] = {}

        # Compute crossings
        self.junctions = []
        label_crossings(self, H, all_forks, cfg.debug_crossings, step_data=step_data, output=output)
        self.connections = H.graph["connections"]

        # Remaining junction types
        debug_print("labelling remaining junction types")
        label_other_junctions(self, H, all_forks, step_data=step_data, output=output)


        # Interpret Y-junction types
        # interpret_Y_junctions(self)

        # Mark elbows, Y-junctions and connection forks
        self.elbows = {}
        self.Y_junctions = {}
        self.connection_forks = set()

        disks = self.MA.graph["disks"]
        for jun in self.junctions:
            if jun.kind == "elbow":
                self.elbows[jun.forks[0]] = jun
            elif jun.kind == "Y":
                self.Y_junctions[jun.forks[0]] = jun
            elif jun.kind == "connection":
                self.connection_forks |= set(jun.forks)

        # Mark multitraced nodes
        self.multitraced_nodes = set()
        for jun in self.junctions:
            if jun.kind == "Y":
                self.multitraced_nodes |= set(jun.branch)

        # Remove groups that are remaining from crossing paths
        # self.grouper.remove_superfluous_groups(self.crossing_glue)

    # endf

    #### Drawing utils
    def draw_shape(self):
        plut.fill_stroke_shape(
            self.fskel.shape, np.ones(3) * (0.95), np.ones(3) * 0.25, zorder=0
        )

    def draw_shape_and_skeleton(
        self,
        draw_features=True,
        draw_forks=False,
        draw_spokes=False,
        markersize=7,
        skel_alpha=1.0,
    ):
        # self.draw_shape()
        # plut.fill_stroke_shape(self.fskel.shape, np.ones(3)*(0.95), np.ones(3)*0.25, zorder=0)
        # plut.stroke_shape(self.fskel.shape, np.ones(3)*0.25, order=1)
        # pdb.set_trace()
        casa.draw_shape_and_skeleton(
            self.MA,
            draw_spokes=draw_spokes,
            draw_forks=draw_forks,
            skel_alpha=skel_alpha,
            features=draw_features
        )

        vpos = self.MA.graph["vpos"]
        # if draw_features:
        #     casa.draw_features(self.MA)

        if draw_forks:
            fs.draw_forks(self.fskel)
        # SMA = [branch_contour(branch, vpos) for branch in self.branches]
        # plut.stroke_shape(self.MA, np.ones(3)*0.5, closed=False) #, linestyle=':', alpha=0.4)
        # plut.stroke_shape(SMA, np.ones(3)*0.5, closed=False)

    # endf

    def draw_junctions(self, linewidth=1.0, radius=12.0):
        self.draw_junction_splits_and_concavities(linewidth, radius)
        for jun in self.junctions:
            if jun.kind == "flexure":
                # draw_flexure(self, jun)
                draw_elbow(self, jun, radius)
            elif jun.kind == "elbow":
                draw_elbow(self, jun, radius)
            elif jun.kind == "blunt":
                draw_blunt_tip(self, jun, radius)
            elif jun.kind == "null":
                draw_null_junction(self, jun)

    def draw_junction_splits_and_concavities(self, linewidth=1.0, radius=5):
        fskel = self.fskel
        disks = self.MA.graph["disks"]
        for jun in self.junctions:
            if jun.kind == "T":
                a, b = jun.C
                plut.draw_line(
                    fskel.feature_point(a),
                    fskel.feature_point(b),
                    plut.colors.cyan,
                    linewidth=linewidth,
                    linestyle=":",
                )
            elif jun.kind == "crossing":
                a, b = jun.data["splits"][0]
                plut.draw_line(
                    fskel.feature_point(a),
                    fskel.feature_point(b),
                    "r",
                    linewidth=linewidth * 0.5,
                    linestyle=":",
                )
                a, b = jun.data["splits"][1]
                plut.draw_line(
                    fskel.feature_point(a),
                    fskel.feature_point(b),
                    "r",
                    linewidth=linewidth * 0.5,
                    linestyle=":",
                )
            elif jun.kind == "Y":
                (f,) = jun.forks
                plt.text(*disks[f].center, "Y")
            for c in jun.C:
                plut.fill_circle(fskel.feature_point(c), radius, "r")

    def draw_blunt_tips(self):
        for fork, blunt in self.blunt_tips.items():
            draw_blunt_tip(self, blunt)

    # endf

    def draw_elbows(self):
        for fork, elbow in self.elbows.items():
            draw_elbow(self, elbow)

    # endf


# endcls


#### Drawing utils
def draw_elbow(Sd, elbow, r=10):
    if not cfg.draw_features:
        return
    disks = Sd.MA.graph["disks"]
    # plut.draw_arrow(disks[elbow.branch[0]].center, disks[elbow.branch[-1]].center, colors.elbow, linewidth=1.)
    plut.fill_centered_rect(
        disks[elbow.branch[0]].center, r * 2, colors.elbow, alpha=1.0, zorder=1000
    )  # , label='Blunt tip' if i==0 else None)


# endf


def draw_branch(Sd, branch, color, linewidth=1.0, linestyle="-", alpha=1.0):
    vpos = Sd.MA.graph["vpos"]
    P = branch_contour(branch, vpos)
    plut.stroke_poly(
        P, color, linewidth=linewidth, linestyle=linestyle, closed=False, alpha=alpha
    )


# endf


def draw_blunt_tip(Sd, blunt, r=10):
    if not cfg.draw_features:
        return
    disks = Sd.MA.graph["disks"]
    fork = blunt.forks[0]
    w = r * 2  # disks[fork].r * np.sqrt(2) * 0.5
    plut.fill_centered_rect(
        disks[fork].center, [w, w], colors.blunt, alpha=1.0, zorder=1000
    )


# endf


def draw_flexure(Sd, jun, radius=20):
    if not cfg.draw_features:
        return
    disks = Sd.MA.graph["disks"]
    fork = jun.forks[0]
    w = radius * 2
    plut.fill_centered_rect(
        disks[jun.branch[0]].center, w, colors.elbow, alpha=1.0, zorder=1000
    )  # , label='Blunt tip' if i==0 else None)
    # plut.fill_circle(disks[fork].center, 15, plut.colors.cyan)
    features = Sd.fskel.features
    (fi,) = jun.C
    f = features[fi]
    plut.stroke_circle(f.center, f.r, plut.colors.magenta)
    # draw_branch(Sd, jun.branch, 'c', linewidth=0.5, linestyle=':')


# endf


def draw_null_junction(Sd, jun, r=15):
    if not cfg.draw_features:
        return
    disks = Sd.MA.graph["disks"]
    fork = jun.forks[0]
    w = r * 2  # disks[fork].r * np.sqrt(2) * 0.5
    plut.fill_centered_rect(disks[fork].center, [w, w], "k")  # , alpha=0.5)
    # draw_branch(Sd, jun.branch, 'y', linewidth=1.)


# endf


def plot_edges(fskel, E, clr="r", linewidth=0.5):
    if type(fskel) == StrokeDecomposition:
        fskel = fskel.fskel

    for a, b in E:
        plut.draw_line(
            fskel.feature_point(a), fskel.feature_point(b), clr, linewidth=linewidth
        )
        # plut.fill_circle(fskel.feature_point(a), 10, clr)
        # plut.fill_circle(fskel.feature_point(b), 10, clr)


# endf

########### Debug plotting utils
# These are handy to plot state during an interactive debugging session


def debug_edges(fskel, E, draw_forks=False):
    plt.clf()
    plt.figure(figsize=(4, 4))
    fskel.draw_shape_and_skeleton(False)
    if draw_forks:
        fs.draw_forks(fskel)
    plot_edges(fskel, E, "r")
    # for a, b in E:
    #    plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), 'r')
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))


# endf


def debug_split_flow(Sd, a, b, forks, len=150):
    MA = Sd.MA
    vpos = MA.graph["vpos"]
    points = MA.graph["points"]
    fskel = Sd.fskel

    features = fskel.features
    plt.clf()
    plt.figure(figsize=(3, 3))
    fskel.draw_shape_and_skeleton()

    pa, pb = fskel.feature_point(a), fskel.feature_point(b)
    flow_dir = split_flow_direction(fskel, a, b, forks)
    n = geom.perp(geom.normalize(pa - pb))
    split_midp = (pa + pb) / 2
    ba = feature_bisector(fskel, a)
    bb = feature_bisector(fskel, b)
    plut.draw_line(pa, pb, "c")
    draw_tangent(pa, ba, "r", len=len)
    draw_tangent(pb, bb, "r", len=len)
    draw_tangent(split_midp, flow_dir, "m", len=len)
    draw_tangent(split_midp, n, "c", len=len)

    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))


# endf


def debug_edges_and_fork(fskel, E, fork):
    plt.clf()
    plt.figure(figsize=(3, 3))
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, E, "r")
    disks = fskel.MA.graph["disks"]
    plut.stroke_circle(
        disks[fork].center, disks[fork].r, np.ones(3) * 0.5, linewidth=0.5
    )
    # for a, b in E:
    #    plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), 'r')
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))


# endf


def debug_outline_edges(fskel, E):
    plt.clf()
    plt.figure(figsize=(6, 6))
    fskel.draw_shape_and_skeleton()
    points = fskel.MA.graph["points"]
    for a, b in E:
        plut.draw_line(points[a], points[b], "r")
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))


# endf


def debug_cuts(fskel, cuts):
    points = fskel.MA.graph["points"]
    plt.clf()
    plt.figure(figsize=(6, 6))
    fskel.draw_shape_and_skeleton()
    for a, b in cuts:
        plut.draw_line(points[a], points[b], "r")
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))


# endf


def debug_segment(Sd, pa, pb):
    plt.clf()
    plt.figure(figsize=(3, 3))
    Sd.fskel.draw_shape_and_skeleton()
    plut.draw_line(pa, pb, "r")
    plut.show(axis_limits=geom.bounding_box(Sd.fskel.shape, 100))


# endf


def debug_segments(Sd, segs):
    plt.clf()
    plt.figure(figsize=(3, 3))
    Sd.fskel.draw_shape_and_skeleton()
    for pa, pb in segs:
        plut.draw_line(pa, pb, "r")
    plut.show(axis_limits=geom.bounding_box(Sd.fskel.shape, 100))


# endf


def figure_salient_split(Sd, keys, a, b, filename="salient_split.pdf"):
    fskel = Sd.fskel
    plt.clf()
    plut.figure(3, 3)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, keys)
    plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), "k", linewidth=1.5)
    plut.setup()
    plt.savefig(filename)
    plt.show()


# endf


# def debug_plot(y, ind=None):
#     """ Debug plot y(x)"""
#     plt.clf()
#     plt.plot(y)
#     I = len(y)
#     if ind is not None:
#         plut.draw_marker([I[ind], y[ind]], "ro")
#     plt.show()


def debug_pie(
    Sd,
    fork,
    vals=[0.5, 0.5, 0.5],
    alpha=0.8,
    size=(4, 4),
    cmap="jet",
    shrink=1,
    extend="both",
):
    fskel = Sd.fskel
    pie = Sd.fork_pie(fork)
    plt.clf()
    plut.figure(*size)
    fskel.draw_shape_and_skeleton()
    bar = plut.ColorBar(vals, cmap=cmap)  # , vmin=0., vmax=1.)
    for i, (th1, th2) in enumerate(pie.sectors):
        plut.fill_circular_sector(
            pie.center,
            pie.r * max(0.5, bar.norm(vals[i])),
            th1,
            th2,
            bar.color(vals[i]),
            alpha=alpha,
        )
        plut.stroke_circular_sector(pie.center, pie.r, th1, th2, "k")
    # endfor
    bar.draw(shrink=shrink, extend=extend)
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))


# endf


def grid_at_points(p1, p2, subd=21, expandx=0, expandy=0.0, both_sides=False):
    d = p2 - p1
    l = geom.distance(p2, p1)
    u = geom.normalize(d)  # np.array([np.sign(d[0]),0])
    # geom.normalize(d) #geom.normalize(d)
    v = geom.perp(u)

    P = []
    T = []
    for y in np.linspace(-0.5 - expandy, 0.5 + expandy, subd):
        a, b = 0, 1.5
        if both_sides:
            a, b = -1.5, 1.5
        for x in np.linspace(a, b, subd):
            p = p1 + u * x * l + v * y * l
            t = geom.normalize(p - p1)
            P.append(p)
            T.append(t)

    return (p1, geom.normalize(p2 - p1)), np.array(P), np.array(T)


def debug_association(Sd, pi, pj, sigma_d=None, show_bar=False, scale=100, orient=True):
    from matplotlib.colors import Normalize
    import matplotlib.cm as cm

    plt.clf()
    plt.figure(figsize=(9, 9))
    plut.stroke_shape(Sd.shape, "k")

    (p1, t1), P, T = grid_at_points(pi[0], pj[0], both_sides=False)
    if sigma_d is None:
        sigma_d = geom.distance(pi[0], pj[0])
    if orient:
        sigma_d *= 0.35

    # plt.quiver(P, T)
    Tw = []
    W = []
    for p, t in zip(P, T):
        if not orient:
            t = pj[1]
            # t = geom.rotate_vector(t,-0.3)
        w = ernst_association(pi[0], pi[1], p, t, sigma_d, flip_first=True)
        if np.isnan(w):
            w = 0
        # if w < 0.1:
        #    w = 0
        W.append(w)
        Tw.append(t * w * scale)
    #
    #        if w > 0.03:
    #            plut.draw_line(p, p +  t*scale*w, 'k', alpha=1)
    # plut.fill_circle(p2, 13, 'r')

    W = np.array(W)
    # W = W/np.max(W)
    Tw = np.array(Tw)
    norm = Normalize()
    norm.autoscale(W)
    # norm = lambda x: x
    colormap = cm.jet
    scale = 700
    if orient:
        scale = 300
    quiv = plt.quiver(
        P[:, 0],
        P[:, 1],
        Tw[:, 0],
        -Tw[:, 1],
        color=colormap(norm(W)),
        scale=scale,
        minshaft=1,
        width=0.003,
        headwidth=0,
    )

    p, t = pj
    # t = geom.rotate_vector(t,-0.3)
    w2 = ernst_association(*pi, *pj, sigma_d, flip_first=True)

    if show_bar:
        m = cm.ScalarMappable(cmap=colormap)
        m.set_array(W)
        plt.colorbar(m, shrink=1, extend="both")
    # pdb.set_trace()
    # CB = plt.colorbar(quiv, shrink=0.6, extend='both')

    fs.draw_tangent(*pi, "k", 100, scale=5, linewidth=2.0)
    fs.draw_tangent(*pj, colormap(norm(w2)), 100, scale=5, linewidth=2.0)

    if show_bar:
        m = cm.ScalarMappable(cmap=colormap)
        m.set_array(W)
        plt.colorbar(m, shrink=1, extend="both")

    plut.show(axis=True)


def figure_Y_junction(Sd, fork, c, filename="Y-j.pdf"):
    fskel = Sd.fskel
    features = fskel.features
    disks = fskel.MA.graph["disks"]
    plt.clf()
    plut.figure(3, 3)
    fskel.draw_shape_and_skeleton(False)
    plut.stroke_circle(disks[fork].center, disks[fork].r, "c")
    plut.fill_circle(features[c].center, 20, "r")

    plut.setup()
    plt.savefig(filename)
    plt.show()


# endf


def figure_edges(fskel, edges, filename="edges.pdf"):
    plt.clf()
    plut.figure(6, 6)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, edges)
    plut.setup()
    plt.savefig(filename)
    plt.show()


# endf


def figure_crossing_graph(Sd, Zlocal, Zpruned, filename="crossing_graph.pdf"):
    fskel = Sd.fskel
    plt.clf()
    plut.figure(6, 3)
    plt.subplot(131)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, Zlocal.edges())
    plut.setup()

    plt.subplot(132)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, Zlocal.edges())
    E = []
    comps = connected_component_subgraphs(Zlocal)
    for comp in comps:
        cross = list(combinations([n for n in comp.nodes() if comp.degree(n) > 1], 2))
        for a, b in cross:
            if not Zlocal.has_edge(a, b):
                E.append((a, b))
    plot_edges(fskel, E, "c")
    plut.setup()

    plt.subplot(133)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, Zpruned.edges())
    plut.setup()

    plt.savefig(filename)
    plt.show()


# endf
