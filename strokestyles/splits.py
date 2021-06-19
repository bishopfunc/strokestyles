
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

from strokestyles.common import *
import cautograff as ag  # <- required for shape unions etc.


glob = {}  # globals for debug

#%cfg
# Configuration
# NB main areparamters are defined in config.py
cfg = config.cfg  # lambda: None

cfg.debug_flow = False
cfg.debug_branch_dir = False
cfg.debug_crossings = False


cfg.use_gestalt = False #True
cfg.use_proximity = False #True #True
cfg.simple_gestalt = True #False #False # corner_seq.svg for an example where ray intersection breaks

# intersections
cfg.use_sweepline = (
    False  # For splits Bentley Ottman might turn out to be slower than brute force
)
# Because of a very high number of intersections for all possible split combinations
# An ad hoc procedure would be much faster

pair = lambda a, b: frozenset([a, b])
BID = fs.BID

Split = namedtuple(
    "Split",
    "branches features hermite_pair_flow hermite_pair_side flow_dir protruding host fork a b num_intersecting_branches C intersection_verts gestalt",
)  # protruding')

def debug_print(s):
    if cfg.verbose:
        print(s)

def fskel_or_sd(v):
    if type(v) == fs.FeatureSkeleton:
        return v
    return v.fskel

######################################################################
## Splits core

def find_concavity_pair_side_hermite_pairs(fskel, a, b, f=None):
    fskel = fskel_or_sd(fskel)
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
    fskel = fskel_or_sd(fskel)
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

def segment_branch_intersections(fskel, branch, pa, pb, do_endpoint=False):
    """Returns intersections (positions, indices) between a branch and a split
    do_endpoint flag also includes the segment going from eventual terminal disk to outline
    """
    fskel = fskel_or_sd(fskel)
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


def is_split_internal(Sd, a, b, shape=[]):
    return pair(a, b) in Sd.internal_splits
# endf

def is_split_compound(split):
    return len(split.branches) > 1
# endf

def split_length(Sd, a, b):
    fskel = fskel_or_sd(Sd)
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
    #     incident = fs.fork_incident_branches(fskel, f)
    #     D = [fskel.branch_protruding_direction(fskel, branch) for branch in incident]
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

def discard_perceptually_invalid(Sd, H):
    discarded_edges = set()
    perceptually_valid_splits = set()

    for a, b in H.edges():
        # if pair(a,b) == pair(32,55):
        #     brk()
        # if pair(a,b) == pair(31,55):
        #     brk()

        # Trying to deprecate split gestalt
        if cfg.use_gestalt:
            # if pair(a,b) == pair(76, 79): # CORNER CASE anchor expansion hanzi 37276
            #     brk()
            if not local_convexity(Sd, a, b):
                discarded_edges.add((a,b))
            # if cfg.simple_gestalt:
            #     if not concavity_visibility(Sd, a, b):
            #         discarded_edges.add((a, b))
            #         continue
            # else:
            #     if not split_gestalt(Sd, a, b) > -(
            #     (np.sin(geom.radians(cfg.locally_convex_thresh))) ** 2
            #     ):
            #         discarded_edges.add((a, b))
            #         continue

        # make sure that split connects two compatible concavities
        # 1 - overlapping forks. 2 - connected by branch (this will be discarded, but available later for inferred edge splits)
        if cfg.use_proximity and not proximity(Sd, a, b):
            discarded_edges.add((a, b))
            continue
        perceptually_valid_splits.add(pair(a,b))

    for a, b in discarded_edges:
        remove_edge_safe(H, a, b)

    return perceptually_valid_splits

def discard_geometrically_invalid(Sd, H):
    fskel = Sd.fskel
    MA = Sd.MA
    features = MA.graph["features"]
    ds = fskel.ds

    # Concavities
    C = [fi for fi, f in enumerate(features) if f.sign < 0]

    combs = list(H.edges())

    preprocess_shape_fn = lambda Sd, C: clip.offset(Sd.shape, ds * 0.5)

    # Compute interections
    split_inside_intersections = defaultdict(list)
    split_outside_intersections = defaultdict(list)
    split_intersecting_branches = defaultdict(list)
    debug_intersections = set()
    geometrically_valid_splits = set()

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

    return geometrically_valid_splits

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
    structurally_valid_splits = set()

    # Perceptual constraints first
    # More efficient to this first, but needs to be done later if crossings use intersections
    perceptually_valid_splits = discard_perceptually_invalid(Sd, H)
    geometrically_valid_splits = discard_geometrically_invalid(Sd, H)

    discarded_edges = set()

    for c, (a, b) in enumerate(H.edges()):
        if cfg.verbose:
            utils.print_same_line("Processing split %d of %d" % (c, ns))

        key = pair(a, b)

        # Compute the split, more rules applied here should merge all into one func.
        intersection_data = Sd.split_branch_intersections[key]
        intersecting_branches = intersection_data["branches"]

        # brk()
        split = compute_split(Sd, intersecting_branches, a, b)
        if split is None:
            discarded_edges.add((a, b))
            continue

        structurally_valid_splits.add((a, b))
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
    Sd.structurally_valid_splits = structurally_valid_splits

    # discard 'mutex pairs'
    for a, b in discarded_edges:
        remove_edge_safe(H, a, b)

    if callback is not None:
        callback(Sd, geometrically_valid_splits, "geometrically_valid")
        callback(Sd, perceptually_valid_splits, "perceptually_valid")
        callback(Sd, structurally_valid_splits, "structurally_valid")

    keep_best_branch_splits(Sd, H, splits)
    discard_intersecting_splits(Sd, H)

    if callback is not None:
        callback(Sd, H.edges(), "candidate")

    Sd.selected_splits = list(H.edges())
    return H
# endf

# def compute_split(Sd, intersecting_branches, a, b):
#     """Create a split if it is possible given the branch configuration

#     Args:
#         Sd (object): StrokeDecomposition
#         intersecting_branches (list): branches intersecting the split a,b
#         a (int): feature index
#         b (int): feature index

#     Returns:
#         object or None: Split if valid, None otherwise
#     """
#     MA = Sd.MA
#     fskel = Sd.fskel

#     points = MA.graph["points"]
#     flexures = MA.graph["flexures"]
#     flexures = set(flexures.keys())
#     features = fskel.features

#     flow_dir = split_flow_direction(fskel, a, b)
#     split_midp = (points[features[a].i] + points[features[b].i]) / 2

#     if cfg.debug_flow:
#         plut.draw_line(
#             fskel.feature_point(a), fskel.feature_point(b), "c", linestyle=":"
#         )
#         fs.draw_tangent(split_midp, flow_dir, plut.colors.cyan)
#         fs.draw_tangent(fskel.feature_point(a), fskel.feature_bisector(a), "m")
#         fs.draw_tangent(fskel.feature_point(b), fskel.feature_bisector(b), "m")
#         for c in [a, b]:
#             for pt in fskel.feature_hermite_pairs(c):
#                 fs.draw_tangent(*pt, "c")

#     # if cfg.debug_branch_dir and pair(a, b) == pair(
#     #     2, 11
#     # ):  # <- hack for protruding direction figure generation
#     #     debug_dir = True
#     # else:
#     #     debug_dir = False
#     debug_dir = False

#     intersecting_ids = [BID(branch) for branch in intersecting_branches]
#     # Bug when same branch is added twice (see Hanzi 30928)
#     visited = set()
#     I = []
#     for i, br in enumerate(intersecting_branches):
#         k = fs.branch_key(br)
#         if k in visited:
#             continue
#         I.append(i)
#         visited.add(k)
#     intersecting_branches = [intersecting_branches[i] for i in I]
#     intersecting_ids = set([intersecting_ids[i] for i in I])

#     # if pair(a,b) == pair(57,55):
#     #     brk()

#     # Initial set of forks (with the exception of flexures)
#     FC = fskel.concavity_forks[a] | fskel.concavity_forks[b]
#     FC -= flexures

#     # Forks incident to intersecting branches
#     FB = set()
#     branch_forks = []
#     for branch in intersecting_branches:
#         branch_forks.append(set())
#         for n in [branch[0], branch[-1]]:
#             if MA.degree(n) > 2 and not n in flexures:
#                 FB.add(n)
#                 branch_forks[-1].add(n)

#     # Forks that are assigned to split and incident to intersecting branches
#     FI = FC & FB

#     if not FI:
#         return None

#     # identify common forks that are in FC and potentially compound configuration
#     potentially_compound = False

#     if len(intersecting_branches) > 1:
#         common_forks = branch_forks[0]
#         for forks, branch in zip(branch_forks[1:], intersecting_branches[1:]):
#             common_forks &= forks
#         common_forks = common_forks & FI
#         if not common_forks:
#             potentially_compound = True
#     else:
#         # Trivial case
#         common_forks = FI

#     if not potentially_compound:
#         # Check protruding directions
#         B_phidm = []
#         B_dm = []
#         B = []

#         # if pair(a,b)==pair(16,21):
#         #     brk()
#         if not fskel.concavity_forks[a] & fskel.concavity_forks[b]:
#             return None
#         for f in common_forks:
#             pie = fs.ForkPie(fskel, f, fskel.branches)
#             sa = pie.get_feature_sector(a)
#             sb = pie.get_feature_sector(b)
#             # if pair(a, b) == pair(1, 16):
#             #     brk()


#             if sa is None or sb is None:
#                 continue

#             # The branch is the one shared by (adjacent to) both sectors
#             common_branch = pie.get_common_adjacent_branch(sa, sb)
#             if common_branch is None: # sa==sb
#                 continue

#             considered = [common_branch]
#             # This is more robust, due to issues that can arise from "sectors" (e.g. see top left split in 38804 hanzi)
#             # Again wander if "split" gestalt is even necessary and where
#             # if (common_branch[-1] in fskel.concavity_forks[a] and
#             #     common_branch[-1] in fskel.concavity_forks[b]):
#             # If the other branch end is in FC, consider other direciton of traversal also
#             if common_branch[-1] in FC:
#                 considered.append(common_branch[::-1])

#             for branch in considered:
#                 dm = fs.branch_protruding_direction(
#                     Sd, branch, set([a, b]), debug_draw=debug_dir and i == 0
#                 )  # ,- hack for figure generation

#                 B_dm.append(dm)
#                 B_phidm.append(np.dot(flow_dir, dm))
#                 B.append(branch)

#         if not B:
#             return None

#         ind = np.argmax(B_phidm)
#         phidm = B_phidm[ind]
#         if phidm > 0: # Require consistent protruding dir and flow
#             protruding_branch = B[ind]
#             protruding = [protruding_branch]
#         else:
#             return None
#     else:
#         # The forks are the origins of the intersecting branches that are also in FC
#         protruding = []
#         for f in FI:
#             incident = fs.fork_incident_branches(Sd, f)
#             phidms = []
#             for branch in incident:
#                 dm = fs.branch_protruding_direction(
#                     Sd, branch, set([a, b]))
#                 phidms.append(np.dot(flow_dir, dm))

#             i = np.argmax(phidms)
#             if phidms[i] <= 0: # all phi . dm must be positive
#                 return None
#             protruding.append(incident[i])
#         # all branches must be non-salient
#         saliency = np.array([fs.branch_saliency(Sd, branch) for branch in protruding])
#         if np.any(saliency > cfg.branch_saliency_thresh):
#             return None
#         # select arbitrary branch
#         protruding_branch = protruding[0]

#     # Book-keeping
#     # sort concavities on sides of flow dir
#     C = [None, None]
#     for c in [a, b]:
#         cp = points[features[c].i]
#         # Note left_of is flipped as we are considering Y coordinate pointing down
#         if not geom.left_of(
#             cp, split_midp, split_midp + flow_dir
#         ):  # geompie.is_point_in_adjacent_sector(cp, split_branches[0], 0):
#             C[0] = c
#         else:
#             C[1] = c

#     if C[0] is None and C[1] is None:
#         pass
#     if C[0] is None:
#         C[0] = a if C[1] == b else b
#     if C[1] is None:
#         C[1] = a if C[0] == b else b

#     a, b = C
#     hermite_pair_flow = find_concavity_pair_flow_hermite_pairs(fskel, a, b, flow_dir)
#     hermite_pair_side = find_concavity_pair_side_hermite_pairs(fskel, a, b, flow_dir)

#     intersection_verts = set()

#     # Compute "host" branches
#     protruding_keys = [fs.branch_key(br) for br in protruding]
#     forks = set([br[0] for br in protruding])
#     host = []
#     for f in forks:
#         inc = fs.fork_incident_branches(Sd, f)
#         for br in inc:
#             if len(forks) > 1 and br[0] in forks and br[1] in forks:
#                 continue
#             if fs.branch_key(br) in protruding_keys:
#                 continue
#             host.append(br)
#     if len(host) != 2:
#         # pdb.set_trace()
#         print("did not identify 2 host branches??")
#         host = host[:2]

#     return Split(
#         branches=protruding,
#         features=C,
#         hermite_pair_flow=hermite_pair_flow,
#         hermite_pair_side=hermite_pair_side,
#         flow_dir=flow_dir,
#         protruding=protruding[0],
#         host=host,
#         fork=protruding[0][0],
#         a=features[a].i,
#         b=features[a].i,
#         num_intersecting_branches=len(intersecting_branches),
#         C=C,
#         intersection_verts=intersection_verts,
#         gestalt=split_gestalt(Sd, a, b),
#     )
# # endf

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

    # if cfg.debug_branch_dir and pair(a, b) == pair(
    #     2, 11
    # ):  # <- hack for protruding direction figure generation
    #     debug_dir = True
    # else:
    #     debug_dir = False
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

    # Initial set of forks (with the exception of flexures)
    FC = fskel.concavity_forks[a] | fskel.concavity_forks[b]
    FC -= flexures

    # Forks incident to intersecting branches
    FB = set()
    branch_forks = []
    for branch in intersecting_branches:
        branch_forks.append(set())
        for n in [branch[0], branch[-1]]:
            if MA.degree(n) > 2 and not n in flexures:
                FB.add(n)
                branch_forks[-1].add(n)

    # Forks that are assigned to split and incident to intersecting branches
    FI = FC & FB

    #if 534 in FC or 440 in FC:
    #    brk()
    if not FI:
        return None


    common_forks = fskel.concavity_forks[a] & fskel.concavity_forks[b]

    if common_forks:
        # Check protruding directions
        B_phidm = []
        B_dm = []
        B = []

        for f in common_forks:
            pie = fs.ForkPie(fskel, f, fskel.branches)
            sa = pie.get_feature_sector(a)
            sb = pie.get_feature_sector(b)
            # if pair(a, b) == pair(1, 16):
            #     brk()


            if sa is None or sb is None:
                continue

            # The branch is the one shared by (adjacent to) both sectors
            common_branch = pie.get_common_adjacent_branch(sa, sb)
            if common_branch is None: # sa==sb
                continue

            considered = [common_branch]
            # This is more robust, due to issues that can arise from "sectors" (e.g. see top left split in 38804 hanzi)
            # Again wander if "split" gestalt is even necessary and where
            # if (common_branch[-1] in fskel.concavity_forks[a] and
            #     common_branch[-1] in fskel.concavity_forks[b]):
            # # If the other branch end is in FC, consider other direciton of traversal also
            # #if common_branch[-1] in FC:
            #     considered.append(common_branch[::-1])

            for branch in considered:
                dm = fs.branch_protruding_direction(
                    Sd, branch, set([a, b]), debug_draw=debug_dir and i == 0
                )  # ,- hack for figure generation

                B_dm.append(dm)
                B_phidm.append(np.dot(flow_dir, dm))
                B.append(branch)

        if not B:
            return None

        ind = np.argmax(B_phidm)
        phidm = B_phidm[ind]
        if phidm > 0: # Require consistent protruding dir and flow
            protruding_branch = B[ind]
            protruding = [protruding_branch]
        else:
            return None
    else:
        # The forks are the origins of the intersecting branches that are also in FC
        protruding = []
        # brk()
        if len(intersecting_branches) < 2:
            return None

        # - Concavities are assigned to different but overlapping forks
        # - split intersects multiple branches that are incident to these forks

        # brk()
        # intersecting branches should not share any common forks
        # Important to check this, see configurations like 33951 hanzi
        common_branch_ends = set()
        for br in intersecting_branches:
            # No to intersecting branches should be incident
            #if br[0] in common_branch_ends or br[-1] in common_branch_ends:
            #    return None
            for n in [br[0], br[-1]]:
                if MA.degree(n) > 2:
                    common_branch_ends.add(n)

        #     sal = 1000
        #     branch = None
        #     for end in [br[0], br[-1]]:
        #         if MA.degree(end) < 3:
        #             continue
        #         incident = fs.fork_incident_branches(Sd, end)
        #         saliency = np.array([fs.branch_saliency(Sd, branch) for branch in incident])
        #         i = np.argmin(saliency)
        #         if saliency[i] < sal:
        #             sal = saliency[i]
        #             branch = incident[i]
        #     if branch is None:
        #         return None
        #     if sal > cfg.branch_saliency_thresh:
        #         return None
        #     dm = fs.branch_protruding_direction(Sd, branch, set([a, b]))
        #     if np.dot(flow_dir, dm) <= 0:
        #         return None
        #     protruding.append(branch)

        # for fa, fb in combinations(FI, 2):
        #     if not fs.disks_overlap(Sd, fa, fb):
        #         return None

        # There is no fork that has both concavities assigned to it
        # and the link intersects two or more branches
        # not sharing any endpoint. For each branch intersecting the split,
        # we select the endpoint with the least salient branch incident to it.


        # %\daniel{Not sure how but here the fact that the branches must be non-salient got lost. I need to work on this, also because it was necessary to add another constraint to the code: The branches should not have contact with other concavities except for the two defining the link. }
        # %\paul{We have not discussed concavities being assigned to branches, only to forks. And you need to give the criteria for case 2 in a way that makes it clear that it is mutually exclusive to case 1}
        # We consider the forks $\forki{i}$ %$F_{B}$
        # at the endpoints of the intersecting branches and find the branch $\branch_{i}$ with maximum projection
        # $\pdotf(\branch_{i},\forki{i},\C)$ among branches incident to each fork.
        # %in $(F_{i} \cup F_{j}) \cap F_{B}$.
        # %\paul{Next line, should it be $\fork_{i}$?}\daniel{yes, and $\C$}
        # If (i) all the projections $\pdotf(b_{i},\forki{i},\C)$ are positive,
        # (ii) all the branches $\branch_{i}$ are non-salient, (iii) none of the branches share a fork, and (iv) each branch $\branch_{i}$ has ribs terminating in only one concavity in $\C$, this
        # results in a special configuration we call a \textit{compound link}.

        # The split intersects two branches that are incident to two different forks, and
        # each the split concavities are each assigned to the
        # assigned
        # For each branch intersecting the split, find the least
        has_non_salient = False

        for branch in intersecting_branches:
            endforks = [n for n in [branch[0], branch[-1]] if (MA.degree(n) > 2 and
                                                               np.any([fs.point_in_disk(Sd.fskel,
                                                                                        Sd.disks[n].center,
                                                                                        f) for f in FC]))]

            if not endforks:
                continue
            incident = []

            for f in endforks:
                for br in fs.fork_incident_branches(Sd, f):
                    if (br[0] in common_branch_ends) and (br[-1] in common_branch_ends):
                        continue
                    incident.append(br)

            #brk()
            if not incident:
                return None

            projs = []
            for br in incident:
                #beta = fs.branch_saliency(Sd, br)
                #saliency.append(beta)
                dm = fs.branch_protruding_direction(Sd, br, set([a, b]))
                projs.append(np.dot(flow_dir, dm))

            # Find largest projection branch
            i = np.argmax(projs)
            if projs[i] <= 0:
                return None

            br = incident[i]

            beta = fs.branch_saliency(Sd, br)
            if beta < cfg.branch_saliency_thresh:
                has_non_salient = True

            protruding.append(br)


        # at least one protruding branch should be non-salient
        if not has_non_salient:
            return None

        # for f in FI:
        #     incident = fs.fork_incident_branches(Sd, f)
        #     phidms = []

        #     for branch in incident:
        #         dm = fs.branch_protruding_direction(
        #             Sd, branch, set([a, b]))
        #         phidms.append(np.dot(flow_dir, dm))

        #     i = np.argmax(phidms)
        #     if phidms[i] <= 0: # all phi . dm must be positive
        #         return None
        #     protruding.append(incident[i])

        # # selected branches should not share a vertex (e.g. Adobe Kaiti Std R: 法)
        ins = set.intersection(*[set(b) for b in protruding])
        if ins:
            return None
        # brk()

        # # all branches must be non-salient
        # saliency = np.array([fs.branch_saliency(Sd, branch) for branch in protruding])
        # if np.any(saliency > cfg.branch_saliency_thresh):
        #     return None
        # Don't accept split if any selected branch has a rib terminating in a concavity that is not the split's concavity
        for br in protruding:
            Cb = fskel.branch_concavities(br)
            if Cb - set([a, b]):
                return None
        # select arbitrary branch
        protruding_branch = protruding[0]

    # Book-keeping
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
        inc = fs.fork_incident_branches(Sd, f)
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

def split_good_continuation(Sd, split):
    fskel = Sd.fskel
    hermite_pair = split.hermite_pair_side
    sigma_d = Sd.mean_radius * np.sqrt(2) * 2
    association = fs.hermite_association(Sd, *hermite_pair[0], *hermite_pair[1], sigma_d)
    a, b = split.features
    #association_bi = fs.hermite_association(Sd, fskel.feature_point(a), fskel.feature_bisector(a),
    #                                            fskel.feature_point(b), fskel.feature_bisector(b),
    #                                        sigma_d)

    return association  #+ association_bi

def split_score(Sd, split):
    fskel = Sd.fskel
    MA = Sd.MA
    disks = MA.graph["disks"]
    features = Sd.fskel.features
    a, b = split.features
    fork_pos = disks[split.protruding[0]].center
    hermite_pair = split.hermite_pair_side

    #sigma_d = Sd.mean_radius * 2 * np.sqrt(2)
    association = split_good_continuation(Sd, split) #fs.hermite_association(Sd, *hermite_pair[0], *hermite_pair[1], sigma_d)
    l= geom.distance(hermite_pair[0][0], hermite_pair[1][0])
    rfactor = np.exp(-(features[a].r + features[b].r)/ (Sd.concavity_radius_max)) #/2)) #l)
    beta = fs.branch_saliency(Sd, split.protruding)

    std_shortcut = Sd.fskel.median_radius #Sd.fskel.median_radius #Sd.max_radius # #Sd.max_radius
    shortcut_saliency = cfg.shortcut_weight * np.exp(
        -l / (2*std_shortcut) #*split.num_intersecting_branches) #(Sd.mean_radius) # See cross-tester for why we need 2 max radius
    )  # / (2*Sd.max_radius**2)) #Sd.av_split_length**2))

    #association_bi = fs.hermite_association(Sd, fskel.feature_point(a), *hermite_pair[1], sigma_d)
    #return association


    #return association + features[a].saliency*features[b].saliency + shortcut_saliency #*rfactor #*shortcut_saliency
    return association + rfactor #* shortcut_saliency #*rfactor #*shortcut_saliency
#
    #l = split_length(Sd, a, b)

    std_shortcut = Sd.fskel.median_radius #Sd.fskel.median_radius #Sd.max_radius # #Sd.max_radius
    shortcut_saliency = cfg.shortcut_weight * np.exp(
        -l / (2*std_shortcut) #*split.num_intersecting_branches) #(Sd.mean_radius) # See cross-tester for why we need 2 max radius
    )  # / (2*Sd.max_radius**2)) #Sd.av_split_length**2))
    # Might be useful to prioritize cuts by number of branch intersections
    #
    d = geom.distance(fskel.feature_point(a), fskel.feature_point(b))
    association = fs.hermite_association(Sd, *hermite_pair[0], *hermite_pair[1])  #
    #association *= features[a].saliency * features[b].saliency
    
    dm = fs.branch_protruding_direction(Sd, split.protruding, set([a, b]))
    flow = split.flow_dir

    distance_to_fork_saliency = np.exp(-geom.point_line_distance(fork_pos,
                                                                 fskel.feature_point(a),
                                                                 fskel.feature_point(b)) / (2*std_shortcut))
    # score = (beta +
    #          features[a].saliency + features[b].saliency + # + features[b].saliency)/2 +
    #          shortcut_saliency +
    #          association)
    # Doing this will require taking good continuation when prioritizing splits
    # See HeavyHeap R
    score = shortcut_saliency * association # (shortcut_saliency * distance_to_fork_saliency)
    # score = (beta *
    #          features[a].saliency * features[b].saliency *
    #          shortcut_saliency *
    #          np.dot(dm, flow))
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
def old_sidedness(p, q, b1, b2):
    d = geom.normalize(p - q)
    theta = np.arctan2(d[1], d[0])
    b1 = np.arctan2(b1[1], b1[0])
    b2 = np.arctan2(b2[1], b2[0])
    return np.sin(b1 - theta) * np.sin(b2 - theta)
# endf

def wedge(a, b):
    return a[0]*b[1] - a[1]*b[0]

def sidedness(p, q, b1, b2):
    d = geom.normalize(q - p)
    b1 = geom.normalize(b1)
    b2 = geom.normalize(b2)
    return wedge(b1, d) * wedge(-d, b2)
#endf

def concavity_visibility(Sd, a, b):
    fskel = Sd.fskel


    pair_a = fskel.feature_hermite_pairs(a)
    pair_b = fskel.feature_hermite_pairs(b)
    for pa, ta in pair_a:
        for pb, tb in pair_b:
            # if pair(a, b) == pair(1, 22):
            #     brk()

            res, ins = geom.ray_intersection(pa, pa-ta, pb, pb-tb)
            if res:
                return True
    return False

def split_gestalt(Sd, a, b):
    fskel = Sd.fskel

    p1 = fskel.feature_point(a)
    p2 = fskel.feature_point(b)
    b1 = feature_bisector(fskel, a)
    b2 = feature_bisector(fskel, b)
    mid = split_midpoint(fskel, a, b)
    d = geom.normalize(p2 - p1)
    #if pair(a,b) == pair(20,6):
    #    brk()
    # if cfg.simple_gestalt:
    #     return sidedness(p1, p2, b1, b2)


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
    if cfg.simple_gestalt:
        if not concavity_visibility(Sd, a, b):
            return False
    else:
        if not split_gestalt(Sd, a, b) > -(
                    (np.sin(geom.radians(cfg.locally_convex_thresh))) ** 2
                    ):
            return False
    return True

# def local_convexity(Sd, a, b):
#     # Simple variant, does not work well
#     fskel = Sd.fskel

#     TA = fskel.feature_tangents[a]
#     TB = fskel.feature_tangents[b]
#     pa = fskel.feature_point(a)
#     pb = fskel.feature_point(b)
#     b1 = feature_bisector(fskel, a)
#     b2 = feature_bisector(fskel, b)
#     d = geom.normalize(pb - pa)
#     #return abs(geom.angle_between()
#     n = geom.perp(d)
#     # brk()
#     c = [[np.dot(n, ta) * np.dot(n, tb) for tb in TB] for ta in TA]
#     return np.max(c)
# # endf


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

def plot_edges(fskel, E, clr="r", linewidth=0.5):
    for a, b in E:
        plut.draw_line(
            fskel.feature_point(a), fskel.feature_point(b), clr, linewidth=linewidth
        )
# endf

def debug_edges(fskel, E, draw_forks=False, figsize=(4,4)):
    fskel = fskel_or_sd(fskel)
    plt.clf()
    plt.figure(figsize=figsize)
    fskel.draw_shape_and_skeleton(False)
    if draw_forks:
        fs.draw_forks(fskel)
    plot_edges(fskel, E, "r")
    # for a, b in E:
    #    plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), 'r')
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))


# endf
