""" Junction analisys and segmentation
"""

from importlib import reload
import time, math, pdb, copy, os, sys, pprint
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import random

from scipy.ndimage.filters import gaussian_filter1d
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils

import autograff.geom.euler_spiral as es
from scipy.stats import dirichlet
import autograff.imaging as imaging
from scipy.interpolate import interp1d

from autograff.geom.simplify import dce, dp_simplify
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
import strokestyles.splits as spl
import strokestyles.junctions as jn
import strokestyles.stroke_graph as sg
from strokestyles.disk_rasterizer import DiskRasterizer

reload(geom)
reload(graph)
reload(casa)
reload(ccc)
reload(fs)
reload(cmn)
reload(imaging)
reload(spl)
reload(sg)
reload(jn)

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

cfg.create_training_data = False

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


cfg.use_ligature_influence_point = False
cfg.piecewise_elbows = True
cfg.rasterize_disjoint_segments = False
cfg.fit_with_MA_disks = False

cfg.use_oriented_chamfer = True
cfg.use_simplex = False

imaging.cfg.kernel_size = 5 # Kernel size for morphological opening when computing cover score

datastore = DataStore()
datastore_train = DataStore()
datastore_test = DataStore()

cfg.train_examples = {}
cfg.test_examples = {}
cfg.training_path = ''

def train(path):
    datastore.load(path)

def debug_print(s):
    if cfg.verbose:
        print(s)

# Main helper function
def create_stroke_decomposition(input, size=150, flip_y=False, union=False, label_junctions=True):
    if type(input) == tuple:
        db, name, char = input
        shape, glyph_data = cmn.load_glyph(db, name, char, size)
    elif '.svg' in input:
        shape, glyph_data = cmn.load_svg(input, size=size, flip_y=flip_y, union=union)
    MA, exterior_MA, features = casa.compute_skeleton_and_features(shape)
    fskel = fs.FeatureSkeleton(shape, MA, exterior_MA, glyph_data)
    Sd = StrokeDecomposition(fskel)
    if label_junctions:
        Sd.label_junctions()
    return Sd


def debug_error(msg):
    print(msg)
    # pdb.set_trace()
# endf

pair = lambda a, b: frozenset([a, b])
BID = fs.BID

Connection = namedtuple("Connection", "A B hermite_a hermite_b glue")
ForkGroup = namedtuple("ForkGroup", "forks glue_nodes")


def get_MA(fskel_or_MA):
    if type(fskel_or_MA) == nx.Graph:
        MA = fskel_or_MA
        assert endpoints is None
    else:
        MA = fskel_or_MA.MA
    return MA


from scipy.special import erf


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
    if not force_segmentation:
        beta, s = fs.branch_saliency(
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
    beta, s = fs.branch_saliency(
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


######################################################################
## fork incident branches and concavities


# def fork_concavities(Sd, fork):
#     return Sd.fskel.fork_concavities[fork]
# # endf



def edge_side(p, a, b):
    """ On which side of segment a,b is point p"""
    d = geom.normalize(p - b)
    n = geom.perp(geom.normalize(b - a))
    return np.sign(np.dot(n, d))
# end



def debug_ligatures(Sd, branches, C, consider_fork=False):
    plut.figure(4,4)
    Sd.draw_shape_and_skeleton()
    for branch in branches:
        lig, _ = fs.ligature_and_non_ligature_segments(Sd, branch, C, consider_fork)
        if lig:
            draw_branch(Sd, lig, 'r', linewidth=1.5)
    plut.show()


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
            Sd, branch, debug_draw=True, get_stickout=True, vinv_in=vinv, force_segmentation=True
        )
    else:
        beta, s = fs.branch_saliency(Sd, branch, debug_draw=True, get_stickout=True)

    plt.title("$\\beta=%.3f, s=%.3f$" % (beta, s))
    plut.show()
# endf


def splits_association(Sd, H, si, sj, debug_draw=False):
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

    # if si==pair(13,28) or sj==pair(13,28):
    #     brk()
    if spl.splits_intersect(si, sj, features, points):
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

    if not spl.concavity_visibility(Sd, *ssl):
        return not_associated
    if not spl.concavity_visibility(Sd, *ssr):
        return not_associated

    # This does not work for ligature-5.svg
    # if not spl.is_split_internal(Sd, *ssl, shape=offset_shape):
    #     #brk()
    #     #spl.is_split_internal(Sd, *ssl, shape=offset_shape)
    #     return not_associated
    # if not spl.is_split_internal(Sd, *ssr, shape=offset_shape):
    #     # brk()
    #     return not_associated

    pair_l = spl.find_concavity_pair_side_hermite_pairs(fskel, *ssl)
    pair_r = spl.find_concavity_pair_side_hermite_pairs(fskel, *ssr)

    pair_lp = spl.find_concavity_pair_flow_hermite_pairs(fskel, *ssl)
    pair_rp = spl.find_concavity_pair_flow_hermite_pairs(fskel, *ssr)


    if debug_draw:
        fs.debug_hermite_pair(fskel, pair_l)
        fs.debug_hermite_pair(fskel, pair_r)

    if not spl.are_splits_opposing(fskel, split_i, split_j):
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
    sali = fs.branch_saliency(Sd, split_i.protruding)
    salj = fs.branch_saliency(Sd, split_j.protruding)
    if sali < cfg.branch_saliency_thresh:
        pair_l[0] = (pair_l[0][0], split_i.flow_dir)
        pair_r[0] = (pair_r[0][0], split_i.flow_dir)
    if salj < cfg.branch_saliency_thresh:
        pair_l[1] = (pair_l[1][0], split_j.flow_dir)
        pair_r[1] = (pair_r[1][0], split_j.flow_dir)

    # Same drill for inferred edges, if these represent a split
    if pair(*ssl) in Sd.splits:
        split = Sd.splits[pair(*ssl)]
        sal = fs.branch_saliency(Sd, split.protruding)
        if sal < cfg.branch_saliency_thresh:
            pair_lp[0] = (pair_lp[0][0], split.flow_dir)
            pair_lp[1] = (pair_lp[1][0], split.flow_dir)

    if pair(*ssr) in Sd.splits:
        split = Sd.splits[pair(*ssr)]
        sal = fs.branch_saliency(Sd, split.protruding)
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
    # for p, pp in [(pair_l, pair_lp), (pair_r, pair_rp)]:
    #     total_angle = (abs(geom.angle_between(p[0][1], pp[0][1])) +
    #            abs(geom.angle_between(p[1][1], pp[1][1])))
    #     if geom.degrees(total_angle) > 180 + 45: #60: #45:
    #         return not_associated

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

def create_crossing_path(Sd, split_i, split_j, branch_path, multitraced, output={}):
    crossing_path = [Sd.paths.get_branch_segment(b) for b in branch_path]
    seg_i = Sd.paths.get_branch_segment(split_i.protruding)
    seg_j = Sd.paths.get_branch_segment(split_j.protruding)
    seg_i, crossing_path, seg_j = jn.adjust_crossing_path(
        Sd, seg_i, crossing_path, seg_j, split_i, split_j, output
    )

    if multitraced:
        for seg in crossing_path:
            Sd.paths.multitrace_segment(seg)

    path = [seg_i] + crossing_path + [seg_j]
    # pdb.set_trace()
    Sd.paths.connect_path(path)
    # Sd.paths.add_crossing(path)

    # if len(A) > 1:
    #     Sd.paths.disqualify(seg_i, A[1:])
    # if len(B) > 1:
    #     Sd.paths.disqualify(seg_i, B[1:])


def reorient_branch_sequence(branches, start):
    """ Makes sure a seqence of branches is oriented along a path beginning at start"""
    oriented = []
    for branch in branches:
        if branch[0] != start:
            branch = branch[::-1]
        oriented.append(branch)
        start = branch[-1]
    return oriented

def neighboring_edges(G, a, b):
    e = pair(a, b)
    edges = set()
    for v1 in [a, b]:
        for v2 in G.neighbors(v1):
            if pair(v1, v2) != e:
                edges.add(pair(v1, v2))
    return edges

def create_split_groups(Sd, H):
    uf = UnionFind()

    #brk()
    H_components = list(connected_component_subgraphs(H))
    for i, comp in enumerate(H_components):
        keys = list(comp.edges())
        if keys:
            uf.union(*[pair(*s) for s in keys])

    branch_to_splits = defaultdict(set)
    for a, b in H.edges:
        s = pair(a, b)
        split = Sd.splits[s]
        branch_to_splits[BID(split.protruding)].add(s)

    for bid, keys in branch_to_splits.items():
        if len(keys) > 1:
            uf.union(*keys)

    split_groups = {}
    for i, keys in enumerate(uf.get_sets().values()):
        for s in keys:
            split_groups[s] = i

    return split_groups

def create_split_groups_ligature(Sd, H):
    ''' Create split groups based on common ligature'''
    fskel = Sd.fskel
    uf = UnionFind()

    regions_to_splits = defaultdict(set)
    for a, b in H.edges():
        key = pair(a, b)
        ra = fskel.concavity_to_ligature_region[a]
        rb = fskel.concavity_to_ligature_region[b]
        regions_to_splits[ra].add(key)
        regions_to_splits[rb].add(key)

    split_groups = {}

    # for r, keys in regions_to_splits.items():
    #     uf.union(*keys)

    # for i, keys in enumerate(uf.get_sets().values()):
    #     for s in keys:
    #         split_groups[s] = i

    for r, keys in regions_to_splits.items():
        for s in keys:
            split_groups[s] = r

    return split_groups

def splits_for_ligature_regions(Sd, H):
    ''' groups splits based on common ligature'''
    fskel = Sd.fskel
    uf = UnionFind()

    regions_to_splits = defaultdict(set)
    for a, b in H.edges():
        key = pair(a, b)
        ra = fskel.concavity_to_ligature_region[a]
        rb = fskel.concavity_to_ligature_region[b]
        regions_to_splits[ra].add(key)
        regions_to_splits[rb].add(key)

    return [splits for splits in regions_to_splits.values()]


def label_crossings_for_splits(Sd, split_keys, force_multitrace=False, output={}):
    fskel = Sd.fskel
    MA = Sd.MA
    H = Sd.H
    splits = Sd.splits

    # All combinations of splits
    combs = list(combinations(split_keys, 2))

    W = []
    pairs = []
    paths = []
    glue = set()

    for si, sj in combs:
        split_i = splits[si]
        split_j = splits[sj]

        # Can't share concavity
        if set(si) & set(sj):
            continue

        a1, a2 = splits_association(Sd, H, si, sj) #, offset_shape)
        w = a1 * a2

        if w >= cfg.crossing_association:
            try:
                path = nx.shortest_path(MA, split_i.fork, split_j.fork)
                glue |= set(path)
                paths.append(path)
                pairs.append((si, sj))
                W.append(w)

            except nx.NetworkXNoPath:
                pdb.set_trace()
                print("Could not create path")

    # exterior (non-nested) split pairs,
    # do not have a protruding branch covered by crossing path of another pair
    unnested = []
    for i, p in enumerate(pairs):
        nested = False
        for si in p:
            split = splits[si]
            P = set(split.protruding[1:])
            if not P - glue:
                nested = True
                break
        if nested:
            continue
        unnested.append(i)
    W = [W[i] for i in unnested]
    pairs = [pairs[i] for i in unnested]
    paths = [paths[i] for i in unnested]

    # Sort by decreasing good continuation
    I = np.argsort(W)[::-1]
    pairs = [pairs[i] for i in I]
    paths = [paths[i] for i in I]
    W = [W[i] for i in I]


    discarded = set()
    parsed_forks = set()
    crossing_glue = set()

    crossings = []
    crossings_connections_paths = []
    protruding_nodes = [] #set()
    splits_debug = []

    paired = set()
    add_paired = lambda p: paired.add(pair(*p))

    for i, (si, sj) in enumerate(pairs):
        # Check if splits are already part of a crossing
        # Old London X for a case where this breaks, the test below should be sufficient
        if si in paired or sj in paired:
            continue

        split_i = splits[si]
        split_j = splits[sj]
        hermite_i = split_i.hermite_pair_flow
        hermite_j = split_j.hermite_pair_flow

        branch_i = split_i.protruding
        branch_j = split_j.protruding

        # Create resulting path
        branches = Sd.paths.branch_path(branch_i, branch_j)[1:-1]
        glue = set(sum(branches, []))

        crossing_glue |= glue

        # Now update the protrusions for this crossing
        #protruding_nodes += [split_protruding[si], split_protruding[sj]]
        splits_debug += [(si, sj), (si, sj)]

        branch_path = reorient_branch_sequence(branches, branch_i[0])

        # Stores information on connected path between disjoint branches
        connection = Connection(A=[branch_i], B=[branch_j], hermite_a=hermite_i, hermite_b=hermite_j, glue=glue)

        # Compute potential junction
        # Inferred edges
        inferred_1 = pair(
            splits[si].C[0], splits[sj].C[1]
        )  # [hermite_i[0], hermite_j[1]]
        inferred_2 = pair(
            splits[si].C[1], splits[sj].C[0]
        )  # pair2 = [hermite_i[1], hermite_j[0]]

        C = set(list(si) + list(sj))

        jun = jn.Junction(
            forks=[branch_i[0], branch_j[0]],
            kind="crossing",
            glue_nodes=glue,
            branch=[],
            C=C,
            data={
                "splits": [si, sj],
                "inferred": pair(inferred_1, inferred_2),
                "key": pair(si, sj),
                "disqualified": [], #disqualified_branches
                #"crossing_path": glue_paths[0],
            },
        )

        crossings_connections_paths.append((jun, connection, branch_path))

        add_paired(si)
        add_paired(sj)

    crossing_to_path_bids = []
    for jun, connection, branch_path in crossings_connections_paths:
        crossing_to_path_bids.append(set([BID(b) for b in branch_path]))



    for i, (jun, connection, branch_path) in enumerate(crossings_connections_paths):

        multitraced = False
        for j, bids in enumerate(crossing_to_path_bids):

            if i==j:
                continue
            if bids & crossing_to_path_bids[i]:
                multitraced = True
        #if not overlap:
        #   continue

        si, sj = jun.data['splits']

        # Store branches covered by crossing
        # This will be used later to determine which forks might still need to be processed
        for branch in connection.A + connection.B:
            Sd.crossing_branches.add(fs.branch_key(branch))
            Sd.crossing_connected_branch_keys.add(fs.branch_key(branch))


        split_i, split_j = splits[si], splits[sj]

        crossing_output = {}
        create_crossing_path(Sd, split_i, split_j,
                             branch_path,
                             multitraced or force_multitrace,
                             crossing_output)
        #brk()

        Sd.crossing_glue |= connection.glue

        Sd.connections[pair(si, sj)] = connection

        # discard any split (globally) in the way between a crossing pair
        for a, b in H.edges():
            s = pair(a, b)
            split = splits[s]
            if split.protruding[1] in glue:
                discarded.add(s)
        # endfor
        discarded.add(si)
        discarded.add(sj)

        crossing_output['jun'] = jun
        output['junctions'][frozenset([branch_i[0],
                                       branch_i[-1],
                                       branch_j[0],
                                       branch_j[-1]])] = dict(crossing = crossing_output)

        Sd,crossings.append(jun)
        Sd.junctions.append(jun)
    #endfor

    # Discard
    for a, b in discarded:
        remove_edge_safe(H, a, b)
    # endfor

    return paired

def label_crossings(Sd, all_forks, debug_draw=False, step_data={}, output={}):
    fskel = Sd.fskel
    MA = Sd.MA
    H = Sd.H

    # offset_shape = clip.offset(
    #     Sd.shape, fskel.ds * 2
    # )  # Magnificat -> ds is not sufficient

    Sd.crossing_connected_branch_keys = set()
    Sd.connections = {}

    groups = splits_for_ligature_regions(Sd, H)
    #brk()
    for split_keys in groups:
        label_crossings_for_splits(Sd, split_keys, output=output)

def post_label_crossings(Sd, output={}):
    # Group all T-junctions that are incident to a common stroke path
    # and have fork disks in MA that intersect
    # Connected components of stroke graph
    disks = Sd.fskel.disks

    comps = connected_component_subgraphs(Sd.paths.G)
    stroke_groups = defaultdict(set)
    for i, G in enumerate(comps):
        for sid in G.nodes():
            stroke_groups[sid].add(i)

    Ts = [jun for jun in Sd.junctions if jun.kind=='T']
    uf = UnionFind()

    combs = combinations(range(len(Ts)), 2)
    for i, j in combs:
        id_i = Sd.paths.branch_to_segment_id(BID(Ts[i].data['host_branches'][0]))
        id_j = Sd.paths.branch_to_segment_id(BID(Ts[j].data['host_branches'][0]))
        if not (stroke_groups[id_i] & stroke_groups[id_j]):
            continue
        seg_i = Sd.paths.get_branch_segment(Ts[i].data['protruding_branch'])
        seg_j = Sd.paths.get_branch_segment(Ts[j].data['protruding_branch'])
        d = geom.distance(seg_i[0].p, seg_j[0].p)
        fork_i, = Ts[i].forks
        fork_j, = Ts[j].forks
        if d > disks[fork_i].r and d > disks[fork_j].r:
            continue
        uf.union(i, j)

    groups = []
    split_to_Ts = {}

    for inds in uf.get_sets().values():
        split_keys = set()
        for i in inds:
            jun = Ts[i]
            a, b = jun.C
            split_to_Ts[pair(a, b)] = i
            split_keys.add(pair(a, b))
        groups.append(split_keys)

    #brk()
    paired = set()
    for split_keys in groups:
        paired |= label_crossings_for_splits(Sd, split_keys, force_multitrace=True, output=output)

    def is_still_valid(jun):
        if jun.kind != 'T':
            return True
        key = pair(*jun.C)
        return key not in paired

    # Remove paired T_junctions
    Sd.junctions = [jun for jun in Sd.junctions if is_still_valid(jun)]
    jun_forks = list(Sd.junction_map.keys())
    for fork in jun_forks:
        Sd.junction_map[fork] = [jun for jun in Sd.junction_map[fork] if is_still_valid(jun)]

#def visit_split():
def label_ligature_region(Sd, forks, force_multitrace=False, output={}):
    fskel = Sd.fskel
    MA = Sd.MA
    H = Sd.H
    splits = Sd.splits

    for fork in forks:
        recurse_fork()
    # All combinations of splits
    combs = list(combinations(split_keys, 2))

    W = []
    pairs = []
    paths = []
    glue = set()

    for si, sj in combs:
        split_i = splits[si]
        split_j = splits[sj]

        # Can't share concavity
        if set(si) & set(sj):
            continue

        a1, a2 = splits_association(Sd, H, si, sj) #, offset_shape)
        w = a1 * a2

        if w >= cfg.crossing_association:
            try:
                path = nx.shortest_path(MA, split_i.fork, split_j.fork)
                glue |= set(path)
                paths.append(path)
                pairs.append((si, sj))
                W.append(w)

            except nx.NetworkXNoPath:
                pdb.set_trace()
                print("Could not create path")


def label_crossings_old(Sd, all_forks, debug_draw=False, step_data={}, output={}):
    fskel = Sd.fskel
    MA = Sd.MA
    H = Sd.H

    if cfg.verbose:
        print("Labelling crossings")
    # pdb.set_trace()
    points = MA.graph["points"]
    disks = MA.graph["disks"]
    features = MA.graph["features"]

    paired = set()
    add_pair = lambda p: paired.add(pair(*p))

    junctions = Sd.junctions  # H.graph['junctions']
    splits = H.graph["splits"]

    split_indices = [pair(*e) for e in H.edges()]
    # Require at least one of the concavities to be higher than a set threshold
    # TODO remove this.
    # split_indices = [
    #     pair(a, b)
    #     for a, b in split_indices
    #     if features[a].saliency > cfg.min_crossing_concavity_saliency
    #     or features[b].saliency > cfg.min_crossing_concavity_saliency
    # ]

    # Splits can be associated only within groups
    # consisting of splits that are part of the same connected components of H
    # two groups are merged if they have two splits that separate the same branch (in opposite traversal directions)

    H_pruned = nx.Graph()
    for a, b in split_indices:
        H_pruned.add_edge(a, b)

    split_groups = create_split_groups_ligature(Sd, H_pruned)


    # Graph of paired splits

    crossing_graph = nx.Graph()

    offset_shape = clip.offset(
        Sd.shape, fskel.ds * 2
    )  # Magnificat -> ds is not sufficient

    glue_paths = []
    glue_paths_sets = []

    Sd.crossing_connected_branch_keys = set()
    Sd.connections = {}


    glue = set()

    # all combinations of splits
    combs = list(combinations(split_indices, 2))
    debug_print("%d potential combinations" % len(combs))

    W = []
    pairs = []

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
        w = a1 * a2

        if w >= cfg.crossing_association:
            crossing_graph.add_edge(si, sj, weight=w)
            pairs.append((si, sj))
            W.append(w)

            try:
                path = nx.shortest_path(MA, split_i.fork, split_j.fork)
                glue |= set(path)
            except nx.NetworkXNoPath:
                pdb.set_trace()
                print("Could not create path")

    # exterior (non-nested) split pairs,
    # do not have a protruding branch covered by crossing path of another pair
    split_protruding = {}
    exterior_splits = set()
    for si in crossing_graph.nodes():
        split = splits[si]
        P = set(split.protruding[1:])
        split_protruding[si] = P
        if P - glue:
            exterior_splits.add(si)

    # Test all combination of splits that are exterior
    unnested_splits = [si for si in crossing_graph.nodes() if si in exterior_splits]
    # or crossing_graph.degree(si)==1 ] # Deprecated
    # ligature-5.svg for an example where the degree 1 heuristic breaks

    # Compute
    weights = []
    paths = []
    pairs = []

    for si, sj in combinations(unnested_splits, 2):
        if si & sj:
            # Again, two end splits sharing a concavity are invalid
            # this can happen still, see for example hanzi 27071
            continue

        if nx.has_path(crossing_graph, si, sj):
            path = nx.shortest_path(crossing_graph, si, sj)

            w = 1.0
            for sa, sb in zip(path, path[1:]):
                w *= crossing_graph.get_edge_data(sa, sb)["weight"]
            # w = w/len(path)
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


    #brk()
    debug_print("%d potential pairs" % len(pairs))

    crossings = []
    #crossing_branch_paths = []

    crossings_connections_paths = []
    protruding_nodes = [] #set()
    splits_debug = []

    crossing_glue = set()

    brk()
    for i, (si, sj) in enumerate(pairs):
        # Check if nested, that is if protruding branch is covered from
        # a previously identified crossing path
        # if pair(si, sj) == pair(frozenset({11, 21}), frozenset({32, 13})):
        #     brk()
        if not split_protruding[si] - crossing_glue:
            continue
        if not split_protruding[sj] - crossing_glue:
            continue

        # brk()

        #if si in paired or sj in paired:
        #    continue

        # Check if splits along path already part of a crossing
        # Old London X for a case where this breaks, the test below should be sufficient
        passed = False
        for s in paths[i]:
            if s in paired:
                passed = True
                break

        if passed:
            continue

        split_i = splits[si]
        split_j = splits[sj]
        hermite_i = split_i.hermite_pair_flow
        hermite_j = split_j.hermite_pair_flow

        branch_i = split_i.protruding
        branch_j = split_j.protruding

        # Create resulting path
        branches = Sd.paths.branch_path(branch_i, branch_j)[1:-1]
        glue = set(sum(branches, []))

        # The crossing path should not cover any previously identified protrusion
        nested = False

        for nodes in protruding_nodes:
            if not nodes - glue:
                nested = True
                # brk()
                break

        #if pair([frozenset({17, 12}), frozenset({24, 4})]) == pair([si, sj]):
        #brk()
        if nested:
            continue

        crossing_glue |= glue

        # Now update the protrusions for this crossing
        protruding_nodes += [split_protruding[si], split_protruding[sj]]
        splits_debug += [(si, sj), (si, sj)]
        # we have a potential crossing, which will be valid as long as it overlaps with another
        # crossing. This is determined in the subsequent loop

        # A path is only valid if it does not contain any splits that share a concavity
        # neighboring_splits = neighboring_edges(H_pruned, *si) | neighboring_edges(H_pruned, *sj)
        # is_valid = True
        # if neighboring_splits:
        #     brk()
        # for sk in neighboring_splits:
        #     if glue & set(splits[sk].protruding):
        #         is_valid = False
        #         break
        # if not is_valid:
        #     continue

        #for s in paths[i]:
        add_pair(si)
        add_pair(sj)

        branch_path = reorient_branch_sequence(branches, branch_i[0])

        # Stores information on connected path between disjoint branches
        connection = Connection(A=[branch_i], B=[branch_j], hermite_a=hermite_i, hermite_b=hermite_j, glue=glue)

        # Compute potential junction
        # Inferred edges
        inferred_1 = pair(
            splits[si].C[0], splits[sj].C[1]
        )  # [hermite_i[0], hermite_j[1]]
        inferred_2 = pair(
            splits[si].C[1], splits[sj].C[0]
        )  # pair2 = [hermite_i[1], hermite_j[0]]

        C = set(list(si) + list(sj))

        jun = jn.Junction(
            forks=[branch_i[0], branch_j[0]],
            kind="crossing",
            glue_nodes=glue,
            branch=[],
            C=C,
            data={
                "splits": [si, sj],
                "inferred": pair(inferred_1, inferred_2),
                "key": pair(si, sj),
                "disqualified": [], #disqualified_branches
                #"crossing_path": glue_paths[0],
            },
        )

        crossings_connections_paths.append((jun, connection, branch_path))

    crossing_to_path_bids = []
    for jun, connection, branch_path in crossings_connections_paths:
        crossing_to_path_bids.append(set([BID(b) for b in branch_path]))

    Sd.crossing_glue = set()
    Sd.crossing_branches = set()

    for i, (jun, connection, branch_path) in enumerate(crossings_connections_paths):

        overlap = False
        for j, bids in enumerate(crossing_to_path_bids):
            if i==j:
                continue
            if bids & crossing_to_path_bids[i]:
                overlap = True

        si, sj = jun.data['splits']


        #if not overlap:
        #    continue

        # Store branches covered by crossing
        # This will be used later to determine which forks might still need to be processed
        for branch in connection.A + connection.B:
            Sd.crossing_branches.add(fs.branch_key(branch))
            Sd.crossing_connected_branch_keys.add(fs.branch_key(branch))


        split_i, split_j = splits[si], splits[sj]

        crossing_output = {}

        #if set([si, sj]) == set([frozenset({2, 27}), frozenset({4, 7})]):
        #    brk()

        #brk()
        create_crossing_path(Sd, split_i, split_j, branch_path, crossing_output)
        #brk()

        Sd.crossing_glue |= connection.glue

        Sd.connections[pair(si, sj)] = connection

        # discard any split (globally) in the way between a crossing pair
        for a, b in H.edges():
            s = pair(a, b)
            split = splits[s]
            if split.protruding[1] in glue:
                discarded.add(s)
        # endfor
        discarded.add(si)
        discarded.add(sj)

        crossing_output['jun'] = jun
        output['junctions'][frozenset([branch_i[0],
                                       branch_i[-1],
                                       branch_j[0],
                                       branch_j[-1]])] = dict(crossing=crossing_output)

        Sd,crossings.append(jun)
        Sd.junctions.append(jun)
    #endfor

    # Discard
    for a, b in discarded:
        remove_edge_safe(H, a, b)
    # endfor


# def label_crossings(Sd, all_forks, debug_draw=False, step_data={}, output={}):
#     fskel = Sd.fskel
#     MA = Sd.MA
#     H = Sd.H

#     if cfg.verbose:
#         print("Labelling crossings")
#     # pdb.set_trace()
#     points = MA.graph["points"]
#     disks = MA.graph["disks"]
#     features = MA.graph["features"]

#     paired = set()
#     add_pair = lambda p: paired.add(pair(*p))

#     junctions = Sd.junctions  # H.graph['junctions']
#     splits = H.graph["splits"]

#     split_indices = [pair(*e) for e in H.edges()]
#     # Require at least one of the concavities to be higher than a set threshold
#     # TODO remove this.
#     # split_indices = [
#     #     pair(a, b)
#     #     for a, b in split_indices
#     #     if features[a].saliency > cfg.min_crossing_concavity_saliency
#     #     or features[b].saliency > cfg.min_crossing_concavity_saliency
#     # ]

#     # Splits can be associated only within groups
#     # consisting of splits that are part of the same connected components of H
#     # two groups are merged if they have two splits that separate the same branch (in opposite traversal directions)

#     H_pruned = nx.Graph()
#     for a, b in split_indices:
#         H_pruned.add_edge(a, b)

#     split_groups = create_split_groups(Sd, H_pruned)

#     # evaluate of combination of incident branches
#     combs = list(
#         combinations(split_indices, 2)
#     )  # list(combinations(range(len(split_indices)), 2))
#     W = []
#     pair_scores = []

#     # Graph of paired splits
#     pairs = []
#     W = []
#     visited = set()

#     crossing_graph = nx.Graph()

#     offset_shape = clip.offset(
#         Sd.shape, fskel.ds * 2
#     )  # Magnificat -> ds is not sufficient

#     glue_paths = []
#     glue_paths_sets = []

#     Sd.crossing_connected_branch_keys = set()
#     Sd.connections = {}

#     debug_print("%d potential combinations" % len(combs))

#     glue = set()

#     for si, sj in combs:
#         split_i = splits[si]
#         split_j = splits[sj]

#         # Must be same group
#         if split_groups[si] != split_groups[sj]:
#             continue
#         # Can't share concavity
#         if set(si) & set(sj):
#             continue

#         a1, a2 = splits_association(Sd, H, si, sj, offset_shape)
#         w = a1 * a2  # <- used for prioritization

#         if w >= cfg.crossing_association:
#             crossing_graph.add_edge(si, sj, weight=w)

#             pairs.append((si, sj))
#             W.append(w)
#             visited.add(pair(si, sj))

#             try:
#                 path = nx.shortest_path(MA, split_i.fork, split_j.fork)
#                 glue |= set(path)
#             except nx.NetworkXNoPath:
#                 pdb.set_trace()
#                 print("Could not create path")
#         # endif
#     # endfor split combs

#     # exterior (potentially non-nested) split pairs,
#     # do not have a protruding branch covered by crossing path of another pair
#     split_protruding = {}
#     exterior_splits = set()
#     for si in crossing_graph.nodes():
#         split = splits[si]
#         P = set(split.protruding[1:])
#         split_protruding[si] = P
#         if P - glue:
#             exterior_splits.add(si)

#     # Test all combination of splits that are exterior
#     unnested_splits = [si for si in crossing_graph.nodes()
#                        if si in exterior_splits] # or crossing_graph.degree(si)==1 ]
#     # ligature-5.svg for an example where the degree 1 heuristic breaks
#     weights = []
#     paths = []
#     pairs = []

#     for si, sj in combinations(unnested_splits, 2):
#         if si & sj:
#             # Again, two end splits sharing a concavity are invalid
#             # this can happen still, see for example hanzi 27071
#             continue

#         if nx.has_path(crossing_graph, si, sj):
#             path = nx.shortest_path(crossing_graph, si, sj)

#             w = 1.0
#             for sa, sb in zip(path, path[1:]):
#                 w *= crossing_graph.get_edge_data(sa, sb)["weight"]
#             # w = w/len(path)
#             weights.append(w)
#             pairs.append((si, sj))
#             paths.append(path)

#     # Sort by decreasing good continuation
#     I = np.argsort(weights)[::-1]
#     pairs = [pairs[i] for i in I]
#     paths = [paths[i] for i in I]
#     weights = [weights[i] for i in I]
#     discarded = set()
#     parsed_forks = set()


#     #brk()
#     debug_print("%d potential pairs" % len(pairs))

#     crossings = []
#     #crossing_branch_paths = []

#     crossings_connections_paths = []
#     protruding_nodes = [] #set()
#     splits_debug = []

#     crossing_glue = set()

#     for i, (si, sj) in enumerate(pairs):
#         # Check if nested, that is if protruding branch is covered from
#         # a previously identified crossing path
#         # if pair(si, sj) == pair(frozenset({11, 21}), frozenset({32, 13})):
#         #     brk()
#         if not split_protruding[si] - crossing_glue:
#             continue
#         if not split_protruding[sj] - crossing_glue:
#             continue

#         # brk()

#         #if si in paired or sj in paired:
#         #    continue

#         # Check if splits along path already part of a crossing
#         # Old London X for a case where this breaks, the test below should be sufficient
#         passed = False
#         for s in paths[i]:
#             if s in paired:
#                 passed = True
#                 break

#         if passed:
#             continue

#         split_i = splits[si]
#         split_j = splits[sj]
#         hermite_i = split_i.hermite_pair_flow
#         hermite_j = split_j.hermite_pair_flow

#         branch_i = split_i.protruding
#         branch_j = split_j.protruding

#         # Create resulting path
#         branches = Sd.paths.branch_path(branch_i, branch_j)[1:-1]
#         glue = set(sum(branches, []))

#         # The crossing path should not cover any previously identified protrusion
#         nested = False

#         for nodes in protruding_nodes:
#             if not nodes - glue:
#                 nested = True
#                 # brk()
#                 break

#         #if pair([frozenset({17, 12}), frozenset({24, 4})]) == pair([si, sj]):
#         #brk()
#         if nested:
#             continue

#         crossing_glue |= glue

#         # Now update the protrusions for this crossing
#         protruding_nodes += [split_protruding[si], split_protruding[sj]]
#         splits_debug += [(si, sj), (si, sj)]
#         # we have a potential crossing, which will be valid as long as it overlaps with another
#         # crossing. This is determined in the subsequent loop

#         # A path is only valid if it does not contain any splits that share a concavity
#         # neighboring_splits = neighboring_edges(H_pruned, *si) | neighboring_edges(H_pruned, *sj)
#         # is_valid = True
#         # if neighboring_splits:
#         #     brk()
#         # for sk in neighboring_splits:
#         #     if glue & set(splits[sk].protruding):
#         #         is_valid = False
#         #         break
#         # if not is_valid:
#         #     continue

#         #for s in paths[i]:
#         add_pair(si)
#         add_pair(sj)

#         branch_path = reorient_branch_sequence(branches, branch_i[0])

#         # Stores information on connected path between disjoint branches
#         connection = Connection(A=[branch_i], B=[branch_j], hermite_a=hermite_i, hermite_b=hermite_j, glue=glue)

#         # Compute potential junction
#         # Inferred edges
#         inferred_1 = pair(
#             splits[si].C[0], splits[sj].C[1]
#         )  # [hermite_i[0], hermite_j[1]]
#         inferred_2 = pair(
#             splits[si].C[1], splits[sj].C[0]
#         )  # pair2 = [hermite_i[1], hermite_j[0]]

#         C = set(list(si) + list(sj))

#         jun = jn.Junction(
#             forks=[branch_i[0], branch_j[0]],
#             kind="crossing",
#             glue_nodes=glue,
#             branch=[],
#             C=C,
#             data={
#                 "splits": [si, sj],
#                 "inferred": pair(inferred_1, inferred_2),
#                 "key": pair(si, sj),
#                 "disqualified": [], #disqualified_branches
#                 #"crossing_path": glue_paths[0],
#             },
#         )

#         crossings_connections_paths.append((jun, connection, branch_path))

#     crossing_to_path_bids = []
#     for jun, connection, branch_path in crossings_connections_paths:
#         crossing_to_path_bids.append(set([BID(b) for b in branch_path]))

#     Sd.crossing_glue = set()
#     Sd.crossing_branches = set()

#     for i, (jun, connection, branch_path) in enumerate(crossings_connections_paths):

#         overlap = False
#         for j, bids in enumerate(crossing_to_path_bids):
#             if i==j:
#                 continue
#             if bids & crossing_to_path_bids[i]:
#                 overlap = True

#         si, sj = jun.data['splits']


#         #if not overlap:
#         #    continue

#         # Store branches covered by crossing
#         # This will be used later to determine which forks might still need to be processed
#         for branch in connection.A + connection.B:
#             Sd.crossing_branches.add(fs.branch_key(branch))
#             Sd.crossing_connected_branch_keys.add(fs.branch_key(branch))


#         split_i, split_j = splits[si], splits[sj]

#         crossing_output = {}

#         #if set([si, sj]) == set([frozenset({2, 27}), frozenset({4, 7})]):
#         #    brk()

#         #brk()
#         create_crossing_path(Sd, split_i, split_j, branch_path, crossing_output)
#         #brk()

#         Sd.crossing_glue |= connection.glue

#         Sd.connections[pair(si, sj)] = connection

#         # discard any split (globally) in the way between a crossing pair
#         for a, b in H.edges():
#             s = pair(a, b)
#             split = splits[s]
#             if split.protruding[1] in glue:
#                 discarded.add(s)
#         # endfor
#         discarded.add(si)
#         discarded.add(sj)

#         crossing_output['jun'] = jun
#         output['junctions'][frozenset([branch_i[0],
#                                        branch_i[-1],
#                                        branch_j[0],
#                                        branch_j[-1]])] = dict(crossing=crossing_output)

#         Sd,crossings.append(jun)
#         Sd.junctions.append(jun)
#     #endfor

#     # Discard
#     for a, b in discarded:
#         remove_edge_safe(H, a, b)
#     # endfor

#     # (prototype) Group opposite branches if only one split is present
#     # for jun, branch_path in zip(crossings, branch_paths):
#     #     sa, sb = jun.data['inferred']
#     #     si, sj = jun.data['splits']
#     #     con = connections[pair(si, sj)]

#     #     has_a = H.has_edge(*sa)
#     #     has_b = H.has_edge(*sb)
#     #     if has_a != has_b:
#     #         ids = set([BID(br) for br in branch_path])
#     #         ids |= set([BID(br) for br in con.A])
#     #         ids |= set([BID(br) for br in con.B])

#     #         forks = jun.forks
#     #         branches = []
#     #         for f in forks:
#     #             incident = fork_incident_branches(Sd, f)
#     #             branches += [b for b in incident if BID(b) not in ids]
#     #         if len(branches) > 1:
#     #             combs = combinations(branches, 2)
#     #             for ba, bb in combs:
#     #                 Sd.grouper.group([ba] + branch_path + [bb])

#     #             remove_edge_safe(H, *sa)
#     #             remove_edge_safe(H, *sb)
# # endf

def sort_forks_by_depth(Sd, forks):
    MA = Sd.MA
    return sort_nodes_deepest_first(MA, forks)
# endf

def get_locally_convex_concavities(Sd, split):
    fskel = Sd.fskel

    a, b = split.C
    hpair = split.hermite_pair_side
    midp = (hpair[0][0] + hpair[1][0])/2

    hpair_perp = split.hermite_pair_flow
    d = geom.perp(geom.normalize(fskel.feature_point(a) - fskel.feature_point(b)))
    f = split.flow_dir
    db = fs.branch_protruding_direction(Sd, split.protruding, split.C)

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
#     hpair = spl.find_concavity_pair_side_hermite_pairs(fskel, a, b)
#     #
#     #f = fs.branch_protruding_direction(Sd, split.protruding, C=split.C)
#     f = split.flow_dir
#     n = geom.perp(geom.normalize(hpair[0][0] - hpair[1][0]))  #geom.normalize(fskel.feature_point(a) - fskel.feature_point(b)))
#     convex = set()


#     for i in range(2):
#         v = (np.dot(hpair[i][1], n)*np.dot(s, f))/abs(np.dot(n, f))
#         if v < np.sin(cfg.locally_convex_thresh): #abs(v)
#             convex.add(split.C[i])
#     return convex
# #endf


def concavity_influence(Sd, c, pos):
    return Sd.fskel.concavity_influence(c, pos)

def split_association(Sd, a, b):
    split = Sd.splits[pair(a, b)]
    return fs.hermite_association(Sd, *split.hermite_pair_side[0],
                                               *split.hermite_pair_side[1])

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
    #split_good_continuations = {f: [] for f in forks}

    for a, b in H.edges():
        split = splits[pair(a, b)]
        if split.fork in fork_rec:
            split_keys[split.fork].append(pair(a, b))

    for f in forks:
        if split_keys[f]:
            # if f==607:
            #     brk()

            split_scores[f] = []

            for a, b in split_keys[f]:
                split = splits[pair(a,b)]
                s = spl.split_score(Sd, split)
                if spl.is_split_compound(split):
                    s += 1.
                a = fs.hermite_association(Sd, *split.hermite_pair_side[0],
                                               *split.hermite_pair_side[1])*2

                split_scores[f].append(s) #a)
                  #
                #split_good_continuations[f].append(a)
    # Fork pies and branch saliencies for each fork
    pies = {}
    branch_saliencies = {f: [] for f in forks}
    #with perf_timer('Fork pies and saliency') as tt:
    for f in forks:
        pie = Sd.fork_pies[f] #Sd.fork_pie(f)  # fs.ForkPie(Sd.fskel, f)
        pies[f] = pie
        for branch in pie.incident_branches:
            branch_saliencies[f].append(fs.branch_saliency(Sd, branch))

    # Concavities for each fork and concavity significance (saliency*influence)
    concavities = {f: [] for f in forks}
    concavity_significances = {f: [] for f in forks}
    for f in forks:
        C = Sd.fork_concavities(f) - Sd.visited_concavities
        # if f in split_keys:
        #     for a, b in split_keys[f]:
        #         C.add(a)
        #         C.add(b)
        pie = pies[f]
        for c in C:

            if H.has_node(c):
                concavities[f].append(c)

                branch = pie.get_feature_opposite_branch(c)
                if cfg.use_ligature_influence_point and branch is not None:

                    p = fs.branch_first_non_ligature_point(Sd, branch, C)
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
        score = 2*np.min(branch_saliencies[f]) #*cfg.branch_saliency_weight
        #brk()
        if split_scores[f]:
            score += np.mean([s for s in split_scores[f]])
        if concavities[f]:
            score += np.mean([features[c].saliency for c in concavities[f]]) # concavity_significances[f])

        # if split_scores[f]:
        #     score = np.max([s for s in split_scores[f]])
        # elif concavities[f]:
        #     score += np.max([features[c].saliency for c in concavities[f]]) # concavity_significances[f])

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

# def sample_segment(seg, ds, smooth_k=0, weight_pow=1):
#     X = np.array([p.p for p in seg]).T
#     X = np.vstack([X, [p.r for p in seg]])
#     # Uniform sampling is necessary to get decent smoothing
#     X = geom.uniform_sample(X, ds)
#     n = X.shape[1]  # int(geom.chord_length(X[:2,:])/ds) # #
#     w = None
#     # w = [p.w**weight_pow for p in seg]
#     # n = int(geom.chord_length(X) / ds)
#     if n > 3:
#         X = geom.smoothing_spline(n, X, smooth_k=smooth_k, w=w)
#     samples = [PathDisk(x[:2], x[2], None) for x in X.T]
#     return samples



def segment_to_poly(seg):
    return np.array([p.p for p in seg]).T


def sort_ccw(pts):
    cenp = np.mean(pts, axis=0)

    theta = np.zeros(len(pts))
    theta = [np.arctan2(*((p - cenp)[::-1])) + np.pi for p in pts]
    I = np.argsort(theta)
    return [pts[i] for i in I]

def disqualify_hierarchy(Sd, forks, seg, branches, output={}):
    Sd.paths.disqualify(seg, branches, keep=[seg[0].n])

    for b in branches:
        if not b[0] in forks:
            Sd.morphological_tips.add(b[0])
        if not b[-1] in forks:
            Sd.morphological_tips.add(b[-1])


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


def other_junction_paths(Sd, jun, segments):
    if jun.kind == "T":
        Sd.paths.set_segment(segments[-1]) #"protruding"])
        host_l, host_r = segments[:2] #"host"]
        # RULE: Re-joining the protruding branch of a crossing with another branch, will create an ambiguos branch
        # See 'old-london-A-1' in test_svgs
        if not Sd.is_branch_protruding_from_crossing(
            jun.data["host_branches"][0]
        ) and not Sd.is_branch_protruding_from_crossing(jun.data["host_branches"][1]):
            Sd.paths.connect_segments(host_l, host_r)
            #Sd.paths.singletrace_segments([host_l, host_r])
        #disqualify_hierarchy(Sd, jun.forks, segments["protruding"], jun.data["disqualified"])

    elif jun.kind == "Y":
        # brk()
        if jun.data["subtype"] == "multi":
            # Sd.paths.multitrace_branch(jun.data['root'])
            Sd.paths.connect_segments(*segments["segs"][0])
            Sd.paths.multitrace_branch(jun.data["root"])
            Sd.paths.connect_segments(*segments["segs"][1])
            #Sd.paths.singletrace_branches([jun.data["root"]])
        else:
            # Check order here. Keep the host last and use for further connections
            if ((not Sd.is_branch_crossing(jun.data['root'])) and
                (not Sd.is_branch_protruding_from_crossing(jun.data['host_branches'][0]))):
                Sd.paths.connect_segments(*segments[:2])
            Sd.paths.multitrace_branch(jun.data["root"])
            Sd.paths.connect_segments(*segments[2:])
            Sd.paths.singletrace_branches([jun.data["root"]])
            # Sd.paths.multitrace_branch(jun.data["root"])
            # Sd.paths.connect_segments(*segments["segs"][1])

            # Sd.paths.set_segment(segments[0]) #"protruding"])
            # host_l, host_r = segments[1:] #"host"]
            # if not Sd.is_branch_protruding_from_crossing(
            #         jun.data["host_branches"][0]
            # ) and not Sd.is_branch_protruding_from_crossing(jun.data["host_branches"][1]):
            #     Sd.paths.connect_segments(host_l, host_r)

    elif jun.kind == "elbow":
        # Sd.paths.connect_segments(*segments) #["segs"])
        # Sd.paths.disqualify(segments['segs'][0], jun.data['disqualified'])
        Sd.paths.set_segment(segments[0])
        Sd.paths.set_segment(segments[1])
        disqualify_hierarchy(Sd, jun.forks, segments[0], jun.data["disqualified"])
        #Sd.paths.singletrace_segments(segments["segs"])

    elif jun.kind == "null":
        Sd.paths.connect_segments(*segments) #["segs"])
        disqualify_hierarchy(Sd, jun.forks, segments[0], jun.data['disqualified'])
        #Sd.paths.disqualify(segments["segs"][0], jun.data["disqualified"])
        #Sd.paths.singletrace_segments(segments["segs"])
    elif jun.kind == "blunt":
        Sd.paths.set_segment(segments[0]) #["seg"])
        disqualify_hierarchy(Sd, jun.forks, segments[0], jun.data["disqualified"])
        #Sd.paths.singletrace_segments([segments["seg"]])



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


import autograff.numeric as numeric

def curv_score(Sd, output):
    S = [np.array([p.p for p in stroke_info['path']]).T for stroke_info in output['score_data']['stroke_infos']]
    n = 0
    s = 0
    #brk()
    for P in S:
        P = geom.uniform_sample_spline(P, Sd.ds)
        kappa = geom.turning_angles(P)
        #kappa = geom.curvature(P)
        #s += np.sum(kappa**2) #numeric.jerk_norm(P, 1 )) #/P.shape[1]
        s += np.sum(np.gradient(kappa)**2)
        #s += np.sum(np.gradient(kappa)**2 + kappa**4)
        #s += np.sum((np.diff(kappa)**2)) + np.sum(kappa**2) #numeric.jerk_norm(P, 1 )) #/P.shape[1]
        n += P.shape[1]
    return s/n #len(S) #/n

def template_coords_and_gradients(rast, segments, normals):
    pmap = np.zeros((rast.raster_size, rast.raster_size)).astype(np.uint8)
    dxt = np.zeros((rast.raster_size, rast.raster_size))
    dyt = np.zeros((rast.raster_size, rast.raster_size))

    for P, N in zip(segments, normals):
        iseg = geom.affine_mul(rast.mat, P).T.astype(int)
        for k, (j,i) in enumerate(iseg):
            pmap[i,j] = 255
            d = N[:,k]
            dxt[i,j] = d[0]
            dyt[i,j] = d[1]
    return pmap, dxt, dyt


def compute_shape_score(rast, im, segs, normals):
    ''' This is based on the conventional chamfer distance, but oriented chamfer distance should be better,
    and possibly avoid the need for considering a good continuation score.
    '''
    template, dxt, dyt = template_coords_and_gradients(rast, segs, normals)
    edgemap = imaging.edges(im)
    dist, Id = imaging.distance_transform(edgemap)

    if False: #cfg.use_oriented_chamfer:
        dx, dy = imaging.normalized_gradients(~im)
        d = imaging.oriented_chamfer_distance(dist, Id, dx, dy, template, dxt, dyt, 0.5, cfg.distance_falloff)
        d0 = imaging.oriented_chamfer_distance(dist, template, dxt, dyt, template, dxt, dyt, 0.5, cfg.distance_falloff)
        #brk()
        p = np.exp(-d) #/np.exp(-d0) # 1 - d / d0 # / d # np.exp(-d) / np.exp(-d0)
        if np.isnan(p):
            #raise ValueError
            p = 10.
            imaging.oriented_chamfer_distance(dist, Id, dx, dy, template, dxt, dyt, 0.5, cfg.distance_falloff)

    else:
        p = imaging.exp_chamfer_score(dist, template, cfg.distance_falloff)
        if np.isnan(p):
            p = 1.
    return p, dist

def compute_shape_distance(rast, im, segs, normals):
    ''' This is based on the conventional chamfer distance, but oriented chamfer distance should be better,
    and possibly avoid the need for considering a good continuation score.
    '''
    template, dxt, dyt = template_coords_and_gradients(rast, segs, normals)
    edgemap = imaging.edges(im)
    dist, Id = imaging.distance_transform(edgemap)

    dx, dy = imaging.normalized_gradients(~im)
    d = imaging.oriented_chamfer_distance(dist, Id, dx, dy, template, dxt, dyt, 0.5, cfg.distance_falloff)
    return d, dist

def compute_cover_and_shape_score(rast, output):
    im1 = output['score_data']['im_shape']
    im2 = output['score_data']['im_stroke']
    outline = output['score_data']['outline']
    normals = output['score_data']['outline_normals']
    score_cover = rast.score(im1, im2, imaging.recall) #fbeta_score(1.)) # )
    score_shape, chamfer_im = compute_shape_score(rast, np.array(im2[0]), outline, normals)
    output['chamfer_im'] = chamfer_im
    return score_cover, score_shape
    #return ImScore(score_cover, score_shape, alpha)

def compute_cover_and_shape_costs(rast, output):
    im1 = output['score_data']['im_shape']
    im2 = output['score_data']['im_stroke']
    outline = output['score_data']['outline']
    normals = output['score_data']['outline_normals']
    #E_cover = 1. - imaging.recall(np.array(im1[0]), np.array(im2[0]))
    #E_cover = np.exp(-imaging.recall(np.array(im1[0]), np.array(im2[0])))
    E_cover = (1. - imaging.recall(np.array(im1[0]), np.array(im2[0]))**2)
    E_shape, chamfer_im = compute_shape_distance(rast, np.array(im2[0]), outline, normals)
    if np.isnan(E_shape):
        E_shape = 1 #10 #10000
    E_shape =  E_shape**2 #1 - np.exp(-E_shape)
    output['chamfer_im'] = chamfer_im
    return E_cover, E_shape
    #return ImScore(score_cover, score_shape, alpha)


def debug_signal(y):
    plt.clf()
    plt.figure(figsize=(3,2))
    if type(y)==tuple:
        plt.plot(*y)
    else:
        plt.plot(y)
    plt.show()

def debug_signals(Y):
    plt.clf()
    plt.figure(figsize=(3,2))
    for i, y in enumerate(Y):
        if type(y)==tuple:
            plt.plot(*y, label=str(i))
        else:
            plt.plot(y, label=str(i))
    plt.legend()
    plt.show()

def jerk_cost(Sd, output):
    stroke_infos = output['score_data']['stroke_infos']
    cost = 0
    mags = []
    for info in stroke_infos:
        seg, ddX, dddX = info['path'], info['ddX'], info['dddX']
        P = np.array([p.p for p in seg]).T
        l = geom.chord_length(P)
        j = geom.col_norms(dddX)
        mags.append((j**2)/(l**3))
        cost += (np.sum(j**2)/P.shape[1]) # (l**2))
    return cost/len(stroke_infos) #, mags

def radius_cost(Sd, output):
    stroke_infos = output['score_data']['stroke_infos']
    cost = 0
    mags = []
    n = 0
    for info in stroke_infos:
        seg, dX, ddX = info['path'], info['dX'], info['ddX']
        dr = dX[2]
        cost += (np.sum(dr**2)) #/len(dr))
        mags.append((dr**2)) #/(len(dr)))
        n += len(dr)
    # brk()
    return cost/n #len(stroke_infos) #, mags

def curvature(dP, ddP):
    dx = dP[0,:]
    dy = dP[1,:]
    ddx = ddP[0,:]
    ddy = ddP[1,:]

    return (dx * ddy - dy * ddx) / (np.power(dx**2 + dy**2, 3./2))

_store = {}

from scipy.stats import multivariate_normal

def turning_angle_and_radius_scores(Sd, output, fork, key):
    from changepy import pelt
    from changepy.costs import normal_mean, normal_meanvar, normal_var

    stroke_infos = output['score_data']['stroke_infos']
    pscore = 0
    rscore = 0
    phi = 0
    mags = []
    n_p = 0
    n_r = 0

    sigma_a = geom.radians(27.59)
    ro = 0.27
    Sigma_a_da = np.array([[sigma_a**2, ro*sigma_a**2],
                           [ro*sigma_a**2, sigma_a**2]])
    sigma_r = Sd.std_radius/5#Sd.mean_radius

    a_mean = [0, 0]
    N_a_da = multivariate_normal(a_mean, Sigma_a_da)
    N_a_da_0 = multivariate_normal(a_mean, Sigma_a_da@np.diag([0.1**2]*2))
    #N_a_da_1 = multivariate_normal([a_mean[0]], [[sigma_a**2]])
    #N_a_da_2 = multivariate_normal([a_mean[1]], [[sigma_da**2]])



    N_dr = multivariate_normal([0], [[sigma_r**2]])


    La0, La = 1, 1
    Lr0, Lr = 1, 1

    La0, La = 0, 0
    Lr0, Lr = 0, 0

    nLa0, nLr0 = 0, 0
    score = 0
    rscore = 0
    lengths = []
    phi_scores = []
    r_scores = []
    Las = 0
    N = 0

    # Data points
    data = {'A':[], 'dA':[], 'dR':[]}
    for info in stroke_infos:
        seg, dX, ddX = info['path'], info['dX'], info['ddX']
        P = np.array([p.p for p in seg]).T
        Rs = np.array([p.r for p in seg])
        #Rp = np.vstack([geom.cum_chord_lengths(P), R])

        Ps, R = geom.uniform_sample(P, Sd.ds, data=Rs)
        A = geom.turning_angles(Ps)
        dA = np.gradient(A)
        dR = np.gradient(R)

        data['dR'].append(dR)
        data['A'].append(A)
        data['dA'].append(dA)

        da_s = np.std(dA)
        da_mu = 0 #np.mean(dA)
        a_s = np.std(A)
        a_mu = 0 #
        #np.mean(A)
        N_dr_0 = multivariate_normal([a_mu, da_mu], np.diag([a_s**2, da_s**2]))

        #La0_i = N_a_da.logpdf(a_mean)*len(A)
        La0_i = np.log(1./(2*np.pi*sigma_a**2*np.sqrt(1-ro**2)))*len(A)
        nLa0_i = len(A)*np.log(0.3**2)
        La_i = np.sum(N_a_da.logpdf(np.vstack([A, dA]).T))
        Las += np.sum(N_a_da.pdf(np.vstack([A, dA]).T))

        Lr0_i = np.log(1./(sigma_r*np.sqrt(2*np.pi)))*len(R)
        nLr0_i = len(R)*np.log(0.001)
        Lr_i = np.sum(N_dr.logpdf(dR.reshape(-1,1)))
        N += len(R)
        #len(R)*np.log(1/3)#

        lengths.append(geom.chord_length(Ps))

        # if fork==107:
        #     brk()

        La0 += La0_i
        nLa0 += nLa0_i
        La += La_i
        Lr0 += Lr0_i
        Lr += Lr_i
        nLr0 += nLr0_i

        #brk()

        phi_scores += [np.exp(La_i - La0_i)] #np.log(len(A)*2)) # - La0)
        r_scores += [np.exp(Lr_i - Lr0_i)] #np.log(len(R))) # - Lr0)
        #score += La/L0
        #brk()

        v = 0
        # Ir = np.linspace(1, len(R), len(R))
        # Cp = pelt(normal_mean(R, 0.5), len(R))

        #Pp, Ip = dce(P, 0, 0.5, get_indices=True)
        #Pr, Ir = dce(Rp, 0, 1, get_indices=True)
        # Pp, Ip = dp_simplify(P, 30, get_indices=True)
        # Pr, Ir = dp_simplify(Rp, 30, get_indices=True)

        # dp = geom.turning_angles(Pp)
        # dr = geom.turning_angles(Pr)

        # n_p += len(dp)
        # n_r += len(dr)

        # #brk()
        # pscore += np.sum(np.cos(dp) - 1) #/len(d)
        # rscore += np.sum(np.cos(dr) - 1) #/len(d)
        #

    data['dR'] = np.concatenate(data['dR'])
    data['dA'] = np.concatenate(data['dA'])
    data['A'] = np.concatenate(data['A'])

    # segments = output['score_data']['segments']
    # sLa = 0
    # sLa0 = 0
    # sLr = 0
    # sLr0 = 0
    # for seg in segments:
    #     P = np.array([p.p for p in seg]).T
    #     Rs = np.array([p.r for p in seg])
    #     #Rp = np.vstack([geom.cum_chord_lengths(P), R])

    #     Ps, R = geom.uniform_sample(P, Sd.ds, data=Rs)
    #     A = geom.turning_angles(Ps)
    #     dA = np.gradient(A)
    #     dR = np.gradient(R)

    #     La0_i = np.log(1./(2*np.pi*sigma_a**2*np.sqrt(1-ro**2)))*len(A)
    #     # La0_i = len(A)*np.log((1/3)**2)

    #     La_i = np.sum(N_a_da.logpdf(np.vstack([A, dA]).T))

    #     Lr0_i = np.log(1./(sigma_r*np.sqrt(2*np.pi)))*len(R)
    #     # Lr0_i = len(R)*np.log((1/3))

    #     Lr_i = np.sum(N_dr.logpdf(dR.reshape(-1,1)))

    #     sLa0 += La0_i
    #     sLa += La_i
    #     sLr0 += Lr0_i
    #     sLr += Lr_i

    phi_scores = np.array(phi_scores)
    r_scores = np.array(r_scores)
    #w = np.ones_like(lengths) np.array(lengths) / np.sum(lengths)
    if fork==4210 or fork==617:
        brk()
    # return np.sum(phi_scores)/len(phi_scores), np.sum(r_scores)/len(r_scores)
    #return np.sum(np.array(phi_scores)/w), np.sum(np.array(r_scores)*w) #score/len(stroke_infos), rscore/len(stroke_infos)
    return La - nLa0, Lr - nLr0 #lr - lRnp.exp(La - La0), np.exp(Lr - Lr0) #sLa) , np.exp(Lr - sLr)
    #return np.exp(La - La0) / np.exp(sLa - sLa0), np.exp(Lr - Lr0) / np.exp(sLr - sLr0)

    #return (La/La0), (Lr/Lr0)
    #return np.exp(pscore/n_p), 1 #np.exp(rscore/n_r)

# def turning_angle_and_radius_energies(Sd, output):
#     from changepy import pelt
#     from changepy.costs import normal_mean, normal_meanvar, normal_var

#     stroke_infos = output['score_data']['stroke_infos']
#     pscore = 0
#     rscore = 0
#     phi = 0
#     mags = []
#     n_p = 0
#     n_r = 0

#     sigma_a = geom.radians(25)
#     sigma_da = geom.radians(10) #25)

#     sigma_r = Sd.std_radius

#     a_mean = [0, 0]
#     N_a_da = multivariate_normal(a_mean, np.diag([sigma_a**2, sigma_da**2]))
#     N_a_da_1 = multivariate_normal([a_mean[0]], [[sigma_a**2]])
#     N_a_da_2 = multivariate_normal([a_mean[1]], [[sigma_da**2]])



#     N_dr = multivariate_normal([0], [[sigma_r**2]])

#     La0, La = 1, 1
#     Lr0, Lr = 1, 1

#     La0, La = 0, 0
#     Lr0, Lr = 0, 0

#     E_phi = 0
#     E_r = 0
#     for info in stroke_infos:
#         seg, dX, ddX = info['path'], info['dX'], info['ddX']
#         P = np.array([p.p for p in seg]).T
#         Rs = np.array([p.r for p in seg])
#         #Rp = np.vstack([geom.cum_chord_lengths(P), R])

#         Ps, R = geom.uniform_sample(P, Sd.ds, data=Rs)
#         A = geom.turning_angles(Ps)
#         dA = np.gradient(A)
#         dR = np.gradient(R)

#         E_phi += np.sum(A**2 + dA**2)/(len(dA)*2)
#         E_r += np.sum(dR**2)/(len(dR))
#     return E_phi, E_r #score/len(stroke_infos), rscore/len(stroke_infos)

store = {}

from scipy.special import logsumexp

def turning_angle_and_radius_proba(Sd, rast, output, fork, key):
    from changepy import pelt
    from changepy.costs import normal_mean, normal_meanvar, normal_var

    mask_im = output['score_data']['im_ligature']
    stroke_infos = output['score_data']['stroke_infos']
    stroke_weights = output['score_data']['stroke_weights']

    pscore = 0
    rscore = 0
    phi = 0
    mags = []
    n_p = 0
    n_r = 0

    sigma_a = geom.radians(27.59)
    ro = 0.8
    Sigma_a_da = np.array([[sigma_a**2, ro*sigma_a**2],
                           [ro*sigma_a**2, sigma_a**2]])
    sigma_r = Sd.std_radius/15#Sd.mean_radius

    N_a_da = multivariate_normal([0,0], Sigma_a_da)
    N_dr = multivariate_normal([0], [[sigma_r**2]])



    La = []
    Lr = []
    Acount = []
    Rcount = []
    na = 0
    nr = 0

    #if len(stroke_infos)==1:
    #    stroke_infos = stroke_infos + stroke_infos
    #    stroke_weights = stroke_weights + stroke_weights

    #stroke_weights = np.ones_like(stroke)
    for w, info in zip(stroke_weights, stroke_infos):
        seg, dX, ddX = info['path'], info['dX'], info['ddX']
        #brk()
        I = rast.get_subsegment_indices_in_area(mask_im, [p.p for p in seg])
        if len(I) > 1:
            seg = [seg[i] for i in I]
        # brk()
        Ps = np.array([p.p for p in seg]).T
        Rs = np.array([p.r for p in seg])

        #c
        #c
        P, R = geom.uniform_sample(Ps, Sd.ds, data=Rs)

        #P, I = dce(Ps, 0, 0.2, get_indices=True)
        #R = Rs[I]
        a = geom.turning_angles(P)
        da = np.gradient(a)
        dr = np.gradient(R)
        Acount.append(len(a))
        Rcount.append(len(dr))
        na += len(a)
        nr += len(dr)
        La_i = np.sum(N_a_da.logpdf(np.vstack([a, da]).T)) # + np.log(w)
        #+ np.log(1./len(stroke_infos)) #+ np.log(w)
        Lr_i = np.sum(N_dr.logpdf(dr.reshape(-1,1)))# + np.log(w) #+ np.log(1./len(stroke_infos)) # + np.log(w)
        #Lr_i = np.sum(N_a_da.logpdf(np.vstack([a, da]).T)) + np.log(w)

        La.append(La_i)
        Lr.append(Lr_i)

    La = np.array(La)
    Lr = np.array(Lr)
    #la = np.sum(La)
    #lr = np.sum(Lr)
    #la = np.sum(La) - logsumexp(La + [2*n*np.log(0.333) for n in Acount])
    #lr = np.sum(Lr) - logsumexp(Lr + [n*np.log(0.03) for n in Rcount])
    #return la, lr
    #return la, lr #np.sum(La), np.sum(Lr)
    brk()
    return logsumexp(La), logsumexp(Lr)


def debug_draw_radii(Sd, P, R):
    plt.clf()
    plut.figure(3, 3)
    Sd.fskel.draw_shape_and_skeleton()
    for p, r in zip(P.T, R):
        plut.stroke_circle(p, r, 'c', linewidth=0.5, alpha=0.5)
    plut.stroke_poly(P, 'r', closed=False)
    plut.show()
#endf

from numpy.linalg import inv

def make_sigma(theta, scale):
    ''' Builds a 2d covariance with a rotation and scale'''
    scale=np.array(scale)

    # rotation matrix
    Phi = np.eye(2, 2)
    ct = np.cos(theta)
    st = np.sin(theta)
    Phi[0,0], Phi[0,1] = ct, -st
    Phi[1,0], Phi[1,1] = st, ct

    # scale matrix
    S = np.diag(scale*scale)
    return Phi @ S @ Phi.T

def gauss_product(Mu, Sigmas):
    Lambdas = [inv(S) for S in Sigmas]
    Sigma_o = inv(np.sum(Lambdas, axis=0))
    mu_o = np.sum([Sigma_o@L@mu for L, mu in zip(Lambdas, Mu)], axis=0)
    return mu_o, Sigma_o

def ray_intersection_gauss(rays, refp, iso=0.25, ref=1.):
    Sigmas = []
    Mu = []
    for p, t, r in rays:
        theta = np.arctan2(t[1], t[0])
        Sigma = make_sigma(theta, [1, 1*iso])
        Sigmas.append(Sigma)
        Mu.append(p)
    if ref > 0:
        Sigmas.append(make_sigma(0, [ref, ref]))
        Mu.append(refp)
    return gauss_product(Mu, Sigmas)[0]


def turning_angle_and_radius_prob(Sd, rast, output, fork, key):
    from changepy import pelt
    from changepy.costs import normal_mean, normal_meanvar, normal_var

    mask_im = output['score_data']['im_ligature']
    stroke_infos = output['score_data']['stroke_infos']
    stroke_weights = output['score_data']['stroke_weights']

    pscore = 0
    rscore = 0
    phi = 0
    mags = []
    n_p = 0
    n_r = 0

    sigma_a = geom.radians(27.59)  #20.) #geom.radians(27.59)
    sigma_da = sigma_a*0.1
    ro = 0.8
    Sigma_a_da = np.array([[sigma_a**2, ro*sigma_a*sigma_da],
                           [ro*sigma_a*sigma_da, sigma_da**2]])
    Lambda_a_da = np.linalg.inv(Sigma_a_da)
    sigma_r = Sd.std_radius #/5#Sd.mean_radius
    Sigma_dr_ddr = np.array([[sigma_r**2, 0],
                           [0, (sigma_r/2)**2]])
    Lambda_dr_ddr = np.linalg.inv(Sigma_dr_ddr)

    N_a_da = multivariate_normal([0,0], Sigma_a_da)
    N_dr = multivariate_normal([0], [[sigma_r**2]])


    def d2(A, dA, Lambda):
        d = 0
        for a, da in zip(A, dA):
            v = np.array([a, da])
            d += v @ Lambda @ v
        return d


    A = []
    dA = []
    dR = []

    n = 0
    Lr = 0
    La = 0

    for w, info in zip(stroke_weights, stroke_infos):
        seg, dX, ddX = info['path'], info['dX'], info['ddX']

        #I = rast.get_subsegment_indices_in_area(mask_im, [p.p for p in seg])
        #if len(I) > 1:
        #
        #seg = [seg[i] for i in I]

           # brk()
        #n += len(seg)
        Ps = np.array([p.p for p in seg]).T
        Rs = np.array([p.r for p in seg])

        ds = geom.chord_length(Ps)/20
        #P, R = geom.uniform_sample(Ps, Sd.ds, data=Rs)  # , kind='cubic')
        Pr, dPr = geom.smoothing_spline(0, np.vstack([Ps, Rs]), der=[0,1], ds=ds, smooth_k=len(seg)*0.5, degree=min(len(seg), 3))
        P = Pr[:2, :]
        R = Pr[2, :]

        dP = dPr[:2,:].T
        a = np.array([geom.angle_between(t1, t2) for t1, t2 in zip(dP, dP[1:])])
        # P, R = geom.uniform_sample(P, Sd.ds, data=R) #, kind='cubic')
        #
        # P, I = dce(Ps, 0, 0.5, get_indices=True)
        # R = Rs[I]
        at = geom.turning_angles(P)
        if len(a) > 1:
            da = np.gradient(a)
        else:
            da = [0.]
        #dr = dP[3,:] #
        if len(R) > 1:
            dr = np.gradient(R)
        else:
            dr = [0.]

        La_i = np.sum(N_a_da.logpdf(np.vstack([a, da]).T)) + np.log(w)
        Lr_i = np.sum(N_dr.logpdf(dr.reshape(-1,1))) + np.log(w)

        # if fork==1010:
        #     brk()
        La += La_i
        Lr += Lr_i


    #DL_A = d2(A, dA) + 5*np.log(len(stroke_infos)) #len(A))
    #DL_R = np.dot(dR, dR)/sigma_r**2 + 2*np.log(sen(stroke_infos)) #len(R))

    return La, Lr

def turning_angle_and_radius_cost(Sd, rast, output, fork, key):
    from changepy import pelt
    from changepy.costs import normal_mean, normal_meanvar, normal_var

    mask_im = output['score_data']['im_ligature']
    stroke_infos = output['score_data']['stroke_infos']
    stroke_weights = output['score_data']['stroke_weights']

    pscore = 0
    rscore = 0
    phi = 0
    mags = []
    n_p = 0
    n_r = 0

    sigma_a = geom.radians(27.59)  #20.) #geom.radians(27.59)
    sigma_da = sigma_a*0.1
    ro = 0.8
    Sigma_a_da = np.array([[sigma_a**2, ro*sigma_a*sigma_da],
                           [ro*sigma_a*sigma_da, sigma_da**2]])
    Lambda_a_da = np.linalg.inv(Sigma_a_da)
    sigma_r = Sd.std_radius #/5#Sd.mean_radius
    Sigma_dr_ddr = np.array([[sigma_r**2, 0],
                           [0, (sigma_r/2)**2]])
    Lambda_dr_ddr = np.linalg.inv(Sigma_dr_ddr)

    def d2(A, dA, Lambda):
        d = 0
        for a, da in zip(A, dA):
            v = np.array([a, da])
            d += v @ Lambda @ v
        return d


    A = []
    dA = []
    dR = []

    n = 0
    DL_A = 0
    DL_R = 0

    for w, info in zip(stroke_weights, stroke_infos):
        seg, dX, ddX = info['path'], info['dX'], info['ddX']

        #I = rast.get_subsegment_indices_in_area(mask_im, [p.p for p in seg])
        #if len(I) > 1:
        #
        #seg = [seg[i] for i in I]

           # brk()
        #n += len(seg)
        Ps = np.array([p.p for p in seg]).T
        Rs = np.array([p.r for p in seg])

        #P, R = geom.uniform_sample(Ps, Sd.ds, data=Rs)  # , kind='cubic')
        Pr, dPr = geom.smoothing_spline(0, np.vstack([Ps, Rs]), der=[0,1], ds=Sd.ds, smooth_k=len(seg)*1, degree=min(len(seg), 3))
        P = Pr[:2, :]
        R = Pr[2, :]

        dP = dPr[:2,:].T
        a = np.array([geom.angle_between(t1, t2) for t1, t2 in zip(dP, dP[1:])])
        # P, R = geom.uniform_sample(P, Sd.ds, data=R) #, kind='cubic')
        #
        # P, I = dce(Ps, 0, 0.5, get_indices=True)
        # R = Rs[I]
        at = geom.turning_angles(P)
        if len(a) > 1:
            da = np.gradient(a)
        else:
            da = [0.]
        #dr = dP[3,:] #
        if len(R) > 1:
            dr = np.gradient(R)
        else:
            dr = [0.]
        #ddr = np.gradient(dr)
        # Rp = np.vstack([geom.cum_chord_lengths(P), R])
        #DL_A +=  (np.dot(da, da)/(sigma_da**2))*w*(1./len(da)) #
        DL_A += d2(a, da, Lambda_a_da)*w*(1./len(a))
        #DL_R += d2(dr, ddr, Lambda_dr_ddr)*w*(1./n)

        DL_R += (np.dot(dr, dr)/(sigma_r**2))*w*(1./len(dr))

        #if fork==736:
        #brk()

        A.append(a)
        dA.append(da)
        dR.append(dr)

    dR = np.concatenate(dR)
    dA = np.concatenate(dA)
    A = np.concatenate(A)

    #DL_A = d2(A, dA) + 5*np.log(len(stroke_infos)) #len(A))
    #DL_R = np.dot(dR, dR)/sigma_r**2 + 2*np.log(len(stroke_infos)) #len(R))

    return DL_A, DL_R


def concavity_influence_dot(Sd, c, center):
    p = Sd.fskel.feature_point(c)
    b = Sd.fskel.feature_bisector(c)
    return np.exp(0.5*np.dot(geom.normalize(center - p), -b))
    #return np.dot(geom.normalize(pos - p), -b)

split_score = spl.split_score #spl.split_good_continuation


def debug_concavity_intersection(Sd, fork, forkC, split_keys, l=0, set_point=False,
                               lambda_t=2., iso=0.25, ref=1., jval=1.25, sigmah=0.01, lmult=1, use_mean=False):
    #print('cazzo')
    #return
    fskel = Sd.fskel
    features = fskel.features
    disks = fskel.MA.graph['disks']
    points = fskel.MA.graph['points']

    #forkC = Sd.fork_concavities(fsork)
    pie = fs.ForkPie(fskel, fork)

    plt.clf()
    plut.figure(3, 3)
    Sd.fskel.draw_shape_and_skeleton()
    plut.fill_circle(disks[fork].center, disks[fork].r, 'c', alpha=0.25)
    lines = []
    rays = []
    for c in forkC:
        #for p, b in fskel.feature_hermite_pairs(c):
        p = fskel.feature_point(c)
        b = fskel.feature_bisector(c)
        plut.draw_arrow(p, p+b*50, 'r')
        lines.append((p, p+b*50))
        rays.append((p, b, features[c].r))


    # Average of maximum influence points for each ligature region
    print('Lmult: %.3f'%lmult)
    center, pts, W = get_influence_point_and_weights(Sd, fork, forkC, use_mean)

    # VW = defaultdict(lambda:0.0)
    # # lig = set.union(*[fskel.ligature_vertices[c] for c in forkC])
    # for c in forkC: #[:2]: #[:1]:
    #     lig = fskel.ligature_vertices[c]
    #     p = fskel.feature_point(c)
    #     b = fskel.feature_bisector(c)
    #     #plut.draw_arrow(p + b*50, p, 'r', head_width=0.3)
    #     contact_to_ribs = fskel.contact_to_ribs[c]
    #     cVW = defaultdict(lambda:0.0)
    #     for i, v in contact_to_ribs:
    #         w = concavity_significance(Sd, c, fork, fskel.vpos[v], lmult, fskel.points[i])
    #         cVW[v] = max(cVW[v], w)
    #     for v, w in cVW.items():
    #         VW[v] += w
    #     #for v in lig:
    #     #    w = concavity_significance(Sd, c, fork, fskel.vpos[v], lmult)
    #     #    VW[v] += w
    #         #plut.draw_line(p, fskel.vpos[v], 'k', alpha=0.25, linewidth=0.25)

    # W = np.array(list(VW.values()))
    # V = list(VW.keys())
    # #
    # cbar = plut.ColorBar(W)
    # cbar.draw()
    # pts = []
    # for v, w in zip(V, W):
    #     #draw_vertex(fskel, v, cbar.color(w), 4)
    #     pts.append(fskel.vpos[v])
    # W = W / np.sum(W)

    pts = np.array(pts).T
    plt.scatter(pts[0], pts[1], c=W, cmap='turbo')

    if len(forkC) > 2:
        refp = center
    else:
        refp = disks[fork].center

    #refp = np.average(pts, axis=0, weights=W)

    # if len(forkC) > 2:
    #     refp = np.mean([fskel.feature_point(c) for c in forkC], axis=0)
    # else:
    #     refp = disks[fork].center

    # forkp = disks[fork].center
    # if iso<0:
    #     refp = geom.intersect_lines(lines, -iso, forkp)
    # else:
    #     refp = ray_intersection_gauss(rays, forkp, iso, ref)

    # maxpts = []
    # for c in forkC:
    #     lig = list(fskel.ligature_region(pie.incident_branches, set([c])))
    #     influences = [concavity_influence_dot(Sd, c, disks[n].center) for n in lig]
    #     maxpts.append(disks[lig[np.argmax(influences)]].center)
    # refp = np.mean(maxpts, axis=0)

    # node_weights = {}
    # for c in forkC:
    #     lig = list(fskel.ligature_region(pie.incident_branches, set([c])))
    #     influences = [concavity_significance(Sd, c, fork, disks[n].center) for n in lig]
    #     for infl, n in zip(influences, lig):
    #         if n in node_weights:
    #             node_weights[n] += infl
    #         else:
    #             node_weights[n] = infl
    # weights = [w for w in node_weights.values()]
    # pts = [disks[n].center for n in node_weights.keys()]
    # refp = pts[np.argmax(weights)]

    #maxpts.append(disks[lig[np.argmax(influences)]].center)
    #refp = np.mean(maxpts, axis=0)
    # refp = disks[lig[np.argmax(influences)]].center
    # if len(forkC) > 2:
    #     refp = geom.intersect_lines(lines, iso) #, forkp)
    # else:
    #     refp = disks[fork].center


    # if lig:
    #     refp = np.mean([disks[n].center for n in lig], axis=0)
    # else:
    #     lig = forkp

    # w = [1./np.sqrt(features[c].contact_length) for c in forkC]
    # w = np.array(w)/np.sum(w)
    # print(w)
    # pts = [fskel.feature_point(c) for c in forkC] #+ [forkp]
    # refp = np.average(pts, axis=0) #, weights=w)

    # if len(forkC) > 2:
    #     refp = np.mean([fskel.feature_point(c) for c in forkC], axis=0)
    # else:
    #     refp = disks[fork].center
    #if len(forkC) < 2:
    #    refp = disks[fork].center
    # Find common center of intersection for concavity bisectors
    # If no concavity is included the point is the fork center

    # Now also consider the concavities eventually assigned to splits
    C = set(forkC)
    for a, b in split_keys:
        C.add(a)
        C.add(b)

    histogram = [0,0,0]

    sectors = {}
    pts = {}
    weights = {}
    for sector in range(3):

        #continue
        for c in C:
            res = pie.is_feature_in_sector(c, sector)
            print(res)
            if res:
                h = concavity_significance(Sd, c, fork, refp, lmult)
                histogram[sector] = max(histogram[sector], h)
                sectors[c] = sector


    histogram = np.array(histogram)/np.sum(histogram)
    print(histogram)
    for i in range(3):
        pie.draw_sector(i, histogram[i], 'c', alpha=1)

    H = np.array(sorted(histogram)[::-1])
    #sigmah = 0.01
    CT = 2*(H[1] - H[2])/(np.sum(H)+sigmah) #(H[1] - H[2])/(H[0]+sigmah) #
    #CY = (H[0] - H[1])/(H[1]+sigmah)
    CY = (H[0] - H[1])/(np.sum(H)+sigmah)
    #p_t = CT / (CY + CT)

    #alpha_T = [jval, jval, 1.]
    #alpha_Y = [jval, 1., 1.]
    #pT = dirichlet.pdf(histogram, alpha_T)
    #pY = dirichlet.pdf(histogram, alpha_Y)

    #plt.title('CT=%.2f CY=%.2f rt=%.2f t=%.2f y=%.2f '%(CT,CY,p_t,pT, pY), fontsize=5)
    plt.title('CT=%.2f CY=%.2f'%(CT,CY), fontsize=5)

#     #         for i, split in enumerate(splits):
#     #             d = T_junction_simplex(pie, histogram, split, forkC)
#     #             simplex_likelihoods[i] = dirichlet.pdf(d, alpha_T)
#
    # # Examine saliency of splits
    split_saliencies = []
    splits = Sd.splits
    for a, b in split_keys:
        s = spl.split_good_continuation(Sd, splits[pair(a,b)])
        split_saliencies.append(s  * histogram[sectors[a]] * histogram[sectors[b]])

    split_saliencies = np.array(split_saliencies) / np.sum(split_saliencies)

    if len(split_saliencies):
        cbar = plut.ColorBar(split_saliencies, vmin=0, vmax=1)
        print(split_saliencies)
        i = np.argmax(split_saliencies)
        k = 0
        for (a, b), s in zip(split_keys, split_saliencies):
            plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), plut.cmap(s), linewidth=1.5)
            if k==i:
                plut.draw_line(fskel.feature_point(a), fskel.feature_point(b), 'r', linewidth=0.5)
            k += 1
        cbar.draw()


    #plut.fill_circle(refp, 9, 'r')
    plut.fill_circle(refp, 9, 'k')
    plut.fill_circle(refp, 5, 'w')

    plut.show()
#endf

def concavity_significance(Sd, c, fork, center, lmult=1, p=None):
    fskel = Sd.fskel
    features = fskel.features
    L0 = fskel.disks[fork].r #features[c].r
    A = max(fskel.features[c].contact_length, fskel.ds)
    if p is None:
        p = fskel.feature_point(c)
    b = fskel.feature_bisector(c)
    d = geom.distance(center, p)
    # Generative model a-la feldman
    f = np.exp(1*(np.dot(geom.normalize(center - p), -b)-1))/A
    #return f

    #h = f * np.exp(-0.5*(d/L0)**2)
    #h = f * np.exp(-(d/L0)**2)

    h = f * np.exp(-d/(L0*lmult)) # The two seems to be important at

    # Strain energy (potential) version
    #f = max(0.0, np.dot(geom.normalize(center - p), -b))/A
    #h = f * (max(0, L0-d) / L0)
    return h


    # fskel = Sd.fskel
    # features = fskel.features

    # disks = Sd.MA.graph['disks']

    # r = features[c].r
    # p = fskel.feature_point(c)
    # b = fskel.feature_bisector(c)
    # d = geom.distance(center, p)

    # #h = ((max(0.0, 1+np.dot(geom.normalize(center - p), -b))/features[c].contact_length))/d #   *features[c].saliency*np.exp(-d/disks[fork].r)
    # #
    # #
    # infl = np.exp(0.5*np.dot(geom.normalize(center - p), -b))
    # h = (infl/features[c].contact_length) * np.exp(-d/disks[fork].r)
    # #influence = np.exp(0.5*np.dot(geom.normalize(center - p), -b))
    # #h = influence*features[c].saliency*np.exp(-d/disks[fork].r)
    return h

def get_influence_point_and_weights(Sd, fork, forkC, use_mean=False):
    fskel = Sd.fskel

    VW = defaultdict(lambda:0.0)
    lig = set.union(*[fskel.ligature_vertices[c] for c in forkC])
    for c in forkC: #[:2]: #[:1]:
        lig = fskel.ligature_vertices[c]
        p = fskel.feature_point(c)
        b = fskel.feature_bisector(c)
        #plut.draw_arrow(p + b*50, p, 'r', head_width=0.3)
        # contact_to_ribs = fskel.contact_to_ribs[c]
        # cVW = defaultdict(lambda:0.0)
        # for i, v in contact_to_ribs:
        #     w = concavity_significance(Sd, c, fork, fskel.vpos[v], 2, fskel.points[i])
        #     cVW[v] = max(cVW[v], w)
        # for v, w in cVW.items():
        #     VW[v] += w

        for v in lig:
            w = concavity_significance(Sd, c, fork, fskel.vpos[v])
            VW[v] += w
            #plut.draw_line(p, fskel.vpos[v], 'k', alpha=0.25, linewidth=0.25)

    W = np.array(list(VW.values()))
    V = list(VW.keys())
    pts = []
    for v, w in zip(V, W):
        #draw_vertex(fskel, v, cbar.color(w), 4)
        pts.append(fskel.vpos[v])
    W = W / np.sum(W)

    if use_mean:
        center = np.mean([fskel.feature_point(c) for c in forkC], axis=0)
    else:
        center = np.average(pts, axis=0, weights=W)
    center = fskel.vpos[fork]
    return center, pts, W

def organize_concavities_and_splits(Sd, pie, forkC, split_keys):
    forkC = list(forkC)

    fskel = Sd.fskel
    disks = Sd.MA.graph['disks']
    features = Sd.fskel.features

    lines = []
    rays = []
    for c in forkC:
        p = fskel.feature_point(c)
        b = fskel.feature_bisector(c)
        lines.append((p, p+b*50))
        rays.append((p, b, features[c].r))

    fork = pie.fork
    forkp = disks[fork].center
    center = forkp

    # Average of maximum influence points for each ligature region
    if len(forkC) > 2: # 1: #2:
        center, V, W = get_influence_point_and_weights(Sd, fork, forkC)
        #center = np.mean([fskel.feature_point(c) for c in forkC], axis=0)

    else:
        center = forkp
    # maxpts = []
    # for c in forkC:
    #     lig = list(fskel.ligature_region(pie.incident_branches, set([c])))
    #     influences = [concavity_influence_dot(Sd, c, disks[n].center) for n in lig]
    #     maxpts.append(disks[lig[np.argmax(influences)]].center)
    # center = np.mean(maxpts, axis=0)

    # if forkC:
    #     if False: #iso<0:
    #         center = geom.intersect_lines(lines, 1., forkp)
    #     else:
    #         center = ray_intersection_gauss(rays, forkp, 0.25, 1.)



    significance = [concavity_significance(Sd, c, fork, center) for c in forkC]
    best_c = None
    best_key = None

    histogram = [0,0,0]

    # print(significance)
    if forkC:
        best_c = forkC[np.argmax(significance)]

        # Now also consider the concavities eventually assigned to splits
        # TODO remove me...
        # this should not be necessary as long as the split concavities are assigned to the same fork
        C = set(forkC)
        for a, b in split_keys:
            C.add(a)
            C.add(b)

        sectors = {}
        for i in range(3):
            #continue
            for c in C:
                res = pie.is_feature_in_sector(c, i)
                if res:
                    h = concavity_significance(Sd, c, fork, center)
                    histogram[i] = max(h, histogram[i])
                    sectors[c] = i

        histogram = np.array(histogram)/np.sum(histogram)

        # Examine saliency of splits
        if split_keys:
            split_saliencies = []
            splits = Sd.splits
            for a, b in split_keys:
                s = spl.split_good_continuation(Sd, splits[pair(a,b)]) #score
                split_saliencies.append(s * histogram[sectors[a]] * histogram[sectors[b]])
            best_key = split_keys[np.argmax(split_saliencies)]

    return histogram, best_c, best_key

def guess_junction_config():
    '''
    Ligature region with more than one split
    All combinations of splits for
    '''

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

    lo = jn.loscore  # ImScore(-1,0)


    # For test least salient branch without considering T-junctions
    #saliency_alt = [branch_saliency_segmentation(Sd, branch, force_segmentation=True)[0] for branch in pie.incident_branches]

    histogram, c, split_key = organize_concavities_and_splits(Sd, pie, forkC, split_keys)
    if split_key is not None:
        splits = [Sd.splits[split_key]]
    else:
        splits = []

    # splits = [Sd.splits[k] for k in split_keys]
    can_y = c is not None

    #brk()
    #splits = [Sd.splits[k] for k in split_keys]

    # NOTE
    # Use the term ambigous region to define ligatures.
    #
    # Junction callbacks
    def T(split, o={}):
        if split is None:
            return lambda: jn.invalid_junction("no_T")
        return lambda: jn.T_junction(rast, fork, pie, saliency, c, forkC, split, output=o)

    def y(kind, o={}):
        if can_y:  # c is not None:
            return lambda: jn.Y_junctions(rast, kind, fork, pie, saliency, c, forkC, splits, output=o)
        return lambda: jn.invalid_junction("y_no_c")

    def elb(o={}):
        if can_y:  # c is not None: # and split is None:
            return lambda: jn.elbow(rast, fork, pie, saliency, c, forkC, splits, output=o)
        return lambda: jn.invalid_junction("no_elbow")

    def blunt(sal, o={}):
        # if split is not None:
        #    return lambda: (lo, None, {}, 'no_blunt')
        return lambda: jn.blunt_tip(rast, fork, pie, sal, c, forkC, splits, output=o)

    def null(sal, o={}):
        # if split is not None:
        #    return lambda: (lo, None, {}, 'no_blunt')
        return lambda: jn.null_junction(rast, fork, pie, sal, c, forkC, splits, output=o)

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
    other_keys = ['y0', 'y1', 'y2', 'elbow', 'blunt', 'null'] #, 'blunt_seg', 'null_seg']
    for key in other_keys:
        output[key] = {}
        output[key]['support'] = []
    keys += other_keys

    funcs += [
        y(0, output['y0']),
        y(1, output['y1']),
        y(2, output['y2']),
        elb(output['elbow']),
        blunt(saliency, output['blunt']),
        null(saliency, output['null']),
        #blunt(saliency_alt, output['blunt_seg']),
        #null(saliency_alt, output['null_seg']),
    ]

    weights += [cfg.Y_junction_weight,
                cfg.Y_junction_weight,
                cfg.Y_junction_weight,
                1, # elbow
                1., # blunt
                cfg.null_junction_weight,
                #1., # blunt
                #cfg.null_junction_weight
                ]

    weights = np.array(weights) / np.sum(weights)

    scores = []
    junctions = []
    outputs = []
    labels = []
    valid = []
    score_terms = []
    energy_terms = []
    upper = 1e20
    si = []
    valid_funcs = []
    start_morpho = 0

    k = 0

    use_proba = False



    start_morpho = -1
    for key, f, w in zip(keys, funcs, weights):
        res, jun, o, name = f()
        # if not res:
        #     print(name)
        if res:
            # E_cover, E_shape = compute_cover_and_shape_energies(rast, o)
            # E_phi, E_r = turning_angle_and_radius_energies(Sd, o)
            #curvature = curv_score(Sd, o)

            #dcurv = dcurvature_cost(Sd, o)
            #cover, shape = compute_cover_and_shape_score(rast, o)
            if (not jn.is_topological(jun)) and jun.kind != 'elbow' and start_morpho == -1:
                start_morpho = k
            k += 1

            cover, shape = compute_cover_and_shape_score(rast, o)
            turning, radius = turning_angle_and_radius_prob(Sd, rast, o, fork, key)
            turning = np.log(o['score_data']['alpha'])
            #cover, shape = compute_cover_and_shape_costs(rast, o)
            #turning, radius = turning_angle_and_radius_cost(Sd, rast, o, fork, key)

            #radius = radius_cost(Sd, o)
            si.append(o['score_data']['stroke_infos'])
            valid.append(res)
            junctions.append(jun)
            outputs.append(o)
            labels.append(name)
            valid_funcs.append(f)
            score_terms.append(dict(cover=cover,
                                shape=shape,
                                #dcurv=dcurv,
                                turning=turning,
                                    radius=radius,
                                    w=np.log(w)))


        output[key]['jun'] = jun
        output[key]['output'] = o

    output['C'] = forkC

    def evidence(x, noise=None):
        return np.exp(x
                 )
        denom = x
        if noise is not None:
            denom = np.concatenate(x, [np.log(noise)])
        x = np.array(x) - logsumexp(x)
        return np.exp(x)

    # Terms
    # E_cover = np.array([s['cover'] for s in score_terms])
    # E_shape = np.array([s['shape'] for s in score_terms])
    # E_turning = np.array([s['turning'] for s in score_terms])
    # E_j = np.zeros_like(E_turning)
    #pshape = pshape / pshape[-1]


    cover_orig = np.array([s['cover'] for s in score_terms])
    P_cover = evidence(np.log(np.array([s['cover'] for s in score_terms])))
    P_shape = evidence(np.log(np.array([s['shape'] for s in score_terms])))
    P_turning = evidence(np.array([s['turning'] for s in score_terms]))
    P_radius = evidence(np.array([s['radius'] for s in score_terms]))
    priors = evidence(np.array([s['w'] for s in score_terms]))
    P_j = np.ones_like(P_turning)

    E_1 = P_cover * P_shape * priors  #* P_turning
    best = np.argmax(E_1)

    # Best based on image values
    #E_1 = E_cover + E_shape #+ E_turning
    #best = np.argmin(E_1)
    CT, CY = 0, 0
    H = np.array(sorted(histogram)[::-1])
    if not cfg.create_training_data:
        lambda_t = 3.
    else:
        lambda_t = 1

    CT = 2*lambda_t*(H[1] - H[2])/(np.sum(H) + 1e-5)
    CY = (H[0] - H[1])/(np.sum(H) + 1e-5)

    # If best junction is topological, also consider smoothness term and update
    if best < start_morpho:
        p_t = CT / (CY + CT)

        if splits:
            # E_j[0] = 1 - p_t
            # E_j[1:start_morpho] = p_t
            P_j[0:len(splits)] = CT #p_t
            P_j[len(splits):start_morpho] = CY #1-p_t

        #E_2 = E_cover + E_shape + E_turning + E_j
        #best = np.argmin(E_2[:start_morpho])
        E_2 = P_cover * P_shape * P_turning * P_j * priors
        best = np.argmax(E_2[:start_morpho])

        E = E_2
    else:
        E = E_1



    cell_size = (1.3, 1.6)

    def debug_scores():
        rast.draw_errors = True
        # if metric is not None:
        #    rast.metric = metric

        #cover, shape, turning, vj = E_cover, E_shape, E_turning, E_j
        cover, shape, turning, vj = P_cover, P_shape, P_turning, P_j

        plt.clf()
        mfig = plut.MultiFigure()
        mfig.begin(size=cell_size, max_cols=4)
        plt.suptitle('fork=%d'%fork)
        for i, (f, cost) in enumerate(zip(valid_funcs, E)):
        #for i, (f, e) in enumerate(zip(funcs, E)):
            mfig.add_subplot()
            # plut.fill_circle(np.zeros(2), 3, 'r')
            res = f()
            if i == best:
                ss = " V"
            else:
                ss = " "
            # score = fbeta(res[0].shape, res[0].cover)
            plt.title(
                    str(i)
                    +
                    ' '
                    +
                    res[-1]
                    + ss
                    #+ ": $%.2f * %.2f * %.2f=%.2f$"
                    + ": $%.2f + %.2f + %.2f + %.2f=%.2f$"
                    % (cover[i],
                       shape[i],
                       turning[i], #res[0].alpha,
                       vj[i],
                        cost)
                    , fontsize=4.5
                )

            plut.setup(ydown=True, axis_limits=geom.scale_rect(rast.box, 1.))
        #plt.tight_layout()
        mfig.end()

    def dbg(v=True):
        rast.debug_draw = v


    # # hacky manual labelling for data term in Hanzi
    # def store(ind):
    #     datastore_gt.add(feature_vec, ind)


    # For "24544", "35844", "34541", "23997", "38179"
    # forks_topo = [1303, 85, 393, 1739, 1833, 2587, 1392]
    # forks_morpho = [1503]
    #     "train_examples": {
    #     "31377":[{"795":"m"}],
    #     "39313":[{"1496":"t"}]
    # },
    # "test_examples": {
    #     "23940":[{"1732":"m"}],
    #     "31161":[{"233":"t"}]
    # }


    def get_key(name, char, db):
        if name in db:
            key = name # SVGs, char does not matter
        elif name + '_' + char in db:
            key = name + '_' + char
        else:
            key = None
        return key

    def store_if(fork, name, char, db, where, dbname):
        key = get_key(name, char, db)
        if key is None:
            return
        entries = db[key]
        sfork = str(fork)
        if sfork in entries:
            is_morpho = int(entries[sfork]=='m' or entries[sfork]==1)
            print('Adding %s:%s:%d to %s'%(name, sfork, is_morpho, dbname))
            where.add(feature_vec, is_morpho)
        else: # Also store remaining forks, since we know they are right
            is_morpho = int(best >= start_morpho)
            where.add(feature_vec, is_morpho)

    glyph_data = Sd.fskel.glyph_data
    if 'id' in glyph_data:
        name = glyph_data['id']
        char = glyph_data['char']
        store_if(fork, name, char, cfg.train_examples, datastore_train, "train")
        store_if(fork, name, char, cfg.test_examples, datastore_test, "test")


        # key = None
        # if name in cfg.train_examples:
        #     key = name
        # elif name + '_' + char in cfg.train_examples:
        # if name
        # if fork in forks_topo: #False: #fork in [1503, 1203, 2038, 85, 393, 1739]:
        #     store(0)
        #     #brk()
        # elif fork in forks_morpho:
        #     store(1)
        #     #brk()
        #     #debug_scores()
        # else:
        #     is_morpho = int(best >= start_morpho)
        #     store(is_morpho)
        #     #datastore_gt.add(np.concatenate([covers, conc, alpha, saliency_ordered]), is_morpho) #+ saliency_ordered, is_morpho)

    # if True:
    debug_histogram = lambda use_mean=False, lmult=1.: debug_concavity_intersection(Sd, fork, forkC, split_keys, lmult=lmult, use_mean=use_mean)

    if cfg.stop_at_junctions or fork in cfg.break_forks:#495]: #1503, 1203, 2038, 85, 393, 1739]: #1344, 1710]:
        debug_scores()
        # debug_concavity_intersection(Sd, fork, forkC, split_keys, l=0)
        brk()

    if cfg.create_training_data:
        debug_scores()

        glyph_key = Sd.glyph_data['id'] + '_' + Sd.glyph_data['char']
        db = utils.load_json('train_all.json')

        print('Select best')
        junction_scores = [{'kind':jun.kind,
                     'cover':P_cover[i],
                     'shape':P_shape[i],
                     'CT':CT,
                     'CY':CY,
                     'alpha':P_turning[i]} for i, jun in enumerate(junctions)]

        if glyph_key in db:
            glyph = db[glyph_key]
        else:
            glyph = {}

        if str(fork) in glyph and 'Heavy' not in Sd.glyph_data['id']:
            entry = glyph[str(fork)]
            entry['junctions'] = junction_scores
            print('fork %d exists, just saving scores')
            db[glyph_key] = glyph
            best = entry['best']
            utils.save_json(db, 'train_all.json')
        else:
            best = int(input())
            jun = junctions[best]
            entry = {'junctions': junction_scores,
                     'best': best}
            glyph[str(fork)] = entry

            pprint.pprint(junction_scores[best])
            print("Confirm %d: %s, 'n' aborts 'q' quits"%(best, jun.kind))
            q = input()
            if q == 'q':
                sys.exit()
            if q != 'n':
                db[glyph_key] = glyph
                utils.save_json(db, 'train_all.json')

    #_, jun, segments, _ = junctions_and_scores[best]
    jun = junctions[best]
    add_junctionf(fork, jun)

    if jun.kind == "elbow":
        Sd.elbows[fork] = jun
        pass  # elbow_and_Y_C.add(c)
    elif jun.kind == "blunt":
        Sd.blunt[fork] = jun
    elif jun.kind == "null":
        Sd.null[fork] = jun

    other_junction_paths(Sd, junctions[best], outputs[best]['segments'])

    # brk()

    return jun  # junctions_and_scores[0][1]

# def detect_other_junction(rast, fork, pie, saliency, c, forkC, split_keys, histogram, add_junctionf, output={}):
#     '''
#     Detects all junction types, with the exception of crossings that have been detected previously.
#     This is done with a two-stage procedure, which first distinguishes between topological (either T or Y), elbow, blunt, null
#     and eventually distinguishes the topological junction if the first stage has detected one.
#     While the first stage is sufficient to distinguish simple cases, for the case of topological junctions it is useful to consider
#     additional measures that do not apply easily to the morphological case.
#     The method considers all candidate T-junctions that would be produced by a split assigned to the fork (if any),
#     The three possible Y-junction configurations that can be produced by the most significant concavity (if any),
#     One elbow configuration,
#     And two types of blunt tips and null junctions.
#     The latter configurations are computed by considering two variants of branch saliency. The first uses branch saliency computed for the whole outline.
#     The second considers the outline with parts delimited by previously identified T-junctions removed.

#     '''
#     Sd = rast.Sd

#     lo = jn.loscore  # ImScore(-1,0)

#     can_y = c is not None

#     # For test least salient branch without considering T-junctions
#     saliency_alt = [branch_saliency_segmentation(Sd, branch, force_segmentation=True)[0] for branch in pie.incident_branches]

#     splits = [Sd.splits[k] for k in split_keys]

#     # Junction callbacks
#     def T(split, o={}):
#         if split is None:
#             return lambda: jn.invalid_junction("no_T")
#         return lambda: jn.T_junction(rast, fork, pie, saliency, c, forkC, split, output=o)

#     def y(kind, o={}):
#         if can_y:  # c is not None:
#             return lambda: jn.Y_junctions(rast, kind, fork, pie, saliency, c, forkC, splits, output=o)
#         return lambda: jn.invalid_junction("y_no_c")

#     def elb(o={}):
#         if can_y:  # c is not None: # and split is None:
#             return lambda: jn.elbow(rast, fork, pie, saliency, c, forkC, splits, output=o)
#         return lambda: jn.invalid_junction("no_elbow")

#     def blunt(sal, o={}):
#         # if split is not None:
#         #    return lambda: (lo, None, {}, 'no_blunt')
#         return lambda: jn.blunt_tip(rast, fork, pie, sal, c, forkC, splits, output=o)

#     def null(sal, o={}):
#         # if split is not None:
#         #    return lambda: (lo, None, {}, 'no_blunt')
#         return lambda: jn.null_junction(rast, fork, pie, sal, c, forkC, splits, output=o)

#     # Prepare junction detection callbacks and prepare debug output dicts (for debugging/visualisation)
#     # All T-junctions combos
#     keys = []
#     funcs = []
#     weights = []
#     for i, split in enumerate(splits):
#         # key and output
#         keys.append('t%d'%i)
#         output[keys[-1]] = {}
#         output[keys[-1]]['support'] = []
#         # callback
#         funcs.append(T(split, output[keys[-1]]))
#         # weight
#         weights.append(cfg.T_junction_weight)

#     # remaining junctions
#     other_keys = ['y0', 'y1', 'y2', 'elbow', 'blunt', 'null'] #, 'blunt_seg', 'null_seg']
#     for key in other_keys:
#         output[key] = {}
#         output[key]['support'] = []
#     keys += other_keys

#     funcs += [
#         y(0, output['y0']),
#         y(1, output['y1']),
#         y(2, output['y2']),
#         elb(output['elbow']),
#         blunt(saliency, output['blunt']),
#         null(saliency, output['null']),
#         #blunt(saliency_alt, output['blunt_seg']),
#         #null(saliency_alt, output['null_seg']),
#     ]

#     weights += [cfg.Y_junction_weight,
#                 cfg.Y_junction_weight,
#                 cfg.Y_junction_weight,
#                 1, # elbow
#                 1., # blunt
#                 cfg.null_junction_weight,
#                 #1., # blunt
#                 #cfg.null_junction_weight
#                 ]

#     weights = np.array(weights) / np.sum(weights)

#     scores = []
#     junctions = []
#     outputs = []
#     labels = []
#     valid = []
#     score_terms = []
#     energy_terms = []
#     upper = 1e20
#     si = []
#     valid_funcs = []
#     start_morpho = 0

#     k = 0

#     use_proba = False

#     if use_proba:
#         def preprocess_scores(x):
#             x = np.array(x) - logsumexp(x)
#             return np.exp(x)
#     else:
#         def preprocess_scores(x):
#             x = np.array(x) # / np.median(x) #np.sum(x)
#             return x


#     for key, f in zip(keys, funcs):
#         res, jun, o, name = f()
#         if not res:
#             print(name)
#         if res:
#             # E_cover, E_shape = compute_cover_and_shape_energies(rast, o)
#             # E_phi, E_r = turning_angle_and_radius_energies(Sd, o)
#             #curvature = curv_score(Sd, o)

#             #dcurv = dcurvature_cost(Sd, o)
#             #cover, shape = compute_cover_and_shape_score(rast, o)
#             if not jn.is_topological(jun):
#                 start_morpho = k
#             k += 1


#             if use_proba:
#                 turning, radius = turning_angle_and_radius_proba(Sd, rast, o, fork, key)
#                 cover, shape = compute_cover_and_shape_score(rast, o)
#                 cover = np.log(cover)
#                 shape = np.log(shape)
#             else:
#                 cover, shape = compute_cover_and_shape_costs(rast, o)
#                 turning, radius = turning_angle_and_radius_cost(Sd, rast, o, fork, key)

#             #radius = radius_cost(Sd, o)
#             si.append(o['score_data']['stroke_infos'])
#             valid.append(res)
#             junctions.append(jun)
#             outputs.append(o)
#             labels.append(name)
#             valid_funcs.append(f)
#             score_terms.append(dict(cover=cover,
#                                 shape=shape,
#                                 #dcurv=dcurv,
#                                 turning=turning,
#                                 radius=radius))


#         output[key]['jun'] = jun
#         output[key]['output'] = o



#     # Terms
#     pcover = preprocess_scores([s['cover'] for s in score_terms])
#     #pcover = pcover / pcover[-1]
#     pshape = preprocess_scores([s['shape'] for s in score_terms])
#     #pshape = pshape / pshape[-1]

#     # #cdcurv = preprocess_scores([s['dcurv'] for s in score_terms])
#     psmoothness = preprocess_scores([s['turning'] for s in score_terms]) #**cfg.junction_association_weight
#     pradius = preprocess_scores([s['radius'] for s in score_terms]) #**cfg.junction_association_weight
#     #psmoothness = (psmoothness/psmoothness[-1]) #**0.3
#     #pradius = (pradius/pradius[-1]) #**0.3

#     # E_cover = np.array([e['E_cover'] for e in energy_terms])
#     # E_shape = np.array([e['E_shape'] for e in energy_terms])
#     # E_phi = np.array([e['E_phi'] for e in energy_terms])
#     # E_r = np.array([e['E_r'] for e in energy_terms])
#     # E_cover = 0*(E_cover / E_cover[-1])
#     # E_shape = (E_shape / E_shape[-1])
#     # E_phi = 0.1*(E_phi / E_phi[-1])
#     # E_r = 0.1*(E_r / E_r[-1])

#     # E = E_cover + E_shape + E_phi + E_r
#     # Data-term if used
#     # sectors = [pie.opposite_sectors[fs.branch_key(pie.incident_branches[i])] for i in range(3)]
#     # I = np.argsort(saliency)
#     # feature_vec = np.concatenate([[saliency[i] for i in I], [histogram[sectors[i]] for i in I]])
#     # pred = datastore.predict(feature_vec)  #covers + conc + alpha)
#     # if pred > -1:
#     #     prob = datastore.predict_proba(feature_vec) #covers + conc + alpha)
#     #     # scores[:4] *= prob[0]
#     #     # scores[4:] *= prob[1]
#     #     #if prob[pred] >= 0.7:
#     #     if pred==0:
#     #         pcover[:start_morpho] *= cfg.predict_weight #1.5
#     #     else:
#     #         pcover[start_morpho] *= cfg.predict_weight #1.5

#     # Compute scores considering topological junctions as a general class.
#     #scores = pcover * pshape * weights * (psmoothness**cfg.junction_association_weight)
#     #scores_morpho = np.array(scores)
#     #simplex_likelihoods = np.zeros(len(scores)) #+ 1e-10

#     if use_proba:
#         V = pcover * pshape * psmoothness * pradius
#         best = np.argmax(V) #np.argmax(scores)
#     else:
#         V = pcover + pshape + psmoothness + pradius
#         best = np.argmin(V) #np.argmax(scores)
#     #best = np.argmax(scores)
#     # Workaround for degenerate CASA branches that can produce 0 scores for all junction types (all radii are 0)
#     # see "Kazuraki SP2N L", "来". Need to investigate
#     #if not np.max(scores) > 0:
#     #   best = len(scores)-1 #start_morpho + 2

#     output['C'] = forkC

#     # # If best junction is topological, also consider smoothness term and update
#     # if False: #best < start_morpho:
#     #     # compute T-junction likelihoods, if any
#     #     # This can be done by considering the likelihood of the normalised significances for each sector
#     #     # given an "ideal" configuration. A Dirichlet distribution works well for this case.
#     #     if cfg.use_simplex:
#     #         jval = cfg.concavity_simplex_alpha
#     #         alpha_T = [jval, jval, 1.]
#     #         alpha_Y = [jval, 1., 1.]
#     #         for i, split in enumerate(splits):
#     #             d = T_junction_simplex(pie, histogram, split, forkC)
#     #             simplex_likelihoods[i] = dirichlet.pdf(d, alpha_T)
#     #             output[keys[i]]['concavity_simplex'] = d
#     #         start_y = len(splits)
#     #         d = Y_junction_simplex(pie, histogram, c)
#     #         pY = dirichlet.pdf(d, alpha_Y)
#     #         for i in range(3):
#     #             output[keys[start_y + i]]['concavity_simplex'] = d
#     #             simplex_likelihoods[start_y + i] = pY
#     #     else:
#     #         simplex_likelihoods = np.ones_like(scores)

#     #     psmoothness = preprocess_scores([j[0].alpha for j in junctions_and_scores])
#     #     psmoothness_orig = psmoothness
#     #     psmoothness = np.exp(-psmoothness) #/np.max(psmoothness))
#     #     #psmoothness =
#     #     # Non-weighted (breaks for some cases, such as Impact Q, where influence of association is excessive)
#     #     # scores = scores*simplex_likelihoods*psmoothness
#     #     # Weighted version
#     #     #scores = np.exp(np.log(scores) + cfg.junction_association_weight*np.log(psmoothness) + np.log(simplex_likelihoods))
#     #     scores = scores*simplex_likelihoods*(psmoothness**cfg.junction_association_weight)
#     #     best_prev = best
#     #     best = np.argmax(scores[:start_morpho])

#     cell_size = (1.3, 1.6)

#     def debug_scores():
#         rast.draw_errors = True
#         # if metric is not None:
#         #    rast.metric = metric

#         plt.clf()
#         mfig = plut.MultiFigure()
#         mfig.begin(size=cell_size, max_cols=4)
#         plt.suptitle('fork=%d'%fork)
#         for i, (f, score) in enumerate(zip(valid_funcs, V)):
#         #for i, (f, e) in enumerate(zip(funcs, E)):
#             mfig.add_subplot()
#             # plut.fill_circle(np.zeros(2), 3, 'r')
#             res = f()
#             if i == best:
#                 ss = " V"
#             else:
#                 ss = " "
#             # score = fbeta(res[0].shape, res[0].cover)
#             plt.title(
#                     str(i)
#                     +
#                     ' '
#                     +
#                     res[-1]
#                     + ss
#                     #+ ": $%.2f * %.2f * %.2f=%.2f$"
#                     + ": $%.2f * %.2f * %.2f * %.2f=%.2f$"
#                     % (pcover[i],
#                         pshape[i],
#                         psmoothness[i], #res[0].alpha,
#                         pradius[i],
#                         score)
#                     , fontsize=4.5
#                 )  # score))
#                 # plt.title(
#                 #         str(i)
#                 #         +
#                 #         ' '
#                 #         +
#                 #         res[-1]
#                 #         + ss
#                 #         #+ ": $%.2f * %.2f * %.2f=%.2f$"
#                 #         + ": $%.2f + %.2f + %.2f + %.2f=%.2f$"
#                 #         % (E_cover[i],
#                 #            E_shape[i],
#                 #            E_phi[i], #res[0].alpha,
#                 #            E_r[i],
#                 #            e)
#                 #         , fontsize=4.5
#                 #     )  # score))

#             plut.setup(ydown=True, axis_limits=geom.scale_rect(rast.box, 1.))
#         #plt.tight_layout()
#         mfig.end()

#     def dbg(v=True):
#         rast.debug_draw = v

#     # # hacky manual labelling for data term in Hanzi
#     # def store(ind):
#     #     datastore_gt.add(feature_vec, ind)


#     # For "24544", "35844", "34541", "23997", "38179"
#     # forks_topo = [1303, 85, 393, 1739, 1833, 2587, 1392]
#     # forks_morpho = [1503]
#     #     "train_examples": {
#     #     "31377":[{"795":"m"}],
#     #     "39313":[{"1496":"t"}]
#     # },
#     # "test_examples": {
#     #     "23940":[{"1732":"m"}],
#     #     "31161":[{"233":"t"}]
#     # }


#     def get_key(name, char, db):
#         if name in db:
#             key = name # SVGs, char does not matter
#         elif name + '_' + char in db:
#             key = name + '_' + char
#         else:
#             key = None
#         return key

#     def store_if(fork, name, char, db, where, dbname):
#         key = get_key(name, char, db)
#         if key is None:
#             return
#         entries = db[key]
#         sfork = str(fork)
#         if sfork in entries:
#             is_morpho = int(entries[sfork]=='m' or entries[sfork]==1)
#             print('Adding %s:%s:%d to %s'%(name, sfork, is_morpho, dbname))
#             where.add(feature_vec, is_morpho)
#         else: # Also store remaining forks, since we know they are right
#             is_morpho = int(best >= start_morpho)
#             where.add(feature_vec, is_morpho)

#     glyph_data = Sd.fskel.glyph_data
#     if 'id' in glyph_data:
#         name = glyph_data['id']
#         char = glyph_data['char']
#         store_if(fork, name, char, cfg.train_examples, datastore_train, "train")
#         store_if(fork, name, char, cfg.test_examples, datastore_test, "test")


#         # key = None
#         # if name in cfg.train_examples:
#         #     key = name
#         # elif name + '_' + char in cfg.train_examples:
#         # if name
#         # if fork in forks_topo: #False: #fork in [1503, 1203, 2038, 85, 393, 1739]:
#         #     store(0)
#         #     #brk()
#         # elif fork in forks_morpho:
#         #     store(1)
#         #     #brk()
#         #     #debug_scores()
#         # else:
#         #     is_morpho = int(best >= start_morpho)
#         #     store(is_morpho)
#         #     #datastore_gt.add(np.concatenate([covers, conc, alpha, saliency_ordered]), is_morpho) #+ saliency_ordered, is_morpho)

#     # if True:
#     if cfg.stop_at_junctions or fork in cfg.break_forks:#495]: #1503, 1203, 2038, 85, 393, 1739]: #1344, 1710]:
#         debug_scores()
#         brk()

#     #_, jun, segments, _ = junctions_and_scores[best]
#     jun = junctions[best]
#     add_junctionf(fork, jun)

#     if jun.kind == "elbow":
#         Sd.elbows[fork] = jun
#         pass  # elbow_and_Y_C.add(c)
#     elif jun.kind == "blunt":
#         Sd.blunt[fork] = jun
#     elif jun.kind == "null":
#         Sd.null[fork] = jun

#     other_junction_paths(Sd, junctions[best], outputs[best]['segments'])

#     # brk()

#     return jun  # junctions_and_scores[0][1]

def concavity_histogram(Sd, pie, C, significances):
    ''' Organises concavity significance into a histogram, with a bin for each sector produced by the fork'''
    histogram = np.zeros(3)
    for i in range(3):
        for j, c in enumerate(C):
            if pie.is_feature_in_sector(c, i):
                histogram[i] = max(histogram[i], significances[j])
    return histogram

def preprocess_casa_null_junctions(Sd):
    def add_junction(fork, jun):
        Sd.junctions.append(jun)
        Sd.junction_map[fork].append(jun)

    # consider CASA only branches as null-junctions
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
            res, jun, o, _ = jn.null_junction(Sd, fork, pie, saliency, None, Sd.fork_concavities(fork), None)
            other_junction_paths(Sd, jun, o['segments'])
            #other_junction_paths(Sd, 0, jun, segs, '')
            add_junction(fork, jun)
            Sd.null[fork] = jun


def label_other_junctions(Sd, all_forks, step_data={}, output={}):
    """Label all junctions other than crossings"""
    fskel = Sd.fskel
    MA = Sd.MA
    H = Sd.H

    features = MA.graph["features"]
    splits = H.graph["splits"]
    discarded = set()

    i = 0

    parsed_forks = set()

    connection_forks = set()

    Sd.branch_key_to_T = {}

    # Consider any concavity shared by two crossing splits and separating the same fork as locally convex
    X = nx.Graph()
    locally_convex = set()

    for jun in Sd.junctions:
        if jun.kind == "crossing":
            si, sj = jun.data["splits"]

            X.add_edge(*si)
            X.add_edge(*sj)
            connection_forks |= set(jun.glue_nodes)
    for n in X.nodes():
        if X.degree(n) >= 2:
            locally_convex.add(n)

    for n in locally_convex:
        remove_node_safe(H, n)

    # Local helpers
    def remove_visited_splits():
        edges = list(H.edges())
        for a, b in edges:
            f = splits[pair(a, b)].fork
            if Sd.paths.is_fork_fully_grouped(Sd, f):
                remove_edge_safe(H, a, b)

    def parse_fork(fork, jun):
        parsed_forks.add(fork)
        if (
            "branches" in jun.data
        ):  # There may be more than one branch if this is a compound split
            for branch in jun.data["branches"]:
                parsed_forks.add(branch[0])

    def add_junction(fork, jun):
        Sd.junctions.append(jun)
        Sd.junction_map[fork].append(jun)
        parse_fork(fork, jun)

    # TODO clean this up, parse preprocessed null forks
    for jun in Sd.junctions:
        if jun.kind == 'null':
            fork, = jun.forks
            parse_fork(fork, jun)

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
            res, jun, o, _ = jn.null_junction(Sd, fork, pie, saliency, None, Sd.fork_concavities(fork), None)
            other_junction_paths(Sd, jun, o['segments'])

            #other_junction_paths(Sd, 0, jun, segs, '')
            add_junction(fork, jun)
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

        #a, b = keys[np.argmax(split_saliencies)]c
        #with perf_timer('Testing junctions:') as tt:
        output['junctions'][fork] = {}
        candidate_split  = []
        if keys:
            candidate_split = [keys[np.argmax(split_saliencies)]]
        candidate_split = keys
        # [pair(a,b)]
        jun = detect_other_junction(
                rast, fork, pie, branch_saliencies, c, forkC, candidate_split, histogram, add_junction, output=output['junctions'][fork]
                )

        discard_C = set()
        # if fork==1260:
        #     brk()

        if jun.kind == "T":
            Sd.branch_key_to_T[fs.branch_key(jun.branch)] = jun
            # Remove any split that is assigned to this fork
            a, b = jun.C
            #Sd.visited_concavities.add(a)
            #Sd.visited_concavities.add(b)
            # Kegger M for examples where this useful, with respct to just ignoring split concavities
            # (Nested elbow)
            discard_C |= get_locally_convex_concavities(Sd, splits[pair(a, b)])

            for key in keys:
                remove_edge_safe(H, *key)
            # brk()

            # Always discard a concavity with two incident splits
            X.add_edge(a, b)
            if X.degree(a) > 1:
                discard_C.add(a)
            if X.degree(b) > 1:
                discard_C.add(b)

        elif jun.kind == "Y":
            c, = jun.C
            discard_C.add(c)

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
        # "Extra" non-salient branches disqualified by compound splits
        self.split_extra = set()

        self.collapsed_incident = {}

    def collapse_compound_split(self, split):
        Sd = self.Sd
        protruding = split.protruding
        group = set([branch[0] for branch in split.branches])

        # Compound split case

        branches = fs.fork_group_incident_branches(Sd, group, skip_glue=False)
        protruding_ids = set([BID(branch) for branch in split.branches])
        combs = combinations(group, 2)
        glue = set()
        for fa, fb in combs:
            path = nx.shortest_path(Sd.MA, fa, fb)
            for n in path:
                glue = glue | set(path)

        disqualified_branches = [
            branch for branch in branches if jn.branch_fully_covered(branch, glue)
        ]

        extra_non_salient_branches = [branch for branch in split.branches[1:]]
        disqualified_branches += extra_non_salient_branches
        self.split_extra |= set([BID(b) for b in extra_non_salient_branches])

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
        #_, tip = get_tips(Sd, split.branches)
        tip, r = jn.get_tip_and_radius(Sd, protruding_seg[0].p, split.branches)
        protruding_seg[-1].p = tip
        protruding_seg[-1].r = geom.distance(pa, pb) / 2 #r
        protruding_seg = jn.straighten_segment(protruding_seg)
        Sd.paths.set_segment(protruding_seg)

        # Disqualify
        Sd.paths.disqualify(protruding_seg, disqualified_branches, keep=[split.protruding[0]])


    def get_fork_group(self, fork):
        if fork in self.collapsed_groups:
            return self.collapsed_groups[fork]
        return [fork]

    def get_incident_branches(self, fork):
        if fork in self.collapsed_incident:
            return self.collapsed_incident[fork]
        return fs.fork_incident_branches(self.Sd, fork) # TODO check if this is should not be Sd

    def collapse_compound_splits(self):
        for a, b in self.Sd.H.edges():
            split = self.Sd.splits[pair(a, b)]
            if spl.is_split_compound(split):
                self.collapse_compound_split(split)


class StrokeDecomposition:
    """Performs junction analyisis and stroke grouping.
    Splits are computed here also
    """

    def __init__(self, fskel):
        glob["Sd"] = self  # <- debug

        self.glyph_data = fskel.glyph_data

        self.fskel = fskel

        self.paths = sg.StrokeGraph(self, self.branches)

        self.concavity_radius_median = np.median(
            [f.r for f in fskel.features if f.sign < 0.0]
        )
        self.concavity_radius_std = max(
            10.0, np.std([f.r for f in fskel.features if f.sign < 0.0])
        )

        self.concavity_radius_max = np.max(
            [f.r for f in fskel.features if f.sign < 0.0]
        )

        self.max_radius = fskel.max_radius
        self.mean_radius = fskel.mean_radius
        self.std_radius = fskel.std_radius

        self.rect = geom.bounding_box(self.shape, padding=100)

        self.junctions = []
        self.junction_map = defaultdict(list)

        self.collapsed = Collapsed(self)

        self.visited_concavities = set()
    # endf

    @property
    def branches(self):
        return self.fskel.branches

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
            C |= self.fskel.fork_concavities[fork] #fork_concavities(self, f)
        return C

    def branch_length(self, branch):
        fskel = self.fskel
        vpos = fskel.MA.graph["vpos"]
        P = branch_contour(branch, vpos)
        return geom.chord_length(P)

    def is_branch_protruding_from_crossing(self, branch):
        return fs.branch_key(branch) in self.crossing_branches

    def is_branch_crossing(self, branch):
        if fs.branch_key(branch) in self.crossing_connected_branch_keys:
            return True
        if not set(branch) - self.crossing_glue:
            return True
        return False
    # endf

    def junction_types_for_fork(self, f):
        """ Return junction types for a given fork"""
        if not f in self.junction_map:
            return set()
        return set([jun.kind for jun in self.junction_map[f]])

    # endf

    def find_tip_T_junction(self, branch):
        '''Search for a T-junction that has a protruding branch emanating in the
        opposite direction of the specified branch
        '''
        if branch[-1] in self.junction_map:
            for jun in self.junction_map[branch[-1]]:
                if jn.is_t_type(jun) and fs.branch_key(branch[::-1]) == fs.branch_key(
                    jun.data["protruding_branch"]
                ):
                    return jun
        return None
    #endf

    def compute_splits(self, split_graph_callback=None):
        # Build split graph (vertices are concavities)
        all_forks = [n for n in self.MA.nodes() if self.MA.degree(n) > 2]
        H = spl.create_split_and_concavity_graph(
            self, all_forks,
            callback=split_graph_callback)
        self.H = H
        # note actual splits are indexed by concavity pairs
        self.splits = H.graph["splits"]

    def label_junctions(self,
                      split_graph_callback=None,
                      step_data={},
                      output={}):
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

        all_forks = [n for n in self.MA.nodes() if self.MA.degree(n) > 2]

        self.compute_splits(split_graph_callback=split_graph_callback)
        H = self.H

        # split length and concavity radius stats
        features = self.fskel.features
        Cradii = np.array([f.r for f in features if f.sign < 0])
        max_concavity_radius = 1000.0
        if len(Cradii):
            max_concavity_radius = np.max(Cradii)
        if len(H.edges()):
            max_split_length = np.max([spl.split_length(self, a, b) for a, b in H.edges()])
            av_split_length = np.mean([spl.split_length(self, a, b) for a, b in H.edges()])
        else:
            max_split_length = self.fskel.max_radius * 2
            av_split_length = self.fskel.mean_radius * 2  # 1.
        self.max_concavity_radius = max_concavity_radius
        self.max_split_length = max_split_length
        self.av_split_length = av_split_length

        if 'steps' in step_data:
            step_data['steps'].append(copy.deepcopy(self))

        output['junctions'] = {}
        self.junctions = []
        self.crossings = []
        self.blunt = {}
        self.elbows = {}
        self.junction_map = defaultdict(list)
        self.morphological_tips = set()
        self.null = {}
        self.crossing_branches = set()
        self.crossing_glue = set()
        self.crossing_branches = set()

        # Adjust compound splits
        self.collapsed.collapse_compound_splits()
        if 'steps' in step_data:
            step_data['steps'].append(copy.deepcopy(self))

        # brk()
        # Recompute feature skeleton planar map
        branches_without_compound = [branch for branch in self.branches if not BID(branch) in self.collapsed.split_extra]

        self.fskel.compute_branch_planar_map(branches_without_compound)

        # TODO look at collapsed here...
        self.fork_pies = {}
        for f in all_forks:
            pie = self.fork_pie(f) #, branches=self.branches)
            self.fork_pies[f] = pie

        # self.fskel.planar_map = None
        preprocess_casa_null_junctions(self)

        # Compute crossings
        label_crossings(self, all_forks, cfg.debug_crossings, step_data=step_data, output=output)

        # Remaining junction types
        debug_print("labelling remaining junction types")
        label_other_junctions(self, all_forks, step_data=step_data, output=output)

        post_label_crossings(self, output)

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
        for fork, blunt in self.blunt.items():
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
    flow_dir = spl.split_flow_direction(fskel, a, b, forks)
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
