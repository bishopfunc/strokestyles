""" Junction analisys and segmentation
"""

from importlib import reload
import time, math, pdb, copy, os, sys
from pprint import pprint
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
import strokestyles.junction_classify as jc
import strokestyles.disk_rasterizer as dr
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
reload(jc)
reload(dr)

from strokestyles.disk_rasterizer import DiskRasterizer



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
def create_stroke_decomposition(input, size=150, flip_y=False, union=False, label_junctions=True, save_steps=None):
    if type(input) == tuple:
        db, name, char = input
        shape, glyph_data = cmn.load_glyph(db, name, char, size)
    elif type(input) == list:
        shape, glyph_data = cmn.preprocess_shape(input, size)
    elif type(input) == np.ndarray:
        shape, glyph_data = cmn.preprocess_shape([input], size)
    elif '.svg' in input:
        shape, glyph_data = cmn.load_svg(input, size=size, flip_y=flip_y, union=union)
    elif '.json' in input:
        shape, glyph_data = cmn.load_json_shape(input, size=size, flip_y=flip_y, union=union)

    #MA, exterior_MA, features = casa.compute_skeleton_and_features(shape)
    MA, exterior_MA = fs.compute_skeleton_and_features(shape)
    fskel = fs.FeatureSkeleton(shape, MA, exterior_MA, glyph_data)
    Sd = StrokeDecomposition(fskel, save_steps=save_steps)
    if label_junctions:
        Sd.label_junctions()
    return Sd


def debug_error(msg):
    print(msg)
    # pdb.set_trace()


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





######################################################################
## fork incident branches and concavities


# def fork_concavities(Sd, fork):
#     return Sd.fskel.fork_concavities[fork]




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
    plt.clf()
    plut.figure(2.5, 2.5)

    plut.stroke_shape(Sd.shape, "k")
    casa.draw_skeleton(Sd.MA)
    vpos = Sd.MA.graph["vpos"]

    P = branch_contour(branch, vpos)
    plut.stroke_poly(P, "r", closed=False, linewidth=2.0)

    beta = fs.branch_saliency(Sd, branch, debug_draw=True)
    plt.title("$\\beta=%.3f$" % (beta))
    plut.show()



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

    # if not spl.local_convexity(Sd, *ssl): #spl.concavity_visibility(Sd, *ssl):
    #     return not_associated
    # if not spl.local_convexity(Sd, *ssr): #spl.concavity_visibility(Sd, *ssr):
    #     return not_associated

    # This does not work for ligature-5.svg
    # if not spl.is_split_internal(Sd, *ssl, shape=offset_shape):

    #     #spl.is_split_internal(Sd, *ssl, shape=offset_shape)
    #     return not_associated
    # if not spl.is_split_internal(Sd, *ssr, shape=offset_shape):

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


    # if abs(geom.angle_between(dl, dr)) > geom.radians(cfg.max_crossing_angle):
    #     return not_associated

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
    # sigma_d = (
    #     geom.distance(pair_l[1][0], pair_l[0][0])
    #     + geom.distance(pair_r[1][0], pair_r[0][0])
    # ) / 2
    # sigma_d = max(sigma_d, max(disks[split_i.fork].r, disks[split_j.fork].r) * 2)

    sigma_d = Sd.max_radius * 2 * np.sqrt(2) # TODO this is mean in splits, check for consistency
    # sigma_d = Sd.mean_radius * 2 * np.sqrt(2) # TODO this is mean in splits, check for consistency

    alpha_l = fs.hermite_association(Sd, *pair_l[0], *pair_l[1], sigma_d) # ernst_association(*pair_l[0], *pair_l[1], sigma_d, flip_first=True)
    alpha_r = fs.hermite_association(Sd, *pair_r[0], *pair_r[1], sigma_d) #, flip_first=True)

    return alpha_l, alpha_r


def create_crossing_path(Sd, split_i, split_j, branch_path, multitraced, output={}):
    crossing_path = [Sd.paths.get_branch_segment(Sd, b) for b in branch_path]
    seg_i = Sd.paths.get_branch_segment(Sd, split_i.protruding)
    seg_j = Sd.paths.get_branch_segment(Sd, split_j.protruding)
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

    return crossing_path

    # if len(A) > 1:
    #     Sd.paths.disqualify(Sd, seg_i, A[1:])
    # if len(B) > 1:
    #     Sd.paths.disqualify(Sd, seg_i, B[1:])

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
    ''' groups splits based on common ligature
    Uses fork. This creates problems with configurations such as Old London A'''
    fskel = Sd.fskel
    uf = UnionFind()

    regions_to_splits = defaultdict(set)
    for a, b in H.edges():
        key = pair(a, b)
        split = Sd.splits[key]
        for branch in split.branches:
            f = branch[0]
            if f in fskel.vertex_to_ligature_region:
                r = fskel.vertex_to_ligature_region[f]
                regions_to_splits[r].add(key)
        #ra = fskel.concavity_to_ligature_region[a]
        #rb = fskel.concavity_to_ligature_region[b]
        #regions_to_splits[ra].add(key)
        #regions_to_splits[rb].add(key)

    return [splits for splits in regions_to_splits.values()]


def splits_for_ligature_regions_C(Sd, H):
    ''' groups splits based on common ligature'''
    fskel = Sd.fskel
    uf = UnionFind()

    regions_to_splits = defaultdict(set)
    for a, b in H.edges():
        key = pair(a, b)
        split = Sd.splits[key]
        for branch in split.branches:
            f = branch[0]
            if f in fskel.vertex_to_ligature_region:
                r = fskel.vertex_to_ligature_region[f]
                regions_to_splits[r].add(key)
        ra = fskel.concavity_to_ligature_region[a]
        rb = fskel.concavity_to_ligature_region[b]

        regions_to_splits[ra].add(key)
        regions_to_splits[rb].add(key)
        uf.union(ra, rb)

    groups = []
    for regions in uf.get_sets().values():
        group = set()
        for r in regions:
            group |= regions_to_splits[r]
        groups.append(group)

    return groups

def label_crossings_for_splits(Sd, split_keys, force_multitrace=False, output={}, debug_draw=False):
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
        #brk()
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

    all_pairs = copy.deepcopy(pairs)
    # exterior (non-nested) split pairs,
    # do not have a protruding branch covered by crossing path of another pair
    # Rare but necessary, an example is 35529 Hanzi. We can do this here (better areas)
    # Or as we go when parsing splits
    unnested = []
    for i, p in enumerate(pairs):
        nested = False
        for si in p:
            split = splits[si]
            a, b = split.C
            P = set(split.protruding[1:])
            if not P - glue:
                nested = True
                #brk()
                if not debug_draw:
                    break
                else:
                    plut.draw_line(
                        Sd.feature_point(a), Sd.feature_point(b), 'r', linestyle=':'
                    )
            else:
                if debug_draw:
                    plut.draw_line(
                        Sd.feature_point(a), Sd.feature_point(b), 'r'
                    )
        if nested:
            #brk()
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

    unnested_splits = set()
    for si, sj in pairs:
        unnested_splits.add(si)
        unnested_splits.add(sj)


    for i, (si, sj) in enumerate(pairs):
        # Check if splits are already part of a crossing
        # Old London X for a case where this breaks, the test below should be sufficient
        if si in paired or sj in paired:
            continue

        #brk()

        split_i = splits[si]
        split_j = splits[sj]
        hermite_i = split_i.hermite_pair_flow
        hermite_j = split_j.hermite_pair_flow

        branch_i = split_i.protruding
        branch_j = split_j.protruding

        if not set(branch_i) - glue:
            continue
        if not set(branch_j) - glue:
            continue

        # Create resulting path
        # Make sure it is a path that covers at least one branch along crossing path (for loops)
        # (1 branch + 1 branch + two forks)
        branches = fskel.branch_path(branch_i, branch_j, min_length=4)[1:-1]
        glue = set(sum(branches, []))

        crossing_glue |= glue

        # Now update the protrusions for this crossing
        #protruding_nodes += [split_protruding[si], split_protruding[sj]]
        splits_debug += [(si, sj), (si, sj)]

        branch_path = fs.reorient_branch_sequence(branches, branch_i[0])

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

        jun = jn.Crossing(
            forks=[branch_i[0], branch_j[0]],
            glue_nodes=glue,
            C=C,
            branches = [branch_i, branch_j],
            crossing_path = branch_path,
            data={
                "splits": [si, sj],
                "inferred": pair(inferred_1, inferred_2),
                "key": pair(si, sj),
                "disqualified": [], #disqualified_branches
                #"crossing_path": glue_paths[0],
            }
        )

        crossings_connections_paths.append((jun, connection, branch_path))

        add_paired(si)
        add_paired(sj)

    crossing_to_path_bids = []
    for jun, connection, branch_path in crossings_connections_paths:
        crossing_to_path_bids.append(set([BID(b) for b in branch_path]))

    multitraced_segments = []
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
        branch_i = split_i.protruding
        branch_j = split_j.protruding

        crossing_output = {}
        multitraced_segments += create_crossing_path(Sd, split_i, split_j,
                                                     branch_path,
                                                     multitraced or force_multitrace,
                                                     crossing_output)


        Sd.crossing_glue |= connection.glue

        Sd.connections[pair(si, sj)] = connection

        # discard any split (globally) in the way between a crossing pair
        for a, b in H.edges():
            s = pair(a, b)
            split = splits[s]
            if split.protruding[1] in glue:
                discarded.add(s)

        discarded.add(si)
        discarded.add(sj)

        crossing_output['jun'] = jun
        output['junctions'][frozenset([branch_i[0],
                                       branch_i[-1],
                                       branch_j[0],
                                       branch_j[-1]])] = dict(crossing = crossing_output)

        Sd,crossings.append(jun)
        Sd.junctions.append(jun)

    # Discard
    for a, b in discarded:
        remove_edge_safe(H, a, b)

    # Sd.paths.singletrace_segments(multitraced_segments)
    return paired

def label_crossings(Sd, all_forks, debug_draw=False, step_data={}, output={}):
    fskel = Sd.fskel
    MA = Sd.MA
    H = Sd.H

    # offset_shape = clip.offset(
    #     Sd.shape, fskel.ds * 2
    # )  # Magnificat -> ds is not sufficient

    groups = splits_for_ligature_regions(Sd, H)

    for split_keys in groups:
        #brk()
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

    Ts = [jun for jun in Sd.junctions if (jun.kind=='T' or
                                          (jun.kind=='Y' and jun.split is not None))]
    uf = UnionFind()

    combs = combinations(range(len(Ts)), 2)

    for i, j in combs:
        id_i = Sd.paths.branch_to_segment_id(BID(Ts[i].host_branches[0]))
        id_j = Sd.paths.branch_to_segment_id(BID(Ts[j].host_branches[0]))
        if not (stroke_groups[id_i] & stroke_groups[id_j]):
            continue
        seg_i = Sd.paths.get_branch_segment(Sd, Ts[i].protruding_branch)
        seg_j = Sd.paths.get_branch_segment(Sd, Ts[j].protruding_branch)
        d = geom.distance(seg_i[0].p, seg_j[0].p)
        fork_i, = Ts[i].forks
        fork_j, = Ts[j].forks
        if d > disks[fork_i].r*2 or d > disks[fork_j].r*2:
            continue
        uf.union(i, j)

    groups = []
    split_to_Ts = {}

    for inds in uf.get_sets().values():
        split_keys = set()
        for i in inds:
            jun = Ts[i]
            a, b = jun.split.C
            split_to_Ts[pair(a, b)] = i
            split_keys.add(pair(a, b))
        groups.append(split_keys)

    paired = set()
    for split_keys in groups:

        paired |= label_crossings_for_splits(Sd, split_keys, force_multitrace=True, output=output)

    def is_still_valid(jun):
        if jun.kind != 'T':
            return True
        key = pair(*jun.C)
        return key not in paired

    # Remove paired T_junctions
    # Sd.junctions = [jun for jun in Sd.junctions if is_still_valid(jun)]
    # jun_forks = list(Sd.junction_map.keys())
    # for fork in jun_forks:
    #     Sd.junction_map[fork] = [jun for jun in Sd.junction_map[fork] if is_still_valid(jun)]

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


def sort_forks_by_depth(Sd, forks):
    MA = Sd.MA
    return sort_nodes_deepest_first(MA, forks)


def get_locally_convex_concavities(Sd, split):
    hpair = split.hermite_pair_side
    alpha = fs.hermite_association(Sd, *hpair[0], *hpair[1])
    if alpha > 0.4:
        return set(split.C)
    return set()

    db = fs.branch_protruding_direction(Sd, split.protruding, split.C)
    convex = set()
    for i in range(2):
        d = hpair[i][1] #_perp[i][1]
        th = abs(geom.angle_between(d, db)) #hpair[i][1]))
        if th > geom.radians(90 - 30): #cfg.locally_convex_thresh):
            convex.add(split.C[i])
    return convex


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
        for branch in split.branches:
            if branch[0] in fork_rec:
                split_keys[branch[0]].append(pair(a, b))

    for f in forks:
        if split_keys[f]:
            # if f==607:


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
        score = np.min(branch_saliencies[f]) #*cfg.branch_saliency_weight


        if split_scores[f]:
            score *= np.max([s for s in split_scores[f]])
            score += 100000
        else:
            if concavities[f]:
                score *= np.max([fs.concavity_significance(Sd, c, f, disks[f].center) for c in concavities[f]])
                score += 1000
                #score += np.max([features[c].saliency for c in concavities[f]]) # concavity_significances[f])
                #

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


def segment_to_poly(seg):
    return np.array([p.p for p in seg]).T


def sort_ccw(pts):
    cenp = np.mean(pts, axis=0)

    theta = np.zeros(len(pts))
    theta = [np.arctan2(*((p - cenp)[::-1])) + np.pi for p in pts]
    I = np.argsort(theta)
    return [pts[i] for i in I]


def disqualify_hierarchy(Sd, forks, seg, branches, output={}):
    Sd.paths.disqualify(Sd, seg, branches, keep=[seg[0].n])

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

def flatten_shape(S):
    I = [0]
    i = 0
    for P in S:
        i += P.shape[1]
        I.append(i)
    return np.hstack(S), I

def unflatten_shape(P, I):
    S = []
    for a, b in zip(I, I[1:]):
        S.append(P[:,a:b])
    return S

def to_cv(pts):
    return pts.T.reshape((1,-1,2)).astype('float32') # Need float32 to get Cv to work

def from_cv(pts):
    return np.squeeze(pts).T

def shape_context_distance(S1, S2,
                           angular_bins=12,
                           radial_bins=5,
                           outer_radius=2.,
                           inner_radius=0.2,
                           rot_invariant=False):

    #S2 = geom.affine_mul(geom.rect_in_rect_transform(geom.bounding_box(S2),
    #                                                 geom.make_rect(0, 0, 512, 512)), S2)
    #A = pre_align_transform(S1, S2) # The choice of initial transformation seems to be particularly important
    #S1 = geom.affine_mul(A, S1)
    S1 = [geom.uniform_sample(P, 3) for P in S1]
    S2 = [geom.uniform_sample(P, 3) for P in S2]
    P1, I1 = flatten_shape(S1)
    P2, I2 = flatten_shape(S2)

    sc = cv2.createShapeContextDistanceExtractor()
    sc.setRotationInvariant(rot_invariant)
    sc.setAngularBins(angular_bins)
    sc.setRadialBins(radial_bins)
    sc.setInnerRadius(inner_radius)
    sc.setOuterRadius(outer_radius)
    cost = cv2.createChiHistogramCostExtractor()
    sc.setCostExtractor(cost)
    sc.setImageAppearanceWeight(0.)
    sc.setBendingEnergyWeight(0.)
    sc.setIterations(1)
    #print(sc.getBendingEnergyWeight())
    #sc.setStdDev(std_dev) # For the above
    #transformer = cv2.createThinPlateSplineShapeTransformer() #
    #transformer = cv2.createAffineTransformer(False) # # createAffineTransformer(False) #cfg.shape_context_full_affine) # Full affine or not
    #sc.setTransformAlgorithm(transformer)
    dist = sc.computeDistance(to_cv(P1), to_cv(P2))
    #pdb.set_trace()
    #if get_transformed:
    #    res, P1t = sc.getTransformAlgorithm().applyTransformation(to_cv(P1))
    #    S1t = unflatten_shape(from_cv(P1t), I1)
    #    return dist, S1t, S2
    return dist

def compute_shape_score(rast, im, segments_list, normals_list, C):
    ''' This is based on the conventional chamfer distance, but oriented chamfer distance should be better,
    and possibly avoid the need for considering a good continuation score.
    '''
    edgemap = imaging.edges(im)
    dist, Id = imaging.distance_transform(edgemap)
    dx, dy = imaging.normalized_gradients(~im)

    S = imaging.find_contours(im)
    #brk()
    if False: #cfg.use_oriented_chamfer:
        dx, dy = imaging.normalized_gradients(~im)
        d = imaging.oriented_chamfer_distance(dist, Id, dx, dy, template, dxt, dyt, 0.5, cfg.distance_falloff)
        d0 = imaging.oriented_chamfer_distance(dist, template, dxt, dyt, template, dxt, dyt, 0.5, cfg.distance_falloff)

        p = np.exp(-d*2) #/np.exp(-d0) # 1 - d / d0 # / d # np.exp(-d) / np.exp(-d0)
        if np.isnan(p):
            #raise ValueError
            p = 10.
            imaging.oriented_chamfer_distance(dist, Id, dx, dy, template, dxt, dyt, 0.5, cfg.distance_falloff)

    else:
        # This one seems to work well with falloff = 100 (using quadratic chamfer)
        # Good tests are: Ultra Regular R, letter-B, k-example
        p = 1.
        radii = [rast.Sd.features[c].r for c in C]
        radii = np.array(radii)/np.sum(radii)
        #brk()
        for segments, normals, c, r in zip(segments_list, normals_list, C, radii):
            # template = [geom.affine_mul(rast.mat, seg) for seg in segments]
            # d = shape_context_distance(S, template)

            template, dxt, dyt = template_coords_and_gradients(rast, segments, normals)

            #pi = imaging.exp_chamfer_score_2(dist, template, (max(1, rast.Sd.features[c].r*rast.scale))) #cfg.distance_falloff)
            #pi = imaging.exp_chamfer_score_2(dist, template, 2 + rast.Sd.features[c].r*rast.scale) #cfg.distance_falloff)
            #pi = imaging.exp_chamfer_score_2(dist, template, (max(7, rast.Sd.features[c].r*rast.scale))) #cfg.distance_falloff)
            #pi = imaging.exp_chamfer_score_2(dist, template, cfg.distance_falloff)

            # Multi-Scale Categorical Object Recognition Using Contour Fragments
            d = imaging.oriented_chamfer_distance(dist, Id, dx, dy, template, dxt, dyt, 0.5, 30) #1 + rast.Sd.features[c].r*rast.scale)
            pi = 1-(d)*(1-r) #(1-d)* np.exp(-d*(1. - r))
            #brk()
            if np.isnan(pi):
                pi = 1.

            p *= pi
        p=1
    return p, dist


def compute_cover_and_shape_score(rast, jun, C, paths, mask_image, output):
    Sd = rast.Sd
    im1 = jun.rasterize_pre(rast)
    im2, paths = jun.rasterize(rast, paths)
    score_cover = rast.score(im1, im2, imaging.recall) #fbeta_score(1.)) # )
    #

    #outline, normals =  jun.concavity_outline_segments(rast, C, mask_image)
    outline = []
    normals = []
    for c in C:
        o, n =  jun.concavity_outline_segments(rast, [c], mask_image)
        outline.append(o)
        normals.append(n)
    if np.max(im2) > 0:

        score_shape, chamfer_im = compute_shape_score(rast, im2, outline, normals, C)
    else:
        score_shape = 0.
        chamfer_im = np.zeros_like(im2)
    output['chamfer_im'] = chamfer_im
    output['imc'] = np.array(rast.create_image()[0])
    # areas = jun.concavity_areas(rast, C)
    # imc = rast.create_image()
    # for A in areas:
    #     rast.draw_shape(imc, [A])
    # imc = np.array(imc[0])*np.array(Sd.complement_image[0])
    # score_shape = np.exp(-10*rast.score(imc, im2, imaging.recall)) #fbeta_score(1.)) # )
    # #score_shape = 1 - rast.score(imc, im2, imaging.recall) #fbeta_score(1.)) # )
    # output['imc'] = imc
    # outline = []
    #
    output['im1'] = im1
    output['im2'] = im2
    output['concave_outline'] = sum(outline, [])
    output['paths'] = paths
    return score_cover, score_shape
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


def curvature(dP, ddP):
    dx = dP[0,:]
    dy = dP[1,:]
    ddx = ddP[0,:]
    ddy = ddP[1,:]

    return (dx * ddy - dy * ddx) / (np.power(dx**2 + dy**2, 3./2))

_store = {}

from scipy.stats import multivariate_normal


def debug_draw_radii(Sd, P, R):
    plt.clf()
    plut.figure(3, 3)
    Sd.fskel.draw_shape_and_skeleton()
    for p, r in zip(P.T, R):
        plut.stroke_circle(p, r, 'c', linewidth=0.5, alpha=0.5)
    plut.stroke_poly(P, 'r', closed=False)
    plut.show()


from numpy.linalg import inv

split_score = spl.split_score #spl.split_good_continuation


def debug_concavity_histogram(Sd, fork, forkC, split_keys, l=0, set_point=False,
                               lambda_t=2., iso=0.25, ref=1., jval=1.25, sigmah=0.0, lmult=1, use_mean=False):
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

    C = set(forkC)
    #for a, b in split_keys:
    #    C.add(a)
    #    C.add(b)

    histogram = [0,0,0]

    sectors = {}
    for sector in range(3):

        #continue
        for c in C:
            res = pie.is_feature_in_sector(c, sector)
            print(res)
            if res:
                h = fs.concavity_significance(Sd, c, fork, fskel.vpos[fork])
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

    plt.title('CT=%.2f CY=%.2f'%(CT,CY), fontsize=5)

    split_saliencies = []
    splits = Sd.splits
    for a, b in split_keys:
        s = spl.split_score(Sd, splits[pair(a,b)])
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

    plut.show()


def concavity_significance_old(Sd, c, fork, center, lmult=1, p=None):
    fskel = Sd.fskel
    features = fskel.features
    #L0 = fskel.disks[fork].r*2 #features[c].r
    A = max(fskel.features[c].contact_length, 0) #**2 #fskel.ds) #
    #A = max(fskel.features[c].r, fskel.ds) #
    r = fskel.features[c].r #1 #np.exp(-fskel.features[c].r / Sd.concavity_radius_max)
    p = fskel.feature_point(c)
    h  = 0
    for i in fskel.features[c].contact_inds:
        p = fskel.points[i]
        b = fskel.feature_bisector(c)
        d = geom.distance(center, p)
        theta = abs(geom.angle_between(geom.normalize(center - p), -b))
        #f = max(0, np.cos(theta))/(A*d)
        f = np.cos(theta)/d # (r*d)
        h += f/r #np.sqrt(r) #/A

    return h/A #/(len(fskel.features[c].contact_inds))


def concavity_histogram(Sd, pie, forkC): #, split_keys):
    forkC = list(forkC)

    fskel = Sd.fskel
    disks = Sd.MA.graph['disks']
    features = Sd.fskel.features

    fork = pie.fork
    forkp = disks[fork].center
    csignificance = [fs.concavity_significance(Sd, c, fork, forkp) for c in forkC]
    best_c = None

    histogram = np.zeros(3)
    significance = np.zeros(3)
    if forkC:
        best_c = forkC[np.argmax(csignificance)]
        C = set(forkC)
        for i in range(3):
            for c in C:
                res = pie.is_feature_in_sector(c, i)
                if res:
                    h = fs.concavity_significance(Sd, c, fork, forkp)
                    significance[i] = max(h, significance[i])

        histogram = significance/np.sum(significance)

    return histogram, significance, best_c #, best_key

def guess_junction_config():
    '''
    Ligature region with more than one split
    All combinations of splits for
    '''

def debug_image(im):
    plt.cla()
    plut.figure(4,4)
    plt.imshow(im, cmap='viridis')
    plut.show(ydown=False)

def detect_other_junction(rast, fork, pie, saliency, c, forkC, split_keys, add_junctionf, output={}):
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

    # Sanity check
    # Make sure we don't modify the original stroke graph
    Sd.paths.lock()

    histogram, significance, c = concavity_histogram(Sd, pie, forkC) #, split_keys)
    # split_keys = [k for k in split_keys if c in k]
    splits = [Sd.splits[k] for k in split_keys]

    # Candidate junctions
    J = []
    for split in splits:
        if jn.T_Junction.is_feasible(Sd, pie, forkC, c, saliency, split):
            J.append(jn.T_Junction(split, c))
    if forkC:
        if jn.Y_Junction_branching.is_feasible(Sd, pie, forkC, c, saliency):
            J.append(jn.Y_Junction_branching(0, c))
            J.append(jn.Y_Junction_branching(1, c))
        if jn.L_Junction.is_feasible(Sd, pie, forkC, c, saliency):
            J.append(jn.L_Junction(c))
    J.append(jn.BluntTip())
    J.append(jn.NullJunction())

    # Create branch raster image for limiting extent of concavity support segments
    mask_image = rast.create_image()
    rast.draw_disks(mask_image, sum(pie.incident_branches, []))
    mask_image = np.array(mask_image[0])
    mask_image = cv2.dilate(mask_image, imaging.kernel(), iterations=1)

    H = np.array(sorted(histogram)[::-1])
    # # Histogram terms
    # CT = 2*(H[1] - H[2])/(np.sum(H) + 1e-5)
    # CY = (H[0] - H[1])/(np.sum(H) + 1e-5)
    # H = np.array(sorted(histogram)[::-1])
    # #H = np.array(sorted(significance)[::-1])
    # Histogram terms
    sigma = 1e-5 #0.1
    # CY = (H[0] - H[1])/np.sqrt(np.sum(H) + sigma)
    # CT = 2*(H[1] - H[2])/np.sqrt(np.sum(H) + sigma)

    # CY = (H[0] - H[1])/(np.sum(H) + sigma)
    # CT = 2*(H[1] - H[2])/(np.sum(H) + sigma)
    # CY = CY + 1 # H[2] #0.1 #1 #0.25 # CB
    # CT = CT + 1 # H[2] #0.1 #1 #0.5 #CB
    #
    # Add ball term (more stable, does not require regularization)
    CY = (H[0] - H[1] + H[2])/(np.sum(H) + sigma)
    CT = (2*(H[1] - H[2]) + H[2])/(np.sum(H) + sigma)

    # HACK (need to sort out concavity assignment for the compound split case)
    for split in splits:
        if spl.is_split_compound(split):
            CT = 0.999
            CY = 1. - CT
            break

    measures = []
    stroke_graphs = []
    outputs = []
    valid_junctions = []
    for jun in J:
        o = {}
        o['kind'] = jun.kind
        paths = jun.apply(Sd, pie, forkC, saliency, splits, output=o)

        if paths is not None:
            C = forkC # Why would this be-> See College Semi condensed R why we need to consider discarded forks
            pcover, pshape = compute_cover_and_shape_score(rast, jun, C, paths, mask_image=mask_image, output=o)
            pshape = 1.
            psmoothness = jun.smoothness()
            pwidth = 1 #jun.width_disparity(Sd, pie)
            psplit = jun.split_score(Sd, pie, forkC) #histogram)
            pLnull = 1 #jun.L_null_term(Sd, pie, c)
            measures.append({'kind':jun.kind,
                  'cover':pcover,
                  'shape':pshape,
                  'CT':CT,
                  'CY':CY,
                  'alpha':psmoothness,
                  'radius':pwidth,
                  'split_gc':psplit,
                  'pLnull':pLnull})

            # In case of ablation
            for k in measures[-1].keys():
                if k in cfg.remove_terms:
                    measures[-1][k] = 1.

            stroke_graphs.append(paths)
            outputs.append(o)
            valid_junctions.append(jun)
        # else:
        #     measures.append({'kind':jun.kind,
        #           'cover':-1,
        #           'shape':-1,
        #           'CT':-1,
        #           'CY':-1,
        #           'alpha':-1,
        #           'radius':-1,
        #           'split_gc':-1})

    # priors = [ 0.95, # null
    #        1.,  # blunt
    #        1., # Y
    #        1.2, # L,
    #        1.1 # T
    # ]

    # priors = [ 0.95, # null
    #        1.,  # blunts
    #        1., # Y
    #        1.0, # L,
    #        1.2, #35 # T
    # ]

    # sums = np.sum([m['shape'] for m in measures])
    # for m in measures:
    #     m['shape']/=sums
    if len(measures)==1:
        best, P = 0, [1.]
    else:
        best, P, Pall, Kinds = jc.classify_junction(measures, cfg.junction_priors)
    cell_size = (2.3, 2.6)

    def debug_scores(fname=''):
        rast.draw_errors = True

        plt.clf()
        mfig = plut.MultiFigure()
        mfig.begin(size=cell_size, max_cols=3)
        plt.suptitle('fork=%d'%fork)
        for i, p in enumerate(P):
        #for i, (f, e) in enumerate(zip(funcs, E)):
            o = outputs[i]
            jun = valid_junctions[i]
            if stroke_graphs[i] is None:
                continue
            mfig.add_subplot()
            rast.draw_bitmap_sim(o['im1'], o['im2'], o['concave_outline'], o['paths'], o['imc'])
            if i == best:
                ss = " V"
            else:
                ss = " "
            # score = fbeta(res[0].shape, res[0].cover)
            if not fname:
                plt.title(
                        str(i)
                        +
                        ' '
                        +
                        jun.kind
                        + ss
                        #+ ": $%.2f * %.2f * %.2f=%.2f$"
                        + ": $%.2f$"%p
                        , fontsize=4.5
                    )
            else:
                plt.title('$p_i=%.2f$'%(p), fontsize=4.5)

            texts = [r'$\Lambda_{\mathbb{I}}=%.2f$' % (np.log(measures[i]['cover']))]
            if jun.kind=='T':
                Cc = np.log(CT)
            else:
                Cc = np.log(CY)
            if jun.kind != 'blunt' and jun.kind != 'null':
                texts += [
                    r'$\Lambda_{\psi}=%.2f$' % (np.log(measures[i]['alpha'])),
                    r'$\Lambda_{C}=%.2f$' % (Cc)
                ]
            if jun.kind == 'T':
                texts += [
                    r'$\Lambda_{\eta}=%.2f$' % (np.log(measures[i]['split_gc'])),
                ]
            textstr = '\n'.join(texts)

            props = dict(boxstyle='square', facecolor='w', linewidth=0.25, alpha=0.5)
            plt.text(0.6, 0.6, textstr, transform=plt.gca().transAxes, fontsize=5,
                        verticalalignment='top', bbox=props)
            plut.setup(ydown=True, axis_limits=geom.scale_rect(rast.box, 1.))
        #plt.tight_layout()
        mfig.end(fname)

    def dbg(v=True):
        rast.debug_draw = v

    debug_histogram = lambda use_mean=False, lmult=1.: debug_concavity_histogram(Sd, fork, forkC, split_keys, lmult=lmult, use_mean=use_mean)

    if cfg.stop_at_junctions or fork in cfg.break_forks:#495]: #1503, 1203, 2038, 85, 393, 1739]: #1344, 1710]:
        debug_scores()
        brk()
        # debug_concavity_intersection(Sd, fork, forkC, split_keys, l=0)


    if cfg.create_training_data:
        debug_scores()

        glyph_key = Sd.glyph_data['id'] + '_' + Sd.glyph_data['char']
        db = utils.load_json('train_all.json')

        print('Select best')

        if glyph_key in db:
            glyph = db[glyph_key]
        else:
            glyph = {}

        if str(fork) in glyph:
            entry = glyph[str(fork)]
            entry['junctions'] = J
            print('fork %d exists, just saving scores')
            db[glyph_key] = glyph
            best = entry['best']
            utils.save_json(db, 'train_all.json')
        else:
            best = int(input())
            jun = valid_junctions[best]
            entry = {'junctions': J,
                     'best': best}
            glyph[str(fork)] = entry

            pprint(J[best])
            print("Confirm %d: %s, 'n' aborts 'q' quits"%(best, J['kind']))
            q = input()
            if q == 'q':
                sys.exit()
            if q != 'n':
                db[glyph_key] = glyph
                utils.save_json(db, 'train_all.json')

    output['other'] = outputs
    jun = valid_junctions[best]
    if stroke_graphs[best] is None:
        pdb.set_trace()
        #pass
    else:
        Sd.paths = stroke_graphs[best]
    if type(Sd.save_steps) == list:
        Sd.save_steps.append(stroke_graphs[best])

    # Now we can...
    Sd.paths.unlock()

    if jun.kind == "elbow":
        Sd.elbows[fork] = jun
        pass  # elbow_and_Y_C.add(c)
    elif jun.kind == "blunt":
        Sd.blunt[fork] = jun
    elif jun.kind == "null":
        Sd.null[fork] = jun

    Sd.junctions.append(jun)
    Sd.junction_map[fork].append(jun)
    return jun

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
            segments = [Sd.paths.get_branch_segment(Sd, branch) for branch in other_branches]
            Sd.paths.connect_segments(segments[0], segments[1])
            sid = Sd.paths.branch_to_segment_id(BID(branch))
            Sd.paths.disqualify_hierarchy(segments[0], set([sid]))
            # Add NULL?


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

    use_ligature_discard = False # Heavy Heap R
    if use_ligature_discard:
        discard_C = set()
        Cs = set()
        branch_disks = set()
        for jun in Sd.junctions:
            if jun.kind == "crossing":
                branch_disks |= set(sum(jun.crossing_path + jun.branches, []))
                Cs |= set(jun.C)

        for c in Cs:
            lig = fskel.ligature_vertices[c]
            if not lig - branch_disks:
                discard_C.add(c)

        for n in discard_C:
            remove_node_safe(H, n)
    else:
        # Consider any concavity shared by two crossing splits and separating the same fork as locally convex
        X = nx.Graph()
        locally_convex = set()

        crossing_fork_count = defaultdict(lambda: 0)
        for jun in Sd.junctions:
            if jun.kind == "crossing":
                si, sj = jun.data["splits"]

                X.add_edge(*si)
                X.add_edge(*sj)
                connection_forks |= set(jun.glue_nodes)

                for f in jun.forks:
                    crossing_fork_count[f] += 1
        for n in X.nodes():
            if X.degree(n) >= 2:
                locally_convex.add(n)

        for n in locally_convex:
            remove_node_safe(H, n)

        # Do not process any fork that has more than 1 crossing
        for f, count in crossing_fork_count.items():
            if count > 1:
                parsed_forks.add(f)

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
            segments = [Sd.paths.get_branch_segment(Sd, branch) for branch in other_branches]
            Sd.paths.connect_segments(segments[0], segments[1])
            sid = Sd.paths.branch_to_segment_id(BID(branch))
            Sd.paths.disqualify_hierarchy(segments[0], set([sid]))

            # res, jun, o, _ = jn.null_junction(Sd, fork, pie, saliency, None, Sd.fork_concavities(fork), None)
            # other_junction_paths(Sd, jun, o['segments'])

            # #other_junction_paths(Sd, 0, jun, segs, '')
            # add_junction(fork, jun)
            # Sd.null[fork] = jun

    # Stroke rasterisztion helper
    # TODO build window around hierarchy?
    rast = DiskRasterizer(Sd)

    # Sd.complement_image = rast.create_image(255)
    # rast.draw_shape(Sd.complement_image, Sd.shape, 0)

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

        #     a, b = keys[np.argmax(split_saliencies)]
        #     split = splits[pair(a, b)]
        # else:
        #     split = None

        if forkC:
            c = forkC[np.argmax(significances)]
        else:
            c = None

        # histogram = concavity_histogram(Sd, pie, forkC, significances)

        #a, b = keys[np.argmax(split_saliencies)]c
        #with perf_timer('Testing junctions:') as tt:
        output['junctions'][fork] = {}
        # [pair(a,b)]
        jun = detect_other_junction(
                rast, fork, pie, branch_saliencies, c, forkC, keys, add_junction, output=output['junctions'][fork]
                )

        discard_C = set()
        # if fork==1260:

        if use_ligature_discard:
            branch_disks = jun.get_junction_disks(Sd) #set(sum(pie.incident_branches, []))
            for c in forkC:
                lig = fskel.ligature_vertices[c]
                if not lig - branch_disks:
                    discard_C.add(c)
        else:
            if jun.kind == "T":
                Sd.branch_key_to_T[fs.branch_key(jun.branch)] = jun
                # Remove any split that is assigned to this fork
                a, b = jun.C
                #Sd.visited_concavities.add(a)
                #Sd.visited_concavities.add(b)
                # Kegger M for examples where this useful, with respct to just ignoring split concavities
                # (Nested elbow)
                #brk()
                discard_C |= get_locally_convex_concavities(Sd, splits[pair(a, b)])
                #brk()
                for key in keys:
                    remove_edge_safe(H, *key)

                # Why...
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

        #brk()
        parsed_forks.add(fork)
        #parsed_forks = parsed_forks | Sd.paths.disqualified_nodes

    Sd.paths.discard_glue_paths(Sd)
    return set()


def branch_midpoint(branch, vpos):
    P = branch_contour(branch, vpos)
    return geom.chord_interpolation(P)(0.5)


def branch_point(branch, vpos, t):
    P = branch_contour(branch, vpos)
    return geom.chord_interpolation(P)(t)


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
        # Branches associated with compound splits
        self.compound_branches = set()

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

        #brk()
        if len(incident) != 3:
            #pdb.set_trace()
            print("Houston, we have a problem: compound split results in only two incident branches")
            return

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
        protruding_seg = Sd.paths.get_branch_segment(Sd, protruding)
        protruding_seg[0].p = (pa + pb) / 2
        protruding_seg[0].r = geom.distance(pa, pb) / 2
        #_, tip = get_tips(Sd, split.branches)
        ids = set()
        for branch in split.branches:
            ids |= Sd.paths.get_segment_id_hierarchy(Sd, Sd.paths.get_branch_segment(Sd, branch))

        tip, r = jn.get_tip_and_radius(Sd, protruding_seg[0].p, ids)

        protruding_seg[-1].p = tip
        protruding_seg[-1].r = geom.distance(pa, pb) / 2 #r
        protruding_seg = jn.straighten_segment(protruding_seg)
        Sd.paths.set_segment(protruding_seg)

        # Disqualify
        Sd.paths.disqualify(Sd, protruding_seg, disqualified_branches, keep=[split.protruding[0]])

        # Store branches associated with split
        for branch in split.branches:
            self.compound_branches.add(fs.branch_key(branch))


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


class StrokeDecomposition(fs.HasMA):
    """Performs junction analyisis and stroke grouping.
    Splits are computed here also
    """

    def __init__(self, fskel, save_steps=None):
        glob["Sd"] = self  # <- debug

        self.glyph_data = fskel.glyph_data

        self.fskel = fskel

        self.paths = sg.StrokeGraph(self, self.branches)

        concavity_radii = [f.r for f in fskel.features if f.sign < 0.0]
        if not concavity_radii:
            concavity_radii = [0.]

        self.concavity_radius_median = np.median(concavity_radii)
        self.concavity_radius_std = max(10.0, np.std(concavity_radii))
        self.concavity_radius_max = np.max(concavity_radii)

        self.max_radius = fskel.max_radius
        self.mean_radius = fskel.mean_radius
        self.std_radius = fskel.std_radius

        self.rect = geom.bounding_box(self.shape, padding=100)

        self.junctions = []
        self.junction_map = defaultdict(list)

        self.collapsed = Collapsed(self)
        self.visited_concavities = set()

        self.save_steps = save_steps
        if type(self.save_steps) == list:
            self.save_steps.append(self.paths)

    def saving(self):
        self.fskel.planar_map = None

    def loading(self):
        self.compute_branch_planar_map()

    @property
    def branches(self):
        return self.fskel.branches

    @property
    def ds(self):
        return self.fskel.ds

    @property
    def MA(self):
        return self.fskel.MA

    @property
    def features(self):
        return self.fskel.features

    @property
    def forks(self):
        return [n for n in self.MA if self.MA.degree(n) > 2]

    @property
    def shape(self):
        return self.fskel.shape

    def radius_zscore(self, r):
        return (r - self.concavity_radius_median) / self.concavity_radius_std

    @property
    def shape(self):
        return self.fskel.shape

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
        return self.fskel.branch_length(branch)

    def branch_path(self, ba, bb):
        ''' Finds a path in MA between branch ba and branch bb'''
        return self.fskel.branch_path(ba, bb)

    def is_branch_protruding_from_crossing(self, branch):
        return fs.branch_key(branch) in self.crossing_branches

    def is_branch_crossing(self, branch):
        if fs.branch_key(branch) in self.crossing_connected_branch_keys:
            return True
        if not set(branch) - self.crossing_glue:
            return True
        return False

    def junction_types_for_fork(self, f):
        """ Return junction types for a given fork"""
        if not f in self.junction_map:
            return set()
        return set([jun.kind for jun in self.junction_map[f]])

    def find_tip_T_junction(self, branch):
        '''Search for a T-junction that has a protruding branch emanating in the
        opposite direction of the specified branch
        '''
        if branch[-1] in self.junction_map:
            for jun in self.junction_map[branch[-1]]:
                if jn.is_t_type(jun) and fs.branch_key(branch[::-1]) == fs.branch_key(
                    jun.protruding_branch
                ):
                    return jun
        return None

    def compute_splits(self, split_graph_callback=None):
        # Build split graph (vertices are concavities)
        all_forks = [n for n in self.MA.nodes() if self.MA.degree(n) > 2]
        H = spl.create_split_and_concavity_graph(
            self, all_forks,
            callback=split_graph_callback)
        self.H = H
        # note actual splits are indexed by concavity pairs
        self.splits = H.graph["splits"]

    def compute_branch_planar_map(self):
        branches_without_compound = [branch for branch in self.branches if not BID(branch) in self.collapsed.split_extra]
        self.fskel.compute_branch_planar_map(branches_without_compound)

    def init_junction_labelling(self, output={}):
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

        self.crossing_connected_branch_keys = set()
        self.connections = {}

        features = self.fskel.features
        Cradii = np.array([f.r for f in features if f.sign < 0])
        max_concavity_radius = 1000.0
        if len(Cradii):
            max_concavity_radius = np.max(Cradii)
        if len(self.H.edges()):
            max_split_length = np.max([spl.split_length(self, a, b) for a, b in self.H.edges()])
            av_split_length = np.mean([spl.split_length(self, a, b) for a, b in self.H.edges()])
        else:
            max_split_length = self.fskel.max_radius * 2
            av_split_length = self.fskel.mean_radius * 2  # 1.
        self.max_concavity_radius = max_concavity_radius
        self.max_split_length = max_split_length
        self.av_split_length = av_split_length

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
        self.init_junction_labelling(output)

        H = self.H
        # split length and concavity radius stats
        features = self.fskel.features
        # Cradii = np.array([f.r for f in features if f.sign < 0])
        # max_concavity_radius = 1000.0
        # if len(Cradii):
        #     max_concavity_radius = np.max(Cradii)
        # if len(H.edges()):
        #     max_split_length = np.max([spl.split_length(self, a, b) for a, b in H.edges()])
        #     av_split_length = np.mean([spl.split_length(self, a, b) for a, b in H.edges()])
        # else:
        #     max_split_length = self.fskel.max_radius * 2
        #     av_split_length = self.fskel.mean_radius * 2  # 1.
        # self.max_concavity_radius = max_concavity_radius
        # self.max_split_length = max_split_length
        # self.av_split_length = av_split_length

        if 'steps' in step_data:
            step_data['steps'].append(copy.deepcopy(self))

        # output['junctions'] = {}
        # self.junctions = []
        # self.crossings = []
        # self.blunt = {}
        # self.elbows = {}
        # self.junction_map = defaultdict(list)
        # self.morphological_tips = set()
        # self.null = {}
        # self.crossing_branches = set()
        # self.crossing_glue = set()
        # self.crossing_branches = set()

        # Adjust compound splits
        self.collapsed.collapse_compound_splits()
        if 'steps' in step_data:
            step_data['steps'].append(copy.deepcopy(self))


        # Recompute feature skeleton planar map
        self.compute_branch_planar_map()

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

        if cfg.join_elbows:
            self.join_elbows()
        # Remove groups that are remaining from crossing paths
        # self.grouper.remove_superfluous_groups(self.crossing_glue)

    def join_elbows(self):
        for jun in self.junctions:
            if jun.kind == 'elbow':
                if len(jun.segment_ids) == 2: # If len is not 2 this is a loop
                    s1, s2 = jun.segment_ids
                    self.paths.connect(s1, s2)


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

    def draw_elbows(self):
        for fork, elbow in self.elbows.items():
            draw_elbow(self, elbow)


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





def draw_branch(Sd, branch, color, linewidth=1.0, linestyle="-", alpha=1.0):
    vpos = Sd.MA.graph["vpos"]
    P = branch_contour(branch, vpos)
    plut.stroke_poly(
        P, color, linewidth=linewidth, linestyle=linestyle, closed=False, alpha=alpha
    )





def draw_blunt_tip(Sd, blunt, r=10):
    if not cfg.draw_features:
        return
    disks = Sd.MA.graph["disks"]
    fork = blunt.forks[0]
    w = r * 2  # disks[fork].r * np.sqrt(2) * 0.5
    plut.fill_centered_rect(
        disks[fork].center, [w, w], colors.blunt, alpha=1.0, zorder=1000
    )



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



def draw_null_junction(Sd, jun, r=15):
    if not cfg.draw_features:
        return
    disks = Sd.MA.graph["disks"]
    fork = jun.forks[0]
    w = r * 2  # disks[fork].r * np.sqrt(2) * 0.5
    plut.fill_centered_rect(disks[fork].center, [w, w], "k")  # , alpha=0.5)
    # draw_branch(Sd, jun.branch, 'y', linewidth=1.)





def plot_edges(fskel, E, clr="r", linewidth=0.5):
    if type(fskel) == StrokeDecomposition:
        fskel = fskel.fskel

    for a, b in E:
        plut.draw_line(
            fskel.feature_point(a), fskel.feature_point(b), clr, linewidth=linewidth
        )
        # plut.fill_circle(fskel.feature_point(a), 10, clr)
        # plut.fill_circle(fskel.feature_point(b), 10, clr)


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





def debug_outline_edges(fskel, E):
    plt.clf()
    plt.figure(figsize=(6, 6))
    fskel.draw_shape_and_skeleton()
    points = fskel.MA.graph["points"]
    for a, b in E:
        plut.draw_line(points[a], points[b], "r")
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))





def debug_cuts(fskel, cuts):
    points = fskel.MA.graph["points"]
    plt.clf()
    plt.figure(figsize=(6, 6))
    fskel.draw_shape_and_skeleton()
    for a, b in cuts:
        plut.draw_line(points[a], points[b], "r")
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))





def debug_segment(Sd, pa, pb):
    plt.clf()
    plt.figure(figsize=(3, 3))
    Sd.fskel.draw_shape_and_skeleton()
    plut.draw_line(pa, pb, "r")
    plut.show(axis_limits=geom.bounding_box(Sd.fskel.shape, 100))





def debug_segments(Sd, segs):
    plt.clf()
    plt.figure(figsize=(3, 3))
    Sd.fskel.draw_shape_and_skeleton()
    for pa, pb in segs:
        plut.draw_line(pa, pb, "r")
    plut.show(axis_limits=geom.bounding_box(Sd.fskel.shape, 100))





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

    bar.draw(shrink=shrink, extend=extend)
    plut.show(axis_limits=geom.bounding_box(fskel.shape, 100))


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


def figure_edges(fskel, edges, filename="edges.pdf"):
    plt.clf()
    plut.figure(6, 6)
    fskel.draw_shape_and_skeleton(False)
    plot_edges(fskel, edges)
    plut.setup()
    plt.savefig(filename)
    plt.show()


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
