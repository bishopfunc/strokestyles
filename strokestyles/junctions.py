#!/usr/bin/env python3
from importlib import reload
from pprint import pprint
import copy
from collections import namedtuple
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import cv2

from autograff.debug_utils import brk
from autograff.graph import (
    remove_node_safe,
    traverse_directed_nodes,
    connected_component_subgraphs,
)
import autograff.geom as geom
import autograff.plut as plut
from autograff.geom.tangent_cover import tangent_cover
import autograff.imaging as imaging
import autograff.geom.euler_spiral as es

import csfs.casa as casa

import strokestyles.feature_skeleton as fs
import strokestyles.splits as spl

import strokestyles.config as config
cfg = config.cfg

cfg.use_stroke_masks = False

def debug_print(s):
    if cfg.verbose:
        print(s)

BID = fs.BID

class Junction:
    def __init__(self, kind): #**kwargs):
        self.kind = kind
        self.forks = set()
        self.C = set()
        self.data = {}
        self.status = 'ok'
        self.segment_ids = []
        self.disqualified_ids = []

        self.alphas = [] # Good continuation values for topological junctions

    @staticmethod
    def is_feasible(self, **args):
        return True

    def rasterize_pre(self, rast, output={}):
        # Get paths for segments
        imdraw = rast.create_image()
        paths = rast.Sd.paths
        stroke_paths = paths.get_paths_for_segments(self.segment_ids)
        for path in stroke_paths:
            rast.draw_path_segment(imdraw, path, output)
        # Draw disqualified segments
        for sid in self.disqualified_ids:
            rast.draw_path_segment(imdraw, paths.get_segment(sid), output)
        return np.array(imdraw[0])

    def rasterize(self, rast, paths, output={}):
        # Get paths for segments
        imdraw = rast.create_image()
        stroke_paths = paths.get_paths_for_segments(self.segments)
        for path in stroke_paths:
            rast.draw_path_segment(imdraw, path, output)
        return np.array(imdraw[0])

    def concavity_outline_segments(self, Sd, C):
        points = Sd.fskel.flat_shape.flat
        disks  = Sd.MA.graph['disks']
        segments = []
        normals = []
        def add_segment(inds):
            if not inds:
                return
            P = points[:,inds]
            N = fskel.normals[:,inds]
            I = range(len(inds)) #rast.get_subsegment_indices_in_area(mask_image, P.T)
            if not I:
                return
            P2 = [P[:,i] for i in I]
            N2 = [N[:,i] for i in I]
            if P2:
                segments.append(np.array(P2).T)
                normals.append(np.array(N2).T)

        fskel = Sd.fskel
        features = fskel.features

        visited = set()

        # Always consider also concavities if present
        for c in C:
            if not (c, 'support_left') in visited:
                add_segment(features[c].support_inds[0])
            if not (c, 'support_right') in visited:
                add_segment(features[c].support_inds[1])
            if not (c, 'contact') in visited:
                add_segment(features[c].contact_inds)

        return segments, normals

    def smoothness(self):
        if self.alpha:
            return np.mean(self.alpha)
        return 0

    def width_disparity(self):
        return 0.

    def split_score(self):
        return 0

    def apply(self, Sd, pie, C, branch_saliency, output={}):
        pass

class NullJunction(Junction):
    def __init__(self):
        super().__init__(self, 'null')

    def apply(self, Sd, pie, C, branch_saliency, output={}):
        fork = pie.fork

        I = np.argsort(branch_saliency)
        branches = [pie.incident_branches[i] for i in I]
        other_branches = branches[1:]  # [branches[i] for i in I[1:]]

        paths = Sd.paths.copy()
        segments = [paths.get_branch_segment(Sd, branch) for branch in branches]

        self.disqualified_ids = paths.get_segment_id_hierarchy(Sd, segments[0])

        self.segment_ids = paths.connect_segments(segments[1], segments[2])
        paths.disqualify_hierarchy(segments[0], self.disqualified_ids)

        return paths

class BluntTip(Junction):
    def __init__(self):
        super().__init__(self, 'blunt')

    def apply(self, Sd, pie, C, branch_saliency, output={}):
        fork = pie.fork
        disks = Sd.disks

        I = np.argsort(branch_saliency)[::-1]
        branches = [pie.incident_branches[i] for i in I]
        branch = branches[0]
        disqualified_branches = branches[1:]  # [branches[i] for i in I[1:]]

        paths = Sd.paths.copy()

        segments = [paths.get_branch_segment(Sd, branch) for branch in branches]
        self.disqualified_ids += paths.get_segment_id_hierarchy(Sd, segments[1])
        self.disqualified_ids += paths.get_segment_id_hierarchy(Sd, segments[2])

        tip, r = get_tip_and_radius(Sd, disks[fork].center, self.disqualified_ids, output)
        seg = segments[0]
        seg[0].r = min(r, disks[fork].r) # avoids creating "huge" circles
        seg[0].p = tip

        self.segment_ids = [paths.set_segment(seg)]
        paths.disqualify_hierarchy(seg, self.disqualified_ids)

        return paths

def saliency_below_lower_bound(saliency):
    # Lower saliency bound (except for root) (disabled)
    for sal in saliency:
        if sal < cfg.lower_branch_saliency_bound:
            return True
    return False

class L_Junction(Junction):
    def __init__(self, c):
        super().__init__(self, 'elbow')
        self.c = c

    @staticmethod
    def is_feasible(self, Sd, pie, C, c, branch_saliency):
        root = pie.get_feature_opposite_branch(c)
        if root is None:
            self.set_status('no root')
            return False

        # Root alignment
        if not is_root_aligned(Sd, root, C, c):
            self.set_status('not aligned')
            return False

        # Lower saliency bound
        if saliency_below_lower_bound(branch_saliency):
            self.set_status('lower saliency bound')
            return False

        return True

    def apply(self, Sd, pie, C, branch_saliency, output={}):
        fork = pie.fork
        c = self.c
        disks = Sd.disks
        MA = Sd.MA
        cpos = Sd.fskel.feature_point(c)

        branches = pie.incident_branches
        root_branch = pie.get_feature_opposite_branch(c)
        other_branches = [branch for branch in branches if fs.branch_key(branch) != fs.branch_key(root_branch)]
        branches = [other_branches] + [root_branch]

        paths = Sd.paths.copy()

        segments = [paths.get_branch_segment(Sd, branch) for branch in branches]

        tip_node = root_branch[-1]

        ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(
            Sd, segments[0], [c]
        )
        ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(
            Sd, segments[1], [c]
        )

        self.disqualified_ids = paths.get_segment_id_hierarchy(Sd, segments[-1])
        protruding_root = False
        if is_protruding_branch(Sd, root_branch): # An elbow can be "nested" with a T-junction
            r = np.min([disks[n].r for n in root_branch])

            res, ins = True, disks[root_branch[-1]].center
            tips = [disks[root_branch[-1]].center]
            mid_points = [ins, ins]
            protruding_root = True
        else:
            # Otherwise the root is either branching, or not

            if MA.degree(root_branch[-1]) > 1:
                # branching case
                blunt_branches = [
                    br
                    for br in Sd.fork_incident_branches(root_branch[-1])
                    if BID(br) != BID(root_branch)
                ]

                # Loop case, invalid
                if len(blunt_branches) < 2:
                    return invalid_junction('elb_loop')

                # Fit segment to tips
                tips = fit_end_segment(Sd, self.disqualified_ids)
                mid_points = [(cpos + p) / 2 for p in tips]
                if geom.distance(mid_points[1], pl) < geom.distance(mid_points[0], pl):
                    mid_points = mid_points[::-1]
            else:
                # terminal root case, assume two points for next stage
                mid_points = [(cpos + disks[root_branch[-1]].center) / 2] * 2
                tips = [disks[root_branch[-1]].center]

            if len(mid_points) != 2:
                brk()

            # The midpoints are not guaranteed to be ordered alike the tangent origins
            mid = (mid_points[0] + mid_points[1])/2
            if geom.left_of(mid_points[0], cpos, mid) != geom.left_of(pl, cpos, mid):
                mid_points = mid_points[::-1]
            # Find ray intersection
            res, ins = geom.ray_intersection(pl, mid_points[0], pr, mid_points[1])
            r = None

            # if res:
            #     output['hpl'] = (pl, tl)
            #     output['hpr'] = (pr, tr)
            #     output['tips'] = tips
            #     output['mid_points'] = mid_points
            #     output['ins'] = ins

        if not res:
            return None

        if res: # We have an intersection
            segments[0][0].p = ins
            segments[1][0].p = ins

            if True: #not protruding_root:
                # Normal case,
                segments[0][0].r = nonligl[0].r
                segments[1][0].r = nonligr[0].r
            else:
                # TODO: check deprecation
                segments[0][0].r = r
                segments[1][0].r = r

            output['rl'] = nonligl[0].r
            output['rr'] = nonligr[0].r

            # Perform adjustments
            if ligl:
                segments[0][: len(ligl)] = adjust_straight(segments[0][: len(ligl)])
            if ligr:
                segments[1][: len(ligr)] = adjust_straight(segments[1][: len(ligr)])

            self.segment_ids += [paths.set_segment(segments[0])]
            self.segment_ids += [paths.set_segment(segments[1])]

            paths.disqualify_hierarchy(segments[0], self.disqualified_ids)

            # "fake" tangents for good continuation
            output['ttl'] = geom.normalize(ins - pl)
            output['ttr'] = geom.normalize(ins - pr)

            alpha_l = fs.hermite_association(Sd, pl, tl, ins, output['ttl'], geom.distance(pl, ins))
            alpha_r = fs.hermite_association(Sd, pr, tr, ins, output['ttr'], geom.distance(pr, ins))
            self.alphas = [alpha_l, alpha_r]

        return paths


class Y_Junction_branching(Junction):
    def __init__(self, side, c):
        self.side = side
        self.c = c
        super().__init__(self, 'Y')

    @staticmethod
    def is_feasible(self, Sd, pie, C, c, branch_saliency):
        root = pie.get_feature_opposite_branch(c)
        if root is None:
            self.set_status('no root')
            return False

        # Root alignment
        if not is_root_aligned(Sd, root, C, c):
            self.set_status('not aligned')
            return False

        # Lower saliency bound
        if saliency_below_lower_bound(branch_saliency):
            self.set_status('lower saliency bound')
            return False

        # Root must be salient
        if (fs.branch_saliency(Sd, root) < cfg.branch_saliency_thresh):
            self.set_status('root not salient')
            return False
        return True

    def apply(self, Sd, pie, C, branch_saliency, output={}):
        fork = pie.fork
        disks = Sd.disks
        c = self.c

        branches = pie.incident_branches
        root_branch = pie.get_featureq_opposite_branch(c)
        other_branches = [branch for branch in branches if fs.branch_key(branch) != fs.branch_key(root_branch)]
        branches = [other_branches] + [root_branch]

        paths = Sd.paths.copy()

        segments = [paths.get_branch_segment(Sd, branch) for branch in branches]

        tip_node = root_branch[-1]

        ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(
            Sd, segments[0], [c]
        )
        ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(
            Sd, segments[1], [c]
        )

        consider_fork = True
        root_seg = segments[2]
        other_segs = segments[:2]

        side = self.side
        other = int(not side)

        protC = C #[c]
        host_seg, host_root, alpha1, _ = adjust_continuous_segments(Sd,
                                                                  other_segs[side], root_seg, protC, C,
                                                                  consider_forks_l=consider_fork,
                                                                  consider_forks_r=consider_fork,
                                                                  output=output #['host']
        )  # forkC)

        # TODO deprecate me
        protruding_seg, protruding_root, alpha2, _ = adjust_continuous_segments( Sd,
                                                                other_segs[other], root_seg, protC, C,
                                                                concavity_tangents=[], #tangents[i], None],
                                                                consider_forks_r=consider_fork,
                                                                    output=output,
                                                                    shorten_root=True)

        self.segment_ids += [paths.set_segment(host_seg)]
        self.segment_ids += [paths.set_segment(host_root)]

        if ((not Sd.is_branch_crossing(root_branch)) and
                (not Sd.is_branch_protruding_from_crossing(other_branches[side]))):
                paths.connect_segments(*segments[:2])

        paths.multitrace_branch(root_branch)
        self.segment_ids += [paths.set_segment(protruding_seg)]
        self.segment_ids += [paths.set_segment(protruding_root)]
        paths.connect_segments(*segments[2:])
        paths.singletrace_branches(root_branch)
        return paths


class T_Junction(Junction):
    def __init__(self, split):
        super().__init__(self, 'T')
        self.protruding_segments = []
        self.host_segments = []
        self.mask = None
        self.split = split

    @staticmethod
    def is_feasible(self, Sd, pie, C, c, branch_saliency):
        # Lower saliency bound
        if saliency_below_lower_bound(branch_saliency):
            self.set_status('lower saliency bound')
            return False

        return True

    def rasterize(self, rast, paths, output={}):
        ''' Cutom rasterization for T-junction since we mask the protruding path'''
        # Get paths for segments
        imdraw = rast.create_image()
        protruding_paths  = paths.get_paths_for_segments(self.protruding_segments)
        for path in protruding_paths:
            rast.draw_path_segment(imdraw, path, output)
        # mask the protruding path (mask is created in parse)
        rast.draw_polygon(imdraw, self.mask, color=0)
        # host paths
        host_paths  = paths.get_paths_for_segments(self.host_segments)
        for path in host_paths:
            rast.draw_path_segment(imdraw, path, output)
        return np.array(imdraw[0])

    def apply(self, Sd, pie, C, branch_saliency, output={}):
        fork = pie.fork
        split = self.split
        a, b = split.C

        protruding_branch = split.branches[0]
        branches = pie.incident_branches
        host_branches = [
            branch for branch in branches if fs.branch_key(branch) != fs.branch_key(protruding_branch)]
        branches = host_branches + [protruding_branch]

        paths = Sd.paths.copy()

        segments = [paths.get_branch_segment(Sd, branch) for branch in branches]

        host_segs = segments[:2]

        C = set([a, b])

        consider_fork = True
        host_l, host_r, alpha, r_factor = adjust_continuous_segments(Sd, *host_segs, C, C,
                                                       output=output,
                                                       consider_forks_l=consider_fork,
                                                       consider_forks_r=consider_fork)
        paths.set_segment(host_l)
        paths.set_segment(host_r)
        self.host_segments = paths.connect_segments(host_l, host_r)

        host_merged = merge_segment_pair(host_l, host_r)
        protruding_tangent = []
        protruding_seg = adjust_incident_segment(Sd,
                                                 protruding_seg,
                                                 C,
                                                 host_merged,
                                                 split,
                                                 output=output,
                                                 output_tangent=protruding_tangent) #['prot'])
        self.protruding_segments = [paths.set_segment(protruding_seg)]
        self.segments = self.protruding_segments + self.host_segments

        # Create mask for rasterization to avoid "overshoot"
        direction = -protruding_tangent[0]
        self.mask = protruding_mask(protruding_seg[0].p, host_l, host_r, direction, protruding_seg[0].r)

        # RULE: Re-joining the protruding branch of a crossing with another branch, will create an ambiguos branch
        # See 'old-london-A-1' in test_svgs
        if (not Sd.is_branch_protruding_from_crossing(host_branches[0]) and
            not Sd.is_branch_protruding_from_crossing(host_branches[1])):
            Sd.paths.connect_segments(host_l, host_r)

        return paths


def is_protruding_branch(Sd, branch):
    """ Return true if protruding branch (in opposite direction) of a T or YT-junction"""
    return Sd.find_tip_T_junction(branch) is not None
#endf

def is_topological(jun):
    return jun.kind == "T" or jun.kind == "Y" or jun.kind == "crossing"

def is_t_type(jun):
    return jun.kind == "T"  # or (jun.kind=='Y' and jun.data['subtype']=='T')


def traverse_without_topo_junctions(Sd, branch):
    avoid_nodes = set()
    avoid_edges = set()

    fork = branch[0]

    # OK what the hell is this
    for jun in Sd.crossings:
        if branch[-1] in jun.forks and not Sd.is_branch_crossing(branch[::-1]):
            avoid_nodes.add(branch[-1])
            break

    # Terminate if we arrive at a topological junction from its protruding branch
    for jun in Sd.junctions:
        if not is_t_type(jun):
            continue
        if fork in jun.forks:  # or not is_t_type(jun):
            continue
        pr = jun.data["protruding_branch"]
        #avoid_nodes.add(pr[1])
        avoid_edges.add((pr[1], pr[0]))
    return traverse_directed_nodes(Sd.MA, branch[0], branch[1], avoid_nodes, avoid_edges)
#endf

def traverse_disqualified_branches(Sd, branch, branches):
    nodes = set(traverse_without_topo_junctions(Sd, branch))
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
                disqualified.append(Sd.bid_to_branch[bid])
            visited.add(bid)
    return disqualified
#endf

def get_pre_segments(*args):
    ''' Extracts segments from a series of segments_and_hierarchy tuples
    These are used to rasterise the area that will be adjusted by the junction'''
    pre_segs = []
    for segs, nodes in args:
        pre_segs += [copy.deepcopy(seg) for seg in segs]
    return pre_segs
#endf



ImScore = namedtuple("Score", "cover shape alpha")
# loscore = ImScore(-1, 0, 0)
loscore = ImScore(0, 0, 0)
hiscore = ImScore(10, 10, 10)

def debug_image(im):
    plt.cla()
    plut.figure(4,4)
    plt.imshow(im, cmap='viridis')
    plut.show()


# Rasterized stroke masking utils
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

def blunt_mask(p, r, a, b, d):
    P = [a, b]
    P.append(P[-1] + d*r*1.1)
    P.append(P[0] + d*r*1.1)
    return np.array(P).T

def create_side_stroke_mask(p, t, other_t, r, other_r):
    l = abs(np.sin(geom.angle_between(t, other_t)))
    a = p + t * (other_r/l) - other_t * (r / l)
    b = p + t * (other_r/l) + other_t * (r / l)
    c = b + t * r*2
    d = a + t * r*2
    return np.array([a, b, c, d]).T

def invalid_junction(cause):
    return (False, None, {}, cause)

def create_ligature_image(rast, fork, branches, forkC):
    im_ligature = rast.create_image()
    ligature_disks = rast.Sd.fskel.ligature_region(branches, forkC)
    ligature_disks.add(fork)
    rast.draw_disks(im_ligature, ligature_disks)
    return im_ligature

def normalize_weights(w):
    w = np.array(w)
    return w / np.sum(w)

def blunt_tip(rast, fork, pie, saliency, c, forkC, splits, output={}):
    Sd = rast.Sd
    disks = Sd.MA.graph["disks"]
    branches = pie.incident_branches
    I = np.argsort(saliency)[::-1]
    branches = [branches[i] for i in I]
    branch = branches[0]  # I[0]]
    disqualified = branches[1:]  # [branches[i] for i in I[1:]]

    #tips, tip = get_tips(Sd, disqualified)
    tip, r = get_tip_and_radius(Sd, disks[fork].center, disqualified, output)

    segments_and_hierarchy = [
        Sd.paths.get_branch_segment_and_hierarchy(Sd, branch, output=output) for branch in branches
    ]
    # Segment hierarchy before adjustments
    pre_segments = get_pre_segments(*segments_and_hierarchy)

    nodes = set.union(*[s[-1] for s in segments_and_hierarchy])
    disqualified_nodes = set()
    for b in disqualified:
        disqualified_nodes |= set(traverse_without_topo_junctions(Sd, b))
    nodes |= disqualified_nodes

    seg = segments_and_hierarchy[0][0][0]  # Sd.paths.get_branch_segment(Sd, branch)
    _, _, pf, tf = Sd.paths.get_ligature_and_hermite_point(Sd, seg)

    pold = seg[0].p

    # dists = []
    # for p in tips:
    #     dists.append(geom.point_line_distance(p, seg[0].p, tip))


    seg[0].r = min(r, disks[fork].r) # avoids creating "huge" circles
    seg[0].p = tip

    #output['tips'] = tips
    output['tip'] = tip
    output['hp'] = (pf, tf)
    output['r'] = seg[0].r

    alpha = fs.hermite_association(Sd, pf, tf, tip, geom.normalize(tip - pold), geom.distance(pf, tip))

    im1 = rast.create_image()
    im2 = rast.create_image()

    if cfg.fit_with_MA_disks:
        rast.draw_disks(im1, nodes)
    else:
        rast.draw_pre_segments(im1, pre_segments)
        rast.draw_disks(im1, disqualified_nodes)

    path = Sd.paths.path_with_replacements(segments_and_hierarchy[0][0], [seg])
    stroke_info = rast.draw_path_segment(im2, path, output)

    # Mask
    if cfg.use_stroke_masks:
        mask = blunt_mask(seg[0].p, seg[0].r, *output['segment'], geom.normalize(seg[0].p - pold))
        rast.draw_polygon(im2, mask, color=0)
    else:
        mask = None

    output['masks'] = [mask]

    im_ligature = create_ligature_image(rast, fork, pie.incident_branches, forkC)

    #output['support'], output['support_normals'] = local_outline_segments(Sd, rast, im1, [branch], local_outline_concavities(Sd, forkC, fork)) # branches, forkC)
    local_outline, local_outline_normals = local_outline_segments(Sd, rast, im_ligature, pie.incident_branches, forkC) #local_outline_concavities(Sd, forkC, fork)) # branches, forkC)

    #alpha = curv_score(Sd, [P]) #+ curv_score(Sd, P_prot)

    output['score_data'] = {'im_shape':im1,
                              'im_stroke':im2,
                              'im_ligature':im_ligature,
                              'outline': local_outline,
                              'outline_normals': local_outline_normals,
                              'stroke_infos':[stroke_info],
                              'stroke_weights':normalize_weights([1]),
                              'segments':[path],
                              'alpha':alpha,
                              'r_factor':1
                            }

    output['segments'] = [seg]

    #score = compute_score_info(rast, im1, im2, output['support'], output['support_normals'], alpha=alpha, output=output)
    # score = ImScore(rast.score(im1, im2, imc, fbeta_score(cfg.morphological_beta)), alpha*cfg.morpho_association_weight)

    if rast.debug_draw:
        plt.cla()
        plut.figure(3, 3)
        plt.title("blunt: %s" % str(score))
        Sd.draw_shape_and_skeleton()
        draw_disks(disks, nodes)  # branches)
        # draw_disks(disks, [branch], 'r')
        dp.draw_path_segments(Sd, segments_and_hierarchy[0][0], "r")

        if not extend_blunt:
            plut.fill_poly(tips, "r")
        #
        plut.show()

    #output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path], score=score, rast=rast)
    if rast.draw_errors:
            rast.draw_bitmap_sim(im1, im2, local_outline, [path])

    return (True,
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
        output,
       'blunt')



def null_junction(rast, fork, pie, saliency, c, forkC, splits, output={}):
    from strokestyles.stroke_decomposition import StrokeDecomposition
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
        Sd.paths.get_branch_segment_and_hierarchy(Sd, branch, output=output) for branch in branches
    ]
    # Segment hierarchy before adjustments
    pre_segments = get_pre_segments(*segments_and_hierarchy)

    segments = [copy.deepcopy(s[0][0]) for s in segments_and_hierarchy[1:]]

    nodes = set.union(*[s[-1] for s in segments_and_hierarchy])
    disqualified_nodes = set(traverse_without_topo_junctions(Sd, branches[0]))
    nodes |= disqualified_nodes

    ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(
        Sd, segments[0], forkC, consider_forks=True
    )

    ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(
        Sd, segments[1], forkC, consider_forks=True
    )

    alpha = fs.hermite_association(Sd, pl, tl, pr, tr, geom.distance(pl, pr))

    for i, p in enumerate(ligl):
        segments[0][i].w = cfg.adjusted_weight
    for i, p in enumerate(ligr):
        segments[1][i].w = cfg.adjusted_weight

    merged = merge_segment_pair(*segments)

    path = Sd.paths.path_with_replacements(
        segments_and_hierarchy[1][0][::-1] + segments_and_hierarchy[2][0], segments
    )

    output['hpl'] = (pl, tl)
    output['hpr'] = (pr, tr)
    output['segments'] = segments

    if rast is not None: # Normal case
        im1 = rast.create_image()
        im2 = rast.create_image()

        if cfg.fit_with_MA_disks:
            rast.draw_disks(im1, nodes)
        else:
            rast.draw_pre_segments(im1, pre_segments)
            rast.draw_disks(im1, disqualified_nodes)

        stroke_info = rast.draw_path_segment(im2, path, output)
        #alpha = fs.hermite_association(Sd, pl, tl, pr, tr)

        #output['support'], output['support_normals'] = local_outline_segments(Sd, rast, im1, branches, forkC)
        #output['support'], output['support_normals'] = local_outline_segments(Sd, rast, im1, other_branches, local_outline_concavities(Sd, forkC, fork))
        im_ligature = create_ligature_image(rast, fork, pie.incident_branches, forkC)

        local_outline, local_outline_normals = local_outline_segments(Sd, rast, im_ligature, pie.incident_branches, forkC) #branches, local_outline_concavities(Sd, forkC, fork))

        output['score_data'] = {'im_shape':im1,
                                  'im_stroke':im2,
                                  'im_ligature':im_ligature,
                                  'outline': local_outline,
                                'outline_normals': local_outline_normals,
                                'stroke_infos':[stroke_info],
                                'stroke_weights':normalize_weights([1.]),
                                'segments':[path],
                                'alpha':alpha,
                                'r_factor':1}



        #alpha = curv_score(Sd, [P]) #+ curv_score(Sd, P_prot)
        #
        #score = compute_score_info(rast, im1, im2, local_outline, local_outline_normalsalpha, output=output)

        if casa.is_casa_only_branch(Sd.MA, branches[0]):
            #score = ImScore(10, 10, 0)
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
                dp.draw_path_segments(Sd, s[0], "r")  # merge_segment_pair(*segments), 'r')
            plut.show()

        if rast.draw_errors:
            rast.draw_bitmap_sim(im1, im2, local_outline, [path])

        # output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path], score=score, rast=rast)

    else: # Preprocess case
        #score = ImScore(10, 10, 0)
        name = "null_casa"
    return (
        True,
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
        output,
        name,
    )


def merge_segment_pair(s1, s2):
    return s1[::-1][:-1] + s2

def is_root_aligned(Sd, root_branch, forkC, c):
    # if np.dot(fs.branch_protruding_direction(Sd, root_branch, forkC), -Sd.fskel.feature_bisector(c)) < 0:
    #     return False
    # return True

    # This does not work (e.g. see Impact M )
    # d1 = fs.branch_protruding_direction(Sd, root_branch, forkC)
    # if abs(geom.angle_between(d, -Sd.fskel.feature_bisector(c))) > geom.radians(45):
    #     return False

    # Total turning angle
    fskel = Sd.fskel
    d = [-fskel.feature_bisector(c),
          fskel.vpos[root_branch[0]] - fskel.feature_point(c),
          fs.branch_protruding_direction(Sd, root_branch, forkC)]
    th = np.sum([geom.angle_between(d1, d2) for d1, d2 in zip(d, d[1:])])
    # if root_branch[0] == 1548:
    #     brk()
    if abs(th) > geom.radians(60):
        return False

    return True

def elbow(rast, fork, pie, saliency, c, forkC, splits, output={}):
    Sd = rast.Sd
    MA = Sd.MA
    disks = MA.graph["disks"]
    points = MA.graph["points"]

    branches = pie.incident_branches
    opposite = [i for i in range(3) if pie.is_feature_in_opposite_sector(c, branches[i])]
    if not opposite:
        return invalid_junction('nelb_sec')
    iroot = opposite[0]
    #[i for i in range(3) if pie.is_feature_in_opposite_sector(c, branches[i])][
    #    0
    #]

    root_branch = branches[iroot]
    other_branches = [branches[i] for i in range(3) if i != iroot]

    # Test concavity alignment (disabled)
    # if Sd.fskel.concavity_influence(
    #     c, disks[root_branch[-1]].center
    # ) < Sd.fskel.influence_func(np.cos(geom.radians(60))):
    #     return (loscore, None, {}, "elb_align")

    # Root must be aligned with concavity
    #if fork==107:
    #    brk()
    if not is_root_aligned(Sd, root_branch, forkC, c):
        return invalid_junction('elb_align')

    # Lower saliency bound (except for root) (disabled)
    for i, sal in enumerate(saliency):
        # if i==iroot:
        #     continue
        if sal < cfg.lower_branch_saliency_bound:
            return invalid_junction('elb_sal')

    segments_and_hierarchy = [
        Sd.paths.get_branch_segment_and_hierarchy(Sd, branch, output=output) for branch in branches
    ]
    # Segment hierarchy before adjustments
    pre_segments = get_pre_segments(*segments_and_hierarchy)

    nodes = set.union(*[s[-1] for s in segments_and_hierarchy])
    disqualified_nodes = set(traverse_without_topo_junctions(Sd, root_branch))
    nodes |= disqualified_nodes

    # segments = [Sd.paths.get_branch_segment(Sd, branch) for branch in other_branches]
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


    if is_protruding_branch(Sd, root_branch): # An elbow can be "nested" with a T-junction
        r = np.min([disks[n].r for n in root_branch])

        res, ins = True, disks[root_branch[-1]].center
        tips = [disks[root_branch[-1]].center]
        mid_points = [ins, ins]
    else:
        # Otherwise the root is either branching, or not
        #brk()
        if MA.degree(root_branch[-1]) > 1:
            # branching case
            blunt_branches = [
                br
                for br in Sd.fork_incident_branches(root_branch[-1])
                if BID(br) != BID(root_branch)
            ]

            # Loop case, invalid
            if len(blunt_branches) < 2:
                return invalid_junction('elb_loop')

            # Fit segment to tips
            tips = fit_end_segment(Sd, blunt_branches)
            mid_points = [(cpos + p) / 2 for p in tips]
            if geom.distance(mid_points[1], pl) < geom.distance(mid_points[0], pl):
                mid_points = mid_points[::-1]
        else:
            # terminal root case, assume two points for next stage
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
    #endif

    if res: # We have an intersection
        tip = np.mean(tips, axis=0)

        segments[0][0].p = ins
        segments[1][0].p = ins

        if r is None:
            if cfg.piecewise_elbows:
                segments[0][0].r = nonligl[0].r
                segments[1][0].r = nonligr[0].r
            else:
                # Optionally compute a continuous with profile (disabled by default)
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

        im1 = rast.create_image()
        im2 = rast.create_image()

        if cfg.fit_with_MA_disks:
            rast.draw_disks(im1, nodes)
        else:
            rast.draw_pre_segments(im1, pre_segments)
            rast.draw_disks(im1, disqualified_nodes)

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

        output['side_mask_info'] = [(ins, t1, t2, r1, r2),
                                    (ins, t2, t1, r2, r1)]
        if r1 > r2 and cfg.use_stroke_masks:
            mask_1 = create_side_stroke_mask(ins, t1, t2, r1, r2)
        else:
            mask_1 = None
        stroke_info_1 = rast.draw_path_segment(im2, path_1, output, mask=mask_1)

        if r2 > r1 and cfg.use_stroke_masks:
            mask_2 = create_side_stroke_mask(ins, t2, t1, r2, r1)
        else:
            mask_2 = None
        stroke_info_2 = rast.draw_path_segment(im2, path_2, output, mask=mask_2)

        if False: #len(tips)==2:
            a, b = tips
            d = geom.perp(geom.normalize(b - a))
            if np.dot(t1+t2, d) < 0:
                d = -d
            if cfg.use_stroke_masks:
                miter_mask = blunt_mask(ins, max(r1, r2), *tips, d)
                rast.draw_polygon(im2, miter_mask, 0)
            else:
                miter_mask = None
            output['masks'] = [mask_1, mask_2, miter_mask]
        else:
            output['masks'] = [mask_1, mask_2]

        output['ttl'] = geom.normalize(ins - pl)
        output['ttr'] = geom.normalize(ins - pr)

        alpha_l = fs.hermite_association(Sd, pl, tl, ins, output['ttl'], geom.distance(pl, ins))
        alpha_r = fs.hermite_association(Sd, pr, tr, ins, output['ttr'], geom.distance(pr, ins))
        alpha = (alpha_l + alpha_r) / 2 #cfg.combined_alpha_func([alpha_l, alpha_r])

        #local_outline, local_outline_normals = local_outline_segments(Sd, rast, im1, branches, forkC)
        im_ligature = create_ligature_image(rast, fork, pie.incident_branches, forkC)

        local_outline, local_outline_normals = local_outline_segments(Sd, rast, im_ligature, pie.incident_branches, forkC) #pie.incident_branches, local_outline_concavities(Sd, forkC, fork))

        output['score_data'] = {'im_shape':im1,
                                  'im_stroke':im2,
                                'im_ligature':im_ligature,
                                  'outline': local_outline,
                              'outline_normals': local_outline_normals,
                                'stroke_infos':[stroke_info_1, stroke_info_2],
                                'stroke_weights':normalize_weights([0.5,0.5]),
                                'segments':[path_1 + path_2],
                                'alpha':alpha,
                                'r_factor':1}

        output['segments'] = segments


        #alpha = curv_score(Sd, [P_1, P_2]) #+ curv_score(Sd, P_prot)
        #score = compute_score_info(rast, im1, im2, local_outline, local_outline_normals, alpha, output=output)

        if rast.debug_draw:
            plt.cla()
            plut.figure(3, 3)
            plt.title("elbow: %s" % str(score))
            Sd.draw_shape_and_skeleton()
            draw_disks(disks, nodes)  # pie.incident_branches)
            dp.draw_path_segments(
                Sd, other_segments_and_hierarchy[0][0], "r"
            )  # segments[0], 'r')
            dp.draw_path_segments(
                Sd, other_segments_and_hierarchy[1][0], "b"
            )  # segments[1], 'b')
            # plut.stroke_poly(np.array([pl, ins, pr]).T, 'k', closed=False)
            # plut.fill_poly(Pflex, 'm', alpha=0.5)
            plut.show()

        # output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path_1, path_2], score=score, rast=rast)
        if rast.draw_errors:
            rast.draw_bitmap_sim(im1, im2, local_outline, [path_1, path_2])

        hierarchy = get_disqualified_hierarchy(Sd, [root_branch])

        # if fork==327:
        #     brk()
        #     get_disqualified_hierarchy(Sd, [root_branch])

        return (
            True,
            Junction(
                forks=[fork],
                kind="elbow",
                glue_nodes=set([fork]),
                branch=root_branch,
                C=set([c]),
                data={
                    "other_branches": other_branches,
                    "branches": [root_branch],
                    "disqualified": hierarchy,
                },
            ),
            output,
            "elbow",
        )
    else:
        return invalid_junction('noelbow_i')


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
    opposite = [i for i in range(3) if pie.is_feature_in_opposite_sector(c, branches[i])]
    if not opposite:
        return invalid_junction('ny_sec')
    iroot = opposite[0]

    root_branch = branches[iroot]
    root_sector = pie.opposite_sectors[fs.branch_key(root_branch)]
    other_branches = [branches[i] for i in range(3) if i != iroot]
    other_sectors = [i for i in range(3) if i != root_sector]

    # root_branch = pie.incident_branches[i_root]
    # root_sector = pie.opposite_sectors[fs.branch_key(root_branch)]

    # All branches must have saliency greater than the T/Y junction threshold
    for sal in saliency:
        if sal < cfg.lower_branch_saliency_bound:
            return invalid_junction('ny_sal')

    # Root must be salient
    if (fs.branch_saliency(Sd, root_branch) < cfg.branch_saliency_thresh):
        return invalid_junction('ny_sal')

    ## Protruding direction of root, and concavity process direction must be pointing in same general direction
    if not is_root_aligned(Sd, root_branch, forkC, c):
       return invalid_junction('ny_align')


    weight = 1
    # if not any_concavity_assigned_to_sectors(pie, other_sectors, forkC):
    #     weight = 0.9
    # if not any_concavity_assigned_to_sectors(pie, other_sectors, Ca):
    #    return (loscore, None, {}, 'no_y_C')
    segments_and_hierarchy = [
        Sd.paths.get_branch_segment_and_hierarchy(Sd, branch, output=output) for branch in branches
    ]
    # Segment hierarchy before adjustments
    pre_segments = get_pre_segments(*segments_and_hierarchy)

    nodes = set.union(*[s[-1] for s in segments_and_hierarchy])
    # segments = [Sd.paths.get_branch_segment(Sd, branch) for branch in other_branches]
    other_segments_and_hierarchy = [
        segments_and_hierarchy[i] for i in range(3) if i != iroot
    ]
    root_segments = segments_and_hierarchy[iroot][0]
    root_seg = segments_and_hierarchy[iroot][0][0]
    other_segs = [s[0][0] for s in other_segments_and_hierarchy]

    # root_seg = Sd.paths.get_branch_segment(Sd, root_branch)
    # other_segs = [Sd.paths.get_branch_segment(Sd, branch) for branch in other_branches]

    # Tangents for concavity
    tangents = [t for t in Sd.fskel.feature_tangents[c]]
    # order them according to branches
    dirs = [fs.branch_protruding_direction(Sd, branch) for branch in other_branches]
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
        # for split in splits:
        #     if (fs.branch_key(other_branches[other]) == fs.branch_key(
        #         split.protruding
        #     )):
        #         return (loscore, None, {}, "no_y_spl")

        # The protruding branch of a Y-junction cannot be part of a crossing
        # See Old-London 'A' left (isolated) crossing
        if Sd.is_branch_protruding_from_crossing(other_branches[other]):
            return invalid_junction('no_y_prot_multi')

        # Still the question, only consider salient concavity?
        #output['host'] = {}

        protC = forkC #[c]
        host_seg, host_root, alpha1, _ = adjust_continuous_segments( Sd,
                                                                  other_segs[i], root_seg, protC, forkC,
                                                                  concavity_tangents=[], #tangents[i], None],
                                                                  consider_forks_l=consider_fork,
                                                                  consider_forks_r=consider_fork,

                                                                  output=output #['host']
        )  # forkC)
        #
        host_merged = merge_segment_pair(host_seg, host_root)  # [::-1] + host_root[1:]


        protruding_seg, protruding_root, alpha2, _ = adjust_continuous_segments( Sd,
                                                                other_segs[other], root_seg, protC, forkC,
                                                                concavity_tangents=[], #tangents[i], None],
                                                                consider_forks_r=consider_fork,
                                                                    output=output,
                                                                    shorten_root=True)

                                                                    #
        # protruding_seg, alpha2 = adjust_incident_Y(Sd, other_segs[other],
        #                                             root_seg, [c], forkC, #, end_radius=min_r,
        #                                             output=output, consider_forks_r=consider_fork) #['prot'])

        # if alpha2 < 0.001:
        #     return invalid_junction("no_y_too_short")
        # protruding_seg = adjust_incident_segment(
        #     Sd, other_segs[other], [c], host_merged, end_radius=min_r
        # )

        # influence = Sd.fskel.concavity_influence(c, protruding_seg[0].p)
        # if influence < Sd.fskel.influence_func(np.cos(geom.radians(60))):
        #     return (loscore, None, {}, 'no_y_misalign')

        im1 = rast.create_image()
        im2 = rast.create_image()
        if cfg.fit_with_MA_disks:
            rast.draw_disks(im1, nodes)
        else:
            rast.draw_pre_segments(im1, pre_segments)

        path_host = Sd.paths.path_with_replacements(
            other_segments_and_hierarchy[i][0][::-1] + root_segments,
            [host_seg, host_root],
        )
        # if root_seg[0].n == 194:
        #     brk()

        path_prot = Sd.paths.path_with_replacements(
            other_segments_and_hierarchy[other][0][::-1] + [root_segments[0]], [protruding_seg, protruding_root]
        )


        stroke_info_host = rast.draw_path_segment(
            im2, path_host, output
        )  # sum([s[0] for s in host_segs_and_hierarchy],[]), [host_l, host_r])
        stroke_info_prot = rast.draw_path_segment(im2, path_prot, output)

        im_ligature = create_ligature_image(rast, fork, pie.incident_branches, forkC)

        local_outline, local_outline_normals = local_outline_segments(Sd, rast, im_ligature, pie.incident_branches, forkC) #branches, local_outline_concavities(Sd, forkC, fork))

        output['score_data'] = {'im_shape':im1,
                              'im_stroke':im2,
                                'im_ligature':im_ligature,
                              'outline': local_outline,
                              'outline_normals': local_outline_normals,
                                'stroke_infos':[stroke_info_host, stroke_info_prot],
                                'stroke_weights':normalize_weights(cfg.branching_junction_weights),
                                'segments':[path_host + path_prot],
                                'alpha':alpha1,
                                'r_factor':1,
                                } #

        output['segments'] = [host_seg, host_root, protruding_seg, protruding_root]

        #alpha = cfg.combined_alpha_func([alpha1, alpha2]) #mean
        # if fork == 1010:
        #     brk()
        # Y
        #alpha = curv_score(Sd, [P_host, P_prot]) #+ curv_score(Sd, P_prot)
        #
        #alpha = alpha1
        #score = compute_score_info(rast, im1, im2, local_outline, local_outline_normals, alpha, output=output)
        # score = ImScore(rast.score(im1, im2, imc), alpha)

        if rast.debug_draw:
            plt.cla()
            plut.figure(3, 3)
            plt.title("YT%d: %s" % (i + 1, str(score)))
            Sd.draw_shape_and_skeleton()
            draw_disks(disks, nodes)  # pie.incident_branches)
            dp.draw_path_segments_replace(
                Sd, other_segments_and_hierarchy[i][0], [host_seg], "r"
            )  # [host_merged)
            dp.draw_path_segments_replace(
                Sd, segments_and_hierarchy[iroot][0], [host_root], "r"
            )  # [host_merged)
            dp.draw_path_segments_replace(
                Sd, other_segments_and_hierarchy[other][0], [protruding_seg], "b"
            )  # [host_merged)

            # dp.draw_path_segment(Sd, host_merged, 'r')
            # dp.draw_path_segment(Sd, protruding_seg, 'b')
            plut.show()

        #output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path_host, path_prot], score=score, rast=rast)
        if rast.draw_errors:
            rast.draw_bitmap_sim(im1, im2, local_outline, [path_host, path_prot])

        return (
            True,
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
            output, #{"protruding": protruding_seg, "host": [host_seg, host_root]},
            "y" + str(i + 1),
        )
    else: # Multitraced case (disabled, add flag)
        return invalid_junction('never multi')
        #return (loscore, None, {}, "nerver_ymulti")

        # Multitraced (3)
        # Don't allow for the root to already multitraced
        if Sd.paths.is_segment_multitraced(root_seg):
            return invalid_junction('no_y_rmulti')

        for branch in other_branches:
            if Sd.paths.is_branch_multitraced(branch):
                return invalid_junction("no_y_multi")
            if Sd.is_branch_protruding_from_crossing(branch):
                return invalid_junction('no_y_prot_multi')

        # is_T = is_protruding_branch(Sd, root_branch)
        # if Sd.MA.degree(root_branch[-1]) == 1:
        #     non_salient = True
        # else:
        #     incident = Sd.fork_incident_branches(root_branch[-1])
        #     non_salient = np.all(
        #         [
        #             fs.branch_saliency(Sd, branch)
        #             < cfg.branch_saliency_thresh
        #             for branch in incident
        #             if fs.branch_key(branch) != fs.branch_key(root_branch[::-1])
        #         ]
        #     )

        # if not is_T and not non_salient:
        #     return (loscore, None, {}, "no_y_mt")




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
        sa1, sb1, alpha1, _ = adjust_continuous_segments( Sd, other_segs[0],
                                                       root_seg, [c], forkC, straighten_end=True,
                                                       concavity_tangents=[], consider_forks_r=consider_fork,
                                                       output=output #['cont'][0]
        )

        output['cont2'] = {}
        sa2, sb2, alpha2, _ = adjust_continuous_segments( Sd, other_segs[1],
                                                       root_seg, [c], forkC, straighten_end=True,
                                                       concavity_tangents=[], consider_forks_r=consider_fork,
                                                       output=output #['cont'][1]
        )
        segs_1 = (sa1, sb1)
        segs_2 = (sa2, sb2)
        im1 = rast.create_image()
        im2 = rast.create_image()

        if cfg.fit_with_MA_disks:
            rast.draw_disks(im1, nodes)
        else:
            rast.draw_pre_segments(im1, pre_segments)

        path_1 = Sd.paths.path_with_replacements(
            other_segments_and_hierarchy[0][0][::-1] + root_segments, [sa1, sb1]
        )
        path_2 = Sd.paths.path_with_replacements(
            other_segments_and_hierarchy[1][0][::-1] + root_segments, [sa2, sb2]
        )
        stroke_info_1 = rast.draw_path_segment(im2, path_1, output)
        stroke_info_2 = rast.draw_path_segment(im2, path_2, output)

        #alpha = min(alpha1, alpha2)
        alpha = np.mean([alpha1, alpha2])
        # rast.draw_path_segments_replace(im2, other_segments_and_hierarchy[0][0] + root_segments, [sa1, sb1])
        # rast.draw_path_segments_replace(im2, other_segments_and_hierarchy[1][0] + root_segments, [sa2, sb2])

        # rast.draw_path_segments_replace(im2, other_segments_and_hierarchy[i], [host_seg]) # [host_merged)
        # rast.draw_path_segments_replace(im2, other_segments_and_hierarchy[iroot], [host_root]) # [host_merged)
        # rast.draw_path_segments_replace(im2, other_segments_and_hierarchy[other], [protruding_seg]) # [host_merged)
        local_outline, local_outline_normals = local_outline_segments(Sd, rast, im_ligature, pie.incident_branches, forkC) #branches, local_outline_concavities(Sd, forkC, fork))

        # rast.draw_path_segment(im2, merge_segment_pair(*segs_1))
        # rast.draw_path_segment(im2, merge_segment_pair(*segs_2))
        score = compute_score_info(rast, im1, im2, local_outline, local_outline_normals, alpha, output=output)
        # score = ImScore(rast.score(im1, im2, imc), alpha) #min(alpha1, alpha2)) # (alpha1+alpha2)/2)

        if rast.debug_draw:
            plt.cla()
            plut.figure(3, 3)
            plt.title("Y multi: %s" % str(score))
            Sd.draw_shape_and_skeleton()
            draw_disks(disks, pie.incident_branches)
            dp.draw_path_segments_replace(
                Sd, other_segments_and_hierarchy[0][0] + root_segments, [sa1, sb1], "r"
            )
            dp.draw_path_segments_replace(
                Sd, other_segments_and_hierarchy[1][0] + root_segments, [sa2, sb2], "b"
            )

            # draw_path_segment(Sd, merge_segment_pair(*segs_1), 'r')
            # draw_path_segment(Sd, merge_segment_pair(*segs_2), 'b')
            plut.show()

        #output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path_1, path_2], score=score, rast=rast)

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

def local_outline_segments(Sd, rast, ligature_image, branches, C):
    # mask_image = rast.create_image()
    # subs = [Sd.fskel.closest_branch_subsegment(branch) for branch in branches]
    # rast.draw_disks(mask_image, sum(subs, []))
    points = Sd.fskel.flat_shape.flat
    disks  = Sd.MA.graph['disks']
    extended_disks = set()
    for branch in branches:
        pts = [disks[n].center for n in branch]
        I = rast.get_subsegment_indices_in_area(ligature_image, pts)
        extended_disks |= set([branch[i] for i in I])

    mask_image = rast.create_image()
    #rast.draw_disks(mask_image, extended_disks) #sum(branches, []))
    rast.draw_disks(mask_image, sum(branches, []))
    #
    mask_image = np.array(mask_image[0])
    mask_image = cv2.dilate(mask_image, imaging.kernel(), iterations=2)

    fork = branches[0][0]
    fork_radius = Sd.MA.graph['disks'][fork].r
    fork_center = Sd.MA.graph['disks'][fork].center

    def debug_im_and_seg(seg):
        plt.clf()
        plut.figure(3,3)
        P = geom.affine_mul(rast.mat, seg).astype(int)
        plt.imshow(mask_image)
        plut.stroke_poly(P, 'r', closed=False)
        plut.show()

    segments = []
    normals = []
    def add_segment(inds):
        #if not seg.size:
        #    return
        if not inds:
            return
        P = points[:,inds]
        N = fskel.normals[:,inds]
        I = range(len(inds)) #rast.get_subsegment_indices_in_area(mask_image, P.T)
        if not I:
            return
        P2 = [P[:,i] for i in I]
        N2 = [N[:,i] for i in I]
        if P2:
            segments.append(np.array(P2).T)
            normals.append(np.array(N2).T)

        # ij = geom.affine_mul(rast.mat, P).T.astype(int)
        # P2 = []
        # N2 = []
        # for k, (j,i) in enumerate(ij):
        #     # if geom.distance(P[:,k], fork_center) > fork_radius*2:
        #     #     break
        #     if mask_image[i,j]:
        #         P2.append(P[:,k])
        #         N2.append(N[:,k])
        #     else:
        #         if P2: # Only break if we started adding points
        #             break
        # if P2:
        #     segments.append(np.array(P2).T)
        #     normals.append(np.array(N2).T)

    fskel = Sd.fskel
    features = fskel.features

    visited = set()

    # for branch in branches:
    #     key = fs.branch_key(branch)
    #     lr_anchors = fskel.branch_anchors[key]
    #     # brk()
    #     for anchors in lr_anchors:
    #         # find first support segment
    #         for i in anchors[1:-1]: #[1:-1]:
    #             key, inds = fskel.csf_key_and_segment_indices(i)
    #             if inds and key not in visited: # and not 'contact' in key:
    #                 add_segment(inds)
    #                 visited.add(key)

    #     # for side_features in fskel.branch_features[key]:
    #     #     for fi in side_features:
    #     #         add_segment(features[fi].support[0])
    #     #         add_segment(features[fi].support[1])
    #     #         add_segment(features[fi].contact)

    # Always consider also concavities if present
    for c in C:
        if not (c, 'support_left') in visited:
            add_segment(features[c].support_inds[0])
        if not (c, 'support_right') in visited:
            add_segment(features[c].support_inds[1])
        if not (c, 'contact') in visited:
           add_segment(features[c].contact_inds)

    return segments, normals



def T_junction(rast, fork, pie, saliency, c, forkC, split, output={}):  # split, pie):
    Sd = rast.Sd
    MA = Sd.MA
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
    #
    #
    #host_branches = [
    #    branch for branch in branches if BID(branch) != BID(split.protruding)
    #]
    host_branches = [
        branch for branch in branches if fs.branch_key(branch) != fs.branch_key(split.protruding)
    ]


    # Lower bound on saliency
    if not spl.is_split_compound(split):
        for sal in saliency:
            if sal < cfg.lower_branch_saliency_bound:
                return invalid_junction('nt_sal')

    # for branch in host_branches:
    #     #sal = compute_inv_speed_factor(Sd.fskel, c)
    #     if fs.branch_saliency(Sd, branch) < cfg.T_junction_saliency_thresh:
    #        return (loscore, None, {}, "no_T_sal")

    disqualified = []

    #brk()
    protruding_seg_and_hierarchy = Sd.paths.get_branch_segment_and_hierarchy(Sd,
        protruding_branch, output=output
    )

    protruding_seg = protruding_seg_and_hierarchy[0][0]
    # if len(forks) > 1:
    #     # compound split adjustment
    #     protruding_seg = adjust_compound_segment(Sd, protruding_seg, split)

    host_segs_and_hierarchy = [
        Sd.paths.get_branch_segment_and_hierarchy(Sd, branch, output=output) for branch in
        host_branches ]

    pre_segments = get_pre_segments(protruding_seg_and_hierarchy, *host_segs_and_hierarchy)
    host_segs = [s[0][0] for s in host_segs_and_hierarchy]

    if len(host_segs_and_hierarchy) != 2:
        pdb.set_trace()

    # Ligature considered for split concavities only
    C = set([a, b])
    C.add(c)
    #C = forkC

    # Tangents for split
    tangents = [split.hermite_pair_side[0][1], split.hermite_pair_side[1][1]]
    # order them according to branches
    dirs = [fs.branch_protruding_direction(Sd, branch) for branch in host_branches]
    if np.dot(tangents[1], dirs[0]) > np.dot(tangents[0], dirs[0]):
        tangents = tangents[::-1]

    # Smooth transition between host segments
    host_tangents = []
    full_ligatures = [False, False]

    #if fork==152:
    #    brk()
    consider_fork = True
    host_l, host_r, alpha, r_factor = adjust_continuous_segments(Sd, *host_segs, C, C,
                                                       concavity_tangents=tangents,
                                                       output=output,
                                                       output_tangents=host_tangents,
                                                       consider_forks_l=consider_fork,
                                                       consider_forks_r=consider_fork,
                                                       full_ligatures=full_ligatures)
    # If one of the host branches are too short branch based continuation will be unreliable
    # Doing the following always will break for certain cases, e.g. an impact R
    # if ((full_ligatures[0] and not casa.is_casa_only_fork(MA, host_branches[0][-1])) or
    #     (full_ligatures[1] and not casa.is_casa_only_fork(MA, host_branches[1][-1]))):
    #     side_pair = split.hermite_pair_side
    #     alpha = fs.hermite_association(Sd, *side_pair[0], *side_pair[1])

    host_merged = merge_segment_pair(host_l, host_r)  # [::-1] + host_root[1:]

    # Straight transition to fix incidence
    protruding_tangent = []
    protruding_seg = adjust_incident_segment(Sd, protruding_seg, C, host_merged, split, output=output, output_tangent=protruding_tangent) #['prot'])
    if protruding_seg is None:
        return invalid_junction("no_T_no_intersection")

    # Rasterize
    path_host = Sd.paths.path_with_replacements(
        host_segs_and_hierarchy[0][0][::-1] + host_segs_and_hierarchy[1][0],
        [host_l, host_r],
    )
    path_prot = Sd.paths.path_with_replacements(
        protruding_seg_and_hierarchy[0], [protruding_seg]
    )


    im1 = rast.create_image()
    im2 = rast.create_image()

    if cfg.fit_with_MA_disks:
        rast.draw_disks( im1,
                         protruding_seg_and_hierarchy[-1]
                         | host_segs_and_hierarchy[0][-1]
                         | host_segs_and_hierarchy[1][-1])
    else:
        rast.draw_pre_segments(im1, pre_segments)


    if forkC:
        cr = average_concavity_distance(Sd, fork, forkC)
    else:
        cr = 0

    # rasterize protruding segment
    stroke_info_prot = rast.draw_path_segment(im2, path_prot, output)

    # And mask it's end so it does not "overshoot"
    tl, tr = host_tangents[0]
    direction = -protruding_tangent[0]
    mask = protruding_mask(protruding_seg[0].p, host_l, host_r, direction, protruding_seg[0].r)
    output['masks'] = [mask]

    rast.draw_polygon(im2, mask, color=0)

    # Now rasterise the host branch. Note that this might still cover the concavities
    stroke_info_host = rast.draw_path_segment(
        im2, path_host, output
    )  # sum([s[0] for s in host_segs_and_hierarchy],[]), [host_l, host_r])

    # compute scores
    im_ligature = create_ligature_image(rast, fork, pie.incident_branches, forkC)

    local_outline, local_outline_normals = local_outline_segments(Sd, rast, im_ligature, pie.incident_branches, forkC) #branches, forkC)

    output['score_data'] = {'im_shape':im1,
                              'im_stroke':im2,
                            'im_ligature':im_ligature,
                              'outline': local_outline,
                              'outline_normals': local_outline_normals,
                              'stroke_infos':[stroke_info_host, stroke_info_prot],
                            'stroke_weights':normalize_weights(cfg.branching_junction_weights),
                            'segments':[path_host + path_prot],
                            'alpha':alpha,
                            'r_factor':r_factor}

    output['segments'] = [host_l, host_r, protruding_seg]

    #alpha = curv_score(Sd, [P_host, P_prot]) #+ curv_score(Sd, P_host)
    #score = compute_score_info(rast, im1, im2, local_outline, local_outline_normals, alpha, output=output)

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
        dp.draw_path_segments_replace(
            Sd, sum([s[0] for s in host_segs_and_hierarchy], []), [host_l, host_r], "r"
        )
        dp.draw_path_segments_replace(
            Sd, protruding_seg_and_hierarchy[0], [protruding_seg], "b"
        )

        # draw_disks(disks, pie.incident_branches)
        # draw_path_segment(Sd, host_merged, 'r')
        # draw_path_segment(Sd, protruding_seg, 'b')
        plut.show()

    if rast.draw_errors:
        rast.draw_bitmap_sim(im1, im2, local_outline, [path_host, path_prot])

    #output['bmp_comp'] = dict(im1=im1, im2=im2, paths=[path_host, path_prot], score=score, rast=rast)

    return (
        True,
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
        output, #{"protruding": protruding_seg, "host": [host_l, host_r]},
        "T",
    )
# endf

def adjust_crossing_path(Sd, seg_i, path, seg_j, split_i, split_j, output={}):
    disks = Sd.MA.graph["disks"]

    # if len(split_i.branches) > 1:
    #     seg_i = adjust_compound_segment(Sd, seg_i, split_i)
    # if len(split_j.branches) > 1:
    #     seg_j = adjust_compound_segment(Sd, seg_j, split_j)

    seg_i, path, seg_j, _, _ = adjust_continuous_segments(
        Sd, seg_i, seg_j, set(split_i.C), set(split_j.C), intermediate_segments=path, output=output)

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


def add_adjustment(output, ligl, ligr, nonligl, nonligr, intermediate, hpl, hpr, segs, Pgap, Rgap):
    if not 'adjustments' in output:
        output['adjustments'] = []
    output['adjustments'].append(dict(ligl=copy.deepcopy(ligl),
                                      ligr=copy.deepcopy(ligr),
                                      nonligl=copy.deepcopy(nonligl),
                                      nonligr=copy.deepcopy(nonligr),
                                      intermediate=intermediate,
                                      hpl=hpl, hpr=hpr,
                                      segs=copy.deepcopy(segs),
                                      Pgap=Pgap,
                                      Rgap=Rgap))

def adjust_continuous_segments( Sd, seg_left, seg_right, C_left, C_right, subd=40,
                              straighten_end=False, intermediate_segments=None, concavity_tangents=[],
                              end_radius=None, debug_draw=False,
                              consider_forks_l=False, consider_forks_r=False,
                              output={}, output_tangents=[], full_ligatures=[False, False],
                              shorten_root=False):
    disks = Sd.MA.graph["disks"]
    points = Sd.MA.graph['points']

    # if seg_left[0].n == 9:
    #     brk()

    ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(Sd, seg_left, C_left, consider_forks=consider_forks_l)
    ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(Sd, seg_right, C_right, consider_forks=consider_forks_r)
    output_tangents.append((tl, tr))

    full_ligatures[0] = len(nonligl) < 2
    full_ligatures[1] = len(nonligr) < 2

    branch_association = fs.hermite_association(Sd, pl, tl, pr, tr, geom.distance(pl, pr))

    if False: #concavity_tangents:
        if np.dot(tl, concavity_tangents[1]) > np.dot(tl, concavity_tangents[0]):
            concavity_tangents = concavity_tangents[::-1]
        if len(nonligl) < 2:
            tl = concavity_tangents[0]
        if len(nonligr) < 2:
            tr = concavity_tangents[1]

    # if seg_left[0].n==1116:
    #     brk()
    # always cosider first point of non ligature
    ligl.append(nonligl[0])
    ligr.append(nonligr[0])

    # If (only) one of the segments is fully covered by a ligature
    # consider the tangent ambiguous, then assume that the segment continues until the projection of
    # the end point on the ray going from the other ligature and that the radius is constant.


    # nl, pl, tl = fs.branch_protruding_hermite_point(Sd, branch_left, C, consider_fork=True, get_non_ligature=True)
    # nr, pr, tr = fs.branch_protruding_hermite_point(Sd, branch_right, C, consider_fork=True, get_non_ligature=True)

    # fs.draw_tangent(pl, -tl, zorder=1000)
    # fs.draw_tangent(pr, tr, zorder=1000)

    # This handles smooth transitions for crossings, which also cover the crossing path
    has_intermediate = False
    if intermediate_segments is not None:
        has_intermediate = True
    else:
        intermediate_segments = []

    path = [seg_left] + intermediate_segments + [seg_right]
    path = [Sd.paths.original_segment(Sd, seg) for seg in path]

    seg_left = copy.deepcopy(seg_left)
    seg_right = copy.deepcopy(seg_right)
    intermediate = [copy.deepcopy(seg) for seg in intermediate_segments]
    intermediate_orig = [Sd.paths.original_segment(Sd, seg) for seg in intermediate_segments]

    t = np.linspace(0, 1, subd)
    l = geom.distance(pl, pr)

    if shorten_root:
        ligr = ligr + nonligr[1:]

    if len(intermediate):
        nlig = len(ligl) + len(ligr) + sum([len(seg) for seg in intermediate])
        nlig -= 1 + len(intermediate)
    else:
        nlig = len(ligl) + len(ligr) - 1  # Shared point

    if nlig > 2:

        # sample ligature
        t = np.linspace(0, 1, nlig)

        if False: # len(nonligl) < 2 and len(nonligr) < 2:
            Pgap = [pl + (pr - pl) * t_i for t_i in t]
        else:
            #Pgap = list(geom.cubic_hermite(pl, -tl * l, pr, tr * l, t).T)
            Pgap = list(es.transition_clothoid(pl, -tl, pr, tr, nlig).T)
            # Find new tangents near disk
            #for p in es.transition_clothoid(pl, -tl, pr, tr, nlig).T:

        
        Rgap = list(radius_interpolate(nonligl[0].r, nonligr[0].r, t))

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
    add_adjustment(output, ligl, ligr, nonligl, nonligr, intermediate_orig, (pl, tl), (pr, tr), path, Pgap, Rgap)

    # Times New Roman Bold (Y-junction instead of T, well it is a corner case...)
    # p1, p2 = reorient_anchor_pair(Sd, disks[ligl[-1].n].anchors, disks[ligr[-1].n].anchors)
    # alpha1 = fs.hermite_association(Sd, points[p1[0]], tl, points[p2[0]], tr)
    # alpha2 = fs.hermite_association(Sd, points[p1[1]], tl, points[p2[1]], tr)
    # branch_association = alpha1*alpha2

    # Width disparity
    if len(Rgap) > 1:
        r1, r2 = Rgap[0], Rgap[-1]
    else:
        r1, r2 = seg_left[1].r, seg_right[1].r
    r_factor = min(r1, r2)/max(r1, r2)

    if has_intermediate:
        return seg_left, intermediate, seg_right, branch_association, r_factor

    return seg_left, seg_right, branch_association, r_factor

def adjust_incident_Y( Sd, seg_left, seg_right, C_left, C_right, end_radius=None,
                     consider_forks_l=False, consider_forks_r=False,
                     output={}):
    disks = Sd.MA.graph["disks"]
    points = Sd.MA.graph['points']


    ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(Sd, seg_left, C_left, consider_forks=consider_forks_l)
    ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(Sd, seg_right, C_right, consider_forks=consider_forks_r)
    # if concavity_tangents:
    #     if concavity_tangents[0] is not None:
    #         tl = concavity_tangents[0]
    #     if concavity_tangents[1] is not None:
    #         tr = concavity_tangents[1]
    if end_radius is not None:
        #brk()
        r = end_radius
    else:
        r = nonligl[0].r
        #if ligl:
        #    r = np.min([p.r for p in ligl])
        #else:
        #    r = nonligl[0].r

    # output['ligl'] = ligl
    # output['ligr'] = ligr
    # output['nonligl'] = nonligl
    # output['nonligr'] = nonligr
    # output['hpl'] = (pl, tl)
    # output['hpr'] = (pr, tr)
    # output['r'] = r

    #branch_association = 1 #fs.hermite_association(Sd, pl, tl, pr, tr)
    branch_association = fs.hermite_association(Sd, pl, tl, pr, tr, geom.distance(pl, pr))

    # always cosider first point of non ligature
    ligl.append(nonligl[0])
    ligr.append(nonligr[0])

    # nl, pl, tl = fs.branch_protruding_hermite_point(Sd, branch_left, C, consider_fork=True, get_non_ligature=True)
    # nr, pr, tr = fs.branch_protruding_hermite_point(Sd, branch_right, C, consider_fork=True, get_non_ligature=True)

    # fs.draw_tangent(pl, -tl, zorder=1000)
    # fs.draw_tangent(pr, tr, zorder=1000)nnnnn
    path = [seg_left, seg_right]

    seg_left = copy.deepcopy(seg_left)
    seg_right = copy.deepcopy(seg_right)

    nlig = len(ligl)

    if nlig < 4:
        return seg_left, 0

    if nlig >= 2:
        # brk()
        t = np.linspace(0, 1, nlig)

        Pgap = list(es.transition_clothoid(pl, -tl, pr, tr, nlig).T)
        Rgap = list(radius_interpolate(nonligl[0].r, r, t))

        # output['Pgap'] = Pgap
        # output['Rgap'] = Rgap

        Pl = Pgap[:nlig][::-1]
        Rl = Rgap[:nlig][::-1]
        for i in range(nlig):
            seg_left[i].p = Pl[i]
            seg_left[i].r = Rl[i]
            seg_left[i].w = cfg.adjusted_weight

    else:
        #brk()
        Pgap, Rgap = [], []
    add_adjustment(output, ligl, ligr, nonligl, nonligr, [], (pl, tl), (pr, tr), path, Pgap, Rgap)

    return seg_left, branch_association


def adjust_incident_segment(Sd, seg, C, opposite_seg, split=None, end_radius=None, output={}, output_tangent=[]):
    disks = Sd.MA.graph["disks"]

    # brk()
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

    add_adjustment(output, lig, [], nonlig, [], [], (p,t), (seg[0].p, t), path, Pgap, Rgap)

    output['r'] = seg[0].r

    return seg

def get_branch_hierarchy_tips(Sd, branch):
    MA = Sd.MA

    avoid_nodes = set()
    avoid_edges = set()

    for jun in Sd.junctions:
        if not jun.kind=='T': #is_t_type(jun):
            continue
        pr = jun.data["protruding_branch"]
        avoid_nodes.add(pr[1])
        avoid_edges.add((pr[1], pr[0]))

    nodes = traverse_directed_nodes(Sd.MA, branch[0], branch[1], avoid_edges=avoid_edges)
    # This function can be called when computing blunt tips terminating on the shape exterior,
    # in which case the tip will be terminal. However, we also can check for "nested" blunt tips
    # that terminate at a T-junction. In this case terminate at the junction

    # Case 1 (we are not considering T-junctions when terminating branches)
    tips = [n for n in nodes if MA.degree(n) == 1]
    # Case 2 (we are considering T-junctions)
    if not tips:
        tips = [n for n in nodes if n in avoid_nodes]
    # Case 3 (sort me out, probably a loop, e.g Times New Roman Bold)
    return [branch[-1]]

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


def fit_end_segment(Sd, segment_ids, output={}):
    MA = Sd.MA
    disks = MA.graph["disks"]

    tips = []
    for sid in segment_ids:
        seg = Sd.paths.segments[sid]
        for p in seg:
            if MA.degree(p.n) == 1:
                tips.append(p.p)
    a, b = geom.fit_line_segment(tips)
    output['segment'] = (a, b)

    return [a, b]

def get_tip_and_radius(Sd, origin, segment_ids, output={}):
    a, b = fit_end_segment(Sd, segment_ids, output)

    tip = (a + b)/2
    r = (geom.point_line_distance(a, origin, tip) + geom.point_line_distance(a, origin, tip))/2

    return tip, r
    #return P, np.mean(P, axis=0)

def straighten_segment(seg):
    import strokestyles.stroke_graph as sg
    n = len(seg)
    return [
        sg.PathDisk(lerp(seg[0].p, seg[-1].p, t), radius_interpolate(seg[0].r, seg[-1].r, t), seg[i].n)
        for i, t in enumerate(np.linspace(0, 1, n))
    ]

def average_concavity_distance(Sd, fork, C):
    ## REMOVE ME
    if not C:
        return 0
    dists = []
    disks = Sd.MA.graph['disks']
    for c in C:
        dists.append(geom.distance(disks[fork].center, Sd.fskel.feature_point(c)))
    return np.mean(dists)



def lerp(a, b, t):
    return a + t * (b - a)

def radius_interpolate(a, b, t):
    return lerp(a, b, t)

def linear_path(p1, p2, T):
    return np.array([p1 + (p2 - p1) * t for t in T]).T
