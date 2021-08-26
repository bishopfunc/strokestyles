"""
Junctions types (apart for Crossings)
"""
from importlib import reload
from pprint import pprint
import copy
from collections import namedtuple
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import cv2

from scipy.stats import hmean
from scipy.stats import gmean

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

def segments_to_path(segs):
    # Converts a series of path-segments to a single path
    if len(segs) == 1:
        return segs[0]
    # Note that it is important to always consider the first
    # disk for segment, since elbows can result in a discontinuous width profile
    # and glyph export considers the first vertex for the per-segment widths (W entry)
    path = []
    for seg in segs[:-1]:
        path = path + seg[:-1]
    path = path + segs[-1]
    return path

cfg = config.cfg

cfg.use_stroke_masks = False
cfg.align_deprecated = False

def debug_print(s):
    if cfg.verbose:
        print(s)

BID = fs.BID

class Junction:
    ''' Generic junction class'''
    def __init__(self, kind): #**kwargs):
        self.kind = kind
        self.forks = []
        self.C = set()
        self.data = {}
        self.status = 'ok'
        self.segment_ids = set()
        self.disqualified_ids = set()
        self.branches = []
        self.alpha = [] # Good continuation values for topological junctions

    @staticmethod
    def is_feasible(**args):
        ''' Implements constraints for junction validity'''
        return True

    def rasterize_pre(self, rast, output={}):
        ''' Rasterize segments before adjustments produced by junction'''
        Sd = rast.Sd
        # Get paths for segments
        imdraw = rast.create_image()
        paths = rast.Sd.paths
        stroke_paths = paths.get_stroke_paths_for_branches(Sd, self.branches) #self.segment_ids)
        for path in stroke_paths:
            rast.draw_path_segment(imdraw, path, output)
        # Draw disqualified segments
        for sid in self.disqualified_ids:
            rast.draw_path_segment(imdraw, paths.segments[sid], output)
        return np.array(imdraw[0])

    def get_junction_disks(self, Sd):
        stroke_paths = Sd.paths.get_stroke_paths_for_segments(Sd, self.segment_ids)
        disks = set()
        for path in stroke_paths:
            for p in path:
                disks.add(p.n)
        return disks

    def rasterize(self, rast, paths, output={}):
        ''' Rasterize segments after adjustments, returns also the stroke paths'''

        Sd = rast.Sd
        # Get paths for segments
        imdraw = rast.create_image()

        stroke_paths = paths.get_stroke_paths_for_segments(Sd, self.segment_ids, merge=False)
        for segs in stroke_paths:
            rast.draw_path_segments(imdraw, segs, output)
        return np.array(imdraw[0]), [segments_to_path(segs) for segs in stroke_paths]

    def concavity_outline_segments(self, rast, C, mask_image=None):
        ''' Get outline segments near conavity'''
        Sd = rast.Sd
        points = Sd.fskel.flat_shape.flat
        disks  = Sd.MA.graph['disks']
        segments = []
        normals = []
        def add_segment(inds):
            if not inds:
                return
            P = points[:,inds]
            N = fskel.normals[:,inds]
            if mask_image is not None:
                I = rast.get_subsegment_indices_in_area(mask_image, P.T)
            else:
                I = range(len(inds)) #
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

    def concavity_areas(self, rast, C, mask_image=None):
        ''' Get outline segments near conavity'''
        Sd = rast.Sd
        features = Sd.features

        # Always consider also concavities if present
        segments = []
        for c in C:
            f = features[c]
            P = np.hstack([f.support[0][:,::-1], f.contact, f.support[1]])
            segments.append(P)

        return segments

    def apply(self, Sd, pie, C, branch_saliency, splits, output={}):
        pass

    # Topological junction specific
    def smoothness(self):
        ''' Smoothness measure based on good continuation (depends on junction type)'''
        if self.alpha:
            #return np.prod(self.alpha)
            #return np.min(self.alpha)
            #return hmean(self.alpha)
            return gmean(self.alpha)
            # return np.mean(self.alpha)
        return 0

    # T-junction specific (overridden in T_Junction)
    def width_disparity(self, Sd, pie):
        return 1.

    def split_score(self, Sd, pie, forkC):
        return 1.

    # This for L and null
    def L_null_term(self, Sd, pie, c):
        return 1.

def concavity_disk_radii(Sd, fork, c):
    return Sd.features[c].r*3, Sd.disks[fork].r

class NullJunction(Junction):
    def __init__(self):
        super().__init__('null')

    def apply(self, Sd, pie, C, branch_saliency, splits, output={}):
        fork = pie.fork

        I = np.argsort(branch_saliency)
        branches = [pie.incident_branches[i] for i in I]
        other_branches = branches[1:]  # [branches[i] for i in I[1:]]
        self.branches = other_branches

        paths = Sd.paths.copy()
        segments = [paths.get_branch_segment(Sd, branch) for branch in branches]

        self.disqualified_ids |= set(paths.get_segment_id_hierarchy(Sd, segments[0]))

        self.segment_ids = paths.connect_segments(segments[1], segments[2])
        paths.disqualify_hierarchy(segments[0], self.disqualified_ids)

        return paths

    def L_null_term(self, Sd, pie, c):
        if c is None:
            return 1.
        fork = pie.fork
        rc, rf = concavity_disk_radii(Sd, pie.fork, c)
        return rc / (rc + rf)

class BluntTip(Junction):
    def __init__(self):
        super().__init__('blunt')

    def apply(self, Sd, pie, C, branch_saliency, splits, output={}):
        fork = pie.fork
        disks = Sd.disks

        self.forks = [fork]

        I = np.argsort(branch_saliency)[::-1]
        branches = [pie.incident_branches[i] for i in I]
        branch = branches[0]
        disqualified_branches = branches[1:]  # [branches[i] for i in I[1:]]

        self.branches = [branch]

        paths = Sd.paths.copy()

        segments = [paths.get_branch_segment(Sd, branch) for branch in branches]
        self.disqualified_ids |= paths.get_segment_id_hierarchy(Sd, segments[1])
        self.disqualified_ids |= paths.get_segment_id_hierarchy(Sd, segments[2])

        try:
            tip, r = get_tip_and_radius(Sd, disks[fork].center, self.disqualified_ids, output)
        except (IndexError, AssertionError):
            # We have a loop
            print("Loop or similar for blunt tip")
            # pprint(Sd.glyph_data)
            return None
        seg = segments[0]
        seg[0].r = min(r, disks[fork].r) # avoids creating "huge" circles
        seg[0].p = tip

        self.segment_ids.add(paths.set_segment(seg))
        paths.disqualify_hierarchy(seg, self.disqualified_ids)

        return paths

def saliency_below_lower_bound(saliency):
    # Lower saliency bound (except for root) (disabled)
    for sal in saliency:
        if sal < cfg.lower_branch_saliency_bound:
            return True
    return False


def segment_tangent_at(Sd, segment, ind):
    n = len(segment)
    T = []
    window = 1
    for o in range(0, window):
        i = ind + o
        if i + 1 < n:
            t = geom.normalize(segment[i+1].p - segment[i].p)
            T.append(t)
        i = ind - o
        if i - 1 >= 0:
            t = geom.normalize(segment[i].p - segment[i-1].p)
            T.append(t)
    return geom.normalize(np.mean(T, axis=0))


class L_Junction(Junction):
    def __init__(self, c):
        super().__init__('elbow')
        self.c = c

    @staticmethod
    def is_feasible(Sd, pie, C, c, branch_saliency):
        root = pie.get_feature_opposite_branch(c)
        if root is None:
            #self.set_status('no root')
            return False
        # Root alignment (testing deprecation)
        # Required for: Cases where only an elbow exists and it has greater cover than
        # blunt and null
        if 'align' not in cfg.remove_terms and not cfg.align_deprecated:
            if not is_root_aligned(Sd, root, C, c):
                #self.set_status('not aligned')
                return False

        # Lower saliency bound (except for root)
        if saliency_below_lower_bound([s for s, b in zip(branch_saliency, pie.incident_branches)
                                       # ]): Considering also root will break in many cases.
                                       if fs.branch_key(b) != fs.branch_key(root)]):
            #self.set_status('lower saliency bound')
            return False

        # Curvature radius - this is totally ad-hoc but seems to work in most cases.
        # Would be nice to find in the literature a medial-axis based measure of "cornerness"
        rc = Sd.features[c].r
        rf = Sd.disks[pie.fork].r
        theta = Sd.fskel.feature_tangent_angle(c)
        if rc > np.cos(theta/2)*(rf/2): # See Kegger B and Impact R where /2 is necessary.
            return False
        return True

    def apply(self, Sd, pie, C, branch_saliency, splits, output={}):
        fork = pie.fork
        c = self.c
        self.C = set([c])
        disks = Sd.disks
        MA = Sd.MA
        cpos = Sd.fskel.feature_point(c)

        self.forks = [fork]

        branches = pie.incident_branches
        root_branch = pie.get_feature_opposite_branch(c)
        other_branches = [branch for branch in branches if fs.branch_key(branch) != fs.branch_key(root_branch)]
        branches = other_branches + [root_branch]

        self.branches = other_branches
        self.branch = root_branch
        self.root_branch = root_branch

        paths = Sd.paths.copy()

        segments = [paths.get_branch_segment(Sd, branch) for branch in branches]

        tip_node = root_branch[-1]

        ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(
            Sd, segments[0], [c]
        )
        ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(
            Sd, segments[1], [c]
        )


        # tl = segment_tangent_at(Sd, segments[0], len(ligl))
        # tr = segment_tangent_at(Sd, segments[1], len(ligr))

        self.disqualified_ids = paths.get_segment_id_hierarchy(Sd, segments[-1])
        protruding_root = False
        Tjun = Sd.find_tip_T_junction(root_branch)
        if Tjun is not None: #is_protruding_branch(Sd, root_branch): # An elbow can be "nested" with a T-junction
            r = np.min([disks[n].r for n in root_branch])

            res, ins = True, disks[root_branch[-1]].center
            tips = [disks[root_branch[-1]].center]
            mid_points = [ins, ins]
            protruding_root = True
            self.cut_segments = [(cpos, Sd.feature_point(c)) for c in Tjun.C]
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
                    return None #invalid_junction('elb_loop')

                # Fit segment to tips
                try:
                    tips = fit_end_segment(Sd, self.disqualified_ids)
                except (IndexError, AssertionError):
                    print("Loop or similar for L-junction")
                    # pprint(Sd.glyph_data)
                    return None
                mid_points = [(cpos + p) / 2 for p in tips]
                if geom.distance(mid_points[1], pl) < geom.distance(mid_points[0], pl):
                    mid_points = mid_points[::-1]
                endr = disks[root_branch[-1]].r
                self.cut_segments = [(cpos, endp + geom.normalize(endp - cpos)*endr) for endp in tips]
            else:
                # terminal root case, assume two points for next stage
                mid_points = [(cpos + disks[root_branch[-1]].center) / 2] * 2
                tips = [disks[root_branch[-1]].center]
                endr = disks[root_branch[-1]].r
                self.cut_segments = [(cpos, endp + geom.normalize(endp - cpos)*endr) for endp in tips]

            if len(mid_points) != 2:
                brk()

            # The midpoints are not guaranteed to be ordered alike the tangent origins
            mid = (mid_points[0] + mid_points[1])/2
            if geom.left_of(mid_points[0], cpos, mid) != geom.left_of(pl, cpos, mid):
                mid_points = mid_points[::-1]
            # Find ray intersection
            ttl = mid_points[0] - pl
            ttr = mid_points[1] - pr
            ang = geom.degrees(abs(geom.angle_between(ttl, ttr)))

            #if pie.fork == 381:
            #    brk()
            if ang < 20 or ang > 160: #geom.angle_between(ttl, ttr) > geom.radians(10) or
                res, ins = geom.ray_intersection(pl, pl + tl*10, pr, pr + tr*10)
            else:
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
            output['pl'] = pl
            output['pr'] = pr
            output['tl'] = tl
            output['tr'] = tr
            output['ins'] = ins


            # Perform adjustments
            if ligl:
                segments[0][: len(ligl)] = straighten_segment(segments[0][: len(ligl)])
            # If we have a loop, make sure we modify the same segment on both sides (E.g. BSTHebrew S)
            if segments[0][0].n == segments[0][-1].n:
                segments[1] = segments[0][::-1]
            if ligr:
                segments[1][: len(ligr)] = straighten_segment(segments[1][: len(ligr)])

            #self.segment_ids.add( paths.set_segment(segments[0]) )
            #self.segment_ids.add( paths.set_segment(segments[1]) )
            self.segment_ids = paths.connect_segments(segments[0], segments[1])

            paths.disqualify_hierarchy(segments[0], self.disqualified_ids)

            # "fake" tangents for good continuation
            output['ttl'] = geom.normalize(ins - pl)
            output['ttr'] = geom.normalize(ins - pr)


            debug_hermite_pair_l = lambda: fs.debug_hermite_pair(Sd, ((pl, tl), (ins, output['ttl'])))
            debug_hermite_pair_r = lambda: fs.debug_hermite_pair(Sd, ((pr, tr), (ins, output['ttr'])))

            #alpha_l = fs.hermite_association(Sd, pl, tl, ins, output['ttl'], geom.distance(pl, ins))
            #alpha_r = fs.hermite_association(Sd, pr, tr, ins, output['ttr'], geom.distance(pr, ins))
            ppl = ins #segments[0][1].p #ins
            ppr = ins #segments[1][1].p #ins

            alpha_l = fs.hermite_association(Sd, pl, tl, ppl, output['ttl'], geom.distance(pl, ppl))
            alpha_r = fs.hermite_association(Sd, pr, tr, ppr, output['ttr'], geom.distance(pr, ppr))

            self.alpha = [alpha_l, alpha_r]

        return paths

    # def apply(self, Sd, pie, C, branch_saliency, splits, output={}):
    #     fork = pie.fork
    #     c = self.c
    #     self.C = set([c])
    #     disks = Sd.disks
    #     MA = Sd.MA
    #     cpos = Sd.fskel.feature_point(c)

    #     self.forks = [fork]

    #     branches = pie.incident_branches
    #     root_branch = pie.get_feature_opposite_branch(c)
    #     other_branches = [branch for branch in branches if fs.branch_key(branch) != fs.branch_key(root_branch)]
    #     branches = other_branches + [root_branch]

    #     self.branches = other_branches
    #     self.branch = root_branch
    #     self.root_branch = root_branch

    #     paths = Sd.paths.copy()

    #     segments = [paths.get_branch_segment(Sd, branch) for branch in branches]

    #     tip_node = root_branch[-1]

    #     ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(
    #         Sd, segments[0], [c]
    #     )
    #     ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(
    #         Sd, segments[1], [c]
    #     )

    #     self.disqualified_ids = paths.get_segment_id_hierarchy(Sd, segments[-1])
    #     protruding_root = False
    #     Tjun = Sd.find_tip_T_junction(root_branch)
    #     if Tjun is not None: #is_protruding_branch(Sd, root_branch): # An elbow can be "nested" with a T-junction
    #         r = np.min([disks[n].r for n in root_branch])

    #         res, ins = True, disks[root_branch[-1]].center
    #         tips = [disks[root_branch[-1]].center]
    #         mid_points = [ins, ins]
    #         protruding_root = True
    #         self.cut_segments = [(cpos, Sd.feature_point(c)) for c in Tjun.C]
    #     else:
    #         # Otherwise use intersection


    #         if MA.degree(root_branch[-1]) > 1:
    #             # branching case
    #             blunt_branches = [
    #                 br
    #                 for br in Sd.fork_incident_branches(root_branch[-1])
    #                 if BID(br) != BID(root_branch)
    #             ]

    #             # Loop case, invalid
    #             if len(blunt_branches) < 2:
    #                 return None #invalid_junction('elb_loop')

    #             # Fit segment to tips
    #             try:
    #                 tips = fit_end_segment(Sd, self.disqualified_ids)
    #             except (IndexError, AssertionError):
    #                 print("Loop or similar for L-junction")
    #                 pprint(Sd.glyph_data)
    #                 return None
    #             mid_points = [(cpos + p) / 2 for p in tips]
    #             if geom.distance(mid_points[1], pl) < geom.distance(mid_points[0], pl):
    #                 mid_points = mid_points[::-1]
    #             endr = disks[root_branch[-1]].r
    #             self.cut_segments = [(cpos, endp + geom.normalize(endp - cpos)*endr) for endp in tips]
    #         else:
    #             # terminal root case, assume two points for next stage
    #             mid_points = [(cpos + disks[root_branch[-1]].center) / 2] * 2
    #             tips = [disks[root_branch[-1]].center]
    #             endr = disks[root_branch[-1]].r
    #             self.cut_segments = [(cpos, endp + geom.normalize(endp - cpos)*endr) for endp in tips]

    #         # Find tangents that maximise alignment with tangents at concavity
    #         ctl, ctr = Sd.fskel.feature_tangents[c]
    #         if np.dot(ctl, tr) > np.dot(ctl, tl):
    #             ctl, ctr = ctr, ctl
    #         # tangent covers for branches
    #         Tl = [tl]
    #         Tr = [tr]
    #         if len(nonligl) > 1:
    #             Tl += tangent_cover(np.array([p.p for p in segments[0]]).T, Sd.fskel.get_sleeve_tolerance())
    #         if len(nonligr) > 1:
    #             Tr += tangent_cover(np.array([p.p for p in segments[1]]).T, Sd.fskel.get_sleeve_tolerance())
    #         alignl = [np.dot(t, ctl) for t in Tl]
    #         alignr = [np.dot(t, ctr) for t in Tr]
    #         ttl = Tl[np.argmax(alignl)]
    #         ttr = Tr[np.argmax(alignr)]

    #         # Find ray intersection
    #         #brk()
    #         res, ins = geom.ray_intersection(pl, pl-ttl, pr, pr-ttr)
    #         r = None

    #         # if res:
    #         #     output['hpl'] = (pl, tl)
    #         #     output['hpr'] = (pr, tr)
    #         #     output['tips'] = tips
    #         #     output['mid_points'] = mid_points
    #         #     output['ins'] = ins

    #     if not res:
    #         return None

    #     if res: # We have an intersection
    #         segments[0][0].p = ins
    #         segments[1][0].p = ins

    #         if True: #not protruding_root:
    #             # Normal case,
    #             segments[0][0].r = nonligl[0].r
    #             segments[1][0].r = nonligr[0].r
    #         else:
    #             # TODO: check deprecation
    #             segments[0][0].r = r
    #             segments[1][0].r = r

    #         output['rl'] = nonligl[0].r
    #         output['rr'] = nonligr[0].r
    #         output['pl'] = pl
    #         output['pr'] = pr
    #         output['tl'] = tl
    #         output['tr'] = tr
    #         output['ins'] = ins


    #         # Perform adjustments
    #         if ligl:
    #             segments[0][: len(ligl)] = straighten_segment(segments[0][: len(ligl)])
    #         # If we have a loop, make sure we modify the same segment on both sides (E.g. BSTHebrew S)
    #         if segments[0][0].n == segments[0][-1].n:
    #             segments[1] = segments[0][::-1]
    #         if ligr:
    #             segments[1][: len(ligr)] = straighten_segment(segments[1][: len(ligr)])

    #         self.segment_ids.add( paths.set_segment(segments[0]) )
    #         self.segment_ids.add( paths.set_segment(segments[1]) )

    #         paths.disqualify_hierarchy(segments[0], self.disqualified_ids)

    #         # "fake" tangents for good continuation
    #         output['ttl'] = geom.normalize(ins - pl)
    #         output['ttr'] = geom.normalize(ins - pr)

    #         alpha_l = fs.hermite_association(Sd, pl, tl, ins, output['ttl'], geom.distance(pl, ins))
    #         alpha_r = fs.hermite_association(Sd, pr, tr, ins, output['ttr'], geom.distance(pr, ins))
    #         self.alpha = [alpha_l, alpha_r]

    #     return paths


    def L_null_term(self, Sd, pie, c):
        if c is None:
            return 1.
        fork = pie.fork
        rc, rf = concavity_disk_radii(Sd, pie.fork, c)
        return 1. - rc / (rc + rf)


class Y_Junction_branching(Junction):
    def __init__(self, side, c):
        self.side = side
        self.c = c
        self.subtype = 'T'
        super().__init__('Y')

    @staticmethod
    def is_feasible(Sd, pie, C, c, branch_saliency):
        root = pie.get_feature_opposite_branch(c)
        if root is None:
            #self.set_status('no root')
            return False

        # Root alignment (testing deprecation)
        # Required for: Cases where only an elbow exists and it has greater cover than
        # blunt and null
        # if 'align' not in cfg.remove_terms and not cfg.align_deprecated:
        #    if not is_root_aligned(Sd, root, C, c):
        #        #self.set_status('not aligned')
        #        return False

        # Lower saliency bound
        if saliency_below_lower_bound(branch_saliency):
            #self.set_status('lower saliency bound')
            return False

        # Root must be salient
        if (fs.branch_saliency(Sd, root) < cfg.branch_saliency_thresh):
            #self.set_status('root not salient')
            return False
        return True

    def apply(self, Sd, pie, C, branch_saliency, splits, output={}):
        fork = pie.fork
        disks = Sd.disks
        c = self.c
        self.C = set([c])
        self.forks = [fork]

        branches = pie.incident_branches
        root_branch = pie.get_feature_opposite_branch(c)
        other_branches = [branch for branch in branches if fs.branch_key(branch) != fs.branch_key(root_branch)]
        branches = other_branches + [root_branch]

        self.branch = root_branch
        self.root_branch = root_branch
        self.branches = branches

        paths = Sd.paths.copy()

        segments = [paths.get_branch_segment(Sd, branch) for branch in branches]

        tip_node = root_branch[-1]

        consider_fork = True
        root_seg = segments[2]
        other_segs = segments[:2]

        side = self.side
        other = int(not side)

        self.protruding_branch = other_branches[other]
        self.split = None
        for split in splits:
            if fs.branch_key(split.protruding) == fs.branch_key(self.protruding_branch):
                self.split = split
                break

        self.host_branches = [root_branch, other_branches[side]]

        protC = [c]
        protChost = [c] # C # C will "break" with Adobe Hebrew Bold,"מ"

        host_seg, host_root, alpha1, r_factor = adjust_continuous_segments(Sd,
                                                                  other_segs[side], root_seg, protChost, protChost, #C
                                                                  consider_forks_l=consider_fork,
                                                                  consider_forks_r=consider_fork,
                                                                  output=output #['host']
        )  # forkC)

        always_multitrace = False
        if always_multitrace:
            # TODO deprecate me
            protruding_seg, protruding_root, alpha2, _ = adjust_continuous_segments( Sd,
                                                                                     other_segs[other], root_seg, protC, protC, #C,
                                                                    concavity_tangents=[], #tangents[i], None],
                                                                    consider_forks_r=consider_fork,
                                                                        output=output,
                                                                        shorten_root=True)
        else:
            #brk()
            # protruding_seg, alpha2 = adjust_incident_Y(Sd, other_segs[other],
            #                                             root_seg, protC, protC, #C, #, end_radius=min_r,
            #                                             output=output, consider_forks_r=consider_fork) #['prot'])
            host_merged = merge_segment_pair(root_seg, other_segs[side])
            protruding_seg = adjust_incident_segment(Sd, other_segs[other], protC, host_merged, output=output)
            alpha2 = 0

        if ((not Sd.is_branch_crossing(root_branch)) and
                (not Sd.is_branch_protruding_from_crossing(other_branches[side]))):
            self.segment_ids |= paths.connect_segments(host_root, host_seg)
        else:
            self.segment_ids.add(paths.set_segment(host_seg))
            self.segment_ids.add(paths.set_segment(host_root))

        if always_multitrace:
            paths.multitrace_branch(root_branch)
            self.segment_ids |= paths.connect_segments(protruding_root, protruding_seg)
            paths.singletrace_branches([root_branch])
        else:
            self.segment_ids.add(paths.set_segment(protruding_seg))

        self.alpha = [alpha1] #, alpha2] Old London A where adding second does not work
        self.r_factor = r_factor
        return paths

    def width_disparity(self, Sd, pie):
        return self.r_factor


class T_Junction(Junction):
    def __init__(self, split, c):
        super().__init__('T')
        self.protruding_segments = set()
        self.host_segments = set()
        self.mask = None
        self.split = split
        self.c = c

    @staticmethod
    def is_feasible(Sd, pie, C, c, branch_saliency, split):
        # Lower saliency bound
        if saliency_below_lower_bound([s for s, b in zip(branch_saliency, pie.incident_branches)
                                       if fs.branch_key(b) not in Sd.collapsed.compound_branches]):
            #self.set_status('lower saliency bound')
            return False

        # # Lower saliency bound
        # if not spl.is_split_compound(split):
        #     if saliency_below_lower_bound(branch_saliency):
        #         #self.set_status('lower saliency bound')
        #         return False

        return True

    def depr_rasterize(self, rast, paths, output={}):
        ''' Cutom rasterization for T-junction since we mask the protruding path'''
        Sd = rast.Sd
        # Get paths for segments
        imdraw = rast.create_image()
        protruding_paths  = paths.get_stroke_paths_for_branches(Sd, [self.protruding_branch])
        for path in protruding_paths:
            rast.draw_path_segment(imdraw, path, output)
        # mask the protruding path (mask is created in parse)
        rast.draw_polygon(imdraw, self.mask, color=0)
        # host paths
        host_paths  = paths.get_stroke_paths_for_branches(Sd, self.host_branches)
        for path in host_paths:
            rast.draw_path_segment(imdraw, path, output)
        return np.array(imdraw[0]), host_paths + protruding_paths

    def apply(self, Sd, pie, C, branch_saliency, splits, output={}):
        fork = pie.fork
        split = self.split
        a, b = split.C
        self.C = set([a, b])
        self.forks = [fork]

        protruding_branch = split.branches[0]
        branches = pie.incident_branches
        host_branches = [
            branch for branch in branches if fs.branch_key(branch) != fs.branch_key(protruding_branch)]
        branches = host_branches + [protruding_branch]
        self.branches = branches

        self.host_branches = host_branches
        self.protruding_branch = protruding_branch
        self.branch = protruding_branch

        paths = Sd.paths.copy()

        segments = [paths.get_branch_segment(Sd, branch) for branch in branches]

        host_segs = segments[:2]

        forkC = C
        C = set([a, b])
        Cc = C
        # if not self.c in Cc:
        #    Cc = set([])

        if False: #len(forkC) == 2: # When this is a 'clear' T-junction consider also fork,
                            # this takes care of cases such as Apollo A (top right)
                            # actually not necessary if we always consider Y-junctions as "straight"
                            # Note also that considering the fork can break certain cases (e.g. Impact N) resulting
                            # in too high value of smoothness
            consider_fork = True #False #
        else:
            # Doing this for more complex concavity configs will break, e.g. Old London S, what is a good reason for FFL?
            consider_fork = False
        #if pie.fork == 1010:
        #    brk()
        host_l, host_r, alpha, r_factor = adjust_continuous_segments(Sd, *host_segs, Cc, Cc,
                                                       output=output,
                                                       consider_forks_l=consider_fork,
                                                       consider_forks_r=consider_fork)

        if (not Sd.is_branch_protruding_from_crossing(host_branches[0]) and
            not Sd.is_branch_protruding_from_crossing(host_branches[1])):
        # if True:
            self.host_segments = paths.connect_segments(host_l, host_r)
        else:
            self.host_segments = set([paths.set_segment(host_l), paths.set_segment(host_r)])

        host_merged = merge_segment_pair(host_l, host_r)
        protruding_tangent = []

        # Important to retrieve segment here since we may have adjusted it if it was a loop (a 9 for example)
        protruding_seg = paths.get_branch_segment(Sd, protruding_branch)
        protruding_seg = adjust_incident_segment(Sd,
                                                 protruding_seg,
                                                 C,
                                                 host_merged,
                                                 split,
                                                 output=output,
                                                 output_tangent=protruding_tangent) #['prot'])
        self.protruding_segments.add(paths.set_segment(protruding_seg))
        self.segment_ids = self.protruding_segments | self.host_segments

        # Create mask for rasterization to avoid "overshoot"
        direction = -protruding_tangent[0]
        self.mask = protruding_mask(protruding_seg[0].p, host_l, host_r, direction, protruding_seg[0].r)

        # RULE: Re-joining the protruding branch of a crossing with another branch, will create an ambiguos branch
        # See 'old-london-A-1' in test_svgs


        self.alpha = [alpha]
        self.r_factor = r_factor

        split_branch = split.protruding
        self._split_score = spl.split_score(Sd, split)
        return paths

    def width_disparity(self, Sd, pie):
        return self.r_factor

    def split_score(self, Sd, pie, forkC): #significance):
        score = spl.split_score(Sd, self.split)
        return score

        op = 0.
        for c in forkC:
            if pie.is_feature_in_opposite_sector(c, self.split.protruding):
                op = fs.concavity_significance(Sd, c, spl.split_midpoint(Sd, *self.split.C))*20000 #Sd.disks[pie.fork].r**2
                #brk()
                break
        return score * np.exp(-op)
        # trying to get rid of shape here, but this won't be sufficient
        # i = pie.get_opposite_sector(self.split.protruding)
        # return score + np.exp(-significance[i])

class Crossing(Junction):
    def __init__(self, forks, glue_nodes, C, branches, crossing_path, data):
        super().__init__('crossing')
        self.forks = forks
        self.glue_nodes = glue_nodes
        self.C = C
        self.branches = branches
        self.crossing_path = crossing_path
        self.data = data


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

def is_protruding_branch(Sd, branch):
    """ Return true if protruding branch (in opposite direction) of a T or YT-junction"""
    return Sd.find_tip_T_junction(branch) is not None
#endf

def is_topological(jun):
    return jun.kind == "T" or jun.kind == "Y" or jun.kind == "crossing"

def is_t_type(jun):
    return jun.kind == "T"  # or (jun.kind=='Y' and jun.data['subtype']=='T')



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


def normalize_weights(w):
    w = np.array(w)
    return w / np.sum(w)

def merge_segment_pair(s1, s2):
    return s1[::-1][:-1] + s2

def is_root_aligned(Sd, root_branch, forkC, c):
    # if np.dot(fs.branch_protruding_direction(Sd, root_branch, forkC), -Sd.fskel.feature_bisector(c)) < 0:
    #     return False
    # return True

    # This does not work (e.g. see Impact M )
    d = fs.branch_protruding_direction(Sd, root_branch, [c])
    if np.dot(d, -Sd.fskel.feature_bisector(c)) < 0:
        return False
    #if abs(geom.angle_between(d, -Sd.fskel.feature_bisector(c))) > geom.radians(60):
    #    return False

    return True


def branch_fully_covered(branch, nodes):
    return not set(branch) - set(nodes)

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

    ligl, nonligl, pl, tl = Sd.paths.get_ligature_and_hermite_point(Sd, seg_left, C_left, consider_forks=consider_forks_l)
    ligr, nonligr, pr, tr = Sd.paths.get_ligature_and_hermite_point(Sd, seg_right, C_right, consider_forks=consider_forks_r)
    output_tangents.append((tl, tr))


    full_ligatures[0] = len(nonligl) < 2
    full_ligatures[1] = len(nonligr) < 2

    branch_association = fs.hermite_association(Sd, pl, tl, pr, tr, geom.distance(pl, pr))

    def debug_hermite_pair():
        fs.debug_hermite_pair(Sd, ((pl, tl), (pr, tr)))

    # brk()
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
    fork = seg_left[0].n
    sigma = disks[fork].r
    r_factor = np.exp(-0.5*(r1 - (r1 + r2)/2)**2 / (sigma**2)) * np.exp(-0.5*(r2 - (r1 + r2)/2)**2 / (sigma**2))
    # r_factor = min(r1, r2)/max(r1, r2)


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
        #r = nonligl[0].r
        if ligl:
            r = np.min([p.r for p in ligl] + [p.r for p in ligr])
        else:
            r = nonligl[0].r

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
    lig, nonlig, pt, t = Sd.paths.get_ligature_and_hermite_point(Sd, seg, C)
    output_tangent.append(t)

    if not lig:
        lig = nonlig[:2]

    # output['lig'] = lig
    # output['nonlig'] = nonlig
    # output['hp'] = (p, t)
    intersections = []
    for a, b in zip(opposite_seg, opposite_seg[1:]):
        res, ins = geom.ray_segment_intersection(pt, pt - t * 10, a.p, b.p)
        if res:
            intersections.append(ins)
    # Where is this necessary?
    # workaround, find closest line intersection
    # if not intersections:
    #     # print('No segment intersections')

    #     # return None

    #     debug_print("No segment intersections, searching for closest line intersection")
    #     dists = []
    #     for a, b in zip(opposite_seg, opposite_seg[1:]):
    #         res, ins = geom.ray_line_intersection(pt, pt - t * 10, a.p, b.p)
    #         if res:
    #             intersections.append(ins)
    #             dists.append(geom.point_segment_distance(ins, a.p, b.p))
    #     if intersections:
    #         intersections = [intersections[np.argmin(dists)]]

    path = [seg]
    seg = copy.deepcopy(seg)
    no_intersections = False
    if not intersections:
        intersections = [p.p for p in opposite_seg]
        no_intersections = True
    if intersections:
        # d = [geom.distance(ins, pt) for ins in intersections]
        #d = [geom.distance(ins, seg[0].p) for ins in intersections]
        if no_intersections:
            # If there are no intersections consider the closest point to line (this is for corner like features)
            d = [geom.point_line_distance(ins, pt, pt + t*10) for ins in intersections]
        else:
            d = [geom.distance(ins, seg[0].p) for ins in intersections]
        ins = intersections[np.argmin(d)]
        r = nonlig[0].r

        # if seg[0].n==619:
        #    brk()
        # pts = [p for p in lig] # + [nonlig[0]]
        # radii = [p.r for p in pts]
        # i = np.argmin(radii)
        # d1 = geom.distance(pt, pts[i].p)
        # d2 = geom.distance(pt, ins)
        # r = radii[-1] + (radii[i] - radii[-1])*(d2 / d1)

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
        Pgap = [np.array(p.p) for p in seg[:len(lig)] ]
        Rgap = [p.r for p in seg[:len(lig)] ]
        #Pgap = []
        #Rgap = []

    add_adjustment(output, lig, [], nonlig, [], [], (pt, t), (seg[0].p, t), path, Pgap, Rgap)

    output['r'] = seg[0].r

    return seg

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
