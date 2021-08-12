#!/usr/bin/env python3
from importlib import reload
from pprint import pprint
import copy
from collections import namedtuple, defaultdict
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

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

import strokestyles.feature_skeleton as fs
import strokestyles.debug_plot as dp
import strokestyles.junctions as jn
import strokestyles.config as config
cfg = config.cfg

def debug_print(s):
    if cfg.verbose:
        print(s)

BID = fs.BID

def segment_to_branch_key(seg):
    return fs.branch_key([p.n for p in seg])


def segment_to_bid(seg):
    return BID([p.n for p in seg])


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


def branch_to_path(Sd, branch):
    disks = Sd.MA.graph["disks"]
    return [[disks[n].center, disks[n].r, n] for n in branch]


def sample_segment(seg, ds, smooth_k=0, get_derivatives=False):
    X = np.array([p.p for p in seg]).T
    X = np.vstack([X, [p.r for p in seg]])

    X = geom.uniform_sample(X, ds)

    # Uniform sample if we do not have sufficient points
    n = X.shape[1]
    if n < 4:
        X = geom.uniform_sample(X, geom.chord_length(X)/5)
        n = X.shape[1]

    # Quartic spline
    sk = n*smooth_k
    X = geom.smoothing_spline(0, X, ds=ds, der=[0,1,2,3], smooth_k=sk, degree=3) #
    # Positions and radii
    Pr = X[0]
    samples = [PathDisk(x[:2], x[2], None) for x in Pr.T]
    # Velocity and jerk
    if get_derivatives:
        return samples, X[1], X[2], X[3]
    return samples

def segments_to_polylines(segs):
    return [np.array([p.p for p in seg]).T for seg in segs]


class PathDisk:
    '''Adjusted disk of a stroke segment'''
    def __init__(self, p, r, n, w=1):
        self.p = p # center
        self.r = r # radius
        self.n = n # node in MA graph
        self.w = w # weight for smoothing

    def __repr__(self):
        return str((self.p, self.r, self.n, self.w))

class StrokeGraph:
    def __init__(self, Sd, branches):
        MA = Sd.MA
        disks = MA.graph["disks"]
        nodes = list(MA.nodes())
        self.cur_node = np.max(nodes)

        # actual stroke graph of adjusted branches (here referred to as segments)
        self.G = nx.Graph()  # nodes are indices in self.segments
        # branch_id -> {segment_ids}
        self.branch_to_segments = defaultdict(set)
        # segment_id -> branch_id
        self.segment_to_branch = {}
        # segment_id -> segment
        self.segments = []

        for i, branch in enumerate(branches):
            bid = BID(branch)
            seg = self.segment_from_branch(Sd, branch)
            self.G.add_node(i)
            self.segments.append(seg)
            self.branch_to_segments[bid].add(i)
            self.segment_to_branch[i] = bid

        # multitraced segments can have multiple entries in branch_to_segments
        self.multitraced = set()

        # Disqualified branches are linked to path segments
        self.disqualified = defaultdict(set)
        # Branches/segments already processed by junctions
        self.grouped = set()
        # grouped branches, directed to handle loops
        self.grouped_directed = set()

        # # Create single segments (no forks no junctions)
        # for n in Sd.fork_graph.nodes():
        #     if self.fork_graph.degree(n) == 0:
        #         branch = self.branches[n]
        #         self.set_segment(self.segment_from_branch(branch))

        self.disqualified_nodes = set()
        # All disqualified branches, by ID
        self.disqualified_branches = set()

        self.locked = False


    def copy(self):
        sg = copy.deepcopy(self)
        sg.locked = False
        return sg

    def lock(self):
        self.locked = False

    def unlock(self):
        self.locked = False

    def original_segment(self, Sd, seg):
        ''' Convert a segment to its original branch form'''
        branch = [p.n for p in seg]
        return self.segment_from_branch(Sd, branch)

    def is_segment_visited(self, seg):
        ''' Returns if a segment has been visited/adjuested by a labelled junction'''
        return segment_to_bid(seg) in self.grouped #self.branch_to_segments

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

    def is_segment_multitraced(self, seg):
        return segment_to_bid(seg) in self.multitraced

    def is_multitraced(self, seg_id):
        return self.segment_to_branch[seg_id] in self.multitraced

    def is_branch_multitraced(self, branch):
        return BID(branch) in self.multitraced

    def get_original_segments(self, segments):
        visited = set()
        segs = []
        for seg in segments:
            bid = segment_to_bid(seg)
            if bid in visited:
                continue
            if bid in self.branch_to_segments[bid]:
                segs.append(segments[self.branch_to_segment_id(bid)])
            else:
                segs.append(self.original_segment(seg))
            visited.add(bid)
        return segs

    def branch_to_segment_id(self, bid):
        ids = list(self.branch_to_segments[bid])
        return min(ids) #min(ids) # Important detail:
                    # Always return the first branch (before it was multitraced)

    def segment_id(self, seg):
        return self.branch_to_segment_id(segment_to_bid(seg))

    def set_segment(self, seg):
        """Adds or replaces a path segment"""
        assert(not self.locked)

        self.grouped_directed.add(segment_to_branch_key(seg))
        self.grouped.add(segment_to_bid(seg))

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
            sid = self.branch_to_segment_id(bid)  # list(self.branch_to_segments[bid])[-1]
            self.segments[sid] = seg

        self.segment_to_branch[sid] = bid
        return sid

    def connect(self, s1, s2):
        self.G.add_edge(s1, s2)

    def connect_segments(self, seg1, seg2):
        assert(not self.locked)
        s1 = self.set_segment(seg1)
        s2 = self.set_segment(seg2)
        if True: #s1 != s2:
            self.G.add_edge(s1, s2)
        return set([s1, s2])
        # else:
        #     brk()

    def connect_path(self, segs):
        assert(not self.locked)
        sids = [self.set_segment(seg) for seg in segs]
        for s1, s2 in zip(sids, sids[1:]):
            if True: #s1 != s2:
                self.G.add_edge(s1, s2)
        return set(sids)

    def segment_from_branch(self, Sd, branch):
        disks = Sd.MA.graph["disks"]
        return [PathDisk(disks[n].center, disks[n].r, n) for n in branch]

    def get_branch_segment(self, Sd, branch):
        bid = BID(branch)
        # if bid in self.multitraced or not BID(branch) in self.branch_to_segments:
        if not BID(branch) in self.branch_to_segments:
            # Note we ignore any modification applied to multitraced segments
            seg = self.segment_from_branch(Sd, branch)
            return seg

        seg = copy.deepcopy(self.segments[self.branch_to_segment_id(bid)])
        # reorient if necessary
        key = segment_to_branch_key(seg)
        if key != fs.branch_key(branch):
            seg = seg[::-1]
        if segment_to_branch_key(seg) != fs.branch_key(branch):
            pdb.set_trace()  # sanity check
        return seg

    def get_segment_hierarchy_for_branch(self, branch):
        bid = BID(branch)
        a = self.branch_to_segment_id(bid)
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

    def _reorient_first_segment(self, Sd, segs):
        # This is ugly, mainly to handle loop cases.
        # First find if we can link two segments unambiguously
        MA = Sd.MA
        seg = segs[0]
        a, b = seg[0].n, seg[-1].n
        next_ends = [segs[1][0].n, segs[1][-1].n]
        if b in next_ends and a not in next_ends:
            return seg
        if a in next_ends and b not in next_ends:
            return seg[::-1]
        # Should not be necessary, but consider terminals if the above did not work
        if MA.degree(seg[0].n)==1:
            return seg
        if MA.degree(seg[-1].n)==1:
            return seg[::-1]
        # Getting here means that there is an imbiguous "loop"
        # As a tricky example consider Times New Roman Bold "8"
        # Because of adjustments the ambiguous segment end-points will be adjusted
        # so find the closest pair
        seg2 = segs[1]
        options = [seg, seg[::-1], seg, seg[::-1]]
        next_segs = [seg2, seg2, seg2[::-1], seg2[::-1]]

        distances = [geom.distance(s1[-1].p, s2[0].p) for s1, s2 in zip(options, next_segs)]
        return options[np.argmin(distances)]

    def reorient_segments(self, Sd, segs, branch=None, stop_at_flexure=0, preferred_start_node=None):
        # First segment
        seg = segs[0]
        # preferred_start_node = None
        if branch is not None:
            if segment_to_branch_key(seg) != fs.branch_key(branch):
                seg = seg[::-1]
        # If specified, prefer a start node for the segment.
        # Necessary for some loop cases
        if preferred_start_node is not None:
            if seg[0].n != preferred_start_node:
                seg = seg[::-1]
        if len(segs) < 2:
            return [seg]

        def stop_cond(seg):
            if not stop_at_flexure:
                return False
            if seg[0].n in Sd.elbows:
                return True
            if stop_at_flexure > 1 and seg[0].n in Sd.null:
                return True
            return False

        # If no reference branch is given,
        # first search for a terminal, otherwise protruding branch, or finally simply
        # find a direction that is consistent with
        # the following segment
        if branch is None and preferred_start_node is None:
            seg = self._reorient_first_segment(Sd, segs)
            # a, b = seg[0].n, seg[-1].n
            # next_ends = [segs[1][0].n, segs[1][-1].n]
            # if b not in next_ends:
            #     seg = seg[::-1]

        oriented = [seg]
        for s1, s2 in zip(segs, segs[1:]):
            # TODO change loop above, need to take into account potentially reoriented segment
            s1 = oriented[-1]

            # Try to match endpoints
            if s2[0].n != seg[-1].n:
                s2 = s2[::-1]
                # With compound splits there can be a gap between endpoints
                # so always choose the closest
                if s2[0].n != seg[-1].n:
                    if (geom.distance(s2[-1].p, seg[-1].p) <
                        geom.distance(s2[0].p, seg[-1].p)):
                        s2 = s2[::-1]
            elif s2[0].n == s2[-1].n: # Loop case (e.g. gyddiup A)
                # Use angle heuristic to choose direction
                #brk()
                d1 = s1[-1].p - s1[-2].p
                if (abs(geom.angle_between(s2[-2].p - s2[-1].p, d1)) <
                    abs(geom.angle_between(s2[1].p - s2[0].p, d1))):
                    s2 = s2[::-1]

            seg = s2
            # if stop_at_null and (seg[0].n in self.Sd.flexures  or
            #                       seg[0].n in self.Sd.null):
            #     break
            if stop_cond(seg):
                break
            oriented.append(seg)
        return oriented

    def get_nodes_for_segment_ids(self, Sd, ids, disqualified=[]):
        nodes = set()
        visited = set()
        for s in ids:
            bid = self.segment_to_branch[s]
            nodes |= set(Sd.fskel.bid_to_branch[bid])
            if s in self.disqualified:
                for bid in self.disqualified[s]:
                    if not bid in visited:
                        disqualified.append(Sd.fskel.bid_to_branch[bid])
                        visited.add(bid)
                    nodes |= set(Sd.fskel.bid_to_branch[bid])
        return nodes

    def get_branch_segment_and_hierarchy(self, Sd, branch, output={}):
        ''' Returns a hierarchy of segments and the MA nodes traced by these.
        The hierarchy starts from the segment traced by the given branch.
        If the segment does not exist returns a dummy segment and the corresponding nodes.
        The nodes always cotain ones disualified by a juction that touched a segment'''
        bid = BID(branch)

        if not 'hierarchy' in output:
            output['hierarchy'] = []

        # Segment does not exist, create a dummy one and return
        if bid not in self.branch_to_segments:
            seg = self.segment_from_branch(Sd, branch)
            output['hierarchy'].append({
            'segs':[copy.deepcopy(seg)],
                'branches':[branch],
                'disqualified':[]})

            return [seg], set(branch)

        sid = self.branch_to_segment_id(bid)

        seg_ids = self.get_segment_hierarchy_for_branch(branch)
        nodes = set()
        segs = []
        for s in seg_ids:
            segs.append(copy.deepcopy(self.segments[s]))

        # Usually we terminate the hierarchy at any elbow
        segs = self.reorient_segments(Sd, segs, branch, stop_at_flexure=1)

        # But in the case of loops, we need to terminate early, otherwise the stroke
        # will be repeated twice which can lead to problems (Only in the case of smoothing).
        # (e.g. UnYetgul D, last blunt tip giving high cover)
        # A loop is esily detected once that path has been ordered, since it will begin and end with the same node
        # if segs[0][0].n == segs[-1][-1].n:
        #     brk()
        #     segs = self.reorient_segments(Sd, segs, branch, stop_at_flexure=2)

        # This also gives us any disqualified segment along the path
        disqualified = []
        nodes = self.get_nodes_for_segment_ids(Sd, seg_ids[: len(segs)], disqualified)

        output['hierarchy'].append({
            'segs':[copy.deepcopy(seg) for seg in segs],
            'branches':[Sd.fskel.bid_to_branch[segment_to_bid(seg)] for seg in segs],
            'disqualified':disqualified})

        return segs


    def multitrace_segment(self, seg):
        assert(not self.locked)
        self.multitraced.add(segment_to_bid(seg))

    def multitrace_branch(self, branch):
        assert(not self.locked)
        self.multitraced.add(BID(branch))

    def singletrace_segments(self, segs):
        assert(not self.locked)
        for seg in segs:
            bid = segment_to_bid(seg)
            if bid in self.multitraced:
                self.multitraced.remove(bid)

    def singletrace_branches(self, branches):
        assert(not self.locked)
        for branch in branches:
            bid = BID(branch)
            if bid in self.multitraced:
                self.multitraced.remove(bid)

    def get_segment_id_hierarchy(self, Sd, seg, visited=None):
        MA = Sd.MA
        sid = self.segment_id(seg)
        children = set()
        if visited is None:
            visited = set()
        visited.add(segment_to_bid(seg))
        if MA.degree(seg[-1].n) > 1:
            # Visit segments in hierarchy,
            # if not already visited
            # and not already processed
            for b in Sd.fork_incident_branches(seg[-1].n):
                bid = BID(b)
                if bid in visited:
                    continue
                visited.add(bid)
                child_seg = self.get_branch_segment(Sd, b)
                if self.is_segment_visited(child_seg):
                    continue
                children |= self.get_segment_id_hierarchy(Sd, self.get_branch_segment(Sd, b), visited)
        return set([sid]) | children

    def disqualify_hierarchy(self, seg, ids):
        assert(not self.locked)
        sid_owner = self.segment_id(seg)
        for sid in ids:
            s = self.segments[sid]
            self.disqualified[sid_owner].add(segment_to_bid(s))
            self.disqualified_nodes |= set([p.n for p in s])
            self.disqualified_branches.add(segment_to_bid(s))
            remove_node_safe(self.G, sid)

    def traverse_path_for_segment(self, Sd, seg):
        paths = self.get_stroke_paths_for_segments(Sd, [self.segment_id(seg)])
        if not paths:
            # brk()
            return seg
        # Get longest path if multiple are present (also should not happen)
        path = paths[np.argmax([len(path) for path in paths])]
        for i, p in enumerate(path):
            if p.n == seg[0].n:
                break
        if i > 0 and path[i-1].n == seg[1].n:
            path = path[:i][::-1]
        else:
            path = path[i:]
        return path

        segs = [seg]
        sid = self.segment_id(seg)
        visited = set([sid])
        def get_next_segment_oriented(seg, b):
            segb = self.segments[b]
            if segb[0].n == seg[-1].n:
                return segb
            if segb[-1].n == seg[-1].n:
                return segb[::-1]
            return []

        while True:
            segb = []
            for b in self.G.neighbors(sid):
                if b in visited:
                    continue
                segb = get_next_segment_oriented(seg, b)
                if segb:
                    visited.add(b)
                    break
            if not segb:
                break
            segs.append(segb)
            seg = segb

        return segments_to_path(segs)

    def disqualify(self, Sd, seg, branches, keep=[]):
        assert(not self.locked)
        # Branches that are part of a crossing cannot be disqualified
        # (In)sanity check. This is already done in traverse_without_topo_junctions
        # TODO assert.
        branches = [b for b in branches if not Sd.is_branch_protruding_from_crossing(b)]

        for br in branches:
            self.grouped_directed.add(fs.branch_key(br))
            self.grouped_directed.add(fs.branch_key(br[::-1]))

        sid = self.branch_to_segment_id(
            segment_to_bid(seg)
        )  # list(self.branch_to_segments[segment_to_bid(seg)])[0]
        for br in branches:
            self.disqualified[sid].add(BID(br))
            self.disqualified_nodes |= set(br)
            self.disqualified_branches.add(BID(br))
        self.disqualified_nodes -= set(keep)

        # Do not mark topological junction forks
        # as disqualified
        for br in branches:
            if br[0] in Sd.junction_map:
                for j in Sd.junction_map[br[0]]:
                    if jn.is_topological(j):
                        if br[0] in self.disqualified_nodes:
                            self.disqualified_nodes.remove(br[0])
                        break

        for br in branches:
            bid = BID(br)
            if bid in self.branch_to_segments:
                for sid in self.branch_to_segments[bid]:
                    self.discard_existing_segment(sid)

    def discard_existing_segment(self, sid):
        assert(not self.locked)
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
        MA = Sd.MA
        vpos = MA.graph["vpos"]
        branch = [p.n for p in segment]
        ligature_inds, non_ligature_inds = fs.ligature_and_non_ligature_segments(
            Sd, branch, C, consider_fork=consider_forks, get_indices=True
        )

        # if not ligature_inds:
        #    ligature_inds, non_ligature_inds = ligature_and_non_ligature_segments(self.Sd, branch, C, consider_fork=True, get_indices=True)

        # "College Semi condensed", "B"
        # if len(non_ligature_inds) < 2:
        #     non_ligature_inds = list(range(1, len(branch)))
        #     ligature_inds = [0]
        if len(ligature_inds) < 1:
            non_ligature_inds = list(range(1, len(branch)))
            ligature_inds = [0]

        if len(non_ligature_inds) <= 2:
            non_ligature_inds = [len(branch) - 1]  # list(range(1, len(branch)))
            ligature_inds = list(range(len(branch) - 1))
            # non_ligature_inds = list(range(len(branch))) #range(1, len(branch)))
            # ligature_inds = [0] #list(range(len(branch)-1))

        path = self.traverse_path_for_segment(Sd, segment)
        non_ligature_path = path[non_ligature_inds[0]:]

        ligature_subsegment = [segment[i] for i in ligature_inds]
        subsegment = [segment[i] for i in non_ligature_inds]

        # non_ligature_path was subsegment
        if len(non_ligature_path) > 2:
            P = np.array([p.p for p in non_ligature_path]).T
            T = tangent_cover(P, Sd.fskel.get_sleeve_tolerance(), False)
            p = P[:, 0]
            t = T[0]
        else:
            P = np.array([p.p for p in segment]).T
            t = geom.normalize(P[:,-1] - P[:,-2])
            #T = tangent_cover(P, self.Sd.fskel.get_sleeve_tolerance()/4, False)
            p = segment[-1].p  # P[:,0]

            #t = T[0]

        return ligature_subsegment, subsegment, p, t


    def draw_paths_plt(self, Sd, linewidth=3.0, alpha=1, only=set()):
        comps = list(connected_component_subgraphs(self.G))
        for i, comp in enumerate(comps):
            clr = plut.default_color(i)
            for si in comp.nodes():
                dp.draw_path_segment(
                    Sd, self.segments[si], clr, linewidth=linewidth, alpha=alpha
                )

    def debug_paths_plt(self, Sd, linewidth=2.0, alpha=1, only=set()):
        plt.clf()
        plut.figure(3, 3)
        Sd.draw_shape_and_skeleton(skel_alpha=0.25)
        self.draw_paths(linewidth, alpha, only)
        plut.show()

    def sort_nodes_top_left(self, Sd, candidate_nodes):
        MA = Sd.MA
        disks = MA.graph["disks"]
        pos = {n: disks[n].center for n in candidate_nodes}
        candidate_nodes = sorted(candidate_nodes, key=lambda n: pos[n][0] + pos[n][1])
        n = candidate_nodes[0]
        return n

    def get_stroke_paths_for_branches(self, Sd, branches):
        ''' Get paths for connected components that contain the branches'''
        segment_ids = set()
        for branch in branches:
            if BID(branch) in self.disqualified:
                continue
            segment_ids |= self.branch_to_segments[BID(branch)]
        return self.get_stroke_paths_for_segments(Sd, segment_ids)

    def get_stroke_paths_for_segments(self, Sd, segment_ids):
        ''' Get paths for connected components that contain the segment ids'''
        segment_ids = set(segment_ids)
        comps = list(connected_component_subgraphs(self.G))
        comp_nodes = [set(comp.nodes()) for comp in comps]
        return [self.stroke_path(Sd, self.find_path(Sd, comp)) for i, comp in enumerate(comps)
           if segment_ids & comp_nodes[i]]

    def find_path(self, Sd, comp, get_start_node=False):
        start_node = None
        if len(comp) == 1:
            path = [n for n in comp.nodes()]
            if get_start_node:
                return path, start_node
            return path


        ends = [n for n in comp.nodes() if comp.degree(n) == 1]
        notnext = set()

        if not ends:
            # There is a loop
            # Look for protruding branch of a T-junction
            start = None
            for sid in comp.nodes():
                seg = self.segments[sid]
                br = Sd.fskel.bid_to_branch[segment_to_bid(seg)]
                if (Sd.find_tip_T_junction(br) is not None or
                    Sd.find_tip_T_junction(br[::-1]) is not None):
                    start = sid
                    avoid_next = set()
                    break

            if start is None:
                # find top/left most start node
                # Try elbows first
                forks_to_elbowsegs = defaultdict(list)

                for sid in comp.nodes():
                    seg = self.segments[sid]
                    if seg[0].n in Sd.elbows: # or seg[-1].n in Sd.elbows:
                        forks_to_elbowsegs[seg[0].n].append(sid)
                    if seg[-1].n in Sd.elbows: # or seg[-1].n in Sd.elbows:
                        forks_to_elbowsegs[seg[-1].n].append(sid)

                if forks_to_elbowsegs:
                    start_node = self.sort_nodes_top_left(Sd, list(forks_to_elbowsegs.keys()))
                    sids = forks_to_elbowsegs[start_node]
                    segs = [self.segments[sid] for sid in sids]
                    segs = [seg if seg[0].n == start_node else seg[::-1] for seg in segs]
                    segs_order = [np.dot(geom.normalize(seg[1].p - seg[0].p), [0, 1]) for seg in segs]
                    start = sids[np.argmax(segs_order)]

                    avoid_next = set()
                    for sid in sids:
                        if sid != start:
                            avoid_next.add(sid)
                else:
                    # FIXME
                    nodes = defaultdict(list)
                    startnodes = list(comp.nodes())
                    for sid in startnodes:
                        seg = self.segments[sid]
                        nodes[seg[0].n].append(sid)
                        nodes[seg[-1].n].append(sid)
                    start_node = self.sort_nodes_top_left(Sd, list(nodes.keys()))
                    start = nodes[start_node][0]
                    avoid_next = set()
        else:
            start = ends[0]
            avoid_next = set()

        next = [sid for sid in comp.neighbors(start) if sid not in avoid_next][0]
        path = traverse_directed_nodes(comp, start, next)
        if get_start_node:
            return path, start_node
        return path

    def stroke_path(self, Sd, ids):
        segs = self.reorient_segments(Sd, [self.segments[sid] for sid in ids])
        return segments_to_path(segs)

    def path_with_replacements(self, Sd, segs, replacements=[]):
        ids = {segment_to_bid(seg): seg for seg in replacements}
        segs = [
            seg if not segment_to_bid(seg) in ids else ids[segment_to_bid(seg)]
            for seg in segs
        ]
        if cfg.rasterize_disjoint_segments:
            return segs
        segs = self.reorient_segments(Sd, segs)
        return segments_to_path(segs)

    def get_paths(self, Sd):
        comps = list(connected_component_subgraphs(self.G))
        paths = []

        for comp in comps:
            path, start_node = self.find_path(Sd, comp, get_start_node=True)
            segs = self.reorient_segments(Sd, [self.segments[sid] for sid in path], preferred_start_node=start_node)
            path = segments_to_path(segs)
            paths.append(path)
        return paths

    def get_piecewise_segments(self, Sd, path):
        segs = self.reorient_segments(Sd, [self.segments[sid] for sid in path])
        pieces = [[segs[0]]]
        for seg in segs[1:]:
            if (
                seg[0].n in Sd.elbows
            ):
                pieces.append([seg])
            else:
                pieces[-1].append(seg)
        return pieces

    def discard_glue_paths(self, Sd):
        ''' After segmentations, some paths can remain that only cover the multitraced branches of crossings
        and Y-junctions these should be removed to finalise segmentation'''
        comps = list(connected_component_subgraphs(self.G))
        discarded = set()
        for comp in comps:
            ids = list(comp.nodes())
            nodes = self.get_nodes_for_segment_ids(Sd, ids)
            if not nodes - Sd.crossing_glue:
                discarded |= set(ids)

        for n in self.G.nodes():
            if self.G.degree(n) == 0 and self.is_multitraced(n):
                discarded.add(n)

        debug_print("Discarding %d glue only segments" % (len(discarded)))
        for sid in discarded:
            remove_node_safe(self.G, sid)

    def get_scaffolds(self, Sd):
        comps = list(connected_component_subgraphs(self.G))
        scaffolds = []
        for i, comp in enumerate(comps):
            branches = []
            for s in comp.nodes():
                branch = Sd.fskel.bid_to_branch[self.segment_to_branch[s]]
                branches.append(list(branch))
                if s in self.disqualified:
                    for bd in self.disqualified[s]:
                        branches.append(list(Sd.fskel.bid_to_branch[bd]))
            scaffolds.append(branches)
        return scaffolds

    def draw_scaffold(self, Sd, linewidth=2.0, alpha=1, ioffset=1):
        comps = list(connected_component_subgraphs(self.G))
        if not comps:
            for i, branch in enumerate(Sd.branches):
                clr = plut.default_color(i + ioffset)
                dp.draw_branch(Sd, branch, clr, linewidth=linewidth)
            return

        for i, comp in enumerate(comps):
            clr = plut.default_color(i + ioffset)
            for s in comp.nodes():
                branch = Sd.fskel.bid_to_branch[self.segment_to_branch[s]]
                dp.draw_branch(Sd, branch, clr, linewidth=linewidth)
                if s in self.disqualified:
                    for bd in self.disqualified[s]:

                        dp.draw_branch(
                            Sd,
                            Sd.fskel.bid_to_branch[bd],
                            clr,
                            linewidth=linewidth,
                            linestyle=":",
                        )

    def draw_paths(self, Sd, linewidth=1.0, alpha=0.8, smooth=0, path_smooth=None, ioffset=0, color=None, strokecolor=None):
        from strokestyles.disk_rasterizer import DiskRasterizer

        rast = DiskRasterizer(Sd, raster_size=1024)
        inv_mat = np.linalg.inv(rast.mat)
        comps = list(connected_component_subgraphs(self.G))
        k = 0

        if strokecolor is None:
            strokecolor = 'k'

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
            for segs in pieces:
                # clr = plut.default_color(k)
                # k += 1
                # dp.draw_path_segments(self.Sd, segs, clr, linewidth=linewidth, alpha=alpha)
                # continue

                imd = rast.create_image()
                stroke_info = rast.draw_path_segment(
                        imd, segments_to_path(segs), smooth=path_smooth
                    )
                Ps.append(np.array([p.p for p in stroke_info['path']]).T)

                im = np.array(imd[0])
                ctrs = imaging.find_contours(im)
                if ctrs:
                    ctrs = geom.affine_mul(inv_mat, ctrs)
                if smooth > 0:
                    ctrs = [geom.gaussian_smooth_contour(P, smooth) for P in ctrs]
                    # ctrs = [geom.uniform_sample_spline(P, self.Sd.ds, smooth_k=smooth) for P in ctrs]
                plut.fill_shape(ctrs, clr, alpha=alpha)


            plut.stroke_shape(
                Ps, strokecolor, closed=False, linewidth=linewidth
            ) #np.array(clr) * 0.5

    def debug_paths(self, Sd, linewidth=2.0, alpha=1, smooth=0, only=set()):
        plt.clf()
        plut.figure(3, 3)
        Sd.draw_shape_and_skeleton(skel_alpha=0.25)
        self.draw_paths(Sd, linewidth, alpha, smooth)
        plut.show()

# endcls



def draw_adjusted_branch_path(Sd, branch_i, branch_j, adjust=True, CC=[]):
    ''' Draws the (optionally: adjust) path connecting branch_i to branch_j'''
    import strokestyles.junctions as jn
    branches = [branch_i] + Sd.branch_path(branch_i, branch_j)[1:-1] + [branch_j]
    segs = [Sd.paths.get_branch_segment(Sd, branch) for branch in branches]
    if not CC:

        C = (Sd.fork_concavities(branches[0][0]) |
             Sd.fork_concavities(branches[-1][0]))
        CC = [C, C]

    intermediate = segs[1:-1]
    seg_i, seg_j = segs[0], segs[-1]
    if adjust:
        seg_i, intermediate, seg_j, _, _ = jn.adjust_continuous_segments(Sd, seg_i,
                                                                      seg_j, *CC, intermediate_segments=intermediate)
        segs = [seg_i] + intermediate + [seg_j]
    for i, seg in enumerate(segs):
        # np.ones(3)*0.5
        draw_path_segment(Sd, seg, plut.default_color(i), linewidth=0, alpha=1, disk_color=dp.style.color_disk, disk_alpha=0.15, sample=False)
    for i, seg in enumerate(segs):
        draw_path_segment(Sd, seg, plut.default_color(i), linewidth=dp.style.lw_thick, alpha=1, disk_alpha=0.0, sample=False)


def debug_branch(Sd, branch):
    plt.cla()
    plut.figure(3, 3)
    Sd.fskel.draw_shape_and_skeleton()
    disks = Sd.MA.graph['disks']
    for n in branch:
        plut.fill_circle(disks[n].center, disks[n].r, "r", alpha=0.5)
    plut.stroke_poly(np.array([disks[n].center for n in branch]).T, "b", closed=False)
    plut.show()


def debug_path_segment_raw(Sd, path):
    plt.cla()
    plut.figure(3, 3)
    Sd.fskel.draw_shape_and_skeleton()
    for p in path:
        plut.fill_circle(p.p, p.r, "r", alpha=0.5)
    plut.stroke_poly(np.array([p.p for p in path]).T, "b", closed=False)
    plut.show()


def draw_path_segment(Sd, seg, clr, smooth=None, linewidth=1.0, disks=True, alpha=1,
                    disk_alpha=0.1, disk_color=None, sample=True):
    if smooth is None:
        smooth = cfg.path_sample_smooth
    if sample:
        seg = sample_segment(seg, Sd.ds, smooth)
    if disk_color is None:
        disk_color = dp.style.color_disk #clr
    if disks and disk_alpha>0:
        for p in seg:
            plut.stroke_circle(p.p, p.r, disk_color, linewidth=0.5, alpha=disk_alpha)
            #plut.fill_circle(p.p, p.r, disk_color, alpha=disk_alpha)

    if alpha > 0:
        #plut.stroke_poly(np.array([p.p for p in seg]).T, 'k', closed=False, alpha=alpha, linewidth=linewidth)
        plut.stroke_poly(np.array([p.p for p in seg]).T, clr, closed=False, alpha=alpha, linewidth=linewidth)


def debug_path_segment(Sd, path, clr="r", smooth=None, sample=True):
    plt.clf()
    plut.figure(3, 3)
    Sd.fskel.draw_shape_and_skeleton()
    draw_path_segment(Sd, path, clr, smooth, sample=sample)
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

# def adjust_compound_segment(Sd, protruding_seg, split):
#     a, b = split.C
#     pa, pb = Sd.fskel.feature_point(a), Sd.fskel.feature_point(b)
#     protruding_seg[0].p = (pa + pb) / 2
#     protruding_seg[0].r = geom.distance(pa, pb) / 2
#     _, tip = get_tips(Sd, split.branches)
#     protruding_seg[-1].p = tip
#     protruding_seg[-1].r = protruding_seg[0].r
#     protruding_seg = straighten_segment(protruding_seg)
#     return protruding_seg
