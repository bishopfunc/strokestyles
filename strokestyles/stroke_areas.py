#!/usr/bin/env python3

from importlib import reload
_r = reload
from collections import defaultdict
import os, sys, json
import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
import autograff.ttf as ttf
import autograff.geom.clipper_wrap as clip
from autograff.debug_utils import brk

import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt

import csfs.casa as casa
import strokestyles.feature_skeleton as fs
import strokestyles.stroke_decomposition as sd
import strokestyles.common as cmn
import strokestyles.config as config
import strokestyles.debug_plot as dp
import strokestyles.splits as spl
import strokestyles.junctions as jn
import autograff.geom.comp_geom as cgeom

reload(config)
reload(cgeom)

import cautograff as ag

cfg = config.cfg

cfg.debug_area_faces = False

pair = sd.pair
BID = sd.BID

def overlap_amt(im_src, im_dst):
    src = (np.array(im_src) > 0).astype(float)
    dst = (np.array(im_dst) > 0).astype(float)
    intersection = src*dst
    return np.sum(intersection)


def compute_stroke_areas(Sd, planar_offset=1, debug_points=False):
    MA = Sd.MA
    points = MA.graph['points']
    disks = MA.graph['disks']

    stroke_areas = []
    valid_junctions = []

    for jun in Sd.junctions:
        #if jun.kind == 'T' and BID(jun.branch) in Sd.paths.disqualified_branches:
        #    continue
        if jn.is_topological(jun) or (not set(jun.forks) & Sd.morphological_tips):
            valid_junctions.append(jun)

    # Compute all cuts
    cuts = []
    cut_rec = {}
    multitraced_root_cuts = {}
    multitraced_root_pts = {}
    multitraced_roots = []
    elbow_forks = set()

    for jun in valid_junctions:
        #brk()
        feature_cuts = compute_cuts_for_junction(Sd, jun)
        if jun.kind=='T':
            cut_rec[pair(*jun.C)] = feature_cuts[0]
        if jun.kind=='Y' and jun.subtype == 'multi':
            bid = BID(jun.branch)
            multitraced_roots.append(jun.branch)
            # Add query point for multitraced root
            p = np.zeros(2)
            for pa, pb in feature_cuts:
                p += (pa + pb)/2
            p /= 2
            multitraced_root_pts[bid] = p
        if jun.kind=='elbow' and len(jun.cut_segments) > 1:
            elbow_forks |= set(jun.forks)
        cuts.append(feature_cuts)
    #endfor

    connection_polygons = []
    connection_nodes = []
    for connection in Sd.connections.values():
        P = np.array([connection.hermite_a[0][0],
                connection.hermite_b[1][0],
                connection.hermite_b[0][0],
                connection.hermite_a[1][0]]).T
        #plut.stroke_poly(P, 'm', zorder=1000000)
        for i in range(4):
            cuts.append([[P[:,i], P[:,(i+1)%4]]])
        connection_polygons.append(P)
        connection_nodes.append(connection.glue |
                               set(connection.A[0]) |
                               set(connection.B[0]))
    #endfor

    # Split the shape
    flat_cuts = sum(cuts, [])
    if cfg.use_ag_planar:
        faces = planar_faces_ag(Sd, points, flat_cuts, connection_polygons)
    else:
        faces = planar_faces_cgal(Sd, points, flat_cuts, connection_polygons)
    print("%d faces"%(len(faces)))

    if cfg.debug_area_faces:
        #brk()
        for a, b in flat_cuts:
            plut.draw_line(a, b, 'r')
        for i, face in enumerate(faces):
            o = np.random.uniform(-40,40)
            plut.fill_shape([P + o for P in face], plut.default_color(i), alpha=0.5)
        #for i, poly in enumerate(connection_polygons.values()):
        #    plut.fill_poly(poly, plut.default_color(i + len(faces)))
        return []
    #endif

    marker_size = 7

    def debug_ims(a, b):
        plt.cla()
        plut.figure(4,4)
        plt.imshow(a + b)
        plt.show()

    def debug_im(a):
        plt.cla()
        plut.figure(4,4)
        plt.imshow(a)
        plt.show()

    # Rasterize all stroke scaffolds
    raster_size = 256
    stroke_ims = []
    
    #brk()
    scaffolds = [set(sum(branches, [])) for branches in Sd.paths.get_scaffolds(Sd)]
    paths = Sd.paths.get_paths(Sd)
    rast = sd.DiskRasterizer(Sd, raster_size)
    #for nodes in scaffolds:
    for path in paths:
        im = rast.create_image()
        #rast.draw_disks(im, nodes)
        rast.draw_path_segment(im, path)
        stroke_ims.append(np.array(im[0]))

    if not scaffolds:
        return []

    stroke_to_elbows = defaultdict(set)
    for i, nodes in enumerate(scaffolds):
        for n in nodes:
            if n in elbow_forks:
                stroke_to_elbows[i].add(n)

    # And assign to stroke with highest overlap
    stroke_faces = [[] for _ in scaffolds]
    for face in faces:
        im = rast.create_image()
        rast.draw_shape(im, face)
        overlaps = []
        for stroke_im in stroke_ims:
            overlap = overlap_amt(stroke_im, im[0])
            overlaps.append(overlap)

        i = np.argmax(overlaps)
        stroke_faces[i].append(face)

        for i, nodes in stroke_to_elbows.items():
            for n in nodes:
                # brk()
                if geom.point_in_shape(disks[n].center, face):
                    stroke_faces[i].append(face)

    # Assign connection and multitraced polygons
    for i, nodes in enumerate(scaffolds):
        for j, cnodes in enumerate(connection_nodes):
            if not cnodes - nodes:
                stroke_faces[i].append(connection_polygons[j])
        # for j, root in enumerate(multitraced_roots):
        #     if not root - nodes:
        #         stroke_faces[i].append(multitraced_faces[j])

    # Compute stroke areas
    stroke_areas = []
    for faces in stroke_faces:
        area = clip.multi_union(faces)
        # Workaround for planar map bugs (e.g. 32520 hanzi)
        # the bug causes many small faces, to investigate
        # thresh
        area_thresh = Sd.ds**2
        if len(area) > 5:
            a = [abs(geom.polygon_area(P)) for P in area]
            stroke_areas.append([P for i, P in enumerate(area) if a[i]>area_thresh]) #rea[np.argmax(a)]])
        else:
            stroke_areas.append(area)

    return stroke_areas
#endf


def get_holes(S):
    from autograff.geom import rect_w, rect_h, bounding_box
    rects = [bounding_box(P) for P in S]
    #sizes = [min(rect_h(r), rect_w(r)) for r in rects]
    sizes = [rect_h(r) for r in rects]
    sizes = [s for s in sizes if s > 0]
    delta = np.min(sizes)*0.25 # <- Hacky and risks to create many scanlines
    segs, solid_count, hole_count = geom.scanlines(S, delta, get_hole_count=True, max_count=1000)
    # for a, b in segs:
    #     plut.draw_line(a, b, 'r', linewidth=0.25)
    holes = [hole_count[i] > solid_count[i] for i in range(len(S))]
    return holes

def planar_faces_ag(Sd, points, cuts, connection_polygons):
    ''' Planar-map face creation. NOTE this currently does not handle letters like a perfect O'''
    ds = Sd.fskel.ds
    shape = Sd.shape
    S = shape
    #shape = geom.fix_s
    ag_shape = []
    for P in S:
        ag_shape.append(ag.Polyline(P, True))
    for a, b in cuts:
        ag_shape.append(ag.Polyline(np.array([a,b]).T, False))

    m = len(S)

    holes = get_holes(S)
    planar = ag.PlanarMap(ag_shape, 100.) #2.) # Still issues with planar map implementation. Sensitive to scaling
    faces = []

    # workaround because ag.PlanarMap does not currently detect holes explicitly
    def is_hole(i):
        Ss = S
        pface = planar.result[i].mat()
        inds = list(planar.face_subshape_indices(i))
        has_hole = False
        for si in inds:
            if si >= m:
                return False
            if not holes[si]:
                return False
            else:
                #brk()
                has_hole = True
        # if has_hole:
        #     brk()
        return has_hole

    for i, face in enumerate(planar.result):
        Pf = face.mat()
        #if geom.polygon_area(Pf) < 0:
        #    continue
        # if is_hole(i):
        #     continue
        # This should take care of holes
        diff_face = clip.difference(Pf, shape)
        a = [abs(geom.polygon_area(P)) for P in diff_face]
        if a:
            if geom.polygon_area(diff_face[np.argmax(a)]) / geom.polygon_area(Pf) > 0.2:
                continue
        face = [Pf]
        # area_thresh = (Sd.ds/2)**2
        # if len(face) > 3:
        #     a = [abs(geom.polygon_area(P)) for P in face]
        #     face = [P for i, P in enumerate(face) if a[i]>area_thresh] #rea[np.argmax(a)]])

        if face:
            faces.append(face)
        #faces.append(clip.difference(Pf, shape))
    return faces
#endf

def planar_faces_cgal(Sd, points, cuts, connection_polygons):
    ''' Planar-map face creation. NOTE this currently does not handle letters like a perfect O'''
    ds = Sd.fskel.ds
    shape = Sd.shape
    S = shape
    #shape = geom.fix_s
    def close(P):
        return np.vstack([P.T, P.T[0]]).T
    polylines = [close(P) for P in S]
    for a, b in cuts:
        polylines.append(np.array([a,b]).T)
    planar = cgeom.compute_planar_map(polylines)

    m = len(S)

    holes = get_holes(S)
    faces = []

    # workaround because ag.PlanarMap does not currently detect holes explicitly
    def is_hole(i):
        Ss = S
        pface = planar.result[i].mat()
        inds = list(planar.face_subshape_indices(i))
        has_hole = False
        for si in inds:
            if si >= m:
                return False
            if not holes[si]:
                return False
            else:
                #brk()
                has_hole = True
        # if has_hole:
        #     brk()
        return has_hole


    for i, face in enumerate(planar.faces):
        pface = cgeom.face_vertices(face)
        if not pface:
            continue
        Pf = np.array(pface).T
        Sf = [Pf]
        for hole in face.holes:
            Sf = clip.difference(Sf, np.array(cgeom.hole_vertices(hole)).T)
        # diff_face = [Pf]
        if not Sf:
            continue

        diff_face = clip.intersection(Sf, shape)
        if diff_face:
            faces.append(diff_face)

        # a = [abs(geom.polygon_area(P)) for P in diff_face]
        # if a:
        #     if geom.polygon_area(diff_face[np.argmax(a)]) / geom.polygon_area(Pf) > 0.2:
        #         continue
        #face = [Pf]
        # area_thresh = (Sd.ds/2)**2
        # if len(face) > 3:
        #     a = [abs(geom.polygon_area(P)) for P in face]
        #     face = [P for i, P in enumerate(face) if a[i]>area_thresh] #rea[np.argmax(a)]])

        #faces.append(clip.difference(Pf, shape))
    return faces
#endf


def Y_junction_cuts(Sd, jun):
    fskel = Sd.fskel
    MA = Sd.MA
    points = MA.graph['points']
    features = fskel.features
    disks = MA.graph['disks']

    # Find best cuts for Y junction
    c, = jun.C
    fork = jun.forks[0]
    p = fskel.feature_point(c)
    a = features[c].i

    #pdb.set_trace()

    incident = fs.fork_incident_branches(Sd, fork, Sd.branches)
    branches = [branch for branch in incident if fs.branch_key(branch)==fs.branch_key(jun.root_branch)]
    pts = collect_branch_symmetric_points(Sd, branches)

    hermite_pairs = fskel.feature_hermite_pairs(c)
    if cfg.debug_area_faces:
        fs.draw_tangent(*hermite_pairs[0])
        fs.draw_tangent(*hermite_pairs[1])

    cuts = []
    for p, t in hermite_pairs:
        align = []
        for i in pts:
            q = points[i]
            d = np.dot(geom.normalize(q - p), -t)
            if np.isnan(d):
                d = -1000
            align.append(d)
        b = pts[np.argmax(align)]
        cuts.append((a,b))

    return [(points[a], points[b]) for a, b in cuts]


def collect_branch_symmetric_points(Sd, branches):
    fskel = Sd.fskel
    disks = fskel.MA.graph['disks']
    pts = []

    # Collect all ligature segments
    ligatures = set()

    for branch in branches:
        C = fskel.fork_concavities[branch[0]]
        lig, _ = fskel.ligature_and_non_ligature_segments(branch, C, consider_fork=True)
        ligatures |= set(lig)-set([branch[0], branch[-1]])

    if not ligatures:
        print("No ligature for branch, falling back to whole branch")
        for branch in branches:
            ligatures |= set(branch[1:-1])

    if not ligatures:
        for branch in branches:
            ligatures |= set(branch)

    for n in ligatures:
        a, b = disks[n].anchors
        pts.append(a)
        pts.append(b)

    return pts
#endf

def TY_junction_cut(Sd, jun):
    #pdb.set_trace()
    fskel = Sd.fskel
    MA = Sd.MA
    points = MA.graph['points']
    features = fskel.features
    disks = MA.graph['disks']

    c, = jun.C

    # Check if we can handle this as a T-junction (full ligature)
    if jun.split is not None:
        a, b = jun.split.C
        ha, hb = spl.find_concavity_pair_side_hermite_pairs(fskel, a, b)
        return ha[0], hb[0]

    # protruding_branch = jun.protruding_branch
    # key = fs.branch_key(protruding_branch)
    # for a, b in Sd.H.edges():
    #     split = Sd.splits[pair(a,b)]
    #     if fs.branch_key(split.protruding)==key:
    #         brk()
    #         a, b = split.C
    #         ha, hb = spl.find_concavity_pair_side_hermite_pairs(fskel, a, b)
    #         return ha[0], hb[0]

    # Otherwise estimate cut
    # Select tangent that is most aligned with the root
    pt,bt = fs.branch_protruding_hermite_point(Sd, jun.root_branch, jun.C)
    p = fskel.feature_point(c)

    tangents = fskel.feature_tangents[c]
    # all points symmetric to protruding branch
    fork = jun.forks[0]
    incident = fs.fork_incident_branches(Sd, fork, Sd.branches)
    keys = set([fs.branch_key(jun.protruding_branch), fs.branch_key(jun.root_branch)])
    branches = [branch for branch in incident if fs.branch_key(branch) in keys] #==fs.branch_key(jun.data['protruding_branch'])]
    pts = collect_branch_symmetric_points(Sd, branches) # [branch for branch in incident
#                                               if fs.branch_key(branch) != fs.branch_key(jun.branch)])
    P = [points[i] for i in pts]
    # Select tangent most aligned with root
    tangent_alignments = [np.dot(bt, -t) for t in tangents]
    tangent = tangents[np.argmax(tangent_alignments)]
    #draw_tangent(p, tangent, clr='k')
    align = [] #[],[]]
    #for side in range(2):
    for i in pts:

        q = points[i]
        # if i > len(pts)-30:
        #     brk()
        d = np.dot(geom.normalize(q - p), -tangent) #tangents[side])
        if np.isnan(d):
            d = -1000

        # TODO HanWangMingBlack Q problem, intersections hang
        #ins, _ = spl.segment_branch_intersections(fskel, protruding_branch[1:], p, q)

        #if not ins:
            #brk()
        #    d -= 1000
        # Penalize intersections with connected component
        # for br in jun.host_branches:
        #     ins, _ = spl.segment_branch_intersections(fskel, br, p, q)
        #     if ins:
        #         #brk()
        #         d -= 1000

        #if d > 0:
        #    plut.draw_line(p, q, 'r', alpha=0.5)
        #align[side].append(d) # np.dot(geom.normalize(q - p), t) )
        align.append(d) # np.dot(geom.normalize(q - p), t) )
    #brk()
    q = points[pts[np.argmax(align)]]
    # ia = np.argmax(align[0])
    # ib = np.argmax(align[1])
    # if align[0][ia] > align[1][ib]:
    #     q = points[pts[ia]]
    # else:
    #     q = points[pts[ib]]

    return p, q

def L_junction_cuts(Sd, jun):
    return jun.cut_segments

def T_junction_cut(Sd, C):
    fskel = Sd.fskel
    MA = Sd.MA
    points = MA.graph['points']
    features = fskel.features

    # get contact set for both features
    # find hermite segments that are most perpendicular to initial cut estimate
    # for all combinations in contact set, find most collinear that does not intersect with contact set.
    a, b = C
    #brk()

    ha, hb = spl.find_concavity_pair_side_hermite_pairs(fskel, a, b)
    pa, pb = ha[0], hb[0]
    if features[a].r <= Sd.ds*casa.cfg.corner_radius_thresh+1e-5:
        pa = fskel.feature_point(a)
    if features[b].r <= Sd.ds*casa.cfg.corner_radius_thresh+1e-5:
        pb = fskel.feature_point(b)
        
    # if cfg.debug_area_faces:
    #     tl = 100
    #     draw_tangent(*ha, 'r', tl)
    #     draw_tangent(*hb, 'r', tl)
        #draw_tangent(*split.hermite_pair[0], 'b', tl)
        #draw_tangent(*split.hermite_pair[1], 'b', tl)

    return pa, pb #ha[0], hb[0]
#endf


def compute_cuts_for_junction(Sd, jun):
    if jun.kind == 'T':
        return [T_junction_cut(Sd, jun.C)]

    elif jun.kind == 'Y':
        if jun.subtype == 'T':
            return [TY_junction_cut(Sd, jun)]
        #pdb.set_trace()
        cuts = Y_junction_cuts(Sd, jun)
        return cuts
    elif jun.kind == 'elbow' and not cfg.join_elbows:
        cuts = L_junction_cuts(Sd, jun)
        return cuts
    elif False: #jun.kind == 'crossing':
        C1, C2 = jun.data['splits']
        #i1, i2 = jun.data['inferred']
        return [T_junction_cut(Sd, C1),
                T_junction_cut(Sd, C2)]

        #         T_junction_cut(sd, i1),
        #         T_junction_cut(sd, i2)]

    return []
#endf
