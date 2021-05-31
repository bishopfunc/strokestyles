#!/usr/bin/env python3

#%%
from importlib import reload
import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt

import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
import csfs.voronoi_skeleton as vma
reload(utils)
reload(geom)

import strokestyles.config as config
reload(config)

import strokestyles.common as cmn
reload(cmn)
from strokestyles.common import *
import csfs.path_sym as sym
reload(sym)
import csfs.casa as casa
reload(casa)
import strokestyles.feature_skeleton as fs
reload(fs)
import strokestyles.stroke_decomposition as sd
reload(sd)
import csfs.voronoi_skeleton as vma
reload(vma)

# Common argument parsing
import global_args
reload(global_args)

import skgeom

only_concave = True

def draw_CSFs(features, closed=True, only=[], draw_axis=False):
    signs = [-1, 1]
    for i, f in enumerate(features): #f in features:
        #vma.draw_skeleton(CSF['MA'])
        if only and i not in only:
            continue

        if only_concave and f.sign >= 0:
            continue

        offset = signs[i%2]*14.
        clr_ind = i
        if only:
            clr_ind = [0,2,1][i]
        clr = plut.default_color(clr_ind)

        casa.draw_CSF(f, clr, offset=offset, linewidth=1)


def draw_saliencies(features, closed=True, only=[], draw_axis=False):
    signs = [-1, 1]
    for i, f in enumerate(features): #f in features:
        #vma.draw_skeleton(CSF['MA'])
        if only and i not in only:
            continue

        if only_concave and f.sign >= 0:
            continue

        plut.fill_poly(f.area, plut.cmap(f.saliency), alpha=0.25)
        plut.fill_circle(f.pos, 10, plut.cmap(f.saliency)) #, alpha=alpha)
        plt.text(*(f.pos+[20,-6]), '$%.4f$'%(f.saliency), fontsize=4, color='k')

def sorted_incident_branches_map(MA, branches):
    sorted_incident_branches = {}
    forks = [n for n in MA.nodes() if MA.degree(n) > 2]
    vpos = MA.graph['vpos']
    for fork in forks:
        incident = fs.incident_branches_with_loops(MA, fork, branches) # Note that we assume that this has oriented the branches starting at given fork
        radial_angles = []
        for branch in incident:
            d = vpos[branch[1]] - vpos[fork]
            theta = np.arctan2(d[1], d[0])
            if theta < 0:
                theta = np.pi*2 + theta
            radial_angles.append(theta) #np.arctan2(d[1], d[0]))
        I = np.argsort(radial_angles)
        incident = [incident[i] for i in I]
        sorted_incident_branches[fork] = {'branches':incident,
                                          'branch_indices':{fs.branch_key(incident[i]):i for i in range(3)}}
    return sorted_incident_branches

def traverse_branch(MA, branch, side, sorted_incident_branches, start=None):
    branch = list(branch)
    if branch[-1] == start:
        return branch
    if MA.degree(branch[-1])==1 :
        return branch
    #if casa.is_casa_only_fork(MA, branch[-1]):
    #    return branch
    if start is None:
        start = branch[0]
    k = fs.branch_key(branch[::-1])
    incident = sorted_incident_branches[branch[-1]]
    ind = incident['branch_indices'][k]
    if side > 0:
        ind = (ind + 1)%3
    else:
        ind = (ind - 1)%3
    return branch + traverse_branch(MA, incident['branches'][ind], side, sorted_incident_branches, start)[1:]

def get_MA_path_pos_at_distance(MA, path, dist):
    vpos = MA.graph['vpos']
    l = 0
    for a, b in zip(path, path[1:]):
        pa, pb = vpos[a], vpos[b]
        d = geom.distance(pa, pb)
        if l + d >= dist:
            return pa + (pb - pa)*(d/(dist - l))
        l = l + d
    return pb

def branch_pair_region(MA, ba, bb, sorted_incident_branches):
    path_a = traverse_branch(MA, ba, -1, sorted_incident_branches)
    if path_a[0] == path_a[1]:
        path_b = path_a[::-1]
    else:
        path_b = traverse_branch(MA, bb, 1, sorted_incident_branches)

    vpos = MA.graph['vpos']
    ds = MA.graph['ds']
    u = geom.normalize(get_MA_path_pos_at_distance(MA, path_a, ds) -
                       get_MA_path_pos_at_distance(MA, path_b, ds))
    v = geom.perp(u)

    fs.draw_tangent(vpos[ba[0]], v)
    sides = []
    v_signs = []
    for path in [path_a, path_b]:
        sign_u = None
        sign_v = None
        P = []
        for a, b in zip(path, path[1:]):
            sgn_u = np.sign(np.dot(vpos[b] - vpos[a], u))
            sgn_v = np.sign(np.dot(vpos[b] - vpos[a], v))
            #if sign_u is not None and sgn_u != sign_u:
            #    break
            if sign_v is not None and sgn_v != sign_v:
                break
            sign_u = sgn_u
            sign_v = sgn_v
            P.append(vpos[b])

        v_signs.append(sign_v)
        sides.append(P)

    #if v_signs[0] != v_signs[1]:
    #    return np.zeros((2,0))
    P = sides[0][::-1] + [vpos[path_a[0]]] + sides[1]
    return np.array(P).T


def branch_pair_visibility_polygon(MA, ba, bb, opposite, planar_map):
    vpos = MA.graph['vpos']
    ds = MA.graph['ds']

    d = geom.normalize(vpos[opposite[0]] - vpos[opposite[1]])
    p = vpos[ba[0]] + d*ds*2
    P = visibility_polygon_vertices(p, planar_map)
    if P:
        return np.array(P).T
    return np.zeros((2,0))

def sector_visibility_polygon(pie, i, planar_map):
    p = pie.sector_arc_midpoint(i, 0.5)
    P = visibility_polygon_vertices(p, planar_map)
    if P:
        return np.array(P).T
    return np.zeros((2,0))


def visibility_polygon_vertices(p, planar_map):
    #plut.fill_circle(p, 5, 'r')
    p = skgeom.Point2(*p)
    vs = skgeom.RotationalSweepVisibility(planar_map)
    face = planar_map.find(p)
    vx = vs.compute_visibility(p, face)

    for face in vx.faces:
        verts = face_vertices(face)
        if verts:
            return verts

    return []

def compute_planar_map(polylines):
    arr = skgeom.arrangement.Arrangement()

    for P in polylines:
        for a, b in zip(P.T, P.T[1:]):
            try:
                arr.insert(skgeom.Segment2(skgeom.Point2(*a),
                                       skgeom.Point2(*b)))
            except Exception as e:
                print(e)
    
    return arr


def face_vertices(face):
    if face.is_unbounded():
        return []
    P = []
    i = face.outer_ccb
    first = next(i)
    halfedge = next(i)
    while first != halfedge:
        P.append(np.array([halfedge.source().point().x(),
                           halfedge.source().point().y()]))
        halfedge = next(i)
    P.append(np.array([halfedge.source().point().x(),
                           halfedge.source().point().y()]))
    return P


def run():
    cfg = config.cfg

    # junction labelling data
    sd_data = FontDataSource(os.path.join(cfg.output, 'data/labelling'), 'sd')
    # output images
    img_output_dir = utils.create_dir(os.path.join(cfg.output, 'images/csfs'))

    if cfg.type == 'svg':
        src = SvgIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    elif cfg.type == 'struct':
        src = ShapeStructureIterator(cfg.input_path, cfg.flip_y)
        iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
    else:
        src = FontIterator(cfg.input_path)
        iterator = src.iterate(fonts=cfg.items, chars=cfg.chars, char_map=cfg.char_map, size=cfg.shape_size)

    def process(gp, S, name, char, glyph_data):
        ''' Callback from GridPlot'''

        with perf_timer('Skeletonization and features') as tt:
            MA, exterior_MA, features = casa.compute_skeleton_and_features(S)        #
            fskel = fs.FeatureSkeleton(S, MA, exterior_MA, glyph_data)
            MA = fskel.MA

        gp.begin_draw('MA')
        #casa.draw_shape(S)
        #plut.stroke_shape(S, 'k', linewidth=0.25)
        #casa.draw_skeleton(MA, 'r', linewidth=0.5)

        vpos = MA.graph['vpos']

        branches = fs.graph_branches(MA)
        sorted_incident_branches = sorted_incident_branches_map(MA, branches)
        branch_shape = S
        #branch_shape += [fs.branch_contour(branch, vpos) for branch in branches]
        #branch_shape += [fs.branch_contour(branch, exterior_MA.graph['vpos']) for branch in fs.graph_branches(exterior_MA)]
        box = geom.bounding_box(S)
        for i in range(50):
            p = geom.random_point_in_rect(box)
            w = geom.rect_w(box)
            branch_shape.append(np.array([p, p + geom.direction(
                np.random.choice([0, 45]))*np.random.uniform(w*0.1, w*0.3)]).T)

        pts = np.hstack([np.array([vpos[n] for n in MA.nodes()]).T]) # + S)

        planar_map = compute_planar_map(branch_shape +
                                    [geom.rect_polyline(geom.scale_rect(geom.bounding_box(S), 1.1), close=True)])

        # for he in planar.halfedges:
        #     skgeom.draw.draw(he.curve(), visible_point=True)

        # for i, face in enumerate(planar.faces):
        #     P = face_vertices(face)
        #     if P:
        #         plut.fill_poly(np.array(P).T, plut.default_color(i))


        #E, MA2 = vma.voronoi_skeleton(branch_shape, 0.5, closed=False)
        #vma.draw_skeleton(MA2, 'k')
        #delu = vma.delaunay(pts)

        #vma.draw_delaunay(delu, 'k', linewidth=0.25, alpha=0.5)
        #vma.draw_voronoi(vor, 'k', linewidth=0.25, alpha=0.5)
        # center = np.mean([vpos[n] for n in MA.nodes()], axis=0)
        # vpos_new = copy.deepcopy(vpos)
        # terminals = [n for n in MA.nodes() if MA.degree(n) == 1] #casa.is_casa_only_terminal(MA, n)] #
        # for n in terminals:
        #     bor, = MA.neighbors(n)
        #     pnew = vpos[n] + geom.normalize(vpos[n] - vpos[bor])*30
            #vpos_new[n] = pnew
        polygons = {}
        k = 0
        for i, (fork, incident) in enumerate(sorted_incident_branches.items()):
            branches = incident['branches']
            #if i != 13: #111116: # Old London A 6, 9 test
            #  continue
            #plut.fill_circle(vpos[fork], 10, 'r')
            pie = fs.ForkPie(fskel, fork)
            k = 0
            for i in range(3):
                P = sector_visibility_polygon(pie, i, planar_map)
                #plut.fill_stroke_shape(P, plut.default_color(k), 'k', alpha=0.25)
                #plut.fill_poly(P, plut.default_color(k), alpha=0.25)
                plut.fill_poly(P, np.ones(3)*np.random.uniform()*0.5, alpha=0.25)
                plut.stroke_poly(P, 'k', alpha=0.5)
                k += 1
            # for j in [0,1,2]: #2,1,0]: #0,1,2]: #0,1,2]: #[2]: #range(3):
            #     ba = branches[j]
            #     bb = branches[(j+1)%3]
            #     key = frozenset([fs.branch_key(ba), fs.branch_key(bb)])
            #     if key in polygons:
            #         continue
            #     P = branch_pair_visibility_polygon(MA, ba, bb, branches[(j+2)%3], planar_map)
            #     #P = branch_pair_region(MA, ba, bb, sorted_incident_branches)
            #     polygons[key] = P
            #     plut.fill_poly(P, plut.default_color(k), alpha=0.25)
            #     k += 1
        #draw_CSFs(fskel.features)
        gp.end_draw()
    #endf

    gp = GridPlot(iterator, process, figsize=(3,3))
    save_path = ''
    if cfg.save_figures:
        save_path = img_output_dir
    gp.run(save_path, cfg.start_from)

if __name__ == '__main__':
    global_args.parse('./../configs/fonts_debug.json')
    # global_args.parse('./fonts_debug.json')
    run()


# %%
import numpy as np
import networkx as nx
import autograff.plut as plut
from autograff.algorithms import DoublyLinkedList

def vec(*args):
    return np.array(args)

def radians( x ):
    return np.pi/180*x

def line_intersection(s0, s1, eps=1e-10):
    sp0 = np.cross(*[np.concatenate([s, [1]]) for s in s0])
    sp1 = np.cross(*[np.concatenate([s, [1]]) for s in s1])
    ins = np.cross(sp0, sp1)
    if abs(ins[2]) < eps:
        return False, np.zeros(2)
    return True, vec(ins[0]/ins[-1], ins[1]/ins[-1])

def project_on_line(p, a, b):
    d = b - a
    t = np.dot(p - a, d) / np.dot(d, d)
    return a + (b - a)*t

def perp(v):
    return np.array([-v[1], v[0]])

def cost(V, n):
    b  = np.mean(V, axis=0)
    bn = np.dot(b, n)
    c  = 0.0
    for v in V:
        ct = np.dot(v, n) - bn
        c += ct * ct
    return c

def best_cost(V, N):
    costs = [cost(V, n) for n in N]
    return np.argmin(costs)

def merge(blocks, b0, b1, N):
    if b0.best != b1.best:
        return b1
    b0.V += b1.V[1:]
    b0.best = best_cost(b0.V, N)
    blocks.remove(b1)
    return b0

def schematize(P, C, angle_offset, closed=False, get_edge_inds=False, maxiter=1000):
    P = list(P.T)
    G = nx.Graph()
    n = len(P)

    if closed:
        P = P + [P[0]]

    edges = [(i, i+1) for i in range(n-1)]
    for a, b in edges:
        G.add_edge(a, b)

    # Orthognonal directions
    dtheta = radians(angle_offset)
    N = []
    for i in range(C):
        th = (np.pi / C)*i + dtheta
        N.append(vec(np.cos(th), np.sin(th)))

    V = {}
    best = {}
    blocks = DoublyLinkedList()

    for i, e in enumerate(edges):
        b = DoublyLinkedList.Node()
        b.V = []
        for j in range(2):
            b.V.append(P[e[j]])
        b.best = best_cost(b.V, N)
        b.edge_index = i
        blocks.add(b)

    for iter in range(maxiter):
        b0 = blocks.front
        b1 = b0.next
        num_merges = 0
        while b1:
            if merge(blocks, b0, b1, N) == b0:
                num_merges += 1
                # backtrack
                b1 = b0
                if b1.prev is not None:
                    if merge(blocks, b1.prev, b1, N) == b1.prev:
                        b1 = b1.prev
                        num_merges += 1
            b0 = b1
            b1 = b1.next

        if not num_merges:
            break

    P = []
    edge_inds = []
    block = blocks.front
    prev  = None

    while block is not None:
        b = np.mean(block.V, axis=0)
        n = N[block.best]
        d = perp(n)

        if prev is not None:
            res, ins = line_intersection((b_prev, b_prev + d_prev), (b, b + d))
            if res:
                P.append(ins)
                edge_inds.append(block.edge_index)
        else:
            P.append(project_on_line(block.V[0], b, b + d))
            edge_inds.append(block.edge_index)

        prev   = block;
        b_prev = b
        d_prev = d
        block  = block.next

    P.append(project_on_line(blocks.back.V[-1], b, b + d))
    edge_inds.append(blocks.back.edge_index)
    if closed and len(P) > 2:
        res, ins = line_intersection((P[0], P[1]), (P[-1], P[-2]))
        if res:
            P[0] = ins
            P[-1] = ins
        elif len(P) > 3:
            P.pop()
            res, ins = line_intersection((P[0], P[1]), (P[-1], P[-2]))
            if res:
                P[0] = ins
                P[-1] = ins

        #if len(P) > 3:
        #    P.pop()

    P = np.array(P).T
    if get_edge_inds:
        return P, edge_inds
    return P

from autograff.algorithms import dtw
import autograff.geom.clipper_wrap as clip
import autograff.utils as utils
import autograff.geom as geom

def back_to_front(shapes):
    res = []
    all = []
    n = len(shapes)
    for i, S in enumerate(shapes[::-1]):
        Sc = clip.difference(S, all, False, True)
        all = clip.union(all, S)
        res += Sc

    return res

def close_path(P):
    return np.hstack([P, P[:,0].reshape(-1,1)])


a = 130
P = np.random.uniform(-20, 20, (2, 30))
P = geom.random_radial_polygon(20, 1, 30)*1.2
P = np.roll(P, 2, axis=1)
P = schematize(P, 2, a+30, closed=True)

Q = geom.random_radial_polygon(30, 1, 25) #np.random.uniform(-10, 10, (2, 35))
Q = geom.affine_mul(geom.trans_2d([5, 0]), Q)
Q = schematize(Q, 4, a, closed=True)

P2, Q2, path = dtw(P, Q)
q2, p2, path = dtw(Q, P)

S = [close_path(P2 + t*(Q2 - P2)) for t in np.linspace(0, 1, 70)]
#qS = back_to_front(S)
plut.figure(3,3)
for p, q in zip(P2.T, Q2.T):
    plut.draw_line(p, q, 'k')
#plut.stroke_shape(S, 'k', closed=False, linewidth=0.25, alpha=1)
plut.show()

#%%
P = np.array([[np.cos(t)*(t+0.2), np.sin(t)*(t+0.2)] for t in np.linspace(0, 30, 300)])
plot.figure()
plot.stroke(P)
plot.show()
