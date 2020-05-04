from importlib import reload
import time
import math
import pdb
import copy
import numpy as np
import os, sys
import matplotlib.pyplot as plt
import networkx as nx
from numpy.linalg import inv

from collections import (defaultdict,
                         namedtuple)
from itertools import (combinations, permutations)

from numpy.linalg import (det, inv, norm)
from scipy.linalg import (sqrtm)
from scipy.interpolate import interp1d

import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
from autograff.geom.simplify import dce
import autograff.geom.clipper_wrap as clip
from autograff.algorithms import (UnionFind)
from autograff.geom.tangent_cover import tangent_cover
from autograff.bezier import compute_beziers
#from autograff.gauss import *
from autograff.geom import spline, centripetal_parameterization
from autograff.imaging import find_contours

from autograff.graph import (graph_branches,
                             incident_branches,
                             branch_contour,
                             remove_node_safe,
                             remove_edge_safe,
                             traverse_directed_nodes,
                             sort_nodes_deepest_first,
                             neighbor_list)

import cautograff as ag

import strokestyles.outline_analysis as oa
reload(oa)
import strokestyles.feature_skeleton as fs
reload(fs)
import strokestyles.stroke_decomposition as sd
reload(sd)
from strokestyles.common import *
import strokestyles.draw as drw
reload(drw)
from strokestyles.draw import *

from fitCurves.fitCurves import fitCurve

import strokestyles.config as config

BID = sd.BID
pair = sd.pair

# NB main areparamters are defined in config.py
cfg = config.cfg 
cfg.debug_faces = False
cfg.planar_offset_amt = 1

Corner = namedtuple('Corner', 'n fi kind')

def image_overlap_amt(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    intersection = src*dst
    return np.sum(intersection)

def straight_line_mse(xy, reg=1e-5, debug_draw=True):
    from numpy.linalg import inv

    flip = False
    # Flip so largest std-dev is on x
    std = np.std(xy, axis=1)
    if std[1] > std[0]:
        flip = True
        xy = np.flipud(xy)
    n = xy.shape[1]
    X = np.vstack([np.ones(n), xy[0,:]]).T
    y = xy[1,:].reshape(-1,1)
    # Ridge regressionn
    n = xy.shape[1]
    X = np.vstack([np.ones(n), xy[0,:]]).T
    y = xy[1,:].reshape(-1,1)
    Theta = inv(X.T@X + np.eye(X.shape[1])*reg)@X.T@y
    
    if debug_draw:
        xy_hat = np.vstack([xy[0,:], (X@Theta).T])
        if flip:
            xy_hat = np.flipud(xy_hat)
        plt.plot(xy_hat[0,:], xy_hat[1,:], 'b')
        
    mse = (1./n)*((y - X@Theta).T @ (y - X@Theta))
    return mse

class StrokePath:
    def __init__(self, Sd, path, crossings, branch_ids):
        MA = Sd.MA
        disks = MA.graph['disks']
        self.branch_ids = branch_ids
        self.crossings = crossings
        self.pos = {n:disks[n].center for n in path}
        self.radii = {n:disks[n].r for n in path}
        for n in path:
            if self.radii[n] < 0.1 and MA.degree(n) == 1:
                bor = list(MA.neighbors(n))[0]
                self.radii[n] = self.radii[bor]

        # Setup local stroke scaffold
        self.scaffold = nx.Graph()
        for bid in branch_ids:
            branch = Sd.grouper.branches[bid]
            for n in branch:
                self.scaffold.add_node(n)
            for a, b in zip(branch, branch[1:]):
                self.scaffold.add_edge(a,b)
                
        # Fix 0 radii used for MA-ext disks
        for n, r in self.radii.items():
            if r == 0.:
                bors = list(MA.neighbors(n))
                if bors:
                    self.radii[n] = disks[bors[0]].r

        self.path = path
        self.complete_path = copy.deepcopy(path)
        self.corners = dict()
        self.segment_radii = []
        self.elbows = {}
        self.double_elbows = {}
        self.elbow_nodes = set()
    #endf
        
    def __getitem__(self, i):
        return self.path[i]
    #endf

    @property
    def length(self):
        return len(self.path)
    #endf

    @property
    def points(self):
        return branch_contour(self.path, self.pos)
    #endf
    
    @property
    def corner_flags(self):
        def corner_flag(corner):
            if corner.kind == 'elbow':
                return 1
            elif corner.kind == 'flexure':
                return 2
            else:
                return 3
            
        P = self.points
        if len(P.shape) < 2 or P.shape[1] < 1:
            return []
            
        return [corner_flag(self.corners[n]) if n in self.corners else 0 for n in self.path]
    #endf

    def draw(self, color, linewidth=2.):
        plut.stroke_poly(self.points, color, closed=False, linewidth=linewidth)
    #endf
        
    def start_key(self):
        return fs.branch_key(self.complete_path)
    
    def end_key(self):
        return fs.branch_key(self.complete_path[::-1])

    def starts_with(self, branch_or_node):
        if type(branch_or_node) == list:
            return fs.branch_key(self.complete_path) == fs.branch_key(branch_or_node)
        else:
            return self.complete_path[0] == branch_or_node
    #endf

    def ends_with(self, branch_or_node):
        if type(branch_or_node) == list:
            return fs.branch_key(self.complete_path[::-1]) == fs.branch_key(branch_or_node)
        else:
            return self.complete_path[-1] == branch_or_node
    #endf

    def ligature_segments(self, ligatures):
        spans = utils.array_subsets(self.path, [n in ligatures for n in self.path])
        return spans
    #endf

    def remove_nodes(self, span, avoiding=set()):
        # Make sure we always have at least 2 nodes left
        # and don't removing nodes specified as avoiding as well as their neighbors
        # This is necessary for cases in which ligatures would remove a whole branch (see HeavyHeap-Regular M)
        # and thus break the structure of the skeletonn
        avoid_nodes = set()
        m = len(self.path)
        for i, n in enumerate(self.path):
            if n in avoiding:
                avoid_nodes.add(n)
                if i > 0:
                    avoid_nodes.add(self.path[i-1])
                if i < m-1:
                    avoid_nodes.add(self.path[i+1])
                    
        span = set([n for n in span if n in self.path and n not in avoid_nodes])
        if len(span) > len(self.path) - 2:
            return
        self.path = [n for n in self.path if n not in span]
    #endf

    def collapse_nodes_to(self, span, f):
        # Make sure we always have at least 2 nodes left
        span = [n for n in span if n in self.path]
        if len(span) > len(self.path) - 2:
            return
        self.path = [n for n in self.path if n not in span or n==f]
    #endf

    def adjust_path_ligature(self, Sd, fork, ligature, avoiding=set(), subd=50):
        """Adjust ligature segment using regularized least squares intersection of tangents adjacent to the segment
        
        Args:
            Sd (object): StrokeDecompositio
            fork (int): fork
            span (set): ligature region
            reg (double): regularization factor, 0 is normal internsection
            avoiding (set, optional): any node to avoid in ligature. Defaults to set().
            C (set, optional): Concavities inducing ligature. Defaults to set().
        """
        
        disks = Sd.MA.graph['disks']
        #brk()
        
        # Find valid path segments starting at both ends, until encountering ligature
        # and avoiding selected nodes (strong flexures) and their neighbors
        paths = [[],[]]
        
        ligature_avoid = ligature-avoiding
        if not ligature_avoid:
            return
        
        if fork in ligature:
            start_ind = self.find_node_index(fork)
        else:
            for n in ligature_avoid:
                start_ind = self.find_node_index(n)
                if start_ind >= 0:
                    break
        if start_ind == -1:
            return
        
        i = start_ind
        while i >= 0:
            if self.path[i] in ligature_avoid:
                i -= 1
                continue
            paths[0].append(self.path[i])
            i -= 1
            
        if len(paths[0]) < 1:
            return 
        paths[0] = paths[0][::-1]
        
        for i in range(start_ind, len(self.path)):
            if self.path[i] in ligature_avoid:
                continue
            paths[1].append(self.path[i])
            
        if len(paths[1]) < 1:
            return 
        
        # path segments, second reversed
        path0 = paths[0]
        path1 = paths[1]

        # Compute positions and tangents 
        P0 = branch_contour(path0, self.pos)
        P1 = branch_contour(path1, self.pos)
        
        if len(path0) > 1 and len(path1) > 1:
            T0 = tangent_cover(P0, Sd.fskel.get_sleeve_tolerance(), False)
            T1 = tangent_cover(P1, Sd.fskel.get_sleeve_tolerance(), False)
            m0 = T0[-1]
            m1 = T1[0]
            has_tangents = True
        else:
            has_tangents = False
            
        # Cubic Hermite interpolation of centerse along ligature regions
        p0 = P0[:,-1]
        p1 = P1[:,0]
        r0 = self.radii[path0[-1]]
        r1 = self.radii[path1[0]]
        l = geom.distance(p1, p0)
        t = np.linspace(0, 1, subd)
        if has_tangents:
            P = geom.cubic_hermite(p0, m0*l, p1, m1*l, t).T[1:-1] # <- skipping first and last points 
        else:
            P = np.array([p0 + (p1 - p0)*t_ for t_ in t])[1:-1]
        R = (r0 + t*(r1-r0))[1:-1] 
        
        # Find closest point to fork along path
        fork_pos = disks[fork].center
        D = [geom.distance(fork_pos, p) for p in P]
        fork_ind = np.argmin(D)
        
        # Create path
        ind = max(self.path)+1
        new_path = path0
        hermite_path = []
        for i, (p, r) in enumerate(zip(P,R)): 
            if i==fork_ind:
                n = fork
            else:
                n = i + ind
            new_path.append(n)
            hermite_path.append(n)
            self.radii[n] = r
            self.pos[n] = p
            
        new_path += path1
        #brk()
        
        self.path = new_path
    #endf

    def adjust_elbow(self, Sd, fork, ligature, jun, avoiding=set()):
        ''' Adjust elbow (strong flexure). Detail not in paper, but we first 
            do an adjustment based on 
        '''
        MA = Sd.MA
        disks = Sd.MA.graph['disks']
        tip = jun.branch[-1]
        tips = [tip]
        
        c, = jun.C
        concavity_pos = Sd.fskel.feature_point(c)
        process_arrow = Sd.fskel.feature_bisector(c)
        #brk()
        def get_tip_pos(tip):
            if  tip in MA.graph['tip_features']:
                f = MA.graph['tip_features'][tip]
                return Sd.fskel.feature_point(f)
            return disks[tip].center
        
        # Handle special blunt tip case, we have two tips
        if tip in Sd.blunt_tips:
            blunt = Sd.blunt_tips[tip]
            tips = [b[-1] for b in blunt.data['branches']]
            tip_pos = [(get_tip_pos(tip) + concavity_pos)/2 for tip in tips]
        else:
            tip = tips[0]
            tip_pos = [(get_tip_pos(tip) + concavity_pos)/2]
            
        for tip in tips:
            self.elbows[tip] = jun

        avoiding = avoiding | set(self.complete_path[:2] + self.complete_path[-2:])
        avoiding = avoiding | set(self.elbows.keys())

        span = [n for n in self.complete_path if n in ligature and n not in avoiding]
        if not fork in span:
            #brk()
            return
        if not fork in self.complete_path:
            #brk()
            return
        if len(span)<2:
            #brk()
            return
        
        span_pos = [disks[n].center for n in [span[0], span[-1]]]
        

        if len(tips) > 1:
            if geom.ccw(concavity_pos, *tip_pos) != geom.ccw(concavity_pos, *span_pos):
                tips = tips[::-1]
                tip_pos = tip_pos[::-1]
            self.double_elbows[tips[0]] = tips[1]
            
        new_path = []
        for n in self.path:
            if n == fork:
                new_path += tips
                continue
            if n in span[1:-1]:
                continue
            new_path.append(n)
        self.path = new_path
        
        #brk()
        
        for tip, p in zip(tips, tip_pos):
            self.radii[tip] = np.max([self.radii[span[0]], self.radii[span[-1]]])
            self.pos[tip] = p
            
        # Add elbow nodes and adjacent ones to elbow node set. These should not be removed by other junctions
        self.elbow_nodes |= set(tips)
        self.elbow_nodes.add(span[0])
        self.elbow_nodes.add(span[-1])
        
    def find_node_index(self, n):
        for i, v in enumerate(self.path):
            if v == n:
                return i
        return -1
    
    def adjust_double_elbows(self, Sd, reg):
        intersections = {}
        remove = set()
        P = self.points
        sleeve_tol = Sd.fskel.get_sleeve_tolerance() 
        for a, b in self.double_elbows.items():
            ia = self.find_node_index(a)
            ib = self.find_node_index(b)
            if ia == -1 or ib == -1:
                continue
            if ia < 1:
                continue
            if ib >= len(self.path)-1:
                continue
            Pa = P[:,:ia+1][:,::-1]
            Pb = P[:,ib:]
            pa = Pa[:,0]
            pb = Pb[:,0]
            ta = tangent_cover(Pa, sleeve_tol)[0]
            tb = tangent_cover(Pb, sleeve_tol)[0]
            mid = (pa+pb)/2
            lines = [(pa, pa + ta*2), (pb, pb + tb*2)]
            ins = geom.intersect_lines(lines, reg, mid)
            self.pos[a] = ins
            remove.add(b)
        new_path = []
        for n in self.path:
            if not n in remove:
                new_path.append(n)
        self.path = new_path
        
    def adjust_ligature(self, Sd, fork, span, reg, avoiding=set(), C=set()):
        """Adjust ligature segment using regularized least squares intersection of tangents adjacent to the segment
        
        Args:
            Sd (object): StrokeDecompositio
            fork (int): fork
            span (set): ligature region
            reg (double): regularization factor, 0 is normal internsection
            avoiding (set, optional): any node to avoid in ligature. Defaults to set().
            C (set, optional): Concavities inducing ligature. Defaults to set().
        """
        vpos = Sd.MA.graph['vpos']
        avoiding = avoiding | set(self.complete_path[:2] + self.complete_path[-2:])
        
        span = [n for n in self.complete_path if n in span and n not in avoiding]
        if not fork in span:
            return
        if not fork in self.complete_path:
            return
        
        # Identify original branches along path
        incident = sd.fork_incident_branches(Sd, fork)
        incident = [branch for branch in incident if branch[1] in self.complete_path]
        if len(incident) != 2:
            #pdb.set_trace()
            return
        # Compute point tangent
        pi, ti = sd.branch_protruding_hermite_point(Sd, incident[0], C) #self.complete_path[:i+1][::-1])
        pj, tj = sd.branch_protruding_hermite_point(Sd, incident[1], C) #self.complete_path[i:])
        
        lines = [(pi, pi + ti*2), (pj, pj + tj*2)]
        ins = geom.intersect_lines(lines, reg)

        self.pos[fork] = ins
        self.radii[fork] = np.max([self.radii[span[0]], self.radii[span[-1]]])
        self.collapse_nodes_to(span, fork)
    #endf
    
    def label_elbows_and_flexures(self, Sd):
        features = Sd.fskel.features
        MA = Sd.MA
        
        for i, n in enumerate(self.path):
            if n in self.elbows: #Sd.elbows:
                #brk()
                elbow = self.elbows[n] #Sd.elbows[n]
                c, = elbow.C
                # For elbows, select smallest radius feature between concavity and convexity at root tip (if present)
                C = [c]
                tip = elbow.branch[-1]
                if tip in MA.graph['tip_features']:
                    C.append(MA.graph['tip_features'][tip])
                R = [features[fi].r for fi in C]
                c = C[np.argmin(R)]

                corner = Corner(n, c, 'elbow')
                self.corners[n] = corner
            elif n in Sd.flexures:
                flexure = Sd.flexures[n]
                c, = flexure.C
                corner = Corner(n, c, 'flexure')
                self.corners[n] = corner
            elif n in Sd.Y_junctions: #< - consider also forks (adjusted) of y junctions as turning points
                                      #    selected concavity is the one with gretest radius
                Y = Sd.Y_junctions[n]
                C = list(set(sd.fork_concavities(Sd, n)) - set(Y.C))
                if C:
                   C = sorted(C, key=lambda c: -features[c].r)
                   c = C[0]
                   corner = Corner(n, c, 'Y')
                   self.corners[n] = corner
                #endif
           #endif
        #endfor                   
    #endf

    def straighten(self, thresh=1.):
        r = [self.radii[n] for n in self.path]
        X = self.points
        rmse = np.sqrt(straight_line_mse(X, debug_draw=False))
        
        min_r = np.min(r)
        if rmse < min_r*thresh:
            self.path = [self.path[0], self.path[-1]]
            #self.radii[self.path[0]] = np.mean(r)
            #self.radii[self.path[-1]] = np.mean(r)
        #endif
    #endf
            
    def piecewise_straighten(self, thresh=1.):
        m = len(self.path)
    
        corner_flags = self.corner_flags

        pieces = [[0]]
        for i in range(1, m-1):
            pieces[-1].append(i)
            if corner_flags[i]==1:
                pieces.append([i])

        pieces[-1].append(m-1)

        Y = np.zeros((3,0))

        straightened_path = []
        r = [self.radii[n] for n in self.path]
        min_r = np.min(r)
            
        for i, piece in enumerate(pieces):
            m = len(piece)
            path = [self.path[j] for j in piece]
            X = self.points[:,piece]
            rmse = np.sqrt(straight_line_mse(X, debug_draw=False))
            if rmse < min_r*thresh:
                straightened_path.append(path[0])
            else:
                straightened_path += path[:-1]
        straightened_path.append(self.path[-1])
        self.path = straightened_path
    #endf
        
    def simplified(self, Sd, weight):
        simpl = copy.deepcopy(self)
        P = self.points
        corner_flags = [1 if n in self.corners else 0 for n in self.path]
        peri = np.max([geom.chord_length(P, closed=True) for P in Sd.shape])
        vertex_flags = dce(P, 0, weight, keep=corner_flags, get_flags=True, perimeter=peri)
        simpl.path = [n for i, n in enumerate(self.path) if vertex_flags[i]]
        I = [i for i,v in enumerate(vertex_flags) if v]
        segment_radii = []
        for a, b in zip(I, I[1:]):
            if b-a > 2:
                a = a+1
            R = [self.radii[self.path[i]] for i in range(a, b)]
            segment_radii.append(np.mean(R))
        simpl.segment_radii = segment_radii
        return simpl
    #endf
    
    def rasterize_stroke_scaffold(self, Sd, src_rect, raster_size=512):
        dst_rect = geom.make_rect(0, 0, raster_size, raster_size)
        mat = geom.rect_in_rect_transform(src_rect, dst_rect)
        inv_mat = inv(mat)
        scale = np.sqrt(det(mat))

        MA = Sd.MA
        disks = MA.graph['disks']
        
        im = Image.new('L', (raster_size, raster_size), (0))
        draw = ImageDraw.Draw(im)

        for bid in self.branch_ids:
            branch = Sd.grouper.branches[bid]
            for n in branch:

                xy = geom.affine_mul(mat, disks[n].center)
                r = disks[n].r*scale
                #brk()
                draw.ellipse([xy[0]-r, xy[1]-r, xy[0]+r, xy[1]+r], fill=255) #, outline='blue')

        return np.array(im)
    #endf

    def debug_path(self, Sd, path=[]):
        plt.cla()
        plt.figure(figsize=(8,8))
        plut.stroke_shape(Sd.MA.graph['shape'], 'k')
        oa.draw_skeleton(Sd.MA)
        if not path:
            path = self.path
        P = branch_contour(path, self.pos)
        plut.stroke_poly(P, 'r', closed=False, linewidth=1.5)
        plut.show()
    
    def debug_vertices(self, Sd, verts):
        plt.cla()
        plt.figure(figsize=(8,8))
        plut.stroke_shape(Sd.MA.graph['shape'], 'k')
        oa.draw_skeleton(Sd.MA)
        for v in verts:
            plut.fill_circle(self.pos[v], self.radii[v], 'c', alpha=0.4)
        plut.show()
        
        
    def debug_scaffold(self, Sd):
        plt.cla()
        plt.figure(figsize=(8,8))
        plut.stroke_shape(Sd.MA.graph['shape'], 'k')
        oa.draw_skeleton(Sd.MA)
        branches = graph_branches(self.scaffold)
        vpos = Sd.MA.graph['vpos']
        for branch in branches:
            P = branch_contour(branch, vpos)
            plut.stroke_poly(P, 'r', closed=False, linewidth=1.5)
        plut.show()
    
    
    def piecewise_smoothed(self, ds, smooth_k=10, degree=3, alpha=1., subd_weight=0.5):
        I = [0]
        P = self.points.T
        m = P.shape[0]
        
        corner_flags = self.corner_flags

        pieces = [[0]]
        for i in range(1, m-1):
            pieces[-1].append(i)
            if corner_flags[i]==1:
                pieces.append([i])

        pieces[-1].append(m-1)

        Y = np.zeros((3,0))

        def subdivide(X):
            X = X.T
            Y = [X[0]]
            w = [1.]
            for a, b in zip(X, X[1:]):
                Y.append(a + (b-a)*0.5)
                w.append(subd_weight)
                Y.append(b)
                w.append(1.)

            return np.array(Y).T, np.array(w)

        for i, piece in enumerate(pieces):
            m = len(piece)
            X = np.array([P[j] for j in piece]).T
            r = [self.radii[self.path[j]] for j in piece]
            X = np.vstack([X, r])
            w = None

            X, w = subdivide(X)
            w = w*0.1
            y = geom.smoothing_spline(0, X, ds=ds, smooth_k=smooth_k, degree=degree, alpha=alpha, w=w)
            if (i != len(pieces)-1):
                y = y[:,:-1]

            Y = np.hstack([Y, y])

        return Y
    
    def piecewise_bezier(self, ds, max_error, radius_smooth=None):
        I = [0]
        P = self.points.T
        m = P.shape[0]
        
        corner_flags = self.corner_flags

        pieces = [[0]]
        for i in range(1, m-1):
            pieces[-1].append(i)
            if corner_flags[i]==1:
                pieces.append([i])

        pieces[-1].append(m-1)

        #Y = np.zeros((3,0))
        bezier_pieces = []
        for i, piece in enumerate(pieces):
            X = np.array([P[j] for j in piece]).T
            X, I = geom.cleanup_contour(X, get_inds=True)
            piece = [piece[i] for i in I]
            r = [self.radii[self.path[j]] for j in piece]
            if i < len(pieces)-1:
                r[-1] = r[-2]
            if i > 0:
                r[0] = r[1]
            Xr = np.vstack([X, r])
            Xr = geom.uniform_sample(Xr, ds)
            #brk()
            
            u = centripetal_parameterization(Xr[:2,:], 0.5)
            beziers = fitCurve(Xr[:2,:].T, maxError=max_error)
            Yb = compute_beziers(beziers)
            yr = spline(Xr[2,:], Yb.shape[1], u=u, smooth_k=radius_smooth, degree=3)
            y = np.vstack([Yb, yr])
            y = geom.uniform_sample(y, ds)
            #if (i != len(pieces)-1):
            #    y = y[:,:-1]
            bezier_pieces.append(y)
        return bezier_pieces

    def piecewise_sampled(self, ds, merge=True):
        I = [0]
        P = self.points.T
        m = P.shape[0]
        
        corner_flags = self.corner_flags

        pieces = [[0]]
        for i in range(1, m-1):
            pieces[-1].append(i)
            if corner_flags[i]==1:
                pieces.append([i])

        pieces[-1].append(m-1)

        Y = np.zeros((3,0))
        sampled_pieces = []
        for i, piece in enumerate(pieces):
            m = len(piece)
            X = np.array([P[j] for j in piece]).T
            r = [self.radii[self.path[j]] for j in piece]
            if len(r) > 2:
                if i > 0:
                    r[0] = r[1] 
                if i < len(pieces)-1:
                    r[-1] = r[-2]
            y = np.vstack([X, r])
            y = geom.uniform_sample(y, ds)
            if (i != len(pieces)-1 and merge):
                y = y[:,:-1]
            sampled_pieces.append(y)
            #Y = np.hstack([Y, y])
        if merge:
            return np.hstack(sampled_pieces)
        return sampled_pieces


#endcls                
                
class JunctionParsing:
    """Handles transformation of junction types into a segmentation
    """
    def __init__(self, Sd):
        # Compute junction edges
        # Parse junctions 
        self.Sd = Sd
        self.branches = Sd.branches_for_incidence #graph_branches(Sd.MA)
        glob.Sd = Sd
        self.discarded = set()
        self.junction_nodes = set()
        self.discarded = Sd.disqualified_branches
        
        self.discarded_branches = []
        for bid in self.discarded:
            self.discarded_branches.append(Sd.grouper.branches[bid])
            
        #brk()
        # for jun in Sd.junctions:
        #     self.junction_nodes |= set(jun.forks)
        #     if 'discarded' in jun.data:
        #         for branch in jun.data['discarded']:
        #             self.discarded.add(BID(branch))
        #endfor
        self.valid_junctions = []
        for jun in Sd.junctions:
            if sd.is_topological(jun) or (not set(jun.forks) & Sd.morphological_tips):
                self.valid_junctions.append(jun)
        self.elbow_forks = set([n for n in Sd.elbows.keys()])
        self.flexure_nodes = set([n for n in Sd.flexures.keys()])
        # Label protrudinng branches that may be ambiguous
        self.T_protruding_edges = set()
        self.T_and_Y_junctions = {}
        self.T_and_TY_junctions = {}
        self.Y_junctions = {}
        for jun in self.valid_junctions:
            if jun.kind == 'T':
                self.T_protruding_edges.add(tuple(jun.branch[:2]))
                self.T_and_TY_junctions[jun.forks[0]] = jun
            elif jun.kind == 'Y' and jun.data['subtype'] == 'T':
                self.T_protruding_edges.add(tuple(jun.data['protruding_branch'][:2]))
                self.T_and_TY_junctions[jun.forks[0]] = jun
            if jun.kind == 'T' or jun.kind == 'Y':
                self.T_and_Y_junctions[jun.forks[0]] = jun
            if jun.kind == 'Y':
                self.Y_junctions[jun.forks[0]] = jun
                
        #endfor
        
        # Compound splits
        self.compound_glue = set() #<- "glue" nodes connecting compound splits
        self.compound = {}
        for jun in self.valid_junctions:
            if jun.kind == 'T':
                if len(jun.data['branches']) > 1:
                    self.compound[fs.branch_key(jun.branch[::-1])] = (jun.data['branches'], list(jun.C))
                    self.compound_glue |= jun.glue_nodes
                    
            elif jun.kind == 'crossing':
                con = Sd.connections[jun.data['key']]
                for s in jun.data['splits']:
                    split = Sd.splits[s]
                    if len(split.branches) > 1:
                        self.compound[fs.branch_key(split.protruding[::-1])] = (split.branches, list(split.C))
                    
                #for branches in [con.A, con.B]:
                #    if len(branches)==1:
                #        continue
                #    self.compound[fs.branch_key(branches[0][::-1])] = branches
                #endf
            #endif
        #endfor

        # Map crossings edge pairs
        self.crossing_edges = {}
        self.crossing_nodes = set() # <- Into crossing -> Out of crossing, alonng path
        self.crossing_splits = {} # <- map first node of branch in crossing to its split
        self.forks_to_crossings = {}
        
        for jun in self.valid_junctions:
            if jun.kind != 'crossing':
                continue
            con = Sd.connections[jun.data['key']]
            ba = con.A[0]
            bb = con.B[0] 
            if True:
                if True:
            # brk()
            # for ba in con.A:
            #     for bb in con.B:
                    a = tuple(ba[:2])
                    b = tuple(bb[:2])
                    split_a, split_b = jun.data['splits']
                    # Both traversal directions
                    self.crossing_edges[a[::-1]] = b
                    self.crossing_edges[b[::-1]] = a
                    self.crossing_nodes.add(a[0])
                    self.crossing_nodes.add(b[0])
                    self.crossing_splits[a[0]] = split_a
                    self.crossing_splits[b[0]] = split_b
            for f in jun.forks:
                self.forks_to_crossings[f] = jun
                
        #endfor
            
        # Ligatures
        features = Sd.fskel.features

        self.ligatures = set()
        self.fork_ligatures = defaultdict(set)
        self.fork_protruding_ligatures = defaultdict(set)
        self.crossing_ligatures = defaultdict(set) #<- indexed by each crossing fork
        self.crossing_paths = defaultdict(set)
        self.ligature_segments = []
        for jun in self.valid_junctions:
            if jun.kind in ['T', 'Y', 'elbow']:
                C = jun.C
                if jun.kind == 'Y': # and jun.data['subtype'] == 'T':
                    C = sd.fork_concavities(Sd, jun.forks[0])
                    #brk()
                #brk()
                C = list(C)
                Csalient = C
                
                # Use a loop here to handle also compound T case (which will have multiple branches)
                for jbranch in jun.data['branches']:
                    incident = sd.fork_incident_branches(Sd, jbranch[0]) #jun.forks[0])
                    for branch in incident:
                        # Ligatures along path (for all concavities)
                        lig, br = sd.ligature_and_non_ligature_segments(Sd, branch, C, consider_fork=True) #jun.C)
                        
                        if not br:
                            lig = lig[:-1]
                        if lig:
                            self.ligature_segments.append(lig)
                        self.ligatures |= set(lig)
                        self.fork_ligatures[jun.forks[0]] |= set(lig)

                        # Ligatures for protruding branch (only for most salient concavity)
                        lig, br = sd.ligature_and_non_ligature_segments(Sd, branch, Csalient) 
                        if not br:
                            lig, br = sd.ligature_and_non_ligature_segments(Sd, branch, Csalient, only_fork=True) #jun.C)
                        #brk()
                        if br:
                            self.fork_protruding_ligatures[jun.forks[0]] |= set(lig)

            elif jun.kind == 'crossing':
                con = Sd.connections[jun.data['key']]
                for branch in [con.A[0], con.B[0]]:
                    #brk()
                    lig, br = sd.ligature_and_non_ligature_segments(Sd, branch, jun.C)
                    #brk()
                    if not br:
                        lig = lig[:-1]
                    if lig:
                        self.ligature_segments.append(lig)
                    self.ligatures |= set(lig)
                    self.crossing_ligatures[branch[1]] = lig #set(lig)
                #endfor
                    
                crossing_path = jun.data['crossing_path'] # list(nx.shortest_path(Sd.MA, con.A[0], con.B[0]))
                lig, br = sd.ligature_and_non_ligature_segments(Sd, crossing_path, jun.C)
                if lig:
                    self.ligature_segments.append(lig)
                lig, br = sd.ligature_and_non_ligature_segments(Sd, crossing_path[::-1], jun.C)
                if lig:
                    self.ligature_segments.append(lig)
                        
                self.crossing_paths[frozenset(con.A[0][:2]+con.B[0][:2])] = crossing_path
            #endif
        #endfor
                    
        # Create paths from stroke scaffolds
        grouper = Sd.grouper
        groups = grouper.get_groups()
        #brk()
        self.paths = []
        self.crossing_nodes = set()
        for group in groups: #[::-1]:
            path, crossing_nodes = self.path_from_group(group)
            if path is None:
                continue
            
            self.paths.append(path)
            self.crossing_nodes |= crossing_nodes
        #endfor
        
        # Adjust oath
        self.adjust_blunt_tips()
        self.adjust_compound_splits()
        self.adjust_ligatures()
        
        # Label flexures and elbows along path
        for path in self.paths:
            path.label_elbows_and_flexures(Sd)
        
        # Glyph connectivity        
        self.compute_connectivity(Sd)
    #endf
        
    def path_from_group(self, group):
        Sd = self.Sd
        grouper = Sd.grouper
        G = nx.Graph()
        branches = []

        # Remove disqualified branches
        discarded_branches = []
        for id in group:
            bid = id[1]
            
            branch = grouper.branches[bid]
            
            if bid in self.discarded:
                discarded_branches.append(branch)
                continue
            
            for a, b in zip(branch, branch[1:]):
                G.add_edge(a, b)
            branches.append(branch)    
        
        # 
        comps = list(nx.connected_component_subgraphs(G))
        if not comps:
            print('path_from_group: No components')
            return None, []

        if len(comps) > 1:
            print('path_from_group: Multiple connected components for group considering just one')
            comps = sorted(comps, key=lambda c: -len(c))
            # Removing shortest part
            for comp in comps[1:]:
                cbranches = graph_branches(comp)
                for branch in cbranches:
                    oa.draw_branch(Sd.MA, branch, [0.,1.,1], linewidth=1.3)
                for n in comp.nodes():
                    remove_node_safe(G, n)
            #pdb.set_trace()
            pass
        
        # Find candidate nodes for traversal start
        force_neighbors = []
        keep_path_node = None
        terminals = [n for n in comps[0] if G.degree(n)==1]
        # when no degree one nodes are present we have a loop
        if not terminals:
            # Try to find a T or Y-junction to start
            F = [n for n in G if n in self.T_and_TY_junctions]
            if F:
                n = self.sort_nodes_top_left(F)
                jun = self.T_and_TY_junctions[n]
                
                if G.has_node(jun.branch[1]):
                    force_neighbors = [jun.branch[1]]
                    terminals = [n]
            # Or alternatively an top-left elbow
            if not terminals:
                e = self.find_loop_split_edge(G, self.elbow_forks)
                # or finally select a top-left edge
                if e is None:
                    e = self.find_loop_split_edge(G, set(G.nodes()))
                terminals = [e[0]]
                keep_path_node = e[0]
        #endif

        # Traversal
        start = terminals[0]
        if force_neighbors:
            bors = force_neighbors
        else:
            bors = list(G.neighbors(start))
        a, b = start, bors[0]
        visited={pair(a, b)} #<- edge pairs are needed to handle loops and crossings (see Old London S)
        path = [a,b]
        crossing_nodes = set()
        crossings = set()

        while 1:
            if (a,b) in self.crossing_edges:
                a2, b2 = self.crossing_edges[(a,b)]
                try:
                    crossing_path = list(nx.shortest_path(G, b, a2))
                except:
                    print("error in shortest path")
                    pdb.set_trace()
                    break
                
                path += crossing_path[1:] + [b2]
                crossing_nodes |= set(crossing_path[1:-1])
                crossings.add(frozenset([a,b,a2,b2]))
                
                a = a2
                b = b2
                visited |= set([pair(n1, n2) for n1, n2 in zip(path, path[1:])])
                continue
            
            if not G.has_node(b):  #<- this test, due to a bug in some cases, see Quake Std '8', we detect a false crossing 
                print('----- Group does not contain node ' + str(b)) 
                break
            bors = [n for n in G.neighbors(b) 
                        if pair(n, b) not in visited and 
                        (b, n) not in self.T_protruding_edges]
            if not bors: #len(bors) > 1 or not bors:
                break
            a, b = b, bors[0]
            path.append(b)
            visited.add(pair(a, b))
        #endwhile

        # Construct stroke from path             
        stroke_path = StrokePath(Sd, path, crossings, [id[1] for id in group])
        if keep_path_node is not None:
            stroke_path.elbow_nodes.add(keep_path_node)
        return stroke_path, crossing_nodes
    #endf
    
    def sort_nodes_top_left(self, candidate_nodes):
        MA = self.Sd.MA
        disks = MA.graph['disks']
        pos = {n:disks[n].center for n in candidate_nodes}
        candidate_nodes = sorted(candidate_nodes, key=lambda n: pos[n][0] + pos[n][1])
        n = candidate_nodes[0]
        return n
    
    def find_loop_split_edge(self, G, candidate_nodes):
        MA = self.Sd.MA
        disks = MA.graph['disks']

        nodes = set(G.nodes())
        candidate_nodes = list(nodes & candidate_nodes)
        if not candidate_nodes:
            return None
        n = self.sort_nodes_top_left(candidate_nodes)
        bors = list(G.neighbors(n))
        return n, bors[0]
    #endf

    def adjust_ligatures(self):
        Sd = self.Sd
        MA = Sd.MA
        disks = MA.graph['disks']
        
        for path in self.paths:
            spans = path.ligature_segments(self.ligatures)
            if not spans:
                continue
            #brk()
            # Strong flexure ligatures
            for n in path.path[1:-1]:
                
                if n in self.fork_ligatures and n in self.elbow_forks:
                    # Check if weak...
                    branch = Sd.elbows[n].branch
                    is_weak = disks[branch[-1]].r == 0. and len(branch)==2
                    if not is_weak:
                        path.adjust_elbow(Sd, n, self.fork_ligatures[n], Sd.elbows[n], avoiding=set(self.elbow_forks)-set([n]))
                #endif
            #endfor

            # Ligatures  along path (T-junctions, Y-junctions)
            for n in path.path[1:-1]:
                if n in self.fork_ligatures: 
                    # n is fork, adjust if it is not a strong flexure, these will be adjusted later
                    fork = n
                    if fork in self.elbow_forks:
                        continue
                    path.adjust_path_ligature(Sd, fork, self.fork_ligatures[fork], 
                                             avoiding=path.elbow_nodes) # avoiding=self.elbow_forks)
                #endif
            #endfor
            
            path.remove_nodes(self.compound_glue, avoiding=path.elbow_nodes) # self.elbow_forks)
            
            avoiding = path.elbow_nodes | (self.junction_nodes - set([path[0]]))
            if path[0] in self.fork_protruding_ligatures:
                path.remove_nodes(self.fork_protruding_ligatures[path[0]], avoiding=avoiding) 
            if path[-1] in self.fork_protruding_ligatures:
                path.remove_nodes(self.fork_protruding_ligatures[path[-1]], avoiding=avoiding) 

            nodes = set(path.complete_path)
            visited = set()
            def to_key(e1, e2):
                return frozenset(list(e1) + list(e2))
            
            for e1, e2 in self.crossing_edges.items():
                if to_key(e1, e2) in visited:
                    continue
                
                visited.add(to_key(e1, e2))
                
                # Check if along this path                
                if not  len(set(list(e1))&nodes)==2 or not len(set(list(e2))&nodes)==2:
                    continue
                
                # Sanity check, should not happen 
                if (not e1[0] in self.crossing_ligatures or
                    not e2[1] in self.crossing_ligatures):
                    #pdb.set_trace()
                    continue
                    
                # Construct ligature, including crossing path
                key = frozenset(list(e1) + list(e2))
                ligature_span = set(self.crossing_paths[key])
                ligature_span |= set(self.crossing_ligatures[e1[0]]) 
                ligature_span |= set(self.crossing_ligatures[e2[1]]) 
                
                if not ligature_span:
                    continue
                
                path.adjust_path_ligature(Sd, e1[1], ligature_span, 
                                          avoiding=self.elbow_forks)
                
            #endfor
            
            # Finally adjust double elbows
            path.adjust_double_elbows(Sd, cfg.elbow_intersection_reg)
        #endfor
    #endf

    def adjust_blunt_tips(self):
        Sd = self.Sd
        MA = Sd.MA
        disks = MA.graph['disks']
        features = Sd.fskel.features

        def adjust(path, n):
            MA = Sd.MA
            jun = Sd.blunt[n]
            branches = jun.data['branches']

            P = []
            #brk()
            for branch in branches:
                nodes = sd.traverse_without_T_junctions(Sd, branch) #traverse_directed_nodes(path.scaffold, branch[0], branch[1])
                tips = [n for n in nodes if MA.degree(n)==1]     
                #brk()
                tips = sorted(tips, key=lambda n: -geom.distance(disks[n].center, disks[branch[0]].center))
                if tips:
                    ptip = disks[tips[0]].center
                else:
                    ptip = disks[branch[-1]].center
                P.append(ptip)
                
                # jun = sd.find_tip_T_junction(Sd, branch)
                # if jun is not None:
                #     ptip = np.mean([features[c].pos for c in jun.C], axis=0)
                # else:
                #     tips = [n for n in sd.traverse_without_T_junctions(Sd, branch) if MA.degree(n)==1]        
                #     tips = sorted(tips, key=lambda n: -geom.distance(disks[n].center, disks[branch[0]].center))
                #     if tips:
                #         ptip = disks[tips[0]].center
                #     else:
                #         ptip = disks[branch[-1]].center
                # P.append(ptip)
            
            p = np.mean(P, axis=0)
            # p = (disks[branches[0][-1]].center + 
            #         disks[branches[1][-1]].center)/2
            path.pos[n] = p
            #path.radii[n] = geom.distance((disks[branches[0][-1]].center,
            #                               disks[branches[1][-1]].center
        for path in self.paths:
            #brk()
            if path[0] in Sd.blunt:
                adjust(path, path[0])
            if path[-1] in Sd.blunt:
                adjust(path, path[-1])
        #endfor
    #endf
                
    def adjust_compound_splits(self):
        Sd = self.Sd
        fskel = Sd.fskel
        MA = Sd.MA
        disks = MA.graph['disks']
        
        def adjust(Sd, path, key):
            #brk()
            branches, C = self.compound[key]
            rep = branches[0]
            path.remove_nodes(set(rep[:-2]))
            
            pfork = np.mean([fskel.feature_point(c) for c in C], axis=0)
            r = geom.distance(fskel.feature_point(C[0]), fskel.feature_point(C[1]))/2 # np.max([disks[branch[0]].r for branch in branches])
            ptip = np.mean([disks[branch[-1]].center for branch in branches], axis=0)
            path.pos[rep[-2]] = pfork
            path.radii[rep[-2]] = r
            path.pos[rep[-1]] = ptip
            path.radii[rep[-1]] = r
        
        
        for path in self.paths:
            if fs.branch_key(path.complete_path) in self.compound:
                adjust(Sd, path, fs.branch_key(path.complete_path))
            if fs.branch_key(path.complete_path[::-1]) in self.compound:
                adjust(Sd, path, fs.branch_key(path.complete_path[::-1]))
        #endfor
    #endf

    ### Glyph connectivity

    def find_path_indices(self, Sd, branch):
        I = []
        for i, path in enumerate(self.paths):
            if len(set(branch[:2])&set(path.complete_path))==2:
                I.append(i)
        if not I:
            
            for i, path in enumerate(self.paths):
                #brk()
                scaffold_branches = graph_branches(path.scaffold)
                for sbranch in scaffold_branches:
                    if len(set(branch[:2])&set(sbranch))==2:
                        #brk()
                        I.append(i)
        return I
    #endf

    def compute_link(self, Sd, jun):
        protruding_branch = jun.data['protruding_branch']
        if BID(protruding_branch) in self.discarded:
            return []
        host_branches = jun.data['host_branches']
        #brk()
        Ip = self.find_path_indices(Sd, protruding_branch)
        Ih = self.find_path_indices(Sd, host_branches[0])
        links = []
        if not Ip or not Ih:
            # This breaks for T-junctions that end in a blunt-tip branch
            # E.g. Manicotti Regular. Leaving for the moment, as that specific example breaks anyways
            # Also Balloon D Extra Bold 'B'
            #brk()
            return []
        fork = jun.forks[0]
        for ip in Ip:
            for ih in Ih:
                pathp = self.paths[ip]
                if pathp.starts_with(fork):
                    i = 0
                elif pathp.ends_with(fork):
                    i = 1
                else:
                    #pdb.set_trace()
                    print('broken link')
                    continue
                links.append(dict(linked_stroke=ih,
                                    link_stroke=ip,
                                    link_terminal=i))
        return links
    #endfor

    def compute_join(self, Sd, jun):
        root_branch = jun.data['root']
        if BID(root_branch) in self.discarded:
            return []
        #brk()
        strokes = self.find_path_indices(Sd, root_branch)
        joins = []
        if len(strokes) < 2:
            return []
        endnode = root_branch[-1]
        terminals = []
        for ip in strokes:
            path = self.paths[ip]
            if path.starts_with(endnode):
                i = 0
            elif path.ends_with(endnode):
                i = 1
            else:
                #pdb.set_trace()
                print('broken join')
                return []
            terminals.append(i)
        joins = [dict(strokes=strokes, terminals=terminals)]
        return joins
    #endfor

    def compute_connectivity(self, Sd):
        links = []
        joins = []
        terminals = []

        for jun in self.valid_junctions:
            if jun.kind == 'T' or (jun.kind == 'Y' and jun.data['subtype'] == 'T'):
                #brk()
                links += self.compute_link(Sd, jun)
        #endfor
        
        for jun in self.valid_junctions:
            if jun.kind == 'Y' and jun.data['subtype'] != 'T':
                #brk()
                joins += self.compute_join(Sd, jun)
        #endfor
        
        for i, path in enumerate(self.paths):
            if path.complete_path[0] not in self.T_and_Y_junctions:
                terminals.append(dict(stroke=i, terminal=0))
            if path.complete_path[-1] not in self.T_and_Y_junctions:
                terminals.append(dict(stroke=i, terminal=1))
        #endfor

        # Connectivity, note terminal indices are 0 or 1
        self.connectivity = {}
        self.connectivity['terminals'] = terminals
        self.connectivity['links'] = links
        self.connectivity['joins'] = joins
    #endf
            
    def rectify(self, paths=[], debug_draw=False):
        disks = self.Sd.MA.graph['disks']

        links = self.connectivity['links']
        links = sorted(links, key=lambda link: -self.paths[link['link_stroke']].length)
        
        if not paths:
            paths = self.paths
        for link in links:
            link_i = link['link_stroke']
            linked_i = link['linked_stroke']
            
            link_path = paths[link_i]
            linked_path = paths[linked_i]
            #brk()
            i = link['link_terminal']
            if i == 0:
                a, b = 0, 1
            else:
                a, b = -1, -2
            pa, pb = link_path.points[:,a], link_path.points[:,b]
            refp = disks[link_path.complete_path[a]].center
            P = linked_path.points.T
            intersections = []
            for j, (qa, qb) in enumerate(zip(P, P[1:])):
                if link_i == linked_i:
                    if j == 0:
                        continue
                    elif j == P.shape[0]-3:
                        break
                res, ins = geom.ray_segment_intersection(pb, pa, qa, qb)
                if res:
                    #brk()
                    intersections.append(ins)
                # This is for the case in which we already rectified and simplified,
                # so segment might cross 
                res, ins = geom.segment_intersection(pb, pa, qa, qb)
                if res:
                    #brk()
                    intersections.append(ins)
            #endfor
            
            if intersections:
                intersections = sorted(intersections, key=lambda ins: geom.distance(refp, ins))
                link_path.pos[link_path.path[a]] = intersections[0]
                
                if debug_draw:
                    plut.draw_line(link_path.pos[link_path.path[a]], link_path.pos[link_path.path[b]], 'k', linestyle=':')
            else:
                # Find end point of linked path that is closest to the original disk position
                n = link_path.complete_path[a]
                if n in disks:
                    disk_pos = disks[n].center
                    if geom.distance(P[0], disk_pos) < geom.distance(P[-1], disk_pos):
                        link_path.pos[link_path.path[a]] = P[0]
                    else:
                        link_path.pos[link_path.path[a]] = P[-1]
            #endif
        #endfor
        
        for join in self.connectivity['joins']:
            terminals = [-1 if t else 0 for t in join['terminals']]
            strokes = join['strokes']
            
            mid = np.mean([self.paths[i].points[:,j] for i,j in zip(strokes, terminals)], axis=0)
            for i, j in zip(strokes, terminals):
                path = self.paths[i]
                path.pos[path.path[j]] = mid
            #endfor
        #endfor
            
    #endf

    def straighten(self, thresh=1.):
        for path in self.paths:
            path.piecewise_straighten(thresh)
    #ennf

    def compute_stroke_areas(self, debug_points=False):
        Sd = self.Sd
        MA = Sd.MA
        points = MA.graph['points']
        disks = MA.graph['disks']

        self.stroke_areas = []

        # Compute all cuts
        cuts = []
        cut_rec = {}
        multitraced_root_cuts = {}
        multitraced_root_pts = {}
        for jun in self.valid_junctions:
            #brk()
            feature_cuts = compute_cuts_for_junction(Sd, jun)
            if jun.kind=='T':
                cut_rec[pair(*jun.C)] = feature_cuts[0]
            if jun.kind=='Y' and jun.data['subtype']=='multi':
                bid = BID(jun.branch)
                multitraced_root_cuts[bid] = feature_cuts
                # Add query point for multitraced root
                p = np.zeros(2)
                for pa, pb in feature_cuts:
                    p += (pa + pb)/2
                p /= 2
                multitraced_root_pts[bid] = p
                
            cuts.append(feature_cuts)
        #endfor

        connection_polygons = {}
        connection_centroids = {}
        connection_area = []
        for connection in Sd.connections.values():
            P = np.array([connection.hermite_a[0][0],
                    connection.hermite_b[1][0],
                    connection.hermite_b[0][0],
                    connection.hermite_a[1][0]]).T
            #plut.stroke_poly(P, 'm', zorder=1000000)
            for i in range(4):
                cuts.append([[P[:,i], P[:,(i+1)%4]]])
            id = frozenset(connection.A[0][:2] + connection.B[0][:2])
            connection_polygons[id] = P
            connection_centroids[id] = geom.centroid(P)
            if not connection_area:
                connection_area = [P]
            else:
                connection_area = clip.union(connection_area, [P])
        #endfor


        # Split the shape
        flat_cuts = sum(cuts, [])
        all_faces = planar_faces(Sd, points, flat_cuts, connection_polygons)
        # Remove faces overlapping with connection polys and strore multitraced faces
        faces = []
        print("%d faces"%(len(all_faces)))
        multitraced_root_faces = {}
        for face in all_faces:
            skip = False
            # for bid, p in multitraced_root_pts.items():
            #     if geom.point_in_shape(p, face):
            #         multitraced_root_faces[bid] = face
            #         skip = True
            #         break
            # for c in connection_centroids.values():                
            #     if geom.point_in_shape(c, face):
            #         #plut.fill_circle(c, 10, 'k')
            #         skip = True
            #         break
            if not skip:
                faces.append(face)
                
        self.faces = faces


        if cfg.debug_faces:
            for a, b in flat_cuts:
                plut.draw_line(a, b, 'r')
            for i, face in enumerate(faces):
                o = np.random.uniform(-40,40)*0.5
                plut.fill_shape([P + o for P in face], plut.default_color(i), alpha=0.5)
            #for i, poly in enumerate(connection_polygons.values()):
            #    plut.fill_poly(poly, plut.default_color(i + len(faces)))
            return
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
        src_rect = geom.bounding_box(Sd.shape, padding=20)
        raster_size = 256
        stroke_ims = []
        for path in self.paths:
            #brk()
            stroke_im = path.rasterize_stroke_scaffold(Sd, src_rect, raster_size)
            stroke_ims.append(stroke_im)
        
        if not self.paths:
            self.stroke_areas = []
            return
        
        # And assign to stroke with highest IoU
        stroke_faces = [[] for _ in self.paths]
        for face in faces:
                
            face_im = rasterize_shape(face, raster_size, src_rect=src_rect, get_im_and_mat=False)
            ious = []
            for stroke_im in stroke_ims:
                iou = image_overlap_amt(stroke_im, face_im)
                ious.append(iou)
            
            i = np.argmax(ious)
            #brk()
            stroke_faces[i].append(face)

        # Assign connection polygons
        for i, path in enumerate(self.paths):
            for id in path.crossings:
                if id in connection_polygons:
                    stroke_faces[i].append(connection_polygons[id])
        # Assign multitraced faces
        for i, path in enumerate(self.paths):
            for bid in path.branch_ids:
                if bid in multitraced_root_faces:
                    stroke_faces[i].append(multitraced_root_faces[bid])
                    
        # Compute stroke areas
        stroke_areas = []
        for faces in stroke_faces:
            stroke_areas.append(clip.multi_union(faces))
            
        cur = clip.multi_union(stroke_areas)
        ofs = cfg.planar_offset_amt*Sd.fskel.ds*0.25
        shape_offseted = clip.offset(Sd.shape, -ofs) #cfg.planar_offset_amt*Sd.fskel.ds)
        remaining_faces = clip.difference(shape_offseted, cur)
        
        for face in []: #remaining_faces:
            if face.shape[1] < 3:
                continue
            
            face = [face] #clip.offset(face, ofs) #cfg.planar_offset_amt*Sd.fskel.ds)
            p = geom.get_interior_point(face)
            if not geom.point_in_shape(p, shape_offseted):
                continue
            
            #plut.fill_circle(p, 10, 'm')
            in_con = False
            for con_poly in connection_polygons.values():
                if geom.point_in_poly(p, con_poly):
                    in_con = True
                    break
            #endfor connections
            
            if in_con:
                continue
                
            min_dist = np.inf
            min_stroke = -1
            
            for i, path in enumerate(self.paths):
                for bid in path.branch_ids:
                    branch = Sd.grouper.branches[bid]
                    for n in branch:
                        # Use weighted distance here to avoid influence of thin branches
                        d = geom.distance(p, disks[n].center) - disks[n].r
                        if d < min_dist:
                            min_dist = d
                            min_stroke = i
                            min_branch = branch
                            min_node = n
                #endfor bid
            #endfor path
            if min_stroke > -1:
                #brk()
                stroke_areas[min_stroke] = clip.union(stroke_areas[min_stroke], face)
            #endfor
        #endif
        self.stroke_areas = stroke_areas
    #endf

    # def compute_stroke_areas(self, debug_points=False):
    #     Sd = self.Sd
    #     fskel = Sd.fskel
    #     MA = Sd.MA
    #     points = MA.graph['points']
    #     disks = MA.graph['disks']

    #     self.stroke_areas = []

    #     # Compute all cuts
    #     cuts = []
    #     cut_rec = {}
    #     multitraced_root_cuts = {}
    #     for jun in Sd.junctions:
    #         #brk()
    #         feature_cuts = compute_cuts_for_junction(Sd, jun)
    #         if jun.kind=='T':
    #             cut_rec[pair(*jun.C)] = feature_cuts[0]
    #         if jun.kind=='Y' and jun.data['subtype']=='multi':
    #             multitraced_root_cuts[BID(jun.branch)] = feature_cuts
    #         cuts.append(feature_cuts)
    #     #endfor

    #     connection_polygons = {}
    #     for connection in Sd.connections.values():
    #         P = np.array([connection.hermite_a[0][0],
    #                 connection.hermite_b[1][0],
    #                 connection.hermite_b[0][0],
    #                 connection.hermite_a[1][0]]).T

    #         id = frozenset(connection.A[0][:2] + connection.B[0][:2])
    #         connection_polygons[id] = P
    #     #endfor

    #     #pdb.set_trace()
    #     connection_glue = set()
    #     for jun in Sd.junctions:
    #         if jun.kind == 'crossing':
    #             connection_glue |= set(jun.glue_nodes)
                
    #     # Split the shape
    #     flat_cuts = sum(cuts, [])
    #     faces, clip_shapes = planar_faces_clip(Sd, points, flat_cuts)
    #     self.faces = faces
        
    #     if cfg.debug_faces:
    #         for a, b in flat_cuts:
    #             plut.draw_line(a, b, 'r')
    #         for i, face in enumerate(faces):
    #             o = np.random.uniform(-40,40)*0.0
    #             plut.fill_shape([P + o for P in face], plut.default_color(i), alpha=0.5)
    #         for i, poly in enumerate(connection_polygons.values()):
    #             plut.fill_poly(poly, plut.default_color(i + len(faces)))
    #         return
    #     #endif

    #     marker_size = 7

    #     # Find candidate point for each branch
    #     # slow and ugly but make sure that we don't select points in cuts
    #     cut_polys = [offset_line(a, b, cfg.planar_offset_amt*2) for a, b in flat_cuts]
    #     def node_in_cut(n):
    #         #return False
    #         p = disks[n].center
    #         for P in cut_polys:
    #             if geom.point_in_poly(p, P):
    #                 return True
    #         return False
    #     branch_pos = {}
    #     ligatures = Sd.fskel.ligature_regions | self.ligatures
    #     for branch in self.branches:
    #         bid = BID(branch)
            
    #         # remove MAext tips
    #         ext_nodes = set()
    #         if disks[branch[-1]].r == 0:
    #             ext_nodes.add(branch[-1])
    #         if disks[branch[0]].r == 0:
    #             ext_nodes.add(branch[0])
            
            
    #         # Avoid ligatures and crossings
    #         if MA.degree(branch[0]) > 2:
    #             branch = branch[1:]
    #         if MA.degree(branch[-1]) > 2:
    #             branch = branch[:-1]
                
    #         nodes = set(branch) - ligatures - self.crossing_nodes - ext_nodes
    #         # And handle special case for multitraced
    #         if bid in multitraced_root_cuts:
    #             cuts = multitraced_root_cuts[bid]
    #             p = np.zeros(2)
    #             for pa, pb in cuts:
    #                 p += (pa + pb)/2
    #             p /= 2
    #             branch_pos[bid] = p
    #             if debug_points:
    #                 plut.fill_circle(p, marker_size, 'm')
    #             continue
    #         #endif
            
    #         # If there are no nodes we will try later with a nearest neighbor heuristic
    #         if not nodes:
    #             continue
            
    #         branch = [n for n in branch if n in nodes]
    #         branch = [n for n in branch if not node_in_cut(n)]
    #         if not branch:
    #             continue
    #         p = disks[branch[len(branch)//2]].center
    #         branch_pos[bid] = p
    #         if debug_points:
    #             plut.fill_circle(p, marker_size, 'b')
    #     #endfor

    #     stroke_areas = []
    #     visited_faces = set()
    #     for path in self.paths:
    #         area = []
    #         for bid in path.branch_ids:
    #             if not bid in branch_pos:
    #                 continue
    #             for i, face in enumerate(faces):
    #                 if geom.point_in_shape(branch_pos[bid], face):
    #                     area = clip.union(area, face)
    #                     visited_faces.add(i)
    #         for id in path.crossings:
    #             if id in connection_polygons:
    #                 area = clip.union(area, connection_polygons[id])
    #         stroke_areas.append(area)
    #     #brk()
    #     remaining_faces = set(list(range(len(faces)))) - visited_faces
        
    #     cur = clip.multi_union(stroke_areas)
    #     #brk()
    #     ofs = cfg.planar_offset_amt*Sd.fskel.ds*0.25
    #     shape_offseted = clip.offset(Sd.shape, -ofs) #cfg.planar_offset_amt*Sd.fskel.ds)
    #     #plut.stroke_shape(shape_offseted, 'r', linewidth=0.5)
    #     remaining_faces = clip.difference(shape_offseted, cur)
        
    #     for face in remaining_faces:
            
    #         #for i in remaining_faces:
    #         #face = faces[i]
    #         #if not face:
    #         #    continue
    #         #brk()
    #         if face.shape[1] < 3:
    #             continue
            
    #         face = [face] #clip.offset(face, ofs) #cfg.planar_offset_amt*Sd.fskel.ds)
    #         p = geom.get_interior_point(face)
    #         if not geom.point_in_shape(p, shape_offseted):
    #             continue
            
    #         #plut.fill_circle(p, 10, 'm')
    #         in_con = False
    #         for con_poly in connection_polygons.values():
    #             if geom.point_in_poly(p, con_poly):
    #                 in_con = True
    #                 break
    #         #endfor connections
            
    #         if in_con:
    #             continue
                
    #         min_dist = np.inf
    #         min_stroke = -1
            
    #         for i, path in enumerate(self.paths):
    #             for bid in path.branch_ids:
    #                 branch = Sd.grouper.branches[bid]
    #                 for n in branch:
    #                     # Use weighted distance here to avoid influence of thin branches
    #                     d = geom.distance(p, disks[n].center) - disks[n].r
    #                     if d < min_dist:
    #                         min_dist = d
    #                         min_stroke = i
    #                         min_branch = branch
    #                         min_node = n
    #             #endfor bid
    #         #endfor path
    #         if min_stroke > -1:
    #             #brk()
    #             stroke_areas[min_stroke] = clip.union(stroke_areas[min_stroke], face)
    #         #endfor
    #     #endif
    #     self.stroke_areas = stroke_areas
    # #endf

    def build_glyph(self, name, char, simplify_tol=0):
        ''' Build glyph structure for export'''
        strokes = []
        features = self.Sd.fskel.features
        
        def corner_flag(corner):
            if corner.kind == 'elbow':
                return 1
            elif corner.kind == 'flexure':
                return 2
            else:
                return 3
            
        ok_strokes = set()
        for i, path in enumerate(self.paths):
            P = path.points
            
            if len(P.shape) < 2 or P.shape[1] < 1:
                continue
                
            shape = self.stroke_areas[i]
            if not shape:
                continue
            
            stroke = {}
            stroke['P'] = np.array(P.T)
            stroke['shape'] = shape
            stroke['corner_flags'] = [corner_flag(path.corners[n]) if n in path.corners else 0 for n in path.path]
            stroke['corner_radii'] = [features[path.corners[n].fi].r if n in path.corners else 0 for n in path.path]
            
            stroke['Wv'] = [path.radii[n] for n in path.path]
            
            if path.segment_radii:
                stroke['W'] = np.array(path.segmment_radii)
            else:
                stroke['W'] = np.array(stroke['Wv'][:-1]) 
            
            strokes.append(stroke)
            ok_strokes.add(i)
            
        #endfor
        connectivity_rec = {}
        links = []
        for link in self.connectivity['links']: #.stroke_links:
            if (link['linked_stroke'] in ok_strokes and
                link['link_stroke'] in ok_strokes):
                links.append(link) 
    
        joins = []
        for join in self.connectivity['joins']: #.joins:
            #if join.end_node is None:
            #    continue
            if np.any([i not in ok_strokes for i in join['strokes']]):
                continue
            joins.append(join)
            
        terminals = []
        for term in self.connectivity['terminals']: #.terminals:
            if term['stroke'] in ok_strokes:
                #pdb.set_trace()
                terminals.append(term)
            
        connectivity_rec['terminals'] = terminals
        connectivity_rec['links'] = links
        connectivity_rec['joins'] = joins
        
        glyph = dict(strokes=strokes, 
                     connectivity=connectivity_rec, 
                     info=self.Sd.fskel.glyph_data, 
                     shape=self.Sd.fskel.shape)
        glyph['info']['name'] = name
        glyph['info']['char'] = char
    
        return glyph
    
    ### Drawing

    def draw_ligatures(self, color='r', linewidth=2):
        vpos = self.Sd.MA.graph['vpos']
        
        for seg in self.ligature_segments:
            P = branch_contour(seg, vpos)
            plut.stroke_poly(P, color, linewidth=linewidth, closed=False)
            
    def draw_path(self, path, color, linewidth=4):
        vpos = self.Sd.MA.graph['vpos']
        P = branch_contour(path, vpos)
        plut.stroke_poly(P, color, closed=False, linewidth=linewidth)
    #endf

    def draw_paths(self, linewidth=2, clr=None):
        for i, path in enumerate(self.paths):
            if clr is None:
                c = plut.default_color(i)
            else:
                c = clr
            path.draw(c, linewidth=linewidth)
    #endf

    def draw_sampled_strokes(self, ds, linewidth=0., alpha=0.5, clr=None):
        for i, path in enumerate(self.paths):
            if clr is None:
                c = plut.default_color(i)
            else:
                c = clr
            Y = path.piecewise_sampled(ds=ds)
            if linewidth > 0.:
                plut.stroke_poly(Y[:2,:], c, closed=False, alpha=alpha, linewidth=linewidth)
            else:
                for xyr in Y.T:
                    plut.fill_circle(xyr[:2], xyr[2], c, alpha=alpha)
    #endf

    def draw_sweep_strokes(self, ds, linewidth=0., smooth_k=10, degree=3, alpha=0.5, clr=None, centripetal_alpha=1.):
        for i, path in enumerate(self.paths):
            if clr is None:
                c = plut.default_color(i)
            else:
                c = clr
            Y = path.piecewise_smoothed(ds=ds, smooth_k=smooth_k, degree=degree, alpha=centripetal_alpha)
            if linewidth > 0.:
                plut.stroke_poly(Y[:2,:], c, closed=False, alpha=alpha, linewidth=linewidth)
            else:
                for xyr in Y.T:
                    plut.fill_circle(xyr[:2], xyr[2], c, alpha=alpha)
    #endf

    def draw_bezier_strokes(self, ds, linewidth=0., degree=3, alpha=0.5, clr=None, max_error=1., radius_smooth=None, end_radius=0):
        for i, path in enumerate(self.paths):
            if clr is None:
                c = plut.default_color(i)
            else:
                c = clr
            bezier_pieces = path.piecewise_bezier(ds, max_error, radius_smooth=radius_smooth)
            Y = np.hstack(bezier_pieces)
            
            if linewidth > 0.:
                plut.stroke_poly(Y[:2,:], c, closed=False, alpha=alpha, linewidth=linewidth)
                if end_radius > 0.:
                    plut.fill_circle(Y[:2,0], end_radius, c)
                    plut.fill_circle(Y[:2,-1], end_radius, c)
                    
            else:
                for xyr in Y.T:
                    plut.fill_circle(xyr[:2], xyr[2], c, alpha=alpha)
    #endf

    def rasterize_strokes(self, ds, raster_size=512, smooth=0., clamp_end_segments=True):
        padding = 0
        S = []
        for path in self.paths:
            padding = max(padding, np.max([path.radii[n] for n in path.path]))
            S.append(path.points)   
        src_rect = geom.bounding_box(S, padding)

        dst_rect = geom.make_rect(0, 0, raster_size, raster_size)
        mat = geom.rect_in_rect_transform(src_rect, dst_rect) 
        inv_mat = inv(mat)
        scale = np.sqrt(det(mat))

        strokes = []
        for i, path in enumerate(self.paths):
            im = Image.new('L', (raster_size, raster_size), (0))
            draw = ImageDraw.Draw(im)
            Y = path.piecewise_sampled(ds=ds)

            endp_1 = Y[:2,0]
            endr_1 = Y[2,0]*0.5
            endp_2 = Y[:2,-1]
            endr_2 = Y[2,-1]*0.5
            
            for xyr in Y.T:
                if clamp_end_segments:
                    if geom.distance(xyr[:2], endp_1) < endr_1:
                        continue
                    if geom.distance(xyr[:2], endp_2) < endr_2:
                        continue
                
                xy = geom.affine_mul(mat, xyr[:2])
                r = xyr[2]*scale
                #brk()
                draw.ellipse([xy[0]-r, xy[1]-r, xy[0]+r, xy[1]+r], fill=255) #, outline='blue')

            im = np.array(im)
            ctrs = find_contours(im)
            if ctrs:
                ctrs = geom.affine_mul(inv_mat, ctrs)
            if smooth > 0:
                ctrs = [geom.gaussian_smooth_contour(P, smooth) for P in ctrs]
            strokes.append(ctrs)
        #endfor
        return strokes
    #endf

    def piecewise_smoothed(self, ds, smooth_k=10, degree=3):
        I = [0]
        P = self.points.T
        m = P.shape[0]
        
        corner_flags = self.corner_flags

        pieces = [[0]]
        for i in range(1, m-1):
            pieces[-1].append(i)
            if corner_flags[i]==1:
                pieces.append([i])

        pieces[-1].append(m-1)

        Y = np.zeros((3,0))

        for i, piece in enumerate(pieces):
            m = len(piece)
            X = np.array([P[j] for j in piece]).T
            X = np.vstack([X, [self.radii[self.path[j]] for j in piece]])
            y = geom.smoothing_spline(0, P, ds=ds, smooth_k=smooth_k, degree=degree)
            if (i != len(pieces)-1):
                x = x[:,:-1]
            Y = np.hstack([X, y])

        return Y

    def draw_stroke_areas(self, alpha=0.8):
        for i, shape in enumerate(self.stroke_areas):
            #shape = [(P.T + np.random.uniform(-1,1,2)*20).T for P in shape]
            plut.fill_shape(shape, plut.default_color(i), alpha=alpha)
    #endf

    def debug_paths(self):
        Sd = self.Sd
        plt.cla()
        plt.figure(figsize=(8,8))
        plut.stroke_shape(Sd.MA.graph['shape'], 'k')
        oa.draw_skeleton(Sd.MA)
        self.draw_paths()
        plut.show(axis_limits=geom.bounding_box(Sd.MA.graph['shape'], 100))
    #endf

    def draw_radii(self, clr=None, alpha=0.25):
        for i, path in enumerate(self.paths):
            for n in path.path:
                if clr is None:
                    c = plut.default_color(i)
                else:
                    c = clr
                plut.fill_circle(path.pos[n], path.radii[n], c, alpha=alpha)
                
    def draw_segment_radii(self, clr=None, alpha=0.5):
        for i, path in enumerate(self.paths):
            P = path.points.T
            for a, b, r in zip(P, P[1:], path.segment_radii):
                if clr is None:
                    c = plut.default_color(i)
                else:
                    c = clr
                plut.ellipse_between(a, b, r, clr=c, alpha=alpha)
        
    def draw_stroke_orders(self, clr=None, size=30, alpha=0.5):
        for i, path in enumerate(self.paths):
            P = path.points.T
            p = P[0]
            if clr is None:
                c = plut.default_color(i)
            else:
                c = clr
            plt.text(*p, str(i+1), fontsize=7, color=c, backgroundcolor='k')
        
    def draw_corner_radii(self, clr='r'):
        features = self.Sd.fskel.features
        
        for i, path in enumerate(self.paths):
            P = path.points
            m = P.shape[1]
            for j in range(m):
                n = path.path[j]
                if n in path.corners:
                    plut.stroke_circle(P[:,j], features[path.corners[n].fi].r, clr)
 
    

def offset_line(a, b, w):
    d = b-a
    if np.linalg.norm(d) < 1e-10:
        d = np.array([1,0])
    x = geom.normalize(d)*w
    y = geom.perp(x) #*0.1
    x *= 3
    return np.array([a-x-y, b+x-y, b+x+y, a-x+y]).T
#endf


def planar_faces(Sd, points, cuts, connection_polygons):
    ''' Planar-map face creation. '''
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
    
    holes = geom.get_holes(S)
    planar = ag.PlanarMap(ag_shape, 2)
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
                has_hole = True
        return has_hole
    
    for i, face in enumerate(planar.result):
        if is_hole(i):
            continue
        
        in_pt = ag.polygon_interior_point(face)
        
        # Face should not be in connection polygon
        in_con = False
        for con_poly in connection_polygons.values():
            if geom.point_in_poly(in_pt, con_poly):
                in_con = True
                break
        
        if (not in_con and geom.point_in_shape(in_pt, S)):
            P = face.mat()
            # HACK. Current planar map implementation does not properly distinguish
            # exterior faces.
            # ins = clip.difference(P, shape)
            # a = abs(np.sum([abs(geom.polygon_area(Pf)) for Pf in ins]))
            # if a > 1000:
            #     print(a)
            #     continue
            
            faces.append([P])
    return faces
#endf

def planar_faces_clip(Sd, points, cuts, connection_polygons):
    ''' Hacky planar-map face creation. 
        The current planar map implementation is not sufficiently robust, 
        so using Clipper to imitate the effect through boolean ops'''
    ds = Sd.fskel.ds
    shape = Sd.shape
    S = shape
    offset = cfg.planar_offset_amt #*ds
    S = clip.offset(S, -offset)
    clip_shapes = [[offset_line(a, b, offset)] for a, b in cuts]
    for cs in clip_shapes:
        S = clip.difference(S, cs)
    faces = [clip.offset([P], offset*2) for P in S] #[[P] for P in S] #
    
    # #faces = [shape_intersection(face, shape) for face in faces]
    faces_diff = []
    m = len(faces)
    
    areas = [np.prod(geom.rect_size(geom.bounding_box(S))) for S in faces]
    for i in range(m):
        S = clip.union(faces[i], faces[i])
        if not S:
            continue
        for j in range(m):
            if i == j:
                continue
            if areas[j] >= areas[i]:
                continue
            if not faces[j]:
                continue
            #pdb.set_trace()
            S = clip.difference(S, faces[j])
            #pdb.set_trace()
        faces_diff.append(S)
    faces = faces_diff
    faces = [clip.intersection(face, shape) for face in faces]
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

    incident = sd.fork_incident_branches(Sd, fork, Sd.branches)
    branches = [branch for branch in incident if fs.branch_key(branch)==fs.branch_key(jun.data['root'])]
    pts = collect_branch_symmetric_points(Sd, branches) # [jun.data['root']]) #incident)

    hermite_pairs = fskel.feature_hermite_pairs(c)
    if cfg.debug_faces:
        draw_tangent(*hermite_pairs[0])
        draw_tangent(*hermite_pairs[1])

    cuts = []
    for p, t in hermite_pairs:
        align = []
        for i in pts:
            q = points[i]
            #plut.draw_line(p, q, 'k', alpha=0.5)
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
        lig, _ = fskel.ligature_and_non_ligature_segments(branch, C)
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
    protruding_branch = jun.data['protruding_branch']
    key = fs.branch_key(protruding_branch)
    for a, b in Sd.H.edges():
        split = Sd.splits[pair(a,b)]
        if fs.branch_key(split.protruding)==key:
            a, b = split.C
            ha, hb = sd.find_concavity_pair_side_hermite_pairs(fskel, a, b)
            return ha[0], hb[0]
            
    # Otherwise estimate cut        
    # Select tangent that is most aligned with the root
    pt,bt = sd.branch_protruding_hermite_point(Sd, jun.data['root'], jun.C) 
    
    p = fskel.feature_point(c)

    tangents = fskel.feature_tangents[c]
    # all points symmetric to protruding branch
    fork = jun.forks[0]
    incident = sd.fork_incident_branches(Sd, fork, Sd.branches)
    keys = set([fs.branch_key(jun.data['protruding_branch']), fs.branch_key(jun.data['root'])])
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
            d -= 1000
        ins, _ = sd.segment_branch_intersections(fskel, protruding_branch, p, q)
        if not ins:
            #brk()
            d -= 1000
        # Penalize intersections with connected component
        for br in jun.data['host_branches']:
            ins, _ = sd.segment_branch_intersections(fskel, br, p, q)
            if ins:
                #brk()
                d -= 1000
        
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
    
    ha, hb = sd.find_concavity_pair_side_hermite_pairs(fskel, a, b)

    # if cfg.debug_faces:
    #     tl = 100
    #     draw_tangent(*ha, 'r', tl)
    #     draw_tangent(*hb, 'r', tl)
        #draw_tangent(*split.hermite_pair[0], 'b', tl)
        #draw_tangent(*split.hermite_pair[1], 'b', tl)

    return ha[0], hb[0]
#endf


def compute_cuts_for_junction(Sd, jun):
    if jun.kind == 'T':
        return [T_junction_cut(Sd, jun.C)]
        
    elif jun.kind == 'Y':
        if jun.data['subtype'] == 'T':
            return [TY_junction_cut(Sd, jun)]
        #pdb.set_trace()
        cuts = Y_junction_cuts(Sd, jun)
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


def flip(p=0.5):
    return np.random.uniform() < p

def vflip(n, p=0.5):
    return (np.random.uniform(size=n) < 0.5).astype(int)


def decreasing_score(X):
    m = np.max(X)
    c = 0
    if len(X) < 2:
        return 0
    for a, b in zip(X, X[1:]):
        c += ((a-b)/m) #np.exp((a - b)/m-1)
    return np.exp(c-1)


def direction_score(stroke, dir, dist):
    if stroke.shape[1] < 2:
        return 0
    #brk()
    D = np.diff(stroke, axis=1).T
    v = 0.
    for d in D:
        #v += max(np.dot(d/dist, dir), 0)
        v += max(np.dot(geom.normalize(d), dir), 0)
        
    return v / len(D)

def direction_fittness(strokes, X, dir, dist):
    v = 0
    for i, flip in X:
        stroke = strokes[i]
        if flip:
            stroke = stroke[:,::-1]
        v += direction_score(stroke, dir, dist)
    return v / len(X)

def length_fittness(lengths, X):
    ''' Gives a highest score to an ordering from longest to shortest'''
    #if not hasattr(length_score, 'min'):
    #    length_score.min = cumdiv(np.sort([chord_length(ctr) for ctr in strokes]))
    #    length_score.max = cumdiv(invsort([chord_length(ctr) for ctr in strokes]))
        
    #v = (cumdiv([chord_length(strokes[i]) for i in range(len(strokes))])-length_score.min)/(length_score.max-length_score.min)
    return decreasing_score([lengths[i] for i,_ in X])


def decreasing_distance_score(stroke, x):
    ''' Gives a highest score to an ordering from longest to shortest'''
    #if not hasattr(length_score, 'min'):
    #    length_score.min = cumdiv(np.sort([chord_length(ctr) for ctr in strokes]))
    #    length_score.max = cumdiv(invsort([chord_length(ctr) for ctr in strokes]))
    v = decreasing_score([(x - p[0]) + 1 for p in stroke.T])
    return v

def decreasing_distance_fittness(strokes, X, x):
    v = 0.
    strokes_ordered = []
    
    for i, flip in X:
        stroke = strokes[i]
        if flip:
            stroke = stroke[:,::-1]
        strokes_ordered.append(stroke)
        #brk()
        #v += decreasing_distance_score(stroke, x)
    #return v / len(X)
    return decreasing_distance_score(np.hstack(strokes_ordered), x)

def turning_angle_fittness(strokes, X):
    v = 0.
    strokes_ordered = []
    
    for i, flip in X:
        stroke = strokes[i]
        if flip:
            stroke = stroke[:,::-1]
        strokes_ordered.append(stroke)
        #brk()
        #v += decreasing_distance_score(stroke, x)
    #return v / len(X)
    P = np.hstack(strokes_ordered)
    return 1. - np.cos(np.mean(np.abs(geom.turning_angles(P))))

    #return decreasing_distance_score(np.hstack(strokes_ordered), x)


def left_to_right_score(strokes, X):
    box = geom.bounding_box(strokes)
    r = box[1][0]
    return decreasing_distance_fittness(strokes, X, r)

def top_to_bottom_score(strokes, X):
    box = geom.bounding_box(strokes)
    t = box[0][1]
    return decreasing_distance_fittness(strokes, X, t)

                
def proximity_fitness(strokes, X, d_range):
    d_range = d_range*d_range
    p = 0.0
    n = X.shape[0]-1
    if not n:
        return 0.
    for i in range(n-1):
        a, order_a = X[i]
        b, order_b = X[i+1]
        sa = strokes[a]
        sb = strokes[b]
        pa = sa[:,-1] if order_a==0 else sa[:,0] 
        pb = sb[:,0] if order_b==0 else sb[:,-1] 
        
        d = np.dot(pa-pb, pa-pb)
        p += np.exp(-d / d_range) #dgaussian(d, 0.0, d_range)
    return p/n

def objective(strokes, lengths, X):
    box = geom.bounding_box(strokes)
    distance_range = max(geom.rect_w(box), geom.rect_h(box))
    v = 0
    v += proximity_fitness(strokes, X, distance_range)*0.6
    v += left_to_right_score(strokes, X)*0.3
    v += direction_fittness(strokes, X, geom.normalize(geom.vec(0,1)), distance_range)*0.4
    #v += direction_fittness(strokes, X, geom.normalize(geom.vec(0,-1)), distance_range)*0.3
    v += direction_fittness(strokes, X, geom.normalize(geom.vec(-1,1)), distance_range)*0.7
    v += direction_fittness(strokes, X, geom.normalize(geom.vec(1,0)), distance_range)*0.4
    
    v += top_to_bottom_score(strokes, X)*0.1
    v += length_fittness(lengths, X)*0.5
    v += turning_angle_fittness(strokes, X)*0.1
    return v
    
def gen_population(n_strokes, n):
    X = range(n_strokes)
    return [ np.c_[np.random.permutation(X), vflip(n_strokes)]
                for i in range(n) ]

def fittness( strokes, lengths, P ):
    return [ objective(strokes, lengths, X) for X in P ]
    
def selection( P, F ):
    # sort     
    I = np.argsort(-np.array(F))
    P = [P[i] for i in I]
    F = [F[i] for i in I]
    
    max_fit = F[0]
    mean_fit = np.mean(F)+1e-10
    
    pool = []
    
    for i in range(len(F)):
        f = F[i]
        e = f / mean_fit
        n = np.floor(e)
        p = e-n
        if flip(p):
            n = n+1
        
        for j in range(int(n)):
            pool.append(i)
    
    
    return P, F, pool

def indexof(X, v):
    return np.where(X==v)[0][0]
    
            
def pmx(a,b,n):
    a = np.array(a)
    for i in range(n):
        j = indexof(a, b[i])
        a[j] = a[i]
        a[i] = b[i]
    return a
    
def crossover( mom, dad ):
    n = mom.shape[0]
    c = n//2
    # pmx for ordering    
    seq = pmx(mom[:,0], dad[:,0], c)
    order = np.array(mom[:,1])
    order[:c] = dad[:c,1]
    
    return np.c_[seq, order]
   
def mutate(X, p):
    X = np.array(X)
    if flip(p):
        X[:,0] = np.random.permutation(X[:,0])
    if flip(p):
        X[:,1] = vflip(X.shape[0])
    return X
    
def fliph(X):
    return np.array([c for c in reversed(X.T)]).T
    
def reproduction( P, F, pool, keep_best=1 ):
    P_new = np.array(P)
    
    for i in range(keep_best, len(P)):        
        m = np.random.choice(pool)
        d = np.random.choice(pool)

        mom = np.array(P[m])
        dad = np.array(P[d])
        
        child = crossover(mom, dad) if flip() else crossover(dad, mom)
        child = mutate(child, 0.1) #1.0-(F[m]+F[d])/2)                
        P_new[i] = np.array(child)
    
    return P_new
    
glob = lambda: None
def optimize_stroke_orders( Jp, n_iter=150 ):
    glob.Jp = Jp
    # generate 
    strokes = [dce(path.points,0,0.5) for path in Jp.paths]
    lengths = [geom.chord_length(stroke) for stroke in strokes]
    
    P = gen_population( len(strokes), 20 )
    printfn = utils.print_same_line #print #
    for i in range(n_iter):
        F = fittness(strokes, lengths, P)
        P, F, pool = selection(P, F)
        printfn( 'iter %d of %d: score = %.3f'%(i+1, n_iter, F[0]))
        P = reproduction(P, F, pool)
    
    F = fittness(strokes, lengths, P)
    P, F, pool = selection(P, F)        
    
    # reordered strokse
    best = P[0]
    print(best)
    paths = []
    for i, flipped in best:
        path = Jp.paths[i]
        if flipped:
            path.path = path.path[::-1]
            path.complete_path = path.complete_path[::-1]
        paths.append(path)
    Jp.paths = paths
    

