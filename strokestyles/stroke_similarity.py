from importlib import reload
import time
import math, random
import pdb
import copy
import numpy as np
import os, sys
import matplotlib.pyplot as plt
import networkx as nx

from collections import (defaultdict,
                         namedtuple)
from itertools import (combinations, permutations)

from numpy.linalg import (det, inv, norm)
from scipy.linalg import (sqrtm)

import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
from autograff.geom.simplify import dce
import autograff.geom.clipper_wrap as clip
from autograff.algorithms import (UnionFind)
import autograff.geom.icp as icp

from autograff.gauss import *

from autograff.graph import (graph_branches,
                             incident_branches,
                             branch_contour,
                             remove_node_safe,
                             remove_edge_safe,
                             traverse_directed_nodes,
                             sort_nodes_deepest_first,
                             neighbor_list)

import csfs.casa as casa
import strokestyles.feature_skeleton as fs
import strokestyles.stroke_decomposition as sd
import strokestyles.sleeve_fitting as sleeve
import strokestyles.junction_parsing as jp
import strokestyles.similaritymeasures as sm

from strokestyles.common import *

import strokestyles.pycpd as pycpd
reload(pycpd) 
from strokestyles.pycpd import affine_registration, rigid_registration
import strokestyles.cpd as cpd
reload(cpd)
import strokestyles.cpd2 as cpd2
reload(cpd2)

from numpy.linalg import det, inv
from itertools import combinations
import cv2

cfg = lambda : None
cfg.raster_size = 128
cfg.n_debug_dists = 7
cfg.shape_context_cost = 'Chi' # or Norm, EMD breaks
cfg.shape_context_full_affine = False
cfg.uniform_sampling_step = 20
cfg.dtw_sampling_step = 20

def translate_poly(P, d):
    P = np.array(P)
    P[0,:] += d[0]
    P[1,:] += d[1]
    return P

def translate_shape(shape, d):
    return [translate_poly(P, d) for P in shape]

def jaccard_index(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src*dst
    return np.sum(intersection)/np.sum(union)

def mse(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    intersection = src*dst
    return np.sum(intersection)/(im_src.shape[0]*im_src.shape[1]) #np.sum(union)


def normalized_symmetric_difference(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src*dst
    return (np.sum(union)-np.sum(intersection))/np.sum(union)

def normalized_sided_difference(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src*dst
    return (np.sum(union)-np.sum(intersection))/np.sum(src)

def normalized_correlation(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    return np.sum(src*dst) / np.sqrt(np.sum(src)*np.sum(dst))

def cosine_similarity(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    return np.sum(src*dst) / (np.sqrt(np.sum(src)) * np.sqrt(np.sum(dst)))

def overlap_index(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    return np.sum(src*dst) / min(np.sum(src), np.sum(dst))

distance_types_and_fns = {'cos':lambda a, b: 1. - cosine_similarity(a, b),
                            'jaccard': lambda a, b: 1. - jaccard_index(a, b),
                            'corr': lambda a, b: 1. - normalized_correlation(a, b),
                            'overlap': lambda a, b: 1. - overlap_index(a, b),
                            'sided': normalized_sided_difference}
                            
def centroid(P):
    return np.mean(P, axis=1)
    box = geom.bounding_box(P)
    #plut.stroke_rect(box, 'r')
    return geom.rect_center(box)

def jaccard_distance(shape_1, shape_2, ref_size, raster_size=128, get_scaled_shapes=False, centering_type='centroid'):    
    ''' Jaccard distance over centered shapes'''
    # If ref_size is a tuple or list, it will hold size for each shape
    if geom.is_number(ref_size):
        ref_size_1, ref_size_2 = ref_size, ref_size
    else:
        ref_size_1, ref_size_2 = ref_size
    # We then scale the second to fit the first
    ratio = ref_size_1 / ref_size_2

    if cfg.uniform_sampling_step > 0:
        shape_1 = [geom.uniform_sample(P, cfg.uniform_sampling_step) for P in shape_1]
        shape_2 = [geom.uniform_sample(P, cfg.uniform_sampling_step) for P in shape_2]

    if shape_1:
        mu1 = centroid(np.hstack(shape_1))
        shape_1 = translate_shape(shape_1, -mu1)
    
    if shape_2:
        shape_2 = [P*ratio for P in shape_2]
        if centering_type=='centroid':
            mu2 = centroid(np.hstack(shape_2))
            shape_2 = translate_shape(shape_2, -mu2)
        elif centering_type=='rect':
            sz = max(ref_size_1, ref_size_2)
            box_1 = geom.bounding_box(shape_1)
            box_2 = geom.bounding_box(shape_2)
            tsm = geom.rect_in_rect_transform(box_2, box_1)
            shape_2 = geom.affine_mul(tsm, shape_2)
        elif centering_type=='rect_side':
            box_1 = geom.bounding_box(shape_1)
            box_2 = geom.bounding_box(shape_2)
            tsm = geom.rect_in_rect_side_transform(box_2, box_1)
            shape_2 = geom.affine_mul(tsm, shape_2)

    if not shape_1 or not shape_2:
        if get_scaled_shapes:
            return 1., shape_1, shape_2
        return 1.
        
    box = geom.bounding_box_fixed(shape_1 + shape_2, ref_size_1)

    im_1 = rasterize_shape(shape_1, raster_size, src_rect=box, get_im_and_mat=False)
    #pdb.set_trace()
    #im = cv2.cvtColor(im_1, cv2.COLOR_BGR2GRAY)
    #seqs = cv2.findContours(im_1, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE, (0,0))
    

    im_2 = rasterize_shape(shape_2, raster_size, src_rect=box, get_im_and_mat=False)
    jac = 1. - jaccard_index(im_1, im_2)
    #jac = mse(im_1, im_2)
    #jac = normalized_symmetric_difference(im_1, im_2)
    if get_scaled_shapes:
        return jac, shape_1, shape_2
    return jac


def jaccard_distance_box(shape_1, shape_2, ref_size, raster_size=128, get_scaled_shapes=False, centering_type='centroid'):    
    ''' Jaccard distance over centered shapes'''
    # If ref_size is a tuple or list, it will hold size for each shape
    if geom.is_number(ref_size):
        ref_size_1, ref_size_2 = ref_size, ref_size
    else:
        ref_size_1, ref_size_2 = ref_size
    # We then scale the second to fit the first
    ratio = ref_size_1 / ref_size_2
    
    sz = max(ref_size_1, ref_size_2)/2
    ref_rect = geom.make_centered_rect([0,0], [sz,sz])

    if shape_1:
        box = geom.bounding_box(shape_1)    
        tsm = geom.rect_in_rect_transform(box, ref_rect)
        shape_1 = geom.affine_mul(tsm, shape_1)
        if cfg.uniform_sampling_step > 0:
            shape_1 = [geom.uniform_sample(P, cfg.uniform_sampling_step)*1 for P in shape_1]
        
    if shape_2:
        box = geom.bounding_box(shape_2)
        tsm = geom.rect_in_rect_transform(box, ref_rect)
        shape_2 = geom.affine_mul(tsm, shape_2)
        if cfg.uniform_sampling_step > 0:
            shape_2 = [geom.uniform_sample(P, cfg.uniform_sampling_step)*1 for P in shape_2]
        

    if not shape_1 or not shape_2:
        if get_scaled_shapes:
            return 1., shape_1, shape_2
        return 1.
        
    box = geom.bounding_box_fixed(shape_1 + shape_2, sz*2)

    im_1 = rasterize_shape(shape_1, raster_size, src_rect=box, get_im_and_mat=False)
    im_2 = rasterize_shape(shape_2, raster_size, src_rect=box, get_im_and_mat=False)
    jac = 1. - cosine_similarity(im_1, im_2) #1. - jaccard_index(im_1, im_2)
    if get_scaled_shapes:
        return jac, shape_1, shape_2
    return jac

def dtw_path_distance(path_1, path_2, ref_size, get_scaled_shapes=False):    
    ''' Jaccard distance over centered shapes'''
    # If ref_size is a tuple or list, it will hold size for each shape
    if geom.is_number(ref_size):
        ref_size_1, ref_size_2 = ref_size, ref_size
    else:
        ref_size_1, ref_size_2 = ref_size

    if (not path_1.shape or path_1.shape[1] < 2 or 
        not path_2.shape or path_2.shape[1] < 2):
        if get_scaled_shapes:
            return 1000, path_1, path_2
    
    # We then scale the second to fit the first
    ratio = ref_size_1 / ref_size_2
    path_2 = path_2 * ratio

    ds = cfg.dtw_sampling_step
    A = geom.uniform_sample(path_1, ds)
    B = geom.uniform_sample(path_2, ds)

    if A.shape[1] > B.shape[1]:
        A, B = B, A

    tsm = icp.icp(B, A, max_iterations=3, scale=True)
    # tsm = geom.affine_map_segments(B.T, A.T) <- breaks for certain cases
    if np.any(np.isnan(tsm)):
        return 10., A, B
        pdb.set_trace()
        ca = np.mean(A, axis=1)
        cb = np.mean(B, axis=1)
        tsm = geom.trans_2d(ca - cb)
    
    B = geom.affine_mul(tsm, B)

    if geom.distance(B[:,-1], A[:,0]) < geom.distance(B[:,0], A[:,0]):
        B = B[:,::-1]
        
    dtw, d = sm.dtw(A.T, B.T)
    path = sm.dtw_path(d)
    dtw = dtw/len(path)
    dtw = 10 * (dtw / geom.chord_length(A))

    if get_scaled_shapes:
        return dtw, A, B
    return dtw


def to_affine(reg):
    if type(reg) == rigid_registration:
        mat = np.eye(3)
        mat[:2,:2] = reg.R.T * reg.s
        mat[:2,2] = reg.t
        return mat
    elif type(reg) == affine_registration:
        mat = np.eye(3)
        mat[:2,:2] = reg.B.T
        mat[:2,2] = reg.t
        return mat
    assert(0)
    return np.eye(3)

def compute_distance_types(shape_1, shape_2, ref_size, rigid=False, weight=0.1, iters=30, raster_size=128, get_scaled_shapes=False, centering_type='centroid'):  
    ''' Jaccard distance over shapes first aligned using Coherent Point Drift'''
    # If ref_size is a tuple or list, it will hold size for each shape
    if geom.is_number(ref_size):
        ref_size_1, ref_size_2 = ref_size, ref_size
    else:
        ref_size_1, ref_size_2 = ref_size
    # We then scale the second to fit the first
    ratio = ref_size_1 / ref_size_2

    path_iters = 0 #20
    shape_iters = 50
    
    too_much_scaling = False

    def rasterize(shape_1, shape_2):
        box = geom.bounding_box_fixed(shape_1 + shape_2, ref_size_1)
        im_1 = rasterize_shape(shape_1, raster_size, src_rect=box, get_im_and_mat=False)
        im_2 = rasterize_shape(shape_2, raster_size, src_rect=box, get_im_and_mat=False)
        return im_1, im_2

    dists = {kind:0 for kind in distance_types_and_fns.keys()}
    scale_factor = 1.

    if not shape_1 or not shape_2:
        if get_scaled_shapes:
            return dists, scale_factor, scale_factor, shape_1, shape_2
        return dists, scale_factor

    pre_translate = True
    # Pre-scale so we get and idea of the effective scalingn factor 
    # with respect to the glyph size
    shape_2 = [P*ratio for P in shape_2]
    
    # This is not necessary, but useful for visualization
    mu2 = centroid(np.hstack(shape_2))
        
    shape_2 = translate_shape(shape_2, -mu2)
    #path_2 = path_2 - mu2.reshape(-1,1)

    if cfg.uniform_sampling_step > 0:
        B = [geom.uniform_sample(P, cfg.uniform_sampling_step) for P in shape_1]
        A = [geom.uniform_sample(P, cfg.uniform_sampling_step) for P in shape_2]
    
    Ax = np.hstack(A).T #PA.T #
    Bx = np.hstack(B).T #PB.T #

    if not rigid:
        Abox = geom.bounding_box(Ax.T)
        Bbox = geom.bounding_box(Bx.T)
        mat = geom.rect_in_rect_transform(Abox, Bbox)
        Ax = geom.affine_mul(mat, Ax.T).T
        shape_2 = geom.affine_mul(mat, shape_2)
        A = geom.affine_mul(mat, A)

        scale_factor *= np.sqrt(det(mat))
        TAx, res = cpd2.register(Bx, Ax, 'translation', weight=weight, iters=10)
        shape_2 = [res.transform(P.T).T for P in shape_2]
        A = [res.transform(P.T).T for P in A]
        #scale_factor *= res.scale_factor
        Ax = TAx
    else:
        TAx, res = cpd2.register(Bx, Ax, 'similarity', weight=weight, iters=iters)
        shape_2 = [res.transform(P.T).T for P in shape_2]
        A = [res.transform(P.T).T for P in A]
        Ax = TAx
        scale_factor *= res.scale_factor

    im_1, im_2 = rasterize(shape_1, shape_2)
    for kind, fn in distance_types_and_fns.items():
        dists[kind] = fn(im_1, im_2)

    if get_scaled_shapes:
        return dists, scale_factor, shape_1, shape_2
    return dists, scale_factor


# def shape_context_rigid_distance(shape_1, shape_2, ref_size, raster_size=128, get_scaled_shapes=False, centering_type='centroid'):  
#     ''' Jaccard distance over shapes first aligned using Coherent Point Drift'''
#     # If ref_size is a tuple or list, it will hold size for each shape
#     if geom.is_number(ref_size):
#         ref_size_1, ref_size_2 = ref_size, ref_size
#     else:
#         ref_size_1, ref_size_2 = ref_size
#     # We then scale the second to fit the first
#     ratio = ref_size_1 / ref_size_2

#     if shape_1:
#         mu1 = centroid(np.hstack(shape_1))
#         shape_1 = translate_shape(shape_1, -mu1)
#     failed_fit = False

#     if shape_2:
#         shape_2 = [P*ratio for P in shape_2]
        
#         mu2 = centroid(np.hstack(shape_2))
            
#         shape_2 = translate_shape(shape_2, -mu2)
        
#         if cfg.uniform_sampling_step > 0:
#             B = [geom.uniform_sample(P, cfg.uniform_sampling_step) for P in shape_1]
#             A = [geom.uniform_sample(P, cfg.uniform_sampling_step) for P in shape_2]
    
#         Ax = np.hstack(A).T
#         Bx = np.hstack(B).T

#         res = cpd.registration_cpd(Ax, Bx, 'rigid', update_scale=False, w=0.1, tol=1e-5, maxiter=90)
#         shape_2 = [res.transformation.transform(P.T).T for P in shape_2]

#     if not shape_1 or not shape_2 or failed_fit:
#         if get_scaled_shapes:
#             return 1., shape_1, shape_2
#         return 1.

#     sc = cv2.createShapeContextDistanceExtractor()
#     if cfg.shape_context_cost=='Chi':
#         cost = cv2.createChiHistogramCostExtractor()
#         sc.setCostExtractor(cost) 
#     elif cfg.shape_context_cost=='Norm':
#         cost = cv2.createNormHistogramCostExtractor()
#         sc.setCostExtractor(cost) 
#     transformer = cv2.createThinPlateSplineShapeTransformer() # createAffineTransformer(False) #cfg.shape_context_full_affine) # Full affine or not
#     sc.setTransformAlgorithm(transformer)
#     sc.setImageAppearanceWeight(0.)
#     #pdb.set_trace()
#     s1 = prepare_shape(shape_1)
#     s2 = prepare_shape(shape_2)
#     dist = sc.computeDistance(s1, s2)

#     box = geom.bounding_box_fixed(shape_1 + shape_2, ref_size_1)

#     im_1 = rasterize_shape(shape_1, raster_size, src_rect=box, get_im_and_mat=False)
#     im_2 = rasterize_shape(shape_2, raster_size, src_rect=box, get_im_and_mat=False)
#     jac = 1. - jaccard_index(im_1, im_2)
#     if np.isnan(jac):
#         print('Invalid transformation')
#         jac = 1.1
#     if get_scaled_shapes:
#         return jac, shape_1, shape_2
#     return jac


def prepare_shape(shape, n=100):
    P = list(np.hstack(shape).T)
    np.random.shuffle(P)
    if len(P) < n:
        for i in range(n - len(P)):
            P.append(random.choice(P))
    return np.array(P).reshape((-1,1,2)).astype(np.int32)

def shape_context_distance_(shape_1, shape_2, ref_size, raster_size=128, get_scaled_shapes=False, centering_type='centroid'):    
    ''' Jaccard distance over shapes first aligned using Coherent Point Drift'''
    # If ref_size is a tuple or list, it will hold size for each shape
    if geom.is_number(ref_size):
        ref_size_1, ref_size_2 = ref_size, ref_size
    else:
        ref_size_1, ref_size_2 = ref_size
    # We then scale the second to fit the first
    ratio = ref_size_1 / ref_size_2

    sz = max(ref_size_1, ref_size_2)/2
    ref_rect = geom.make_centered_rect([0,0], [sz,sz])

    if shape_1:
        #mu1 = centroid(np.hstack(shape_1))
        #shape_1 = translate_shape(shape_1, -mu1)
        box = geom.bounding_box(shape_1)
        
        tsm = geom.rect_in_rect_transform(box, ref_rect)
        shape_1 = geom.affine_mul(tsm, shape_1)
        if cfg.uniform_sampling_step > 0:
            shape_1 = [geom.uniform_sample(P, cfg.uniform_sampling_step)*1 for P in shape_1]
        
    if shape_2:
        box = geom.bounding_box(shape_2)
        tsm = geom.rect_in_rect_transform(box, ref_rect)
        shape_2 = geom.affine_mul(tsm, shape_2)
        if cfg.uniform_sampling_step > 0:
            shape_2 = [geom.uniform_sample(P, cfg.uniform_sampling_step)*1 for P in shape_2]
        
        # shape_2 = [P*ratio for P in shape_2]
        # if centering_type=='centroid':
        #     mu2 = centroid(np.hstack(shape_2))
        #     shape_2 = translate_shape(shape_2, -mu2)
        # elif centering_type=='rect':
        #     box_1 = geom.bounding_box(shape_1)
        #     box_2 = geom.bounding_box(shape_2)
        #     tsm = geom.rect_in_rect_transform(box_2, box_1)
        #     shape_2 = geom.affine_mul(tsm, shape_2)
        # elif centering_type=='rect_side':
        #     box_1 = geom.bounding_box(shape_1)
        #     box_2 = geom.bounding_box(shape_2)
        #     tsm = geom.rect_in_rect_side_transform(box_2, box_1)
        #     shape_2 = geom.affine_mul(tsm, shape_2)

        # if cfg.uniform_sampling_step > 0:
        #     shape_2 = [geom.uniform_sample(P, cfg.uniform_sampling_step)*1 for P in shape_2]
                
    if not shape_1 or not shape_2:
        if get_scaled_shapes:
            return 1., shape_1, shape_2
        return 1.

    def to_contour(shape):
        P = np.hstack(shape).T
        np.random.shuffle(P)
        return P.reshape((-1,1,2)).astype(np.int32)
        #return [P.reshape((-1,1,2)) for P in shape]

    #https://stackoverflow.com/questions/28279301/using-opencv-to-recognise-similar-not-completely-identical-simple-images
    sc = cv2.createShapeContextDistanceExtractor()
    if cfg.shape_context_cost=='Chi':
        cost = cv2.createChiHistogramCostExtractor()
        sc.setCostExtractor(cost) 
    elif cfg.shape_context_cost=='Norm':
        cost = cv2.createNormHistogramCostExtractor()
        sc.setCostExtractor(cost) 
    transformer = cv2.createThinPlateSplineShapeTransformer() # createAffineTransformer(False) #cfg.shape_context_full_affine) # Full affine or not
    sc.setTransformAlgorithm(transformer)
    sc.setImageAppearanceWeight(0.)
    #pdb.set_trace()
    s1 = prepare_shape(shape_1)
    s2 = prepare_shape(shape_2)
    dist = sc.computeDistance(s1, s2)

    if get_scaled_shapes:
        return dist, shape_1, shape_2
    return dist

def hausdorff_distance(shape_1, shape_2, ref_size, raster_size=128, get_scaled_shapes=False, centering_type='centroid'):    
    # If ref_size is a tuple or list, it will hold size for each shape
    if geom.is_number(ref_size):
        ref_size_1, ref_size_2 = ref_size, ref_size
    else:
        ref_size_1, ref_size_2 = ref_size
    # We then scale the second to fit the first
    ratio = ref_size_1 / ref_size_2

    if shape_1:
        mu1 = centroid(np.hstack(shape_1))
        shape_1 = translate_shape(shape_1, -mu1)
        if cfg.uniform_sampling_step > 0:
            shape_1 = [geom.uniform_sample(P, cfg.uniform_sampling_step) for P in shape_1]

    if shape_2:
        shape_2 = [P*ratio for P in shape_2]
        if centering_type=='centroid':
            mu2 = centroid(np.hstack(shape_2))
            shape_2 = translate_shape(shape_2, -mu2)
        elif centering_type=='rect':
            box_1 = geom.bounding_box(shape_1)
            box_2 = geom.bounding_box(shape_2)
            tsm = geom.rect_in_rect_transform(box_2, box_1)
            shape_2 = geom.affine_mul(tsm, shape_2)
        elif centering_type=='rect_side':
            box_1 = geom.bounding_box(shape_1)
            box_2 = geom.bounding_box(shape_2)
            tsm = geom.rect_in_rect_side_transform(box_2, box_1)
            shape_2 = geom.affine_mul(tsm, shape_2)

        if cfg.uniform_sampling_step > 0:
            shape_2 = [geom.uniform_sample(P, cfg.uniform_sampling_step) for P in shape_2]
                
    if not shape_1 or not shape_2:
        if get_scaled_shapes:
            return 1., shape_1, shape_2
        return 1.

    def to_contour(shape):
        P = np.hstack(shape).T
        return P.reshape((-1,1,2)).astype(np.int32)
        #return [P.reshape((-1,1,2)) for P in shape]

    #https://stackoverflow.com/questions/28279301/using-opencv-to-recognise-similar-not-completely-identical-simple-images
    sc = cv2.createHausdorffDistanceExtractor()
    
    s1 = to_contour(shape_1)
    s2 = to_contour(shape_2)
    dist = sc.computeDistance(s1, s2)

    if get_scaled_shapes:
        return dist, shape_1, shape_2
    return dist





def make_stroke_id(name, char, index):
    return name + '_' + char + '_' + str(index)

def create_stroke_clusters(name):
    return dict(shapes={}, paths={}, radii={}, data={}, distances={}, angles={}, num_strokes={}, num_terminals={}, glyph_shapes={}, pairwise_distances={}, name=name)

def add_strokes(Sc, Jp, name, char):
    data = {'glyph_height':Jp.Sd.fskel.glyph_data['height'], 'char':char}
    m = len(Jp.stroke_areas)
    terminals = [set() for i in range(m)]
    for term in Jp.connectivity['terminals']:
        terminals[term['stroke']].add(term['terminal'])
    for i in range(m):
        radii = np.array([ Jp.paths[i].radii[n] for n in Jp.paths[i].path])
        add_stroke(Sc, make_stroke_id(name, char, i), Jp.stroke_areas[i], Jp.paths[i].points, radii, len(terminals[i]), data)
    
    Sc['num_strokes'][char] = m
    Sc['glyph_shapes'][char] = Jp.Sd.shape
    Sc['name'] = name

def add_stroke(Sc, key, shape, path, radii, num_terminals, data={}):
    Sc['data'][key] = data
    Sc['shapes'][key] = shape
    Sc['paths'][key] = path
    Sc['radii'][key] = radii
    Sc['num_terminals'][key] = num_terminals

# class StrokeClusters:
#     def __init__(self):
#         self.shapes = {}
#         self.data = {}
#         self.distances = {}
#         self.num_strokes = {}

#     @property
#     def size(self):
#         return len(self.shapes)

#     def add_strokes(self, Jp, name, char):
#         data = {'glyph_height':Jp.Sd.fskel.glyph_data['height']}
#         m = len(Jp.stroke_areas)
#         for i in range(m):
#             self.add_stroke(make_stroke_id(name, char, i), Jp.stroke_areas[i], data)
#         self.num_strokes[char] = m

#     def add_stroke(self, key, shape, data={}):
#         self.data[key] = data
#         self.shapes[key] = shape
# #endf

def get_dist_fun(kind):
    if kind == 'jaccard':
        return jaccard_distance
    elif kind == 'shape_context':
        return shape_context_distance
    elif kind == 'Hausdorff':
        return hausdorff_distance
    print('Unknown distance type: ' + kind)
    return jaccard_distance

def compute_distance(kind, *args, **kwargs):
    if kind == 'jaccard':
        return jaccard_distance(*args, **kwargs)
    elif kind == 'jaccard_box':
        return jaccard_distance_box(*args, **kwargs) 
    elif kind == 'jaccard_rigid':
        return jaccard_rigid_distance(*args, **kwargs)
    elif kind == 'shape_context':
        return shape_context_distance(*args, **kwargs)
    elif kind == 'Hausdorff':
        return hausdorff_distance(*args, **kwargs)
    print('Unknown distance type: ' + kind)
    return jaccard_distance(*args, **kwargs)

def compute_distances(Sc, kind='jaccard'):
    Sc['stroke_indices'] = {key:i for i, (key, shape) in enumerate(Sc['shapes'].items())}
    Sc['keys'] = [key for key in Sc['shapes'].keys()]

    data = [entry for entry in Sc['data'].values()]
    shapes = [shape for shape in Sc['shapes'].values()]
    num_terminals = [T for T in Sc['num_terminals'].values()]

    glyph_shapes = [shape for shape in Sc['glyph_shapes'].values()]

    n = len(shapes)
    distances = np.zeros((n,n))
    combs = list(combinations(range(n), 2))
    for i in range(n):
        combs.append((i,i))

    if cfg.n_debug_dists > 0:
        nn = min(n, cfg.n_debug_dists)
        plut.figure(nn, nn)
        for i, shape in enumerate(shapes[:nn]):
            glyph_shape = Sc['glyph_shapes'][data[i]['char']]
            box = geom.bounding_box(glyph_shape, padding=100)
            plt.subplot2grid((nn+1, nn+1), (i+1, 0))
            plut.fill_shape(shape, 'c')
            plut.setup(axis_limits=box)
            plt.subplot2grid((nn+1, nn+1), (0,i+1))            
            plut.fill_shape(shape, 'm')
            plut.setup(axis_limits=box)
        #endfor
    #endif

    scaled_input = [[[] for j in range(n)] for i in range(n)]

    with perf_timer('%d distances'%(len(combs))) as t:
        for k, (i, j) in enumerate(combs):
            utils.print_same_line('evaluating distance %d of %d'%(k,len(combs)))
                #pdb.set_trace()
                
            # dists, scale_factor, S1, S2 = compute_distance_types(shapes[i], shapes[j], data[i]['glyph_height'],
            #             get_scaled_shapes=True, rigid=False, weight=0.1, iters=30)

            # d = dists[kind]

            d, S1, S2 = compute_distance(kind, shapes[i], shapes[j], data[i]['glyph_height'], get_scaled_shapes=True)
            if num_terminals[i] != num_terminals[j]:
                d = 1.
            scaled_input[i][j] = scaled_input[j][i] = [S1, S2]
            distances[i,j] = distances[j,i] = d
    
   
    #distances /= maxdist
    #distances = np.exp(-distances)

    if cfg.n_debug_dists > 0:
        if len(distances):
            maxdist = np.max(distances)
            for i in range(nn):
                for j in range(nn):
                    plt.subplot2grid((nn+1, nn+1), (i+1,j+1))
                    #plt.title('%.1f'%(distances[i,j]))
                    
                    if scaled_input[i][j]:
                        #if dist_measure == "MSE":
                        plut.fill_shape(scaled_input[i][j][0], 'c', alpha=max(0.1, distances[i,j]/maxdist))
                        plut.fill_shape(scaled_input[i][j][1], 'm', alpha=max(0.1, distances[i,j]/maxdist))

                    S = scaled_input[i][j][0] + scaled_input[i][j][1]
                    if S:
                        try:
                            c = np.mean(np.hstack(S), axis=1)
                            plt.text(*c, '%.3f'%(distances[i,j]), color='k', fontsize=7)
                        except ValueError:
                            print('Degenerate shape')
                    
                    plut.setup()
                #endfor
            #endfor
        plt.show()
    #endif
    return distances
#endf



def compute_pairwise_distances(Sc_i, Sc_j, rigid=True, weight=0.1, iters=30): #centering_type='centroid'):
    Scs = [Sc_i, Sc_j]
    # Assume these have been computed 
    for Sc in Scs:
        if not Sc['stroke_indices']:
            Sc['stroke_indices'] = {key:i for i, (key, shape) in enumerate(Sc['shapes'].items())}
            Sc['keys'] = [key for key in Sc['shapes'].keys()]

    data = [[entry for entry in Sc['data'].values()] for Sc in Scs]
    shapes = [[shape for shape in Sc['shapes'].values()] for Sc in Scs] 
    paths = [[path for path in Sc['paths'].values()] for Sc in Scs]
    radii = [[R for R in Sc['radii'].values()] for Sc in Scs]
    
    n = len(shapes[0])
    m = len(shapes[1])
    
    # n = min(n, cfg.n_debug_dists)
    # m = min(m, cfg.n_debug_dists)
    distances = {kind: np.zeros((n,m)) for kind in distance_types_and_fns.keys()}
    scale_factors = np.zeros((n,m))
    
    if cfg.n_debug_dists > 0:
        nn = min(min(n, m), cfg.n_debug_dists)
        plut.figure(nn*2, nn*2)
        for k in range(2):
            Sc = Scs[k]
            for i, shape in enumerate(shapes[k][:nn]):
                glyph_shape = Sc['glyph_shapes'][data[k][i]['char']]
                path = paths[k][i] 
                box = geom.bounding_box(glyph_shape, padding=100)
                if k==0:
                    plt.subplot2grid((nn+1, nn+1), (i+1, 0))
                    clr = 'c'
                else:
                    plt.subplot2grid((nn+1, nn+1), (0,i+1))
                    clr = 'm'
                plut.fill_shape(shape, clr)
                plut.setup(axis_limits=box)
            #endfor
        #endfor
    #endif

    scaled_input = [[[] for j in range(m)] for i in range(n)]

    def reflect(P):
        P = np.array(P)
        P[1,:] = -P[1,:]
        return P
    with perf_timer('%d distances\n'%(n*m)) as t:
        k = 0
        for i in range(n):
            for j in range(m):
                # if i==j:
                #     brk()
                if cfg.n_debug_dists > 0 and i < nn and j < nn:
                    plt.subplot2grid((nn+1, nn+1), (i+1,j+1))
                utils.print_same_line('evaluating distance %d of %d'%(k+1,n*m))
                k += 1

                angs = [0.] #, np.pi+np.pi/2]
                mats = [np.diag([1,1,1]), np.diag([-1,1,1])] #, np.diag([1,-1,1]), np.diag([-1,-1,1])]
                results = []
                for ang in angs:
                #ang = 0
                #for mat in mats:
                    Sdst = shapes[0][i] # # [reflect(P) for P in shapes[0][i]] #shapes[0][i] #
                    S = geom.affine_mul(geom.rot_2d(ang), shapes[1][j])
                    #S = geom.affine_mul(mat, shapes[1][j])
                    dists, scale_factor, S1, S2 = compute_distance_types(Sdst, S, 
                        (data[0][i]['glyph_height'], data[1][j]['glyph_height']), get_scaled_shapes=True, rigid=rigid, weight=weight, iters=iters)
                    results.append((dists, S1, S2, ang))
                results = sorted(results, key=lambda res:res[0]['cos'])
                d, S1, S2, ang = results[0]
                scale_factors[i][j] = scale_factor #mat
                scaled_input[i][j] =  [S1, S2]
                # elif kind == 'dtw':
                #     d, path_1, path_2 = dtw_path_distance(paths[0][i], paths[1][j], (data[0][i]['glyph_height'], data[1][j]['glyph_height']), get_scaled_shapes=True)
                #     scaled_input[i][j] =  [path_1, path_2]
                # else:
                #     d, S1, S2 = compute_distance(kind, shapes[0][i], shapes[1][j], (data[0][i]['glyph_height'], data[1][j]['glyph_height']), get_scaled_shapes=True, centering_type=centering_type)
                #     scaled_input[i][j] =  [S1, S2]
                
                for kind in distance_types_and_fns.keys():
                    key = kind
                    #if rigid:
                    #    key = key + '_rigid'
                    distances[key][i,j] = d[kind]
                scale_factors[i, j] = scale_factor

                if cfg.n_debug_dists > 0 and i < nn and j < nn:
                    if scaled_input[i][j]:                       
                        plut.fill_shape(scaled_input[i][j][0], 'c', alpha=0.5)
                        plut.fill_shape(scaled_input[i][j][1], 'm', alpha=0.5)
                    #endif

                    plt.text(0,0, 'w:%f, it:%d, d:%.3f s:%.3f'%(weight, iters, distances['cos'][i,j], scale_factors[i,j]), color='k', fontsize=10)
                    plut.setup()
                #endif
            #endf
        #endf
    #endwhile
    
    if cfg.n_debug_dists > 0:
        plt.show()
        
    return distances, scale_factors
#endf



def char_indices(Sc):
    char_indices = {}
    for char, m in Sc['num_strokes'].items():
        char_indices[char] = [Sc['stroke_indices'][make_stroke_id(Sc['name'], char, i)] for i in range(m)]
    return char_indices

def compute_and_save_distances(Sc, path, kind='jaccard'):
    Sc['distances'] = compute_distances(Sc, kind)
    utils.save_json(dict(distances=Sc['distances'], char_indices=char_indices(Sc)), path)
#endf

def compute_and_save_pairwise_distances(Sc_i, Sc_j, json_path, rigid=True, weight=0.1, iters=30):
    name_i = Sc_i['name']
    name_j = Sc_j['name']
    path_i = os.path.join(json_path, name_i + '_' + name_j + '.json')
    path_j = os.path.join(json_path, name_j + '_' + name_i + '.json')

    distances, scale_factors = compute_pairwise_distances(Sc_i, Sc_j, rigid=rigid, weight=weight, iters=iters)
    #brk()
    store_pairwise_distances(Sc_i, Sc_j, json_path, distances, scale_factors)
    distances = {key: dist.T for key, dist in distances.items()}
    scale_factors = 1. / scale_factors.T
    #angles = -angles.T #<- will break
    store_pairwise_distances(Sc_j, Sc_i, json_path, distances, scale_factors)
#endf

def store_pairwise_distances(Sc_i, Sc_j, json_path, distances, scale_factors):
    name_i = Sc_i['name']
    name_j = Sc_j['name']
    path = os.path.join(json_path, name_i + '_' + name_j + '.json')
    Sc_i['pairwise_distances'][name_j] = distances
    if not 'scale_factors' in Sc_i:
        Sc_i['scale_factors'] = {}
    Sc_i['scale_factors'][name_j] = scale_factors
    utils.save_json(dict(distances=distances,
                         scale_factors=scale_factors,
                         char_indices_i=char_indices(Sc_i), 
                         char_indices_j=char_indices(Sc_j)), path)


def cluster(Sc, distance_thresh):
    from scipy.cluster.hierarchy import dendrogram, linkage, cophenet, fcluster
    from scipy.spatial.distance import squareform

    n = len(Sc['shapes'])
    distances = Sc['distances'] #[distance_kind]

    ids_to_groups = defaultdict(set)
    groups = [0 for i in range(n)]

    if distances.shape[0] == 1:
        clusters = [0]
        groups = [0 for i in range(n)]
        for i, group_id in enumerate(clusters):
            groups[i] = group_id
            ids_to_groups[group_id].add(i)
        return groups, ids_to_groups

    # Single linkage hierarchichal clustering
    Z = linkage(squareform(distances), 'single')    
    clusters = fcluster(Z, distance_thresh, criterion='distance')
    ids_to_groups = defaultdict(set)
    
    for i, group_id in enumerate(clusters):
        groups[i] = group_id
        ids_to_groups[group_id].add(i)
    return groups, ids_to_groups
