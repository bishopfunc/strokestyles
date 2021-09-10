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

import strokestyles.feature_skeleton as fs
import strokestyles.stroke_decomposition as sd

from strokestyles.common import *

import strokestyles.pycpd as pycpd
reload(pycpd) 
from strokestyles.pycpd import affine_registration, rigid_registration

from numpy.linalg import det, inv
from itertools import combinations
import cv2

cfg = lambda : None
cfg.raster_size = 128
cfg.n_debug_dists = 7
cfg.shape_context_cost = 'Chi' # or Norm, EMD breaks
cfg.shape_context_full_affine = False
cfg.uniform_sampling_step = 20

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

def prepare_shape(shape, n=100):
    P = list(np.hstack(shape).T)
    np.random.shuffle(P)
    if len(P) < n:
        for i in range(n - len(P)):
            P.append(random.choice(P))
    return np.array(P).reshape((-1,1,2)).astype(np.int32)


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

def to_shape(S):
    return [np.array(P) for P in S]

def add_strokes(Sc, glyph):
    name = glyph['info']['name']
    char = glyph['info']['char']
    data = {'glyph_height':glyph['info']['height'], 'char':char}

    strokes = glyph['strokes']
    m = len(strokes)
    terminals = [set() for i in range(m)]
    for term in glyph['connectivity']['terminals']:
        terminals[term['stroke']].add(term['terminal'])
    for i in range(m):
        radii = strokes[i]['Wv']
        add_stroke(Sc, make_stroke_id(name, char, i),
                   to_shape(strokes[i]['shape']),
                   np.array(strokes[i]['P']),
                   radii,
                   len(terminals[i]),
                   data)
    
    Sc['num_strokes'][char] = m
    Sc['glyph_shapes'][char] = to_shape(glyph['shape'])
    Sc['name'] = name

def add_stroke(Sc, key, shape, path, radii, num_terminals, data={}):
    Sc['data'][key] = data
    Sc['shapes'][key] = shape
    Sc['paths'][key] = path
    Sc['radii'][key] = radii
    Sc['num_terminals'][key] = num_terminals

def compute_distance(kind, *args, **kwargs):
    if kind == 'jaccard':
        return jaccard_distance(*args, **kwargs)
    elif kind == 'jaccard_box':
        return jaccard_distance_box(*args, **kwargs) 
    #elif kind == 'jaccard_rigid':
    #    return jaccard_rigid_distance(*args, **kwargs)
    #elif kind == 'shape_context':
    #    return shape_context_distance(*args, **kwargs)
    #elif kind == 'Hausdorff':
    #    return hausdorff_distance(*args, **kwargs)
    print('Unknown distance type: ' + kind)
    return jaccard_distance(*args, **kwargs)

def compute_distances(Sc, kind='jaccard', debug_draw=True):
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

    if cfg.n_debug_dists > 0 and debug_draw:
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

    if cfg.n_debug_dists > 0 and debug_draw:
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

def char_indices(Sc):
    char_indices = {}
    for char, m in Sc['num_strokes'].items():
        char_indices[char] = [Sc['stroke_indices'][make_stroke_id(Sc['name'], char, i)] for i in range(m)]
    return char_indices

def compute_and_save_distances(Sc, path, kind='jaccard'):
    Sc['distances'] = compute_distances(Sc, kind)
    utils.save_json(dict(distances=Sc['distances'], char_indices=char_indices(Sc)), path)
#endf

### Clustering utils
from sklearn.cluster import AgglomerativeClustering #, OPTICS
from sklearn.neighbors import DistanceMetric, NearestNeighbors
from scipy.cluster.hierarchy import dendrogram, linkage, cophenet, fcluster
from scipy.spatial.distance import squareform

def cluster(clust, distances, distance_thresh=5):
    n = len(clust['shapes'])

    if distances.shape[0] == 1:
        clusters = [0]
        groups = [0 for i in range(n)]
        for i, group_id in enumerate(clusters):
            groups[i] = group_id
        return groups

    Z = linkage(squareform(distances), 'single')

    #clusters = fcluster(Z, k, criterion='maxclust')
    clusters = fcluster(Z, distance_thresh, criterion='distance')
    #clusters = fcluster(Z, 1, criterion='inconsistent')
    c, coph_dists = cophenet(Z, squareform(distances))
    print(c)

    groups = [0 for i in range(n)]
    for i, group_id in enumerate(clusters):
        groups[i] = group_id
    return groups


def group_similar_strokes(path, chars, fontname, thresh=0.52, dist_kind='Jaccard', debug_draw=True):
    similarity_data = FontDataSource(os.path.join(path, 'data/stroke_similarities'), 'sim')

    def make_name(txt):
        return txt + '%s_dist_%f_'%(dist_kind, distance_thresh)

    similarities = similarity_data.load_entry(fontname)
    with utils.perf_timer('clustering: ') as t:
        groups = cluster(similarities, similarities['distances'], thresh)

    if debug_draw:
        import strokestyles.glyph_export as ge
        glyph_dir = os.path.join(path, 'data/glyphs')

        mfig = plut.MultiFigure()
        mfig.begin(size=(1,1), max_cols=5)
        for char in chars:
            mfig.add_subplot()
            glyph = ge.load_glyph(glyph_dir, fontname, char)
            plut.stroke_shape(glyph['shape'], 'k')
            for i, stroke in enumerate(glyph['strokes']):
                key = make_stroke_id(fontname, char, i)
                cluster_id = groups[similarities['stroke_indices'][key]]
                shapes = [S for S in similarities['shapes'].values()]
                shape = shapes[similarities['stroke_indices'][key]]
                plut.fill_shape(shape, plut.default_color(cluster_id), alpha=0.8)
                mu = np.mean(np.hstack(shape), axis=1)
                plt.text(*mu, '%d'%cluster_id, color='k')
            plut.setup()
        mfig.end()

    return groups

def create_grouped_glyphs(path, chars, fontname, groups):
    import strokestyles.glyph_export as ge
    glyph_dir = os.path.join(path, 'data/glyphs')
    similarity_data = FontDataSource(os.path.join(path, 'data/stroke_similarities'), 'sim')
    similarities = similarity_data.load_entry(fontname)

    gglyphs = []
    for char in chars:
        glyph = ge.load_glyph(glyph_dir, fontname, char)
        g = {}
        g['shape'] = glyph['shape']
        g['clusters'] = defaultdict(list)
        for i, stroke in enumerate(glyph['strokes']):
            key = make_stroke_id(fontname, char, i)
            cluster_id = groups[similarities['stroke_indices'][key]]
            shapes = [S for S in similarities['shapes'].values()]
            shape = shapes[similarities['stroke_indices'][key]]
            g['clusters'][cluster_id].append(shape)
        gglyphs.append(g)
    return gglyphs
