#!/usr/bin/env python3
#%%
from importlib import reload
_r = reload
from collections import namedtuple
import os, sys, json
import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
import autograff.geom.euler_spiral as es
import autograff.ttf as ttf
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
import strokestyles.draw as dd
from matplotlib.gridspec import GridSpec
reload(config)
reload(fs)
reload(dd)
_r(casa); _r(fs); _r(sd); _r(dp)

reload(casa)
reload(fs)

data_path = lambda f: os.path.join(os.path.expanduser("~/Dropbox/fontdata/svg"), f)
db = ttf.FontDatabase(os.path.expanduser("~/Dropbox/fontdata/fonts"))

inputs = [('Ultra Regular', 'P'),
    ('Georgia', 'P'),
          ('Orbe Pro', 'R'),
          ('Georgia', 'Q')]

#fskel = fs.create_feature_skeleton((db, *inputs[2]))

mfig = plut.MultiFigure()
mfig.begin()

Entry = namedtuple('Entry', 'S name char data')
items = []
for name, char in inputs:
    S, glyph_data = fs.load_shape((db, name, char))
    items.append(Entry(S, name, char, glyph_data))
    mfig.add_subplot()
    plut.fill_shape(S, 'k')
    plut.setup()
mfig.end()


#%%
from autograff.geom.simplify import dce
from csfs import voronoi_skeleton as vma
reload(vma)
import autograff.geom.affine_registration as ar
reload(ar)
import random
import cv2

# -*- coding: utf-8 -*-
def prepare_shape(shape, n=100):
    P = list(np.hstack(shape).T)
    #np.random.shuffle(P)
    if len(P) < n:
        for i in range(n - len(P)):
            P.append(random.choice(P))
    return np.array(P).T.reshape((1,-1,2)) #.astype(np.int32)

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

def shape_context_distance(shape_1, shape_2, ds=5):
    # If ref_size is a tuple or list, it will hold size for each shape
    #
    # if shape_1:
    #     #mu1 = centroid(np.hstack(shape_1))
    #     #shape_1 = translate_shape(shape_1, -mu1)
    #     box = geom.bounding_box(shape_1)

    #     tsm = geom.rect_in_rect_transform(box, ref_rect)
    #     shape_1 = geom.affine_mul(tsm, shape_1)
    #     if ds:
    #         shape_1 = [geom.uniform_sample(P, ds)*1 for P in shape_1]

    # if shape_2:
    #     box = geom.bounding_box(shape_2)
    #     tsm = geom.rect_in_rect_transform(box, ref_rect)
    #     shape_2 = geom.affine_mul(tsm, shape_2)
    #     if ds.uniform_sampling_step > 0:
    #         shape_2 = [geom.uniform_sample(P, cfg.uniform_sampling_step)*1 for P in shape_2]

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

    def to_cv(pts):
        return pts.T.reshape((1,-1,2)).astype('float32')

    def from_cv(pts):
        return pts[0].T #np.array([p[0] for p in pts]).T

    #https://stackoverflow.com/questions/28279301/using-opencv-to-recognise-similar-not-completely-identical-simple-images
    sc = cv2.createShapeContextDistanceExtractor()
    cost = cv2.createChiHistogramCostExtractor()
    #cost = cv2.createNormHistogramCostExtractor()
    sc.setCostExtractor(cost)
    #transformer = cv2.createThinPlateSplineShapeTransformer() #cv2.createAffineTransformer(False) # # createAffineTransformer(False) #cfg.shape_context_full_affine) # Full affine or not
    #sc.setTransformAlgorithm(transformer)
    sc.setImageAppearanceWeight(0.)

    s1 = prepare_shape(shape_1)
    s2 = prepare_shape(shape_2)
    #pdb.set_trace()
    dist = sc.computeDistance(s1, s2)
    transformer = sc.getTransformAlgorithm()
    sflat, I = flatten_shape(shape_2)
    res, tshape_2 = transformer.applyTransformation(to_cv(sflat))
    #pdb.set_trace()
    tshape_2 = unflatten_shape(from_cv(tshape_2), I)
    tshape_1 = shape_1
    return dist, tshape_1, tshape_2

def pre_align_transform(P1, P2):
    # Align to same mean and std dev
    if type(P1)==list:
        P1 = np.hstack(P1)
    if type(P2)==list:
        P2 = np.hstack(P2)
    mu1 = np.mean(P1, axis=1)
    mu2 = np.mean(P2, axis=1)
    std1 = np.std(P1, axis=1)
    std2 = np.std(P2, axis=1)
    return geom.trans_2d(mu2) @ geom.scaling_2d(norm(std2) / norm(std1)) @ geom.trans_2d(-mu1)

def to_cv(pts):
    return pts.T.reshape((1,-1,2)).astype('float32') # Need float32 to get Cv to work

def from_cv(pts):
    return np.squeeze(pts).T

def shape_context_distance(S1, S2,
                           angular_bins=12,
                           radial_bins=5,
                           outer_radius=2.,
                           inner_radius=0.2,
                           rot_invariant=False,
                           get_transformed=True):
    P1, I1 = flatten_shape(S1)
    P2, I2 = flatten_shape(S2)
    A = pre_align_transform(P1, P2) # The choice of initial transformation seems to be particularly important
    P1 = geom.affine_mul(A, P1)
    sc = cv2.createShapeContextDistanceExtractor()
    sc.setRotationInvariant(rot_invariant)
    sc.setAngularBins(angular_bins)
    sc.setRadialBins(radial_bins)
    sc.setInnerRadius(inner_radius)
    sc.setOuterRadius(outer_radius)
    cost = cv2.createChiHistogramCostExtractor()
    sc.setCostExtractor(cost)
    sc.setImageAppearanceWeight(0.)
    print(sc.getBendingEnergyWeight())
    #sc.setStdDev(std_dev) # For the above
    #transformer = cv2.createThinPlateSplineShapeTransformer() #cv2.createAffineTransformer(False) # # createAffineTransformer(False) #cfg.shape_context_full_affine) # Full affine or not
    #sc.setTransformAlgorithm(transformer)
    dist = sc.computeDistance(to_cv(P1), to_cv(P2))
    #pdb.set_trace()
    if get_transformed:
        res, P1t = sc.getTransformAlgorithm().applyTransformation(to_cv(P1))
        S1t = unflatten_shape(from_cv(P1t), I1)
        return dist, S1t, S2
    return dist

def simp(S):
    if type(S) != list:
        S = [S]
    #return [dce(P, 0, 0.3) for P in S]
    #return [geom.uniform_sample(P, 40) for P in S]
    return [dce(P, 0, 0.50) for P in S]

n = len(items)
sz = 1.
plut.figure(sz*(n+1), sz*(n+1))
for i, a in enumerate(items):
    plt.subplot2grid((n+1, n+1), (i+1, 0))
    plut.fill_shape(a.S, 'c')
    plut.setup()
    plt.subplot2grid((n+1, n+1), (0, i+1))
    plut.fill_shape(a.S, 'm')
    plut.setup()

total_time = 0.
ds = 10

#

random_transform = lambda S: geom.affine_mul(geom.trans_2d(np.random.uniform(-100,100,2)) # @
                                                          @ geom.scaling_2d(np.random.uniform(0.9, 1.1))
                                                          #@ geom.rot_2d(np.random.uniform(-np.pi, np.pi))
                                             ,
                                            S)
#random_transform = lambda S: S
filter_shape = lambda S: (S, True) #(simp(S), True)
#filter_shape = lambda S: (simp(vma.skeleton_shape(S, 1, internal_flag=2) + S), False)

for i, a in enumerate(items):
    for j, b in enumerate(items):
        plt.subplot2grid((n+1, n+1), (i+1, j+1))
        As = random_transform(a.S)
        Bs = random_transform(b.S)
        A, A_closed = filter_shape(As) #skeleton_shape(a.S, internal_flag=1)
        B, B_closed = filter_shape(Bs) #skeleton_shape(b.S, internal_flag=1)

        with utils.perf_timer('Align: ') as tt:
            err, At, Bt = shape_context_distance(A, B)

        total_time += tt.elapsed
        plt.title('%.3f'%err)
        plut.fill_shape(At, 'c', alpha=0.5)
        plut.fill_shape(Bt, 'm', alpha=0.5)

        plut.setup(axis_limits=geom.bounding_box(At + Bt))

plt.suptitle('Alignment type: %s - msec total: %.3f av: %.3f'%('cpd', total_time, total_time/(n*n)))

plt.show()

#%%
import cv2
import numpy as np
import cmath

def ComputeSCD(edges, ratio):
    """
        Computes and returns the shape context descriptors for an image. \n
        **Inputs**:

            * img_filename : the filename of the image \n
            * ratio : defines the edge points sampling procedure \n


        **Outputs**:

            * descriptors_list : list of dictionaries each one contains the decriptor \
            for an edge point along with the coordinates of that point \n

        *External Links*

        1. http://en.wikipedia.org/wiki/Shape_context \n
        2. http://www.eecs.berkeley.edu/Research/Projects/CS/vision/shape/belongie-pami02.pdf \n
    """

    if type(edges)==str:
        img = cv2.imread(img_filename)
        img_canny = cv2.Canny(img, 100, 200)
        edges = np.asarray(np.where(img_canny==255))

    high_val = edges.shape[1]-1
    samples = high_val/ratio
    edge_samples = np.random.random_integers(low=0, high=high_val, size=samples)
    edge_points = edges[:, edge_samples]

    vectors = [edge_points[:,i] - edge_points[:,j] for i in range(samples) for j in range(samples) if i != j]

    polar_vectors = np.asarray([cmath.polar(complex(vec[0], vec[1])) for vec in vectors])
    polar_vectors[:,1] = np.degrees(polar_vectors[:,1])

    p_mean = np.mean(polar_vectors[:,0])
    norm_polar_vectors = [(np.log(polar_vectors[i,0]/p_mean), polar_vectors[i,1]) for i in range(polar_vectors.shape[0])]

    x_min = np.log(0.125)
    x_max = np.log(2.0)
    x_range = x_max - x_min
    x_step = x_range/5
    x_epsilon = 0.0000001
    xedges = list(np.arange(x_min,x_max+x_epsilon, x_step))
    yedges = list(np.arange(-180,180+30, 30))

    split_list_idx = samples -1
    descriptors_list = []
    d_append = descriptors_list.append
    hist2d = np.histogram2d
    for i in range(samples):
        temp_list = SplitList(norm_polar_vectors, split_list_idx, i)
        H, xedges, yedges = hist2d(temp_list[:,0], temp_list[:,1], bins=(xedges, yedges), normed=False)
        H = H / (samples - 1.0)
        d1 = {'coordinates':edge_points[:,i], 'descriptor':H }
        d_append(d1)

    return descriptors_list


def SplitList(original_list, split_list_idx, index):
    start_idx = index * split_list_idx
    end_idx = start_idx + split_list_idx
    temp_list = np.asarray(original_list[start_idx:end_idx])

    return temp_list


def Chi_Squared(d1, d2):
    nominator = (d1 - d2) ** 2
    denominator = d1 + d2
    temp = nominator / denominator
    temp[np.isnan(temp)] = 0

    return np.sum(temp) / 2.0


def CostMatrix(desc1, desc2):
    """
        Theory
        ++++++
        Shape context descriptors correspond to 2D histograms. The distance between two normalized
        histograms can be evaluated using the :math:`\chi^2 - test` from statistics. For two
        different histograms :math:`h_i` and :math:`h_j` with :math:`k` bins it is defined as.

        .. math::

            \chi^2 - test = \\frac{1}{2} \\sum_{k=1}^{K} \\frac{[h_i(k) - h_j(k)]^2}{h_i(k) + h_j(k)}


        Function definition
        +++++++++++++++++++

        .. py:function:: CostMatrix(desc1, desc2)

            Computes and returns the cost matrix containing the distances between every pair of the
            descriptors of two different shapes. The distance between two descriptors corresponds to
            the :math:`\chi^2 - test`.

            :param list desc1: list of 2D arrays. Each array in the list corresponds to a descriptor
                               for a point in the first shape
            :param list desc2: list of 2D arrays. Each array in the list corresponds to a descriptor
                               for a point in the second shape
            :return: returns the cost matrix containing the distances between every pair of the
                     descriptors of two different shapes
            :rtype: 2D float array

    """

    dl1 = len(desc1)
    dl2 = len(desc2)
    cost = np.zeros((dl1, dl2))

    for i in range(dl1):
        d1 = desc1[i]
        for j in range(dl2):
            d2 = desc2[j]
            cost[i,j] = Chi_Squared(d1,d2)

    return cost
