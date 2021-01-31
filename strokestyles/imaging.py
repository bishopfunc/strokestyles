#!/usr/bin/env python3
import numpy as np
import cv2

cfg = lambda: None
cfg.kernel_size = 5

# Morphological ops
def kernel():
    return np.ones((cfg.kernel_size, cfg.kernel_size),np.uint8)

def morpho_erode(im):
    if cfg.kernel_size <= 0:
        return im
    return cv2.erode(im, kernel(), iterations=1)

def morpho_dilate(im):
    if cfg.kernel_size <= 0:
        return im
    return cv2.dilate(im, kernel(), iterations=1)

def morpho_open(im):
    return morpho_dilate(morpho_erode(im))

def morpho_pass(im):
    return im

# Similarity measures

def jaccard_index(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src * dst
    return np.sum(intersection) / np.sum(union)

def mse(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    intersection = src * dst
    return np.sum(intersection) / (im_src.shape[0] * im_src.shape[1])  # np.sum(union)

def cover(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    intersection = src * dst
    return np.sum(intersection) / np.sum(src)

def overlap_coefficient(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    intersection = src * dst
    return np.sum(intersection) / min(np.sum(src), np.sum(dst))

def normalized_symmetric_difference(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src * dst
    return (np.sum(union) - np.sum(intersection)) / np.sum(union)

def normalized_sided_difference(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src * dst
    return (np.sum(union) - np.sum(intersection)) / np.sum(src)

def normalized_sided_difference_inv(im_dst, im_src):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    union = np.clip(src + dst, 0, 1)
    intersection = src * dst
    return (np.sum(union) - np.sum(intersection)) / np.sum(src)

def normalized_correlation(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    return np.sum(src * dst) / np.sqrt(np.sum(src) * np.sum(dst))

def cosine_similarity(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    return np.sum(src * dst) / (np.sqrt(np.sum(src)) * np.sqrt(np.sum(dst)))


def overlap_index(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    return np.sum(src * dst) / min(np.sum(src), np.sum(dst))


def f_score(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    intersection = src * dst
    precision = np.sum(intersection) / (
        np.sum(intersection) + np.sum(dst - intersection)
    )
    recall = np.sum(intersection) / np.sum(src)
    return 2 * (precision * recall) / (precision + recall)


def recall(im_src, im_dst):
    src = morpho_pass((im_src > 0).astype(float))
    dst = morpho_pass((im_dst > 0).astype(float))
    # TODO test removing this
    intersection = morpho_open(src*dst) #morpho_open(src * dst)
    s = np.sum(src)
    if s > 0:
        return np.sum(intersection) / s
    else:
        return 0

def diff_score(im_src, im_dst):
    src = (im_src > 0).astype(float)
    dst = (im_dst > 0).astype(float)
    diff = morpho_open(np.clip(src - dst, 0, 1))
    s = np.sum(src)
    if s > 0:
        return np.sum(diff) / s
    else:
        return 0

def subtract(a, b):
    return np.clip(a - b, 0, 1)

def fbeta_score(beta):
    ''' weighted F-score'''
    def f(im_src, im_dst):
        b2 = beta ** 2
        src = (im_src > 0).astype(float)
        dst = (im_dst > 0).astype(float)
        intersection = morpho_open(src * dst)
        precision = np.sum(intersection) / (
            np.sum(intersection) + np.sum(subtract(dst, src))
        )
        recall = np.sum(intersection) / np.sum(src)
        return (1 + b2) * (precision * recall) / (b2 * precision + recall)

    return f
