#!/usr/bin/env python3
from importlib import reload
import copy
import numpy as np
import matplotlib.pyplot as plt

from autograff.debug_utils import brk
import autograff.geom as geom
import autograff.plut as plut
from PIL import Image, ImageDraw, ImageFont
import autograff.imaging as imaging
import strokestyles.stroke_graph as sg
import strokestyles.config as config
import strokestyles.debug_plot as dp

cfg = config.cfg

def debug_print(s):
    if cfg.verbose:
        print(s)

def shape_to_outline(S):
    s = ImageDraw.Outline()
    for P in S:
        P = P.T
        s.move(*P[0])
        for p in P[1:]:
            s.line(*p)
        s.close()
    return s
#end

class DiskRasterizer:
    ''' Helper class to rasterise MA disks and stroke path segments'''
    def __init__(self, Sd, raster_size=512, debug_draw=False, draw_errors=False):

        dst_rect = geom.make_rect(0, 0, raster_size, raster_size)
        self.box = geom.scale_rect(dst_rect, 1)  # 1.2)

        self.mat = geom.rect_in_rect_transform(Sd.rect, dst_rect)
        self.inv_mat = np.linalg.inv(self.mat)
        self.scale = np.sqrt(np.linalg.det(self.mat))
        self.raster_size = raster_size
        self.Sd = Sd
        self.debug_draw = debug_draw
        # self.metric = metric
        self.draw_errors = draw_errors

    def create_image(self, color=0):
        im = Image.new("L", (self.raster_size, self.raster_size), (color))
        draw = ImageDraw.Draw(im)
        return im, draw

    def disk(self, imdraw, p, r, erode=0):
        im, draw = imdraw
        xy = geom.affine_mul(self.mat, p)
        r = r * self.scale
        if erode:
            r = max(1, r - erode)
        draw.ellipse([xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r], fill=255)

    def draw_disks(self, imdraw, nodes, disks=None):
        if disks is None:
            disks = self.Sd.MA.graph["disks"]
        if type(nodes) == list and type(nodes[0]) == list:
            nodes = sum(nodes, [])
        for n in nodes:
            self.disk(imdraw, disks[n].center, disks[n].r, erode=0) #1)

    def draw_shape(self, imdraw, S, color=255):
        im, draw = imdraw
        if type(S) != list:
            S = [S]
        S = [geom.affine_mul(self.mat, P) for P in S]
        draw.shape(shape_to_outline(S), color)

    def draw_polygon(self, imdraw, P, color=255):
        im, draw = imdraw
        P = geom.affine_mul(self.mat, P)
        P = [(float(p[0]), float(p[1])) for p in P.T]
        draw.polygon(P, fill=color)  # , outline=color)

    def sample_segment(self, seg, smooth=None):
        if smooth is None:
            smooth = cfg.path_sample_smooth
        seg = sg.sample_segment(seg, self.Sd.ds, smooth)
        return seg

    def draw_pre_segments(self, imdraw, segments):
        for seg in segments:
            # If segment has been processed draw that
            if self.Sd.paths.is_segment_visited(seg):
                self.draw_path_segment(imdraw, seg, smooth=0)
            else:
                # Otherwise just draw disks (same as MA)
                for p in seg:
                    self.disk(imdraw, p.p, p.r)

    def blit(self, imdraw, imdraw_src):
        im, draw = imdraw
        draw.bitmap((0,0), imdraw_src[0], 255)

    def draw_path_segments(self, imdraw, segs, output={}):
        for s in segs:
            self.draw_path_segment(imdraw, s, output, smooth=0)

    def draw_path_segment(self, imdraw, seg, output={}, smooth=None, mask=None):
        if type(seg[0])==list:
            path = []
            # Concatenate into one path
            for i, s in enumerate(seg):
                if i==0:
                    path += s
                else:
                    path += s[1:]
            return self.draw_path_segment(imdraw, path, output, smooth, mask)


            # S = []
            # for i, s in enumerate(seg):
            #     P = self.draw_path_segment(imdraw, s, output, smooth, mask)
            #     if i==0:
            #         S.append(P)
            #     else:
            #         S.append(P[:,1:])
            # return np.hstack(S)


        #seg = self.sample_segment(
        #    seg, smooth
        #)  # sample_segment(seg, self.Sd.ds, smooth, get_curvature=True)
        if smooth is None:
            smooth = cfg.path_sample_smooth
        try:
            seg, dX, ddX, dddX  = sg.sample_segment(seg, self.Sd.ds, smooth, get_derivatives=True) #
        except ValueError:
            print('draw_path_segment: Failed to sample segent')
            dX, ddX, dddX = [], [], [] # TODO remove me
        if mask is None:
            dst = imdraw
        else:
            dst = self.create_image() # Fix me, slow
        disks = self.Sd.MA.graph["disks"]
        for p in seg:
            self.disk(dst, p.p, p.r)

        if mask is not None:
            self.draw_polygon(dst, mask, 0)
            self.blit(imdraw, dst)

        if not 'rast_steps' in output:
            output['rast_steps'] = []
        if not 'stroke_info' in output:
            output['stroke_info'] = []

        output['rast_steps'].append(copy.deepcopy(imdraw[0]))
        return {'path':seg, 'dX':dX, 'ddX':ddX, 'dddX':dddX}


    def segment_area(self, seg):
        ''' Return the (approximate) area covered by the disks of a segment as a contours
        Multiple contours here because two disks could be non-overlapping due to adjustments.
        '''
        im = self.create_image()
        self.draw_path_segment(im, seg, smooth=0)
        ctrs = imaging.find_contours(np.array(im[0]))
        if not ctrs:
            return ctrs
        ctrs = geom.affine_mul(self.inv_mat, ctrs)
        return ctrs

    def branch_area(self, branch):
        ''' Return (approximate) area covered by the disks in a branch'''
        disks = self.Sd.MA.graph['disks']
        return self.segment_area([PathDisk(disks[n].center, disks[n].r, n) for n in branch])

    def draw_path_segments(self, imdraw, segs, output={}, smooth=None):
        S = []
        for seg in segs:
            S.append(self.draw_path_segment(imdraw, seg, output, smooth))
        return S

    def draw_path_segments_replace(self, imdraw, segs, replacements, smooth=None):
        ids = set([segment_to_bid(seg) for seg in replacements])
        for seg in segs:
            if not segment_to_bid(seg) in ids:
                self.draw_path_segment(imdraw, seg, smooth)
        for seg in replacements:
            self.draw_path_segment(imdraw, seg, smooth)

    def score(self, im1, im2, metric=imaging.recall): #imaging.fbeta_score(2)): #
        #s = metric(np.array(imdraw1[0]), np.array(imdraw2[0]))
        s = metric(np.array(im1), np.array(im2))
        if np.isnan(s):
            return 0
        return s

    def get_subsegment_indices_in_area(self, im, pts):
        if type(im) != np.ndarray:
            im = np.array(im[0])
        P = np.array(pts).T
        ij = geom.affine_mul(self.mat, P).T.astype(int)
        I = []
        for k, (j,i) in enumerate(ij):
            # if geom.distance(P[:,k], fork_center) > fork_radius*2:
            #     break
            if i >= self.raster_size or j >= self.raster_size or not im[i,j]:
                if I: # Only break if we started adding points
                    break
            else:
                I.append(k)

        return I

    def draw_bitmap_sim(self, im1, im2, support_segs, segs=[], imc=[]):
        src = (np.array(im1) > 0).astype(float)
        dst = (np.array(im2) > 0).astype(float)
        imc = (imc > 0).astype(float)
        from matplotlib.colors import ListedColormap

        clr1 = dp.style.bmp_clr_src #np.array([0, 0.75, 1.0])  # [1, 0, 1]) #0.165,0.427,1.0])
        clr2 = dp.style.bmp_clr_dst #np.array([0.0, 0.0, 0.0])

        cmap_orig = ListedColormap([clr1])
        cmap_ins = ListedColormap([clr1 + (clr2 - clr1) * 0.5])
        cmap_stroke = ListedColormap([np.ones(3) + (clr2 - np.ones(3)) * 0.5])
        cmap_c = ListedColormap([[1.0,0.5,0.]])

        msk = lambda im: np.ma.masked_where(im < 0.5, im)

        im_orig = msk(src) #np.clip(src - dst, 0, 1))
        im_stroke = msk(np.clip(dst - src, 0, 1))
        imc = msk(np.clip(imc - dst, 0, 1))
        im_ins = msk(np.clip(imaging.morpho_open(src * dst), 0, 1))

        imshow = lambda im, cmap: plt.imshow(im, cmap=cmap, interpolation="none")
        #imshow(im_c, cmap='viridis') #, cmap_c)
        imshow(im_orig, cmap_orig)
        imshow(im_stroke, cmap_stroke)
        imshow(im_ins, cmap_ins)
        imshow(imc, cmap_c)

        S = [geom.affine_mul(self.mat, P) for P in self.Sd.shape]
        plut.stroke_shape(S, "k", closed=True, linewidth=0.25)

        if segs:
            for i, seg in enumerate(segs):
                seg = self.sample_segment(seg)
                Sp = geom.affine_mul(self.mat, sg.segments_to_polylines([seg]))
                plut.stroke_shape(Sp, ['r','c'][i%2], closed=False, linewidth=0.75)

        # for seg in support_segs:
        #     P = geom.affine_mul(self.mat, seg)
        #     plut.plot(P, 'r', linewidth=0.5)

    def draw_shape_and_skeleton(self):
        pos = self.Sd.MA.graph['vpos']
        S = [geom.affine_mul(self.mat, P) for P in self.Sd.shape]
        plut.stroke_shape(S, "k", closed=True, linewidth=0.25)
        for branch in self.Sd.branches:
            P = fs.branch_contour(branch, pos)
            plut.stroke_poly(geom.affine_mul(self.mat, P), 'k', alpha=0.5, linewidth=0.25, closed=False)

    def debug(self, imdraw1, imdraw2):
        src = (np.array(imdraw1[0]) > 0).astype(float)
        dst = (np.array(imdraw2[0]) > 0).astype(float)
        plt.clf()
        plut.figure(3, 3)
        plt.imshow(src + dst)
        S = [geom.affine_mul(self.mat, P) for P in self.Sd.shape]
        plut.stroke_shape(S, "k", closed=True, linewidth=0.1)
        plut.show()
