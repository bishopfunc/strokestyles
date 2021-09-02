#!/usr/bin/env python3
import autograff.plut as plut
import numpy as np
import pdb

def extract_strokes(input, flip_y=False, union=False, **kwargs):
    import strokestyles.stroke_decomposition as sd
    sd.config.setup_cfg_params(kwargs)
    if 'shape_size' in kwargs:
        size = kwargs['shape_size']
    else:
        size = 150 # default
    Sd = sd.create_stroke_decomposition(input, size, flip_y, union)
    return Sd

def compute_areas(Sd):
    import strokestyles.stroke_areas as sa
    areas = sa.compute_stroke_areas(Sd)
    return areas

def create_glyph(Sd, areas=[], name='', char=''):
    ''' Create segmented glyph structure from a StrokeDecomposition object
    NB: if name is not empty this will also return a default filename'''
    import strokestyles.glyph_export as ge
    return ge.create_glyph(Sd, areas, name, char)

def draw_segmentation(Sd,
                      shape_color=plut.colors.cyan,
                      stroke_color=np.zeros(3),
                      stroke_alpha=0.4,
                      spine_color='w',
                      linewidth=0.5,
                      smooth=4):
    plut.fill_shape(Sd.shape, shape_color)
    Sd.paths.draw_paths(Sd, alpha=stroke_alpha, linewidth=linewidth, path_smooth=smooth, color=stroke_color, strokecolor=spine_color)
