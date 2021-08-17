#%%
from importlib import reload
import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt

import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geomn
import autograff.utils as utils
import autograff.ttf as ttf
reload(ttf)

import strokestyles.config as config
reload(config)

import strokestyles.common as cmn
reload(cmn)
from strokestyles.common import *

import csfs.path_sym as sym

import csfs.casa as casa
import strokestyles.feature_skeleton as fs
import strokestyles.stroke_decomposition as sd
import strokestyles.stroke_areas as sa
import strokestyles.glyph_export as ge

from matplotlib.gridspec import GridSpec


# Common argument parsing
import global_args
reload(global_args)

plut.set_theme()
global_args.parse('./fonts_abc.json')
cfg = config.cfg

sd_data = FontDataSource(os.path.join(cfg.output, 'data/labelling'), 'sd')
img_output_dir = utils.create_dir(os.path.join(cfg.output, 'abc'))


src = FontIterator(cfg.input_path, list_fonts=True)
iterator = src.iterate(fonts=[], chars=cfg.chars,
                        char_map=cfg.char_map, size=cfg.shape_size)

def create_subtitle(fig, grid, title):
    "Sign sets of subplots with title"
    row = fig.add_subplot(grid)
    # the '\n' is important
    row.set_title(f'{title}\n', fontweight='semibold')
    # hide subplot
    row.set_frame_on(False)
    row.axis('off')

prev_name = ''
row = -1
n = 10
gs = GridSpec(n*2, 6, height_ratios=[0.0001,1]*n)
fig = None
save = True
for jj, (S, name, char, glyph_data) in enumerate(iterator):

    j = jj%3
    if name != prev_name:
        row += 1
        prev_name = name

        if not (row % n):
            if fig is not None:
                plt.savefig('%d_abc.pdf'%(row))
                plt.show()
                save = False
                print('ending')
                #break
            print('New figure')
            fig = plut.figure_points(80*6, 80*n)
            save = True
        i = row%n
        ax = plt.subplot(gs[i*2,:])
        ax.set_title(name, y=-0.5, pad=-10)
        plut.setup()

    Sd = sd_data.load_entry(name, char)
    print('loading %s, %s'%(name, char))

    sbox = geom.bounding_box(S, 30)
    cenp = geom.rect_center(sbox)
    w = max(geom.rect_w(sbox), glyph_data['height'])
    h = max(geom.rect_h(sbox), glyph_data['height'])
    box = geom.make_centered_rect(cenp, [w,h])

    plt.subplot(gs[i*2+1,j])
    plut.fill_shape(Sd.shape, plut.colors.cyan)
    Sd.paths.draw_paths(Sd, alpha=0.4, linewidth=0.5, smooth=2, path_smooth=10, color=np.zeros(3), strokecolor='w')
    plut.setup(axis_limits=box)

    plt.subplot(gs[i*2+1,j+3])
    areas = Sd.stroke_areas
    plut.stroke_shape(S, 'k', linewidth=0.25)
    for k, area in enumerate(areas):
        plut.fill_shape(area, plut.default_color(k), alpha=0.7)
    plut.setup(axis_limits=box)
if save:
    plt.savefig('%d_abc.pdf'%(row))
    plt.show()
