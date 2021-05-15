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
          ('Orbe Pro', 'P'),
          ('Georgia', 'P')]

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
filter_shape = lambda S: (simp(S), True)
#filter_shape = lambda S: (simp(vma.skeleton_shape(S, 1, internal_flag=2) + S), False)

for i, a in enumerate(items):
    for j, b in enumerate(items):
        plt.subplot2grid((n+1, n+1), (i+1, j+1))
        As = random_transform(a.S)
        Bs = random_transform(b.S)
        A, A_closed = filter_shape(As) #skeleton_shape(a.S, internal_flag=1)
        B, B_closed = filter_shape(Bs) #skeleton_shape(b.S, internal_flag=1)

        with utils.perf_timer('Align: ') as tt:
            Ax = np.hstack(A)
            Bx = np.hstack(B)
            tsm = ar.affine_registration_2d(Ax, Bx)
            err = 0

        mat = geom.shape
        total_time += tt.elapsed
        plt.title('%.3f'%err)
        plut.fill_shape(geom.affine_mul(tsm, As), 'c', alpha=0.5)
        plut.stroke_shape(geom.affine_mul(tsm, A), 'c', alpha=1, closed=A_closed)

        plut.fill_shape(Bs, 'm', alpha=0.5)
        plut.stroke_shape(B, 'm', alpha=1, closed=B_closed)

        plut.setup(axis_limits=geom.bounding_box(Bs))

plt.suptitle('Alignment type: %s - msec total: %.3f av: %.3f'%('cpd', total_time, total_time/(n*n)))

plt.show()
