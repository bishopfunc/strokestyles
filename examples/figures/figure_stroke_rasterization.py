#%%
from importlib import reload
_r = reload
import os, sys, json, copy
import autograff.svg as svg
import autograff.plut as plut
import autograff.geom as geom
import autograff.utils as utils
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
reload(config)
_r(casa); _r(fs); _r(sd); _r(dp)
data_path = lambda f: os.path.join(os.path.expanduser("~/Dropbox/fontdata/svg/junctions"), f)

#font_db.list_font_names()

entries = [dict(name='t.svg', Sd=None, Sd_pre=None),
           dict(name='elbow.svg', Sd=None, Sd_pre=None),
           dict(name='blunt.svg', Sd=None, Sd_pre=None)
           ]

mfig = plut.MultiFigure()
mfig.begin()
for entry in entries:
    mfig.add_subplot()
    plt.title(entry['name'])
    Sd = sd.create_stroke_decomposition(data_path(entry['name']), label_junctions=False)
    entry['Sd_pre'] = copy.deepcopy(Sd)
    output = {}
    Sd.label_junctions(output=output)
    entry['Sd'] = Sd
    entry['output'] = output
    Sd.draw_shape_and_skeleton(draw_features=False)
    fs.draw_forks(Sd.fskel, draw_ids=True)
    plut.setup(axis=True)
mfig.end()

#%%

from matplotlib.gridspec import GridSpec
reload(plut)
reload(dp)
from common import paper_figure_path

keys_and_kinds = [[(342, 't1')],
                  [(217, 'elbow')],
                  [(1588, 'blunt')]]

entry_boxes = {'t.svg':geom.make_rect(0,0,300,300),
               'elbow.svg':geom.make_rect(800, 100, 320, 300),
               'blunt.svg':geom.make_rect(800, 850, 380, 300),
}

def get_entry_box(entry):
    if entry['name'] in entry_boxes:
        return entry_boxes[entry['name']]
    else:
        return None

def sidetitle(s, pad=5):
    ax = plt.gca()
    ax.annotate(s, xy=(0, 0.5), xytext=(-ax.yaxis.labelpad-pad,0),
                xycoords='axes fraction', textcoords='offset points',
                size='xx-small', ha='right', va='center')

    w, h, nrows, ncols, ij = plut.grid_parameters(237, aspect, 3, 3)

gs = GridSpec(1, 3)
plut.figure_points(237, 100)
draw = dp.OutputDraw()
for i, entry in enumerate(entries):
    ax = plt.subplot(1,3,i+1)

    plut.figure_label('abcde'[i], y=[1.,1.,1.09][i]) # ARGHHH
    for ind, (key, kind) in enumerate(keys_and_kinds[i]):
        draw.draw_rast(kind, entry['Sd'], entry['output'], key, index=ind)
    plut.setup(axis_limits=get_entry_box(entry))
    #ax.set_title('Center Title', y=1)
plt.gcf().align_ylabels()
plt.tight_layout()
plt.savefig(paper_figure_path('stroke_rasterization.pdf'), bbox_inches='tight', pad_inches=0)
plt.show()
#%%
