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


def create_stroke_decomposition(input, size=150, flip_y=False, union=False):
    if type(input) == tuple:
        db, name, char = input
        shape, glyph_data = cmn.load_glyph(db, name, char, size)
    elif '.svg' in input:
        shape, glyph_data = cmn.load_svg(input, size=size, flip_y=flip_y, union=union)
    MA, exterior_MA, features = casa.compute_skeleton_and_features(shape)
    fskel = fs.FeatureSkeleton(shape, MA, exterior_MA, glyph_data)
    Sd = sd.StrokeDecomposition(fskel)
    #
    #pdb.set_trace()
    return Sd

entries = [dict(name='crossing.svg', Sd=None, Sd_pre=None),
           dict(name='t.svg', Sd=None, Sd_pre=None),
           #dict(name='t-test-01.svg', key=1010, Sd=None, Sd_pre=None, kind='t'),
           dict(name='y.svg', Sd=None, Sd_pre=None),
           #dict(name='n.svg', key=1041, Sd=None, Sd_pre=None, kind='flex'),
           dict(name='elbow.svg', Sd=None, Sd_pre=None),
           dict(name='blunt.svg', Sd=None, Sd_pre=None),
           dict(name='null.svg', Sd=None, Sd_pre=None)
           ]

mfig = plut.MultiFigure()
mfig.begin()
for entry in entries:
    mfig.add_subplot()
    plt.title(entry['name'])
    Sd = create_stroke_decomposition(data_path(entry['name']))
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

keys_and_kinds = [[(frozenset([223, 493, 806, 1174]), 'crossing'),(frozenset([322, 493, 806, 610]), 'crossing')],
                  [(516, 't1')],
                  [(1313, 'y0')],
                  [(217, 'elbow')],
                  [(1588, 'blunt')],
                  [(373, 'null'), (1187, 'null'), (1576, 'null')]]

entry_boxes = {'crossing.svg':geom.make_rect(800,200,500,400),
               't.svg':geom.make_rect(860, 350, 320, 300),
               'y.svg':geom.make_rect(900, 250, 520, 300),
               'elbow.svg':geom.make_rect(800, 100, 320, 300),
               'blunt.svg':geom.make_rect(800, 850, 360, 300),
               'null.svg':geom.make_rect(550, 850, 400, 300),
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

n = len(entries)
w = 1.1
gs = GridSpec(3, n)
plut.figure(n*w, 3*w)
draw = dp.OutputDraw()
for i, entry in enumerate(entries):
    plt.subplot(gs[0, i])
    plut.figure_label('abcdef'[i])
    if i==0:
        sidetitle('$(0)$')
    for j, (key, kind) in enumerate(keys_and_kinds[i]):
        draw.draw_entry_pre(kind, entry['Sd'], entry['output'], key, index=j)
    plut.setup(axis_limits=get_entry_box(entry))
    plt.subplot(gs[1, i])
    if i==0:
        sidetitle('$(1)$')
    for key, kind in keys_and_kinds[i]:
        draw.draw_entry(kind, entry['Sd'], entry['output'], key)
    plut.setup(axis_limits=get_entry_box(entry))

    plt.subplot(gs[2, i])
    if i==0:
        sidetitle('$(2)$')
    for key, kind in keys_and_kinds[i]:
        draw.draw_entry_paths(kind, entry['Sd'], entry['output'], key)
    plut.setup(axis_limits=get_entry_box(entry))

plt.tight_layout()
plt.savefig('./../../docs/images/junctions.png')
plt.show()

#%%

#plt.switch_backend('TkCairo')
entry = entries[1]
fork = entry['key']
Sd = entry['Sd']
plut.figure(6,2)
outputs = list(entry['output']['junctions'][fork].items())[:-2]
junction_names = list(entry['output']['junctions'][fork].keys())[:-2]
n = len(outputs)
w = 1.5
gs = GridSpec(2, 4)

for k, (key, output) in enumerate(outputs):
    i = k//4
    j = k%4
    plt.subplot(gs[i, j])
    plt.title(key)

    if 'bmp_comp' in output:
        Sd.draw_shape_and_skeleton(draw_features=True)

        b = output['bmp_comp']
        rast = b['rast']
        rast.draw_bitmap_sim(b['im1'], b['im2'], b['imc'], b['paths'])
        plut.setup(ydown=True, axis_limits=rast.box)
    else:
        plut.setup()

plt.subplot(gs[1, 3])
plt.title('Scores')
n = len(outputs)
y = list(range(n))
vals = []
junctions = []
for k, (key, output) in enumerate(outputs):
    if 'bmp_comp' in output:
        b = output['bmp_comp']
        score = b['score']
        vals.append([score.cover, score.concave**2, score.alpha])
    else:
        vals.append([0.000,0.000,0.000])
def normalize(v):
    return (v - np.min(v))/(np.max(v) - np.min(v))

def clamp_logit(x):
    x = np.log(x / (1  - x))*0.1
    return np.clip(x, 0, 1)

def softmax(x):
    #return x
    return np.exp(x)/np.sum(np.exp(x))
vals = np.array(vals)
#for i in range(3):
#    vals[:,i] = softmax(normalize(vals[:,i])) #**4 # normalize(vals[:,i])**2

bar_width = 0.9
plt.barh(junction_names, vals[:,0], bar_width, label='cover', color=plut.colors.cyan) #plut.default_color(0))
plt.barh(junction_names, vals[:,1], bar_width, left=vals[:,0], label='concave', color='m') #plut.default_color(1))
plt.barh(junction_names, vals[:,2], bar_width, left=vals[:,0] + vals[:,1], label='alpha', color=[1.,0.5,0]) #plut.default_color(2))
plt.legend(ncol=len(junction_names), bbox_to_anchor=(0, 1),
              loc='lower left', fontsize='xx-small')
#plt.xscale('logit')
#plt.tight_layout()
plt.show()
