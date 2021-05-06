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
from matplotlib.gridspec import GridSpec
reload(config)
_r(casa); _r(fs); _r(sd); _r(dp)
data_path = lambda f: os.path.join(os.path.expanduser("~/Dropbox/fontdata/svg/junctions"), f)

entries = [dict(name='t2.svg', Sd=None, Sd_pre=None),
           dict(name='r.svg', Sd=None, Sd_pre=None),
           dict(name='tt.svg', Sd=None, Sd_pre=None)]

mfig = plut.MultiFigure()
mfig.begin()
for entry in entries:
    mfig.add_subplot()
    plt.title(entry['name'])
    Sd = sd.create_stroke_decomposition(data_path(entry['name']), label_junctions=False)
    #entry['Sd_pre'] = copy.deepcopy(Sd)
    output = {}
    print('Labelling junctions')
    Sd.label_junctions(output=output)
    entry['Sd'] = Sd
    entry['output'] = output
    print('end')
    Sd.draw_shape_and_skeleton(draw_features=False, draw_spokes=False)
    fs.draw_forks(Sd.fskel, draw_ids=True)
    for f in Sd.features:
        plut.fill_circle(f.pos, 6, 'r')
    #Sd.paths.draw_paths(Sd, )

    plut.setup(axis=True)
mfig.end()
print('end')

#%%
import cv2

keys_and_kinds = [(567, 't0'),
                  (106, 't0'),
                  (962, 't0')]

ind = 1
entry = entries[1]
fork, kind = keys_and_kinds[ind]

Sd = entry['Sd']
plut.figure(6,2)
outputs = list(entry['output']['junctions'][fork].items())[:-2]
junction_names = list(entry['output']['junctions'][fork].keys())[:-2]
n = len(outputs)

mfig = plut.MultiFigure()
mfig.begin(max_cols=3, size=(1.3,1.5))

for k, (key, output) in enumerate(outputs):
    if 'bmp_comp' in output:
        b = output['bmp_comp']
    else:
        continue

    mfig.add_subplot()

    rast = b['rast']
    dist = output['chamfer_im']
    plt.imshow(dist, cmap='turbo') # + edgemap)
    segs = output['support']
    for seg in segs:
        plut.plot(geom.affine_mul(rast.mat, seg), 'w', linewidth=1)
    plt.title('$p_S=%.3f$'%b['score'].shape, fontsize=7)
    plut.setup(ydown=True, axis_limits=geom.make_rect(0, 0, 512, 512+100))

#plt.tight_layout()
mfig.end()
