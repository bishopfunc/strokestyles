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


entries = [dict(name='n.svg', key=1041, Sd=None, Sd_pre=None),
           #dict(name='r.svg', key=545, Sd=None, Sd_pre=None)
           dict(name='tt.svg', key=962, Sd=None, Sd_pre=None)]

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
    Sd.draw_shape_and_skeleton(draw_features=False, draw_spokes=False)
    fs.draw_forks(Sd.fskel, draw_ids=True)
    for f in Sd.features:
        plut.fill_circle(f.pos, 6, 'r')
    #Sd.paths.draw_paths(Sd, )

    plut.setup(axis=True)
mfig.end()

#%%
import autograff.geom.clipper_wrap as clip
#
#
entry = entries[0]
clrc = np.array([1, 0.75, 0])
gs = GridSpec(1, 2)
fork = entry['key']
output = entry['output']['junctions'][fork]['flex']
b = output['bmp_comp']
Sd = entry['Sd']
disks = Sd.MA.graph['disks']
features = Sd.features
plut.figure(6,3)
plt.subplot(gs[0])
plut.figure_label('a')
Sd.draw_shape_and_skeleton(draw_features=False)
C = sd.fork_concavities(Sd, fork)
Ca = b['Ca']
for c in Ca:
    area = features[c].area
    plut.fill_poly(area, dp.style.bmp_clr_conc, alpha=0.5)
    clr = 'k'
    if c in C:
        clr = 'r'
    plut.fill_circle(Sd.fskel.feature_point(c), dp.style.marker_radius, clr)
plut.setup()
plt.subplot(gs[1])
plut.figure_label('b')
Sd.draw_shape_and_skeleton(draw_features=False)
Pfork = sd.concavity_area_clip_polygon(Sd, fork, b['radius'])
plut.stroke_circle(disks[fork].center, b['radius']*sd.cfg.concavity_cover_radius_multiplier, 'r', linewidth=0.25, linestyle=':')
for c in Ca:
    area = features[c].area
    plut.fill_poly(area, dp.style.bmp_clr_conc, alpha=0.25)
    circ = clip.intersection(area, Pfork)
    plut.fill_shape(circ, dp.style.bmp_clr_conc)

plut.setup()
plt.show()

#%%
from matplotlib.gridspec import GridSpec
reload(dp)
entry = entries[1]
clrc = np.array([1, 0.75, 0])
fork = entry['key']

# Hack make correct box
# mat = np.linalg.inv(rast.mat)
# P = geom.affine_mul(mat, np.array(
#     geom.rect_corners(
#         geom.make_rect(0, 0,
#             rast.raster_size, rast.raster_size))).T)

gs = GridSpec(2, 3)

plut.figure(6,3)

for i, kind in enumerate(['t0', 'blunt']):

    output = entry['output']['junctions'][fork][kind]
    b = output['bmp_comp']
    Sd = entry['Sd']
    disks = Sd.MA.graph['disks']
    features = Sd.features
    jun = output['jun']
    rast = b['rast']

    plt.subplot(gs[i,0])
    if i==0:
        plut.figure_label('a')
    Sd.draw_shape_and_skeleton(draw_features=False)
    clrs = plut.ColorCycle(dp.style.alternate_colors)

    if 'disqualified' in jun.data:
        disqualified = jun.data['disqualified']
        disqualified_ids = set([sd.BID(b) for b in disqualified])
    else:
        disqualified = []
        disqualified_ids = set()

    for H in output['hierarchy']:
        for branch in H['branches']:
            if not sd.BID(branch) in disqualified_ids:
                sd.draw_branch(Sd, branch, clrs.next(), linewidth=1.5)
        for branch in H['disqualified']:
            sd.draw_branch(Sd, branch, clrs.next(), linewidth=1.5, linestyle=':')

    for branch in disqualified:
        sd.draw_branch(Sd, branch, clrs.next(), linewidth=1.5, linestyle=':')

    plut.fill_circle(disks[fork].center, dp.style.marker_radius, 'k', zorder=1000)

    plut.setup() #axis_limits=geom.bounding_box(P))

    plt.subplot(gs[i,1])
    if i==0:
        plut.figure_label('b')
    dp.draw_image(b['im1'][0], plut.colors.cyan)
    b['rast'].draw_shape_and_skeleton()
    plut.setup(ydown=False)
    #Sd.draw_shape_and_skeleton(draw_features=False)

    plt.subplot(gs[i,2])
    if i==0:
        plut.figure_label('c')

    for step in output['rast_steps']:
        dp.draw_image(step, [0.5,0.5,0.5], alpha=0.5)
    #dp.draw_image(b['im2'][0], [1.,0,0], alpha=1)
    b['rast'].draw_shape_and_skeleton()
    plut.setup(ydown=False)
    #Sd.draw_shape_and_skeleton(draw_features=False)

#plut.setup()
plt.show()


#%%
#plt.switch_backend('TkCairo')
entry = entries[0]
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
        rast.draw_bitmap_sim(b['im1'], b['im2'], output['support'], b['paths'])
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

#%%
import cv2
entry = entries[1]
fork = entry['key']
Sd = entry['Sd']
plut.figure(6,2)
outputs = list(entry['output']['junctions'][fork].items())[:-2]
junction_names = list(entry['output']['junctions'][fork].keys())[:-2]
n = len(outputs)

mfig = plut.MultiFigure()
mfig.begin(max_cols=3, size=(1.3,1.5))

def distance_transform_exp(im, sigma):
    edgemap = 255 - cv2.Canny(im, 200, 255)
    dim = np.exp(-(1./sigma)*cv2.distanceTransform(edgemap, cv2.DIST_L2, 3))
    return dim

def compute_chamfer_score(rast, dist, segs):
    visited = np.zeros_like(dist).astype(int)
    n = 0
    d = 0.0
    for seg in segs:
        P = geom.affine_mul(rast.mat, seg).T
        for p in P:
            j, i = p.astype(int)
            if not visited[i,j]:
                d += dist[i,j]
                visited[i,j] = 1
                n += 1
    return d/n



for k, (key, output) in enumerate(outputs):

    if 'bmp_comp' in output:
        b = output['bmp_comp']
    else:
        continue

    mfig.add_subplot()

    rast = b['rast']
    im = np.array(b['im2'][0])
    #cv2.Canny(img, thresh_low, thresh_high)

    #Wm = (np.average(np.sqrt(np.square(gx) + np.square(gy)), axis=2))
    edgemap = 255 - cv2.Canny(im, 200, 255)
    #chamfer_dist = cv2.filter2D(img_edgemap.astype(float), -1, Wm)

    #im = im/im.max()
    dist = np.exp(-(1./25)*cv2.distanceTransform(edgemap, cv2.DIST_L2, 5))

    plt.imshow(dist, cmap='turbo') # + edgemap)
    segs = output['support']
    for seg in segs:
        plut.plot(geom.affine_mul(rast.mat, seg), 'w', linewidth=1)
    plt.title('$p_S=%.3f$'%compute_chamfer_score(rast, dist, segs), fontsize=7)
    plut.setup(ydown=True, axis_limits=geom.make_rect(0, 0, 512, 512+100))

plt.tight_layout()
mfig.end()
