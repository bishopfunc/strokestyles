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
    entry['Sd_pre'] = copy.deepcopy(Sd)
    output = {}
    Sd.label_junctions(output=output)
    entry['Sd'] = Sd
    entry['output'] = output
    Sd.draw_shape_and_skeleton(draw_features=False, draw_spokes=False)
    fs.draw_forks(Sd.fskel, draw_ids=True)
    for f in Sd.features:
        plut.fill_circle(f.pos, 6, 'r')
    #Sd.paths.draw_paths()

    plut.setup(axis=True)
mfig.end()

#%%
import strokestyles.debug_plot as dp
reload(dp)

keys_and_kinds = [(567, 't0'),
                  (106, 't0'),
                  (962, 't0')]

ind = 1
entry = entries[ind]
fork, kind = keys_and_kinds[ind]

Sd = entry['Sd']
outputs = list(entry['output']['junctions'][fork].items())[:-2]
junction_names = list(entry['output']['junctions'][fork].keys())[:-2]
n = len(outputs)
w = 1.5


def key_to_title(key):
    if key[0]=='t':
        return 'T'
    if key[0]=='y':
        return 'Y'
    return key[0].upper() + key[1:]

def count_entries(outputs):
    i = 0
    for key, output in outputs:
        if 'bmp_comp' in output:
            i += 1
    return i

def grid_parameters(width, aspect, n, ncols):
    nrows = n // ncols + 1
    w = width
    h = (width / ncols)*nrows
    h = h/aspect
    ij = lambda i,nc=ncols: (i//nc, i%nc)
    return w, h, nrows, ncols, ij

n = 3 #count_entries(outputs)
w, h, nrows, ncols, ij = grid_parameters(237, 0.4, n, 3)

plut.figure_points(w, h)
gs = GridSpec(nrows*3, ncols, height_ratios=[1.,1.,0.5]*nrows)

ind = 0
for k, (key, output) in enumerate(outputs):
    i, j = ij(ind)
    i = i*3
    if 'bmp_comp' in output:
        b = output['bmp_comp']
        score = b['score']
        ax = plt.subplot(gs[i, j])
        plt.title(key_to_title(key), fontsize=7, fontweight="bold")
        plt.text(0.5, 0.9, '$p_C=%.3f$'%score.cover, ha='center', fontsize=6, transform=ax.transAxes)
        Sd.draw_shape_and_skeleton(draw_features=True)
        dp.draw_cover(output)
        plut.setup(ydown=True, axis_limits=rast.box)

        ax = plt.subplot(gs[i+1, j])
        plt.text(0.5, 1.06, '$p_S=%.3f$'%score.shape, ha='center', fontsize=6, transform=ax.transAxes)
        dist = output['chamfer_im']
        plt.imshow(dist, cmap='turbo') # + edgemap)
        segs = output['support']
        for seg in segs:
            plut.plot(geom.affine_mul(rast.mat, seg), 'w', linewidth=1)

        plut.setup(ydown=True, axis_limits=geom.make_rect(0, 0, 512, 512+100))

        ax = plt.subplot(gs[i+2, :])
        bar_width = 0.9
        align = 'edge'
        clr1 = np.array(dp.style.bmp_clr_src) #np.array(plut.colors.cyan)
        clr2 = np.array([1., 0.5, 0])
        clr3 = clr1 * clr2
        plt.bar([j*4], [score.cover], bar_width, label='$p_C$', color=clr1, align=align) #plut.default_color(0))
        plt.bar([j*4+1], [score.shape], bar_width, label='$p_S$', color=clr2, align=align) #plut.default_color(1))
        plt.bar([j*4+2], [score.cover*score.shape], bar_width, label='$p_C p_S$', color=clr3, alpha=0.5, align=align) #plut.default_color(2))
        ax.set_ylim([0, 1])
        plut.remove_xticks()
        if j==0:
            plt.legend(loc=[0.58,0.7], ncol=3) #len(df.columns))
        ind += 1

    if ind >= n:
        break
# plt.subplot(gs[1, 3])
# plt.title('Scores')
# n = len(outputs)
# y = list(range(n))
# vals = []
# junctions = []
# for k, (key, output) in enumerate(outputs):
#     if 'bmp_comp' in output:
#         b = output['bmp_comp']
#         score = b['score']
#         vals.append([score.cover, score.concave**2, score.alpha])
#     else:
#         vals.append([0.000,0.000,0.000])
# def normalize(v):
#     return (v - np.min(v))/(np.max(v) - np.min(v))

# def clamp_logit(x):
#     x = np.log(x / (1  - x))*0.1
#     return np.clip(x, 0, 1)

# def softmax(x):
#     #return x
#     return np.exp(x)/np.sum(np.exp(x))
# vals = np.array(vals)
# #for i in range(3):
# #    vals[:,i] = softmax(normalize(vals[:,i])) #**4 # normalize(vals[:,i])**2

# bar_width = 0.9
# plt.barh(junction_names, vals[:,0], bar_width, label='cover', color=plut.colors.cyan) #plut.default_color(0))
# plt.barh(junction_names, vals[:,1], bar_width, left=vals[:,0], label='concave', color='m') #plut.default_color(1))
# plt.barh(junction_names, vals[:,2], bar_width, left=vals[:,0] + vals[:,1], label='alpha', color=[1.,0.5,0]) #plut.default_color(2))
# plt.legend(ncol=len(junction_names), bbox_to_anchor=(0, 1),
#               loc='lower left', fontsize='xx-small')
#plt.xscale('logit')
#plt.tight_layout()
plt.show()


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
