#%%
from __future__ import division
from importlib import reload
import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

import autograff.geom as geom
import autograff.utils as utils
import autograff.svg as svg
import autograff.plut as plut
import autograff.geom.clipper_wrap as clip
import strokestyles.common as cmn
reload(cmn)
from strokestyles.common import *
import strokestyles.stroke_similarity as ss
import strokestyles.glyph_export as ge
import strokestyles.config as config
reload(config)

reload(ge)
reload(ss)

# Common argument parsing
import global_args
reload(global_args)

global_args.parse('./fonts_debug.json')
cfg = config.cfg

plut.set_theme()

cfg = config.cfg
sd_data = FontDataSource(os.path.join(cfg.output, 'data/labelling'), 'sd')
similarity_data = FontDataSource(os.path.join(cfg.output, 'data/stroke_similarities'), 'sim')
output_dir = utils.create_dir(os.path.join(cfg.output, 'images/stroke_simmilarities'))
glyph_dir = utils.create_dir(os.path.join(cfg.output, 'data/glyphs'))

skip_fonts = set([])
num_entries = sd_data.size()

c = 0
cur_name = ''
plot = False
stroke_clusters = {}


if cfg.type == 'svg':
    src = SvgIterator(cfg.input_path, cfg.flip_y)
    iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
elif cfg.type == 'struct':
    src = ShapeStructureIterator(cfg.input_path, cfg.flip_y)
    iterator = src.iterate(paths=cfg.items, union=True, size=cfg.shape_size)
else:
    src = FontIterator(cfg.input_path)
    iterator = src.iterate(fonts=cfg.items, chars=cfg.chars,
                            char_map=cfg.char_map, size=cfg.shape_size)

def parse_entry(gp, S, name, char, glyph_data):
    if not name in stroke_clusters:
        stroke_clusters[name] = ss.create_stroke_clusters(name)

    #try:
    #Sd = sd_data.load_entry(name, char)
    #glyph = utils.load_json(os.path.join(glyph_dir, ge.glyph_name(name, char) + '.json'))
    glyph = ge.load_glyph(glyph_dir, name, char)
    #except:
    #    print('Failed to load %s:%s'%(name, char))
    #    continue

    ss.add_strokes(stroke_clusters[name], glyph)

    gp.begin_draw('Areas')
    plt.title(name + ' ' + char)
    plut.stroke_shape(glyph['shape'], 'k')
    for i, stroke in enumerate(glyph['strokes']):
        plut.fill_shape(stroke['shape'], plut.default_color(i), alpha=0.75)
    gp.end_draw()

print("Creating stroke clusters")
gp = GridPlot(iterator, parse_entry, figsize=(1.5,1.5), max_cols=3)
save_path = ''
gp.run(save_path, cfg.start_from)


#run()
#%%
reload(ss)
json_path = utils.create_dir(os.path.join(cfg.output, 'data/stroke_distances'))
n_entries = len(stroke_clusters)
start_from = '' #Quake Std'
for i, (name, clust) in enumerate(stroke_clusters.items()): 
    if start_from:
        if name != start_from:
            continue
        else:
            start_from = ''
    
    print('\n%d of %d. Computing distances for %s'%(i, n_entries, name))
    #dist = compute_distances(clust, sigma=1., use_sr=True)
    ss.compute_and_save_distances(clust, os.path.join(json_path, name + '.json'), 'overlap')
    similarity_data.add_entry(clust, name)
   

#%%
from sklearn.cluster import AgglomerativeClustering #, OPTICS
from sklearn.neighbors import DistanceMetric, NearestNeighbors
from scipy.cluster.hierarchy import dendrogram, linkage, cophenet, fcluster
from scipy.spatial.distance import squareform
np.set_printoptions(precision=5, suppress=True)  # suppress scientific float notation

# https://joernhees.de/blog/2015/08/26/scipy-hierarchical-clustering-and-dendrogram-tutorial/#Selecting-a-Distance-Cut-Off-aka-Determining-the-Number-of-Clusters

save_figs = False
similarity_data = FontDataSource(os.path.join(cfg.output, 'data/stroke_similarities'), 'sim')

def knn_with_distances(clust):
    shapes = [shape for shape in clust.shapes.values()]
    n = len(gmms)
    m = 2
    
    nbrs = NearestNeighbors(n_neighbors=m, metric='precomputed').fit(clust.distances)
    distances, indices = nbrs.kneighbors(clust.distances)
    distanceDec = sorted(distances[:,m-1], reverse=True)
    plt.plot(list(range(1,n+1)), distanceDec)


def cluster(clust, distances, distance_thresh=5):
    n = len(clust['shapes'])

    if distances.shape[0] == 1:
        clusters = [0]
        groups = [0 for i in range(n)]
        for i, group_id in enumerate(clusters):
            groups[i] = group_id
        return groups

    # From https://en.wikipedia.org/wiki/DBSCAN
    # With minPts ≤ 2, the result will be the same as of hierarchical clustering with the single link metric, with the dendrogram cut at height ε
    Z = linkage(squareform(distances), 'single')
    
    # last = Z[:,2] # #Z[-10:, 2]
    # last_rev = last[::-1]
    # idxs = np.arange(1, len(last) + 1)
    # #plt.plot(idxs, last_rev)
    
    # acceleration = np.diff(last, 2)  # 2nd derivative of the distances
    # acceleration_rev = acceleration[::-1]
    # #plt.plot(idxs[:-2] + 1, acceleration_rev)
    # k = acceleration_rev.argmax() + 2  # if idx 0 is the max of this we want 2 clusters
    
    #clusters = fcluster(Z, k, criterion='maxclust')
    clusters = fcluster(Z, distance_thresh, criterion='distance')
    #clusters = fcluster(Z, 1, criterion='inconsistent')
    c, coph_dists = cophenet(Z, squareform(distances))
    print(c)
    
    groups = [0 for i in range(n)]
    for i, group_id in enumerate(clusters):
        groups[i] = group_id
    return groups

dist_distance_threshs = {
'Jaccard': [0.52]
 }

font_subset = cfg.items #['Regensburg Regular']
name = font_subset[0][0] #'Regensburg Regular' #cfg.items[0]
chars = 'REPLAC'
figsize=(1.0,1.0)
# IT = list(jp_data.iterate_entries(font_subset=font_subset, only_chars=chars))
save_figs = False
for dist_kind, distance_threshs in dist_distance_threshs.items():
    
    for distance_thresh in distance_threshs: #[2., 5., 8.]:
        def make_name(txt):
            return txt + '%s_dist_%f_'%(dist_kind, distance_thresh)
        cur_name = ''
        
        print('computing distance: %.1f'%(distance_thresh))
        #for name, char in IT: #[-5:]: #sd_data.iterate_entries(font_subset=['Regensburg Regular', 'Japanese'], only_chars=chars):
        for char in chars:
            bail = False
            print(make_name(name))
            if name in skip_fonts:
                continue
    
            if make_name(name) != cur_name:
                if cur_name:
                    if save_figs:
                        mfig.end(os.path.join(output_dir, cur_name + '_' + 'shape_clustering' + '.pdf'))
                    else:
                        mfig.end()
                        #endif
                    #endif         
                #plut.figure(7,5)
                #knn_with_distances(gmm_clusters[name])
                similarities = similarity_data.load_entry(name)
                with perf_timer('clustering: ') as t:
                    groups = cluster(similarities, similarities['distances'], distance_thresh) #gmm_clusters[name]) #2)
                #plt.show()
                
                mfig = plut.MultiFigure()
                mfig.begin(max_cols=5, title=make_name(name) + ' ' + 'clustering', size=figsize)
                #gmm_clusters[name].cluster(0.2)
                
                
                #gmm_clusters[name].cluster_spectral()
                cur_name = make_name(name)
            #endif
        
            mfig.add_subplot(char)
            glyph = ge.load_glyph(glyph_dir, name, char)
            #Jp = jp_data.load_entry(name, char)
            #fskel = Jp.Sd.fskel
            plut.stroke_shape(glyph['shape'], 'k')
            #areas = [stroke['shape'] for stroke in glyph['strokes']]

            for i, stroke in enumerate(glyph['strokes']):
                key = ss.make_stroke_id(name, char, i)
                cluster_id = groups[similarities['stroke_indices'][key]]
                shapes = [S for S in similarities['shapes'].values()]
                shape = shapes[similarities['stroke_indices'][key]]
                plut.fill_shape(shape, plut.default_color(cluster_id), alpha=0.8)

                #plut.fill_shape(Sd.component_shapes[i], plut.default_color(cluster_id*2), alpha=0.8)
                mu = np.mean(np.hstack(shape), axis=1)
                plt.text(*mu, '%d'%cluster_id, color='k')

            plut.setup(axis=False, axis_limits=geom.bounding_box(glyph['shape'], 30))
        
        if save_figs:
            mfig.end(os.path.join(output_dir, make_name(name) + '_' + '_shape_clustering' + '.pdf'))
        else:
            mfig.end()
    #endfor
#endfor
#%%
print('hello')

#%%
#Hacky stiliation test
import autograff.geom.icp as icp
reload(icp)


svgs = {3: svg.load_svg('./parts-sim/stem.svg'),
        2: svg.load_svg('./parts-sim/stem.svg'),
        1: svg.load_svg('./parts-sim/bottom-serif.svg'),
        5: svg.load_svg('./parts-sim/eye.svg')}

svgs = {0: svg.load_svg('./parts-sim/stem.svg'),
        1: svg.load_svg('./parts-sim/stem.svg'),
        3: svg.load_svg('./parts-sim/bottom-serif.svg'),
        2: svg.load_svg('./parts-sim/eye.svg')}

replacements = [svg.load_svg(f) for f in utils.files_in_dir('./parts-sim')]
replacements += [geom.affine_mul(geom.scaling_2d([-1,1]), S) for S in replacements]
replacements += [geom.affine_mul(geom.rot_2d(np.pi/4), S) for S in replacements]
# replacements = [svg.load_svg('./parts-sim/stem.svg'),
#         svg.load_svg('./parts-sim/stem.svg'),
#         svg.load_svg('./parts-sim/bottom-serif.svg'),
#         svg.load_svg('./parts-sim/eye.svg')]

def simp(S):
    if type(S) != list:
        S = [S]
    #return [dce(P, 0, 0.3) for P in S]
    return [geom.uniform_sample(P, 70) for P in S]
    #return [dce(P, 0, 0.20) for P in S]

txt = 'REPLACE'
candidates = defaultdict(set)
key_to_stroke_shape = {}
visited = ''
for char in txt:
    if char in visited:
        continue
    glyph = ge.load_glyph(glyph_dir, name, char)
    stroke_shapes = [stroke['shape'] for stroke in glyph['strokes']]
    for i, shape in enumerate(stroke_shapes):
        key = ss.make_stroke_id(name, char, i)
        cluster_id = groups[similarities['stroke_indices'][key]]
        #brk()
        candidates[cluster_id].add(key)
        key_to_stroke_shape[key] = shape

replacement_map = {}
for cluster_id, keys in candidates.items():
    errors = []
    transformed_reps = []
    keys = list(keys)
    for S in replacements:
        src_box = geom.bounding_box(S)
        err = 0
        reps = []
        for key in keys:
            shape = key_to_stroke_shape[key]
            box = geom.bounding_box(shape)
            mat = geom.rect_in_rect_side_transform(src_box, box)
            Ss = S
            Ss = [geom.affine_mul(mat, P) for P in S]
            mat = None
            try:
                A, e = icp.shape_icp(simp(Ss), simp(shape), init_pose=mat, max_iterations=20, C=0)
                reps.append(geom.affine_mul(A, Ss))
                err += e
            except ValueError:
                err += 1000
                brk()
                print('Failed ICP')
        transformed_reps.append(reps)
        errors.append(err/len(keys))

    print(errors)
    I = np.argsort(errors)
    #brk()

    #i = np.argmin(errors)
    if e < 1000:
        replacement_map[cluster_id] = replacements[I[0]]
print('Done')
#%%
def simp(S):
    if type(S) != list:
        S = [S]
    #return [dce(P, 0, 0.3) for P in S]
    return [geom.uniform_sample(P, 70) for P in S]
    #return [dce(P, 0, 0.20) for P in S]

import autograff.geom.icp as icp
reload(icp)

txt = 'REPLAC'

svgs = {3: svg.load_svg('./parts-sim/stem.svg'),
        2: svg.load_svg('./parts-sim/stem.svg'),
        1: svg.load_svg('./parts-sim/bottom-serif.svg'),
        5: svg.load_svg('./parts-sim/eye.svg')}

#replacement_map = svgs

mfig = plut.MultiFigure()
mfig.begin(max_cols=5, size=figsize)

for char in txt:
    mfig.add_subplot()
    glyph = ge.load_glyph(glyph_dir, name, char)
    #Ss = similarity_data.load_entry(name, char)
    #Sd = sd_data.load_entry(name, char)
    #fskel = Sd.fskel #Sd.fskel
    #plut.stroke_shape(glyph['shape'], 'k')
    #stroke_shapes = Sd.component_shapes
    #LOD = Ss.LODs[0]
    #stroke_shapes = [lod['shape'] for lod in LOD]
    stroke_shapes = [stroke['shape'] for stroke in glyph['strokes']]
    for i, shape in enumerate(stroke_shapes):
        key = ss.make_stroke_id(name, char, i)
        cluster_id = groups[similarities['stroke_indices'][key]]
        #shapes = [S for S in similarities.shapes.values()]
        #shape = shapes[similarities.stroke_indices[key]]
        box = geom.bounding_box(shape)
        mu = np.mean(np.hstack(shape), axis=1)
        plt.text(*mu, '%d'%cluster_id, color='r')
        if not cluster_id in replacement_map:
            plut.fill_shape(shape, 'k')
        else:
            print('fitting')
            S = replacement_map[cluster_id]
            src_box = geom.bounding_box(S)
            mat = geom.rect_in_rect_side_transform(src_box, box)
            #S = [geom.affine_mul(mat, P) for P in S]
            #mat = None
            # #brk()
            mat, err = icp.shape_icp(simp(S), simp(shape), init_pose=mat, max_iterations=100, C=4)
            print('finished: %.3f'%err)
            S = [geom.affine_mul(mat, P) for P in S]

            plut.fill_shape(S, 'k')

    plut.setup(axis=False, axis_limits=geom.bounding_box(glyph['shape'], 30))

if save_figs:
    mfig.end('sim-stylization-test.pdf')
else:
    mfig.end()

#%%
#
#
#    if 'similarities' in passes:
#        ax = passes['similarities'].add_subplot(char)
#        plut.stroke_shape(fskel.shape, 'k')
#        gmms = Sg.graph['stroke_gmms']
#        #pdb.set_trace()
#        sg.draw_stroke_gmms(Sg)
#        #sg.draw_stroke_graph(Sg)
#        plut.setup(axis=False, axis_limits=geom.bounding_box(fskel.shape, 30), ax=ax)
#        
##    
##    if save_data:
##        sg_data.add_entry(Sg, name, char)
##    
#    
#for suffix, mfig in list(passes.items()):
#    if save_figs:
#        mfig.end(os.path.join(output_dir, name + '_' + suffix + '.pdf'))
#    else:
#        mfig.end()
                


