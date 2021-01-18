#%%
from __future__ import division
from importlib import reload
import time, copy, os, sys
import pdb
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

# Add module paths, modify module_paths.py to adjust 
import module_paths

import autograff.geom as geom
import autograff.utils as utils
import autograff.svg as svg
import autograff.plut as plut
import autograff.geom.clipper_wrap as clip
import stroke_decomposition.common as cmn
reload(cmn)
from stroke_decomposition.common import *
import stroke_decomposition.stroke_similarity as ss
reload(ss)

import argparse

def run():
    jp_data = FontDataSource(os.path.join(cfg.output, 'data/junction_parsing'), 'jp')
    similarity_data = FontDataSource(os.path.join(cfg.output, 'data/stroke_similarities'), 'sim')
    output_dir = utils.create_dir(os.path.join(cfg.output, 'images/stroke_simmilarities')) 


    skip_fonts = set([])
    num_entries = jp_data.size()

    c = 0
    cur_name = ''
    plot = False
    stroke_clusters = {}

    #%%
    for name, char in jp_data.iterate_entries(font_subset=cfg.items, only_chars=cfg.chars):
        bail = False
        #pdb.set_trace()
        c += 1
        utils.print_same_line('%d of %d. Adding strokes for %s:%s'%(c, num_entries, name, char))
        #print(name)
        if name in skip_fonts:
            continue
        if name != cur_name:
            if plot:
                if cur_name:
                    if save_figs:
                        mfig.end(os.path.join(output_dir, cur_name + '_' + 'segmentation' + '.pdf'))
                    else:
                        mfig.end()
                        #endif
                    #endif
                mfig = plut.MultiFigure()
                mfig.begin(max_cols=5, title=name + ' ' + 'segmentation', size=figsize)
            if False: #similarity_data.has_entry(name):
                print('Preloading ' + name)
                stroke_clusters[name] = similarity_data.load_entry(name)
            else:
                stroke_clusters[name] = ss.create_stroke_clusters(name)

            #stroke_clusters[name] = ss.create_stroke_clusters(name)
            cur_name = name
        #endif
        try:
            Jp = jp_data.load_entry(name, char)
        except:
            print('Failed to load %s:%s'%(name, char))
            continue

        ss.add_strokes(stroke_clusters[name], Jp, name, char)

        if plot:
            mfig.add_subplot(char)
            fskel = Jp.Sd.fskel
            plut.stroke_shape(fskel.shape, 'k')
            Ss.Sd.draw_stroke_shapes()

            plut.setup(axis=False, axis_limits=geom.bounding_box(fskel.shape, 30))

    if plot:
        if save_figs:
            mfig.end(os.path.join(output_dir, name + '_' + 'segmentation' + '.pdf'))
        else:
            mfig.end()

#%%
reload(ss)
json_path = utils.create_dir(os.path.join(data_dir, 'data/stroke_distances'))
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
similarity_data = FontDataSource(os.path.join(data_dir, 'data/stroke_similarities'), 'sim')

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
name = font_subset[0] #'Regensburg Regular' #cfg.items[0]
chars = 'APRIL'
IT = list(jp_data.iterate_entries(font_subset=font_subset, only_chars=chars))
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
            Jp = jp_data.load_entry(name, char)
            fskel = Jp.Sd.fskel
            plut.stroke_shape(fskel.shape, 'k')
            stroke_shapes = Jp.stroke_areas #[lod['shape'] for lod in LOD]

            for i, gmm in enumerate(stroke_shapes):
                key = ss.make_stroke_id(name, char, i)
                cluster_id = groups[similarities['stroke_indices'][key]]
                shapes = [S for S in similarities['shapes'].values()]
                shape = shapes[similarities['stroke_indices'][key]]
                plut.fill_shape(shape, plut.default_color(cluster_id*3), alpha=0.8)

                #plut.fill_shape(Sd.component_shapes[i], plut.default_color(cluster_id*2), alpha=0.8)
                mu = np.mean(np.hstack(shape), axis=1)
                plt.text(*mu, '%d'%cluster_id, color='k')

            plut.setup(axis=False, axis_limits=geom.bounding_box(fskel.shape, 30))
        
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
mfig = plut.MultiFigure()
mfig.begin(max_cols=5, size=figsize)

svgs = {2: svg.load_svg('./parts-sim/bar.svg'),
        3: svg.load_svg('./parts-sim/bottom-serif.svg'),
        1: svg.load_svg('./parts-sim/eye.svg')}

for char in chars:
    mfig.add_subplot()
    Ss = ss_data.load_entry(name, char)

    fskel = Ss.Sd.fskel
    plut.stroke_shape(fskel.shape, 'k')
    #stroke_shapes = Sd.component_shapes
    LOD = Ss.LODs[0]
    stroke_shapes = [lod['shape'] for lod in LOD]

    for i, shape in enumerate(stroke_shapes):
        key = make_stroke_id(name, char, i)
        cluster_id = groups[similarities.stroke_indices[key]]
        #shapes = [S for S in similarities.shapes.values()]
        #shape = shapes[similarities.stroke_indices[key]]
        box = geom.bounding_box(shape)
        if True: #not cluster_id in svgs:
            plut.fill_shape(shape, 'k')
        else:
            S = svgs[cluster_id]
            src_box = geom.bounding_box(S)
            mat = geom.rect_in_rect_side_transform(src_box, box)
            S = [geom.affine_mul(mat, P) for P in S]
            plut.fill_shape(S, 'k')

    plut.setup(axis=False, axis_limits=geom.bounding_box(fskel.shape, 30))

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
                


