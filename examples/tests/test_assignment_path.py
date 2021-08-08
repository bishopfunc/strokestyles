#%%
from importlib import reload
_r = reload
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
# data_path = lambda f: os.path.join(os.path.expanduser("~/Dropbox/fontdata/makemehanzi_kim/svg"), f)

db = ttf.FontDatabase(os.path.expanduser("~/Dropbox/fontdata/fonts"))

inputs = [('HWT Geometric', 'B'),
          ('Old London', 'R'),
          ('Old London', 'A'),
          ('Old London', 'S'),
          ("Keep on Truckin'FW", 'A'),
          ("HeavyHeap-Regular", "M"),
          ("College Semi condensed", "R"),
          ("Orbe Pro", "R"),
          ("Amador", "A"),
          ("Kegger", "K"),
          ("Impact", "Q"),
          ("Georgia", "B"),
          ("Times New Roman Bold", "X"),
          ("Moderne Fraktur", "R"),
          ("Manicotti Regular", "A"),
          ("Bickham Script Pro 3 Bold", "R")
          ]

#fskel = fs.create_feature_skeleton((db, *inputs[-1]))
# fskel = fs.create_feature_skeleton(data_path('34233.svg'), flip_y=True, union=True)
fskel = fs.create_feature_skeleton(data_path('test_svgs/35529-crossing-nested.svg'))
#fskel = fs.create_feature_skeleton(data_path('silhouettes/hand-1.svg'))
#fskel = fs.create_feature_skeleton(data_path('test_svgs/cross-tester.svg'))
# fskel = fs.create_feature_skeleton(data_path('test_svgs/old-london-f1.svg'))
print('done')

'''
Impact M is an example where "extending path" heuristic breaks.
'''
#%%
plut.figure(5, 5)
fskel.draw_shape_and_skeleton()
dd.draw_forks(fskel, [], draw_ids=True, fontsize=5, offset=[10, 0])
plut.show(axis=True)

#%%
#import autograff.gauss.gmm as gmm
from collections import defaultdict
import networkx as nx
from autograff.graph import graph_branches

import pdb
brk = pdb.set_trace

fork = 195  #280 #1054 #803 #46 #686 #803 #686 #387 #803 #390 #46 #335 #46 # 12
sector = 2
disk = fskel.disks[fork]
rect = geom.make_centered_rect(disk.center-[100,0], np.ones(2)*disk.r*6)
#rect = geom.make_rect(*rect)
plut.figure(5, 3)
fskel.draw_shape_and_skeleton()
#fs.draw_forks(fskel, [fork])

disks = fskel.disks
vpos = fskel.vpos

scale = 1

pie = fs.ForkPie(fskel, fork)


def compute_ligature_segment(fskel, c):
    v_to_bid = fskel.normal_vertices_to_bids
    lig = fskel.ligature_vertices[c]
    # for v in lig:
    #     plut.fill_circle(fskel.vpos[v], 6, 'b')
    G = nx.Graph()
    G.add_nodes_from(lig)
    for a, b in fskel.MA.edges():
        if G.has_node(a) and G.has_node(b):
            G.add_edge(a, b)
    segment = graph_branches(G)[0]

    ribs = []
    contact = set(fskel.features[c].contact_inds)
    disks = fskel.disks
    for n in [segment[0], segment[-1]]:
        a, b = disks[n].anchors
        if a in contact:
            ribs.append(a)
        else:
            ribs.append(b)

    return segment, ribs


C = set()
invalid = set()
# Candidate sector concavities
for c in fskel.C:
    if c in invalid:
        continue
    if not pie.is_feature_in_sector(c, 1):
        invalid.add(c)
        continue
    C.add(c)
C = list(C)
disks = fskel.disks
#fskel.compute_ligature_regions(debug_draw=True)
for c in C:
    segment, ribs = compute_ligature_segment(fskel, c)
    fs.draw_branch(fskel.MA, segment, 'r', linewidth=2.)
    plut.draw_line(disks[segment[0]].center, fskel.points[ribs[0]], 'c')
    plut.draw_line(disks[segment[-1]].center, fskel.points[ribs[1]], 'c')
plut.show()

def draw_ligature(fskel, c, clr):
    segment, ribs = fskel.compute_ligature_segment(c)
    contact = fskel.features[c].contact
    P = fs.branch_contour(segment, fskel.vpos)
    if (geom.distance(contact[:,0], P[:,0]) <
        geom.distance(contact[:,-1], P[:,0])):
        contact = contact[:,::-1]

    plut.fill_poly(np.hstack([P, contact]), 'k', alpha=0.2)
    fs.draw_branch(fskel.MA, segment, clr, linewidth=1.5)
    plut.stroke_poly(contact, 'k', closed=False, linewidth=1.5, zorder=1000)
    plut.draw_line(fskel.disks[segment[0]].center, fskel.points[ribs[0]], 'c', linewidth=0.5)
    plut.draw_line(fskel.disks[segment[-1]].center, fskel.points[ribs[1]], 'c', linewidth=0.5)


plut.figure(5, 3)
fskel.draw_shape_and_skeleton()

def get_longest_branch_path(fork, seg):
    v_to_bid = fskel.normal_vertices_to_bids
    branches = []
    longest = -1
    for s in [seg, seg[::-1]]:
        v = s[0]
        if not v in v_to_bid:
            v = s[1]
        bpath = fskel.branch_path(fork, v_to_bid[v])
        if len(bpath) > len(branches):
            branches = bpath
    return branches

# Otherwise, for each delimiting branch identify the first concavity (if any) that produces a ligature point
# along a depth-first traversal of the branch starting from the fork.
def get_branch_path_and_reorient_ligature(fskel, seg, branch):
    fork = branch[0]

    v_to_bid = fskel.normal_vertices_to_bids

    branches = get_longest_branch_path(fork, seg)
    if len(branches)==1 and branches[0][0] == branches[0][-1]: # Loop case

        # make sure we are oriented properly
        if fs.branch_key(branches[0]) != fs.branch_key(branch):
            branches[0] = branches[0][::-1]
    else:
        branches = fs.reorient_branch_sequence(branches, fork)

    # construct path
    path = list(branches[0])
    for br in branches[1:]:
        path += br[1:]

    #a = 0
    #b = len(seg)-1
    a = 0
    b = len(path)-1
    for i, v in enumerate(path):
        if v==seg[0]:
            a = i
        if v==seg[-1]:
            b = i
    if a > b:
        a, b = b, a
        seg = seg[::-1]
    return path, seg, (a, b)

def chord_length_between(L, a, b):
    if a==b:
        return 0
    if b < a:
        a, b = b, a
    return np.sum(L[a:b]) #geom.chord_length(P[:,a:b+1])

#def sector_concavities(fskel, pie, sector, debug_draw=True):
# plut.stroke_circle(disks[pie.fork].center, disks[pie.fork].r, plut.colors.cyan, alpha=0.3)
plut.fill_circle(disks[pie.fork].center, 6, 'k', zorder=100)
if True: #for sector in [0]: #, 1, 2]: #range(3): #zzz in [0]: #sector in [sector]: #range(sec): #[sector]: #range(1):
    #fskel.sector_concavities(pie, sector, debug_draw=True)
    #if False:
    #best = sector_concavities(fskel, pie, j)
    debug_draw = True
    # branches on the side of this sector
    disks = fskel.disks
    vpos = fskel.vpos
    fork = pie.fork
    flexures = fskel.MA.graph['flexures']
    plut.fill_poly(pie.sector_polygons[sector], plut.default_color(sector), alpha=0.25)
    delimiting_branches = pie.get_sector_adjacent_branches(sector)
    if debug_draw:
        for branch in delimiting_branches:
            #fs.draw_branch(fskel.MA, branch, 'k', linewidth=1)
            pass #plut.stroke_circle(disks[branch[-1]].center, disks[branch[-1]].r, plut.colors.cyan, alpha=0.3)


    C = set()
    invalid = set()
    # Candidate sector concavities
    for c in fskel.C:
        if c in invalid:
            continue
        if not pie.is_feature_in_sector(c, sector):
            invalid.add(c)
            continue
        if debug_draw:
            draw_ligature(fskel, c, np.ones(3)*0.5)
            #plut.fill_circle(fskel.feature_point(c), 7, np.ones(3)*0.5, zorder=1000)
        C.add(c)
    C = list(C)
    #brk()

    # ligature segments, ribs and paths along MA for each concavity
    ligatures = {}
    ribs = {}

    dists = []
    dists_to_c = []

    # Find ligature segments, and if one overlaps with fork, simply assign it
    for c in C:
        seg, r = compute_ligature_segment(fskel, c)
        ribs[c] = r
        ligatures[c] = seg
        lig = fskel.ligature_vertices[c]
        if fork in lig:
            dists.append(0)
            dists_to_c.append(c)
            break

    # No overlap, so search along the hierarchy of each delimiting branch
    if not dists:
        for branch in delimiting_branches:
            bk = fs.branch_key(branch)
            # Search for first ligature (if any) and identify path
            # the includes all the branches overlapping with the ligature and with the shortest path connecting
            # the ligature to the fork.
            first = None
            bestc = None
            for c, seg in ligatures.items():
                cpath, cseg, (a, b) = get_branch_path_and_reorient_ligature(fskel, seg, branch)
                #brk()
                if fs.branch_key(cpath) != bk:
                    continue
                if first is None or b < first:
                    path = cpath
                    seg = cseg
                    inds = [a, b]
                    first = b #len(cpath)
                    bestc = c
            if first is None:
                continue

            # We found a ligature and a path, identify the end-disk
            # by visiting each path disk in order startingfrom the fork and terminating early if
            # (i) we encounter a disk that has a rib terminating at the extremum of a convex CSF
            # (ii) we ecounter a fork that does not overlap with the previously visited fork.
            cur_fork = fork
            end = len(path) - 1
            for i, v in enumerate(path):
                if v in flexures:
                    m = flexures[v]
                    if pie.is_feature_in_sector(m, sector):
                        continue
                    if debug_draw:
                        m = flexures[v]
                        plut.draw_line(disks[v].center, fskel.feature_point(m), 'r', linestyle=':')
                        plut.draw_marker(fskel.feature_point(m), 'k', marker='X', markersize=5)
                    end = i
                    break
                if fskel.MA.degree(v) > 2:
                    if fs.disks_overlap(fskel, cur_fork, v):
                        cur_fork = v
                    else:
                        end = i
                        break

            # A concavity can be assigned to the sector if for any of the ligature poins
            # sf <
            # Evaluate distances
            P = fs.branch_contour(path, fskel.vpos)
            #if debug_draw:
            #    plut.stroke_poly(P, 'm', closed=False, zorder=1000)
            L = geom.chord_lengths(P)


            a, b = inds
            less = False
            for i in range(a, b+1):
                sf = chord_length_between(L, 0, i)
                se = chord_length_between(L, i, end)
                rf = disks[fork].r
                re = disks[path[end]].r
                if sf - rf <= se - re:
                    less = True
                    break
            if less: #
                sf = chord_length_between(L, 0, b)
                rf = disks[fork].r
                dists.append(sf - rf)
                dists_to_c.append(bestc)

    if dists:
        i = np.argmin(dists)
        best = dists_to_c[i]
        if debug_draw:
            for c in C:
                if c==best:
                    draw_ligature(fskel, c, 'r')
                    plut.fill_circle(fskel.feature_point(c), 7, 'r', zorder=2000)


plut.setup() #caxis_limits=rect)
plt.savefig('assign-missed.pdf')
plt.show()

