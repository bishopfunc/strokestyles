#!/usr/bin/env python3
import strokestyles.stroke_decomposition as sd
import numpy as np
import pdb
import autograff.utils as utils
import os

brk = pdb.set_trace

def path_corner_flags(Sd, path):
    return [1 if p.n in Sd.elbows else 0 for p in path]

def path_corner_radii(Sd, path):
    features = Sd.fskel.features
    radii = []
    for p in path:
        if p.n in Sd.elbows:
            c, = Sd.elbows[p.n].C
            radii.append(features[c].r)
        else:
            radii.append(0)
    return radii

def lower_name(char):
    if char.islower():
        return 'lower_' + char
    return char

def glyph_name(name, char):
    return '%s_%s'%(name,lower_name(char))

def load_glyph(path, name, char):
    glyph = utils.load_json(os.path.join(path, glyph_name(name, char) + '.json'))
    glyph['shape'] = [np.array(P) for P in glyph['shape']]
    for stroke in glyph['strokes']:
        stroke['P'] = np.array(stroke['P'])
        stroke['shape'] = [np.array(P) for P in stroke['shape']]
    return glyph

def create_glyph(Sd, stroke_areas, name='', char=''):
    ''' Build glyph structure for export'''
    strokes = []
    features = Sd.fskel.features
    #brk()
    def corner_flag(corner):
        if corner.kind == 'elbow':
            return 1
        elif corner.kind == 'flexure':
            return 2
        else:
            return 3

    ok_strokes = set()

    paths = Sd.paths.get_paths(Sd)

    #brk()
    for i, path in enumerate(paths):
        P = [p.p for p in path]
        if len(P) < 2:
            continue

        stroke = {}
        stroke['P'] = np.array(P)
        if stroke_areas:
            stroke['shape'] = stroke_areas[i]
        stroke['corner_flags'] = path_corner_flags(Sd, path)
        stroke['corner_radii'] = path_corner_radii(Sd, path)
        stroke['Wv'] = np.array([p.r for p in path])
        stroke['W'] = np.array(stroke['Wv'][:-1])

        strokes.append(stroke)
        ok_strokes.add(i)
    #endfor

    connectivity = compute_connectivity(Sd, paths)
    connectivity_rec = {}

    links = []
    for link in connectivity['links']: #.stroke_links:
        if (link['linked_stroke'] in ok_strokes and
            link['link_stroke'] in ok_strokes):
            links.append(link)

    joins = []
    for join in connectivity['joins']: #.joins:
        #if join.end_node is None:
        #    continue
        if np.any([i not in ok_strokes for i in join['strokes']]):
            continue
        joins.append(join)

    terminals = []
    for term in connectivity['terminals']: #.terminals:
        if term['stroke'] in ok_strokes:
            #pdb.set_trace()
            terminals.append(term)

    connectivity_rec['terminals'] = terminals
    connectivity_rec['links'] = links
    connectivity_rec['joins'] = joins

    glyph = dict(strokes=strokes,
                    connectivity=connectivity_rec,
                    info=Sd.fskel.glyph_data,
                    shape=Sd.fskel.shape)
    if name:
        glyph['info']['name'] = name
    if char:
        glyph['info']['char'] = char
    glyph['info']['height'] = Sd.fskel.glyph_data['height']

    #filename = '%s_%s'%(name,lower_name(char))
    if name:
        return glyph, glyph_name(name, char)
    else:
        return glyph


def path_endpoints_are_branch_endnodes(path, branch):
    if path[0].n == branch[-1] and path[1].n == branch[-2]:
        return 0
    if path[-1].n == branch[-1] and path[-2].n == branch[-2]:
        return 1
    return -1

def find_path_indices(Sd, branch_nodes, path_nodes):
    I = []
    branch_nodes = set(branch_nodes)
    for i, nodes in enumerate(path_nodes):
        if not (branch_nodes - nodes):
            I.append(i)
    return I
#endf

def compute_link(Sd, jun, paths, path_nodes):
    protruding_branch = jun.protruding_branch

    if sd.BID(protruding_branch) in Sd.paths.disqualified_branches:
        return []

    host_branches = jun.host_branches


    Ip = find_path_indices(Sd, protruding_branch[:2], path_nodes)
    Ih = find_path_indices(Sd, host_branches[0][:2] + host_branches[1][:2], path_nodes)

    links = []
    if not Ip or not Ih:
        # This breaks for T-junctions that end in a blunt-tip branch
        # E.g. Manicotti Regular. Leaving for the moment, as that specific example breaks anyways
        # Also Balloon D Extra Bold 'B'
        #brk()
        return []

    fork = jun.forks[0]
    for ip in Ip:
        for ih in Ih:
            path = paths[ip]
            if path[0].n == fork:
                i = 0
            elif path[-1].n == fork:
                i = 1
            else:
                print('broken link')
                continue
            links.append(dict(linked_stroke=ih,
                                link_stroke=ip,
                                link_terminal=i))
    return links
#endfor

def compute_join(Sd, jun, paths):
    root_branch = jun.branch
    strokes = []
    terminals = []

    for i, path in enumerate(paths):
        res = path_endpoints_are_branch_endnodes(path, root_branch)
        if res < 0:
            continue
        strokes.append(i)
        terminals.append(res)

    if len(terminals) < 2:
        print('Corrupted join')
        return []

    return [dict(strokes=strokes, terminals=terminals)]
#endfor

def compute_connectivity(Sd, paths):
    links = []
    joins = []
    terminals = []

    valid_junctions = []
    for jun in Sd.junctions:
        if (set(jun.forks) & Sd.morphological_tips):
            continue
        valid_junctions.append(jun)

    T_and_Y_junctions = {}
    T_and_TY_junctions = {}
    Y_junctions = {}

    for jun in valid_junctions:
        if jun.kind == 'T':
            T_and_TY_junctions[jun.forks[0]] = jun
        elif jun.kind == 'Y':
            if jun.subtype == 'T':
                T_and_TY_junctions[jun.forks[0]] = jun
            else:
                Y_junctions[jun.forks[0]] = jun

        if jun.kind == 'T' or jun.kind == 'Y':
            T_and_Y_junctions[jun.forks[0]] = jun

    path_nodes = [set([p.n for p in path]) for path in paths]

    for jun in valid_junctions:
        #brk()
        if jun.kind == 'T' or (jun.kind == 'Y' and jun.subtype == 'T'):
            links += compute_link(Sd, jun, paths, path_nodes)
    #endfor

    for jun in valid_junctions:
        if jun.kind == 'Y' and jun.subtype != 'T':
            joins += compute_join(Sd, jun, paths)
    #endfor

    for i, path in enumerate(paths):
        if path[0].n not in T_and_Y_junctions:
            terminals.append(dict(stroke=i, terminal=0))
        if path[-1].n not in T_and_Y_junctions:
            terminals.append(dict(stroke=i, terminal=1))
    #endfor

    # Connectivity, note terminal indices are 0 or 1
    connectivity = {}
    connectivity['terminals'] = terminals
    connectivity['links'] = links
    connectivity['joins'] = joins
    
    return connectivity
#endf
