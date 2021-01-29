#!/usr/bin/env python3
from importlib import reload
import numpy as np
import autograff.geom as geom
import autograff.plut as plut
import strokestyles.stroke_decomposition as sd
import strokestyles.feature_skeleton as fs
import strokestyles.imaging as imaging
import matplotlib.pyplot as plt
import csfs.casa as casa

from matplotlib.colors import ListedColormap
reload(casa)
reload(plut)

style = lambda: None
style.lw_thick = 2
style.lw_medium = 1
style.lw_thin = 0.25
style.lw_segment = 0.5
style.color_ligature = 'r'
style.color_disk = plut.colors.cyan
style.len_tangent = 60
style.alternate_colors = [np.ones(3)*0.5, np.ones(3)*0.3]

style.marker_radius = 7
style.tangent_len = 30
style.lw_ligature = 1.5
style.bmp_clr_src = np.array([0, 0.85, 1.0]) #np.array([1, 0.6, 0]) #np.array([0, 0.75, 1.0])  # [1, 0, 1]) #0.165,0.427,1.0])
style.bmp_clr_dst = np.array([0.0, 0.0, 0.0])
style.bmp_clr_conc = np.array([1, 0.75, 0])
style.bmp_clr_cins = np.array([1., 0., 1.])

def draw_branch(Sd, branch, color, linestyle='-', alpha=1.):
    vpos = Sd.MA.graph['vpos']
    P = sd.branch_contour(branch, vpos)
    plut.stroke_poly(P, color, linewidth=style.lw_segment, linestyle=linestyle, closed=False, alpha=alpha)
#endf

def draw_image(im, clr=np.zeros(3), alpha=1):
    im = (np.array(im) > 0).astype(float)
    print(np.max(im))
    #im = np.ma.masked_where(im < 0.2, im)
    cmap = ListedColormap([np.ones(3), clr])
    plt.imshow(im, cmap=cmap, interpolation='none') #, alpha=alpha)

def junction_plot(Sd, kind, *args):
    kind = kind.lower()

    disks = Sd.MA.graph['disks']
    fork = args[0]

    sz = disks[fork].r*5
    rect = geom.make_centered_rect(disks[fork].center, [sz,sz])
    ioffset = 4

    plt.clf()
    plut.figure(2,2)
    if 'ma' in kind:

        casa.draw_shape_and_skeleton(Sd.MA, draw_features=False)
        #Sd.paths.draw_paths(alpha=0.5, smooth=1)
        plut.show(axis_limits=rect)
    elif 'sc' in kind:
        casa.draw_shape_and_skeleton(Sd.MA, features=False)
        Sd.paths.draw_scaffold(linewidth=2.5, ioffset=ioffset)
        plut.show(axis_limits=rect)
    elif 'y' in kind:
        casa.draw_shape_and_skeleton(Sd.MA, features=False)
        jun = args[1]
        forkC = args[2]
        lig, nonlig = sd.ligature_and_non_ligature_segments(Sd, jun.branch, forkC)
        sd.draw_branch(Sd, lig, 'r', 3)
        plut.fill_circle(disks[nonlig[0]].center, 6, 'k', zorder=1000)
        for c in jun.C:
            p = Sd.fskel.feature_point(c)
            b = Sd.fskel.feature_bisector(c)
            plut.fill_circle(p, 6, 'r')

            plut.draw_arrow(p + b*100, p, plut.colors.cyan)
        plut.show(axis_limits=rect)
    elif 'o' in kind:
        rast = args[1]
        rast.draw_errors = True
        res = args[2]()
        plut.show(ydown=False)
    elif 's' in kind:
        casa.draw_shape_and_skeleton(Sd.MA, features=False, skel_alpha=0.3)
        Sd.paths.draw_fake_segments()
        Sd.paths.draw_paths(alpha=0.5, linewidth=2, smooth=1., path_smooth=None, ioffset=ioffset)
        Sd.draw_junctions()
        plut.show(axis_limits=rect)


def draw_path_ligatures(Sd, branch_i, branch_j, draw_radii=False):
    ''' Draws the ligatures for branch_i and branch_j, together with tangents
    and the intermediate connecting (branch) path'''
    branches = [branch_i] + Sd.paths.branch_path(branch_i, branch_j)[1:-1] + [branch_j]
    segs = [Sd.paths.get_branch_segment(branch) for branch in branches]
    C = (sd.fork_concavities(Sd, branches[0][0]) |
         sd.fork_concavities(Sd, branches[-1][0]))
    #for i, branch in enumerate(branches):
    #    fs.draw_branch(Sd.MA, branch, 'k', linewidth=1)

    lig_i, nlig_i, pi, ti = Sd.paths.get_ligature_and_hermite_point(Sd, segs[0], C)
    lig_j, nlig_j, pj, tj = Sd.paths.get_ligature_and_hermite_point(Sd, segs[-1], C)
    lig_i.append(nlig_i[0])
    lig_j.append(nlig_j[0])

    for seg in segs[1:-1]:
        plut.stroke_poly(sd.segment_to_poly(seg), 'r', closed=False, linewidth=style.lw_thick, linestyle=':')

    for seg in [lig_i, lig_j]:
        plut.stroke_poly(sd.segment_to_poly(seg), 'r', closed=False, linewidth=style.lw_thick)

    if draw_radii:
        plut.stroke_circle(lig_i[-1].p, lig_i[-1].r, style.color_disk, linewidth=0.5, alpha=0.5)
        plut.stroke_circle(lig_j[-1].p, lig_j[-1].r, style.color_disk, linewidth=0.5, alpha=0.5)
    draw_tangent(pi, ti, plut.colors.cyan)
    draw_tangent(pj, tj, plut.colors.cyan)


def draw_adjusted_branch_path(Sd, branch_i, branch_j, adjust=True, CC=[]):
    ''' Draws the (optionally: adjust) path connecting branch_i to branch_j'''
    branches = [branch_i] + Sd.paths.branch_path(branch_i, branch_j)[1:-1] + [branch_j]
    segs = [Sd.paths.get_branch_segment(branch) for branch in branches]
    if not CC:

        C = (sd.fork_concavities(Sd, branches[0][0]) |
         sd.fork_concavities(Sd, branches[-1][0]))
        CC = [C, C]

    intermediate = segs[1:-1]
    seg_i, seg_j = segs[0], segs[-1]
    if adjust:
        seg_i, intermediate, seg_j, _ = sd.adjust_continuous_segments(Sd, seg_i,
                                                                      seg_j, *CC, intermediate_segments=intermediate)
        segs = [seg_i] + intermediate + [seg_j]
    for i, seg in enumerate(segs):
        # np.ones(3)*0.5
        draw_path_segment(Sd, seg, plut.default_color(i), linewidth=0, alpha=1, disk_color=style.color_disk, disk_alpha=0.15, sample=False)
    for i, seg in enumerate(segs):
        draw_path_segment(Sd, seg, plut.default_color(i), linewidth=style.lw_thick, alpha=1, disk_alpha=0.0, sample=False)

def debug_path_segment_raw(Sd, path):
    plt.cla()
    plut.figure(3, 3)
    Sd.fskel.draw_shape_and_skeleton()
    for p in path:
        plut.fill_circle(p.p, p.r, "r", alpha=0.5)
    plut.stroke_poly(np.array([p.p for p in path]).T, "b", closed=False)
    plut.show()


def draw_branch_disks(disks, branches, clr=plut.colors.cyan):
    if type(branches) == set:
        branches = [branches]
    for br in branches:
        for n in br:
            plut.stroke_circle(disks[n].center, disks[n].r, clr, linewidth=0.25, alpha=0.25)
            #plut.fill_circle(, clr, alpha=0.25)

def draw_path_segment(Sd, seg, clr, smooth=None, linewidth=1.0, disks=True, alpha=1,
                    disk_alpha=0.1, disk_color=None, sample=True, weight_pow=1):
    if smooth is None:
        smooth = sd.cfg.path_sample_smooth
    if sample:
        seg = sample_segment(seg, Sd.ds, smooth, weight_pow=weight_pow)
    if disk_color is None:
        disk_color = style.color_disk #clr
    if disks and disk_alpha>0:
        for p in seg:
            plut.stroke_circle(p.p, p.r, disk_color, linewidth=0.5, alpha=disk_alpha)
            #plut.fill_circle(p.p, p.r, disk_color, alpha=disk_alpha)

    if alpha > 0:
        #plut.stroke_poly(np.array([p.p for p in seg]).T, 'k', closed=False, alpha=alpha, linewidth=linewidth)
        plut.stroke_poly(np.array([p.p for p in seg]).T, clr, closed=False, alpha=alpha, linewidth=linewidth)

def debug_path_segment(Sd, path, clr="r", smooth=None, weight_pow=1):
    plt.clf()
    plut.figure(3, 3)
    Sd.fskel.draw_shape_and_skeleton()
    draw_path_segment(Sd, path, clr, smooth, weight_pow=weight_pow)
    plut.show()

def draw_path_segments(Sd, segs, clr, linewidth=1.0, disks=True, alpha=1):
    for seg in segs:
        draw_path_segment(Sd, seg, clr, linewidth, disks, alpha)


def draw_path_segments_replace(
    Sd, segs, replacements, clr, linewidth=1.0, disks=True, alpha=1
):
    ids = set([segment_to_bid(seg) for seg in replacements])
    for seg in segs:
        if not segment_to_bid(seg) in ids:
            draw_path_segment(Sd, seg, clr, linewidth, disks, alpha)
    for seg in replacements:
        draw_path_segment(Sd, seg, clr, linewidth, disks, alpha)
        # self.draw_path_segment(imdraw, seg)
#endf

def get_branch_colors(Sd):
    branch_colors = {}
    # brk()
    print(len(Sd.branches))
    for i, branch in enumerate(Sd.branches):
        branch_colors[sd.BID(branch)] = plut.default_color(i)
    return branch_colors

def draw_initial_segments(Sd, alpha=0.8):
    ''' Draws segments prior to segmentation (equivalent to branches)'''
    rast = sd.DiskRasterizer(Sd, raster_size=1024)
    branch_colors = get_branch_colors(Sd)
    for i, b in enumerate(Sd.branches):
        seg = Sd.paths.get_branch_segment(b)
        color = branch_colors[sd.BID(b)] #plut.default_color(i)
        area = rast.branch_area(b)
        zorder = -len(b) #np.random.randint(0, 1000) #-len(b)
        a = alpha
        if sd.BID(b) in Sd.paths.disqualified_branches:
            a = alpha*0.25 #-1000
            zorder = -1000
        plut.fill_shape(area, color, alpha=a, zorder=zorder)
    for i, b in enumerate(Sd.branches):
        draw_branch(Sd, b, 'k')
# endf

def draw_final_segments(Sd, alpha=0.8):
    ''' Draws segments after segmentation '''
    comps = list(sd.connected_component_subgraphs(Sd.paths.G))
    rast = sd.DiskRasterizer(Sd, raster_size=1024)
    branch_colors = get_branch_colors(Sd)
    for i, comp in enumerate(comps):
        segs = [Sd.paths.segments[i] for i in comp.nodes()]
        for seg in segs:
            color = branch_colors[sd.segment_to_bid(seg)] #plut.default_color(i)
            area = rast.segment_area(seg)
            plut.fill_shape(area, color, alpha=alpha)
    for i, comp in enumerate(comps):
        segs = [Sd.paths.segments[i] for i in comp.nodes()]
        for seg in segs:
            plut.stroke_poly(np.array([p.p for p in seg]).T, 'k', closed=False, linewidth=style.lw_segment)
#endf


def draw_cover(output):
    b = output['bmp_comp']
    rast = b['rast']

    imdraw1, imdraw2 = b['im1'], b['im2']
    support_segs = output['support']
    segs = b['paths']

    src = (np.array(imdraw1[0]) > 0).astype(float)
    dst = (np.array(imdraw2[0]) > 0).astype(float)

    from matplotlib.colors import ListedColormap

    clr1 = style.bmp_clr_src #np.array([0, 0.75, 1.0])  # [1, 0, 1]) #0.165,0.427,1.0])
    clr2 = style.bmp_clr_dst #np.array([0.0, 0.0, 0.0])

    cmap_orig = ListedColormap([clr1])
    cmap_ins = ListedColormap([clr1 + (clr2 - clr1) * 0.5])
    cmap_stroke = ListedColormap([np.ones(3) + (clr2 - np.ones(3)) * 0.5])

    msk = lambda im: np.ma.masked_where(im < 0.5, im)

    im_orig = msk(np.clip(src - dst, 0, 1))
    im_stroke = msk(np.clip(dst - src, 0, 1))
    im_ins = msk(np.clip(imaging.morpho_open(src * dst), 0, 1))

    imshow = lambda im, cmap: plt.imshow(im, cmap=cmap, interpolation="none")
    #imshow(im_c, cmap='viridis') #, cmap_c)
    imshow(im_orig, cmap_orig)
    imshow(im_stroke, cmap_stroke)
    imshow(im_ins, cmap_ins)

    S = [geom.affine_mul(rast.mat, P) for P in rast.Sd.shape]
    plut.stroke_shape(S, "k", closed=True, linewidth=0.25)

    if segs:
        for seg in segs:
            seg = rast.sample_segment(seg)
            Sp = geom.affine_mul(rast.mat, sd.segments_to_polylines([seg]))
            plut.stroke_shape(Sp, "r", closed=False, linewidth=0.75)

    # for seg in support_segs:
    #     P = geom.affine_mul(rast.mat, seg)
    #     plut.plot(P, 'r', linewidth=0.5)


def det22(mat):
    return mat[0,0] * mat[1,1] - mat[0,1]*mat[1,0]

def screen_length(l):
    trans = plt.gca().transData.inverted()
    scale = np.sqrt(det22(trans.get_matrix()))*200
    return l*scale

def draw_arrow(a, b, clr, pad=0):
    d = geom.normalize(b - a)
    a = a + d*pad
    b = b - d*pad
    plut.draw_arrow(a, b, clr, linewidth=1)

def draw_concavity(Sd, c, clr=None, r=None):
    if clr is None:
        clr = 'r'
    if r is None:
        r = style.marker_radius
    f = Sd.features[c]
    plut.fill_circle(Sd.fskel.feature_point(c), r, clr, zorder=100)

def draw_bisector(Sd, c):
    f = Sd.features[c]
    d = Sd.fskel.feature_bisector(c)
    p = Sd.fskel.feature_point(c)
    draw_arrow(p + d*screen_length(style.tangent_len), p + d*10, plut.colors.cyan)

def draw_tangent(p, t, clr, l=None):
    if l is None:
        l = style.tangent_len
    t = geom.normalize(t)
    draw_arrow(p, p + t*screen_length(l), clr)

def draw_disqualified(Sd, branches=[]):
    if not branches:
        branches = Sd.branches
    for branch in branches:
        if sd.BID(branch) in Sd.paths.disqualified_branches:
            sd.draw_branch(Sd, branch, 'r', linestyle=':', linewidth=style.lw_ligature)

def draw_disks(P, R):
    for p, r in zip(P, R):
        plut.stroke_circle(p, r, plut.colors.cyan, linewidth=0.25, alpha=0.25)
    P = np.array(P)
    plut.stroke_poly(P.T, 'k', closed=False)

def draw_split(Sd, a, b):
    plut.draw_line(Sd.fskel.feature_point(a), Sd.fskel.feature_point(b), plut.colors.cyan, linestyle=':', linewidth=1.5)

class OutputDraw:
    def __init__(self):
        pass

    def draw_entry_pre(self, kind, Sd, output, key, index=0):
        if kind=='elbow':
            self.draw_pre_elbow(Sd, output, key, index)
        elif kind=='blunt':
            self.draw_pre_blunt(Sd, output, key, index)
        elif kind=='null':
            self.draw_pre_null(Sd, output, key, index)
        elif kind=='crossing':
            self.draw_pre_crossing(Sd, output, key, index)
        else:
            self.draw_pre(kind, Sd, output, key, index)

    def draw_entry(self, kind, Sd, output, key, index=0):
        if kind=='elbow':
            self.draw_elbow(Sd, output, key, index)
        elif kind=='blunt':
            self.draw_blunt(Sd, output, key, index)
        elif kind=='null':
            self.draw_null(Sd, output, key, index)
        else:
            self.draw(kind, Sd, output, key, index)

    def draw_entry_paths(self, kind, Sd, output, key, index=0):
        self.draw_paths(kind, Sd, output, key)

    def draw_pre_elbow(self, Sd, output, key, index=0):
        output = output['junctions'][key]['elbow']
        disks = Sd.MA.graph['disks']

        ligl = output['ligl']
        ligr = output['ligr']
        nonligl = output['nonligl']
        nonligr = output['nonligr']
        tips = output['tips']
        mid_points = output['mid_points']
        pl, tl = output['hpl']
        pr, tr = output['hpr']
        ttl = output['ttl']
        ttr = output['ttr']
        ins = output['ins']
        jun = output['jun']

        Sd.draw_shape_and_skeleton(draw_features=False)

        plut.stroke_poly(sd.segment_to_poly(ligl), style.color_ligature, closed=False, linewidth=style.lw_ligature)
        plut.stroke_poly(sd.segment_to_poly(ligr), style.color_ligature, closed=False, linewidth=style.lw_ligature)

        #sd.draw_branch(Sd, jun.branch, 'r', linewidth=style.lw_ligature)
        draw_disqualified(Sd)
        c, = jun.C
        draw_concavity(Sd, c)
        draw_bisector(Sd, c)

        draw_arrow(Sd.fskel.feature_point(c), disks[jun.branch[-1]].center, 'k', pad=10)

    def draw_elbow(self, Sd, output, key, index=0):
        output = output['junctions'][key]['elbow']
        disks = Sd.MA.graph['disks']

        ligl = output['ligl']
        ligr = output['ligr']
        nonligl = output['nonligl']
        nonligr = output['nonligr']
        tips = output['tips']
        mid_points = output['mid_points']
        pl, tl = output['hpl']
        pr, tr = output['hpr']
        ttl = output['ttl']
        ttr = output['ttr']
        ins = output['ins']
        jun = output['jun']

        Sd.draw_shape_and_skeleton(draw_features=False)

        #plut.stroke_poly(sd.segment_to_poly(ligl), style.color_ligature, closed=False, linewidth=style.lw_ligature)
        #plut.stroke_poly(sd.segment_to_poly(ligr), style.color_ligature, closed=False, linewidth=style.lw_ligature)

        c, = jun.C
        draw_concavity(Sd, c)
        pc = Sd.fskel.feature_point(c)

        for p in tips:
            plut.fill_circle(p, style.marker_radius, plut.colors.cyan)
            plut.draw_line(pc, p, np.ones(3)*0.25, linestyle=':')

        for p in mid_points:
            plut.fill_circle(p, style.marker_radius, 'b')

        plut.draw_line(pl, ins, np.ones(3)*0.0)#, linestyle=':')
        plut.draw_line(pr, ins, np.ones(3)*0.0)#, linestyle=':')

        plut.stroke_circle(nonligl[0].p, nonligl[0].r, style.color_disk, linewidth=style.lw_thin)
        plut.stroke_circle(nonligr[0].p, nonligr[0].r, style.color_disk, linewidth=style.lw_thin)


    def draw_pre_blunt(self, Sd, output, key, index=0):
        output = output['junctions'][key]['blunt']

        Sd.draw_shape_and_skeleton(draw_features=False)
        draw_disqualified(Sd)


    def draw_blunt(self,  Sd, output, key, index=0):
        output = output['junctions'][key]['blunt']
        disks = Sd.MA.graph['disks']
        Sd.draw_shape_and_skeleton(draw_features=False)
        jun = output['jun']
        tips = output['segment']
        tip = output['tip']
        pf, tf = output['hp']
        r = output['r']
     
        #draw_disqualified(Sd)
        plut.draw_line(tips[0], tips[1], 'r', linestyle=':')
        for p in tips:
            plut.fill_circle(p, style.marker_radius, plut.colors.cyan)
            q = geom.project(p, pf, tip)
            #plut.fill_circle(q, 15, 'r')
            plut.draw_line(p, q, 'r', linestyle=':', linewidth=0.25)
        plut.stroke_circle(tip, r, style.color_disk, linewidth=style.lw_thin)
        plut.stroke_circle(disks[key].center, disks[key].r, style.color_disk, linewidth=style.lw_thin)

        plut.draw_line(pf, tip, np.ones(3)*0.0)
        #draw_tangent(pf, tf, plut.colors.cyan)
        #draw_tangent(tip, geom.normalize(tip - pf), plut.colors.cyan)

    def draw_pre_null(self, Sd, output, key, index=0):
        output = output['junctions'][key]['null']
        jun = output['jun']
        Sd.draw_shape_and_skeleton(draw_features=False)
        draw_disqualified(Sd, jun.data['disqualified'])

    def draw_null(self, Sd, output, key, index=0):
        output = output['junctions'][key]['null']
        jun = output['jun']

        Sd.draw_shape_and_skeleton(draw_features=False)
        for branch in jun.data['other_branches']:
            sd.draw_branch(Sd, branch, 'k')

    def draw_pre_crossing(self, Sd, output, key, index=0):
        output = output['junctions'][key]['crossing']
        disks = Sd.MA.graph['disks']
        jun = output['jun']

        Sd.draw_shape_and_skeleton(draw_features=False)

        def offset(P):
            return geom.affine_mul(geom.trans_2d([12.0*index, 12.0*index]), P)

        #pdb.set_trace()
        if 'adjustments' in output:
            for adj in output['adjustments']:
                ligl = adj['ligl']
                ligr = adj['ligr']
                nonligl = adj['nonligl']
                nonligr = adj['nonligr']
                clr = plut.default_color(index) #style.color_ligature

                if ligl:
                    plut.stroke_poly(offset(sd.segment_to_poly(ligl)), clr, closed=False, linewidth=style.lw_ligature, alpha=0.75)
                if ligr:
                    plut.stroke_poly(offset(sd.segment_to_poly(ligr)), clr, closed=False, linewidth=style.lw_ligature, alpha=0.75)
                for seg in adj['intermediate']:
                    plut.stroke_poly(offset(sd.segment_to_poly(seg)), clr, closed=False, linewidth=style.lw_ligature, alpha=0.75)
                #ligp = output['prot']['lig']
                #for seg in adj['segs'][1:-1]:
                #    plut.stroke_poly(sd.segment_to_poly(seg),
                #                    style.color_ligature, closed=False, linewidth=style.lw_ligature) #, linestyle=':')

        for a,b in jun.data['splits']:
            draw_split(Sd, a, b)
        for c in jun.C:
            draw_concavity(Sd, c)

    def draw_pre(self, kind, Sd, output, key, index=0):
        output = output['junctions'][key][kind]
        disks = Sd.MA.graph['disks']
        jun = output['jun']

        Sd.draw_shape_and_skeleton(draw_features=False)

        #pdb.set_trace()
        if 'adjustments' in output:
            for adj in output['adjustments']:
                ligl = adj['ligl']
                ligr = adj['ligr']
                nonligl = adj['nonligl']
                nonligr = adj['nonligr']
                if ligl:
                    plut.stroke_poly(sd.segment_to_poly(ligl), style.color_ligature, closed=False, linewidth=style.lw_ligature)
                if ligr:
                    plut.stroke_poly(sd.segment_to_poly(ligr), style.color_ligature, closed=False, linewidth=style.lw_ligature)
                #ligp = output['prot']['lig']
                for seg in adj['segs'][1:-1]:
                    plut.stroke_poly(sd.segment_to_poly(seg),
                                    style.color_ligature, closed=False, linewidth=style.lw_ligature) #, linestyle=':')

        C = list(jun.C)
        if len(C)==2:
            draw_split(Sd, *jun.C)
        for c in jun.C:
            draw_concavity(Sd, c)

    def draw(self, kind, Sd, output, key, index=0):
        output = output['junctions'][key][kind]
        disks = Sd.MA.graph['disks']

        Sd.draw_shape_and_skeleton(draw_features=False)

        if 'adjustments' in output:
            for adj in output['adjustments']:
                ligl = adj['ligl']
                ligr = adj['ligr']
                nonligl = adj['nonligl']
                nonligr = adj['nonligr']
                pl, tl = adj['hpl']
                pr, tr = adj['hpr']
                Pgap, Rgap = adj['Pgap'], adj['Rgap']
                if ligl:
                    #plut.stroke_poly(sd.segment_to_poly(ligl), style.color_ligature, closed=False, linewidth=style.lw_ligature)
                    draw_tangent(pl, tl, plut.colors.cyan)
                if ligr:
                    draw_tangent(pr, tr, plut.colors.cyan)
                draw_disks(Pgap, Rgap)


    def draw_paths(self, kind,  Sd, output, key, index=0):
        output = output['junctions'][key][kind]
        Sd.draw_shape_and_skeleton(draw_features=False)
        Sd.paths.draw_paths(alpha=0.5)

#%%
from strokestyles.cocircularity import ernst_association
from matplotlib.colors import Normalize
import matplotlib.cm as cm

def grid_at_points(p1, p2, subd=21, expandx=0, expandy=0., both_sides=False):
    d = p2 - p1
    l = geom.distance(p2, p1)
    u = np.array([np.sign(d[0]),0])
    #geom.normalize(d) #geom.normalize(d)
    v = geom.perp(u)

    P = []
    T = []
    for y in np.linspace(-0.5-expandy, 0.5 + expandy, subd):
        a, b = 0, 1.5
        if both_sides:
            a, b =  -1.5, 1.5
        for x in np.linspace(a, b, subd):
            p = p1 + u*x*l + v*y*l
            t = geom.normalize(p - p1)
            P.append(p)
            T.append(t)

    return (p1, geom.normalize(p2 - p1)), np.array(P), np.array(T)

def plot_cocircularity(pi, pj, sigma_psi=geom.radians(25), angle_limit=45,
                     sigma_b=0.45, scale=50, show_bar=False, orient=False, radius=None,
                     flip_first=True):
    expandx = 0.
    (p1, t1), P, T = grid_at_points(pi[0], pj[0], both_sides=False)
    sigma_d = geom.distance(pi[0], pj[0])
    if radius is not None:
        sigma_d = radius

    #if not orient:
    #    sigma_d *= 1.5
    #else:
    #    sigma_d *= 0.8
    #if orient:
    #    sigma_d *= 0.35

    #plt.quiver(P, T)
    Tw = []
    W = []
    sigma_mul = 2
    for p, t in zip(P, T):
        if not orient:
            t = pj[1]
            #t = geom.rotate_vector(t,-0.3)
        w = ernst_association(pi[0], pi[1], #geom.vec(-1,0), #pi[1],
                             p,
                              t, #geom.vec(1, 0), #t,
                             sigma_d*sigma_mul,
                             sigma_b=sigma_b,
                              flip_first=flip_first)
        if np.isnan(w):
            w = 0
        #if w < 0.1:
        #    w = 0
        W.append(w)
        Tw.append(t*w) #*scale)
#
#        if w > 0.03:
#            plut.draw_line(p, p +  t*scale*w, 'k', alpha=1)
        #plut.fill_circle(p2, 13, 'r')



    W = np.array(W)
    #W = W/np.max(W)
    Tw = np.array(Tw)
    norm = Normalize()
    norm.autoscale(W)
    #norm = lambda x: x
    colormap = cm.jet
    #scale = 700
    #if orient:
    #    scale = 300
    quiv = plt.quiver(P[:,0], P[:,1], Tw[:,0], -Tw[:,1], color=colormap(norm(W)), scale=1/scale, minshaft=1, width=0.003, headwidth=0)

    p, t = pj
    #t = geom.rotate_vector(t,-0.3)
    w2 = ernst_association(*pi, #pi[0], p1[1], #geom.vec(-1,0), #pi[1],
                           *pj, #p, geom.vec(1,0), #t,
                             sigma_d*sigma_mul,
                             sigma_b=sigma_b,
                             flip_first=flip_first)

    #pdb.set_trace()

    #if not orient:
    #    print('w2: %.3f'%(w2))
    #    draw_tangent(*pj, colormap(norm(w2))) #, 20*scale) #, 200, scale=5)

    if show_bar:
        m = cm.ScalarMappable(cmap=colormap)
        m.set_array(W)
        plt.colorbar(m, shrink=1, extend='both')

    return w2
    #pdb.set_trace()
    #CB = plt.colorbar(quiv, shrink=0.6, extend='both')
