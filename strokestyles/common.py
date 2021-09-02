import numpy as np
import time
import matplotlib.pyplot as plt
import autograff.geom as geom
import autograff.utils as utils
import autograff.plut as plut
import autograff.ttf as ttf
import autograff.geom.clipper_wrap as clip
from autograff.debug_utils import brk

import os, sys
import pdb


from PIL import Image, ImageDraw, ImageFont
import cv2

from collections import defaultdict



colors = lambda: None
colors.blunt = geom.vec(0., 247., 30.)/255
colors.elbow = geom.vec(255., 0., 0.)/255

class perf_timer:
    def __init__(self, name=''):
        if name:
            print("Timing: " + name)
        self.name = name

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, type, value, traceback):
        self.elapsed = (time.perf_counter() - self.t)*1000
        if self.name:
            print('%s: elapsed time %.3f'%(self.name, self.elapsed))


class GridPlot:
    def __init__(self, iterator, callback, figsize=(2.3,2.3), max_cols=5, single_figure=False, padding=0):
        self.iterator = iterator
        self.callback = callback
        self.timing = {}
        self.ax = None
        self.cur_name = ''
        self.S = []
        self.figs = {}
        self.figsize = figsize
        self.max_cols = max_cols
        self.glyph_data = {}
        self.single_figure = single_figure
        self.padding = padding
    def get_stats(self):
        stats = {key: np.mean(vals) for key, vals in self.timing.items()}
        for key, t in stats.items():
            print(key + ' average time:' + str(t/1000.))
        return stats

    def new_figure(self, name, key):
        self.figs[key] = plut.MultiFigure()
        self.figs[key].begin(max_cols=self.max_cols, title=name + ' ' + key, size=self.figsize, id=key)

    def begin_draw(self, key):
        if not key in self.figs:
            self.new_figure(self.cur_name, key)
        self.ax = self.figs[key].add_subplot()

    def end_draw(self):
        if self.glyph_data:
            #gbox = geom.make_rect(0, 0, self.glyph_data['height'], self.glyph_data['height'])
            sbox = geom.bounding_box(self.S, 30)
            cenp = geom.rect_center(sbox)
            w = max(geom.rect_w(sbox), self.glyph_data['height'])
            h = max(geom.rect_h(sbox), self.glyph_data['height'])
            box = geom.make_centered_rect(cenp, [w,h])
            
        else:
            box = geom.bounding_box(self.S, 30)
        plut.setup(axis=False, ax=self.ax, axis_limits=box) #geom.bounding_box(self.S, 30), ax=self.ax)
        self.ax = None

    def add_timing(self, id, t):
        if not id in self.timing:
            self.timing[id] = []
        self.timing[id].append(t)

    def run(self, save_path='', start_from="", max_count=200):
        k = 0
        cur_name = ''
        count = 0

        plt.clf()

        for S, name, char, glyph_data in self.iterator: 
            self.cur_name = name
            self.S = S

            if name=='Origins':
                print('skipping %s: %s'%(name, char))
                continue
            if start_from:
                if name != start_from:
                    continue
                else:
                    start_from = ''
                    
            if 'type' in glyph_data:
                kind = glyph_data['type']
                self.glyph_data = glyph_data
            else:
                kind = 'unknown'
                self.glyph_data = {}
                
            def new_fig_cond():
                if kind == 'ttf' and not self.single_figure:
                    return name != cur_name
                else:
                    return k > 25 or cur_name == ''

            bail = False 
            k += 1
        
            if new_fig_cond(): 
                for key, mfig in list(self.figs.items()):
                    if cur_name:
                        if kind != 'ttf' and count >= max_count:
                            bail = True
                            break
                        else:
                            if save_path:
                                mfig.end(os.path.join(save_path, cur_name + '_' + key + '.pdf'), show=False, padding=self.padding) #plut.is_interactive())
                                plt.clf()
                            else:
                                mfig.end(padding=self.padding)

                for key, mfig in list(self.figs.items()):
                    if not bail:
                        self.figs[key] = plut.MultiFigure()
                        self.figs[key].begin(max_cols=self.max_cols, title=name + ' ' + key , size=self.figsize, id=key)
                #endfor
                        
                k = 1
                
                if count:
                    print('Finished ' + cur_name + ' group %d'%(count))
                    self.get_stats()
                
                if cur_name:
                    print(cur_name)
                
                cur_name = name        
            #endif
            if bail:
                break
            
            count += 1
            print('%d Computing %s: %s'%(count, name, char))
            if not S:
                print('--- No shape')
                continue
            
            self.callback(self, S, name, char, glyph_data)
        #endfor (iterate)
        
        for key, mfig in self.figs.items():
            if save_path:
                mfig.end(os.path.join(save_path, name + '_' + key + '.pdf'), show=False, padding=self.padding)
                plt.clf()
            else:
                mfig.end(show=False, padding=self.padding)

        if not save_path: #plut.is_interactive(): # Linux does not behave well with showing many figures from cmd line
            plt.show()

        return self.get_stats()
    #endf
#endcls


def load_glyph(db, font_index, char, size=150, resample=True):
    try:   
        S = db.get_shape(font_index, char)
        glyph_h = db.get_font_height(font_index)
        #pdb.set_trace()
        # BIG HACK! need to sort out winding functions
        # and add winding flag to path-symmmetry funcs
        S = clip.union(S, S)

        if not resample:
            return S

        #S = [P[:,::-1] for P in S]
        #brk()
        
        #pdb.set_trace()
        S, ratio = geom.rescale_and_sample_vertical(S, closed=True, height=glyph_h, dest_height=size, get_ratio=True)
        S = geom.fix_shape_winding(S, True)
        S = [P/ratio for P in S]

        glyph_data = {'height': glyph_h, 
                      'width': db.char_width(font_index, char), 
                      'ratio': ratio, 
                      'target_size': size,
                      'type': 'ttf',
                      'id': font_index,
                      'char': char}


    except (KeyError, IOError) as err:
        print('Failed loading font: ' + font_index)
        raise ValueError
    return S, glyph_data

# def load_glyph_(db, font_index, char, size=150):
#     try:   
#         S = db.get_shape_sampled(font_index, char, size)
#         glyph_h = db.get_font_height(font_index)
#         ratio = size/glyph_h
#         #pdb.set_trace()
#         # BIG HACK! need to sort out winding functions
#         # and add winding flag to path-symmmetry funcs
#         #S = clip.union(S, S)
#         #S = [P[:,::-1] for P in S]
#         pdb.set_trace()
#         S = geom.fix_shape_winding(S)
#         #pdb.set_trace()
#         #S, ratio = geom.rescale_and_sample_vertical(S, closed=True, height=glyph_h, dest_height=size, get_ratio=True)
#         #S = [P/ratio for P in S]

#         glyph_data = {'height': glyph_h, 'width': db.char_width(font_index, char), 'ratio': ratio, 'target_size': size}


#     except (KeyError, IOError) as err:
#         print('Failed loading font: ' + font_index)
#         raise ValueError
#     return S, glyph_data
# #endf

########################################################      
# Shape rasterization utils
def shape_to_outline(S):
    s = ImageDraw.Outline()
    for P in S:
        P = P.T
        if not P.shape[0]:
            continue
        s.move(*P[0])
        for p in P[1:]:
            s.line(*p)
        s.close()
    return s
#end

def raster_shape(shape, raster_size, tm):
    im = Image.new('L', (raster_size, raster_size), (0))

    shape = [geom.affine_mul(tm, P) for P in shape]
    draw = ImageDraw.Draw(im)
    draw.shape(shape_to_outline(shape), 255) 
    im = np.array(im)
    return im
#end

def rasterize_shape(shape, raster_size, src_rect=None, get_im_and_mat=True, im_mat=None, padding=3, outline_shape=[]):
    ''' Generates raster samples for the foreground a shape'''
    # Build character image        
    im = Image.new('L', (raster_size, raster_size), (0))

    if im_mat is None:
        dst_rect = geom.make_rect(0, 0, raster_size, raster_size)
        if src_rect is None:
            #pdb.set_trace()
            src_rect = geom.bounding_box(shape)
        im_mat = geom.rect_in_rect_transform(src_rect, dst_rect, padding=padding)
    #endif

    shape = [geom.affine_mul(im_mat, P) for P in shape]
    
    draw = ImageDraw.Draw(im)
    
    draw.shape(shape_to_outline(shape), 255) 
    if outline_shape:
        outline_shape = [geom.affine_mul(im_mat, P) for P in outline_shape]
        for P in outline_shape:
            draw.polygon([tuple(p) for p in P.T], None, 255)
        #draw.shape(shape_to_outline(outline_shape), None, 255)
        
    im = np.array(im)
    #dsds
    if get_im_and_mat:
        return im, im_mat

    return im
#end

class ShapeRasterizer:
    def __init__(self, rect, raster_size=512, format='L', clearcolor=(0)):
        self.src_rect = rect
        self.dst_rect = geom.make_rect(0, 0, raster_size, raster_size)
        self.raster_size = raster_size
        self.mat = geom.rect_in_rect_transform(self.src_rect, self.dst_rect)
        self.format = format
        self.clearcolor = clearcolor
        self.clear()

    def clear(self):
        self.im = Image.new(self.format, (self.raster_size, self.raster_size), self.clearcolor)
        self.draw = ImageDraw.Draw(self.im)

    def fill(self, shape, clr=255):
        if type(shape) != list:
            shape = [shape]
        shape = geom.affine_mul(self.mat, shape)
        self.draw.shape(shape_to_outline(shape), clr)

    def rasterize(self, shape, clr=255):
        self.clear()
        self.fill(shape, clr)
        return np.array(self.im)

def to_bmp(im):
    return (im > 0).astype(float)

def sample_shape(shape, raster_size, draw_samples=False, src_rect=None, get_im_and_mat=True, im_mat=None, padding=3):
    ''' Generates raster samples for the foreground a shape'''
    # Build character image        
    im = Image.new('L', (raster_size, raster_size), (0))

    if im_mat is None:
        dst_rect = geom.make_rect(0, 0, raster_size, raster_size)
        if src_rect is None:
            #pdb.set_trace()
            src_rect = geom.bounding_box(shape)
        im_mat = geom.rect_in_rect_transform(src_rect, dst_rect, padding=padding)
    #endif

    shape = [geom.affine_mul(im_mat, P) for P in shape]
    
    draw = ImageDraw.Draw(im)
    draw.shape(shape_to_outline(shape), 255) 
    im = np.array(im)
    #pdb.set_trace()
    #ernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(16,16))    
    #im = cv2.morphologyEx(im, cv2.MORPH_OPEN, kernel)
    
    im = im.T
    
    X = np.vstack(np.where(im > 0))
    #X[1,:] = raster_size - X[1,:]
    X = geom.affine_mul(np.linalg.inv(im_mat), X).T
    
    if draw_samples:
        plt.plot(X[:,0], X[:,1], 'ko', markersize=0.9, alpha=0.1)
    
    if get_im_and_mat:
        return X, im.T, im_mat

    return X
#end

#def shape_shape_intersections(A, B, closed=False):
    
def load_svg(path, size, flip_y=True, union=True):
    import autograff.svg as svg
    #reload(svg)
    S = svg.load_svg(path)
    Sorig = S
    
    if union:
        # Sorig = []
        # for P in S:
        #     Po = clip.offset(P, 3)
        #     Sorig += Po
        #S = Sorig
        S = clip.offset(S, 5, 'round')
        S = clip.union(S, S)
        S = clip.offset(S, -5, 'round')
        
        #S = clip.offset(S, -5)
        #S = clip.offset(S, -0.5)
    else:
        Sorig = S
        
    S, ratio = geom.rescale_and_sample_vertical(S, closed=True, height=0, dest_height=size, get_ratio=True)
    if flip_y:
        for i, P in enumerate(S):
            S[i][1,:] = -P[1,:]
    #brk()
    S = geom.fix_shape_winding(S, True)
    S = [P/ratio for P in S]

    #S = [P[:,::-1] for P in S]
    glyph_data = {'height': size/ratio, 
                  'width': size, 
                  'ratio': ratio, 
                  'target_size': size,
                  'type': 'svg',
                  'id': utils.filename_without_ext(path),
                  'char': ' '}

    if union:
        glyph_data['original_shapes'] = Sorig
        
    return S, glyph_data

def load_json_shape(path, size, flip_y=True, union=True):
    data = utils.load_json(path)
    S = []
    for P in data['shape']:
        P = np.array(P).T
        S.append(P)
    if union:
        S = clip.offset(S, 5, 'round')
        S = clip.union(S, S)
        S = clip.offset(S, -5, 'round')
    else:
        Sorig = S

    S, ratio = geom.rescale_and_sample_vertical(S, closed=True, height=0, dest_height=size, get_ratio=True)
    if flip_y:
        for i, P in enumerate(S):
            S[i][1,:] = -P[1,:]
    S = geom.fix_shape_winding(S, True)
    S = [P/ratio for P in S]

    glyph_data = {'height': size/ratio,
                  'width': size,
                  'ratio': ratio,
                  'target_size': size,
                  'type': 'svg',
                  'id': utils.filename_without_ext(path),
                  'char': ' '}
    if union:
        glyph_data['original_shapes'] = Sorig
    return S, glyph_data


def preprocess_shape(S, size):
    import autograff.svg as svg
    S, ratio = geom.rescale_and_sample_vertical(S, closed=True, height=0, dest_height=size, get_ratio=True)
    S = geom.fix_shape_winding(S, True)
    S = [P/ratio for P in S]

    glyph_data = {'height': size/ratio, 'width': size, 'ratio': ratio, 'target_size': size}
    return S, glyph_data


def iterate_chars(font_inds, chars):
    for font_ind in font_inds:
        for char in chars:
            yield (font_ind, char)  

class FontIterator:
    ''' Iterate TTF fonts in dir'''
    def __init__(self, path, list_fonts=False):
        path = os.path.expanduser(path)
        self.db = ttf.FontDatabase(path)
        # print('Initializing font databse:')
        if list_fonts:
            self.db.list_font_names()
        self.type = 'ttf'

    def load_glyph(self, name, char, size=100):
        return load_glyph(self.db, name, char, size=size)
    
    def load_original(self, name, char):
        return load_glyph(self.db, name, char, resample=False)

    def iterate_fonts(self):
        for name in self.db.db.keys():
            yield name
            
    def iterate(self, fonts=[], chars='', char_map={}, size=100):
        if fonts and type(fonts[0])!=str:
            fonts = [f[:2] for f in fonts] # Avoid comment entries if present
            char_map = {}
            for name, chrs in fonts:
                char_map[name] = chrs
            fonts = [name for name, _ in fonts]
            chars = ''
        for name in self.db.db.keys():
            if fonts and not name in fonts:
                continue

            if True: #not chars:
                found_map = False
                chrs = chars
                if char_map:
                    for name_part, characters  in char_map.items():
                        if name_part in name:
                            chrs = characters 
                            found_map = True
                            #brk()
                            break
                if False: #not found_map:
                    if 'Hebrew Bold' in name:
                        chrs = 'אבגדהוזחטיכלמנסעפצקרשת'
                    elif 'Kaiti' in name:
                        chrs = '書法书' #法这句话后来演变成“饮水思源”这个成语' #披薩好吃' #
                    #elif ('Kazuraki' in name) or ('Std B' in name):
                        #pdb.set_trace()
                        chrs = '未来を変えろ好きな言葉のカタチを造る'
                    #else:
                    #    chrs='ABCDEFGHIJKLMNOPQRSTUVWXYZ' #'hamburgefontsABCDEFGHIJKLMNOPQRSTUVWXYZ'
            else:
                chrs = chars
                
            for char in chrs:
                try:
                    shape, glyph_data = load_glyph(self.db, name, char, size)
                    yield shape, name, char, glyph_data
                except ValueError as e:
                    print(e)
                    print('skipping ' + char)
                    continue
#endcls
              
class SvgIterator:
    ''' Iterate svg's in dir'''
    def __init__(self, path, flip_y=True):
         path = os.path.expanduser(path)
         self.paths = [f for f in utils.files_in_dir(path) if '.svg' in f]
         self.flip_y = flip_y
         self.type = 'svg'
        
    def iterate(self, size=100, paths=[], union=False):
        if paths and type(paths[0]) != str:
            paths = [p[0] for p in paths]
        for path in self.paths:
            if paths and utils.filename_without_ext(path) not in paths:
                #print(utils.filename_without_ext(path))
                continue
            shape, glyph_data = load_svg(path, size=size, flip_y=self.flip_y, union=union)
            #pdb.set_trace()
            yield shape, utils.filename_without_ext(path), ' ', glyph_data
#endcls

class JsonIterator:
    ''' Iterate svg's in dir'''
    def __init__(self, path, flip_y=True):
         path = os.path.expanduser(path)
         self.paths = [f for f in utils.files_in_dir(path) if '.json' in f]
         self.flip_y = flip_y
         self.type = 'json'

    def iterate(self, size=100, paths=[], union=False):
        if paths and type(paths[0]) != str:
            paths = [p[0] for p in paths]
        for path in self.paths:
            if paths and utils.filename_without_ext(path) not in paths:
                #print(utils.filename_without_ext(path))
                continue
            shape, glyph_data = load_json_shape(path, size=size, flip_y=self.flip_y, union=union)
            #pdb.set_trace()
            yield shape, utils.filename_without_ext(path), ' ', glyph_data
#endcls

def load_shape_structure(path, size, flip_y):
    ''' Load file from Shape Structure Dataset
        http://2dshapesstructure.github.io'''

    import json
    with open(path) as json_file:
        data = json.load(json_file)
        points = data['points']
        P = []
        for p in points:
            P.append([p['x'], p['y']])
        P = np.array(P).T
        S, ratio = geom.rescale_and_sample([P], closed=True, scale=size, get_ratio=True)
        if flip_y:
            for i, P in enumerate(S):
                S[i][1,:] = -P[1,:]
            
        S = geom.fix_shape_winding(S)

        dest_ratio = 900/size
        S = [(P*dest_ratio) for P in S]

        return S

class ShapeStructureIterator:
    def __init__(self, path, flip_y=True):
         self.paths = [f for f in utils.files_in_dir(path) if '.json' in f]
         self.flip_y = flip_y
         self.type = 'shape_structure'
         
    def iterate(self, size=100, paths=[], union=False):
        for path in self.paths:
            if paths and utils.filename_without_ext(path) not in paths:
                #print(utils.filename_without_ext(path))
                continue
            yield load_shape_structure(path, size=size, flip_y=self.flip_y), utils.filename_without_ext(path), ' ', {'height': 900, 'width': 900, 'ratio': 1., 'target_size': 900}
#endcls

class DataStore:
    def __init__(self, path=''):
        self.data = dict(X=[], y=[])
        self.clf = None
        if path:
            self.load(path)

    def add(self, x, y):
        if self.data['X'] and len(x) != len(self.data['X'][-1]):
            print('wrong input size')
            return
        self.data['X'].append(x)
        self.data['y'].append(y)

    def learn(self, model='random_forest'):
        from sklearn.datasets import load_iris
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

        if model=='none':
            self.clf = None
            return

        if not self.data['X']:
            print("Can't learn, empty dataset")
            return

        X, y = np.array(self.data['X']), np.array(self.data['y'])
        #self.clf = LogisticRegression(random_state=0).fit(X, y)
        if model=='random_forest':
            self.clf = RandomForestClassifier(max_depth=5, n_estimators=50, random_state=0)
            #self.clf = RandomForestClassifier(max_depth=5, n_estimators=10)
        elif model=='ada_boost':
            self.clf = AdaBoostClassifier()
        else:
            self.clf = AdaBoostClassifier()
        # self.clf = QuadraticDiscriminantAnalysis()
        # self.clf = DecisionTreeClassifier()
        # self.clf = GaussianProcessClassifier(1.0 * RBF(0.1))
        self.clf.fit(X, y)

    def predict(self, x):
        x = np.array(x)
        if self.clf is None:
            return -1
        yhat = self.clf.predict(x.reshape(1,-1))[0]
        return yhat

    def predict_proba(self, x):
        x = np.array(x)
        if self.clf is None:
            return []
        p = self.clf.predict_proba(x.reshape(1,-1))[0]
        return p

    def save(self, path):
        utils.save_json(self.data, path)

    def load(self, path, model='random_forest'):
        self.data = utils.load_json(path)
        self.learn(model)

class FontDataSource:
    ''' Save/Load data for a font to a folder
        uses single files for entries, otherwise loading would be very slow 
        and whole dataset takes waaay too much memory (potentially > 1gb)
    '''
    
    def __init__(self, path, prefix):
        self.prefix = prefix
        self.path = path
        utils.ensure_abspath(self.path)
        self.paths = {utils.filename_without_ext(f):f for f in utils.files_in_dir(path) if '.pkl' in f}
        
    def size(self):
        return len(self.paths)

    def make_name(self, name, char, forcelower=False):
        if char.islower() and not forcelower: # so it seems that python/osx does not overwrite case sensitive. but loads case sensitive??
            char = 'lower_'+char # why.. but why
        return self.prefix + '_' + name + '_' + char
    
    def make_path(self, name, char):
        return os.path.join(self.path, self.make_name(name, char) + '.pkl')
    
    def add_entry(self, entry, name, char=' '):
        if hasattr(entry, 'saving'):
            entry.saving()
        utils.save_pkl(entry, self.make_path(name, char))
        
    def has_entry(self, name, char=' ', forcelower=False):
        return self.make_name(name, char, forcelower) in self.paths
    
    def load_entry(self, name, char=' '):
        if self.has_entry(name, char):
            e = utils.load_pkl(self.paths[self.make_name(name, char)])
            if hasattr(e, 'loading'):
                e.loading()
            return e
        if self.has_entry(name, char.lower(), True):
            e = utils.load_pkl(self.paths[self.make_name(name, char.lower(), True)])
            if hasattr(e, 'loading'):
                e.loading()
            return e
        return {}

    def iterate_entries(self, font_subset=[], only_chars=''):
        entries = defaultdict(list)
        for filename, path in self.paths.items():
            parts = filename.split('_')
            name = '_'.join(parts[1:-1])
            char = parts[-1]
            #_, name, char = filename.split('_')
            entries[name].append(char)
        
        for name, chars in entries.items():
            chars = sorted(chars)
            if font_subset and not name in font_subset:
                continue
            for char in chars:
                if only_chars and not char in only_chars:
                    continue
                yield name, char
#endcls
                

# Hacky path planner

#Trix:
# Elitims-Truncation:
#    N fittest ind. are selected
#    Elitism -> exact copy goes into new gen
#        age constraint -> remove after M generations
#    Truncation -> top individuals have children
#    (May coverge early due to limited gene pool)
# 
# Fittness Propportionate selection
#    Select n with a prob p(i) proportionate to fittness
#        p(i) = f(i) / sum(f(j))
#    gives unfit ind. chance of selection
#

#########################################################

def flip(p=0.5):
    ''' Flip a coin with probability p'''
    return 1 if np.random.uniform() < 5 else 0
    

def vflip(n, p=0.5):
    ''' Flip a coin n times with probability p'''
    return (np.random.uniform(size=n) < p).astype(int)


def cumdiv(X):
    X = np.array(X)
    X[1:] = 1.0/X[1:]
    return np.prod(X)
    
def invsort(X):
    return -np.sort(-np.array(X))
    

def length_score(paths, X):
    ''' Gives a highest score to an ordering from longest to shortest'''
    #if not hasattr(length_score, 'min'):
    #    length_score.min = cumdiv(np.sort([chord_length(ctr) for ctr in strokes]))
    #    length_score.max = cumdiv(invsort([chord_length(ctr) for ctr in strokes]))
        
    #v = (cumdiv([chord_length(strokes[i]) for i in range(len(strokes))])-length_score.min)/(length_score.max-length_score.min)
    v = cumdiv([geom.chord_length(path) for path in paths])*1000
    return v
    

def stroke_direction_score(path, theta, ordering):
    D = np.diff(path, axis=1)
    if ordering==1:
        D = -D
    A = np.arctan2(D[1,:], D[0,:])
    a = np.sum(A) / A.shape[0]
    return geom.von_mises(a, np.pi/2, theta)
    

def direction_fitness(paths, X):
    n = X.shape[0]
    p = 0.0

    for i, order in X:
        p += stroke_direction_score(paths[i], np.pi/2, order)*0.5 # strokes to the right ( maybe left better?)
        p += stroke_direction_score(paths[i], np.pi, order) # down-strokes 
    return p / (2*n)
    
            
def closeness_fitness(paths, X, d_range):
    d_range = d_range*d_range
    p = 0.0
    n = X.shape[0]
    for i in range(n-1):
        a, order_a = X[i]
        b, order_b = X[i+1]
        sa = paths[a]
        sb = paths[b]
        pa = sa[:,-1] if order_a==0 else sa[:,0] 
        pb = sb[:,0] if order_b==0 else sb[:,-1] 
        
        d = np.dot(pa-pb, pa-pb)
        
        p += np.exp(-(d / d_range)) #dgaussian(d, 0.0, d_range)
    return p/n


def objective(paths, X):
    return (closeness_fitness(paths, X, 300.0)*0.2 + direction_fitness(paths, X)) # / 2 # + length_score(strokes, X))/3


#    return length_score(strokes, X) # closeness_fitness(strokes, X, 150.0) #direction_fitness(strokes, X)
#(direction_fitness(strokes, X) + 
def gen_population(n_paths, n):
    X = range(n_paths)
    return [ np.c_[np.random.permutation(X), vflip(n_paths)]  
                for i in range(n) ]

def fittness( paths, P ):
    return [ objective(paths, X) for X in P ]
    


def selection( P, F ):
    # sort     
    I = np.argsort(-np.array(F))
    P = [P[i] for i in I]
    F = [F[i] for i in I]
    
    mean_fit = np.mean(F)
    
    pool = []
    
    for i in range(len(F)):
        f = F[i]
        e = f / mean_fit
        n = np.floor(e)
        p = e-n
        if flip(p):
            n = n+1
        
        for j in range(int(n)):
            pool.append(i)
    
    
    return P, F, pool

def indexof(X, v):
    return np.where(X==v)[0][0]
    
            
def pmx(a,b,n):
    a = np.array(a)
    for i in range(n):
        j = indexof(a, b[i])
        a[j] = a[i]
        a[i] = b[i]
    return a
    

def crossover( mom, dad ):
    n = mom.shape[0]
    c = n//2
    # pmx for ordering    
    seq = pmx(mom[:,0], dad[:,0], c)
    order = np.array(mom[:,1])
    order[:c] = dad[:c,1]
    
    return np.c_[seq, order]
   
    
def mutate(X, p):
    X = np.array(X)
    if flip(p):
        X[:,0] = np.random.permutation(X[:,0])
    if flip(p):
        X[:,1] = vflip(X.shape[0])
    return X
    

def fliph(X):
    return np.array([c for c in reversed(X.T)]).T
    

def reproduction( P, F, pool, keep_best=1 ):
    P_new = np.array(P)
    
    for i in range(keep_best, len(P)):        
        m = np.random.choice(pool)
        d = np.random.choice(pool)

        mom = np.array(P[m])
        dad = np.array(P[d])
        
        child = crossover(mom, dad) if flip() else crossover(dad, mom)
        child = mutate(child, 0.1) #1.0-(F[m]+F[d])/2)                
        P_new[i] = np.array(child)
    
    return P_new
    


def optimize_path_orders( paths, n_iter=500 ):
    # generate 
    P = gen_population( len(paths), 30 )
    
    for i in range(n_iter):
        F = fittness(paths, P)
        P, F, pool = selection(P, F)
        utils.print_same_line( 'Score = ' + str(F[0]) )
        P = reproduction(P, F, pool)
    
    F = fittness(paths, P)
    P, F, pool = selection(P, F)        
    
    # reordered strokse
    best = P[0]
    
    # ordered strokes (nodes)
    # ordered contours (position, radii)
    res = []
    for i, rev in best:
        path = np.array(paths[i])  

        if rev:
            path = path[:,::-1]
            
        res.append(path)
        
    return res


#%%
from math import hypot

class Index(object):
    def __init__(self, points, n=100):
        self.n = n
        self.x1 = min(p[0] for p in points)
        self.x2 = max(p[0] for p in points)
        self.y1 = min(p[1] for p in points)
        self.y2 = max(p[1] for p in points)
        self.bins = defaultdict(list)
        self.size = 0
        for point in points:
            self.insert(point)

    def normalize(self, x, y):
        px = (x - self.x1) / (self.x2 - self.x1)
        py = (y - self.y1) / (self.y2 - self.y1)
        i = int(px * self.n)
        j = int(py * self.n)
        return (i, j)

    def insert(self, point):
        x, y = point[:2]
        i, j = self.normalize(x, y)
        self.bins[(i, j)].append(point)
        self.size += 1

    def remove(self, point):
        x, y = point[:2]
        i, j = self.normalize(x, y)
        self.bins[(i, j)].remove(point)
        self.size -= 1

    def nearest(self, point, key=lambda xy, p:  (hypot(xy[0] - p[0], xy[1] - p[1]), p[1], p[0])):
        x, y = point[:2]
        i, j = self.normalize(x, y)
        points = []
        r = 0
        while not points:
            points.extend(self.ring(i, j, r))
            r += 1
        points.extend(self.ring(i, j, r))
        keyfunc = lambda p: key((x,y), p)
        return min(points,
            key=keyfunc)

    def ring(self, i, j, r):
        if r == 0:
            return self.bins[(i, j)]
        result = []
        for p in range(i - r, i + r + 1):
            result.extend(self.bins[(p, j - r)])
            result.extend(self.bins[(p, j + r)])
        for q in range(j - r + 1, j + r):
            result.extend(self.bins[(i - r, q)])
            result.extend(self.bins[(i + r, q)])
        return result



def sort_paths(paths, reversable=True, column_major=True, key=lambda xy, p:  (hypot(xy[0] - p[0], xy[1] - p[1]), p[1], p[0])):
    if column_major:
        transpose = lambda path: path.T
    else:
        transpose = lambda path: path
        
    first = transpose(paths[0])
    paths.remove(first)
    result = [transpose(first)]
    points = []
    for path in paths:
        x1, y1 = path[0]
        x2, y2 = path[-1]
        points.append((x1, y1, path, False))
        if reversable:
            points.append((x2, y2, path, True))
    index = Index(points)
    while index.size > 0:
        x, y, path, reverse = index.nearest(result[-1][-1])
        x1, y1 = path[0]
        x2, y2 = path[-1]
        index.remove((x1, y1, path, False))
        if reversable:
            index.remove((x2, y2, path, True))
        if reverse:
            result.append(transpose(reversed(path)))
        else:
            result.append(transpose(path))
    return result
