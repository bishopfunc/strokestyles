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

from common import paper_figure_path

reload(config)
_r(casa); _r(fs); _r(sd); _r(dp)

data_path = lambda f: os.path.join(os.path.expanduser("~/Dropbox/fontdata/"), f)
font_db = ttf.FontDatabase(data_path('fonts'))
Sd = sd.create_stroke_decomposition((font_db, 'Old London', 'X'), label_junctions=False)

Sds = copy.deepcopy(Sd)
alpha = 0.6
plut.figure_points(237, 100)
plt.subplot(1,3,1)
plut.boldtitle('(a)')
Sd.draw_shape_and_skeleton(draw_features=False)
dp.draw_initial_segments(Sd, alpha)
plut.setup()

Sds.label_junctions()
plt.subplot(1,3,2)
plut.boldtitle('(b)')
Sds.draw_shape_and_skeleton(draw_features=False)
dp.draw_final_segments(Sds, alpha)
plut.setup()

plt.subplot(1,3,3)
plut.boldtitle('(c)')
Sds.draw_shape_and_skeleton(draw_features=False)
Sds.paths.draw_paths(alpha=0.8)
plut.setup()

plt.tight_layout()
plut.save_tight(paper_figure_path('stroke_model.pdf'))
plt.show()

