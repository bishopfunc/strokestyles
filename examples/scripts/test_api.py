#%%
from importlib import reload
import strokestyles
reload(strokestyles)
import autograff.plut as plut
import autograff.geom as geom
import autograff.geom.clipper_wrap as clip
import numpy as np
import csfs.casa as casa
import pdb
reload(clip)

# Generate a random shape
shape = []
for i in range(3):
    #P = geom.bezier.bezier(np.random.uniform(-1,1,(2,4)), np.linspace(0,1,100))*100
    P = np.random.uniform(-1, 1,(2,3))*100
    if np.random.uniform() < 0.5:
        end_type = 'open_round'
    else:
        end_type = 'open_square'
    S = clip.offset(P, np.random.uniform(5, 10), end_type=end_type)
    shape += S
shape = clip.multi_union(shape)
plut.figure(3,3)
plut.stroke_shape(shape)
plut.show()

#%%
import strokestyles.stroke_decomposition as sd
reload(sd)

Sd = strokestyles.extract_strokes(shape, 150, stop_at_junctions=True)
plut.figure(3,3)
plut.stroke_shape(shape)
strokestyles.draw_segmentation(Sd, smooth=0)
#casa.draw_skeleton(Sd.MA)
plut.show()
