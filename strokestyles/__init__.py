from importlib import reload

from . import feature_skeleton
from . import stroke_decomposition
from . import common as common

from .api import (extract_strokes,
                  compute_areas,
                  create_glyph,
                  draw_segmentation)

import strokestyles.config as config
cfg = config.cfg
