#%%
import strokestyles
import global_args
import autograff.utils as utils
import autograff.plut as plut

global_args.parse('test_R.json')
Sd = strokestyles.extract_strokes(strokestyles.cfg.input, stop_at_junctions=False)
plut.figure(3,3)
plut.stroke_shape(Sd.shape)
strokestyles.draw_segmentation(Sd, smooth=0)
plut.show()

if '.json' in strokestyles.cfg.output:
    outpath = strokestyles.cfg.output
else:
    outpath = utils.filename_without_ext(strokestyles.cfg.input) + '_segmented.json'

areas = strokestyles.compute_areas(Sd)
glyph  = strokestyles.create_glyph(Sd, areas)
utils.save_json(glyph, outpath)
