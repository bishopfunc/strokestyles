shape_size = 150
vma_thresh = 1
smoothing = 0.5
crossing_association = 0.15
max_radius_height_ratio = 2.
feature_saliency_thresh = 5e-3 

# STROKE DECOMPOSITION
morpho_ball_threshold = 0.2 #0.4 #0.1 # <- branch saliency histogram 'ball' term, under which a junction must be morphological
branch_saliency_thresh = 0.5
branch_saliency_lambda = 0.5 #8
nested_branch_saliency = False
T_junction_thresh = 0.2
blunt_tip_thresh = 0.5
colors = ['#ED1E79', '#66CCFF', '#FF9900', '#009600', '#F86AFF']

def color(i):
    return colors[i%len(colors)]
