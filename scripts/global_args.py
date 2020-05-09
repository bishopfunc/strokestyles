''' Global command-line arguments shared by scripts'''

import sys, argparse
import module_paths
import strokestyles.config as config

cfg = config.cfg

args = argparse.ArgumentParser(description='''Strokestyles scripts command line arguments''')
# hanzi_test_params_refined
args.add_argument('-i', '--input', type=str, default='./fonts_debug.json', 
                 help='''Determines the input directory for ttf or svg parsing, 
                 if a json file is specified instead the directory will be parsed from the json file using the `input path` entry (this works only with fonts)''')
args.add_argument('-o', '--output', type=str, default='../output/default', 
                 help='''Determines the output directory for generted stroke database and images, 
                 this will create a 'data' and 'images' directory at the specified location''')
args.add_argument('--shape_size', type=float, default=cfg.shape_size, #200., 
                  help='''Default glyph size (for sampling)''')
args.add_argument('--type', type=str, default='ttf', 
                 help='''Input type''')
args.add_argument('--flip_y', type=bool, default=False,
                  help='''Flips y axis''')

args.add_argument('--vma_thresh', type=float, default=cfg.vma_thresh, 
                  help='''Voronoi medial axis regularization threshold''')
args.add_argument('--smoothing', type=float, default=cfg.smoothing, 
                  help='''Gaussian smoothing kernel standard deviation''')
args.add_argument('--crossing_association', type=float, default=cfg.crossing_association, 
                  help='''Minimum association value to detect a crossing''')
args.add_argument('--max_radius_height_ratio', type=float, default=cfg.max_radius_height_ratio, 
                  help='''Maximum feature radius as a ratio of bounding box height''')
args.add_argument('--feature_saliency_thresh', type=float, default=cfg.feature_saliency_thresh, 
                  help='''Minimum CSF saliency''')

args.add_argument('--num_sym_passes', type=int, default=2, 
                  help='''Number  of nested CSF passes''')

args.add_argument('--save_figures', type=bool, default=True, 
                  help='''If true saves figures''')
args.add_argument('--save_data', type=bool, default=True, 
                  help='''If true saves data''')
args.add_argument('--start_from', type=str, default='', 
                 help='''Start from a given font''')
args.add_argument('--max_count', type=int, default='1000000', 
                 help='''Maximum number of items''')
args.add_argument('--only_last', type=bool, default=False, 
                 help='''Only parse last item''')

# Needed to fool VSCODE during interactive sessions
args.add_argument("-f", "--fff", help="a dummy argument to fool ipython", default="1")
##########

def parse():
    print("Parsing arguments")
    args_cfg = args.parse_args()
    config.setup_cfg(args_cfg)
    config.cfg.loaded = True
    
    # If running from terminal always save figures
    if sys.stdin.isatty():
        print("Running from terminal, saving figures to:")
        print(config.cfg.output)
        config.cfg.save_figures = True


# %%
