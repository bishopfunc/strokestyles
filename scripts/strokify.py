#%%
from importlib import reload
import module_paths
import strokestyles.config as config
import label_junctions
import parse_junctions
import global_args

reload(label_junctions)
reload(parse_junctions)
reload(global_args)

if __name__ == '__main__':
    global_args.parse()
    label_junctions.run()
    parse_junctions.run()    


# %%
