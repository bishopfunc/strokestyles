def add_mod_path(modpath):
    import os, sys
    modpath = os.path.abspath(modpath)
    if not modpath in sys.path:
        print('Adding ' + modpath)
        sys.path.append(modpath)
    
add_mod_path('./../../../modules/')
add_mod_path('./../../../../cautograff/py/modules')
add_mod_path('./../')
add_mod_path('./../deps')