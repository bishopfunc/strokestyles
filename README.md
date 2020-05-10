# Strokestyles
Font segmentation code (Python)

## Dependencies
This project depends on the  [autograff](https://github.com/colormotor/autograff) Python module and on the Python bindings of the [cutograff](https://github.com/colormotor/cautograff) library.

The current setup does not expect these libraries to be installed system wide, but relies on paths being set in runtime through a `module_paths.py` file contained in the same directory as the script being executed.  

The default configuration for the `module_paths.py` file expects the following hierarchy with respect to the strokestyles project directory:
```
|── python/
|── └── projects/
|── |── └── strokestyles/
|── |── |── └── ...
|── |── modules/
|── |── └── autograff/
|── |── |── └── ...
|── cautograff/
|── └── ...
```
The paths are defined relative to the `strokestyles/` directory, and can be changed if a different directory setup is preferred.

## Installation
First follow the dependecy-installation and binding-compilation instructions for [cutograff](https://github.com/colormotor/cautograff). Then clone/download 
[autograff](https://github.com/colormotor/autograff). 

Then install the remaining dependencies. Assuming the [anaconda](https://anaconda.org) or [miniconda](https://docs.conda.io/en/latest/miniconda.html) package managers (suggested), these can be installed with:
```
conda install -c conda-forge scipy
conda install -c conda-forge matplotlib
pip install svgpathtools
conda install -c conda-forge networkx
conda install -c conda-forge fonttools
conda install -c conda-forge pyclipper
```
Optionally (for upcoming additions):
```
conda install -c conda-forge scikit-learn 
```
## Running
The segmentation scripts are located in the `/scripts` directory. There are three main scripts:

- `label_junctions.py`: Performs junction labelling and segmentation
- `parse_junctions.py`: Extracts strokes from the output of junction labelling
- `strokify.py`: Runs both scripts one after the other.
The default paramters are common to all scripts and are defined in the [global_args.py](https://github.com/colormotor/strokestyles/scripts/global_args.py) file. 

The suggested method to run the scripts is using an input JSON file, e.g.:
```
python strokify.py -i fonts.json
```
Will use the entries defined in `fonts.json` to determine the input and output directories, the input data type (SVG or TTF) and other paramters. See the provided files [fonts.json](https://github.com/colormotor/strokestyles/scripts/fonts.json) and [fonts_debug.json](https://github.com/colormotor/strokestyles/scripts/fonts_debug.json) for reference. The `fonts.json` file will process all fonts provided in the `data/fonts-default` directory.

By default, the scripts output will be generated in the `output/default` directory.

The main paramters are:

- `input_path` (string): Determines a directory where either TTF or SVG files are located
- `params` (dict): Contains additional parameters, these are either defined in [scripts/global_args.py](https://github.com/colormotor/strokestyles/scripts/global_args.py) or for segmentation paramters in [strokestyles/config.py](https://github.com/colormotor/strokestyles/strokestyles/config.py). E.g:
  - `type` (string, default `"ttf"`): Defines the type of the input, either `"ttf"` or `"svg"`.
- `items` (array, default `[]`): optionally contains a list of inputs to process. For TTF files, this is the actual font name, which may differ from the filename. For SVG files, the name corresponds is the filename without the extension. For fonts, it is possible to define an input with a subset of characters by using an array notation like `["Arial Bold", "ABC"]`.
- `chars' (string, default `""`): If non empty, it forces only a subset of characters to be processed
- `chars_map`: Can be used to map a font name to a given character set. Any font name cotaining a key string, will be mapped to the character set.


An example setup could be:
```
{
"input_path": "./../data/fonts",
"params":{
    "output":"~/data/segmentation_data",
    "type":"ttf",
    "save_figures":false,
    "crossing_association":0.15
},
"items":["Georgia", "Arial Bold"
], 
"chars":  "K"
}
```
This will process the fonts located in `./../data/fonts`, and output to the the non-default directory `~/data/segmentation_data`. In addition this configuration will not produce any output figure, but will plot them (which can be useful in an interactive/debug setup) and will use a good continuation threhold for crossings of $0.15$.


## `strokestyles` module file structure
The module heavily depends on the [autograff](https://github.com/colormotor/autograff) for alot of its functionality (geometry processing, utilities), including the computation of medial axes and Curvilinear Shape Features (CSFs, see [here](https://github.com/colormotor/autograff/tree/master/symmetry)).

### outline_analysis.py
Contains functions for interior/exterior medial axis generation/processing and CSF analysis.
Medial axes are stored as networkx graphs, with additional properties contained in the graphs dictionary.
As an example for a medial axis `MA` the corresponding disks are stored as `MA.graph['disks']`.

### feature_skeleton.py
Contains the `FeatureSkeleton` object, which abstracts most of the steps described in section 4 of the paper. That is extended medial axes, access to CSFs and corresponding features, and mappings between CSFs and medial axis forks. Note that in the code the "extended" medial axis is considered as a default, and is assigned to a variable simply named `MA`.

### stroke_decomposition.py
Contains the core of the segmetation procedure, which is done through the `StrokeDecomposition` object. It takes a `FeatureSkeleton` as an input identifies junctions and constructs stroke scaffolds. Stroke scaffolds are constructed and stored as a `BranchGrouper` object.

### junction_parsing.py
Contains a `JunctionParsing` objects that constructs useful stroke representations from a `StrokeDecomposition` object, and allows to export them for use in stylization applications.

### cocircularity.py
Contains code for association field (good continuation) computations.

### draw.py
Contains some common plotting utilities. 

### config.py
Groups all paramters for used for segmentation.

### common.py
Contains plotting and data processing utilities.


