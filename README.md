# Strokestyles
Font segmentation code (Python). Details on the methods can be found in the draft version of the [strokestyles paper](https://github.com/colormotor/strokestyles/docs/graffitype-siggraph-main.pdf) (in preparation).

## Dependencies
This project depends on the  [autograff](https://github.com/colormotor/autograff) Python module, on the Python bindings of the [cutograff](https://github.com/colormotor/cautograff) library and on a number of external Python packages.

The current setup does not expect the local dependencies to be installed system wide, but relies on paths being set in runtime through a [module_paths.py](https://github.com/colormotor/strokestyles/scripts/module_paths.py) file contained in the same directory as a script being executed.  

The default configuration for the [module_paths.py](https://github.com/colormotor/strokestyles/scripts/module_paths.py) file (the same holds for the interactive application [strokestyles_testbed](https://github.com/colormotor/strokestyles_testbed)), assumes the following directory hierarchy:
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
|── apps/
|── └── strokestyles_testbed/
|── |── └── ...
```
The leafs of the tree are **this repository**, [autograff](https://github.com/colormotor/autograff), [cutograff](https://github.com/colormotor/cautograff), [strokestyles_testbed](https://github.com/colormotor/strokestyles_testbed)  respectively.
The paths in `module_paths.py` are defined relative to the `strokestyles/scripts` directory, and can be modified if a different directory setup is preferred.

## Installation

1. First follow the dependecy-installation and binding-compilation instructions for [cutograff](https://github.com/colormotor/cautograff)
2. Clone/download [autograff](https://github.com/colormotor/autograff).
3.  Then install remaining Python dependencies.
  
#### External Python dependencies
Assuming the [anaconda](https://anaconda.org) or [miniconda](https://docs.conda.io/en/latest/miniconda.html) package managers (suggested), these can be installed with:
```
conda install -c conda-forge scipy
conda install -c conda-forge matplotlib
pip install svgpathtools
conda install -c conda-forge networkx
conda install -c conda-forge fonttools
conda install -c conda-forge pyclipper
conda install -c conda-forge pillow
```
Optionally (not necessariy in the current configuration):
```
conda install -c conda-forge scikit-learn 
```

## Running
The segmentation scripts are located-in and should-from the `/scripts` directory. There are three main scripts:

- `label_junctions.py`: Performs junction labelling and segmentation
- `parse_junctions.py`: Extracts strokes from the output of junction labelling
- `strokify.py`: Runs both scripts one after the other.

The file [global_args.py](https://github.com/colormotor/strokestyles/scripts/global_args.py) defines paramters that are common to all scrips (e.g. input/output directories for segmentation data). 

#### With JSON configuration
The suggested method to run the scripts is using a JSON configuration file as an input, e.g.:
```
python strokify.py -i fonts.json
```
Where the entries defined in the configuration file determine the input and output directories, the input data type (SVG or TTF) and other optional paramters if desired. See the provided files [fonts.json](https://github.com/colormotor/strokestyles/scripts/fonts.json) and [fonts_debug.json](https://github.com/colormotor/strokestyles/scripts/fonts_debug.json) for reference. The `fonts.json` file will process all fonts provided in the `./data/fonts-default` directory. By default, the scripts generate their output in the `./output/default` directory, which is created if it does not exist.

The main paramters in a JSON configuration  are:

- `input_path` (string): <br>
Determines a directory where either TTF or SVG files are located (relative to the script)
- `params` (dict): <br>
Contains additional parameters, e.g:
  - `type` (string, default `"ttf"`): Defines the type of the input, either `"ttf"` or `"svg"`.
  - `output` (string, optional): Defines the directory where output files and image are generated (relative to script)
  - Other optional script paramters are defined in [scripts/global_args.py](https://github.com/colormotor/strokestyles/scripts/global_args.py) 
  - Optional segmentation-specific paramters are defined in [strokestyles/config.py](https://github.com/colormotor/strokestyles/strokestyles/config.py). 
  
- `items` (array, default `[]`): <br>
optionally contains a list of inputs to process. For TTF files, this is the actual font name, which may differ from the filename. For SVG files, the name corresponds is the filename without the extension. For fonts, it is possible to define an input with a subset of characters by using an array notation like `["Arial Bold", "ABC"]`.
- `chars` (string, default `""`): <br>
If non empty, it forces the segmentation to process only characters in the string.
- `chars_map`: <br>
Can be used to map a font name to a given character set. E.g. adding an entry `"Arial":"XYZ"` will result in only the characters `XYZ` being processed for any font with a name containing the string `Arial`.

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

#### Without JSON configuration
A script can be run also without a JSON configuration, by specifying a directory and other paramters as command-line arguments. E.g. 
```
python label_junctions.py -i ../data/svgs -o ~/labelling --type="svg"
```
Will run the junction labelling script on SVG files contained in the  `../data/svgs` directory and output results to ` ~/labelling`.

#### Running interactively
The scripts can also be run interactively in a IPython/Jupyter session, for example in an IDE such as [Spyder](https://www.spyder-ide.org) or [VSCode](https://code.visualstudio.com) with the appropriate Jupyter extensions. This can be convient for test and debug purposes. The scripts contain "code blocks" (delimited with the standard `#%%` comments) which can be executed in an interactive session. When running a script interactively, make sure that the current interpreter path is set to the script directory. 

#### Running the makemeahanzi dataset test
To run the test first download the [makemeahanzi dataset](https://github.com/skishore/makemeahanzi) and modify the [scripts/hanzi.json](https://github.com/colormotor/strokestyles/scripts/hanzi.json) so the `input_path` entry points to the `svg` directory in the dataset. Then 
run the segmentation and stroke extraction with
```
python strokify.py -i hanzi.json
``` 
This will take a while. To perform the comparisons with then 
```
python hanzi_comparision.py -i hanzi.json
``` 
Note that the [scripts/hanzi.json](https://github.com/colormotor/strokestyles/scripts/hanzi.json) configuration can be used as a reference on how to set additional segmentation-specific paramters.

## Strokestyles module file structure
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


