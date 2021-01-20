# Strokestyles
Font segmentation code (Python). Details on the methods can be found in the draft version of the [strokestyles paper](https://github.com/colormotor/strokestyles/docs/graffitype-siggraph-main.pdf) (in preparation).

## Installation and dependencies
Follow the instructions in the [INSTALL.md](https://github.com/autograff-devel/strokestyles/blob/master/INSTALL.md) file to install this and the other projects in the strokestyles system. 

Specifically, this project depends on the  [autograff](https://github.com/autograff-devel/autograff) Python module, on the [csfs](https://github.com/autograff-devel/csfs) Python module and on the Python bindings for the [cautograff](https://github.com/autograff-devel/cautograff) 
C++ library.

## Running
The segmentation scripts are located in and should be executed from the `examples/scripts` directory. There are two main scripts:

- `strokify.py`: Performs stroke segmentation
- `rank_hanzi.py`: Preforms segmentation and comparison for the [makemeahanzi dataset](https://github.com/skishore/makemeahanzi), over a grid of paramters.

The file [global_args.py](https://github.com/autograff-devel/strokestyles/blob/master/examples/scripts/global_args.py) defines default parameters that are common to all scrips (e.g. input/output directories for segmentation data). 


#### With JSON configuration
The suggested method to run the scripts is using a JSON configuration file as an input, e.g. with the provided settings:
```
python strokify.py -i fonts.json
```
Will run segmentation and stroke reconstruction for all upper-case characters in the font files contained in the `/data/fonts-default` directory.
Calling 
```
python strokify.py -i demo.json
```
will execute the same procedure only on the font "Old London" with the character "R".

By default, the output data and result-images will be saved in the `/output/default` directory. 

The entries defined in the configuration file determine the input and output directories, the input data type (SVG or TTF) and other optional paramters if desired. See the provided files [fonts.json](https://github.com/autograff-devel/strokestyles/blob/master/examples/scripts/fonts.json) and [demo.json](https://github.com/autograff-devel/strokestyles/blob/master/examples/scripts/demo.json) for reference. 

Again, the `fonts.json` file will process all fonts provided in the `./data/fonts-default` directory. By default, the scripts generate their output in the `./output/default` directory, which is created if it does not exist.
The directory contains an `images` subdirectory, containing pdf for the segmentation results together with the intermediate steps, and a `data` subdirectory containing the segmentation data.
The most useful segmentation output is contained in the `data/glyphs` directory. Each segmented glyph is stored as a JSON file, and the details for the format can be found in [this document](https://github.com/autograff-devel/strokestyles/blob/master/SEGMENTATION_FORMAT.md).

- `input_path` (string): <br>
Determines a directory where either TTF or SVG files are located (relative to the script)
- `params` (dict): <br>
Contains additional parameters, e.g:
  - `type` (string, default `"ttf"`): Defines the type of the input, either `"ttf"` or `"svg"`.
  - `output` (string, optional): Defines the directory where output files and image are generated (relative to script)
  - Other optional script paramters are defined in [scripts/global_args.py](https://github.com/autograff-devel/strokestyles/blob/master/examples/scripts/global_args.py) 
  - Optional segmentation-specific paramters are defined in [strokestyles/config.py](https://github.com/autograff-devel/strokestyles/blob/master/strokestyles/config.py). 
  
- `items` (array, default `[]`): <br>
optionally contains a list of inputs to process. For TTF files, this is the actual font name, which may differ from the filename. For SVG files, the name corresponds is the filename without the extension. For fonts, it is possible to define an input with a subset of characters by using an array notation like `["Arial Bold", "ABC"]`.
- `chars` (string, default `""`): <br>
If non empty, it forces the segmentation to process only characters in the string.
- `chars_map`: <br>
Can be used to map a font name to a given character set. E.g. adding an entry `"Arial":"XYZ"` will result in only the characters `XYZ` being processed for any font with a name containing the string `Arial`.

An example setup could be:
```
{
"input_path": "./../../data/fonts",
"params":{
    "output":"~/data/segmentation_data",
    "type":"ttf",
    "save_figures":true,
    "crossing_association":0.15
},
"items":["Georgia", "Arial Bold"
], 
"chars":  "K"
}
```
This will process the fonts located in `./../../data/fonts`, and output to the the non-default directory `~/data/segmentation_data` and will use a good continuation threhold for crossings of $0.15$ (see [strokestyles/config.py](https://github.com/autograff-devel/strokestyles/blob/master/strokestyles/config.py) for the available paramters and brief descriptions of their purpose).

#### Without JSON configuration
A script can be run also without a JSON configuration, by specifying a directory and other paramters as command-line arguments. E.g. 
```
python strokify.py -i ../../data/svgs -o ~/labelling --type="svg"
```
Will run the junction labelling script on SVG files contained in the  `../../data/svgs` directory and output results to ` ~/labelling`.

#### Running interactively
The scripts can also be run interactively in a IPython/Jupyter session, for example in an IDE such as [Spyder](https://www.spyder-ide.org) or [VSCode](https://code.visualstudio.com) with the appropriate Jupyter extensions. This can be convient for test and debug purposes. The scripts contain "code blocks" (delimited with the standard `#%%` comments) which can be executed in an interactive session. When running a script interactively, make sure that the current interpreter path is set to the script directory. 

When running interactively, it is convenient to define a JSON file with the setting `"save_figures":false`, which should produce inline image outputs.

#### Running the makemeahanzi dataset test
To run the test first download the [makemeahanzi dataset](https://github.com/skishore/makemeahanzi) and modify the [scripts/hanzi.json](https://github.com/colormotor/strokestyles/scripts/hanzi.json) so the `input_path` entry points to the `svg` directory in the dataset. Then 
run the segmentation and stroke extraction with
```
python strokify.py -i hanzi.json
``` 
This will take a while.
The hanzi dataset is also useful to evaluate different parameter settings. To compare the accuracy of different parameter choices use the `rank_hanzi.py` script, which takes an intermediate JSON file as an input.  The file contains list of values for parameters that are then combined for a grid search (note that the combinations can explode rather quickly and the procedure is slow). 
To perform the comparisons with then 
```
python rank_hanzi.py
``` 
**NOTE**: Currently this runs with a hardcoded JSON file, this will be customisable as a command line argument shortly.

Note that the [scripts/hanzi.json](https://github.com/autograff-devel/strokestyles/blob/master/examples/scripts/hanzi.json) configuration can be used as a reference on how to set additional segmentation-specific paramters.

## Strokestyles module file structure
The module heavily depends on the [autograff](https://github.com/colormotor/autograff) for alot of its functionality (geometry processing, utilities), on the Curvilinear Shape Features module (CSFs, see [here](https://github.com/autograff-devel/csfs)) and on Python bindings of [C++ code](https://github.com/autograff-devel/cautograff) for intersection computations.

### feature_skeleton.py
Contains the `FeatureSkeleton` object, which abstracts most of the steps described in section 4 of the paper. That is extended medial axes, access to CSFs and corresponding features, and mappings between CSFs and medial axis forks. Note that in the code the "extended" medial axis is considered as a default, and is assigned to a variable simply named `MA`.

### stroke_decomposition.py
Contains the core of the segmetation procedure, which is done through the `StrokeDecomposition` object. It takes a `FeatureSkeleton` as an input identifies junctions and constructs stroke paths. 

### stroke_areas.py
Computes stroke areas, given a `StrokeDecomposition` object. 

### cocircularity.py
Contains code for association field (good continuation) computations.

### draw.py
Contains some common plotting utilities. 

### config.py
Groups all paramters for used for segmentation.

### common.py
Contains plotting and data processing utilities.

