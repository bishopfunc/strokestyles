# Global installation steps  
Compiling both the segmentation code and the interactive application requires cloning four repositories:

- <https://github.com/colormotor/strokestyles> Python segmentation code
- <https://github.com/colormotor/cautograff> C++ geometry/stroking/stylization library
- <https://github.com/colormotor/autograff> Various support Python utilites 
- <https://github.com/colormotor/strokestyles_testbed> Interactive application, runs stroke editing and interactive stylization

To simplify setup, clone the repositories with the following directory hierarchy:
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
Where the leafs are the repositories listed above.

## Dependencies
The project currently compiles on OSX only, and requires clang with C++14 support and Python 3. Clang should be automatically installed if also XCode is installed. The C++ binaries are compiled with [cmake](https://cmake.org) and the C++ Python bindings are generated with [swig](http://www.swig.org).

The simplest way to install all dependencies is the [Miniconda](https://docs.conda.io/en/latest/miniconda.html) package manager. [Anaconda](https://docs.anaconda.com/anaconda/install/) can also be used, by replacing `miniconda` with `anaconda` where it occurs in the following instructions.

### Step 1 - install miniconda
Download the 64 bit, Python 3.7 version of the Minconda installer [here](https://docs.conda.io/en/latest/miniconda.html). Run the installer, making sure that the installation is made locally, in the user home directory. Miniconda should be installed in the `~/miniconda3/` directory or in `~/opt/miniconda3`. 

### Step 2 - install the dependencies
Dependencies are mainly installed from the terminal with the `conda` command. If a terminal session was already active during installation, the session must be restarted for the command to be found.

The following installs all required dependencies for all the project
```
conda install -c conda-forge numpy
conda install -c conda-forge armadillo
conda install -c conda-forge opencv
conda install -c conda-forge boost 
conda install -c conda-forge scipy
conda install -c conda-forge matplotlib
pip install svgpathtools
conda install -c conda-forge networkx
conda install -c conda-forge fonttools
conda install -c conda-forge pyclipper
conda install -c conda-forge cmake 
conda install -c conda-forge swig
```

### Step 3 - Adjust the cmake paths
Cmake, uses a `CMakeLists.txt` files to define build settings. Because miniconda may be installed in either the `~/opt/miniconda3` or `~/miniconda3/` directories it might be necessary to adjust the appropriate file for the 
[cautograff](https://github.com/colormotor/cautograff) and [strokestyles_testbed](https://github.com/colormotor/strokestyles_testbed) binaries to compile. 

Open the following files:

- `strokestyles_testbed/CMakeLists.txt`
- `cautograff/py/CMakeLists.txt`

and modify the `BASE_SEARCH_DIR` variable (the definition is located at the beginning of the files) so it reflects the location where minoconda is installed. For example, when minoconda is installed in `~/miniconda3` the definition should be:
```
set(BASE_SEARCH_DIR $ENV{HOME}/miniconda3)
```

### Step 4 - Build the `cautograff` Python bindings
In the terminal, navigate to the `cautograff/py/` directory. Then generate the bindings with 
```
sh swig.sh
```
This will generate the required C++ and Python files. 

Then compile the dyanamic library with:
```
mkdir build; cd build;
cmake ..
make -j4
```

### Step 5 - Build the `strokestyles_testbed` application
In the terminal, navigate to the `apps/strokestyles_testbed` directory.
Then compile the application with:
```
mkdir build; cd build;
cmake ..
make -j4
```

## Installation with a custom environment

The package managers [Anaconda](https://docs.anaconda.com/anaconda/install/) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html), can be used to isolate the project dependencies by creating a dedicated *environment*. This may be useful to avoid dependency conflicts if an installation already exists.

The following instructions are specific to miniconda, but as usual they hold also for Anaconda by replacing `minconda3` with `anaconda3` where a directory is specified. It is assumed that the installation is made locally, in the user home directory. With conda installed, from the shell, first create an environment. Let's call it `py36autograff`:
```
conda create --name py36autograff python=3.6.5
```
Now activate the environment with
```
conda activate py36autograff
```
This will result in all new dependecies being installed in `~/miniconda3/envs/py36autograff`. Note that the environment will be only active for the shell session where `conda activate` has been called. The environment can be deactivated with `conda deactivate`. Once the environment is active, the dependencies can be installed with the instructions in the previous section, and making sure the `BASE_SEARCH_DIR` variable is appropriately set in the `CMakeLists.txt` files.
