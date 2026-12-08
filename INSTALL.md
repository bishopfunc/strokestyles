# Global installation steps

## Quick start with pixi (Linux and macOS arm64, segmentation code only)

[pixi](https://pixi.sh) can set up the Python segmentation part of the system
without a global conda installation. It covers this repository plus `autograff`,
`csfs` and the `cautograff` Python bindings; the interactive C++ applications in
`strokestyles_interactive_demos` still need the manual steps below.

Install pixi if it is not already present:
```
curl -fsSL https://pixi.sh/install.sh | bash
```

Then, from this directory:
```
bash scripts/fetch_cautograff.sh   # clones cautograff into external/ at a pinned revision
pixi install                       # solves and installs the environment
pixi run build                     # scikit-geometry (macOS only), then the cautograff bindings
pixi run demo                      # examples/scripts/strokify.py -i demo.json
```

`pixi run build` runs `build-skgeom` and then `build-cautograff` (swig + cmake +
make for the C++ bindings). On Linux, `build-skgeom` does nothing, because
`scikit-geometry` comes from conda-forge.

On macOS arm64 (macOS 14 or later), conda-forge has no `scikit-geometry`, so
`build-skgeom` clones it into `external/scikit-geometry` at a pinned revision,
applies `patches/scikit-geometry-cgal6.patch` and builds it against CGAL 6. The
patch follows CGAL 6 replacing `boost::optional`, `boost::variant` and
`boost::shared_ptr` with their `std` counterparts, adds a missing
`CGAL/Cartesian.h` include, wraps the now overloaded
`Circle_2::has_on_unbounded_side`, and stops linking `boost_system`, which
Boost 1.89 no longer ships as a library. The macOS environment therefore differs
from the Linux one in CGAL (6 instead of 5), Boost (`libboost-devel` 1.90
instead of `boost-cpp` 1.74) and Pillow (no `<10` bound); see the comments in
`pixi.toml`.

`pixi shell` drops into the environment, and `pixi run python ...` runs a single
command in it. `autograff` and `csfs` are pinned to specific commits in
`pixi.toml`, and `cautograff` is built in place from `external/cautograff`, which
`pixi.toml` refers to as an editable dependency.

A few version constraints in `pixi.toml` are not arbitrary:

- `python 3.9` is the newest version conda-forge builds `scikit-geometry` for (linux-64).
- `pybind11 2.11` (macOS) builds `scikit-geometry`; pybind11 3 rejects the `keep_alive` it passes to `def_property`.
- `matplotlib <3.8` keeps `patches.Polygon(xy, closed, ...)`, which `autograff.plut` calls positionally.
- `numpy <2` keeps the `numpy/core/include` headers that the cautograff build expects.
- `swig <4.3` keeps the two-argument `SWIG_Python_AppendOutput` that the vendored `opencv-swig` typemaps use.

`patches/cautograff-pixi.patch` adapts `cautograff/py/CMakeLists.txt` to the
environment: it drops the hardcoded `/usr/bin/clang++`, looks for headers and
libraries under `$CONDA_PREFIX`, sets an rpath so the built module finds them at
runtime, switches to C++14 (required by current Armadillo) and includes
`<cstdint>` explicitly (no longer transitive in gcc 13 and later). On macOS it
also stops linking `boost_system`, which Boost 1.89 no longer ships.

The manual conda instructions below remain the reference for the interactive
applications.


Compiling both the segmentation code and the interactive applications requires cloning four repositories:

- <https://github.com/autograff-devel/strokestyles> Python segmentation code:
  - `git clone https://github.com/autograff-devel/strokestyles.git`
- <https://github.com/autograff-devel/cautograff> C++ geometry/stroking/stylization library
  - `git clone https://github.com/autograff-devel/cautograff.git`
- <https://github.com/autograff-devel/autograff> Various support Python utilites 
  - `git clone https://github.com/autograff-devel/autograff.git`
- <https://github.com/autograff-devel/csfs> Curvilinear shape features (salient curvature extrema)
  - `git clone https://github.com/autograff-devel/csfs.git`
- <https://github.com/autograff-devel/strokestyles_interactive_demos> Interactive applications for stroke editing and interactive stylization
  - `git clone https://github.com/autograff-devel/strokestyles_interactive_demos.git`
  - 
After the steps in this document are completed, refer to the README files in the repositories for mopre specific instructions or some implementation details.

## Dependencies
The project currently compiles on OSX and Linux, and requires clang with C++14 support and Python 3. On OSX, clang should be automatically installed if also XCode is installed. The C++ binaries are compiled with [cmake](https://cmake.org) and the C++ Python bindings are generated with [swig](http://www.swig.org).

The simplest way to install all dependencies is the [Miniconda](https://docs.conda.io/en/latest/miniconda.html) package manager. [Anaconda](https://docs.anaconda.com/anaconda/install/) can also be used, by replacing `miniconda` with `anaconda` where it occurs in the following instructions. Skip step 1 if Anaconda/Miniconda is already installed.

### Step 1 - Install miniconda
Download the 64 bit, Python 3.7 version of the Minconda installer [here](https://docs.conda.io/en/latest/miniconda.html). Run the installer, making sure that the installation is made locally, in the user home directory. Miniconda should be installed in the `~/miniconda3/` directory or in `~/opt/miniconda3`. 

Note that the `swig.sh` script for installing the `cautograff` bindings assumes that Miniconda is installed in `~/opt/miniconda3`.  If you installed it in `~/miniconda3/` then create a symbolic link or alias in `~/opt`.

This will also install [PIP](https://pypi.org/project/pip/), which is required for some of the Python dependencies.

### Step 2 - Install all the dependencies
Dependencies are mainly installed from the terminal with the `conda` command. If a terminal session was already active during installation, the session must be restarted for the command to be found.

The following installs all required dependencies for all the project
```
conda install -c conda-forge numpy
conda install -c conda-forge armadillo
conda install -c conda-forge opencv
conda install -c conda-forge boost 
conda install -c conda-forge scipy
conda install -c conda-forge matplotlib
conda install -c conda-forge pillow
pip install git+https://github.com/mathandy/svgpathtools.git
conda install -c conda-forge networkx
conda install -c conda-forge fonttools
conda install -c conda-forge pyclipper
conda install -c conda-forge cmake 
conda install -c conda-forge swig
conda install -c conda-forge mpfr
conda install -c conda-forge glfw
conda install -c conda-forge scikit-geometry
```
(If you encounter problems with scikit-geometry building the Intel version, please see the note for it in the following.)

#### Notes for building the arm64 version

- There is currently no arm64 version of Armadillo on conda-forge; you must build it yourself.  Download the source from `http://arma.sourceforge.net/download.html`.
Expand the archive, put the result somewhere, then connect to that folder, and 
<br/><pre><code>
mkdir build; cd build; 
cmake ..
make -j4
sudo make install
</code></pre>
(`sudo` is needed to copy the results into `/usr/local/`.  You may need to create `/usr/local/bin/`, `/usr/local/include/`, `/usr/local/lib/`, and `/usr/local/share` folders beforehand.)

- There is currently no arm64 version of scikit-geometry on conda-forge; you must build it yourself.  First install
<br/><pre><code>
conda install -c conda-forge pybind11=2.7.1
</code></pre>
Clone 
<br/><pre><code>
https://github.com/scikit-geometry/scikit-geometry
</code></pre>
cd to its folder, then do 
<br/><pre><code>
pip install -e .
</code></pre>
(This may also now be true for the Intel version but we don't have a way to test.  If you are building for Intel and encounter it, let us know and we will update this document.)

- There is currently no arm64 version of cgal on conda-forge. Install this version instead:
<br/><pre><code>
conda install -c conda-forge cgal-cpp
</code></pre>

### Step 3 - Build the `cautograff` Python bindings
In the terminal, navigate to the `cautograff/py/` directory. Then generate the bindings with 
```
sh swig.sh
```
This will generate the required C++ and Python files. Note that the swig call will produce some warnings, due to the ambiguities 

Then compile the dyanamic library with:
```
mkdir build; cd build;
cmake ..
make -j4
cd ..
```

There will be some warnings during the compilation procedure. These should not be worried about and are caused by statically linked external code.

Finally install the resulting Python module (from the `cautograff/py` directory) with
```
pip install -e .
```

Note that the `-j4` option uses four cores for compilation, which is the number of cores on my machine. For a machine with 8 cores, using `-j8` instead may speed up compilation.

Also note that creating the build directory is only necessary the first time the bindings are compiled.
Call `cmake ..` any time a `CMakeLists.txt` file is modified (e.g. when changing installation paths), and `make -j4` if only existing code has been modified.

### Step 4 - Install the Python modules
The remaining Python modules necessary for the segmentation procedure can be easily installed with the local `pip install -e .` command. Assuming these have been cloned in the same directory, the procedure would be (in order):
```
cd autograff; pip install -e .; cd ..
cd csfs; pip install -e .; cd ..
cd strokestyles; pip install -e .; cd ..
```

### Step 5 - Test the segmentation code
At this stage the segmentation code should be ready to run.
For an example segmentation navigate to the `strokestyles/examples/scripts` directory, and then run:
```
python strokify.py -i demo.json
```

For additional details and usage instructions refer to the strokestyles repository [README](https://github.com/autograff-devel/strokestyles/blob/master/README.md) 

### Step 5 - Build the `strokestyles_testbed` application
In the terminal, navigate to the `strokestyles_interactive_demos/strokestyles_testbed` directory.
Then compile the application with:
```
mkdir build; cd build;
cmake ..
make -j4
```

#### Running the application
The binary is in the `strokestyles_interactive_demos/strokestyles_testbed/bin` directory. Navigate to the directory in the terminal and then:
```
./strokestyles_testbed
```
should launch the interactive app, if installation was successful.

### Optional: Compile the cautograff dynamic library
The instructions above compile a version of the library that is used for the Python bindings.
A version of the library can be compiled from the `cautograff` directory with the usual:
```
mkdir build; cd build;
cmake ..
make -j4
```
The dynamic library will be generated in the `cautograff` directory. Using it will require setting the paths to the source directories, where the include files are located.


## Installation path caveats
The cmake build scripts (`CMakeLists.txt` files) 
should automatically detect default installation directories for the miniconda, anaconda or homebrew package managers. The order in which these are detected is: miniconda, anaconda and homebrew. If another ordering is preferable, it will be necessary to modify the `CMakeLists.txt` files located in 
[cautograff](https://github.com/autograff-devel/cautograff) and [strokestyles_testbed](https://github.com/autograff-devel/strokestyles_interactive_demos), for the binaries and bindings to compile. 

Open the following files:

- `strokestyles_interactive_demos/strokestyles_testbed/CMakeLists.txt`
- `cautograff/py/CMakeLists.txt`
- `cautograff/CMakeLists.txt`

and add the prefferred path at the beginning of the `BASE_DIRS` list (the definition is located at the beginning of the files) so it reflects the preferred ordering and paths.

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
This will result in all new dependecies being installed in `~/miniconda3/envs/py36autograff`. Note that the environment will be only active for the shell session where `conda activate` has been called. The environment can be deactivated with `conda deactivate`. Once the environment is active, the dependencies can be installed with the instructions in the previous section, but will require making sure the environment path is defined at the beginning of the  `BASE_DIRS` list in the `CMakeLists.txt` files, as defined in the previous section.
