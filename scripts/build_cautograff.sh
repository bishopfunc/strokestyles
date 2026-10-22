#!/usr/bin/env bash
# Generate the cautograff SWIG bindings and compile them against the pixi
# environment. Run through `pixi run build-cautograff` so that $CONDA_PREFIX,
# the compiler, swig, opencv, armadillo and boost all come from the environment.
# scripts/fetch_cautograff.sh must have run first.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/external/cautograff/py"
JOBS="${CAUTOGRAFF_JOBS:-4}"

if [ ! -d "$SRC" ]; then
    echo "$SRC is missing; run scripts/fetch_cautograff.sh first" >&2
    exit 1
fi

# The upstream swig.sh hardcodes ~/opt/miniconda3, so call swig against the pixi
# prefix instead. The two appended lines are what swig.sh adds.
cd "$SRC"
rm -f cautograff_wrap.h cautograff_wrap.cxx cautograff.py
swig -w322,362,509,389,503,312 -python -c++ -extranative -fastproxy \
     -I./../src -I./opencv-swig -I"$CONDA_PREFIX/include/opencv4" cautograff.i
echo "void initializeSwig_cautograff() { SWIG_init(); }" >> cautograff_wrap.cxx
echo "void initializeSwig_cautograff();" >> cautograff_wrap.h
cp cautograff.py cautograff/cautograff.py

mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j"$JOBS"
