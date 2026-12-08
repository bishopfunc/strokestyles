#!/usr/bin/env bash
# Build scikit-geometry from source on macOS arm64 and install it into the pixi
# environment. Run through `pixi run build-skgeom`.
#
# conda-forge builds scikit-geometry only for linux-64 (and old osx-64 Pythons),
# so on Linux pixi.toml installs it from conda-forge and this script does nothing.
# On osx-arm64 the environment has CGAL 6, which replaced boost::optional,
# boost::variant and boost::shared_ptr with their std counterparts, so the pinned
# revision is patched with patches/scikit-geometry-cgal6.patch before building.
set -euo pipefail

if [ "$(uname -s)" != "Darwin" ]; then
    echo "scikit-geometry comes from conda-forge on this platform; nothing to build"
    exit 0
fi

REPO="https://github.com/scikit-geometry/scikit-geometry.git"
REV="e4a25c0cde054a3a4bd6b21d3ca30db8e7e6a178"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/external/scikit-geometry"

if [ ! -d "$SRC/.git" ]; then
    git clone --quiet "$REPO" "$SRC"
fi
# Drop the patch applied by the previous run before switching commits; otherwise
# checking out another REV stops on the files the patch changed.
git -C "$SRC" reset --quiet --hard
if ! git -C "$SRC" cat-file -e "$REV^{commit}" 2>/dev/null; then
    git -C "$SRC" fetch --quiet origin "$REV"
fi
git -C "$SRC" checkout --quiet --detach "$REV"
git -C "$SRC" apply "$ROOT/patches/scikit-geometry-cgal6.patch"

# setup.py adds $CONDA_PREFIX/lib to the library path only on Windows, so pass it
# (and an rpath for gmp, mpfr and boost at runtime) through LDFLAGS.
LDFLAGS="-L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib ${LDFLAGS:-}" \
    python -m pip install --quiet --no-build-isolation --no-deps "$SRC"
python -c "import skgeom; print('scikit-geometry is installed from', skgeom.__file__)"
