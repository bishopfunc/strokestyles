#!/usr/bin/env bash
# Clone cautograff into external/ at a pinned revision and patch it for pixi.
#
# cautograff is a separate C++ repository that pixi cannot fetch on its own, but
# external/cautograff/py has to exist before `pixi install` can resolve the
# editable path dependency on it. This script therefore uses nothing but git, so
# it can run before the environment exists. Building happens afterwards, in
# `pixi run build-cautograff`.
set -euo pipefail

REPO="https://github.com/autograff-devel/cautograff.git"
REV="4566a3741c0008c4b555f41e8e9ffc9ecd7bc70f"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/external/cautograff"

if [ ! -d "$SRC/.git" ]; then
    git clone "$REPO" "$SRC"
fi

git -C "$SRC" checkout --quiet "$REV"
# Re-apply from a clean copy so the script stays idempotent.
git -C "$SRC" checkout --quiet -- py/CMakeLists.txt
git -C "$SRC" apply "$ROOT/patches/cautograff-pixi.patch"

echo "cautograff is at $SRC ($REV, patched for pixi)"
