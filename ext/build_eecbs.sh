#!/usr/bin/env bash
# Build the official EECBS (Li, Ruml and Koenig, AAAI 2021), unmodified, at a pinned commit.
# Needs git, a C++14 compiler and Boost (program_options, filesystem); on macOS: brew install boost.
# The source is fetched, not vendored: its USC licence permits research use and asks that the
# notice travel with copies. Usage: bash ext/build_eecbs.sh [output dir, default .cache/eecbs]
set -euo pipefail
COMMIT=06ec70585dc4ad73177580a4ef91138335fd4d24
DIR=${1:-.cache/eecbs}
[ -x "$DIR/eecbs" ] && exit 0
mkdir -p "$DIR"
rm -rf "$DIR/src-tree"
git clone -q https://github.com/Jiaoyang-Li/EECBS.git "$DIR/src-tree"
git -C "$DIR/src-tree" checkout -q "$COMMIT"
BOOST=$(brew --prefix boost 2>/dev/null || echo /usr/local)
# Same as the repository's CMakeLists.txt in Release mode, without CMake (CMake 4 rejects its
# cmake_minimum_required 2.6, and Boost >= 1.69 has no separate boost_system library to link).
c++ -std=c++14 -O3 -DNDEBUG -w -I"$DIR/src-tree/inc" -I"$BOOST/include" "$DIR/src-tree"/src/*.cpp \
    -L"$BOOST/lib" -lboost_program_options -lboost_filesystem -o "$DIR/eecbs"
echo "built $DIR/eecbs from EECBS commit $COMMIT"
