#!/usr/bin/env bash
# Linux build of the two binaries used by solve.py.
set -euo pipefail
cd "$(dirname "$0")/.."

grounder=grounder/pandaPIgrounder
git submodule update --init --recursive -- "$grounder"

# gengetopt produces a .c and a .h together. Generate them once before
# starting parallel compilation in each project.
make -C parser src/cmdline.h
make -C parser -j2 LINKERFLAG="-O2 -lm -DNDEBUG"

make -C "$grounder/cpddl" -j2 boruvka opts bliss lpsolve
make -C "$grounder/cpddl" -j2
make -C "$grounder/src" cmdline.h
# The pinned grounder uses std::sort and std::for_each without including
# <algorithm>. Supply it for C++ sources only, leaving the checkout intact.
make -C "$grounder/src" -j2 CXX="g++ -include algorithm" LD=g++ \
    CXXFLAGS_PROD="-O2 -DNDEBUG" LDFLAGS_PROD="-O2"
