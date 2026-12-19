#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
for cfg in 'grid 8 4 4' 'match 8 2 2' 'ilp 6 2 2'; do
 set -- $cfg
 nvcc -O3 -arch=sm_70 -Xptxas=-v -DBENCH_THREADS=256 -DMMA_REUSE=32 -DBLOCKS_PER_SM=$2 -DACC_CHAINS=$3 -DOUTER_UNROLL=$4 bench_grid.cu -o $1 2>$1.build
 ./guard
 ./$1 >$1.log
 cuobjdump -sass $1 >$1.sass
done
