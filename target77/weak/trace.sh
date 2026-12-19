#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
./guard
CHECK_ONLY=1 nsys profile -t cuda --sample=none --cpuctxsw=none --export sqlite --force-overwrite=true -o trace ./14 2048 4096 4096 e2m1 1 1 >trace.log 2>&1
python3 trace.py
g++ -shared -fPIC -std=c++17 capture.cpp -lcupti -o capture.so
./guard
LD_PRELOAD=$PWD/capture.so CAPTURE_SYMBOLS=symbol CHECK_ONLY=1 ./14 2048 4096 4096 e2m1 1 1
cuobjdump -sass -fun "$(cat symbol)" "$(ls -t loaded-*.cubin|head -1)" >blas.sass
