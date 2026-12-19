#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
set -- "${1:-11}"
./guard
ncu --version >ncu.version
ncu --query-metrics --chip gv100 >offline.txt
ncu --query-metrics --devices 0 >metrics.txt 2>&1 || true
CHECK_ONLY=1 ncu --clock-control none --cache-control none --kernel-name-base demangled --kernel-name 'regex:.*(cutlass|native).*' -c 2 --set full -o "$1-profile" -f ./$1 4096 4096 4096 e2m1 1 1 >$1.profile 2>&1
