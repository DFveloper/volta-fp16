#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
./small.sh 43
for n in 43 39;do
 ./guard
 ./$n 128 4096 4096 uniform 2048 5 >final/small-uniform-$n.csv 2>final/small-uniform-$n.tel
done
./guard
CHECK_ONLY=1 compute-sanitizer --tool memcheck --error-exitcode 44 ./43 128 4096 4096 uniform 1 1 >43.memcheck 2>&1
