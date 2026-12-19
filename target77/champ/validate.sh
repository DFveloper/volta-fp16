#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
./correctness.sh 27
./guard
CHECK_ONLY=1 compute-sanitizer --tool synccheck --error-exitcode 44 ./27 4096 4096 4096 seed 1 1 >27.sync 2>&1
for m in 512 1024 2048; do
 ./guard
 CHECK_ONLY=1 ./27 $m 4096 4096 uniform 1 1 2>27.$m.check
done
./profile.sh 27 || true
