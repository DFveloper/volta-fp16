#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
bash runstep.sh d90 d92
bash correctness.sh c3
for kernel in d80 d81 d82; do
 ./guard
 CHECK_ONLY=1 compute-sanitizer --tool synccheck --error-exitcode 44 ./$kernel 512 4096 4096 uniform 1 1 >$kernel.sync 2>&1
done
bash profile.sh d80 || true
