#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
bash trial.sh waves 11 13 14 15
./guard
CHECK_ONLY=1 compute-sanitizer --tool synccheck --error-exitcode 44 ./11 512 4096 4096 seed 1 1 >11.sync 2>&1
