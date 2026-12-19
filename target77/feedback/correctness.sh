#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
set -- "${1:-11}"
./guard
export CHECK_ONLY=1
for input in uniform scaled e2m1 seed; do
 ./$1 4096 4096 4096 $input 1 1 2>$1.$input.check
done
compute-sanitizer --tool memcheck --error-exitcode 44 ./$1 4096 4096 4096 uniform 1 1 >$1.memcheck 2>&1
