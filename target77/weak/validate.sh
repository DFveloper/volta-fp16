#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
for n in 39 41; do
 m=128; if [[ $n == 41 ]];then m=2048;fi
 for input in uniform scaled e2m1 seed; do
 ./guard
 CHECK_ONLY=1 ./$n $m 4096 4096 $input 1 1 2>$n.$input.check
 done
 for test in memcheck synccheck;do
 ./guard
 CHECK_ONLY=1 compute-sanitizer --tool "$test" --error-exitcode 44 ./$n $m 4096 4096 uniform 1 1 >$n.$test 2>&1
 done
done
