#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
for name in "$@"; do
 for i in {1..120}; do [[ -s $name.cubin ]] && break; sleep 1; done
 test -s "$name.cubin"
 python3 loops.py
 python3 schedule.py >schedule.csv
 grep "^$name" schedule.csv
 ./guard
 PARTS=1 ./$name 4096 4096 4096 e2m1 128 3 >scan-$name.csv 2>scan-$name.tel || { echo "$name failed"; continue; }
 grep 'main_us' scan-$name.tel
 cut -d, -f16,17 scan-$name.csv
done
