#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
prefix=$1; shift
for name in $(printf '%s\n' "$@"|shuf); do
 ./guard
 ./$name 4096 4096 4096 e2m1 128 3 >$prefix-$name.csv 2>$prefix-$name.tel
 cut -d, -f16,17 $prefix-$name.csv
done
