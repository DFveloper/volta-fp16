#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
prefix=$1; input=$2; reps=$3; rounds=$4;shift 4
for n in "$@"; do
 ./guard
 ./$n 2048 4096 4096 "$input" "$reps" "$rounds" >"$prefix-$input-$n.csv" 2>"$prefix-$input-$n.tel"
done
