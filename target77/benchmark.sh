#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
mkdir -p final
for m in 4096 2048 1024 512; do
 for input in e2m1 uniform scaled seed; do
  for name in $(printf '%s\n' "${@:-11}"|shuf); do
   ./guard
   out=final/$name-$m-$input
   ./$name $m 4096 4096 $input $((524288/m+128)) 5 >$out.csv 2>$out.tel
  done
 done
done
