#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
mkdir -p final
input=$1
a=$2
b=$3
if (( RANDOM % 2 )); then a=$3; b=$2; fi
for name in "$a" "$b"; do
 : >final/pair-$input-$name.csv
 : >final/pair-$input-$name.tel
done
for pass in 1 2 3 4; do
 for name in "$a" "$b"; do
    ./guard
    out=final/pair-$input-$name
    ./$name 4096 4096 4096 "$input" 256 2 >"$out-$pass.raw" 2>"$out-$pass.sensors"
    r=$((2*pass-2))
    sed "s/,$input,0,/,$input,$r,/;s/,$input,1,/,$input,$((r+1)),/" "$out-$pass.raw" >>"$out.csv"
    sed -E "s/^(cap,)?(custom|blas),0,/\1\2,$r,/;s/^(cap,)?(custom|blas),1,/\1\2,$((r+1)),/" "$out-$pass.sensors" >>"$out.tel"
 done
 tmp=$a; a=$b; b=$tmp
done
