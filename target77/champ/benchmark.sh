#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
mkdir -p final
input=$1;shift
for name in $(printf '%s\n' "$@"|shuf); do
 ./guard
 out=final/$input-$name
 ./$name 4096 4096 4096 "$input" 256 5 >"$out.csv" 2>"$out.tel"
done
