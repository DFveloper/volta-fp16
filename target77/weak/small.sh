#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
mkdir -p final
for n in "$@"; do
 ./guard
 ./$n 128 4096 4096 e2m1 2048 5 >final/tail-$n.csv 2>final/tail-$n.tel
done
