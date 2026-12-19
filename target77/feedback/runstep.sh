#!/bin/bash
set -eu
cd "$(dirname "$0")"
for name in "$@"; do
 for i in {1..150}; do test -s "$name.cubin" && break; sleep 1; done
 test -s "$name.cubin"
 python3 loops.py
 python3 schedule.py >schedule.csv
 grep "^$name," schedule.csv
 bash trial.sh third "$name"
done
