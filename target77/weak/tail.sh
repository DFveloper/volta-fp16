#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
mkdir -p final
for n in 37 38; do
 ./guard
 ./$n 128 4096 4096 e2m1 2048 5 >final/tail-$n.csv 2>final/tail-$n.tel
done
./guard
CHECK_ONLY=1 nsys profile -t cuda --sample=none --cpuctxsw=none --export sqlite --force-overwrite=true -o tailtrace ./38 128 4096 4096 e2m1 1 1 >tailtrace.log 2>&1
python3 - <<'PY'
import sqlite3,csv
db=sqlite3.connect('tailtrace.sqlite')
csv.writer(open('tailkernels.csv','w')).writerows(db.execute('select value,gridX,gridY,gridZ,blockX,registersPerThread from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on demangledName=id order by start'))
PY
