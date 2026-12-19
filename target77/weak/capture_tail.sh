#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
python3 - <<'PY'
import sqlite3
db=sqlite3.connect('tailtrace.sqlite')
s=db.execute("select value from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on mangledName=id order by start limit 1").fetchone()[0]
assert '64x64_tn' in s
open('tail.symbol','w').write(s+'\n')
PY
./guard
LD_PRELOAD=$PWD/capture.so CAPTURE_SYMBOLS=tail.symbol CHECK_ONLY=1 ./38 128 4096 4096 e2m1 1 1
cuobjdump -sass -fun "$(cat tail.symbol)" "$(ls -t loaded-*.cubin|head -1)" >smallblas.sass
python3 loops.py
