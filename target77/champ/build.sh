#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
nvcc guard.cu -lnvidia-ml -o guard
for name in "${@:-11}"; do
 if [[ $name == 16 ]]; then echo "16 rejected, use 21"; exit 1; fi
 flags=()
 m=128; n=256; sw=8; k=32
 case $name in 3) n=128;; 4) m=256; n=128;; 5) sw=1;; 6) m=64;; 19) sw=4;; 20) sw=2;; 28) m=256; n=128;; 31|32) k=64;; esac
 if [[ $name != base ]]; then flags=(-Ioverlay -DVAR=$name); fi
 if [[ $name == p* ]]; then flags=(-DPTX_LAYOUT=${name#p}); n=128; sw=1; fi
 nvcc -O3 --expt-relaxed-constexpr -std=c++17 -arch=sm_70 -Xptxas=-v -lineinfo "${flags[@]}" -I"$INC" -DTM=$m -DTN=$n -DTK=$k -DWM=64 -DWN=64 -DSW=$sw -DSERIAL=0 run.cu -lcublas -lnvidia-ml -o "$name" >"$name.build" 2>&1
 cuobjdump -sass "$name" >"$name.sass"
 cuobjdump -res-usage "$name" >"$name.resources"
 rm -f run.sm_70.cubin
 cuobjdump -xelf all "$name" >/dev/null
 nvdisasm run.sm_70.cubin >"$name.dis"
 mv run.sm_70.cubin "$name.cubin"
done
