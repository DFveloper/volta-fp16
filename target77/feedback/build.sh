#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
nvcc guard.cu -lnvidia-ml -o guard
for name in "${@:-11}"; do
 flags=()
 m=128; n=256; sw=8; wm=64; wn=64
 case $name in 3) n=128;; 4) m=256; n=128;; 5) sw=1;; 6) m=64;; esac
 if [[ $name != base ]]; then flags=(-Ioverlay -DVAR=$name); fi
 if [[ $name == p* ]]; then flags=(-DPTX_LAYOUT=${name#p}); n=128; sw=1; fi
 if [[ $name == d* ]]; then flags=(-DPTX_LAYOUT=${name:2:1} -DPIPE=${name:1:1}); n=128; sw=1; fi
 if [[ $name == d9* ]]; then sw=8; fi
 if [[ $name == c* ]]; then flags=(-Ioverlay -DVAR=11); if [[ $name == c3 ]]; then n=128; else m=64; fi; fi
 if [[ $name == w* ]];then flags=(-Ioverlay -DVAR=11); m=64; if [[ $name == w32 ]];then wm=32; else wn=32; fi;fi
 nvcc -O3 --expt-relaxed-constexpr -std=c++17 -arch=sm_70 -Xptxas=-v -lineinfo "${flags[@]}" -I"$INC" -DTM=$m -DTN=$n -DTK=32 -DWM=$wm -DWN=$wn -DSW=$sw -DSERIAL=0 run.cu -lcublas -lnvidia-ml -o "$name" >"$name.build" 2>&1
 cuobjdump -sass "$name" >"$name.sass"
 cuobjdump -res-usage "$name" >"$name.resources"
 rm -f run.sm_70.cubin
 cuobjdump -xelf all "$name" >/dev/null
 nvdisasm run.sm_70.cubin >"$name.dis"
 mv run.sm_70.cubin "$name.cubin"
done
