#!/bin/bash
set -eu
cd "$(dirname "$0")"
. ./env.sh
nvcc guard.cu -lnvidia-ml -o guard.new && mv guard.new guard
for name in "${@:-11}"; do
 flags=(); wn=64; wm=64; serial=0
 if [[ $name == 43 ]]; then serial=1; fi
 m=128; n=256; sw=8
 case $name in 3) n=128;; 4) m=256; n=128;; 5) sw=1;; 6) m=64;; 37) n=128; wn=32;; 38) n=128;; 39|40|43) n=64; m=64; wn=32; wm=32;; esac
 if [[ $name != base ]]; then flags=(-Ioverlay -DVAR=$name); else flags=(-DVAR=0); fi
 if [[ $name == p* ]]; then flags=(-DVAR=0 -DPTX_LAYOUT=${name#p}); n=128; sw=1; fi
 nvcc -O3 --expt-relaxed-constexpr -std=c++17 -arch=sm_70 -Xptxas=-v -lineinfo "${flags[@]}" -I"$INC" -DTM=$m -DTN=$n -DTK=32 -DWM=$wm -DWN=$wn -DSW=$sw -DSERIAL=$serial run.cu -lcublas -lnvidia-ml -o "$name" >"$name.build" 2>&1
 cuobjdump -sass "$name" >"$name.sass"
 cuobjdump -res-usage "$name" >"$name.resources"
 rm -f run.sm_70.cubin
 cuobjdump -xelf all "$name" >/dev/null
 nvdisasm run.sm_70.cubin >"$name.dis"
 mv run.sm_70.cubin "$name.cubin"
done
