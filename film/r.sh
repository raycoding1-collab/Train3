#!/bin/bash
# usage: r.sh script outname w h spp [grade args]   (local look-dev only)
ulimit -v ${MEMKB:-9500000}; T=${OUT:-out}; mkdir -p $T; s=$1; o=$2; shift 2; w=$1; h=$2; n=$3; shift 3
timeout ${LIM:-280} ${BLENDER:-/opt/blender/blender} -b --python-exit-code 1 -P film/$s.py -- $T/$o.exr $w $h $n > $T/$o.log 2>&1 || { grep -E 'Error|Traceback|line ' $T/$o.log | tail -8; exit 1; }
grep -o 'Time.*Saving.*' $T/$o.log | tail -1; python3 film/grade.py $T/$o.exr $T/$o.png "$@"
