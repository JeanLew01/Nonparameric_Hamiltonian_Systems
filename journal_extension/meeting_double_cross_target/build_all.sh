#!/bin/sh
# Cross-target libraries (after make_sources.py).  About 20 min on 14 cores.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
export HCP_WORKERS=${HCP_WORKERS:-14}
for pair in "up down" "down up" "pool mid2" "pool mid4" "pool up" "pool down" "up mid2" "up mid4" "down mid2" "down mid4"; do
  set -- $pair
  $PY construct.py $1 $2 > construct_$1_to_$2.log 2>&1
done
$PY construct.py up down --own0 > construct_up_to_down_own0.log 2>&1
$PY construct.py down up --own0 > construct_down_to_up_own0.log 2>&1
echo BUILD_DONE > build_done.flag
