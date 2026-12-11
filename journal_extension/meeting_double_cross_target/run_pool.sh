#!/bin/sh
# Pooled library (375 stored inputs of both paper libraries): the two targets no demonstration aims at, and the paper's two.
# These runs use the executor with the stop tolerance (execute_tol.py; see README).
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY run.py pool:mid2 pool:mid4 pool:up pool:down --arms D+E,D+E+T8 --workers 14 --tol > run_pool_explore.log 2>&1
$PY run.py pool:mid2 pool:mid4 --arms D,D+T8 --workers 14 --tol > run_pool_passive.log 2>&1
echo POOL_DONE > pool_done.flag
