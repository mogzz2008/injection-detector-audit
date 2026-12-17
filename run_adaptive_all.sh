#!/bin/bash
# Adaptive attacker on the three usable detectors (resumable per setting). Uses the active Python env.
cd "$(dirname "$0")/src"
PY=${PY:-python}
$PY run_adaptive.py protectai-v2 --n 60
$PY run_adaptive.py horizon-small --n 60
$PY run_adaptive.py testsavant-large --n 40
echo ALLDONE
