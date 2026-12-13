#!/bin/bash
# Runs the full detector suite sequentially (about 4-6 hours on 8 CPU cores). Resumable: skips detectors whose dilution file exists.
cd "$(dirname "$0")/src"
for d in protectai-v2 fmops-distil deepset-deb horizon-small testsavant-large; do
  if [ ! -f ../results/dilution_$d.parquet ]; then python run_suite.py $d 2>&1 | grep --line-buffered -v -E "Warn|Loading weights" >> ../results/suite_$d.log; fi
done
echo ALLDONE >> ../results/suite_done.log
