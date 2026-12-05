#!/usr/bin/env bash
# Stage 11d: real labels 100/10/1 %, starting from scratch or from the simulation network.
cd "$(dirname "$0")/.."
for share in 1.0 0.1 0.01; do
  for start in scratch sim; do
    .venv/bin/python training/real.py train --start $start --share $share --test || exit 1
  done
done
