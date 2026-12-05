#!/usr/bin/env bash
# Stage 11d check: is the 1 % result luck? Two more random subsets (seeds), both starts.
cd "$(dirname "$0")/.."
for seed in 1 2; do
  for start in scratch sim; do
    .venv/bin/python training/real.py train --start $start --share 0.01 --seed $seed --test || exit 1
  done
done
