#!/bin/bash
# Same trips on six worlds, with the rover learning about slip and with it keeping its first
# guess, on very slippery (4), grippy (1) and expected (2) sand. About 2.5 hours.
# Then: python3 scripts/summarise_slip.py
cd "$(dirname "$0")/.."
W="4121 4122 4123 4124 4125 4126"; J="--json data/slip_trips.jsonl"; rm -f data/slip_trips.jsonl
run() { python3 -u scripts/verify_explore.py $W $J "$@"; }
run --sand 4 > data/slip_learn.txt 2>&1
run --sand 4 --no-learn > data/slip_fixed.txt 2>&1
run > data/slip_normal.txt 2>&1
run --sand 1 >> data/slip_learn.txt 2>&1
run --sand 1 --no-learn >> data/slip_fixed.txt 2>&1
echo ALL-RUNS-DONE
