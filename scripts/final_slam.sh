#!/bin/bash
# Final numbers for stage 10, on worlds never used during development. About 2 hours.
#   recorded drives 5101-5104: drift of wheels / camera / camera+IMU+wheels / with loop closures
#   missions 5101-5106: the same mission with the SLAM position and with the simulator's
cd "$(dirname "$0")/.." || exit 1
source /opt/ros/jazzy/setup.bash; source install/setup.bash
sum() { find src scripts -name '*.py' -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum; }
before=$(sum)
rm -f data/slam_missions.jsonl
python3 scripts/record_drive.py 5101 5102 5103 5104 | tee data/slam_drives.txt
for w in 5101 5102 5103 5104; do
  [ -f data/drives/$w/log.npz ] && /usr/bin/python3 scripts/score_slam.py $w
done | tee data/slam_drift.txt
for w in 5101 5102 5103 5104 5105 5106; do
  python3 scripts/verify_mission.py $w --position slam truth --json data/slam_missions.jsonl
done | tee data/slam_missions.txt
[ "$before" = "$(sum)" ] && echo "CODE-UNCHANGED" || echo "CODE CHANGED DURING THE RUN"
echo "FINAL RUN DONE"
