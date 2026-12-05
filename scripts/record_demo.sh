#!/usr/bin/env bash
# Record the full mission as two window videos: data/demo/gz.mkv and data/demo/rviz.mkv
# Needs an X11 desktop. Each window is captured by id, so other windows on top do not show.
# Extra arguments go to the mission launch, e.g. target_seed:=3
set -e
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
source install/setup.bash
mkdir -p data/demo
python3 scripts/demo_rviz.py >/dev/null
setsid ros2 launch mars_mission mission.launch.py rviz_config:="$PWD/data/demo/demo.rviz" "$@" > data/demo/launch.log 2>&1 &
LAUNCH=$!
for i in $(seq 60); do
  [ "$(/usr/bin/python3 scripts/demo_layout.py 2>/dev/null | wc -w)" = 2 ] && break
  sleep 1
done
sleep 4
read GZ RVIZ < <(/usr/bin/python3 scripts/demo_layout.py 2>/dev/null)
sleep 1
gz service -s /gui/follow --reqtype gz.msgs.StringMsg --reptype gz.msgs.Boolean --timeout 3000 \
  --req 'data: "rover"' >/dev/null
gz service -s /gui/follow/offset --reqtype gz.msgs.Vector3d --reptype gz.msgs.Boolean --timeout 3000 \
  --req 'x: -5, y: -3, z: 3.5' >/dev/null
grab() { ffmpeg -loglevel error -y -f x11grab -draw_mouse 0 -framerate 15 -window_id "$1" -i "$DISPLAY" \
  -c:v libx264 -preset ultrafast -crf 18 "data/demo/$2.mkv"; }
python3 scripts/demo_camera.py & REC3=$!
date +%s.%N > data/demo/windows_start
grab "$GZ" gz & REC1=$!
grab "$RVIZ" rviz & REC2=$!
until grep -q "mission over" data/demo/launch.log; do sleep 2; done
sleep 5
kill -TERM $REC1 $REC2 $REC3; wait $REC1 $REC2 $REC3 || true
kill -TERM -- -$LAUNCH 2>/dev/null || true
sleep 8
kill -9 -- -$LAUNCH 2>/dev/null || true
grep "\[mission\]" data/demo/launch.log | sed 's/.*\]: //'
