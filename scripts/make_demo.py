"""Turn the recordings from record_demo.sh into the README demo: docs/demo.mp4 and docs/img/demo.gif (2x faster)

Left: the Gazebo 3D view (the simulator). Right: what the AI sees, and the RViz map with the plan.
Top: the mission's own status messages, timed from the launch log. Played at SPEED x.
"""
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "demo"
SPEED = 3.0
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, H, TOP = 1920, 1080, 80          # output size and caption bar height
RIGHT = 760                          # width of the right column
GZ_CROP = (980, 760, 0, 160)         # w, h, x, y of the 3D view inside the Gazebo window
MAP_CROP = (1000, 910, 366, 66)      # the map inside the RViz window
AI_H = 470                           # height of the AI view in the right column
HOLD = 4.0                           # seconds the last frame stays at the end


def captions(start):
    """(time in the output video, text) for every mission message."""
    out = []
    for line in (D / "launch.log").read_text().splitlines():
        m = re.search(r"\[mission\]: (.*)", line)
        t = re.search(r"\[(\d+\.\d+)\]", line)
        if m and t:
            text = m.group(1)
            text = re.sub(r"mission over \((.*?)\):", r"mission over:", text)
            out.append(((float(t.group(1)) - start) / SPEED, text))
    return out


def main():
    start = float((D / "windows_start").read_text())
    ai_lag = float((D / "ai_start").read_text()) - start
    length = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", D / "gz.mkv"]))
    end = length / SPEED
    tmp = Path(tempfile.mkdtemp())
    caps = captions(start)
    draws = []
    for i, (t, text) in enumerate(caps):
        until = caps[i + 1][0] if i + 1 < len(caps) else end + HOLD
        f = tmp / f"cap{i}.txt"
        f.write_text(text)
        draws.append(f"drawtext=fontfile={FONT}:textfile={f}:fontsize=30:fontcolor=white:x=40:y=26:"
                     f"enable='between(t,{max(t, 0):.2f},{until:.2f})'")
    title = tmp / "title.txt"
    title.write_text("Autonomous Mars rover  |  ROS 2 + Gazebo  |  simulated")
    labels = []

    def label(text, x, y):
        f = tmp / f"label{len(labels)}.txt"
        f.write_text(text)
        labels.append(f)
        return (f"drawtext=fontfile={BOLD}:textfile={f}:fontsize=22:fontcolor=white:"
                f"box=1:boxcolor=black@0.55:boxborderw=8:x={x}:y={y}")
    gw, gh, gx, gy = GZ_CROP
    mw, mh, mx, my = MAP_CROP
    left = W - RIGHT - 4
    body = H - TOP
    graph = ";".join([
        f"[0:v]crop={gw}:{gh}:{gx}:{gy},scale={left}:{body}:force_original_aspect_ratio=increase,"
        f"crop={left}:{body}[gz]",
        f"[2:v]tpad=start_duration={max(ai_lag, 0):.2f}:start_mode=clone,"
        f"scale={RIGHT}:{AI_H}:force_original_aspect_ratio=increase,crop={RIGHT}:{AI_H}[ai]",
        f"[1:v]crop={mw}:{mh}:{mx}:{my},scale={RIGHT}:{body - AI_H - 4}:force_original_aspect_ratio=increase,"
        f"crop={RIGHT}:{body - AI_H - 4}[map]",
        f"color=c=0x111111:s={W}x{H}:r=15:d={length + 1:.1f}[bg]",
        "[bg][gz]overlay=0:" + str(TOP) + ":shortest=1[a]",
        f"[a][ai]overlay={W - RIGHT}:{TOP}[b]",
        f"[b][map]overlay={W - RIGHT}:{TOP + AI_H + 4}[c]",
        "[c]" + ",".join([
            label("Simulator (Gazebo)", 20, TOP + 16),
            label("What the AI sees: terrain classes", W - RIGHT + 16, TOP + 16),
            label("Map: cost, rocks (red), targets, plan, path", W - RIGHT + 16, TOP + AI_H + 20),
            f"drawtext=fontfile={BOLD}:textfile={title}:fontsize=24:fontcolor=0xffb070:x=w-tw-40:y=30",
        ]) + f",setpts=PTS/{SPEED},fps=15," + ",".join(draws) +
        f",tpad=stop_duration={HOLD}:stop_mode=clone[out]",
    ])
    mp4 = ROOT / "docs" / "demo.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", D / "gz.mkv", "-i", D / "rviz.mkv",
                    "-i", D / "ai.mp4", "-filter_complex", graph, "-map", "[out]", "-c:v", "libx264",
                    "-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4],
                   check=True)
    gif = ROOT / "docs" / "img" / "demo.gif"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", mp4, "-vf",
                    "setpts=PTS/2,fps=5,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4", gif], check=True)
    for f in (mp4, gif):
        print(f.relative_to(ROOT), f"{f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
