"""Write data/demo/demo.rviz: the normal RViz view, but following the rover from above with no image panels."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
s = (ROOT / "src" / "mars_nav" / "config" / "nav.rviz").read_text()
for name in ("Camera", "What the AI sees"):          # recorded straight from the topic instead
    s = s.replace(f"Name: {name}\n      Enabled: true", f"Name: {name}\n      Enabled: false")
views = s.index("  Views:")
head, tail = s[:views], s[views:]
tail = tail.replace("Target Frame: map", "Target Frame: base_link")
tail = re.sub(r"Distance: [\d.]+", "Distance: 32", tail)
tail = re.sub(r"Pitch: [\d.]+", "Pitch: 1.35", tail)
out = ROOT / "data" / "demo" / "demo.rviz"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(head + tail)
print(out)
