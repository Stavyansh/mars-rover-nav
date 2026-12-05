"""Size the Gazebo and RViz windows for the demo recording and print their X window ids (gz, rviz)."""
import gi
gi.require_version("Wnck", "3.0")
from gi.repository import Wnck

s = Wnck.Screen.get_default()
s.force_update()
m = Wnck.WindowMoveResizeMask
every = m.X | m.Y | m.WIDTH | m.HEIGHT
found = {}
for w in s.get_windows():
    name = w.get_name()
    if name == "Gazebo Sim":
        found["gz"] = w
    elif name.endswith("RViz"):
        found["rviz"] = w
for key, (x, width) in {"gz": (0, 1400), "rviz": (520, 1400)}.items():
    if key in found:
        found[key].unmaximize()
        found[key].set_geometry(Wnck.WindowGravity.STATIC, every, x, 0, width, 1080)
if "rviz" in found:
    found["rviz"].activate(0)
print(" ".join(str(found[k].get_xid()) for k in ("gz", "rviz") if k in found))
