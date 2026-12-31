"""RingLine: takes the axis of an SE tree from the rings of bark points that PathStem follows from slice to slice
(ground_axis.py), if this line and the axis of the stem frame clearly part. The frame can leave the stem of a leaning or
curved SE tree. Where both lines agree, and for the trees of FI, the axis stays as it is."""
import numpy as np

from axis_forms import AXIS_FORMS
from ground_axis import ground_axis
from slab_rings import SlabRings
from stem_config import RING_LINE


def ring_line(xyz, frame, top):
    """Return x, y and radius of the axis at the heights of the frame, or None if the lines do not part. Below the first
    ring the frame is kept. top: height of the tree (m)."""
    origin = np.floor(xyz[:, :2].mean(0))  # float32 is too coarse for map coordinates
    points = np.column_stack([xyz[:, :2] - origin, xyz[:, 2]]).astype(np.float32)
    points = points[np.argsort(points[:, 2], kind="stable")]
    axis = ground_axis(points, SlabRings(points), AXIS_FORMS[0])
    above = frame["z"] >= axis["heights"][0]
    x, y, radius = (np.where(above, np.interp(frame["z"], axis["heights"], values) + start, frame[name])
                    for name, values, start in zip("xyr", axis["line"].T, (*origin, 0)))
    apart = np.hypot(x - frame["x"], y - frame["y"])[frame["z"] < RING_LINE["top"] * top] > RING_LINE["apart"]
    return (x, y, radius) if apart.mean() >= RING_LINE["share"] else None
