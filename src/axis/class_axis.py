"""ClassAxis: computes the stem axis of NO trees from the points that the data provider classified as stem. The axis is
the median position per slice, smoothed along the height. These clouds have only a few dozen points per metre, which is
too few for CrownPath."""
import laspy
import numpy as np

from frame import whittaker
from stem_config import CLASS_AXIS


def class_shift(laz, frame, top):
    """Return the shift (slabs, 2; m) from the axis of the frame to the points of the stem class. Above the highest
    slice the last shift is kept."""
    las = laspy.read(laz)
    points = np.column_stack([las.x, las.y, las.z]).astype(float)[np.asarray(las.classification) == CLASS_AXIS["class"]]
    points = points[np.argsort(points[:, 2])]
    middle, half = np.arange(CLASS_AXIS["step"], top, CLASS_AXIS["step"]), CLASS_AXIS["slice"] / 2
    centre, weight = np.zeros((len(middle), 2)), np.zeros(len(middle))
    for i, height in enumerate(middle):
        first, last = np.searchsorted(points[:, 2], [height - half, height + half])
        if last - first >= CLASS_AXIS["min"]:
            centre[i], weight[i] = np.median(points[first:last, :2], 0), np.sqrt(last - first)
    held = middle[weight > 0]
    assert len(held) >= CLASS_AXIS["slices"], f"{laz}: only {len(held)} slices hold the stem class"
    at = np.minimum(frame["z"], held[-1])
    return np.column_stack([np.interp(at, middle, whittaker(centre[:, j], weight, CLASS_AXIS["smooth"]))
                            - np.interp(at, frame["z"], frame[k]) for j, k in enumerate("xy")])
