"""CentreTrunk: some FI clouds are 6 x 6 m cut-outs with several trees. The labelled tree always stands in the centre.
If the stem frame follows another trunk, it is fitted again to the points around the centre. All other trees keep their
frame."""
import json

import numpy as np

import data
from cloud import axis_fit
from common import log
from config import BIN
from frame import fit_frame
from stem_config import WINDOW


def off_centre(lo, hi, axis):
    """Return the distance (m) between the stem axis and the centre of the cut-out, or None if the cloud is not a
    cut-out. lo and hi are the smallest and largest XY coordinates."""
    side, slack = WINDOW["side"], WINDOW["slack"]
    if min(lo) < -0.01 or max(hi) > side + 0.01 or min(b - a for a, b in zip(lo, hi)) < side - slack:
        return None
    return float(np.hypot(*(np.asarray(axis) - side / 2)))


def centred_frame(xyz, coef, dense, rng):
    """Fit the stem frame. If its axis at 1.3 m is more than WINDOW off (m) from the centre of a cut-out, fit it again
    at the centre."""
    fr = fit_frame(xyz, coef, dense, rng)
    far = off_centre(xyz[:, :2].min(0), xyz[:, :2].max(0), [np.interp(1.3, fr["z"], fr[k]) for k in "xy"])
    if far is None or far <= WINDOW["off"]:
        return fr
    near = xyz[np.hypot(*(xyz[:, :2] - WINDOW["side"] / 2).T) < WINDOW["reach"]]
    return fit_frame(near, axis_fit(near, dense), dense, rng)


def windows_of(path, root):
    """Return (tree, distance between axis and centre in m) for all trees of a table whose clouds are cut-outs."""
    import laspy
    trees, k, far = json.loads((path / "meta.json").read_text())["trees"], int(1.3 / BIN), []
    fx, fy = (np.load(path / f"rows_{c}.npy", mmap_mode="r") for c in ("fx", "fy"))
    for t in trees:
        with laspy.open(root / f"{t['tree']}.laz") as f:
            lo, hi = f.header.mins[:2], f.header.maxs[:2]
        far.append((t, off_centre(lo, hi, (fx[t["off"] + k], fy[t["off"] + k]))))
    far = sorted((v for v in far if v[1] is not None), key=lambda v: -v[1])
    log("axis to window centre (m): " + ", ".join(f"{t['tree']} {d:.2f}" for t, d in far))
    return far


def wrong_trees(path, root):
    """Return the trees whose axis is not on the trunk in the centre."""
    return [t for t, d in windows_of(path, root) if d > WINDOW["off"]]


def regrow(task):
    """Process one tree again with the frame on the central trunk. Returns its table entry and its frame."""
    t, read, src, seed, out = task
    data.fit_frame = centred_frame  # grid_tree itself stays unchanged; each call processes one tree
    info, fr = data.grid_tree(*read(src), seed, out, t["tree"])
    log(f"{t['tree']}: axis at 1.3 m {np.interp(1.3, fr['z'], fr['x']):.2f} {np.interp(1.3, fr['z'], fr['y']):.2f}, "
        f"diameter {200 * np.interp(1.3, fr['z'], fr['r']):.1f} cm; top of its frame {fr['z'][-1]:.1f} m, of the cloud "
        f"{info['top']:.1f} m; crown base {info['crown']:.1f} m (was {t['crown']:.1f})")
    return {**t, **info}, fr
