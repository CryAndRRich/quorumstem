"""Counts the points of a tree in slabs of 20 cm on a grid of 2 cm around a stem axis, for all points and for the points
that FSCT classified as stem."""
import numpy as np

from config import BIN
from stem_config import AXIS


def cloud_of(path, t, centre=None):
    """Return the table points of tree t in the coordinates of the cloud (x, y, z in m) and the row arrays fx, fy, rs.
    centre: more precise values for fx and fy, needed for clouds with map coordinates."""
    rows = {k: np.asarray(np.load(path / f"rows_{k}.npy", mmap_mode="r")[t["off"]:t["off"] + t["rows"]], float)
            for k in ("fx", "fy", "rs")}
    rows.update(centre or {})
    sl = slice(t["poff"], t["poff"] + t["npts"])
    h, a, r = (np.asarray(np.load(path / f"pts_{k}.npy", mmap_mode="r")[sl]) for k in ("h", "a", "r"))
    row = np.clip(h // int(round(BIN * 1000)), 0, t["rows"] - 1)
    th, d = a.astype(float) / 32768 * 2 * np.pi - np.pi, rows["rs"][row] + r.astype(float)
    xyz = np.column_stack([rows["fx"][row] + d * np.cos(th), rows["fy"][row] + d * np.sin(th), h / 1000])
    return xyz, rows


def slab_heights(t):
    """Return the heights of the slab centres of a tree."""
    return np.arange(AXIS["slab"] / 2, t["top"], AXIS["slab"])


def at_slabs(rows, zs):
    """Interpolate row arrays at the slab heights."""
    z = (np.arange(len(rows["fx"])) + 0.5) * BIN
    return {k: np.interp(zs, z, v) for k, v in rows.items()}


def grids(xyz, flag, zs, centre):
    """Return point counts (slabs, 2, W, W) for all points and for stem points around `centre` (slabs, 2). The axis lies
    in the middle cell."""
    w, cell = AXIS["cells"], AXIS["cell"]
    s = np.clip((xyz[:, 2] / AXIS["slab"]).astype(int), 0, len(zs) - 1)
    c = np.floor((xyz[:, :2] - centre[s]) / cell + w / 2).astype(int)
    ok = ((c >= 0) & (c < w)).all(1)
    idx = (s[ok] * w + c[ok, 0]) * w + c[ok, 1]
    size = len(zs) * w * w
    out = [np.bincount(idx, minlength=size), np.bincount(idx[flag[ok]], minlength=size)]
    return np.stack(out, 0).reshape(2, len(zs), w, w).transpose(1, 0, 2, 3).astype(np.float32)
