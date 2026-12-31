"""Features of the crown for the stem regression. The cross-section of a stem grows with the amount of foliage above it,
so the features include the crown radius, the crown volume above, and the age of the tree at every height, counted from
the whorls found by MetreNet."""
import numpy as np

from stem_config import CROWN


def crown_task(task):
    """Compute the crown features of a tree every CROWN["step"] m. zs: heights; crown_r: distance within which 90 % of
    the points beyond the bark lie; crown_v: root of the crown volume above; age: number of whorls above; internode:
    median distance of the six nearest whorls. The last two are NaN with fewer than seven whorls. Returns (tree,
    features)."""
    t, cache, whorls = task
    sl, step = slice(t["poff"], t["poff"] + t["npts"]), CROWN["step"]
    h = np.asarray(np.load(cache / "pts_h.npy", mmap_mode="r")[sl]) / 1000
    r = np.asarray(np.load(cache / "pts_r.npy", mmap_mode="r")[sl], float)
    zs = np.arange(step / 2, t["top"], step)
    slab, out = np.clip((h / step).astype(int), 0, len(zs) - 1), r > CROWN["bark"]
    order = np.argsort(slab[out], kind="stable")
    parts = np.split(r[out][order], np.searchsorted(slab[out][order], np.arange(1, len(zs))))
    radius = np.array([np.percentile(q, 90) if len(q) > 20 else 0.0 for q in parts])
    col = {"zs": zs, "crown_r": radius, "crown_v": np.sqrt(np.cumsum((radius ** 2)[::-1])[::-1] * step * np.pi)}
    col["age"], col["internode"] = np.full(len(zs), np.nan), np.full(len(zs), np.nan)
    if len(whorls) > 6:
        col["age"] = (whorls > zs[:, None]).sum(1) + (t["top"] - whorls[-1]) / np.median(np.diff(whorls))
        six = np.sort(whorls[np.argsort(np.abs(whorls - zs[:, None]), axis=1)[:, :6]], axis=1)
        col["internode"] = np.median(np.diff(six, axis=1), axis=1)
    return t["tree"], col


def crown_columns(shape, z, taper):
    """Return the crown and ring path features at heights z (m), including the taper diameter (cm) relative to them.
    shape: (crown features, ring path or None)."""
    col, path = shape
    x = {k: np.interp(z, col["zs"], v) for k, v in col.items() if k != "zs"}
    x["taper_v"] = taper / np.maximum(x["crown_v"], 0.05)
    x["taper_age"] = taper / np.maximum(x["age"], 1)
    x["path"] = np.interp(z, *path) if path else np.full(len(z), np.nan)
    x["path_minus_taper"] = x["path"] - taper
    return x
