"""Replaces some trees of a table by their versions with a corrected axis. The rows of all trees stay the same."""
import json

import numpy as np

from data import GRIDS, POINT_KEYS, ROW_FEATS, ROW_TARGETS


def merge(path, moved, dest):
    """Merge the table in `path` with the corrected trees in `moved` and write the result to `dest`. The new table gets
    the key of `moved`."""
    dest.mkdir(parents=True)
    old, new = (json.loads((d / "meta.json").read_text()) for d in (path, moved))
    by = {t["tree"]: t for t in new["trees"]}
    for k in (*GRIDS, *(f"rows_{r}" for r in (*ROW_FEATS, *ROW_TARGETS))):
        v, u = np.array(np.load(path / f"{k}.npy", mmap_mode="r")), np.load(moved / f"{k}.npy", mmap_mode="r")
        for t in (t for t in old["trees"] if t["tree"] in by):
            m = by[t["tree"]]
            assert m["rows"] == t["rows"], t["tree"]
            v[t["off"]:t["off"] + t["rows"]] = u[m["off"]:m["off"] + m["rows"]]
        np.save(dest / f"{k}.npy", v)
    parts, trees, poff = [], [], 0
    for t in old["trees"]:
        d, m = (moved, by[t["tree"]]) if t["tree"] in by else (path, t)
        parts.append((d, m))
        trees.append({**m, "off": t["off"], "poff": poff})
        poff += m["npts"]
    for k in POINT_KEYS:
        src = {d: np.load(d / f"pts_{k}.npy", mmap_mode="r") for d in (path, moved)}
        np.save(dest / f"pts_{k}.npy", np.concatenate([src[d][m["poff"]:m["poff"] + m["npts"]] for d, m in parts]))
    src = {d: np.load(d / "pts_ptr.npy") for d in (path, moved)}
    ptr = [src[d][m["off"] + 1:m["off"] + m["rows"] + 1] - m["poff"] + t["poff"] for (d, m), t in zip(parts, trees)]
    np.save(dest / "pts_ptr.npy", np.concatenate([[0], *ptr]))
    (dest / "meta.json").write_text(json.dumps({**old, "key": new["key"], "trees": trees}))
