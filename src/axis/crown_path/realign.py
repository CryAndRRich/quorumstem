"""CrownPath: corrects the stem axis inside the crown. Above the crown base the axis follows the best path through maps
of stem scores (ring.py, path.py). Below the crown base the axis stays as it is, and so does the bark radius everywhere.
For NO trees the axis follows the points of the stem class along the whole height instead (class_axis.py). An SE tree
whose axis has left the stem follows the rings of bark points (ring_line.py). The trees are then processed again with
the normal table code."""
import json
import multiprocessing as mp
import os

import numpy as np
import torch

import data
from centre import centred_frame
from class_axis import class_shift
from cloud import axis_fit, read_points
from common import log
from config import BIN, FRAME
from frame import ring_mode, whittaker
from own import pad_rows, read_own
from path import best_path, offsets
from ring import ring_score
from ring_line import ring_line
from slabs import at_slabs, cloud_of, grids, slab_heights
from stem_config import AXIS


def axis_shift(path, t, flags, centre=None):
    """Return the slab heights and the shift of the axis (slabs, 2; m), which is zero below the crown base. flags:
    folder with the masks of the stem points, or None to use all points alike; centre: see cloud_of."""
    xyz, rows = cloud_of(path, t, centre)
    flag = np.load(flags / f"{t['tree']}.npy") if flags else np.zeros(len(xyz), bool)
    zs = slab_heights(t)
    a = at_slabs(rows, zs)
    score = ring_score(grids(xyz, flag, zs, np.column_stack([a["fx"], a["fy"]])), a["rs"], stem=flags is not None)
    below = zs < t["crown"]
    c = np.arange(AXIS["cells"]) - (AXIS["cells"] - 1) / 2
    pull = torch.from_numpy((AXIS["anchor"] * np.hypot(c[:, None], c[None]) ** 2).astype(np.float32))
    cells = best_path(score - torch.from_numpy(below)[:, None, None] * pull, AXIS["step"])
    d = np.where(below[:, None], 0, offsets(score, cells, AXIS["temp"]).numpy())
    d = np.column_stack([whittaker(d[:, j], np.ones(len(d)), AXIS["smooth"]) for j in (0, 1)])
    return zs, np.where(below[:, None], 0, d)


def support(xyz, fr):
    """Return the number of points on the bark and the share of covered sectors of every slab around the axis, up to the
    last slab with enough points."""
    p = xyz[np.argsort(xyz[:, 2], kind="stable")]
    n, cov = np.zeros(len(fr["z"])), np.zeros(len(fr["z"]))
    for i in range(int(np.nonzero(fr["n"])[0][-1]) + 1):
        i0, i1 = np.searchsorted(p[:, 2], [fr["z"][i] - FRAME["slab"] / 2, fr["z"][i] + FRAME["slab"] / 2])
        q = p[i0:i1, :2] - (fr["x"][i], fr["y"][i])
        d, r = np.hypot(*q.T), fr["r"][i]
        ring = (d > 0.6 * r - 0.01) & (d < 1.4 * r + 0.02)
        if ring.sum() < FRAME["min_inl"]:
            continue
        loc = ring_mode(d[ring], r)
        near = ring & (np.abs(d - loc) < max(FRAME["mode_tol"], FRAME["mode_rel"] * loc))
        n[i] = near.sum()
        cov[i] = len(np.unique((np.arctan2(q[near, 1], q[near, 0]) + np.pi) // (2 * np.pi / 12))) / 12
    return n, cov


def regrid(task):
    """Process one tree around its corrected axis and write its files. Returns the table entry, the frame, and the
    largest difference (m) between the frame fitted here and the one in the table, which should be 0. Clouds with map
    coordinates are processed around a local origin, because float32 is too coarse for them."""
    t, read, src, seed, path, flags, out = task
    row = {k: np.load(path / f"rows_{k}.npy", mmap_mode="r")[t["off"]:t["off"] + t["rows"]] for k in ("fx", "fy")}
    ulp = float(np.spacing(max(np.abs(v).max() for v in row.values())))
    far = ulp > 1e-3
    cloud = read(src)
    plain = cloud[0]
    seen = {"origin": np.zeros(2)}

    def moved(xyz, coef, dense, rng):
        fr = centred_frame(plain, coef if xyz is plain else axis_fit(plain, dense), dense, rng)  # the old frame
        old = at_slabs(row, fr["z"])
        diff = float(max(np.abs(old["fx"] - fr["x"]).max(), np.abs(old["fy"] - fr["y"]).max()))
        seen["diff"] = max(diff - ulp, 0.0) if far else diff
        centre = None
        if far:
            assert abs(fr["crown"] - t["crown"]) < 1e-6, f"{t['tree']}: crown base {fr['crown']}, table {t['crown']}"
            seen["origin"] = np.round([fr["x"][0], fr["y"][0]])
            z = (np.arange(t["rows"]) + 0.5) * BIN
            centre = {f"f{k}": np.interp(z, fr["z"], fr[k] - o) for k, o in zip("xy", seen["origin"])}
        if t["src"] == "NO":  # kept from the frame
            d = class_shift(src, fr, t["top"])
            seen["shift"] = float(np.hypot(*d.T).max())
            fr["x"], fr["y"] = fr["x"] + d[:, 0], fr["y"] + d[:, 1]
            return fr
        if t["src"] == "SE":
            line, seen["shift"] = ring_line(plain, fr, t["top"]), 0.0
            if line:
                seen["shift"] = float(np.hypot(line[0] - fr["x"], line[1] - fr["y"]).max())
                fr["x"], fr["y"], fr["r"] = line
                fr["n"], fr["cov"] = support(plain, fr)
            return fr
        zs, d = axis_shift(path, t, flags, centre)
        up = fr["z"] >= t["crown"]
        seen["shift"] = float(np.hypot(*d.T).max())
        fr["x"], fr["y"] = (fr[k] + np.interp(fr["z"], zs, d[:, j]) * up for j, k in enumerate("xy"))
        n, cov = support(xyz, fr)
        fr["n"], fr["cov"] = np.where(up, n, fr["n"]), np.where(up, cov, fr["cov"])
        return fr

    data.fit_frame = moved  # grid_tree itself stays unchanged but uses the corrected frame
    info, fr = data.grid_tree(*cloud, seed, out, t["tree"])
    info = pad_rows(out, info, t["rows"])
    fr["x"], fr["y"] = (fr[k] - o for k, o in zip("xy", seen["origin"]))
    return {**t, **info}, fr, seen["shift"], seen["diff"]


def competition_clouds(root, axis=None):
    """Return {tree: (read function, its argument, random seed)} for the FOR-wood clouds. axis: table with the corrected
    axes, needed for trees whose neighbours are removed (own.py)."""
    files = sorted(root.glob("*.laz"), key=lambda f: -f.stat().st_size)
    if axis is None:
        return {f.stem: (read_points, str(f), i) for i, f in enumerate(files)}
    x, y = (np.load(axis / f"rows_{k}.npy") for k in ("fx", "fy"))
    at = {t["tree"]: slice(t["off"], t["off"] + t["rows"])
          for t in json.loads((axis / "meta.json").read_text())["trees"]}
    return {f.stem: (read_own, (str(f), [(np.arange(len(x[at[f.stem]])) + 0.5) * BIN, x[at[f.stem]], y[at[f.stem]]]), i)
            for i, f in enumerate(files) if f.stem in at}


def assemble(dest, meta, res, root, key):
    """Write the new table to dest from the files of the single trees. meta: metadata of the old table; res: list of
    (new values, frame). Order, folds and intensity scale stay the same."""
    refs, lxy, stems = data.labels(root) if root else ({}, {}, {})
    own = {t["tree"]: t["iq"] for t in meta["trees"]}
    iq = {s: np.median([t["iq"] for t in meta["trees"] if t["src"] == s], 0).tolist()
          for s in {e["src"] for e, _ in res}}
    entries, rows = [], []
    for e, fr in res:
        n = e["tree"]
        e["iq"] = iq[e["src"]]
        r = data.row_features(e, fr)
        if e["labelled"]:
            r.update(data.row_targets(e, fr, refs[n], lxy[n], stems[n]))
        entries.append(e)
        rows.append(r)
    data.write_table(dest, entries, rows)
    for e in entries:  # tables derived from this one need the same scale
        e["iq"] = own[e["tree"]]
    (dest / "meta.json").write_text(json.dumps({"root": str(root), "key": key, "trees": entries}))


def build(path, clouds, flags, trees, dest, root=None, tag="-axis"):
    """Build a table of `trees` on their corrected axes. path: the old table; clouds: see competition_clouds; root:
    folder with the labels, or None for trees without labels; tag: suffix for the key of the table."""
    (dest / "trees").mkdir(parents=True)
    meta = json.loads((path / "meta.json").read_text())
    tasks = [(t, *clouds[t["tree"]], path, flags, dest / "trees") for t in trees]
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(min(16, os.cpu_count())) as pool:
        res = pool.map(regrid, tasks, chunksize=1)
    for e, _, shift, diff in res:
        assert diff < 1e-3, f"{e['tree']}: the refitted frame is {diff:.4f} m off the table's"
        e["axis_shift"] = shift
    assemble(dest, meta, [r[:2] for r in res], root, meta["key"] + tag)
    log(f"{dest}: {len(res)} trees on the corrected axis, largest shift per tree median "
        f"{100 * np.median([r[2] for r in res]):.1f} cm; refitted frames agree within "
        f"{1000 * max(r[3] for r in res):.3f} mm")
