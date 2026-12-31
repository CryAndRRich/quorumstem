"""StemTable: the 253 FOR-wood trees unrolled around their stems, with training targets for the 189 labelled trees. A
table folder contains three grids of cells (rows, AZ, NR): counts.npy, vint.npy (intensity) and vlate.npy (later
returns); two arrays per row and sector: relief.npy and origin.npy (branch origins); the points near the stem, sorted by
tree and height: pts_<key>.npy, with pts_ptr.npy as the index of the first point of each row; features and targets of
every row: rows_<key>.npy; and meta.json with one entry per tree. A table that was built by different code is rejected
(cache_key)."""
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label

import cloud
import common
import config
import frame as frame_code
from cloud import axis_fit, bark_grid, read_points, relief_origin, tree_points
from common import SOURCES, find_data, log, source
from config import AXIS_DENSE, AZ, AZ_OFF, BIN, FRAME, HEAT_SIGMA, N_FOLDS, NR, TOL
from frame import fit_frame
from table_report import report_table

GRIDS = {"counts": ("c", np.uint8, (AZ, NR)), "vint": ("i", np.uint8, (AZ, NR)), "vlate": ("l", np.uint8, (AZ, NR)),
         "relief": ("r", np.int8, (AZ,)), "origin": ("o", np.uint8, (AZ,))}
ROW_FEATS = ("rs", "cov", "sup", "above", "fx", "fy")
ROW_TARGETS = {"heat": np.float32, "wmask": bool, "wcount": np.int16, "azlab": np.int8}
POINT_KEYS = {"h": np.int32, "a": np.int16, "r": np.float16, "i": np.uint8, "ret": np.uint8, "nret": np.uint8}


def labels(root):
    """Read the labels. Returns the whorl heights, the XY positions of the whorls and the stem rows (Z, D, X, Y) of each
    labelled tree. Stem rows without Z or D are dropped."""
    branch_rows = pd.read_csv(root / "branch_references.csv", dtype={"TreeID": str})
    stem_rows = pd.read_csv(root / "stem_references.csv", dtype={"TreeID": str}).dropna(subset=["Z", "D"])
    branches = {tree: rows.sort_values("Z") for tree, rows in branch_rows.groupby("TreeID")}
    whorls = {tree: rows["Z"].to_numpy(float) for tree, rows in branches.items()}
    places = {tree: rows[["X", "Y"]].to_numpy(float) for tree, rows in branches.items()}
    stems = {tree: rows.sort_values("Z")[["Z", "D", "X", "Y"]].to_numpy(float)
             for tree, rows in stem_rows.groupby("TreeID")}
    assert set(whorls) == set(stems) and len(whorls) == 189, (len(whorls), len(stems))
    return whorls, places, stems


def trunks(xyz, middle):
    """Find trunk candidates at breast height: connected cells of 5 cm with at least 5 points between 1.2 and 1.4 m.
    Returns the three largest as (x, y, points, distance to `middle`)."""
    slab = xyz[(xyz[:, 2] >= 1.2) & (xyz[:, 2] < 1.4), :2]
    if len(slab) < 5:
        return []
    cells = ((slab - slab.min(0)) / 0.05).astype(int)
    counts = np.zeros(cells.max(0) + 1, int)
    np.add.at(counts, (cells[:, 0], cells[:, 1]), 1)
    parts, found = label(counts >= 5)[0][cells[:, 0], cells[:, 1]], []
    for part in range(1, parts.max() + 1):
        points = slab[parts == part]
        place = points.mean(0)
        found.append([float(place[0]), float(place[1]), len(points), float(np.hypot(*(place - middle)))])
    return sorted(found, key=lambda trunk: -trunk[2])[:3]


def grid_tree(xyz, inten, ret, nret, seed, out_dir, name):
    """Process one cloud: fit the coarse axis and the stem frame, and save the grids and points to out_dir. Returns the
    table entry of the tree and its frame."""
    height = xyz[:, 2]
    top = float(height.max())
    density = len(xyz) / max(top, 1.0)
    dense = density > AXIS_DENSE
    coef = axis_fit(xyz, dense)
    frame = fit_frame(xyz, coef, dense, np.random.default_rng(seed))
    centre = np.column_stack([np.interp(height, frame["z"], frame["x"]), np.interp(height, frame["z"], frame["y"])])
    bark = np.interp(height, frame["z"], frame["r"])
    grids = dict(zip(("counts", "vint", "vlate"), bark_grid(xyz, inten, ret, centre, bark, top)))
    grids.update(zip(("relief", "origin"), relief_origin(xyz, centre, bark, top)))
    for key, (suffix, _, _) in GRIDS.items():
        np.save(out_dir / f"{name}_{suffix}.npy", grids[key])
    points, quantiles = tree_points(xyz, inten, ret, nret, centre, bark, top)
    for key, values in points.items():
        np.save(out_dir / f"{name}_p{key}.npy", values)
    breast = float(np.interp(1.3, frame["z"], frame["x"])), float(np.interp(1.3, frame["z"], frame["y"]))
    info = {"tree": name, "n": len(xyz), "top": top, "rows": len(grids["counts"]), "coef": coef.tolist(),
            "dense": bool(dense), "crown": frame["crown"], "density": density, "late": float((ret > 1).mean()),
            "npts": len(points["h"]), "iq": quantiles, "trunks": trunks(xyz, breast)}
    return info, {key: frame[key] for key in ("z", "x", "y", "r", "n", "cov")}


def row_heights(info):
    """Return the height of the middle of every row of a tree (m)."""
    return (np.arange(info["rows"]) + 0.5) * BIN


def row_features(info, frame):
    """Return the features of every row: bark radius (m), coverage and point support of the nearest slab, whether the
    row is above the crown base, and the stem centre."""
    height = row_heights(info)
    slab = np.clip(np.round((height - frame["z"][0]) / FRAME["slab"]).astype(int), 0, len(frame["z"]) - 1)
    values = {"rs": np.interp(height, frame["z"], frame["r"]), "cov": frame["cov"][slab],
              "sup": np.log1p(frame["n"][slab]) / 8, "above": height > info["crown"],
              "fx": np.interp(height, frame["z"], frame["x"]), "fy": np.interp(height, frame["z"], frame["y"])}
    return {key: array.astype(np.float32) for key, array in values.items()}


def row_targets(info, frame, whorls, places, stem):
    """Return the targets of every row: number of whorls, Gaussian heat around the whorls, a mask of the rows up to the
    top label, and the azimuth sector of the labelled branch (-1 if its position does not lie on the bark)."""
    height = row_heights(info)
    out = {key: np.zeros(len(height), kind) for key, kind in ROW_TARGETS.items()}
    out["azlab"][:] = -1
    whorl_rows = np.clip(np.floor(whorls / BIN).astype(int), 0, len(height) - 1)
    np.add.at(out["wcount"], whorl_rows, 1)
    apart = ((height[:, None] - whorls[None, :]) ** 2).min(1)
    out["heat"][:] = np.exp(-apart / (2 * HEAT_SIGMA[info["src"]] ** 2))
    out["wmask"][:] = height <= whorls.max() + TOL
    stem_x, stem_y, radius = (np.interp(whorls, stem[:, 0], row) for row in (stem[:, 2], stem[:, 3], stem[:, 1] / 2))
    reach = np.hypot(places[:, 0] - stem_x, places[:, 1] - stem_y) / np.maximum(radius, 1e-3)
    centre_x, centre_y = (np.interp(whorls, frame["z"], frame[key]) for key in ("x", "y"))
    angle = np.arctan2(places[:, 1] - centre_y, places[:, 0] - centre_x) + np.pi
    azimuth = (angle * (AZ / (2 * np.pi))).astype(int) % AZ
    use = (reach >= AZ_OFF[0]) & (reach <= AZ_OFF[1]) & (whorls >= stem[0, 0]) & (whorls <= stem[-1, 0])
    out["azlab"][whorl_rows[use]] = azimuth[use]
    return out


def tree_task(task):
    tree, path, seed, out_dir = task
    return grid_tree(*read_points(path), seed, out_dir, tree)


def write_grids(dest, entries, rows):
    """Join the grids of all trees into one array each and delete the files of the single trees."""
    for key, (suffix, kind, shape) in GRIDS.items():
        grid = np.lib.format.open_memmap(dest / f"{key}.npy", "w+", kind, (rows, *shape))
        for entry in entries:
            path = dest / "trees" / f"{entry['tree']}_{suffix}.npy"
            grid[entry["off"]:entry["off"] + entry["rows"]] = np.load(path)
            path.unlink()
        grid.flush()


def write_points(dest, entries, rows, points, scale):
    """Join the points of all trees into one array per key, write the index of the first point of every row, and delete
    the files of the single trees."""
    first = np.zeros(rows + 1, np.int64)
    for key, kind in POINT_KEYS.items():
        table = np.lib.format.open_memmap(dest / f"pts_{key}.npy", "w+", kind, (points,))
        for entry in entries:
            path = dest / "trees" / f"{entry['tree']}_p{key}.npy"
            values = np.load(path)
            if key == "i":
                low, high = scale[entry["src"]]
                values = np.round(np.clip((values - low) / max(high - low, 1e-6), 0, 1) * 255)
            if key == "h":  # the points are sorted by height
                row = np.clip(values // int(round(BIN * 1000)), 0, entry["rows"] - 1)
                first[entry["off"] + 1:entry["off"] + entry["rows"] + 1] = entry["poff"] + np.cumsum(
                    np.bincount(row, minlength=entry["rows"]))
            table[entry["poff"]:entry["poff"] + entry["npts"]] = values.astype(kind)
            path.unlink()
        table.flush()
    assert first[-1] == points and (np.diff(first) >= 0).all()
    np.save(dest / "pts_ptr.npy", first)


def write_table(dest, entries, rows):
    """Write the complete table folder from the files of the single trees. Point intensity is scaled to uint8 per
    source."""
    n_rows = n_points = 0
    for entry in entries:
        entry["off"], entry["poff"] = n_rows, n_points
        n_rows += entry["rows"]
        n_points += entry["npts"]
    scale = {name: np.median([entry["iq"] for entry in entries if entry["src"] == name], 0)
             for name in sorted({entry["src"] for entry in entries})}
    write_grids(dest, entries, n_rows)
    write_points(dest, entries, n_rows, n_points, scale)
    arrays = {key: np.zeros(n_rows, kind) for key, kind in (dict.fromkeys(ROW_FEATS, np.float32) | ROW_TARGETS).items()}
    arrays["azlab"][:] = -1
    for entry, row in zip(entries, rows):
        for key, values in row.items():
            arrays[key][entry["off"]:entry["off"] + entry["rows"]] = values
    for key, values in arrays.items():
        np.save(dest / f"rows_{key}.npy", values)
    shutil.rmtree(dest / "trees")  # includes files of trees that failed later
    log(f"table {dest}: {len(entries)} trees, {n_rows} rows, {n_points / 1e6:.1f} M points; intensity scale (log1p) "
        + ", ".join(f"{name} {low:.2f}..{high:.2f}" for name, (low, high) in scale.items()))


def make_folds(trees):
    """Assign the trees to folds at random within each source. Returns {tree: fold}."""
    rng, folds = np.random.default_rng(0), {}
    for name in SOURCES:
        drawn = sorted(tree for tree in trees if source(tree) == name)
        rng.shuffle(drawn)
        folds.update({tree: place % N_FOLDS for place, tree in enumerate(drawn)})
    return folds


def progress(done, total, started, what):
    if done % 25 == 0 or done == total:
        spent = time.time() - started
        log(f"{what}: {done}/{total} trees, {spent:.0f} s, ETA {spent / done * (total - done):.0f} s")


def cache_key():
    """Return a hash of the code and the constants that determine the table."""
    modules = (cloud, common, frame_code, sys.modules[__name__])
    names = sorted(name for name in vars(config) if name.isupper() and any(hasattr(one, name) for one in modules))
    text = [Path(one.__file__).read_text() for one in modules] + [f"{name}={getattr(config, name)!r}" for name in names]
    return hashlib.sha256("\n".join(text).encode()).hexdigest()[:16]


def build_table(dest):
    """Build the table of all 253 trees in the folder dest."""
    root = find_data()
    whorls, places, stems = labels(root)
    files = sorted(root.glob("*.laz"), key=lambda path: -path.stat().st_size)
    trees = {path.stem for path in files}
    assert set(whorls) <= trees and len(trees) - len(whorls) == 64, "expected 189 labelled + 64 test trees"
    (dest / "trees").mkdir(parents=True, exist_ok=True)
    infos, frames, started = {}, {}, time.time()
    sys.stdout.flush()
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        tasks = [(path.stem, str(path), seed, dest / "trees") for seed, path in enumerate(files)]
        for done, (info, frame) in enumerate(pool.imap_unordered(tree_task, tasks), 1):
            infos[info["tree"]], frames[info["tree"]] = info, frame
            progress(done, len(files), started, "stem frame + cylinder grids")
    folds = make_folds(whorls)
    entries, rows = [], []
    for tree in sorted(whorls) + sorted(trees - set(whorls)):
        labelled = tree in whorls
        entry = {**infos[tree], "kind": "comp", "src": source(tree), "split": "train" if labelled else "test",
                 "fold": folds.get(tree, -1), "labelled": labelled}
        row = row_features(entry, frames[tree])
        if labelled:
            row.update(row_targets(entry, frames[tree], whorls[tree], places[tree], stems[tree]))
        entries.append(entry)
        rows.append(row)
    write_table(dest, entries, rows)
    report_table(entries, frames, stems, rows)
    (dest / "meta.json").write_text(json.dumps({"root": str(root), "key": cache_key(), "trees": entries}))
