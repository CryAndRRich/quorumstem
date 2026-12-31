"""Builds the table of the additional training clouds (outside_clouds.py) with the same code as the FOR-wood table
(data.py). Clouds that show a FOR-wood tree are left out. Heights are measured from the ground: SYSSIFOSS gives the
ground elevation, for FOR-species20K the lowest point is used. Clouds without intensity and returns get intensity zero
and single returns."""
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import outside_clouds
import remote_zip
from cloud import read_points
from common import find_data, log
from config import EXT
from data import cache_key, grid_tree, progress, row_features, write_table

PRINTS = []  # fingerprints of the FOR-wood trees; filled before the worker processes start


def ext_source(platform, genus):
    """Return the FOR-wood source that an additional cloud is similar to: NO for drone scans, FI for pines and SE for
    spruces scanned from the ground."""
    return "NO" if platform.startswith("ULS") else ("FI" if genus == "Pinus" else "SE")


def load_cloud(entry):
    """Load a cloud with heights from the ground, intensity and returns. Clouds with more than EXT['max_pts'] points are
    sampled at random, with the name of the cloud as the seed."""
    xyz, inten, ret, nret = read_points(entry["path"])
    if not entry["radio"]:
        inten, ret, nret = np.zeros(len(xyz)), np.ones(len(xyz), np.int16), np.ones(len(xyz), np.int16)
    base = entry["ground"] if entry["ground"] is not None else xyz[:, 2].min()
    keep = xyz[:, 2] >= base - EXT["below"]
    if keep.sum() > EXT["max_pts"]:
        rng = np.random.default_rng(int.from_bytes(entry["name"].encode()[-8:], "little"))
        keep[np.nonzero(keep)[0][rng.permutation(keep.sum())[EXT["max_pts"]:]]] = False
    xyz = xyz[keep]
    xyz[:, 2] = np.maximum(xyz[:, 2] - base, 0.0)
    return xyz, inten[keep], ret[keep], nret[keep]


def fingerprint(xyz, rng, count):
    """Return the tree height and `count` random points relative to the stem base, to recognise the same tree in another
    data set."""
    floor = xyz[:, 2].min()
    base = xyz[xyz[:, 2] < floor + 2.0, :2].mean(0)
    points = xyz[rng.permutation(len(xyz))[:count]] - [base[0], base[1], floor]
    return float(xyz[:, 2].max() - floor), points


def forwood_prints():
    """Return the fingerprints of the 253 FOR-wood clouds."""
    rng = np.random.default_rng(0)
    return [fingerprint(read_points(path)[0], rng, EXT["print_n"]) for path in sorted(find_data().glob("*.laz"))]


def is_forwood(xyz):
    """Check whether a cloud shows a FOR-wood tree: the heights must be closer than EXT['dup_h'] and the median distance
    between nearest points below EXT['dup_d']."""
    height, points = fingerprint(xyz, np.random.default_rng(1), EXT["print_n"] // 10)
    return any(np.median(cKDTree(known).query(points)[0]) < EXT["dup_d"] for known_height, known in PRINTS
               if abs(height - known_height) < EXT["dup_h"])


def outside_task(task):
    """Process one cloud and write its grids. Returns its table entry and its frame, or None as the frame if it is a
    FOR-wood tree or cannot be processed. The downloaded file is deleted after reading to save disk space."""
    entry, seed, out_dir = task
    xyz, inten, ret, nret = load_cloud(entry)
    os.remove(entry["path"])
    if len(xyz) < EXT["min_pts"] or is_forwood(xyz):
        return entry, None
    try:
        info, frame = grid_tree(xyz, inten, ret, nret, seed, out_dir, entry["name"])
    except Exception as error:  # clouds that cannot be processed are skipped and counted
        return {**entry, "error": repr(error)[:200]}, None
    return {**entry, **info}, frame


def download(raw):
    """Download all additional clouds. Returns a list of [information about the cloud, path], in the order of
    outside_clouds."""
    scanned, species = outside_clouds.outside_clouds()
    outside_clouds.fetch(scanned, raw)
    outside_clouds.stream(species, raw)
    grounds = {url_entry: outside_clouds.ground_elevation(*url_entry)
               for url_entry in dict.fromkeys((url, known["ground"]) for _, url, _, known in scanned)}
    return [{"name": name, "path": str(raw / f"{name}.laz"), **known, "ground": grounds.get((url, known["ground"]))}
            for name, url, _, known in scanned + species]


def build_external(dest):
    """Build the table of the additional clouds in the folder dest."""
    raw = dest.parent / f"{dest.name}_raw"
    raw.mkdir(parents=True, exist_ok=True)
    (dest / "trees").mkdir(parents=True, exist_ok=True)
    clouds = download(raw)
    PRINTS[:] = forwood_prints()
    log(f"{len(clouds)} outside clouds on disk")
    entries, frames, known, failed, started = [], {}, [], [], time.time()
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        tasks = [(entry, seed, dest / "trees") for seed, entry in enumerate(clouds)]
        for count, (entry, frame) in enumerate(pool.imap_unordered(outside_task, tasks), 1):
            if frame is not None:
                entries.append(entry)
                frames[entry["name"]] = frame
            else:
                (failed if "error" in entry else known).append(entry["name"])
            progress(count, len(tasks), started, "outside clouds: FOR-wood check, stem frame, cylinder grids")
    entries.sort(key=lambda entry: entry["name"])
    rows = []
    for entry in entries:
        entry.update(tree=entry["name"], kind="ext", src=ext_source(entry["platform"], entry["genus"]), split="ext",
                     fold=-1, labelled=False)
        rows.append(row_features(entry, frames[entry["name"]]))
    for entry in entries:  # write_table needs a value per source, so clouds without intensity get the median
        if not entry["radio"]:
            same = [other["iq"] for other in entries if other["radio"] and other["src"] == entry["src"]]
            entry["iq"] = np.median(same or [[0.0, 1.0]], 0).tolist()
    write_table(dest, entries, rows)
    zero_radiometry(dest, entries)
    log(f"outside table: {len(entries)} clouds ({sum(entry['radio'] for entry in entries)} with radiometry), "
        f"{len(known)} FOR-wood trees left out {known[:10]}, {len(failed)} without a frame {failed[:10]}; by source "
        + ", ".join(f"{source} {sum(entry['src'] == source for entry in entries)}" for source in ("FI", "NO", "SE")))
    meta = {"key": ext_key(), "trees": entries, "dropped": known, "failed": failed}
    (dest / "meta.json").write_text(json.dumps(meta))


def zero_radiometry(dest, entries):
    """Set the intensity to zero and the returns to single for clouds that have neither."""
    grids = [np.load(dest / f"{name}.npy", mmap_mode="r+") for name in ("vint", "vlate")]
    points = {name: np.load(dest / f"pts_{name}.npy", mmap_mode="r+") for name in ("i", "ret", "nret")}
    for entry in entries:
        if entry["radio"]:
            continue
        for grid in grids:
            grid[entry["off"]:entry["off"] + entry["rows"]] = 0
        part = slice(entry["poff"], entry["poff"] + entry["npts"])
        points["i"][part], points["ret"][part], points["nret"][part] = 0, 1, 1
    for array in (*grids, *points.values()):
        array.flush()


def ext_key():
    """Return a hash of the code and the constants that determine the table of the additional clouds."""
    text = "".join(Path(module).read_text() for module in (__file__, outside_clouds.__file__, remote_zip.__file__))
    return hashlib.sha256((cache_key() + text + repr(EXT)).encode()).hexdigest()[:16]
