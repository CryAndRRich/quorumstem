"""Role wood <tag>: uses FSCT on one GPU to find the stem points of the FI and SE trees in the table TABLE + tag. Every
point of the table gets the class of the nearest point in the original cloud. The result is one mask per tree, in the
order of the points in the table. An interrupted run continues with the next tree."""
import json
import os
import time
import zlib
from pathlib import Path

import common
import numpy as np
from scipy.spatial import cKDTree

from common import log
from config import BIN, CACHE, GPUS, WORK
from env import setup
from handoff import put_in_place
from run_table import load_table
from stem_config import FSCT, SOURCES_DENSE, WOOD, WOOD_MODEL


def table_points(tree):
    """Return the table points of a tree in the coordinates of the cloud (n, 3) and their distance from the bark (m)."""
    here = slice(tree["poff"], tree["poff"] + tree["npts"])
    height, azimuth, offset = (np.asarray(np.load(CACHE / f"pts_{name}.npy", mmap_mode="r")[here], float)
                               for name in ("h", "a", "r"))
    middle = (np.arange(tree["rows"]) + 0.5) * BIN
    bark, x, y = (np.interp(height / 1000, middle, np.asarray(
        np.load(CACHE / f"rows_{name}.npy", mmap_mode="r")[tree["off"]:tree["off"] + tree["rows"]], float))
        for name in ("rs", "fx", "fy"))
    angle = azimuth / 32768 * 2 * np.pi - np.pi
    return np.c_[x + (bark + offset) * np.cos(angle), y + (bark + offset) * np.sin(angle), height / 1000], offset


def wood_main(tag):
    os.environ["CUDA_VISIBLE_DEVICES"] = GPUS.split(":")[0]
    import torch
    from cloud import read_points
    from fsct_net import Net, segment
    setup("wood")
    torch.backends.cudnn.allow_tf32 = False
    meta, dest, start = load_table(tag), WORK / "wood", time.time()
    dest.mkdir(exist_ok=True)
    net = Net(4)
    net.load_state_dict(torch.load(common.INPUT / WOOD_MODEL / "model.pth", map_location="cpu"))
    net.to("cuda").eval()
    trees, sure = [tree for tree in meta["trees"] if tree["src"] in SOURCES_DENSE], {}
    for k, tree in enumerate(trees, 1):
        name = tree["tree"]
        note = dest / f"{name}.json"
        if not note.exists():
            cloud = read_points(Path(meta["root"]) / f"{name}.laz")[0]
            label = segment(cloud, net, "cuda", np.random.default_rng(zlib.crc32(name.encode())))[0]
            points, offset = table_points(tree)
            gap, nearest = cKDTree(cloud).query(points, workers=16)
            assert np.quantile(gap, 0.99) < 0.005, f"{name}: the table's points are not in the cloud"
            stem = label[nearest] == FSCT["stem"]
            np.save(dest / f"{name}.npy", stem)
            bark = (np.abs(offset) <= FSCT["near"]) & (points[:, 2] < tree["crown"])
            note.write_text(json.dumps(float(stem[bark].mean()) if bark.any() else 1.0))
            log(f"{k}/{len(trees)} {name}: {stem.mean():.0%} of the points are stem")
        sure[name] = json.loads(note.read_text())
    log(f"{len(trees)} trees in {(time.time() - start) / 60:.0f} min; less than 80 % of the bark below the crown is "
        f"called stem in {[name for name, share in sure.items() if share < 0.8]}")
    (dest / "meta.json").write_text(json.dumps({"key": meta["key"]}))
    put_in_place(dest, WOOD + tag)
