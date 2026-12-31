"""Corrects the stem axis of the pines among the additional clouds. Their raw clouds are downloaded again, processed by
realign.py and merged into a copy of the table."""
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from common import log
from external import load_cloud, zero_radiometry
from merge import merge
from outside_clouds import fetch, outside_clouds
from realign import build

CROWN = 1.0  # shortest crown (m) of a pine that is corrected, since only the axis inside the crown changes


def fetch_named(raw, names):
    """Download the clouds with the given names. Returns {name: random seed of its frame}."""
    archives = outside_clouds()
    seeds = {cloud[0]: place for place, cloud in enumerate(sum(archives, []))}
    assert names <= set(seeds), f"not in the archives: {sorted(names - set(seeds))[:5]}"
    with ThreadPoolExecutor(len(archives)) as pool:
        list(pool.map(lambda clouds: fetch([cloud for cloud in clouds if cloud[0] in names], raw), archives))
    return {name: seeds[name] for name in names}


def build_pines(path, work, dest):
    """Build the table of the additional clouds with corrected pines in `dest`. The raw clouds and intermediate files
    are stored in `work`."""
    trees = [tree for tree in json.loads((path / "meta.json").read_text())["trees"]
             if tree["src"] == "FI" and tree["top"] - tree["crown"] >= CROWN]
    raw = work / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    started = time.time()
    seeds = fetch_named(raw, {tree["tree"] for tree in trees})
    log(f"{len(seeds)} pines on disk ({sum(file.stat().st_size for file in raw.iterdir()) / 2**30:.2f} GB) after "
        f"{time.time() - started:.0f} s")
    clouds = {tree["tree"]: (load_cloud, {**tree, "path": str(raw / f"{tree['tree']}.laz")}, seeds[tree["tree"]])
              for tree in trees}
    moved = work / "pines"
    shutil.rmtree(moved, ignore_errors=True)
    build(path, clouds, None, trees, moved)
    zero_radiometry(moved, json.loads((moved / "meta.json").read_text())["trees"])
    merge(path, moved, dest)
    log(f"{dest}: {len(trees)} pines moved, {time.time() - started:.0f} s")
