"""Loads the table for a run: checks its key, links it into the work folder and assigns the folds of the NO trees by
plot."""
import json
import os
import shutil

import common
from common import find_data, log
from config import CACHE, EXCLUDE, N_FOLDS, TABLE


def input_table(name, key):
    """Return the folder of a table in input/. Its key must match the current code."""
    folder = common.INPUT / name
    found = json.loads((folder / "meta.json").read_text())["key"]
    assert found == key, f"{folder} was built by other code: its key is {found}, not {key}"
    return folder


def load_table(tag):
    """Link the table TABLE + tag into CACHE and return its metadata, without the trees in EXCLUDE and with the folds of
    the NO trees assigned by plot."""
    from data import cache_key
    folder = input_table(TABLE + tag, cache_key() + tag)
    if not (CACHE / "meta.json").exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        meta = json.loads((folder / "meta.json").read_text())
        meta["root"] = str(find_data())
        meta["trees"] = [tree for tree in meta["trees"] if tree["tree"] not in EXCLUDE]
        plot_folds(meta["trees"])
        for file in folder.iterdir():
            if file.name != "meta.json":
                (CACHE / file.name).unlink(missing_ok=True)
                os.link(file, CACHE / file.name)
        (CACHE / "meta.part").write_text(json.dumps(meta))
        shutil.move(CACHE / "meta.part", CACHE / "meta.json")
        log(f"table {meta['key']} linked from {folder}")
    meta = json.loads((CACHE / "meta.json").read_text())
    assert meta["key"] == cache_key() + tag, f"{CACHE} holds the table {meta['key']}: remove it"
    return meta


def plot_folds(trees):
    """Assign the NO trees to folds so that all trees of a plot are in the same fold. The largest plots are assigned
    first, each to the fold with the fewest trees."""
    plots, size = {}, [0] * N_FOLDS
    for tree in trees:
        if tree["src"] == "NO" and tree["labelled"]:
            plots.setdefault(tree["tree"].split("_")[0], []).append(tree)
    for plot in sorted(plots, key=lambda plot: (-len(plots[plot]), plot)):
        fold = min(range(N_FOLDS), key=lambda k: (size[k], k))
        size[fold] += len(plots[plot])
        for tree in plots[plot]:
            tree["fold"] = fold


def copy_shares(trees, tree):
    """Return the shares of points to keep so that a labelled NO tree becomes as sparse as each of the NO test trees,
    sparsest first."""
    density = sorted(other["density"] for other in trees if other["src"] == "NO" and not other["labelled"])
    return [min(1.0, value / tree["density"]) for value in density]
