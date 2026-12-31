"""Role stem: computes TaperStem and PathStem, averages them (TwinMean), applies NeighbourPull (NO:
StemCurve) and writes the diameters of the test trees."""
import json

import numpy as np
import pandas as pd

from common import SOURCES, find_data, log
from config import CACHE, FOLDS, NET_TAG, OUT, TABLE, used
from data import cache_key, labels
from env import setup
from neighbour_pull import moved, strength, to_curve, to_neighbours
from net_rows import NetRows
from path_stem import measure_paths, path_stem
from run_table import input_table, load_table
from stem_config import PATH_SHARE, STEM_TAG, STIFFNESS, STRAY, WOOD
from stem_metric import band_of, eval_heights, height_weights, rmse, stem_errors
from taper_stem import measure, taper_stem
from window_pick import choose, picked

WAYS = {"FI": (to_neighbours,), "NO": tuple(map(to_curve, STIFFNESS)), "SE": (to_neighbours,)}


def crown_whorls(meta, whorls):
    """Return the whorl heights (m) predicted by MetreNet alone, for the crown features. Labelled trees are predicted
    without their fold."""
    nets, out = NetRows(meta, ("metre",)), {}
    for source in SOURCES:
        out.update(picked(nets, choose(nets, whorls, source, plain=True)[0], source, plain=True))
    return out


def without_strays(stems):
    """Remove labelled rows that are far away from both neighbours."""
    out = {}
    for name, rows in stems.items():
        step = np.hypot(*np.diff(rows[:, 2:4], axis=0).T)
        apart = np.minimum(np.r_[np.inf, step], np.r_[step, np.inf]) > STRAY
        if apart.any():
            log(f"stem rows left out: {name} at {rows[apart, 0].round(2).tolist()} m")
        out[name] = rows[~apart]
    return out


def held_out(trees, stems, profiles, source):
    """Return tree -> (one way per function in WAYS, errors, weights) at the heights of the metric within the labelled
    range (m)."""
    weights, count = height_weights(trees.values(), stems, source)
    out = {}
    for name, rows in stems.items():
        if trees[name]["src"] == source:
            heights, error = eval_heights(*rows[[0, -1], 0]), stem_errors(profiles[name], rows)
            out[name] = [way(profiles[name], heights) for way in WAYS[source]], error, weights[band_of(heights)]
    return out, count


def best_way(parts):
    """Return the index of the function in WAYS and the share of the way with the lowest squared error."""
    ways, error, weight = zip(*parts)
    fits = [strength(way, error, weight) for way in zip(*ways)]
    index = int(np.argmin([square for _, square in fits]))
    return index, fits[index][0]


def smoothed(trees, stems, profiles, report):
    """Apply NeighbourPull or StemCurve with a share (and stiffness) learnt from the labelled trees of the source. The
    errors in the report use for each fold what was learnt on the other folds."""
    out, square, heights = {}, 0.0, 0
    for source in SOURCES:
        parts, count = held_out(trees, stems, profiles, source)
        before, after, weight = [], [], []
        for fold in FOLDS:
            index, share = best_way([part for name, part in parts.items() if trees[name]["fold"] != fold])
            for ways, error, own in (part for name, part in parts.items() if trees[name]["fold"] == fold):
                before.append(error), after.append(error + share * ways[index]), weight.append(own)
        index, share = best_way(parts.values())
        out.update({name: moved(profiles[name], WAYS[source][index], share)
                    for name, tree in trees.items() if tree["src"] == source})
        report[source] = {"mean_cm": 100 * rmse(before, weight), "smoothed_cm": 100 * rmse(after, weight),
                          "way": index, "share": share}
        square, heights = square + count * report[source]["smoothed_cm"] ** 2, heights + count
        log(f"{source}: mean of both {report[source]['mean_cm']:.3f} cm, moved by {share:.2f} of way {index} "
            f"{report[source]['smoothed_cm']:.3f} cm")
    report["all_cm"] = float(np.sqrt(square / heights))
    log(f"held-out RMSE at the heights of the test trees: {report['all_cm']:.3f} cm")
    return out


def twin_mean(trees, taper, path):
    """Return the mean of both profiles at the heights of the TaperStem profile."""
    out = {}
    for name, (heights, diameters) in taper.items():
        share = PATH_SHARE[trees[name]["src"]]
        out[name] = heights, (1 - share) * diameters + share * np.interp(heights, *path[name])
    return out


def stem_main():
    setup("stem")
    meta = load_table(STEM_TAG)
    trees, clouds = {tree["tree"]: tree for tree in meta["trees"]}, find_data()
    whorls, _, stems = labels(clouds)
    stems = without_strays(used(stems))
    read = measure(meta, CACHE, clouds, input_table(WOOD + STEM_TAG, meta["key"]),
                   input_table(f"{TABLE}{STEM_TAG}-axis", meta["key"] + "-axis"),
                   input_table(TABLE + NET_TAG, cache_key() + NET_TAG), crown_whorls(meta, used(whorls)))
    path = path_stem(measure_paths(clouds, meta["trees"]), meta["trees"], stems)
    report = {}
    profiles = smoothed(trees, stems, twin_mean(trees, taper_stem(meta, stems, read), path), report)
    rows = [(name, round(float(height), 4), round(float(diameter), 5)) for name, tree in trees.items()
            if not tree["labelled"] for height, diameter in zip(*profiles[name])]
    pd.DataFrame(rows, columns=["TreeID", "Z", "D"]).to_csv(OUT / "stem_references.csv", index=False)
    (OUT / "stem.json").write_text(json.dumps(report, indent=1))
