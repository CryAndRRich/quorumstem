"""TaperStem: fits circles in slices of 10 cm, calibrates a taper curve to the reliable ones, and corrects it with
boosted regressions. stem_config.RECIPES defines the features and regressions of each source. FI: mean of three
regressions and RadiusNet, moved towards the radius that all displaced scans share. NO: a taper curve of the size
predicted by no_size.py, combined with a regression. SE: the corrected taper curve."""
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from common import SOURCES, log
from config import BIN, FOLDS, HANDOFF, fold_name
from crown import crown_task
from joint import scan_model
from no_size import predict_sizes, whole_size, widths
from ring_path import path_task
from runfiles import load_rows
from slices import slices_task
from stem_config import AXIS, JOINT, PROFILE, RECIPES, SOURCES_DENSE
from stem_metric import height_weights
from store import handed_on
from taper_features import features, tree_table
from taper_parts import Boosting, calibrate, falling, fit_shape

PROCESSES = 24  # every tree has its own seed, so the number of processes does not change the result
CONTEXTS = (*FOLDS, -1)


def context(tree):
    """Return the fold of a labelled tree, or -1 for a test tree. It selects the networks and regressions that did not
    see the tree."""
    return tree["fold"] if tree["labelled"] else -1


def profile_heights(tree):
    return np.append(np.arange(0.0, tree["top"], PROFILE["step"]), tree["top"])


def net_diameters(trees, table):
    """Return the diameters predicted by RadiusNet (cm) for every row: the bark radius in the table plus the predicted
    difference."""
    bark, out = np.load(table / "rows_rs.npy", mmap_mode="r"), {}
    for fold in CONTEXTS:
        for name, rows in load_rows(handed_on(HANDOFF + "radius") / "rows" / fold_name(fold)).items():
            here = slice(trees[name]["off"], trees[name]["off"] + trees[name]["rows"])
            out[name] = 2 * (100 * np.asarray(bark[here], float) + rows[-1].astype(float))
    assert set(out) == set(trees), "RadiusNet does not read every tree"
    return out


def measure(meta, cache, clouds, wood, axis, net_table, whorls):
    """Compute everything that the profiles need for all trees. cache: the stem table; clouds: folder of the laz files;
    wood: masks of the stem points; axis: the stem table on the corrected axis; net_table: the table that RadiusNet
    reads, with the same rows; whorls: tree -> whorl heights (m)."""
    trees, start = meta["trees"], time.time()
    airborne = [tree for tree in trees if tree["src"] == "NO"]
    dense = [tree for tree in trees if tree["src"] in SOURCES_DENSE]
    with mp.get_context("fork").Pool(PROCESSES) as pool:
        wooden = pool.map_async(slices_task, [(tree, cache, wood) for tree in dense], 1)
        plain = pool.map_async(slices_task, [(tree, cache, None) for tree in trees], 1)
        joint = pool.map_async(scan_model, [(tree, clouds / f"{tree['tree']}.laz", axis) for tree in trees
                                            if tree["src"] == AXIS["source"]], 1)
        crowns = pool.map_async(crown_task, [(tree, cache, whorls[tree["tree"]]) for tree in trees], 4)
        paths = pool.map_async(path_task, [(tree, cache, wood, axis, whorls[tree["tree"]]) for tree in dense], 1)
        size = pool.starmap(widths, [(clouds / f"{tree['tree']}.laz", tree["top"]) for tree in airborne])
        slices, paths = dict(plain.get()), dict(paths.get())
        out = {"slices": {False: slices, True: {**slices, **dict(wooden.get())}}, "joint": dict(joint.get()),
               "widths": {tree["tree"]: pair for tree, pair in zip(airborne, size)},
               "shapes": {name: (columns, paths.get(name)) for name, columns in crowns.get()}}
    out["net"] = net_diameters({tree["tree"]: tree for tree in trees}, net_table)
    log(f"TaperStem: measured in {time.time() - start:.0f} s; reliable slices " + ", ".join(
        f"{source} {np.mean([np.mean(slices[tree['tree']]['w'] > 0) for tree in trees if tree['src'] == source]):.0%}"
        for source in SOURCES))
    return out


def toward_joint(heights, diameters, joint):
    """Move a profile (m) towards the joint radius of the displaced scans, where a knot has enough cells."""
    good = joint["cells"] >= JOINT["cells"] if joint else np.zeros(1, bool)
    if good.sum() <= 2:
        return diameters
    gap = np.interp(heights, joint["z"][good], 2 * joint["r"][good], left=np.nan, right=np.nan) - 100 * diameters
    return diameters + JOINT["gain"] * np.clip(np.nan_to_num(gap), -JOINT["clip"], JOINT["clip"]) / 100


def finished(heights, diameters, smooth):
    """Convert a profile from cm to m. Diameters are at least 0.2 cm and do not increase above 1.3 m. smooth: half width
    of the smoothing."""
    out, up = np.array(diameters, float), heights > 1.3
    out[up] = smooth(out[up])
    return np.maximum(out, 0.2) / 100


def best_blend(first, second, target):
    """Return the weight of `first` against `second` with the lowest squared error, in steps of 0.1."""
    shares = np.linspace(0, 1, 11)
    return float(shares[np.argmin([np.sum((share * first + (1 - share) * second - target) ** 2) for share in shares])])


def expected_sizes(trees, stems, read, recipe, shapes, dbh, facts):
    """Return the expected diameter at 1.3 m (cm) of every tree, from a regression that did not see its label. NO trees
    use no_size.py."""
    out, columns = {}, ["H", "crown", "dbh_fit", "n_rel", "dens", "src"]
    top, whole = {name: tree["top"] for name, tree in trees.items()}, recipe["whole"]
    width = {name: (crown, stem_class if whole else np.nan) for name, (crown, stem_class) in read["widths"].items()}
    weights = height_weights(trees.values(), stems, "NO")[0]
    for fold in CONTEXTS:
        known = [name for name in dbh if trees[name]["fold"] != fold]
        rest = [name for name, tree in trees.items() if context(tree) == fold]
        model = Boosting(recipe["bag"]).fit(facts.loc[known, columns], np.log([dbh[name] for name in known]))
        out.update(zip(rest, np.exp(model.predict(facts.loc[rest, columns])).tolist()))
        known = [name for name in known if name in width]
        sizes = {name: whole_size(stems[name], top[name], shapes["NO", fold], dbh[name], weights) if whole
                 else dbh[name] for name in known}
        out.update(predict_sizes(known, sizes, [name for name in rest if name in width], top, width))
    return out


def guesses(source, trees, stems, read):
    """Return the predictions (cm) of all regressions and of the common taper ("usual") as two dicts tree -> kind ->
    values: at the labelled heights of the labelled trees, and at the heights of the final profile for all trees.
    Labelled trees are predicted by regressions that were trained without their fold."""
    recipe, labelled = RECIPES[source], sorted(stems)
    slices, facts = read["slices"][recipe["wood"]], tree_table(trees.values(), read["slices"][recipe["wood"]])
    dbh = {name: float(np.interp(1.3, stems[name][:, 0], stems[name][:, 1])) * 100 for name in labelled}
    shapes = {(s, fold): fit_shape([(height, diameter * 100, dbh[name], trees[name]["top"]) for name in labelled
                                    if trees[name]["src"] == s and trees[name]["fold"] != fold
                                    for height, diameter in stems[name][:, :2]])
              for s in SOURCES for fold in CONTEXTS}
    size = expected_sizes(trees, stems, read, recipe, shapes, dbh, facts)
    spread = {s: float(np.std([np.log(size[name] / dbh[name]) for name in labelled if trees[name]["src"] == s]))
              for s in SOURCES}

    def seen(name, heights):
        """Return the features of a tree at these heights, and for every kind the profile that its regression
        corrects."""
        tree = trees[name]
        common = size[name], shapes[tree["src"], context(tree)]
        own = calibrate(slices[name], tree["top"], common[0], spread[tree["src"]], common[1])
        more = (read["net"][name], read["shapes"][name]) if recipe["crown"] else ()
        columns, taper, usual = features(tree, slices[name], heights, facts.loc[name], own, common, *more)
        base = {"taper": taper, "label": np.zeros(len(heights)), "slices": columns["meas"].to_numpy(), "usual": usual}
        return columns, base

    at_labels, on_grid = {name: seen(name, stems[name][:, 0]) for name in labelled}, {}
    said = {}, {}
    for name, tree in trees.items():
        if tree["src"] == source:
            on_grid[name] = seen(name, profile_heights(tree))
    for fold in CONTEXTS:
        known = [name for name in labelled if trees[name]["fold"] != fold]
        columns = pd.concat([at_labels[name][0] for name in known])
        models = {kind: Boosting(recipe["bag"]).fit(columns, np.concatenate(
            [stems[name][:, 1] * 100 - at_labels[name][1][kind] for name in known])) for kind in recipe["learns"]}
        for place, out in zip((at_labels, on_grid), said):
            for name in (name for name in on_grid if name in place and context(trees[name]) == fold):
                x, base = place[name]
                out[name] = {"usual": base["usual"], **{kind: base[kind] + model.predict(x)
                                                        for kind, model in models.items()}}
    return said


def source_profiles(task):
    """Return the profile (heights, diameters in m) of every tree of a source. Labelled trees are predicted without
    their fold."""
    source, trees, stems, read = task
    at_labels, on_grid = guesses(source, trees, stems, read)
    out, share = {}, {}
    if source == "NO":
        for fold in CONTEXTS:
            usual, label, target = (np.concatenate(values) for values in zip(*(
                (said["usual"], said["label"], stems[name][:, 1] * 100) for name, said in at_labels.items()
                if trees[name]["fold"] != fold)))
            share[fold] = best_blend(usual, label, target)
    for name, said in on_grid.items():
        heights = profile_heights(trees[name])
        if source == "FI":
            net = np.interp(heights, (np.arange(len(read["net"][name])) + 0.5) * BIN, read["net"][name])
            parts = [finished(heights, values, falling) for values in (
                said["taper"], said["label"], said["slices"], net)]
            out[name] = heights, toward_joint(heights, np.mean(parts, 0), read["joint"][name])
        else:
            part = share.get(context(trees[name]), 0.0)
            said = part * said["usual"] + (1 - part) * said["label"] if source == "NO" else said["taper"]
            out[name] = heights, finished(heights, said, np.minimum.accumulate)
    return out


def taper_stem(meta, stems, read):
    """Return the profile (heights, diameters in m) of every tree. stems: labelled rows (height, diameter, x, y)."""
    trees = {tree["tree"]: tree for tree in meta["trees"]}
    with mp.get_context("fork").Pool(len(SOURCES)) as pool:
        parts = pool.map(source_profiles, [(source, trees, stems, read) for source in SOURCES])
    return {name: profile for part in parts for name, profile in part.items()}
