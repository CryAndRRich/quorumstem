"""PathStem: the second measurement of the stem, independent of TaperStem. For FI and SE, many circles are fitted in
every slice, the best path through them is found, and a regression corrects the result. This is repeated with other
random circles and another form of the stem axis, and the diameters are averaged. For NO, size and shape are predicted
from features of the whole tree. WidthAnchor makes the NO size more robust: the stem width is fitted again to random
halves of the points, and the more these fits differ, the more the size relies on height, crown and number of points."""
import multiprocessing as mp
import os
import time

import numpy as np

from common import log, source
from config import FOLDS, WORK
from stem_config import HALVES, HALVES_SEED

PROCESSES = 45


def one_tree(path):
    """Measure one tree. Returns (name, measurements, log widths of the fits to halves of the points for NO)."""
    from airborne_axis import airborne_axis
    from tree_paths import measured, sorted_cloud
    tree, widths = measured(path), []
    if "facts" in tree:
        points, rng = sorted_cloud(path)[0], np.random.default_rng(HALVES_SEED)
        for _ in range(HALVES):
            half = np.sort(rng.choice(len(points), len(points) // 2, replace=False))
            try:
                widths.append(np.log(2 * airborne_axis(points[half])["breast"]))
            except (ValueError, IndexError, np.linalg.LinAlgError):  # too few points for a fit
                widths.append(np.nan)
    return path.stem, tree, np.array(widths)


def measure_paths(clouds, trees):
    """Measure all trees in parallel. Returns tree -> (measurements, widths)."""
    os.environ["NUMBA_CACHE_DIR"] = str(WORK / "numba")  # read by numba when the child processes import it
    paths = sorted((clouds / f"{tree['tree']}.laz" for tree in trees), key=lambda path: -path.stat().st_size)
    first = [next(path for path in reversed(paths) if path.stem.startswith("plot") == no) for no in (True, False)]
    fork, start = mp.get_context("fork"), time.time()
    with fork.Pool(1) as pool:  # compiles the code once; not in the parent, because its forks could hang
        pool.map(one_tree, first)
    with fork.Pool(PROCESSES) as pool:
        got = {name: (tree, widths) for name, tree, widths in pool.imap_unordered(one_tree, paths)}
    log(f"PathStem: {len(got)} trees measured in {(time.time() - start) / 60:.0f} min; fits to halves that failed: "
        f"{int(sum(np.isnan(widths).sum() for _, widths in got.values()))}")
    return got


def anchored(taught, facts, variance):
    """WidthAnchor: move the first feature (log width) towards the value that a regression predicts from the other
    features. The regression is fitted on the trees `taught` (mask). The weight of the measured width is t / (t +
    variance), where variance describes the fits of a tree and t the remaining differences between trees."""
    width, others = facts[:, 0], np.column_stack([np.ones(len(facts)), facts[:, 1:]])
    line = others @ np.linalg.lstsq(others[taught], width[taught], rcond=None)[0]
    spread = np.sum((width - line)[taught] ** 2) / (taught.sum() - others.shape[1]) - variance[taught].mean()
    keep = max(spread, 1e-6) / (max(spread, 1e-6) + variance)
    return keep * width + (1 - keep) * line


def fold_profiles(fold):
    """Return the profiles (heights, diameters in m) of the trees of one fold, from models trained without it. -1 stands
    for the test trees."""
    from airborne_model import AirborneModel
    from axis_forms import AXIS_FORMS
    from ground_model import GroundModel
    got, folds, stems = shared
    sources = {name: source(name) for name in got}
    trees = {name: tree for name, (tree, _) in got.items()}
    taught = [name for name in sorted(stems) if folds[name] != fold]
    airborne = sorted(name for name in got if sources[name] == "NO")
    widths = anchored(np.isin(airborne, taught), np.array([trees[name]["facts"] for name in airborne]),
                      np.array([np.nanvar(got[name][1], ddof=1) for name in airborne]))
    for name, width in zip(airborne, widths):
        trees[name] = {**trees[name], "facts": np.r_[width, trees[name]["facts"][1:]]}
    grounds = [GroundModel({name: {**trees[name], **trees[name]["draws"][draw]} for name in taught
                            if sources[name] != "NO"}, sources, stems) for draw in range(len(AXIS_FORMS))]
    air = AirborneModel({name: trees[name] for name in taught if sources[name] == "NO"}, stems)
    profiles = {}
    for name in sorted(name for name in got if folds[name] == fold):
        tree = trees[name]
        diameters = air.diameters(tree) if sources[name] == "NO" else np.mean(
            [ground.diameters(sources[name], {**tree, **draw}) for ground, draw in zip(grounds, tree["draws"])], 0)
        profiles[name] = (np.r_[0.0, tree["at"], max(tree["top"], tree["at"][-1]) + 0.1],
                          np.clip(np.r_[diameters[0], diameters, 0.0], 0.0, None))
    return profiles


def path_stem(got, trees, stems):
    """Return the profile (heights, diameters in m) of every tree. Labelled trees are predicted by models trained
    without their fold, test trees by models trained on all labelled trees. stems: labelled rows (height, diameter,
    ..)."""
    global shared
    folds = {tree["tree"]: tree["fold"] if tree["labelled"] else -1 for tree in trees}
    shared = got, folds, {name: (rows[:, 0].astype(float), rows[:, 1].astype(float)) for name, rows in stems.items()}
    with mp.get_context("fork").Pool(len(FOLDS) + 1) as pool:
        parts = pool.map(fold_profiles, (*FOLDS, -1), chunksize=1)
    return {name: profile for part in parts for name, profile in part.items()}
