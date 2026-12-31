"""OneStep: for FI, the weights of the kinds and the rule that picks the whorls are fitted together, directly on F1.
LogVote and WindowPick give the start. The rule is that of WindowPick with a window of free width and soft edges, a
threshold that changes with the height, a bonus where the kinds disagree, and a cost for two whorls that are close to
each other. NO and SE have too few labelled trees for this step."""
import multiprocessing as mp

import numpy as np
from numba import njit

from config import BIN, FOLDS
from height_trust import HeightTrust
from unblur import unblurred_kinds
from whorl_config import LOWEST, ONE_STEP, THRESHOLDS
from window_pick import HALF, PROCESSES, WIDTH, at_label, tree_f1

SOURCE = ONE_STEP["source"]


@njit
def best_set(value, cost, near):
    """Return the rows of the set of windows with the largest sum of values, last one first. Two windows are at least
    WIDTH rows apart; if they are less than `near` rows apart, they cost `cost`."""
    rows = len(value)
    ending, before = np.zeros(rows), np.full(rows, -1)  # best sum of a set that ends at a row, and the window before it
    best, last = np.zeros(rows + 1), np.full(rows + 1, -1)  # the same for sets that end below a row
    for i in range(rows):
        most, k = 0.0, -1
        for j in range(max(i - near + 1, 0), i - WIDTH + 1):
            if ending[j] - cost > most:
                most, k = ending[j] - cost, j
        if i >= near and best[i - near + 1] > most:
            most, k = best[i - near + 1], last[i - near + 1]
        ending[i], before[i] = value[i] + most, k
        best[i + 1], last[i + 1] = (ending[i], i) if ending[i] > best[i] else (best[i], last[i])
    found, k = [], last[rows]
    while k >= 0:
        found.append(k)
        k = before[k]
    return found


def picks(settings, chance, scale=1.0):
    """Return the whorl heights (m) of one tree. settings: logarithms of the weights of the kinds, change of the half
    width of the window (rows), softness of its edges, logarithm of the threshold, its slope over the height, bonus for
    disagreement, cost of close whorls; chance: (kinds, rows), after HeightTrust and Unblur; scale: factor for the
    threshold."""
    kinds, rows = chance.shape
    weight = np.exp(settings[:kinds])
    weight /= weight.sum()
    wider, soft, cut, slope, bonus, close = settings[kinds:]
    vote, cut = weight @ chance, np.exp(cut) * scale
    spread = np.sqrt(np.maximum(weight @ (chance - vote) ** 2, 0))
    reach = HALF + 4
    window = 1 / (1 + np.exp((np.abs(np.arange(-reach, reach + 1)) - HALF - 0.5 - wider) / (0.15 + 0.3 * np.exp(soft))))
    value = (np.convolve(np.pad(at_label(vote), reach), window * WIDTH / window.sum(), "valid")
             + bonus * np.convolve(np.pad(at_label(spread), HALF), np.ones(WIDTH), "valid")
             - WIDTH * (cut + slope * (np.arange(rows) / rows - 0.5)))
    found = best_set(value, max(close, 0.0) * WIDTH * cut, ONE_STEP["near"])
    heights = np.round(np.array(found[::-1], float) * BIN, 2)
    return heights[heights >= LOWEST[SOURCE]]


def fitted(task):
    """Fit the settings on the given trees with the cross-entropy method: draw settings, keep the best ones, and draw
    again around them. The F1 is averaged over the votes of all networks and of two halves of them and over two
    thresholds, so that the settings do not follow one lucky vote."""
    start, trees, seed = task
    spread = np.r_[np.full(len(start) - 6, 0.4), 0.8, 0.8, 0.12, 0.05, 0.15, 0.15]
    rng, centre, width = np.random.default_rng(seed), start.copy(), spread.copy()
    for _ in range(ONE_STEP["rounds"]):
        drawn = centre + width * rng.standard_normal((ONE_STEP["draws"], len(start)))
        drawn[0] = centre
        score = [np.mean([tree_f1(picks(settings, chance, scale), whorls) for chances, whorls in trees
                          for chance in chances for scale in (0.94, 1.06)])
                 - ONE_STEP["pull"] * np.mean(((settings - start) / spread) ** 2) for settings in drawn]
        best = drawn[np.argsort(score)[-ONE_STEP["kept"]:]]
        centre = 0.3 * centre + 0.7 * best.mean(0)
        width = 0.3 * width + 0.7 * np.maximum(best.std(0), 0.08 * spread)
    return centre


def prepared(nets, trust, name, fold):
    """Return the chances of a tree for all networks and for two halves of them, after HeightTrust and Unblur."""
    return [unblurred_kinds(trust(chance, nets.trees[name]["top"], fold), SOURCE)
            for chance in (nets.dense[name], *nets.halves[name])]


def one_step(nets, whorls, chosen):
    """Fit the settings for every fold on the other folds, starting from the values in `chosen` (window_pick.choose).
    Returns fold -> settings, with -1 for the test trees, HeightTrust, and the F1 of every labelled tree."""
    names, contexts = sorted(name for name in whorls if nets.trees[name]["src"] == SOURCE), (*FOLDS, -1)
    trust = HeightTrust(nets, names, chosen)
    with mp.get_context("fork").Pool(PROCESSES) as pool:
        ready = pool.starmap(prepared, [(nets, trust, name, fold) for name in names for fold in contexts], chunksize=4)
    trees = {key: (chances, whorls[key[0]])
             for key, chances in zip(((name, fold) for name in names for fold in contexts), ready)}
    start = {fold: np.r_[np.log(np.maximum(weight, 0.01)), 0, -2, np.log(THRESHOLDS[cut]), 0, 0, 0]
             for fold, (weight, cut) in chosen.items()}
    tasks = [(start[fold], [trees[name, fold] for name in names if nets.trees[name]["fold"] != fold], [fold + 1, seed])
             for fold in contexts for seed in range(ONE_STEP["starts"])]
    with mp.get_context("fork").Pool(PROCESSES) as pool:
        found = np.reshape(pool.map(fitted, tasks, chunksize=1), (len(contexts), ONE_STEP["starts"], -1)).mean(1)
    settings = dict(zip(contexts, found))
    own = {name: nets.trees[name]["fold"] for name in names}
    return settings, trust, {name: tree_f1(picks(settings[fold], trees[name, fold][0][0]), whorls[name])
                             for name, fold in own.items()}
