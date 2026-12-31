"""WindowPick: turns the predicted chances into a list of whorls. It finds the set of non-overlapping windows with the
largest sum of (chance in the window - threshold). A window is as wide as the tolerance of the metric, and the search is
exact. The threshold is chosen per source with the best F1 on the other folds."""
import multiprocessing as mp

import numpy as np

from config import BIN, FOLDS, TOL
from log_vote import fitted_weights
from unblur import unblurred
from whorl_config import LOWEST, LOWER_HALF, THRESHOLDS

HALF = round(TOL / BIN)
WIDTH = 2 * HALF + 1  # rows of a window: all centimetres within TOL of its centre
PROCESSES = 16


def at_label(chance):
    """Return the chances at whole centimetres, where the labels are. Row k covers k to k + 1 cm, so a label at k cm
    gets the mean of rows k - 1 and k."""
    return (np.r_[0, chance[:-1]] + chance) / 2


def windows(chance, thresholds, lowest, lower=0.0):
    """Return the whorl heights (m, from `lowest` up) for every threshold, which is reduced by `lower` in
    the lower half of the tree. A label exactly TOL away from the centre of a window still counts."""
    rows, threshold = len(chance), np.asarray(thresholds, float)
    total = np.cumsum(np.r_[0, np.zeros(HALF), at_label(chance), np.zeros(HALF)])
    value = (total[WIDTH:] - total[:-WIDTH])[:, None] - WIDTH * threshold
    value[:rows // 2 + 1] += WIDTH * lower
    # best[i + WIDTH]: largest sum using only windows centred at or below row i
    best, take = np.zeros((rows + WIDTH, len(threshold))), np.zeros((rows, len(threshold)), bool)
    for i in range(rows):
        use, skip = best[i] + value[i], best[i + WIDTH - 1]
        take[i] = use > skip
        best[i + WIDTH] = np.maximum(use, skip)
    lists = []
    for k in range(len(threshold)):
        centres, i = [], rows - 1
        while i >= 0:
            if take[i, k]:
                centres.append(i)
            i -= WIDTH if take[i, k] else 1
        heights = np.round(np.array(centres[::-1], int) * BIN, 2)
        lists.append(heights[heights >= lowest])
    return lists


def lists_of(vote, thresholds, source, plain):
    """Return the whorl heights for every threshold from the vote of a tree. plain: use the vote as it is, without
    Unblur and with the same threshold at every height."""
    if plain:
        return windows(vote, thresholds, LOWEST[source])
    return windows(unblurred(vote, source), thresholds, LOWEST[source], LOWER_HALF[source])


def tree_f1(heights, whorls):
    """Return the F1 of one tree. Both lists must be sorted. A whorl is correct if a label lies within TOL; predictions
    more than TOL above the top label are ignored."""
    heights = heights[heights <= whorls[-1] + TOL]
    i = k = found = 0
    while i < len(heights) and k < len(whorls):
        if abs(heights[i] - whorls[k]) <= TOL + 1e-9:
            found, i, k = found + 1, i + 1, k + 1
        elif heights[i] < whorls[k]:
            i += 1
        else:
            k += 1
    return 2 * found / (len(heights) + len(whorls))


def f1_curves(task):
    """Return the F1 of one tree (contexts, thresholds) for the weights of every context, averaged over its versions."""
    chances, weights, whorls, source, plain = task
    return [np.mean([[tree_f1(heights, whorls) for heights in lists_of(weight @ chance, THRESHOLDS, source, plain)]
                     for chance in chances], 0) for weight in weights]


def smoothed(curve):
    """Return the mean over each threshold and its neighbours."""
    ones = np.ones(3)
    return np.convolve(curve, ones, "same") / np.convolve(np.ones(len(curve)), ones, "same")


def choose(nets, whorls, source, plain=False):
    """Fit the weights and the threshold of a source. Returns fold -> (weights, index of the threshold), with -1 for the
    test trees, and the F1 of every labelled tree with the values chosen on the other folds."""
    names = sorted(name for name in whorls if nets.trees[name]["src"] == source)
    weights, contexts = fitted_weights(nets, names), (*FOLDS, -1)
    with mp.get_context("fork").Pool(PROCESSES) as pool:
        curves = dict(zip(names, pool.map(f1_curves, [
            (nets.chances[name], [weights[context] for context in contexts], whorls[name], source, plain)
            for name in names], chunksize=1)))
    chosen, f1 = {}, {}
    for k, context in enumerate(contexts):
        others = [curves[name][k] for name in names if nets.trees[name]["fold"] != context]
        chosen[context] = weights[context], int(smoothed(np.mean(others, 0)).argmax())
        f1.update({name: curves[name][k][chosen[context][1]] for name in names
                   if nets.trees[name]["fold"] == context})
    return chosen, f1


def picked(nets, chosen, source, plain=False):
    """Return the whorl heights of all trees of a source, predicted from their complete clouds. Labelled trees use the
    values chosen on the other folds."""
    out = {}
    for name, tree in nets.trees.items():
        if tree["src"] == source:
            weight, cut = chosen[tree["fold"] if tree["labelled"] else -1]
            out[name] = lists_of(weight @ nets.dense[name], [THRESHOLDS[cut]], source, plain)[0]
    return out
