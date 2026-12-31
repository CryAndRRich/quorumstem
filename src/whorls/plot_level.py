"""PlotLevel: in Norway, all trees of a plot were measured from the same reference height, so the labels of a plot are
shifted against the point clouds by a similar amount. This shift is estimated from the labelled trees of the plot, by
comparing their labels with predictions of networks that did not see them. The whorls of a test tree are then moved by
the shift of its plot, reduced according to how strongly the shift depends on the plot."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from config import BIN
from whorl_config import PLOT_LEVEL


def level_of(chance, whorls):
    """Return how far (m) the predicted chances of a tree lie above its labels, as a posterior mean with an upper
    limit."""
    reach, prior, cap = (PLOT_LEVEL[name] for name in ("reach", "prior", "cap"))
    chance = gaussian_filter1d(chance.astype(float), 1.5)
    shifts, middle = np.round(np.arange(-reach, reach + BIN / 2, BIN), 2), (np.arange(len(chance)) + 0.5) * BIN
    fit = [np.log(np.interp(whorls + shift, middle, chance, left=1e-3, right=1e-3) + 1e-3).sum() for shift in shifts]
    score = np.array(fit) - (shifts / prior) ** 2 / 2
    weight = np.exp(score - score.max())
    return float(np.clip((weight * shifts).sum() / weight.sum(), -cap, cap))


def plot_share(levels, plots):
    """Return the share of the variance of the shifts that is explained by the plot, from 0 to 1 (analysis of
    variance)."""
    names, plot = np.unique(plots, return_inverse=True)
    size, free = np.bincount(plot), len(levels) - len(names)
    if free < 3 or len(names) < 3:
        return 0.0
    mean = np.bincount(plot, levels) / size
    inside = ((levels - mean[plot]) ** 2).sum() / free
    between = (size * (mean - levels.mean()) ** 2).sum() / (len(names) - 1)
    usual = (len(levels) - (size ** 2).sum() / len(levels)) / (len(names) - 1)
    apart = max((between - inside) / usual, 0)
    return float(apart / (apart + inside))


def plot_of(name):
    return name.split("_")[0]


def test_levels(nets, chosen, whorls):
    """Return the shift of every test tree (m, rounded to centimetres) and the share of the variance explained by the
    plot. Test trees without a labelled tree in the same plot are not moved."""
    names = sorted(name for name in whorls if nets.trees[name]["src"] == PLOT_LEVEL["source"])
    levels = np.array([level_of(chosen[nets.trees[name]["fold"]][0] @ nets.dense[name], whorls[name])
                       for name in names])
    plots, out = np.array([plot_of(name) for name in names]), {}
    share = plot_share(levels, plots)
    for name, tree in nets.trees.items():
        mates = plots == plot_of(name)
        if not tree["labelled"] and tree["src"] == PLOT_LEVEL["source"] and mates.any():
            count = mates.sum()
            pull = count * share / (1 + (count - 1) * share)
            out[name] = round(float(pull * (levels[mates].mean() - np.median(levels))), 2)
    return out, share
