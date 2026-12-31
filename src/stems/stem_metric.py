"""The heights at which the metric compares stem diameters, and errors that are weighted to match the test trees."""
import numpy as np

from stem_config import BANDS


def eval_heights(low, high):
    """Return the heights (m) between low and high at which the metric is computed."""
    heights = np.r_[0.6, 1.3, np.arange(2.0, high + 1e-9, 1.0)]
    return heights[(heights >= low - 1e-9) & (heights <= high + 1e-9)]


def band_of(heights):
    return np.clip(np.digitize(heights, BANDS) - 1, 0, len(BANDS) - 2)


def height_weights(trees, stems, source):
    """Return a weight for every height band in BANDS, so that the labelled heights of a source have the same
    distribution as those of its test trees, and the number of test heights. The labelled range of a test tree is not
    known; the median relative range of the labelled trees is assumed."""
    labelled = [tree for tree in trees if tree["src"] == source and tree["labelled"]]
    low = np.median([stems[tree["tree"]][0, 0] for tree in labelled])
    high = np.median([stems[tree["tree"]][-1, 0] / tree["top"] for tree in labelled])
    test = np.concatenate([eval_heights(low, high * tree["top"]) for tree in trees
                           if tree["src"] == source and not tree["labelled"]])
    train = np.concatenate([eval_heights(*stems[tree["tree"]][[0, -1], 0]) for tree in labelled])
    wanted, given = (np.histogram(heights, BANDS)[0] / len(heights) for heights in (test, train))
    return np.where(given > 0, wanted / np.maximum(given, 1e-9), 0.0), len(test)


def stem_errors(profile, stem):
    """Return the errors (m) of a profile (heights, diameters) at the heights of the metric within the labelled
    range."""
    heights = eval_heights(*stem[[0, -1], 0])
    return np.interp(heights, *profile) - np.interp(heights, stem[:, 0], stem[:, 1])


def rmse(errors, weights):
    """Return the weighted RMSE. The arguments are lists with one array per tree."""
    error, weight = np.concatenate(errors), np.concatenate(weights)
    return float(np.sqrt(np.sum(weight * error ** 2) / weight.sum()))
