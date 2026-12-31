"""The model of PathStem for FI and SE: the paths through the circles give a first profile, and boosted regressions
correct it using all measurements. The correction for SE is the mean of regressions trained on FI and SE and of
regressions trained on SE alone, because SE has only 25 labelled trees."""
import lightgbm
import numpy as np
from scipy.ndimage import gaussian_filter1d

from circle_path import tuned, weighted_path
from common import SOURCES
from stem_metric import eval_heights

BOOSTING = {"n_estimators": 500, "learning_rate": 0.025, "num_leaves": 8, "min_child_samples": 15, "subsample": 0.7,
            "subsample_freq": 1, "colsample_bytree": 0.3, "reg_lambda": 3.0, "verbose": -1, "n_jobs": 1}
GROUND = ("FI", "SE")


def boosted(features, wanted, seeds, **settings):
    """Train one regression per seed."""
    return [lightgbm.LGBMRegressor(random_state=seed, **{**BOOSTING, **settings}).fit(features, wanted)
            for seed in range(seeds)]


def smoothed(values, width):
    return gaussian_filter1d(values, width, mode="nearest")


def path_facts(at, heights, path, diameter):
    """Return the distance between the centre of a path and the axis, and the roughness of its diameter."""
    rough = np.interp(at, heights, smoothed((diameter - smoothed(diameter, 6.0)) ** 2, 4.0))
    return {"off": np.hypot(np.interp(at, heights, path[:, 0]), np.interp(at, heights, path[:, 1])),
            "rough": np.sqrt(np.maximum(rough, 0))}


def features_of(source, tree, weights):
    """Return the features (heights, columns) and the first profile at the heights of a tree (tree_paths.py). weights:
    {circle set: (weights of its path, smoothing)}."""
    at, measured, heights = tree["at"], tree["measures"], tree["slices"]
    more = {}
    found = {name: measured[name] for name in ("axis", "merged", "tracked", "circle_5", "circle_12", "circle_30",
                                               "sectors_12", "quarter_12")}
    for name, (weight, smooth) in weights.items():
        path = weighted_path(tree["sets"][name].astype(float), tree["radii"], weight)
        diameter = 2 * path[:, 2]
        found.update({name: np.interp(at, heights, diameter),
                      f"{name}_smooth": np.interp(at, heights, 2 * smoothed(path[:, 2], smooth)),
                      f"{name}_mean": np.interp(at, heights, smoothed(diameter, 2.0))})
        for column, fact in enumerate(("support", "coverage", "gap", "inside"), 3):
            more[f"{name}_{fact}"] = np.interp(at, heights, smoothed(path[:, column], 2.0))
        more.update({f"{name}_{fact}": values for fact, values in path_facts(at, heights, path, diameter).items()})
        moved = np.hypot(np.gradient(path[:, 0]), np.gradient(path[:, 1]))
        more[f"{name}_moves"] = np.interp(at, heights, smoothed(moved, 3.0))
    for name, path in tree["paths"].items():
        diameter = 2 * path[:, 2]
        found.update({name: np.interp(at, heights, diameter),
                      f"{name}_mean": np.interp(at, heights, smoothed(diameter, 2.0)),
                      f"{name}_smooth": np.interp(at, heights, smoothed(diameter, 6.0))})
        more[f"{name}_support"] = np.interp(at, heights, smoothed(path[:, 3], 2.0))
        more.update({f"{name}_{fact}": values for fact, values in path_facts(at, heights, path, diameter).items()})
    first = np.mean([found[f"{name}_smooth"] for name in weights], 0)
    more["median"] = np.median([found["merged"], found["axis"], first], 0) - first
    more.update({f"{name}_less": values - first for name, values in found.items()})
    for name in ("merged", "axis", "plain_mean", "light_mean"):
        less = found[name] - first
        for step in (-3.0, -1.5, 1.5, 3.0):
            more[f"{name}{step:+}"] = np.interp(at + step, at, less) - less
        more[f"{name}_whole"] = np.full(len(at), less[at > 0.3 * at[-1]].mean())
    for step in (-2.0, -1.0, 1.0, 2.0):
        more[f"first{step:+}"] = np.interp(at + step, at, first) - first
    more["first"], more["first_to_breast"] = first, first / max(np.interp(1.3, at, first), 0.03)
    more["source"] = np.full(len(at), SOURCES.index(source))
    return np.column_stack([*measured.values(), *more.values()]), first


def judged(at, stem):
    """Return which heights of a tree lie in the range of a labelled stem (heights, diameters), so that the metric uses
    them."""
    return np.isin(np.round(at, 3), np.round(eval_heights(stem[0][0], stem[0][-1]), 3))


class GroundModel:
    """The complete model, trained on labelled trees. trees: {name: measurements from tree_paths.py}; sources and stems
    have the same keys."""

    def __init__(self, trees, sources, stems):
        self.weights, features, wanted, is_se = {}, [], [], []
        for source in GROUND:
            own = [name for name in trees if sources[name] == source]
            self.weights[source] = {
                part: tuned([(trees[name]["slices"], trees[name]["sets"][part].astype(float), trees[name]["radii"])
                             for name in own], [stems[name] for name in own]) for part in trees[own[0]]["sets"]}
        for name, tree in trees.items():
            values, first = features_of(sources[name], tree, self.weights[sources[name]])
            read = judged(tree["at"], stems[name])
            features.append(values[read])
            wanted.append(np.interp(tree["at"][read], *stems[name]) - first[read])
            is_se.append(np.full(read.sum(), sources[name] == "SE"))
        features, wanted, is_se = (np.concatenate(part) for part in (features, wanted, is_se))
        every = boosted(features, wanted, 10)
        self.regressions = {"FI": every, "SE": every + boosted(features[is_se], wanted[is_se], 10)}

    def diameters(self, source, tree):
        features, first = features_of(source, tree, self.weights[source])
        return first + np.mean([one.predict(features) for one in self.regressions[source]], 0)
