"""HeightTrust: how much each kind of network can be trusted changes from the foot of a tree to its top. The logit of
the vote gets, for every kind, a term slope * (logit of the kind - logit of the vote) * height. The slopes have the
lowest log loss on trees the networks did not see in training; F1 is not used."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from config import BIN, CACHE, FOLDS
from whorl_config import TRUST

SURE, FARTHEST = 1e-4, 4.0  # limit of the chances near 0 and 1; largest difference of two logits


def terms(chance, weight, top):
    """Return the logit of the vote (rows) and the terms that change it (kinds + 1, rows): one per kind and the height.
    chance: (kinds, rows); top: height of the tree (m)."""
    vote = logit(np.clip(weight @ chance, SURE ** 1.5, 1 - SURE ** 1.5))
    height = np.arange(chance.shape[1]) * BIN / top - 0.5
    apart = np.clip(logit(np.clip(chance, SURE, 1 - SURE)) - vote, -FARTHEST, FARTHEST)
    return vote, np.vstack([apart * height, height])


def fitted(vote, columns, heat):
    """Return (slopes, mean, spread, level) with the lowest log loss against heat."""
    mean, spread = columns.mean(1), columns.std(1)
    scaled = np.vstack([(columns - mean[:, None]) / spread[:, None], np.ones(len(vote))])

    def loss(slopes):
        changed = vote + slopes @ scaled
        return (np.mean(np.logaddexp(0, changed) - heat * changed) + TRUST["ridge"] * slopes @ slopes,
                scaled @ (expit(changed) - heat) / len(heat) + 2 * TRUST["ridge"] * slopes)

    best = minimize(loss, np.zeros(len(scaled)), jac=True, method="L-BFGS-B").x
    return best[:-1], mean, spread, best[-1]


class HeightTrust:
    """Changes the chances of all kinds. chosen: fold -> (weights of the kinds, ..), with -1 for the test trees."""

    def __init__(self, nets, names, chosen):
        self.weights, self.fits = {fold: weight.astype(float) for fold, (weight, _) in chosen.items()}, {}
        heat, labelled = (np.load(CACHE / f"rows_{name}.npy") for name in ("heat", "wmask"))
        for fold in (*FOLDS, -1):
            parts = []
            for tree in (nets.trees[name] for name in names if nets.trees[name]["fold"] != fold):
                rows = np.flatnonzero(labelled[tree["off"]:tree["off"] + tree["rows"]] > 0)[::TRUST["every"]]
                vote, columns = terms(nets.dense[tree["tree"]].astype(float), self.weights[fold], tree["top"])
                parts.append((vote[rows], columns[:, rows], heat[tree["off"] + rows].astype(float)))
            self.fits[fold] = fitted(*(np.concatenate(part, -1) for part in zip(*parts)))

    def __call__(self, chance, top, fold):
        """Return the chances (kinds, rows) of a tree, all changed by the same logit. fold: the fold whose fit is
        used."""
        slopes, mean, spread, level = self.fits[fold]
        chance = chance.astype(float)
        change = slopes @ ((terms(chance, self.weights[fold], top)[1] - mean[:, None]) / spread[:, None]) + level
        return expit(logit(np.clip(chance, SURE ** 1.5, 1 - SURE ** 1.5)) + change)
