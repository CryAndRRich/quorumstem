"""LogVote: determines how much each kind of network counts for a source. The weights are those of the mixture of the
predicted chances that has the lowest log loss on trees the networks did not see in training. This problem has a single
optimum, which is found with the EM algorithm. F1 is not used."""
import numpy as np

from config import CACHE, FOLDS

SURE, ENOUGH = 1e-6, 1e-5  # limit of the chances near 0 and 1; largest change of a weight at convergence
DIGITS = 2  # the weights are rounded, since smaller differences are noise


def mixture(chance, heat):
    """Return the weights of the columns of chance (rows, kinds) with the lowest log loss against heat."""
    weight = np.full(chance.shape[1], 1 / chance.shape[1])
    for _ in range(400):
        vote = chance @ weight
        last, weight = weight, weight * ((heat / vote) @ chance + ((1 - heat) / (1 - vote)) @ (1 - chance)) / len(heat)
        if np.abs(weight - last).max() < ENOUGH:
            break
    return weight


def fitted_weights(nets, names):
    """Return the weights of the kinds for every fold, fitted on the labelled trees `names` of the other folds. Key -1
    holds the weights for the test trees, fitted on all labelled trees."""
    heat, labelled = (np.load(CACHE / f"rows_{name}.npy") for name in ("heat", "wmask"))
    parts, out = {}, {}
    for name in names:
        tree = nets.trees[name]
        here = slice(tree["off"], tree["off"] + tree["rows"])
        taught, count = labelled[here] > 0, nets.readings(name)
        chance = np.concatenate(nets.chances[name][:count, :, taught], 1).T.astype(float)
        parts[name] = np.clip(chance, SURE, 1 - SURE), np.tile(heat[here][taught].astype(float), count)
    for fold in (*FOLDS, -1):
        chance, target = (np.concatenate([part[k] for name, part in parts.items() if nets.trees[name]["fold"] != fold])
                          for k in (0, 1))
        weight = np.round(mixture(chance, target), DIGITS)
        out[fold] = weight / weight.sum()
    return out
