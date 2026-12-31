"""HeightAlign: the whorl heights measured in the field in Norway are a few centimetres off the point clouds, by the
same amount for all whorls of a tree. The labels of a tree are shifted together to where PairTeacher, which did not see
the tree in training, finds the whorls."""
import numpy as np
from scipy.special import expit

from config import ALIGN, BIN, FREE_SHIFT, HEAT_SIGMA, LABEL_SHARE, TOL


def shift_weights(heights, chance, reach, prior):
    """Return the shifts from -reach to reach (cm) and their weights (largest: 1) for a tree with whorls at `heights`
    (m). A weight is the product of a normal prior (standard deviation `prior`, cm) and the predicted chances at the
    shifted heights."""
    shift = np.arange(-reach, reach + 1)
    log_chance = np.log(np.clip(chance, 1e-4, 1))
    rows = np.clip(np.floor(heights / BIN).astype(int) + shift[:, None], 0, len(chance) - 1)
    score = log_chance[rows].sum(1) - (shift / prior) ** 2 / 2
    return shift, np.exp(score - score.max())


def aligned(trees, soft, heights):
    """Return the shift of the labels (m) of every NO tree in the training set. The median shift is subtracted, because
    a shift common to all trees may come from the teacher itself. soft: PairTeacher's chance of every row."""
    found = {}
    for tree in trees:
        chance = soft[tree["off"]:tree["off"] + tree["rows"]]
        shift, weight = shift_weights(heights[tree["tree"]], chance, ALIGN["reach"], ALIGN["prior"])
        found[tree["tree"]] = float((weight * shift).sum() / weight.sum())
    middle = np.median(list(found.values()))
    return {name: float((shift - middle) / 100) for name, shift in found.items()}


def bells(rows, heights, sigma):
    """Return the Gaussian heat around the whorl heights (m) and the mask of the rows up to the top whorl, as in the
    table (data.row_targets)."""
    middle = (np.arange(rows) + 0.5) * BIN
    return np.exp(-((middle[:, None] - heights) ** 2 / (2 * sigma ** 2)).min(1)), middle <= heights.max() + TOL


class FreeShift:
    """Estimates the shift of the labels during training instead of fixing it before. The target of a NO tree is the
    mean of its heat over all shifts, weighted by the prior and by how well each shift fits the predictions of the
    network. heights: tree index -> whorls (m); soft: as in `aligned`."""

    def __init__(self, table, heights, soft):
        self.table, self.heights = table, heights
        trees = {i: table.trees[i] for i in heights}
        weight = table.row["weight"].cpu().numpy()
        self.fixed = {i: (weight[table.span(tree)] > 0, soft[table.span(tree)]) for i, tree in trees.items()}
        self.update({i: np.ones(tree["rows"]) for i, tree in trees.items()})  # uses the prior only

    def weigh(self, reader):
        """Update the targets from the current predictions of the network and return a message for the log."""
        return self.update({i: expit(reader.view(i).astype(float)) for i in self.heights})

    def update(self, chance):
        reach, weights, mean = FREE_SHIFT["reach"], {}, {}
        for i, heights in self.heights.items():
            shift, weight = shift_weights(heights, chance[i], reach, FREE_SHIFT["prior"])
            weights[i] = weight / weight.sum()
            mean[i] = float((weights[i] * shift).sum())
        middle = float(np.median(list(mean.values())))
        for i, heights in self.heights.items():
            labelled, soft = self.fixed[i]
            here = self.table.span(self.table.trees[i])
            wide = bells(here.stop - here.start + 2 * reach, heights + reach * BIN - middle / 100, HEAT_SIGMA["NO"])[0]
            heat, share = np.convolve(wide, weights[i], "valid"), LABEL_SHARE["NO"]
            heat = np.where(labelled, share * heat + (1 - share) * soft, heat)
            self.table.row["target"][here] = self.table.gpu(heat.astype(np.float32))
        moved = np.array(list(mean.values())) - middle
        return (f"shift of {len(moved)} NO trees (cm): median {middle:+.1f} taken off, largest "
                f"{np.abs(moved).max():.1f}, sd {moved.std():.1f}")
