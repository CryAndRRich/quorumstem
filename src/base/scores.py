"""Temperature scaling and AUC of logits, used by the evaluation curves, the targets and the vote."""
import numpy as np
from scipy.stats import rankdata


def temperature(logit, heat):
    """Return the temperature that gives the logits the lowest cross-entropy against the target heat, found by golden
    section search on its logarithm between -2 and 2."""
    def loss(log):
        scaled = logit / np.exp(log)
        return float(np.mean(np.logaddexp(0, scaled) - heat * scaled))

    low, high, ratio = -2.0, 2.0, (np.sqrt(5) - 1) / 2
    left, right = high - ratio * (high - low), low + ratio * (high - low)
    for _ in range(40):
        if loss(left) < loss(right):
            high, right = right, left
            left = high - ratio * (high - low)
        else:
            low, left = left, right
            right = low + ratio * (high - low)
    return float(np.exp((low + high) / 2))


def rank_auc(whorl, other):
    """Return the probability that a value from `whorl` is larger than a value from `other` (AUC)."""
    ranks = rankdata(np.concatenate([whorl, other]))
    return float((ranks[:len(whorl)].sum() - len(whorl) * (len(whorl) + 1) / 2) / (len(whorl) * len(other)))
