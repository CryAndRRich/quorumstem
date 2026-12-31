"""Unblur: the networks learn labels that were widened to bells, so their chances are the density of the labels, blurred
by the same bell. The Richardson-Lucy method finds the density that explains the chances once it is blurred again. Its
sum over the window of the metric is the expected number of labels that count for the centre of the window."""
import numpy as np

from config import BIN, HEAT_SIGMA
from whorl_config import UNBLUR_ROUNDS

REACH = 40  # half width of the bell (rows)


def unblurred(chance, source):
    """Return the density of the labels (rows) for the chances of one tree. The sum over all rows stays the same."""
    bell = np.exp(-0.5 * (np.arange(-REACH, REACH + 1) * BIN / HEAT_SIGMA[source]) ** 2)
    bell /= bell.sum()
    chance = np.asarray(chance, float)
    density = chance + 1e-6
    for _ in range(UNBLUR_ROUNDS):
        blurred = np.maximum(np.convolve(density, bell, "same"), 1e-6)
        density = density * np.convolve(chance / blurred, bell, "same")
    return density


def unblurred_kinds(chances, source):
    """Return the densities of all kinds (kinds, rows)."""
    return np.stack([unblurred(chance, source) for chance in chances])
