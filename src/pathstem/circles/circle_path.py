"""Selects one circle per slice from many candidates, so that the sequence from the ground to the top is well supported
and smooth."""
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

from slab_rings import follow
from stem_metric import eval_heights

# Start of the search. Weights: reward for support and coverage; penalties for points inside, for the difference from
# the radius of the axis and for changes of radius and centre; limit of these differences (cm); penalty for an
# empty slice
START, START_SMOOTH = np.array([0.45, 0.45, 0.10, 0.05, 0.02, 0.045, 4.5, 0.07]), 6.0
TRIES = 1200


def consensus_path(slices, half=0.05, tolerance=0.006, by_radius=1.0, by_centre=0.5):
    """Search circles in every slice and return the best sequence for fixed weights as (slices, 4): x, y, radius and
    support."""
    radii = slices.radii
    choices = [np.vstack([slices.circles(number, half, tolerance, 500, 20, (0.55, 1.45))[0],
                          [[0.0, 0.0, radii[number], 0.0]]])  # lets the path continue through slices without points
               for number in range(len(radii))]
    total, back = -np.minimum(choices[0][:, 3], 1.0) * 1.5, []
    for number in range(1, len(choices)):
        below, here = choices[number - 1], choices[number]
        growth = (here[:, None, 2] - below[None, :, 2] - (radii[number] - radii[number - 1])) / 0.01
        shift = np.hypot(here[:, None, 0] - below[None, :, 0], here[:, None, 1] - below[None, :, 1]) / 0.02
        step = (by_radius * np.minimum(np.abs(growth), 4) * 0.3 + by_centre * np.minimum(shift, 4) * 0.3 + total[None])
        back.append(step.argmin(1))
        total = step.min(1) - np.minimum(here[:, 3], 1.0) * 1.5
    return follow(choices, back, int(total.argmin()))


@njit(cache=True)
def best_sequence(sets, radii, weights):
    """Return the index of the chosen circle in every slice. An index after the last circle means that no circle was
    chosen."""
    slices, circles = sets.shape[0], sets.shape[1]
    states = circles + 1
    cost, places = np.full((slices, states), 1e9), np.zeros((slices, states, 3))
    for i in range(slices):
        for m in range(circles):
            if not np.isnan(sets[i, m, 2]):
                places[i, m] = sets[i, m, :3]
                cost[i, m] = (-weights[0] * min(sets[i, m, 3], 1.0) - weights[1] * sets[i, m, 4]
                              + weights[2] * sets[i, m, 6]
                              + weights[3] * min(abs(sets[i, m, 2] - radii[i]) / 0.01, weights[6]))
        places[i, circles, 2] = radii[i]
        cost[i, circles] = weights[7]
    back, total = np.zeros((slices, states), np.int64), cost[0].copy()
    for i in range(1, slices):
        after = np.full(states, 1e9)
        for m in range(states):
            if cost[i, m] > 1e8:
                continue
            best, chosen = 1e18, 0
            for before in range(states):
                if total[before] > 1e8:
                    continue
                growth = abs((places[i, m, 2] - places[i - 1, before, 2]) - (radii[i] - radii[i - 1])) / 0.01
                shift = np.sqrt((places[i, m, 0] - places[i - 1, before, 0]) ** 2
                                + (places[i, m, 1] - places[i - 1, before, 1]) ** 2) / 0.02
                through = (total[before] + weights[4] * min(growth, weights[6]) + weights[5] * min(shift, weights[6]))
                if through < best:
                    best, chosen = through, before
            after[m] = best + cost[i, m]
            back[i, m] = chosen
        total = after
    path = np.zeros(slices, np.int64)
    path[-1] = np.argmin(total)
    for i in range(slices - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def weighted_path(sets, radii, weights):
    """Return the best sequence as (slices, 7), with the columns of circle_sets. Slices without a circle get the radius
    of the axis and zeros."""
    path = best_sequence(sets, radii, weights)
    none = path == sets.shape[1]
    chosen = sets[np.arange(len(path)), np.minimum(path, sets.shape[1] - 1)].copy()
    chosen[none] = 0.0
    chosen[none, 2] = radii[none]
    return chosen


def tuned(sets, stems):
    """Find the weights and the smoothing with the lowest error on labelled trees by random search. sets: for every tree
    (heights of the slices, circle_sets, radii of its axis); stems: (heights, diameters) of the same trees."""
    known = [eval_heights(heights[0], heights[-1]) for heights, _ in stems]
    wanted = [np.interp(at, *stem) for at, stem in zip(known, stems)]

    def error(weights, smooth):
        total = 0.0
        for (heights, circles, radii), at, diameters in zip(sets, known, wanted):
            found = 2 * gaussian_filter1d(weighted_path(circles, radii, weights)[:, 2], smooth, mode="nearest")
            total += np.sum((np.interp(at, heights, found) - diameters) ** 2)
        return np.sqrt(total / sum(map(len, known)))

    rng = np.random.default_rng(0)
    weights, smooth = START.copy(), START_SMOOTH
    best = error(weights, smooth)
    for _ in range(TRIES):
        other = weights * np.exp(rng.normal(0, 0.45, 8) * (rng.random(8) < 0.35))
        other[7] = weights[7] + (rng.random() < 0.3) * rng.normal(0, 0.15)
        other_smooth = smooth * np.exp(rng.normal(0, 0.3) * (rng.random() < 0.3))
        found = error(other, other_smooth)
        if found < best:
            weights, smooth, best = other, other_smooth, found
    return weights, smooth
