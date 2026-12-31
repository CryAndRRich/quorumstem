"""Stem axis and radius of a tree scanned from the ground, without labels. The rings found in the slabs (slab_rings.py)
give a coarse stem. Axis and radius are then fitted to the points near the bark as piecewise linear functions of the
height."""
import numpy as np
from numba import njit
from scipy.linalg import solveh_banded

from slab_rings import RADII, generic_taper, ring_path

MOST_POINTS = 600000


def straight_part(path, heights):
    """Return the slabs of the lower stem that lie within 12 cm of a straight line. The line passes through two slabs
    and is the one with the most evidence."""
    best, close = -1, np.ones(len(path), bool)
    for low in range(len(path)):
        for high in range(low + 2, len(path)):
            slope = (path[high, :2] - path[low, :2]) / (heights[high] - heights[low])
            if np.hypot(*slope) > 0.25:
                continue
            away = np.hypot(*(path[:, :2] - path[low, :2] - slope * (heights - heights[low])[:, None]).T)
            evidence = np.sum(np.maximum(1 - (away / 0.12) ** 2, 0) * path[:, 3])
            if evidence > best:
                best, close = evidence, away < 0.12
    return close


def lower_stem(slabs, larger):
    """Return the rings of the straight part of the lower stem, their heights, the typical fit of a ring, and the radius
    at 1.3 m. larger: see axis_forms.py."""
    height = slabs.top - slabs.floor
    count = max(int(np.ceil(0.45 * len(slabs.fits))), 3)
    heights = slabs.heights[:count]
    rings = [slabs.best(fits * (RADII[:, None, None] / 0.1) ** larger, 0.035, 0.30) for fits in slabs.fits[:count]]
    usual = max(np.median([ring[:, 3].max() for ring in rings]), 1e-6)
    # some files contain several stems; the target tree is in the centre
    path = ring_path(rings, [-ring[:, 3] / usual + 0.15 * ((ring[:, 0] - slabs.middle[0]) ** 2
                                                           + (ring[:, 1] - slabs.middle[1]) ** 2) for ring in rings])
    straight = straight_part(path, heights)
    sure, breast = straight & (heights - slabs.floor > 0.8), 0.12
    if sure.any():
        left = np.clip((height - (heights[sure] - slabs.floor)) / (height - 1.3), 0.05, 1.2)
        breast = float(np.median(path[sure, 2] / left**0.75))
    return path[straight], heights[straight], usual, breast


def upper_stem(slabs, lower, apex=None):
    """Find the rings of all slabs near a smooth line through the lower stem and, if given, the tree top. Returns the
    rings and how much evidence supports them above the lower stem."""
    rings, heights, usual, breast = lower
    floor, height, reached = slabs.floor, slabs.top - slabs.floor, heights.max()
    if apex is None:
        known, weights, degree = (heights - floor) / height, None, 1
        places = rings[:, :2]
    else:
        known = (np.r_[heights, slabs.top] - floor) / height
        weights = np.r_[np.full(len(rings), 1.0), 0.6 * np.sqrt(len(rings))]
        degree = 2 if len(rings) >= 4 else 1
        places = np.vstack([rings[:, :2], apex])
    line = [np.polyfit(known, places[:, axis], degree, w=weights) for axis in (0, 1)]
    choices, costs = [], []
    for fits, middle in zip(slabs.fits, slabs.heights):
        at_x, at_y = (np.clip(np.polyval(curve, (middle - floor) / height), cells[5], cells[-6])
                      for curve, cells in zip(line, (slabs.columns, slabs.lines)))
        window = 0.20
        if middle > reached and apex is not None:
            between = (middle - reached) / max(slabs.top - reached, 1e-6)
            window += 0.9 * between * (1 - between)
        elif middle > reached:
            window = min(window + 0.05 * (middle - reached), 0.7)
        radius = generic_taper(middle - floor, height, breast)
        near = (slabs.columns[:, None] - at_x) ** 2 + (slabs.lines[None] - at_y) ** 2 < window**2
        ring = slabs.best(fits, 0.6 * radius - 0.006, 1.35 * radius + 0.006, near)
        away = np.hypot(ring[:, 0] - at_x, ring[:, 1] - at_y)
        choices.append(ring)
        costs.append(-1.5 * ring[:, 3] / max(ring[:, 3].max(), 0.35 * usual) + 0.5 * (away / window) ** 2
                     + 0.5 * ((ring[:, 2] - radius) / (0.25 * radius + 0.004)) ** 2)
    path = ring_path(choices, costs)
    above = (slabs.heights > reached) & (slabs.heights - floor < 0.85 * height)
    return path, float(np.clip(path[above, 3], 0, None).sum())


@njit(cache=True)
def normal_equations(points, floor, step, line, outside, inside, matrix, gradient, weight):
    """Add the points to the normal equations of the fit of the axis (x, y, radius). Tukey weights are used with
    different widths outside and inside the bark; matrix is stored in banded form. step: distance between the nodes;
    weight: sum of the weights at every node."""
    for i in range(len(points)):
        place = (points[i, 2] - floor) / step
        node = int(place)
        if node < 0 or node >= len(line) - 1:
            continue
        up = place - node
        centre_x = line[node, 0] * (1 - up) + line[node + 1, 0] * up
        centre_y = line[node, 1] * (1 - up) + line[node + 1, 1] * up
        radius = line[node, 2] * (1 - up) + line[node + 1, 2] * up
        off_x, off_y = points[i, 0] - centre_x, points[i, 1] - centre_y
        away = np.sqrt(off_x * off_x + off_y * off_y) + 1e-9
        error = away - radius
        share = error / (outside if error > 0 else inside)
        if abs(share) >= 1:
            continue
        pull = (1 - share * share) ** 2
        by_x, by_y = -off_x / away, -off_y / away
        slopes = (by_x * (1 - up), by_y * (1 - up), -(1 - up), by_x * up, by_y * up, -up)
        for first in range(6):
            at = 3 * node + first
            gradient[at] -= pull * slopes[first] * error
            for second in range(first, 6):
                matrix[second - first, at] += pull * slopes[first] * slopes[second]
        weight[node] += pull * (1 - up)
        weight[node + 1] += pull * up


def add_smoothness(matrix, gradient, line, strengths):
    """Add the penalty on the second differences of x, y and radius along the axis."""
    difference = (1.0, -2.0, 1.0)
    for column, strength in enumerate(strengths):
        values = line[:, column]
        bend = values[:-2] - 2 * values[1:-1] + values[2:]
        at = 3 * np.arange(len(line) - 2) + column
        for first in range(3):
            np.add.at(gradient, at + 3 * first, -strength * difference[first] * bend)
            for second in range(first, 3):
                np.add.at(matrix[3 * (second - first)], at + 3 * first,
                          strength * difference[first] * difference[second])


def refined(points, slabs, rings, breast, form):
    """Fit axis and radius to the points. Returns the heights of the nodes, the axis (x, y, radius) and the weight of
    the points at every node."""
    floor, height = slabs.floor, slabs.top - slabs.floor
    node, rounds = form["node"], form["rounds"]
    nodes = floor + node * np.arange(int(np.ceil(height / node)) + 1)
    line = np.column_stack([np.interp(nodes, slabs.heights, rings[:, column]) for column in range(3)])
    usual = generic_taper(nodes - floor, height, breast)
    centre_x, centre_y, radius = (np.interp(points[:, 2], nodes, line[:, column]) for column in range(3))
    near = points[np.hypot(points[:, 0] - centre_x, points[:, 1] - centre_y) < radius + 0.12].astype(np.float64)
    if len(near) > MOST_POINTS:
        near = near[::int(np.ceil(len(near) / MOST_POINTS))]
    near = np.ascontiguousarray(near)
    density = len(near) / len(nodes)
    strengths = [share * density * form["stiffness"] for share in (0.02, 0.02, 0.05)]
    for count in range(rounds):
        done = min(count / (rounds * 0.6), 1.0)
        matrix, gradient, weight = np.zeros((7, 3 * len(nodes))), np.zeros(3 * len(nodes)), np.zeros(len(nodes))
        normal_equations(near, floor, node, line, 0.08 * (1 - done) + 0.03 * done, 0.10 * (1 - done) + 0.05 * done,
                         matrix, gradient, weight)
        matrix[0] += 1e-3 * density + 1e-6
        matrix[0, 2::3] += 0.02 * density  # weak pull of the radius towards the typical taper
        gradient[2::3] += 0.02 * density * (usual - line[:, 2])
        add_smoothness(matrix, gradient, line, strengths)
        step = np.clip(solveh_banded(matrix, gradient, lower=True).reshape(-1, 3), -0.04, 0.04)
        line = line + step
        line[:, 2] = np.clip(line[:, 2], 0.008, 0.40)
        if count > rounds * 0.6 and np.abs(step).max() < 2e-4:
            break
    return nodes, line, weight


def ground_axis(points, slabs, form):
    """Return the axis of a cloud whose points are sorted by height. slabs: its rings (SlabRings); form: one of
    AXIS_FORMS. Returns the heights of the nodes, axis (x, y, radius) and weights there, ground height and tree
    height (m), radius at 1.3 m, whether the stem ends at the tree top, and the evidence for that."""
    lower = lower_stem(slabs, form["larger"])
    apex = np.median(points[points[:, 2] > slabs.top - 0.5][:, :2], 0)
    # the highest points may belong to a neighbouring tree, so the path with more evidence is used
    to_apex, with_apex = upper_stem(slabs, lower, apex)
    straight_on, without = upper_stem(slabs, lower)
    ends_there = with_apex >= without
    nodes, line, weight = refined(points, slabs, to_apex if ends_there else straight_on, lower[3], form)
    return {"heights": nodes, "line": line, "weight": weight, "floor": slabs.floor, "height": slabs.top - slabs.floor,
            "breast": lower[3], "apex": ends_there, "evidence": max(with_apex, without)}
