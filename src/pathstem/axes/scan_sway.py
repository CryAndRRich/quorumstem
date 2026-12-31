"""Separates the scans of an FI tree and estimates how the stem swayed between them. The file contains the scans one
after the other, each from the top of the tree to the ground. In the upper stem, the arcs of different scans do not lie
on one circle, so every scan gets its own axis and all scans share one radius."""
import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve

from slab_rings import generic_taper

BLOCK, JUMP, MOST_SCANS = 12, 2.5, 30  # points per block; height of a jump (m); most jumps in a valid file
SLAB_ROUNDS, JOINT_ROUNDS = 10, 12


def steps_up(heights):
    """Return the blocks of points after which the median height jumps up."""
    count = len(heights)
    padded = np.pad(heights, 2, mode="edge")
    before = np.median(np.stack([padded[0:count - 1], padded[1:count], padded[2:count + 1]]), 0)
    after = np.median(np.stack([padded[3:count + 2], padded[4:count + 3],
                                padded[np.minimum(np.arange(5, count + 4), count + 3)]]), 0)
    high, found, at = after - before > JUMP, [], 0
    while at < len(high):
        end = at
        while end < len(high) and high[end]:
            end += 1
        if end > at:
            found.append(at + int(np.argmax(heights[at + 1:end + 1] - heights[at:end])))
        at = end + 1
    return found


def split_scans(heights, near):
    """Return the scan number of every point. heights: in the order of the file; near: points close to the stem, whose
    heights only decrease within a scan."""
    scans, places = np.zeros(len(heights), np.uint8), np.flatnonzero(near)
    blocks = len(places) // BLOCK
    if blocks < 30:
        return scans
    borders = steps_up(np.median(heights[places[:blocks * BLOCK]].reshape(blocks, BLOCK), 1))
    if len(borders) > MOST_SCANS:
        return scans
    start = 0
    for number, block in enumerate(borders, 1):
        low, high = int(places[block * BLOCK]), int(places[min((block + 2) * BLOCK, len(places)) - 1])
        part = heights[low:high + 1]
        if len(part) > 60:  # largest step of a running median over 15 points
            medians = np.median(np.lib.stride_tricks.sliding_window_view(part, 15), 1)
            border = low + 15 + int(np.argmax(medians[15:] - medians[:-15]))
        else:
            border = low + 1 + int(np.argmax(np.diff(part)))
        start = min(max(border, start + 1), len(heights))
        scans[start:] = number
    return scans


@njit(cache=True)
def slab_fit(x, y, scan, centres, radius, spread, full):
    """Fit one common radius and one centre per scan to the points of a slab, staying close to the starting values. The
    centres are changed in place. Returns the radius and the weight of every scan."""
    scans, before, first_radius = len(centres), centres.copy(), radius
    size = 2 * scans + 1
    count, weight = np.zeros(scans), np.zeros(scans)
    for i in range(len(x)):
        count[scan[i]] += 1
    for number in range(SLAB_ROUNDS):
        done = min(number / (SLAB_ROUNDS - 3.0), 1.0)
        band = 0.035 * (1 - done) + 0.015 * done
        matrix, gradient = np.zeros((size, size)), np.zeros(size)
        weight[:] = 0
        for i in range(len(x)):
            own = scan[i]
            off_x, off_y = x[i] - centres[own, 0], y[i] - centres[own, 1]
            away = np.sqrt(off_x * off_x + off_y * off_y) + 1e-9
            error = away - radius
            share = error / (band if error > 0 else 1.4 * band)
            if abs(share) >= 1:
                continue
            pull = (1 - share * share) ** 2
            weight[own] += pull
            pull *= min(1.0, full / count[own]) / (spread * spread)
            by_x, by_y = -off_x / away, -off_y / away
            at = 1 + 2 * own
            gradient[0] += pull * error
            gradient[at] -= pull * by_x * error
            gradient[at + 1] -= pull * by_y * error
            matrix[0, 0] += pull
            matrix[0, at] -= pull * by_x
            matrix[0, at + 1] -= pull * by_y
            matrix[at, at] += pull * by_x * by_x
            matrix[at, at + 1] += pull * by_x * by_y
            matrix[at + 1, at + 1] += pull * by_y * by_y
        matrix[0, 0] += 1 / 0.004**2
        gradient[0] += (first_radius - radius) / 0.004**2
        for own in range(scans):
            for axis in range(2):
                at = 1 + 2 * own + axis
                matrix[at, at] += 1 / 0.010**2
                gradient[at] += (before[own, axis] - centres[own, axis]) / 0.010**2
        for i in range(size):
            for j in range(i + 1, size):
                matrix[j, i] = matrix[i, j]
        step = np.linalg.solve(matrix, gradient)
        radius = min(max(radius + min(max(step[0], -0.01), 0.01), 0.006), 0.4)
        for own in range(scans):
            for axis in range(2):
                centres[own, axis] += min(max(step[1 + 2 * own + axis], -0.015), 0.015)
    return radius, weight


def track(points, scan, scans, nodes, line, shrink, form):
    """Follow the centres of the scans (relative to the common axis) and the common radius from node to node, first
    upwards from 1 m above the lowest node, then downwards. shrink: typical ratio between the radius of a node and that
    of the node below. Returns both for every node."""
    height, step = points[:, 2], nodes[1] - nodes[0]
    centres, radii = np.zeros((len(nodes), scans, 2)), np.zeros(len(nodes))
    start = min(max(int(1.0 / step), 1), len(nodes) - 1)
    for order in (range(start, len(nodes)), range(start - 1, -1, -1)):
        if order.step > 0:
            radius, centre = float(np.median(line[start:start + int(2 / step) + 1, 2])), np.zeros((scans, 2))
        else:
            radius, centre = radii[start], centres[start].copy()
        speed = np.zeros((scans, 2))
        for node in order:
            low, high = np.searchsorted(height, [nodes[node] - 0.6 * step, nodes[node] + 0.6 * step])
            if order.step < 0:
                radius = radius * (1 / max(shrink[node], 0.5))
            elif node != start:
                radius = radius * shrink[node - 1]
            expected = centre + speed * step
            x, y = ((points[low:high, axis] - np.interp(height[low:high], nodes, line[:, axis])).astype(np.float64)
                    for axis in (0, 1))
            own = scan[low:high]
            near = np.abs(np.hypot(x - expected[own, 0], y - expected[own, 1]) - radius) < 0.045
            x, y, own = x[near], y[near], own[near]
            if len(x) > 6000:
                some = np.linspace(0, len(x) - 1, 6000).astype(int)
                x, y, own = x[some], y[some], own[some]
            if len(x) > 10:
                found = expected.copy()
                radius, weight = slab_fit(x, y, own, found, radius, form["spread"], form["full"])
                seen = weight > 8
                share = np.where(seen, 0.35, 0.0)[:, None]
                speed = np.clip((1 - share) * speed * np.where(seen, 1.0, 0.9)[:, None]
                                + share * ((found - centre) / step), -0.06, 0.06)
                centre = found
            else:
                speed, centre = speed * 0.9, expected
            centres[node], radii[node] = centre, radius
    return centres, radii


@njit(cache=True)
def joint_equations(points, scan, sway, nodes, radii, band, spread, share, matrix, gradient, weight):
    """Add the points to the normal equations for all radii and for all centres (ordered by node, scan and
    coordinate)."""
    count, scans, step = len(radii), sway.shape[1], nodes[1] - nodes[0]
    for i in range(len(points)):
        place = (points[i, 2] - nodes[0]) / step
        node, own = int(place), scan[i]
        if node < 0 or node >= count - 1:
            continue
        up = place - node
        off_x = points[i, 0] - (sway[node, own, 0] * (1 - up) + sway[node + 1, own, 0] * up)
        off_y = points[i, 1] - (sway[node, own, 1] * (1 - up) + sway[node + 1, own, 1] * up)
        away = np.sqrt(off_x * off_x + off_y * off_y) + 1e-9
        error = away - (radii[node] * (1 - up) + radii[node + 1] * up)
        part = error / (band if error > 0 else 1.4 * band)
        if abs(part) >= 1:
            continue
        pull = (1 - part * part) ** 2 * share[node, own] / (spread * spread)
        by_x, by_y = -off_x / away, -off_y / away
        low, high = count + 2 * (node * scans + own), count + 2 * ((node + 1) * scans + own)
        at = (node, node + 1, low, high, low + 1, high + 1)
        slopes = (-(1 - up), -up, by_x * (1 - up), by_x * up, by_y * (1 - up), by_y * up)
        for first in range(6):
            gradient[at[first]] -= pull * slopes[first] * error
            for second in range(6):
                matrix[at[first], at[second]] += pull * slopes[first] * slopes[second]
        weight[node, own] += (1 - part * part) ** 2 * (1 - up)
        weight[node + 1, own] += (1 - part * part) ** 2 * up


def joint_fit(points, scan, nodes, line, sway, radii, usual, form):
    """Fit the axes of all scans and the common radius together, with a smoothness penalty and a pull of the radius
    towards the typical one. Returns both and the weight of every scan at every node."""
    count, scans = len(nodes), sway.shape[1]
    off_x, off_y = (points[:, axis] - np.interp(points[:, 2], nodes, line[:, axis]) for axis in (0, 1))
    around = np.c_[off_x, off_y, points[:, 2]].astype(np.float64)
    difference = np.zeros((count - 2, count))
    for i in range(count - 2):
        difference[i, i:i + 3] = (1, -2, 1)
    bend = difference.T @ difference
    size = count + 2 * count * scans
    places = [(own, axis, count + 2 * (np.arange(count) * scans + own) + axis) for own in range(scans)
              for axis in (0, 1)]
    fixed = np.zeros((size, size))
    fixed[:count, :count] += bend / 0.0015**2
    for _, _, at in places:
        fixed[np.ix_(at, at)] += bend / 0.003**2 + np.eye(count) / 0.3**2
    fixed[np.arange(count), np.arange(count)] += 1 / 0.02**2
    below = np.clip(((points[:, 2] - nodes[0]) / (nodes[1] - nodes[0])).astype(int), 0, count - 1)
    for number in range(JOINT_ROUNDS):
        away = np.hypot(around[:, 0] - sway[below, scan, 0], around[:, 1] - sway[below, scan, 1])
        near = np.abs(away - np.interp(points[:, 2], nodes, radii)) < 0.05
        seen, weight = np.zeros((count, scans)), np.zeros((count, scans))
        np.add.at(seen, (below[near], scan[near]), 1)
        matrix, gradient = fixed.copy(), np.zeros(size)
        gradient[:count] += (usual - radii) / 0.02**2 - bend @ radii / 0.0015**2
        for own, axis, at in places:
            gradient[at] -= bend @ sway[:, own, axis] / 0.003**2 + sway[:, own, axis] / 0.3**2
        joint_equations(around[near], scan[near], sway, nodes, radii, 0.03 if number < 3 else 0.015,
                        form["spread"], np.minimum(1.0, form["full"] / np.maximum(seen, 1)), matrix, gradient, weight)
        step = np.clip(cho_solve(cho_factor(matrix, lower=True, check_finite=False), gradient, check_finite=False),
                       -0.02, 0.02)
        radii = np.clip(radii + step[:count], 0.006, 0.4)
        sway = sway + step[count:].reshape(count, scans, 2)
        if number > 5 and np.abs(step).max() < 2e-4:
            break
    return sway, radii, weight


def scan_frame(points, order, axis, form):
    """Extend the axis (from ground_axis) of an FI tree by its scans: scan number of every point, displacement of every
    scan from the common axis, radius, tracked radius, and weight of every scan. order: position of every point in the
    file."""
    height, nodes, line = points[:, 2], axis["heights"], axis["line"]
    centre_x, centre_y, radius = (np.interp(height, nodes, line[:, column]) for column in range(3))
    away = np.hypot(points[:, 0] - centre_x, points[:, 1] - centre_y)
    near, in_file = np.zeros(len(points), bool), np.empty(len(points), np.float32)
    near[order] = away < np.maximum(radius, 0.06) + 0.15
    in_file[order] = height
    scan = split_scans(in_file, near)[order].astype(np.int64)
    scans, close = int(scan.max()) + 1, away < radius + 0.45
    usual = generic_taper(nodes - float(axis["floor"]), float(axis["height"]), 1.0)
    centres, tracked = track(points[close], scan[close], scans, nodes, line, usual[1:] / usual[:-1],
                             form)
    sway, radii, seen = joint_fit(points[close], scan[close], nodes, line, centres, tracked,
                                  usual * np.median(tracked[4:14] / usual[4:14]), form)
    return {**axis, "scan": scan, "sway": sway, "radius": radii, "tracked": tracked, "seen": seen}


def one_scan(points, axis):
    """Return the axis in the form of scan_frame for a tree whose points are treated as one scan."""
    nodes, radius = len(axis["heights"]), axis["line"][:, 2]
    return {**axis, "scan": np.zeros(len(points), np.int64), "sway": np.zeros((nodes, 1, 2)), "radius": radius,
            "tracked": radius, "seen": axis["weight"][:, None]}
