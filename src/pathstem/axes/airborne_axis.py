"""Stem axis and radius of a tree scanned from the air, without labels. Only few points lie on the stem, so the lower
stem is described by one straight cone: first a line through pairs of points, then a fit of the whole cone. Above it,
the axis bends towards the tree top."""
import numpy as np
from numba import njit
from scipy.optimize import minimize

from slab_rings import bounds, generic_taper

NODE = 0.25  # distance between the nodes of the axis (m)
SLAB = 0.5  # height of the slabs in which points are counted (m)
NEAR = 0.25  # distance from the line (m)
PAIRS, MOST_POINTS = 4000, 12000
LOWER = 0.40  # height range used as the lower stem, as a share of the tree height


@njit(cache=True)
def best_line(points, low, slabs, pairs, most, apex, height, foot, has_foot):
    """Return the pair of points that gives the best nearly vertical line. The score is the number of points close to
    the line, minus the number expected from its surroundings. Every slab counts at most `most` points, so that dense
    foliage in a few slabs does not win over a stem that is visible everywhere."""
    best, chosen = -1.0, 0
    close, around = np.zeros(slabs), np.zeros(slabs)
    for number in range(len(pairs)):
        first, second = points[pairs[number, 0]], points[pairs[number, 1]]
        rise = second[2] - first[2]
        if abs(rise) < 2.0:
            continue
        slope_x, slope_y = (second[0] - first[0]) / rise, (second[1] - first[1]) / rise
        if slope_x * slope_x + slope_y * slope_y > 0.0225:
            continue
        close[:] = 0
        around[:] = 0
        for i in range(len(points)):
            up = points[i, 2] - first[2]
            off_x = points[i, 0] - first[0] - slope_x * up
            off_y = points[i, 1] - first[1] - slope_y * up
            away = off_x * off_x + off_y * off_y
            if away < 4 * NEAR * NEAR:
                slab = int((points[i, 2] - low) / SLAB)
                if 0 <= slab < slabs:
                    if away < NEAR * NEAR:
                        close[slab] += 1
                    else:
                        around[slab] += 1
        score = 0.0
        for slab in range(slabs):
            score += min(max(close[slab] - around[slab] / 3.0, 0.0), most)
        # the line must point towards the tree top
        off_x = first[0] + slope_x * (height - first[2]) - apex[0]
        off_y = first[1] + slope_y * (height - first[2]) - apex[1]
        score *= np.exp(-0.5 * (off_x * off_x + off_y * off_y) / 0.8**2)
        if has_foot:  # and start at the stem base
            off_x, off_y = first[0] - slope_x * first[2] - foot[0], first[1] - slope_y * first[2] - foot[1]
            score *= np.exp(-0.5 * (off_x * off_x + off_y * off_y) / 0.4**2)
        if score > best:
            best, chosen = score, number
    return chosen


def start_line(points, floor, height, apex):
    """Return x and y of the stem at the ground and its slopes."""
    above = points[:, 2] - floor
    low, high = 0.5, LOWER * height
    inside = (above > low) & (above < high)
    lower = np.c_[points[inside, 0], points[inside, 1], above[inside]].astype(np.float64)
    rng = np.random.default_rng(0)
    if len(lower) > MOST_POINTS:
        lower = lower[rng.choice(len(lower), MOST_POINTS, replace=False)]
    lower = np.ascontiguousarray(lower[np.argsort(lower[:, 2])])
    drawn = rng.uniform(low, high, (PAIRS, 2))  # spread evenly over the height
    pairs = np.clip(np.searchsorted(lower[:, 2], drawn), 0, len(lower) - 1).astype(np.int64)
    slabs = int(np.ceil((high - low) / SLAB))
    most = max(np.median(np.histogram(lower[:, 2], slabs)[0]) * 0.5, 6.0)
    # position of the stem base, if the lowest points form one compact group
    ground, foot, has_foot = points[above < 0.4, :2], np.zeros(2), False
    if len(ground) >= 15:
        foot[:] = np.median(ground, 0)
        has_foot = bool(np.median(np.hypot(*(ground - np.median(ground, 0)).T)) < 0.35)
    first, second = lower[pairs[best_line(lower, low, slabs, pairs, most, apex.astype(np.float64), height, foot,
                                          has_foot)]]
    slope_x, slope_y = (second[:2] - first[:2]) / (second[2] - first[2])
    line = np.array([first[0] - slope_x * first[2], first[1] - slope_y * first[2], slope_x, slope_y])
    for reach in (0.3, 0.25, 0.25):  # centre of the points around the line
        off_x = lower[:, 0] - line[0] - line[2] * lower[:, 2]
        off_y = lower[:, 1] - line[1] - line[3] * lower[:, 2]
        near = np.hypot(off_x, off_y) < reach
        if near.sum() > 20:
            by_x, by_y = (np.polyfit(lower[near, 2], off[near], 1) for off in (off_x, off_y))
            line += np.array([by_x[1], by_y[1], by_x[0], by_y[0]])
    return line


@njit(cache=True)
def cone_score(points, middle, height, cone, band):
    """Return the number of points on the surface of a cone, minus those expected from the surroundings and those
    inside. cone: x and y at the height `middle`, their slopes, and the radius at 1.3 m."""
    on, inside, clutter = 0.0, 0.0, 0.0
    area_on, area_clutter = 0.0, 0.0
    for i in range(len(points)):
        above = points[i, 2]
        left = (height - above) / (height - 1.3)
        left = min(max(left, 0.0), 1.2)
        radius = max(cone[4] * left**0.75, 0.01)
        off_x = points[i, 0] - cone[0] - cone[2] * (above - middle)
        off_y = points[i, 1] - cone[1] - cone[3] * (above - middle)
        error = np.sqrt(off_x * off_x + off_y * off_y) - radius
        if abs(error) < band:
            on += 1 - (error / band) ** 2
        elif error < 0:
            inside += 1.0
        elif 0.10 < error < 0.25:
            clutter += 1.0
        area_on += radius * 2 * band * 2 / 3
        area_clutter += (0.25 - 0.10) * (radius + 0.175)
    return on - clutter * area_on / max(area_clutter, 1e-9) - 0.7 * inside


@njit(cache=True)
def cone_grid(points, middle, height, start, shifts, radii, band):
    """Compute cone_score for all combinations of shifts and radii around the start."""
    scores = np.zeros((len(shifts), len(shifts), len(radii)))
    cone = start.copy()
    for i in range(len(shifts)):
        for j in range(len(shifts)):
            for k in range(len(radii)):
                cone[0], cone[1], cone[4] = start[0] + shifts[i], start[1] + shifts[j], radii[k]
                scores[i, j, k] = cone_score(points, middle, height, cone, band)
    return scores


def lower_cone(points, floor, height, line):
    """Fit the cone of the lower stem. Returns the cone (as in cone_score), the height `middle`, and the upper end of
    the lower stem."""
    above = points[:, 2] - floor
    low, high = 0.7, LOWER * height
    by_x, by_y = np.array([line[2], line[0]]), np.array([line[3], line[1]])
    inside = (above > low) & (above < high)
    lower = np.c_[points[inside, 0], points[inside, 1], above[inside]].astype(float)
    near = np.hypot(lower[:, 0] - np.polyval(by_x, lower[:, 2]), lower[:, 1] - np.polyval(by_y, lower[:, 2])) < 0.75
    lower = np.ascontiguousarray(lower[near])
    middle = 0.5 * (low + high)
    shifts, radii = np.arange(-0.24, 0.2401, 0.03), np.arange(0.05, 0.281, 0.015)
    best, cone = -1e9, None
    for tilt_x in (-0.02, 0.0, 0.02):
        for tilt_y in (-0.02, 0.0, 0.02):
            start = np.array([np.polyval(by_x, middle), np.polyval(by_y, middle), by_x[0] + tilt_x, by_y[0] + tilt_y,
                              0.0])
            scores = cone_grid(lower, middle, height, start, shifts, radii, 0.06)
            i, j, k = np.unravel_index(np.argsort(scores.ravel())[-1], scores.shape)
            if scores[i, j, k] > best:
                best, cone = scores[i, j, k], start + [shifts[i], shifts[j], 0.0, 0.0, radii[k]]
    for band in (0.06, 0.045):
        corners = np.vstack([cone, cone + np.diag([0.02, 0.02, 0.006, 0.006, 0.015])])
        cone = minimize(lambda one: -cone_score(lower, middle, height, one, band) if 0.03 < one[4] < 0.35 else 1e9,
                        cone, method="Nelder-Mead",
                        options={"initial_simplex": corners, "maxiter": 600, "xatol": 1e-4, "fatol": 1e-3}).x
    return cone, middle, high


def airborne_axis(points):
    """Return the axis of a cloud whose points are sorted by height, in the same form as ground_axis."""
    floor, top = bounds(points[:, 2])
    height = top - floor
    apex = np.median(points[points[:, 2] > top - 0.4][:, :2], 0)
    cone, middle, reach = lower_cone(points, floor, height, start_line(points, floor, height, apex))
    breast = float(cone[4])
    slabs = floor + (np.arange(max(int(np.ceil(height)), 2)) + 0.5)
    nodes = floor + NODE * np.arange(int(np.ceil((top - floor) / NODE)) + 1)
    bend, line = np.clip((slabs - floor - reach) / (height - reach), 0, 1) ** 2, []
    for start, slope, end in zip(cone[:2], cone[2:4], apex):
        places = start + slope * (slabs - floor - middle) + bend * (end - (start + slope * (height - middle)))
        below = places[0] + (places[1] - places[0]) / (slabs[1] - slabs[0]) * (nodes - slabs[0])
        line.append(np.where(nodes < slabs[0], below, np.interp(nodes, slabs, places)))
    line = np.column_stack([*line, generic_taper(nodes - floor, height, breast)])
    return {"heights": nodes, "line": line, "weight": np.zeros(len(nodes)), "floor": floor, "height": height,
            "breast": breast, "apex": True, "evidence": 0.0}
