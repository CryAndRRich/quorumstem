"""Finds many candidate circles in every slice: circles through three random points, scored by the points on them minus
the points inside. The labelled diameters of FI trees match circles fitted to all scans together: where the scans are
displaced, they follow the arcs that agree best. These candidates behave in the same way. The result depends on which
points were drawn, so the search is repeated with other random points for every form of the axis (axis_forms.py)."""
import numpy as np
from numba import njit

STEP = 0.25  # distance between slices (m)
THIN = 0.004  # cell size for thinning (m)
MOST_POINTS, FEWEST = 1500, 12
AWAY = 0.22  # largest distance between the axis and the centre of a circle (m)
INSIDE = 0.4  # penalty for a point inside a circle
SECTORS = 36


@njit(cache=True)
def on_circle(x, y, centre_x, centre_y, radius, tolerance):
    score = 0.0
    for i in range(len(x)):
        error = abs(np.sqrt((x[i] - centre_x) ** 2 + (y[i] - centre_y) ** 2) - radius) / tolerance
        if error < 1:
            score += 1 - error * error
    return score


@njit(cache=True)
def in_circle(x, y, centre_x, centre_y, radius):
    count = 0.0
    for i in range(len(x)):
        if (x[i] - centre_x) ** 2 + (y[i] - centre_y) ** 2 < radius * radius:
            count += 1
    return count


@njit(cache=True)
def thinned(x, y):
    """Keep one point per cell of size THIN."""
    column, line = np.floor(x / THIN).astype(np.int64), np.floor(y / THIN).astype(np.int64)
    cell = (column + 5000) * 10000 + line + 5000
    order, keep = np.argsort(cell), np.ones(len(x), np.bool_)
    for i in range(1, len(order)):
        if cell[order[i]] == cell[order[i - 1]]:
            keep[order[i]] = False
    return x[keep], y[keep]


@njit(cache=True)
def best_circles(x, y, smallest, largest, tolerance, draws, seed, most):
    """Return the `most` best circles (x, y, radius, score) that differ from each other, best first."""
    np.random.seed(seed)
    count = len(x)
    circles = np.zeros((most, 4))
    circles[:, 3] = -1e9
    for _ in range(draws):
        i, j, k = np.random.randint(count), np.random.randint(count), np.random.randint(count)
        first_x, first_y = x[j] - x[i], y[j] - y[i]
        second_x, second_y = x[k] - x[i], y[k] - y[i]
        area = 2 * (first_x * second_y - first_y * second_x)
        if abs(area) < 1e-6:
            continue
        first, second = first_x * first_x + first_y * first_y, second_x * second_x + second_y * second_y
        centre_x = (second_y * first - first_y * second) / area
        centre_y = (first_x * second - second_x * first) / area
        radius = np.sqrt(centre_x * centre_x + centre_y * centre_y)
        centre_x, centre_y = centre_x + x[i], centre_y + y[i]
        if radius < smallest or radius > largest or centre_x * centre_x + centre_y * centre_y > AWAY * AWAY:
            continue
        score = on_circle(x, y, centre_x, centre_y, radius, tolerance)
        score -= INSIDE * in_circle(x, y, centre_x, centre_y, radius - 2 * tolerance)
        if score <= circles[most - 1, 3]:
            continue
        # it replaces a weaker circle that is almost identical, or the worst one
        place, known = most - 1, False
        for m in range(most):
            if circles[m, 3] > -1e8 and (abs(circles[m, 0] - centre_x) + abs(circles[m, 1] - centre_y)
                                         + abs(circles[m, 2] - radius)) < 0.012:
                known, place = True, m
                break
        if known and circles[place, 3] >= score:
            continue
        circles[place, 0], circles[place, 1], circles[place, 2], circles[place, 3] = centre_x, centre_y, radius, score
        while place > 0 and circles[place, 3] > circles[place - 1, 3]:
            for column in range(4):
                circles[place, column], circles[place - 1, column] = circles[place - 1, column], circles[place, column]
            place -= 1
    return circles


@njit(cache=True)
def described(x, y, circles, tolerance):
    """Return for every circle: the share of sectors with points, the longest gap between them, and the share of points
    inside."""
    facts = np.zeros((len(circles), 3))
    for m in range(len(circles)):
        centre_x, centre_y, radius = circles[m, 0], circles[m, 1], circles[m, 2]
        hit = np.zeros(SECTORS, np.int64)
        inside, on = 0, 0
        for i in range(len(x)):
            off_x, off_y = x[i] - centre_x, y[i] - centre_y
            away = np.sqrt(off_x * off_x + off_y * off_y)
            if abs(away - radius) < tolerance:
                sector = int((np.arctan2(off_y, off_x) + np.pi) / (2 * np.pi) * SECTORS)
                hit[min(max(sector, 0), SECTORS - 1)] += 1
                on += 1
            elif away < radius - 2 * tolerance:
                inside += 1
        gap, longest = 0, 0
        for sector in range(2 * SECTORS):
            gap = gap + 1 if hit[sector % SECTORS] == 0 else 0
            longest = max(longest, gap)
        facts[m, 0] = np.sum(hit > 0) / SECTORS
        facts[m, 1] = min(longest, SECTORS) / SECTORS
        facts[m, 2] = inside / max(on + inside, 1)
    return facts


class Slices:
    """The slices of a tree in which circles are searched, around its axis (frame: scan_sway.py). draw: number of
    the search, from 0."""

    def __init__(self, points, frame, draw):
        self.points, self.frame, self.draw = points, frame, draw
        self.heights = np.arange(points[0, 2] + 0.3, points[-1, 2] - 0.3, STEP)
        self.radii = np.interp(self.heights, frame["heights"], frame["radius"])

    def circles(self, number, half, tolerance, draws, most, span):
        """Return the circles of a slice of +-half (x, y, radius, covered share of the circle) and the coordinates of
        its points. The centres and radii are limited to `span` times the radius of the axis."""
        height, radius, nodes = self.heights[number], float(self.radii[number]), self.frame["heights"]
        low, high = np.searchsorted(self.points[:, 2], [height - half, height + half])
        x, y = ((self.points[low:high, axis] - np.interp(height, nodes, self.frame["line"][:, axis])).astype(np.float64)
                for axis in (0, 1))
        near = np.hypot(x, y) < radius * 1.3 + AWAY
        x, y = x[near], y[near]
        if len(x) < FEWEST:
            return np.zeros((0, 4)), x, y
        x, y = thinned(x, y)
        if len(x) > MOST_POINTS:
            some = np.linspace(0, len(x) - 1, MOST_POINTS).astype(int)
            x, y = x[some], y[some]
        seed = 10000 * self.draw + number + 1
        circles = best_circles(x, y, span[0] * radius, span[1] * radius, tolerance, draws, seed, most)
        circles = circles[circles[:, 3] > 0]
        circles[:, 3] /= max(2 * np.pi * radius / THIN, 1.0)
        return circles, x, y


def circle_sets(slices, half):
    """Return the circles of all slices (slices, 24, 7): x, y, radius, support, coverage, gap and share of points
    inside. Unused entries are NaN."""
    sets = np.full((len(slices.heights), 24, 7), np.nan)
    for number in range(len(sets)):
        circles, x, y = slices.circles(number, half, 0.006, 800, 24, (0.5, 1.5))
        if len(circles):
            sets[number, :len(circles), :4] = circles
            sets[number, :len(circles), 4:] = described(x, y, circles, 0.006)
    return sets.astype(np.float32)
