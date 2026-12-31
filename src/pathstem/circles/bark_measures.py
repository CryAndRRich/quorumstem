"""Measures the stem at every height of the metric: its diameter in several ways, the reliability of each value, and
features of the whole tree. No labels are used."""
import numpy as np
from numba import njit

WINDOWS = {"5": 0.05, "12": 0.12, "30": 0.30}  # half widths of the slices (m)
SECTORS = 36
MOST_POINTS = 20000
ROUNDS = 15


@njit(cache=True)
def tukey_circle(x, y, radius, outside, inside):
    """Fit a circle with Tukey weights that have different widths outside and inside the bark, starting at the origin.
    Returns x, y, radius and the spread of the points around the circle (-1 with too few points)."""
    centre_x, centre_y, spread = 0.0, 0.0, 0.0
    for number in range(ROUNDS):
        wide = 2.0 if number < 3 else 1.0
        matrix, gradient, total, squares = np.zeros((3, 3)), np.zeros(3), 0.0, 0.0
        for i in range(len(x)):
            off_x, off_y = x[i] - centre_x, y[i] - centre_y
            away = np.sqrt(off_x * off_x + off_y * off_y) + 1e-9
            error = away - radius
            share = error / (outside * wide if error > 0 else inside * wide)
            if abs(share) >= 1:
                continue
            pull = (1 - share * share) ** 2
            slopes = np.array([-off_x / away, -off_y / away, -1.0])
            for first in range(3):
                gradient[first] -= pull * slopes[first] * error
                for second in range(3):
                    matrix[first, second] += pull * slopes[first] * slopes[second]
            total += pull
            squares += pull * error * error
        if total < 5:
            return centre_x, centre_y, radius, -1.0
        matrix[0, 0] += 0.02 * total  # keeps the centre in place if the arc is short
        matrix[1, 1] += 0.02 * total
        matrix[2, 2] += 1e-6 * total
        step = np.minimum(np.maximum(np.linalg.solve(matrix, gradient), -0.02), 0.02)
        centre_x += step[0]
        centre_y += step[1]
        radius = max(radius + step[2], 0.005)
        spread = np.sqrt(squares / total)
    return centre_x, centre_y, radius, spread


def sector_radii(x, y, radius, band):
    """Return the median distance of the points near the bark in every sector, or NaN with fewer than 3 points."""
    away = np.sqrt(x * x + y * y)
    sector = np.clip(((np.arctan2(y, x) + np.pi) / (2 * np.pi) * SECTORS).astype(int), 0, SECTORS - 1)
    near = np.abs(away - radius) <= band
    inside = [away[near & (sector == number)] for number in range(SECTORS)]
    return np.array([np.median(part) if len(part) >= 3 else np.nan for part in inside])


def from_axis(points, frame):
    """Return x and y of all points relative to the axis of their own scan."""
    nodes, scan = frame["heights"], frame["scan"]
    place = np.clip((points[:, 2] - nodes[0]) / (nodes[1] - nodes[0]), 0, len(nodes) - 1.001)
    node = place.astype(np.int64)
    up = (place - node).astype(np.float32)
    away = []
    for axis in (0, 1):
        line, sway = frame["line"][:, axis].astype(np.float32), frame["sway"][:, :, axis].astype(np.float32)
        away.append(points[:, axis] - (line[node] * (1 - up) + line[node + 1] * up)
                    - (sway[node, scan] * (1 - up) + sway[node + 1, scan] * up))
    return away


def circle_measures(x, y, radius, airborne):
    """Return the fitted circle, the radii per sector and their quality for the points of a slice around the axis."""
    near = np.hypot(x, y) < radius + 0.10
    x, y = x[near], y[near]
    if len(x) > MOST_POINTS:
        x, y = x[::len(x) // MOST_POINTS + 1], y[::len(y) // MOST_POINTS + 1]
    centre_x, centre_y, fitted, spread = 0.0, 0.0, radius, -1.0
    if len(x) > 5:
        centre_x, centre_y, fitted, spread = tukey_circle(x, y, radius, *((0.05, 0.07) if airborne else (0.02, 0.03)))
    if not np.isfinite(fitted) or abs(fitted - radius) > 0.08:
        centre_x, centre_y, fitted, spread = 0.0, 0.0, radius, -1.0
    sectors = np.full(SECTORS, np.nan)
    if len(x) > 5:
        sectors = sector_radii(x - centre_x, y - centre_y, fitted, 0.05 if airborne else 0.02)
    covered = np.isfinite(sectors).mean()
    inside = float((np.hypot(x - centre_x, y - centre_y) < fitted - 0.03).mean()) if len(x) else 0.0
    return {"circle": 2 * fitted, "sectors": 2 * (np.nanmean(sectors) if covered > 0 else fitted),
            "quarter": 2 * (np.nanquantile(sectors, 0.25) if covered > 0 else fitted), "covered": covered,
            "spread": spread, "points": np.log1p(len(x)), "inside": inside,
            "off": float(np.hypot(centre_x, centre_y))}


def crown_width(away, above, height):
    """Return the distance from the axis within which 90 % of the points lie, for every metre of height, the mean of the
    three largest values, and the lowest metre that is at least half as wide."""
    metre = (above / 1.0).astype(int)
    width = np.array([np.quantile(away[metre == number], 0.9) if (metre == number).sum() > 10 else 0.0
                      for number in range(int(height) + 2)])
    widest = float(np.sort(width)[-3:].mean())
    return width, widest, float(np.argmax(width > 0.5 * widest))


def metric_heights(top):
    """Return the heights of the metric up to the top of the tree."""
    return np.concatenate([[0.6, 1.3], np.arange(2, np.floor(top) + 1.0)])


def bark_measures(points, frame, airborne):
    """Measure a cloud whose points are sorted by height. frame: its axis (scan_sway.py). Returns (heights, {name: value
    at every height})."""
    height, floor, tall, nodes = points[:, 2], float(frame["floor"]), float(frame["height"]), frame["heights"]
    top, scans = floor + tall, frame["sway"].shape[1]
    at = metric_heights(top)
    x, y = from_axis(points, frame)
    width, widest, crown_base = crown_width(np.hypot(x, y), height - floor, tall)
    swayed = np.hypot(*(frame["sway"] - frame["sway"].mean(1, keepdims=True)).transpose(2, 0, 1)).max(1)
    counts = np.histogram(height, np.arange(floor, top + 0.5, 0.5))[0].astype(float)
    radius, above = np.interp(at, nodes, frame["radius"]), at - floor
    breast = 2 * np.interp(1.3 + floor, nodes, frame["radius"])
    node = np.abs(nodes[:, None] - at).argmin(0)
    whole = {"axis": 2 * radius, "axis_weight": np.log1p(np.interp(at, nodes, frame["seen"].sum(1))),
             "merged": 2 * np.interp(at, nodes, frame["line"][:, 2]),  # fit to all scans together
             "tracked": 2 * np.interp(at, nodes, frame["tracked"]), "sway": np.interp(at, nodes, swayed),
             "scans": np.full(len(at), scans), "scans_seen": (frame["seen"][node] > 10).sum(1)}
    for step in (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0):
        whole[f"axis{step:+}"] = 2 * np.interp(at + step, nodes, frame["radius"]) - 2 * radius
    for name, half in WINDOWS.items():
        half = half * 3 + 0.15 if airborne else half
        slices = [slice(*np.searchsorted(height, [middle - half, middle + half])) for middle in at]
        rows = [circle_measures(x[part].astype(float), y[part].astype(float), float(own), airborne)
                for part, own in zip(slices, radius)]
        whole.update({f"{key}_{name}": np.array([row[key] for row in rows]) for key in rows[0]})
    taper = 2 * float(frame["breast"]) * np.clip((tall - above) / (tall - 1.3), 0, 1.2) ** 0.75
    slab = np.clip(above / 0.5, 0, len(counts) - 1).astype(int)
    whole.update({"at": at, "relative": above / tall, "height": tall, "below_top": top - at, "breast": breast,
                  "breast_line": 2 * float(frame["breast"]), "to_breast": whole["axis"] / max(breast, 0.03),
                  "taper": taper, "density": np.log1p(counts[slab]),
                  "width": width[np.clip(above, 0, len(width) - 1).astype(int)], "widest": widest,
                  "crown_base": crown_base, "in_crown": above - crown_base, "cloud": np.log(len(height)),
                  "apex": float(frame["apex"]), "evidence": float(frame["evidence"])})
    return at, {name: np.broadcast_to(np.asarray(values, float), len(at)) for name, values in whole.items()}
