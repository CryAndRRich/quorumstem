"""NeighbourPull: real stems have no bumps that are only about one metre long. Every diameter is therefore moved towards
the straight line between its neighbours at the next heights of the metric.
StemCurve does the same for the sparse clouds of NO, whose profiles also carry longer waves: every diameter is moved
towards one smooth curve through the whole stem.
How far the diameters move is learnt per source from labelled trees that were not used to make their profiles."""
import numpy as np

from stem_metric import eval_heights


def pulls(heights, diameters):
    """Return the distance of every diameter from the line between its neighbours, and 0 at both ends."""
    out = np.zeros(len(heights))
    if len(heights) > 2:
        part = (heights[1:-1] - heights[:-2]) / (heights[2:] - heights[:-2])
        out[1:-1] = diameters[:-2] + part * (diameters[2:] - diameters[:-2]) - diameters[1:-1]
    return out


def to_neighbours(profile, heights):
    """Return the way of NeighbourPull for a profile (heights, diameters) at the given heights."""
    return pulls(heights, np.interp(heights, *profile))


def to_curve(stiffness):
    """Return the function that gives the way of StemCurve. The curve has the smallest sum of squared distances plus
    stiffness times the sum of squared third differences, at the heights of the metric over the whole stem."""
    def way(profile, heights):
        knots = eval_heights(profile[0][0], profile[0][-1])
        diameters = np.interp(knots, *profile)
        bends = np.diff(np.eye(len(knots)), n=3, axis=0)
        curve = np.linalg.solve(np.eye(len(knots)) + stiffness * bends.T @ bends, diameters)
        curve = np.maximum(curve, diameters.min())  # near the tip the curve can fall below zero
        return np.interp(heights, knots, curve - diameters)
    return way


def strength(way, error, weight):
    """Return the share of the way that gives the lowest squared error, at least 0, and that error. The arguments are
    lists with one array per tree."""
    way, error, weight = (np.concatenate(values) for values in (way, error, weight))
    share = max(0.0, float(-np.sum(weight * way * error) / max(np.sum(weight * way ** 2), 1e-12)))
    return share, float(np.sum(weight * (error + share * way) ** 2))


def moved(profile, way, share):
    """Move the diameters of a profile (heights, diameters) by this share of the way, with linear interpolation between
    the heights of the metric."""
    heights, diameters = profile
    knots = eval_heights(heights[0], heights[-1])
    return heights, diameters + np.interp(heights, knots, share * way(profile, knots), left=0, right=0)
