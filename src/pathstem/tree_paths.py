"""Computes all measurements of PathStem for one tree, directly from its laz file."""
import numpy as np

from airborne_axis import airborne_axis
from airborne_model import tree_facts
from axis_forms import AXIS_FORMS
from bark_measures import bark_measures, metric_heights
from circle_path import consensus_path
from circle_search import Slices, circle_sets
from cloud import read_points
from common import source
from ground_axis import ground_axis
from scan_sway import one_scan, scan_frame
from slab_rings import SlabRings

SETS = {"narrow": 0.10, "wide": 0.20}  # half widths (m) of the slices with fitted weights
PATHS = {"plain": {}, "firm": {"tolerance": 0.010, "by_radius": 3.0, "by_centre": 1.5},
         "light": {"by_radius": 0.3, "by_centre": 0.15, "half": 0.1}}


def sorted_cloud(path):
    """Read a cloud. Returns the points (float32) relative to a local origin, sorted by height, and their positions in
    the file."""
    points = read_points(path)[0]
    points[:, :2] -= np.floor(points[:, :2].mean(0))
    points = points.astype(np.float32)
    order = np.argsort(points[:, 2], kind="stable")
    return points[order], order


def one_search(points, order, scans, slabs, number):
    """Measure a tree scanned from the ground with the axis of this number and its own random circles. scans: treat the
    scans apart. Returns `measures`, the heights `slices`, `radii` of the axis there, and `sets` (circles) and `paths`
    at these heights."""
    form = AXIS_FORMS[number]
    axis = ground_axis(points, slabs, form)
    frame = scan_frame(points, order, axis, form) if scans else one_scan(points, axis)
    slices = Slices(points, frame, number)
    return {"measures": bark_measures(points, frame, False)[1], "slices": slices.heights, "radii": slices.radii,
            "sets": {name: circle_sets(slices, half) for name, half in SETS.items()},
            "paths": {name: consensus_path(slices, **settings) for name, settings in PATHS.items()}}


def measured(path):
    """Measure a tree. For NO: `measures` at the heights `at` and `facts` of the whole tree. For FI and SE: `draws`, one
    search for every form of the axis."""
    points, order = sorted_cloud(path)
    kind, top = source(path.stem), float(points[-1, 2])
    if kind == "NO":
        axis = airborne_axis(points)
        at, measures = bark_measures(points, one_scan(points, axis), True)
        return {"at": at, "height": axis["height"], "top": top, "measures": measures, "facts": tree_facts(points, axis)}
    slabs = SlabRings(points)
    return {"at": metric_heights(slabs.top), "height": slabs.top - slabs.floor, "top": top,
            "draws": [one_search(points, order, kind == "FI", slabs, number) for number in range(len(AXIS_FORMS))]}
