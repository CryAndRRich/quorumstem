"""Determines when a grid network is evaluated, when its training stops, and which step is the best for each source."""
import json

import numpy as np

from common import SOURCES
from config import EARLY_STOP, EVAL_EARLY, EVAL_EVERY, MIN_STEPS, SMOOTH, tag


def evaluations(cfg, steps):
    """Return the steps after which a network is evaluated. A quick test run is evaluated three times."""
    if steps < 3 * EVAL_EVERY:
        third = max(steps // 3, 1)
        return {*range(third, steps + 1, third), steps}
    if "reads" in cfg:
        return {*cfg["reads"]}
    every, until = EVAL_EARLY
    return {*range(every, until + 1, every), *range(EVAL_EVERY, steps + 1, EVAL_EVERY)}


def smooth(values):
    """Return the moving average over SMOOTH evaluations, with shorter windows at the ends."""
    half = SMOOTH // 2
    return np.array([values[max(i - half, 0):i + half + 1].mean() for i in range(len(values))])


def past_best(curve):
    """Check whether the best step of every source is far enough in the past to stop."""
    step, best = curve[-1]["step"], 0
    for source in SOURCES:
        values = smooth(np.array([point[source]["tempered"] for point in curve]))
        best = max(best, curve[int(values.argmin())]["step"])
    return step >= max(EARLY_STOP[0], EARLY_STOP[1] * best)


def curves(out, folds, member):
    """Return the evaluation curves of the folds, or None if a fold is still being trained."""
    records = [out / "jobs" / f"{tag({'member': member, 'kind': 'train', 'fold': k})}.json" for k in folds]
    if not all(record.exists() for record in records):
        return None
    return [json.loads(record.read_text())["curve"] for record in records]


def common_end(found):
    """Return the last step that all folds reached."""
    return min(curve[-1]["step"] for curve in found)


def choose_steps(found):
    """Return for every source the step with the lowest smoothed "tempered" loss, averaged over the folds."""
    points = [[point for point in curve if point["step"] <= common_end(found)] for curve in found]
    steps = np.array([point["step"] for point in points[0]])
    late, out = steps >= min(MIN_STEPS, steps[-1]), {}
    for source in SOURCES:
        values = smooth(np.mean([[point[source]["tempered"] for point in curve] for curve in points], 0))
        out[source] = int(steps[late][values[late].argmin()])
    return out
