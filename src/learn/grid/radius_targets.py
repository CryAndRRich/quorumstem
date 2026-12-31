"""Targets and loss of RadiusNet. The target is the difference between the labelled stem radius and the bark radius in
the table (cm). The loss is a Laplace likelihood whose scale is also predicted by the network."""
import math

import numpy as np

from common import log
from config import BIN, STRAY_XY

SMALLEST = math.log(0.05)  # log of the smallest scale (cm)


def drop_strays(stems):
    """Remove labelled stem rows (z, D, x, y) that lie more than STRAY_XY beside all neighbouring rows of their tree.
    Leaning stems are not affected, because their position changes gradually."""
    out = {}
    for tree, stem in stems.items():
        step = np.hypot(*np.diff(stem[:, 2:4], axis=0).T)
        far = np.minimum(np.r_[np.inf, step], np.r_[step, np.inf]) > STRAY_XY
        if far.any():
            log(f"{tree}: stray stem rows left out at {stem[far, 0].round(2).tolist()} m")
        out[tree] = stem[~far]
    return out


def set_radius(table, stems):
    """Set row["radius"] and row["on_stem"] of a table by interpolating between the labelled stem rows (z, D, x, y) of a
    tree."""
    bark = table.row["rs"].cpu().numpy()
    radius, known = np.zeros(len(bark), np.float32), np.zeros(len(bark), np.float32)
    for tree in table.trees:
        if not tree["labelled"]:
            continue
        stem, here = stems[tree["tree"]], table.span(tree)
        height = (np.arange(tree["rows"]) + 0.5) * BIN
        on_stem = (height >= stem[0, 0]) & (height <= stem[-1, 0])
        radius[here] = np.where(on_stem, 50 * np.interp(height, stem[:, 0], stem[:, 1]) - 100 * bark[here], 0)
        known[here] = on_stem
    table.row["radius"], table.row["on_stem"] = table.gpu(radius), table.gpu(known)


def radius_loss(mean, log_scale, radius, weight):
    log_scale = log_scale.clamp(min=SMALLEST)
    loss = (radius - mean).abs() * (-log_scale).exp() + log_scale
    return (loss * weight).sum() / weight.sum().clamp(min=1)
