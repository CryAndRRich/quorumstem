"""Creates the targets for the additional clouds: LabelTeacher's chance of a whorl in every row, and a weight that says
how certain it is. Airborne scans of a tree that was also scanned from the ground get the targets of the terrestrial
scan."""
import numpy as np
from scipy.ndimage import maximum_filter1d

from config import BIN, OUTSIDE

APART, LEAST = 4, 0.02  # half width of the search for a peak (rows), smallest chance of a peak


def peaks(chance):
    """Return the rows of the local maxima. A plateau counts once."""
    rows = np.nonzero((chance == maximum_filter1d(chance, 2 * APART + 1)) & (chance >= LEAST))[0]
    return rows[np.r_[True, np.diff(rows) > APART]] if len(rows) else rows


def reliability(chance):
    """Average the chances (teachers, views, rows). Returns the mean and its weights, which are high where the views
    agree and the teachers agree."""
    chance = np.clip(chance, 1e-6, 1 - 1e-6)
    heat, views = chance.mean((0, 1)), chance.mean(0)
    apart = (views * np.log(views / heat) + (1 - views) * np.log((1 - views) / (1 - heat))).mean(0)
    agree = np.clip(1 - 2 * chance.mean(1).std(0), 0, 1)
    return heat.astype(np.float32), (np.exp(-apart) * agree).astype(np.float32)


def regular(heat, top):
    """Return the share of distances between certain whorls that are close to the median distance, or 0 with fewer than
    three whorls."""
    rows = peaks(heat)
    height = (rows + 0.5) * BIN
    height = height[(heat[rows] >= OUTSIDE["peak"]) & (height <= OUTSIDE["below"] * top)]
    if len(height) < 3:
        return 0.0
    gaps = np.diff(height)
    low, high = (ratio * np.median(gaps) for ratio in OUTSIDE["gap"])
    return float(((gaps >= low) & (gaps <= high)).mean())


def outside_targets(trees, chances, rows):
    """Return the heat and weight of every row of the table of the additional clouds. chances: tree -> (teachers, views,
    rows). Airborne scans without a terrestrial scan of the same tree get a small weight, and the top of every tree gets
    none."""
    heat, weight = np.zeros(rows, np.float32), np.zeros(rows, np.float32)
    own = {}
    for tree in trees:
        middle = (np.arange(tree["rows"]) + 0.5) * BIN
        mean, sure = reliability(chances[tree["tree"]])
        airborne = tree["platform"].startswith("ULS")
        factor = OUTSIDE["airborne"] if airborne else regular(mean, tree["top"])
        own[tree["tree"]] = mean, sure * factor * (middle <= OUTSIDE["below"] * tree["top"])
    ground = {tree["pair"]: tree["tree"] for tree in trees if tree.get("pair") and tree["platform"].startswith("TLS")}
    for tree in trees:
        here, values = slice(tree["off"], tree["off"] + tree["rows"]), own[tree["tree"]]
        twin = ground.get(tree.get("pair"))
        if tree["platform"].startswith("ULS") and twin is not None:
            to = (np.arange(tree["rows"]) + 0.5) * BIN
            values = [np.interp(to, (np.arange(len(value)) + 0.5) * BIN, value, right=0) for value in own[twin]]
        heat[here], weight[here] = values
    return heat, weight
