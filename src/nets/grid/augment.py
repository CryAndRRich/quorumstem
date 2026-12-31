"""Random augmentation for the grid networks: position of the crops, removed or repeated internodes, hidden height
ranges, thinning, rotation and mirroring."""
import numpy as np

from common import SOURCES
from config import (AIRBORNE, AZ, BIN, CROP, HEIGHT_CLIP, HEIGHT_WIDTH, HIDE, NO_LIGHT, SPLICE, STRETCH, THIN, THIN_NO)


def positions(start, stretch, length):
    return np.asarray(start, float)[:, None] + np.arange(length)[None] * np.asarray(stretch, float)[:, None]


def splice(table, trees, at, rng):
    """In some of the crops, remove or repeat the part of the stem between two labelled whorls. Returns the new source
    positions and the change of the tree height (m) for every crop."""
    at, change = at.copy(), np.zeros(len(trees))
    for crop in np.nonzero(rng.random(len(trees)) < SPLICE["share"])[0]:
        whorls = table.whorls[trees[crop]]
        apart = int(rng.integers(1, SPLICE["most"] + 1))
        if len(whorls) <= apart:
            continue
        cut = rng.random() < SPLICE["cut"]
        low, high = whorls[:-apart], whorls[apart:]
        seam = low if cut else high  # the crop must contain this whorl
        ok = np.nonzero((high - low <= SPLICE["longest"] / BIN) & (seam > at[crop, 0]) & (seam < at[crop, -1]))[0]
        if not len(ok):
            continue
        pick = ok[rng.integers(len(ok))]
        piece = high[pick] - low[pick]
        if cut:
            at[crop] += piece * (at[crop] >= low[pick])
        else:
            at[crop] -= piece * (at[crop] >= high[pick])
        change[crop] = (-piece if cut else piece) * BIN
    return at, change


def hide_draw(rng, crops, length):
    """Return a mask (crops, length) that is 0 in randomly chosen height ranges of some crops."""
    shown = np.ones((crops, length), np.float32)
    for crop in np.nonzero(rng.random(crops) < HIDE["share"])[0]:
        for _ in range(rng.integers(1, HIDE["most"] + 1)):
            rows = rng.integers(HIDE["rows"][0], HIDE["rows"][1] + 1)
            start = rng.integers(0, length - rows)
            shown[crop, start:start + rows] = 0
    return shown


def thin_draw(rng, sources):
    """Return the share of points to keep in every crop."""
    crops = len(sources)
    share = np.where(rng.random(crops) < THIN[0], np.exp(rng.uniform(np.log(THIN[1]), 0.0, crops)), 1.0)
    more = (np.array(sources) == "NO") & (rng.random(crops) < THIN_NO[0])
    return share * np.where(more, rng.uniform(THIN_NO[1], THIN_NO[2], crops), 1.0)


def airborne_draw(rng, trees):
    """Choose the crops of terrestrial scans that are thinned like airborne scans. Returns the choice and the share of
    points to keep."""
    ground = np.array([t["src"] != "NO" and not t.get("platform", "").startswith("ULS") for t in trees])
    chosen = ground & (rng.random(len(trees)) < AIRBORNE["share"])
    density = np.exp(rng.uniform(*np.log(AIRBORNE["density"]), len(trees)))
    return chosen, np.minimum(density / np.array([t["density"] for t in trees]), 1.0)


def dark_draw(rng, crops):
    return rng.random(crops) < NO_LIGHT


def turn_draw(rng, crops):
    """Return a random rotation (in sectors) and mirroring for every crop."""
    return rng.integers(AZ, size=crops), rng.random(crops) < 0.5


def tree_weights(table, pool):
    """Return the sampling weights of the training trees within their source, so that the distribution of tree heights
    matches that of the test trees. Only the heights of the test clouds are used, no labels."""
    weight = np.ones(len(pool))
    top = np.array([table.trees[i]["top"] for i in pool])

    def density(at, heights):
        return np.exp(-0.5 * ((at[:, None] - heights[None]) / HEIGHT_WIDTH) ** 2).mean(1)

    for source in SOURCES:
        mine = np.array([table.trees[i]["src"] == source for i in pool])
        test = np.array([t["top"] for t in table.trees if t["src"] == source and t["split"] == "test"])
        if mine.any() and len(test):
            ratio = density(top[mine], test) / np.maximum(density(top[mine], top[mine]), 1e-9)
            weight[mine] = np.clip(ratio / ratio.mean(), *HEIGHT_CLIP)
    return weight


def crop_draw(table, pool, weights, crops, rng, by_metres=False, ends=False):
    """Choose the tree, the stretch factor and the first row of every new crop. All sources are drawn equally often, or
    in proportion to their labelled rows if by_metres is set. A crop can start up to 64 rows outside the tree. With
    `ends`, crops of tall trees can reach further beyond the top and the base, which would otherwise be seen rarely."""
    sources = sorted({table.trees[i]["src"] for i in pool})
    members = [np.array([k for k, i in enumerate(pool) if table.trees[i]["src"] == source]) for source in sources]
    if by_metres:
        rows = np.array([sum(table.label_rows[pool[k]] for k in some) for some in members])
        drawn = rng.choice(len(sources), size=crops, p=rows / rows.sum())
    else:
        drawn = rng.integers(len(sources), size=crops)
    trees = []
    for some in (members[k] for k in drawn):
        trees.append(pool[some[rng.choice(len(some), p=weights[some] / weights[some].sum())]])
    stretch = np.where(rng.random(crops) < STRETCH[0], rng.uniform(1 - STRETCH[1], 1 + STRETCH[1], crops), 1.0)
    rows = np.array([table.trees[i]["rows"] for i in trees])
    outside = np.clip(rows - CROP * stretch, 64, CROP / 2 * stretch) if ends else 64
    return trees, stretch, rng.uniform(-outside, np.maximum(rows - CROP * stretch + outside, -63))
