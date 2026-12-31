"""Finds the stem radius as the best path along the height. In every slab, each radius gets a score for how completely
the points fill a ring of that size, reduced by the points inside it. The best path through these scores is found with a
penalty for steps that differ from the mean taper, so that no single slab needs a reliable circle."""
import numpy as np

from config import BIN
from stem_config import RINGS
from slabs import cloud_of


def ring_scores(xy, rng):
    """Return the score of every radius for the points xy (m, relative to the axis), using the best of several small
    shifts of the centre."""
    if len(xy) < RINGS["n_min"]:
        return np.zeros(RINGS["radii"])
    if len(xy) > RINGS["n_max"]:
        xy = xy[rng.choice(len(xy), RINGS["n_max"], replace=False)]
    side = np.arange(-RINGS["shift"], RINGS["shift"] + 1e-9, 0.02)
    moves = np.array([(a, b) for a in side for b in side])
    n, sectors, half = RINGS["radii"], RINGS["sectors"], RINGS["half"]
    d = xy[None] - moves[:, None]
    ring = np.minimum((np.hypot(d[..., 0], d[..., 1]) / RINGS["step"]).astype(int), n)
    sector = ((np.arctan2(d[..., 1], d[..., 0]) + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors
    cell = (np.arange(len(moves))[:, None] * sectors + sector) * (n + 1) + ring
    count = np.bincount(cell.ravel(), minlength=len(moves) * sectors * (n + 1)).reshape(len(moves), sectors, n + 1)
    total = np.concatenate([np.zeros((len(moves), sectors, 1)), count[..., :n].cumsum(-1)], -1)
    lo, hi = np.maximum(np.arange(n) - half, 0), np.minimum(np.arange(n) + half + 1, n)
    on, inside = total[..., hi] - total[..., lo], total[..., lo].sum(1)
    score = np.minimum(on / 4, 1).mean(1) - inside / (inside + on.sum(1) + 1)
    return (score - 0.05 * (moves ** 2).sum(1)[:, None] / RINGS["shift"] ** 2).max(0)


def best_path(score):
    """Return the diameter (cm) in every slab for the path with the highest total score. A step costs RINGS["lam"] times
    its squared difference from the mean taper. The result is refined by a weighted mean around the path."""
    n, step, half = RINGS["radii"], RINGS["step"], RINGS["half"]
    moves = np.arange(-8, 5)
    cost = RINGS["lam"] * ((moves * step + RINGS["taper"]) / step) ** 2
    best, back = score[0].copy(), np.zeros((len(score), n), int)
    source = np.arange(n) - moves[:, None]
    ok = (source >= 0) & (source < n)
    for i in range(1, len(score)):
        cand = np.where(ok, best[np.clip(source, 0, n - 1)] - cost[:, None], -1e9)
        k = cand.argmax(0)
        back[i], best = source[k, np.arange(n)], score[i] + cand[k, np.arange(n)]
    path = [int(best.argmax())]
    for i in range(len(score) - 1, 0, -1):
        path.append(back[i, path[-1]])
    radius = (np.arange(n) + 0.5) * step
    out = np.empty(len(score))
    for i, j in enumerate(path[::-1]):
        near = np.arange(max(j - half, 0), min(j + half + 1, n))
        w = np.exp(10 * (score[i, near] - score[i, j]))
        out[i] = 200 * (w * radius[near]).sum() / w.sum()
    return out


def path_task(task):
    """Compute the ring path of a dense tree around its corrected axis. Points near whorls are left out where enough
    others remain. The score of all points is added to that of the stem points with half weight. Returns (tree,
    (heights, diameters in cm))."""
    t, cache, wood, axis, whorls = task
    xyz, _ = cloud_of(cache, t)
    flag = np.load(wood / f"{t['tree']}.npy")
    assert len(flag) == len(xyz), f"wood mask of {t['tree']}: {len(flag)} for {len(xyz)} points"
    zs = np.arange(RINGS["slab"] / 2, t["top"], RINGS["slab"])
    rows = (np.arange(t["rows"]) + 0.5) * BIN
    mine = slice(t["off"], t["off"] + t["rows"])
    centre = np.stack([np.interp(zs, rows, np.asarray(np.load(axis / f"rows_{k}.npy", mmap_mode="r")[mine], float))
                       for k in ("fx", "fy")], 1)
    slab = np.clip((xyz[:, 2] / RINGS["slab"]).astype(int), 0, len(zs) - 1)
    xy = xyz[:, :2] - centre[slab]
    free = np.abs(xyz[:, 2, None] - whorls[None]).min(1) > RINGS["whorl"] if len(whorls) else np.ones(len(xyz), bool)
    near = np.nonzero(np.hypot(*xy.T) < RINGS["reach"])[0]
    near = near[np.argsort(slab[near], kind="stable")]
    rng, score = np.random.default_rng(0), []
    for q in np.split(near, np.searchsorted(slab[near], np.arange(1, len(zs)))):
        clean = q[free[q]]
        q = clean if len(clean) >= 0.25 * len(q) else q
        score.append(ring_scores(xy[q[flag[q]]], rng) + 0.5 * ring_scores(xy[q], rng))
    return t["tree"], (zs, best_path(np.array(score)))
