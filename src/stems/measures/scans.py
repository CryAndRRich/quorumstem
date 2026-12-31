"""Separates the scans of an FI tree and fits circles to each. The file contains the scans one after the other, each
from the top of the tree to the ground. In the crown the scans are displaced against each other by wind, so one circle
through all points would be wrong. A single scan shows a clean arc of the stem."""
import numpy as np

from stem_config import SCANS

SECTORS = 36


def split(z, top):
    """Return the scan number of every point, in the order of the file. A new scan starts where the median height of a
    block of points jumps up by more than SCANS rise x top. A file that is not in scan order is treated as one scan."""
    block, up = SCANS["block"], SCANS["rise"] * top
    n = len(z) // block
    med = np.median(z[:n * block].reshape(n, block), 1)
    med = np.array([np.median(med[max(0, i - 1):i + 2]) for i in range(n)])
    cuts, low = [], med[0]
    for i in range(1, n):
        if med[i] > low + up and np.median(med[i:i + 4]) > low + up:
            cuts.append(i)
            low = med[i]
        low = min(low, med[i])
    scan = np.zeros(len(z), int)
    if len(cuts) >= SCANS["most"]:
        return scan
    for c in cuts:  # exact position of the jump: largest step between medians of 50 points
        a, b = max(0, (c - 2) * block), min(len(z), (c + 2) * block)
        w = z[a:b]
        jump = [np.median(w[k:k + 50]) - np.median(w[max(0, k - 50):k]) for k in range(1, len(w) - 1)]
        scan[a + 1 + int(np.argmax(jump)):] += 1
    return np.unique(scan, return_inverse=True)[1].ravel()


def circles(p):
    """Return the centres (n, 2) and radii of the circles through three points each, p (n, 3, 2)."""
    a, b, c = p[:, 0], p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d = 2 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    d = np.where(np.abs(d) < 1e-9, np.nan, d)
    b2, c2 = (b ** 2).sum(1), (c ** 2).sum(1)
    u = np.stack([(c[:, 1] * b2 - b[:, 1] * c2) / d, (b[:, 0] * c2 - c[:, 0] * b2) / d], 1)
    return a + u, np.hypot(*u.T)


def sector(v, n=SECTORS):
    return ((np.arctan2(v[..., 1], v[..., 0]) + np.pi) / (2 * np.pi) * n).astype(int) % n


def ransac_arc(q, bark, rng):
    """Return the best circle through three of the points q: it covers the most sectors, with a penalty for points
    inside."""
    band = SCANS["band"]
    c, r = circles(q[rng.integers(0, len(q), (SCANS["tries"], 3))])
    ok = np.isfinite(r) & (r > 0.5 * bark) & (r < 1.7 * bark + 0.01) & (np.hypot(*c.T) < SCANS["reach"])
    if not ok.any():
        return None
    c, r = c[ok], r[ok]
    v = q[None] - c[:, None]
    d = np.hypot(v[..., 0], v[..., 1]) - r[:, None]
    on, inside = np.abs(d) < band, d < -2 * band
    cover = np.zeros((len(c), SECTORS))
    np.add.at(cover, (np.repeat(np.arange(len(c)), len(q)), sector(v).ravel()), on.ravel())
    n = on.sum(1)
    best = int((np.minimum(cover / 2, 1).sum(1) * (n / (n + 3 * inside.sum(1) + 1e-9))).argmax())
    return c[best], r[best]


def fit_arc(q, bark, rng):
    """Fit a circle to the points q (n, 2; m, relative to the axis) of one scan in one slab, near the bark radius.
    RANSAC is followed by four rounds of least squares with equal weight for every sector. Returns (radius, x, y in cm,
    covered angle in degrees, points inside per point on the circle) or None."""
    if len(q) < SCANS["n_min"]:
        return None
    few = q if len(q) <= SCANS["n_fit"] else q[rng.choice(len(q), SCANS["n_fit"], replace=False)]
    start = ransac_arc(few, bark, rng)
    if start is None:
        return None
    c, r = start
    band = SCANS["band"]
    for width in (1.2 * band, band, band, band):
        v = q - c
        d = np.hypot(*v.T)
        on = np.abs(d - r) < width
        if on.sum() < 20:
            return None
        k = sector(v[on])
        w = 1 / np.sqrt(np.bincount(k, minlength=SECTORS)[k])
        j = np.column_stack([-v[on] / d[on, None], -np.ones(on.sum())])
        step = np.linalg.lstsq(j * w[:, None], -(d - r)[on] * w, rcond=None)[0]
        c, r = c + step[:2], r + step[2]
        if not 0.4 * bark < r < 2 * bark + 0.02:
            return None
    v = q - c
    e = np.hypot(*v.T) - r
    on = np.abs(e) < band
    span = 360 / (2 * SECTORS) * (np.bincount(sector(v[on], 2 * SECTORS), minlength=2 * SECTORS) >= 2).sum()
    return 100 * r, 100 * c[0], 100 * c[1], span, (e < -2 * band).sum() / max(on.sum(), 1)


def arcs(q, h, scan, bark, top):
    """Fit circles to every scan in slabs of 12 cm, every 10 cm. q (n, 2; m) are the points relative to the axis, h
    their heights, bark the bark radius in the table at each point (m). Returns rows (height, scan, *fit_arc)."""
    near = np.hypot(*q.T) < bark + SCANS["reach"]
    order = np.nonzero(near)[0][np.argsort(h[near], kind="stable")]
    q, h, scan, bark = q[order], h[order], scan[order], bark[order]
    rng, out = np.random.default_rng(0), []
    for z in np.arange(0.35, min(top * SCANS["top"], top - 0.5), 0.1):
        a, b = np.searchsorted(h, [z - 0.06, z + 0.06])
        for s in np.unique(scan[a:b]):
            p = q[a:b][scan[a:b] == s]
            if len(p) > SCANS["n_max"]:
                p = p[rng.choice(len(p), SCANS["n_max"], replace=False)]
            fit = fit_arc(p, float(np.median(bark[a:b])), rng)
            if fit is not None:
                out.append((z, s, *fit))
    return np.array(out, np.float32).reshape(-1, 7)
