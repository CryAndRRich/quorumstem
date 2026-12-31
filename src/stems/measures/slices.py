"""Robust circle fits in slices along the stem, and a quality measure for each slice."""
import numpy as np
from scipy.linalg import eig
from scipy.ndimage import median_filter, uniform_filter1d

from config import BIN, FRAME
from frame import ransac
from stem_config import SLICE
from vertical import keep_vertical

SLICE_KEYS = ("z", "r", "q10", "q25", "q50", "q75", "thick", "sectors", "spread", "n_in", "n", "sd",
              "coff", "share", "inside", "ok", "mad", "gap", "w")


def hyper(q):
    """Algebraic circle fit with very small bias to the points q (n, 2). Returns the centre and radius, or None if it
    fails."""
    m = q.mean(0)
    x, y = (q - m).T
    z = x * x + y * y
    a = np.stack([z, x, y, np.ones_like(x)], 1)
    mm = a.T @ a / len(q)
    zm = z.mean()
    nn = np.array([[8 * zm, 0, 0, 2], [0, 1, 0, 0], [0, 0, 1, 0], [2, 0, 0, 0]], float)
    try:
        w, v = eig(mm, nn)
    except (np.linalg.LinAlgError, ValueError):
        return None
    w = np.real(w)
    ok = np.isfinite(w) & (w >= -1e-12)
    if not ok.any():
        return None
    A, B, C, D = np.real(v[:, np.nonzero(ok)[0][np.argmin(w[ok])]])
    if abs(A) < 1e-12 or B * B + C * C - 4 * A * D <= 0:
        return None
    return m + np.array([-B / (2 * A), -C / (2 * A)]), float(np.sqrt(B * B + C * C - 4 * A * D) / (2 * abs(A)))


def fit_circle(q, rs, dense, rng):
    """Fit a circle to the points q (n, 2) of one slice, near the bark radius rs. RANSAC is followed by three rounds of
    fitting to the points in an asymmetric band around the circle. In dense clouds the width of the band follows the
    spread of the points. Returns the features of the slice (NaN where the fit fails)."""
    out = dict.fromkeys(SLICE_KEYS, np.nan)
    out.update(n=len(q), ok=0.0)
    if len(q) < SLICE["n_min"]:
        return out
    if len(q) > SLICE["n_fit"]:
        q = q[rng.choice(len(q), SLICE["n_fit"], replace=False)]
    start = ransac(q, rng, max(0.5 * rs, FRAME["rmin"]), 1.6 * rs + 0.02, 0.05 + 0.3 * rs)
    if start is None:
        return out
    c, r = np.array(start[:2]), start[2]
    lo, hi = SLICE["band"]
    for _ in range(3):
        d = np.hypot(*(q - c).T) - r
        if dense:
            near = d[np.abs(d) <= 0.03]
            sd = 1.4826 * np.median(np.abs(near - np.median(near))) if len(near) > 10 else 0.01
            lo, hi = -min(-SLICE["band"][0], max(0.005, 1.5 * sd)), min(SLICE["band"][1], max(0.01, 3 * sd))
        inl = (d >= lo) & (d <= hi)
        if inl.sum() < SLICE["n_min"] // 2:
            return out
        h = hyper(q[inl])
        if h is None or not 0.3 * rs < h[1] < 2.5 * rs + 0.05:
            return out
        c, r = h
    d = np.hypot(*(q - c).T) - r
    inl = (d >= lo) & (d <= hi)
    near = d[np.abs(d) <= 0.05]
    qs = np.quantile(near, (0.1, 0.25, 0.5, 0.75)) if len(near) else np.full(4, np.nan)
    ang = np.arctan2(*(q[inl] - c).T[::-1])
    sec = ((ang + np.pi) / (2 * np.pi) * SLICE["sectors"]).astype(int) % SLICE["sectors"]
    sectors = len(np.unique(sec))
    rin = np.hypot(*(q[inl] - c).T)
    med = [np.median(rin[sec == k]) for k in np.unique(sec)]
    spread = float(np.std(med) / r) if len(med) > 2 else np.nan  # shows how round the stem is
    inside = float((d < lo).sum() / max(((d < lo) | inl).sum(), 1))
    n_in = int((np.hypot(*(q - c).T) < 0.5 * r).sum())
    out.update(r=r, q10=r + qs[0], q25=r + qs[1], q50=r + qs[2], q75=r + qs[3],
               thick=qs[3] - qs[1], sectors=sectors, spread=spread, n_in=n_in, sd=float(d[inl].std()),
               coff=float(np.hypot(*c)), share=float(inl.mean()), inside=inside,
               ok=float(sectors >= SLICE["min_sectors"] and n_in <= 5 and inside <= SLICE["inside_max"]))
    return out


def slices_task(task):
    """Compute the slice features of a tree from the point table. wood: folder with the masks of the stem points, or
    None. With masks, slices above the crown base only use upright stem points (vertical.py). Returns (tree,
    features)."""
    t, cache, wood = task
    pts = {k: np.load(cache / f"pts_{k}.npy", mmap_mode="r") for k in ("h", "a", "r")}
    ptr = np.load(cache / "pts_ptr.npy", mmap_mode="r")
    mask = np.load(wood / f"{t['tree']}.npy") if wood else None
    rows = {k: np.load(cache / f"rows_{k}.npy", mmap_mode="r")[t["off"]:t["off"] + t["rows"]]
            for k in ("rs", "fx", "fy")}
    rng = np.random.default_rng(len(t["tree"]) * 7919 + t["rows"])
    win = max(int(SLICE["tilt_win"] / BIN), 1)
    sx = uniform_filter1d(np.gradient(np.asarray(rows["fx"], float)), win) / BIN
    sy = uniform_filter1d(np.gradient(np.asarray(rows["fy"], float)), win) / BIN
    if mask is not None:
        lo = ptr[t["off"]]
        h = np.asarray(pts["h"][lo:ptr[t["off"] + t["rows"]]])
        sel = np.nonzero(mask & (h / 1000 > t["crown"]))[0]
        row = np.clip(h[sel] // 10, 0, t["rows"] - 1)
        th = np.asarray(pts["a"][lo + sel], float) / 32768 * 2 * np.pi - np.pi
        rad = np.asarray(rows["rs"], float)[row] + np.asarray(pts["r"][lo + sel], float)
        radial = np.stack([np.cos(th), np.sin(th)], 1)
        xyz = np.stack([np.asarray(rows["fx"], float)[row] + rad * radial[:, 0],
                        np.asarray(rows["fy"], float)[row] + rad * radial[:, 1], h[sel] / 1000], 1)
        mask[sel] = keep_vertical(xyz, radial)

    def local(zc, half):
        """Return the points between zc - half and zc + half, projected onto the plane perpendicular to the local axis
        (n, 2), and the bark radius."""
        r0, r1 = (int(np.clip(np.floor(v / BIN), 0, t["rows"])) for v in (zc - half, zc + half))
        a, b = ptr[t["off"] + r0], ptr[t["off"] + r1]
        h = np.asarray(pts["h"][a:b])
        row = np.clip(h // 10, 0, t["rows"] - 1)
        rs = float(np.median(rows["rs"][r0:max(r1, r0 + 1)]))
        rho = np.asarray(pts["r"][a:b], float)
        keep = rho <= max(0.1, 0.6 * rs)
        if mask is not None and zc > t["crown"]:
            keep &= mask[a - ptr[t["off"]]:b - ptr[t["off"]]]
        rad = np.asarray(rows["rs"])[row[keep]] + rho[keep]
        th = np.asarray(pts["a"][a:b], float)[keep] / 32768 * 2 * np.pi - np.pi
        q = np.stack([rad * np.cos(th), rad * np.sin(th)], 1)
        k = int(np.clip(zc / BIN, 0, t["rows"] - 1))
        s = np.array([sx[k], sy[k]])
        tilt = np.hypot(*s)
        if tilt > 1e-6:  # projection onto the plane perpendicular to the axis
            u = s / tilt
            q = q - (1 - 1 / np.sqrt(1 + tilt * tilt)) * (q @ u)[:, None] * u
        return q, rs

    res = []
    for z0 in np.arange(SLICE["from"], t["top"] - SLICE["height"], SLICE["height"]):
        zc, half = z0 + SLICE["height"] / 2, SLICE["height"] / 2
        q, rs = local(zc, half)
        while len(q) < SLICE["n_min"] and half < SLICE["widen"] / 2:
            half += SLICE["height"] / 2
            q, rs = local(zc, half)
        res.append({**fit_circle(q, rs, t["dense"], rng), "z": zc})
    return t["tree"], quality({k: np.array([v[k] for v in res], float) for k in SLICE_KEYS})


def quality(f):
    """Rate the slices: test each one against its mad_k nearest reliable slices, compute its distance from a running
    median profile, and return its weight (sector share x inlier share, or 0 if it is not reliable)."""
    ok = f["ok"] > 0
    f["mad"], f["gap"] = np.zeros(len(f["z"])), np.full(len(f["z"]), np.nan)
    if ok.sum() >= 3:
        zr, rr = f["z"][ok], f["r"][ok]
        sm = median_filter(rr, size=min(9, len(rr) // 2 * 2 + 1), mode="nearest")
        f["gap"] = f["r"] - np.interp(f["z"], zr, sm)
        res = rr - sm
        s = 1.4826 * np.median(np.abs(res - np.median(res))) + 0.002
        for i in np.nonzero(ok)[0]:
            nb = np.argsort(np.abs(zr - f["z"][i]))[1:SLICE["mad_k"] + 1]
            f["mad"][i] = float(abs(f["r"][i] - np.median(rr[nb])) > SLICE["mad_z"] * s)
    f["w"] = np.where(ok & (f["mad"] == 0), f["sectors"] / SLICE["sectors"] * np.nan_to_num(f["share"]), 0.0)
    return f
