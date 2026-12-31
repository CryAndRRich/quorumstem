"""Reads a point cloud, estimates a coarse stem axis and converts the points into cells around the stem."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import AXIS_R, AXIS_SLICE, AZ, BARK_EDGES, BIN, DEDUP, INT_Q, NR, ORIGIN, RELIEF, RHO_MAX


def read_points(path):
    """Read a cloud. Returns xyz (n, 3), raw intensity (n,), return number (n,) and number of returns (n,)."""
    import laspy
    las = laspy.read(path, laz_backend=laspy.LazBackend.Lazrs)
    xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])
    return (xyz, np.asarray(las.intensity, float), np.asarray(las.return_number, np.int16),
            np.asarray(las.number_of_returns, np.int16))


def robust_poly(zs, cs, w0, deg):
    """Fit polynomials x(z) and y(z) of degree `deg` with Huber weights. Returns their coefficients as 3 rows."""
    a = np.vander(zs, deg + 1)
    w = w0.copy()
    for _ in range(6):
        coef = np.linalg.lstsq(a * w[:, None], cs * w[:, None], rcond=None)[0]
        res = np.hypot(*(cs - a @ coef).T)
        s = 1.4826 * np.median(res) + 1e-3
        w = w0 * np.minimum(1.0, 1.5 * s / np.maximum(res, 1e-9))
    return np.vstack([np.zeros((2 - deg, 2)), coef])


def slice_centres(p, coef):
    """Return the trimmed centroid of each 0.5 m slice around the current axis. Slices are independent of each other, so
    errors do not add up with height."""
    z = p[:, 2]
    zs, cs, ws = [], [], []
    for z0 in np.arange(z.min(), z.max(), AXIS_SLICE):
        q = p[(z >= z0) & (z < z0 + AXIS_SLICE), :2]
        c = axis_at(coef, z0 + AXIS_SLICE / 2)
        for r in (2 * AXIS_R, AXIS_R):
            q = q[((q - c) ** 2).sum(1) < r * r]
            if len(q) < 5:
                break
            c = q.mean(0)
        if len(q) >= 5:
            zs.append(z0 + AXIS_SLICE / 2)
            cs.append(c)
            ws.append(np.sqrt(len(q)))
    return np.array(zs), np.array(cs), np.array(ws)


def axis_fit(p, dense):
    """Estimate the coarse stem axis: a line from the stem base to the tree top, refined by a robust line through the
    slice centroids. Dense terrestrial clouds get one more pass with a quadratic curve."""
    z = p[:, 2]
    low = z < z.min() + 1.0
    if low.sum() < 30:
        low = z < np.quantile(z, 0.01) + 1.0
    base, z0 = np.median(p[low, :2], 0), float(np.median(z[low]))
    s = (p[z > z.max() - 0.3, :2].mean(0) - base) / max(float(z.max()) - z0, 1e-3)
    coef = np.array([[0.0, 0.0], s, base - s * z0])
    for deg in ((1, 2) if dense else (1,)):
        zs, cs, ws = slice_centres(p, coef)
        if len(zs) < 3:
            break
        coef = robust_poly(zs, cs, ws, deg)
    return coef


def axis_at(coef, z):
    z = np.asarray(z, float)
    return np.stack([np.polyval(coef[:, 0], z), np.polyval(coef[:, 1], z)], -1)


def bark_grid(p, inten, ret, centre, off, top):
    """Count the points in cells around the stem: rows of 1 cm in height, azimuth sectors, and distance bands from the
    bark. centre (n, 2) and off (n,) give the stem centre and bark radius at each point. Returns three uint8 arrays
    (rows, AZ, NR): number of points (at most 255), mean intensity as a percentile within the tree (1 to 255, 0 =
    empty), and share of later returns x 255."""
    rows = int(np.ceil(top / BIN)) + 1
    h, a, r, ok = cells(p, centre, off, rows)
    rb = np.searchsorted(BARK_EDGES, r, side="right") - 1
    ok &= (rb >= 0) & (rb < NR)
    cell = (h[ok] * AZ + a[ok]) * NR + rb[ok]
    size = rows * AZ * NR
    n = np.bincount(cell, minlength=size)
    pct = (np.argsort(np.argsort(inten, kind="stable"), kind="stable") + 0.5) / len(inten)
    s_int = np.bincount(cell, pct[ok], minlength=size)
    s_late = np.bincount(cell, (ret[ok] > 1).astype(float), minlength=size)
    m = np.maximum(n, 1)
    counts = np.minimum(n, 255).astype(np.uint8)
    vint = np.where(n > 0, np.clip(np.round(1 + 254 * s_int / m), 1, 255), 0).astype(np.uint8)
    vlate = np.where(n > 0, np.round(255 * s_late / m), 0).astype(np.uint8)
    return tuple(v.reshape(rows, AZ, NR) for v in (counts, vint, vlate))


def cells(p, centre, off, rows):
    """Return the row, sector and signed distance to the bark of every point, and whether it lies within the rows of the
    tree."""
    h = np.floor(p[:, 2] / BIN).astype(np.int64)
    rel = p[:, :2] - centre
    d = np.hypot(rel[:, 0], rel[:, 1]) - off
    a = ((np.arctan2(rel[:, 1], rel[:, 0]) + np.pi) * (AZ / (2 * np.pi))).astype(np.int64) % AZ
    return h, a, d, (h >= 0) & (h < rows)


def relief_origin(p, centre, off, top):
    """Return two arrays per row and sector. Bark relief (int8, mm, 0 where empty): mean distance of the points near the
    bark, minus its running median along the stem. Branch origins (uint8): number of bark points that have a point off
    the stem within ORIGIN reach."""
    rows = int(np.ceil(top / BIN)) + 1
    h, a, d, ok = cells(p, centre, off, rows)
    near = ok & (np.abs(d) <= RELIEF["band"])
    cell = h[near] * AZ + a[near]
    n = np.bincount(cell, minlength=rows * AZ).reshape(rows, AZ)
    m = (np.bincount(cell, d[near], minlength=rows * AZ).reshape(rows, AZ) / np.maximum(n, 1))
    m = np.where(n > 0, m, np.nan)
    med = pd.DataFrame(m).rolling(2 * RELIEF["half"] + 1, center=True, min_periods=5).median().to_numpy()
    rel = np.nan_to_num(np.clip((m - med) * 1000, -RELIEF["clip_mm"], RELIEF["clip_mm"]))
    relief = np.round(rel).astype(np.int8)
    surf = ok & (np.abs(d) <= ORIGIN["surface"])
    out = (d >= ORIGIN["out"][0]) & (d <= ORIGIN["out"][1])
    origin = np.zeros(rows * AZ, np.int64)
    if surf.any() and out.any():
        dist, _ = cKDTree(p[out]).query(p[surf], distance_upper_bound=ORIGIN["reach"])
        hit = np.isfinite(dist)
        origin = np.bincount(h[surf][hit] * AZ + a[surf][hit], minlength=rows * AZ)
    return relief, np.minimum(origin, 255).astype(np.uint8).reshape(rows, AZ)


def tree_points(p, inten, ret, nret, centre, off, top):
    """Return the points near the stem in stem coordinates, for the point table. Points between BARK_EDGES[0] and
    RHO_MAX from the bark are kept, thinned to one point per DEDUP cell and sorted by height. Returns height (int32,
    mm), azimuth + pi (int16, 2 pi = 32768), distance from the bark (float16, m), log1p intensity (float32), return
    number and number of returns (uint8), and the INT_Q quantiles of the log1p intensity of the tree."""
    rows = int(np.ceil(top / BIN)) + 1
    h, _, d, ok = cells(p, centre, off, rows)
    ok &= (d >= BARK_EDGES[0]) & (d <= RHO_MAX)
    rel = p[ok, :2] - centre[ok]
    theta = (np.arctan2(rel[:, 1], rel[:, 0]) + np.pi) % (2 * np.pi)  # same azimuth origin as in the grids
    z, d = p[ok, 2], d[ok]
    key = np.stack([np.floor(z / DEDUP), np.floor(theta * (off[ok] + d).clip(min=0.01) / DEDUP),
                    np.floor((d - BARK_EDGES[0]) / DEDUP)], 1).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    k = first[np.argsort(z[first], kind="stable")]
    li = np.log1p(np.maximum(inten[ok], 0))
    return {"h": np.round(z[k] * 1000).astype(np.int32), "a": (np.round(theta[k] / (2 * np.pi) * 32768) % 32768)
            .astype(np.int16), "r": d[k].astype(np.float16), "i": li[k].astype(np.float32),
            "ret": np.clip(ret[ok][k], 0, 255).astype(np.uint8), "nret": np.clip(nret[ok][k], 0, 255).astype(np.uint8)
            }, [float(q) for q in np.quantile(li, INT_Q)] if len(li) else [0.0, 1.0]
