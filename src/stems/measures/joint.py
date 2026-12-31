"""Fits one stem to several displaced scans of an FI tree: every scan has its own smooth axis, and all scans share one
smooth radius. No labels are used. The arcs found by scans.py give the starting values. The robust least-squares fit
uses cells of 10 cm x 10 degrees per scan, with unknowns at knots every SCANS["knot"] m."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from config import BIN
from scans import SECTORS, arcs, sector, split
from stem_config import SCANS


def weighted_median(v, w):
    order = np.argsort(v)
    total = np.cumsum(w[order])
    return v[order][np.searchsorted(total, 0.5 * total[-1])]


def start(circles, knots, bark):
    """Return starting values for the radius at every knot and the centres {scan: (knots, 2)} (cm), from the arcs that
    cover enough of the stem, or None if there are too few. bark: the radius in the table at the knots (cm), used as one
    weak observation per knot."""
    good = circles[(circles[:, 5] >= SCANS["span"]) & (circles[:, 6] <= SCANS["inside"])]
    if len(good) < 20:
        return None
    near = np.abs(good[:, 0] - knots[:, None]) <= SCANS["window"]
    radius = np.array([weighted_median(np.r_[good[k, 2], b], np.r_[np.minimum(good[k, 5], 180) / 90, 3.0])
                       for k, b in zip(near, bark)])
    centres = {}
    for s in np.unique(good[:, 1]):
        c, mine = np.full((len(knots), 2), np.nan), near & (good[:, 1] == s)
        if (good[:, 1] == s).sum() < 10:
            continue
        for i, k in enumerate(mine):
            if k.sum() >= 3:
                c[i] = [weighted_median(good[k, j], good[k, 5] / 90) for j in (3, 4)]
        ok = np.isfinite(c[:, 0])
        if ok.sum() >= 3:
            centres[int(s)] = np.stack([np.interp(knots, knots[ok], c[ok, j]) for j in (0, 1)], 1)
    return (radius, centres) if centres else None


def cells(q, h, knots, centre, radius, band):
    """Return the cells of one scan (points q in cm at heights h) with their distance from the current circle (cm).
    Slabs with another object inside the ring and directions at the edge of the arc are left out."""
    v = q - np.stack([np.interp(h, knots, centre[:, j]) for j in (0, 1)], 1)
    e = np.hypot(*v.T) - np.interp(h, knots, radius)
    on, inside = np.abs(e) < band, e < -1.5 * band
    slab, n = (h * 10).astype(int), int(h.max() * 10) + 1
    crowded = np.bincount(slab[inside], minlength=n) > 0.3 * np.bincount(slab[on], minlength=n) + 5
    angle = np.arctan2(v[on, 1], v[on, 0])
    seen = [np.convolve(np.bincount(slab[on], f(angle), n), np.ones(21), "same") for f in (np.cos, np.sin)]
    key = slab[on] * SECTORS + sector(v[on])
    order = np.argsort(key, kind="stable")
    key, first, count = np.unique(key[order], return_index=True, return_counts=True)
    near = e[on][order]
    med = np.array([np.median(near[a:a + k]) for a, k in zip(first, count)])
    slab, theta = key // SECTORS, (key % SECTORS + 0.5) / SECTORS * 2 * np.pi - np.pi
    facing = (np.cos(theta) * seen[0][slab] + np.sin(theta) * seen[1][slab]) / (np.hypot(*seen)[slab] + 1e-9)
    keep = (count >= 3) & ~crowded[slab] & (facing > np.cos(np.radians(SCANS["edge"])))
    return slab[keep], theta[keep], med[keep]


def smoothness(m, scans):
    """Return the penalty on the second differences, and weakly on the first differences, of the centres and the
    radius."""
    d2 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m))
    d1 = sp.diags([-1.0, 1.0], [0, 1], shape=(m - 1, m))
    lc, lr = SCANS["smooth"]
    centre = lc * (20 * (d2.T @ d2) + 0.02 * (d1.T @ d1))
    return sp.block_diag([centre] * (2 * scans) + [lr * (20 * (d2.T @ d2) + 0.05 * (d1.T @ d1))
                                                   + 1e-3 * sp.identity(m)]).tocsr()


def fit(q, h, scan, circles, bark, knots):
    """Fit all scans together. q (n, 2) are the points in cm relative to the axis, h their heights. Returns {z: knots,
    r: radius (cm), cells: number of cells within 0.5 m of each knot, centres: {scan: (knots, 2), cm}} or None."""
    first = start(circles, knots, bark)
    if first is None:
        return None
    radius, centres = first
    m, names = len(knots), list(centres)
    size = (2 * len(names) + 1) * m
    penalty = smoothness(m, len(names))
    rest = np.concatenate([np.zeros(size - m), bark])  # values towards which the penalty pulls the unknowns
    for band in SCANS["bands"]:
        parts = []
        for i, s in enumerate(names):
            slab, theta, med = cells(q[scan == s], h[scan == s], knots, centres[s], radius, band)
            x = np.clip(((slab + 0.5) / 10 - knots[0]) / SCANS["knot"], 0, m - 1.001)
            j = x.astype(int)
            f = x - j
            cols, vals = [], []
            for at, v in ((2 * i * m, -np.cos(theta)), ((2 * i + 1) * m, -np.sin(theta)), (size - m, -np.ones(len(j)))):
                cols += [at + j, at + j + 1]
                vals += [v * (1 - f), v * f]
            parts.append((np.array(cols).reshape(6, -1).T, np.array(vals).reshape(6, -1).T, med, (slab + 0.5) / 10))
        cols, vals, med, z = (np.concatenate(p) for p in zip(*parts))
        if len(med) < 50:
            return None
        jac = sp.csr_matrix((vals.ravel(), (np.repeat(np.arange(len(med)), 6), cols.ravel())), (len(med), size))
        w = 1 / (1 + (med / 0.4) ** 2)
        now = np.concatenate([*(centres[s].T.ravel() for s in names), radius])
        lhs = (jac.T @ jac.multiply(w[:, None]) + penalty + 1e-6 * sp.identity(size)).tocsc()
        step = np.clip(spl.spsolve(lhs, -(jac.T @ (w * med)) - penalty @ (now - rest)), -3, 3).reshape(-1, m)
        centres = {s: centres[s] + step[2 * i:2 * i + 2].T for i, s in enumerate(names)}
        radius = np.clip(radius + step[-1], 0.35 * bark, 2 * bark + 2)
    near = (np.abs(z - knots[:, None]) <= 0.5).sum(1)
    return {"z": knots, "r": radius, "cells": near, "centres": centres}


def scan_model(task):
    """Read the laz file of an FI tree and fit its scans around the corrected axis. Returns (tree, result or None)."""
    import laspy
    t, laz, path = task
    las = laspy.read(laz)
    xyz = np.column_stack([las.x, las.y, las.z]).astype(float)
    rows = (np.arange(t["rows"]) + 0.5) * BIN
    fx, fy, rs = (np.asarray(np.load(path / f"rows_{k}.npy", mmap_mode="r")[t["off"]:t["off"] + t["rows"]], float)
                  for k in ("fx", "fy", "rs"))
    h, scan = xyz[:, 2], split(xyz[:, 2], t["top"])
    q = xyz[:, :2] - np.stack([np.interp(h, rows, fx), np.interp(h, rows, fy)], 1)
    bark = np.interp(h, rows, rs)
    circles = arcs(q, h, scan, bark, t["top"])
    near = (np.hypot(*q.T) < bark + SCANS["reach"]) & (h > 0.3) & (h < SCANS["top"] * t["top"])
    knots = np.arange(SCANS["knot"], SCANS["top"] * t["top"], SCANS["knot"])
    return t["tree"], fit(100 * q[near], h[near], scan[near], circles, 100 * np.interp(knots, rows, rs), knots)
