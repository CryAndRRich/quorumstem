"""Stem score of a slab grid: the share of the 12 sectors with points at the bark radius around a cell, minus a penalty
for points inside the bark, since a scanned stem is hollow."""
import numpy as np
import torch
import torch.nn.functional as F

from stem_config import AXIS

SECTORS = 12


def kernels(r):
    """Return the convolution kernels for a bark radius r (m): one per ring sector (SECTORS, K, K) and one for the
    inside of the stem (1, K, K). Cells on the edge are weighted by their overlap."""
    cell, tol = AXIS["cell"], AXIS["ring_tol"]
    n = int(np.ceil((r + tol) / cell))
    q = (np.arange((2 * n + 1) * 5) + 0.5) / 5 - n - 0.5
    x, y = np.meshgrid(q * cell, q * cell, indexing="ij")
    d, sec = np.hypot(x, y), ((np.arctan2(y, x) + np.pi) * SECTORS / (2 * np.pi)).astype(int) % SECTORS
    ring = np.abs(d - r) <= tol
    k = np.stack([ring & (sec == i) for i in range(SECTORS)] + [d < r - tol]).astype(np.float32)
    return torch.from_numpy(k.reshape(len(k), 2 * n + 1, 5, 2 * n + 1, 5).mean((2, 4)))[:, None]


def ring_maps(grid, r):
    """Return two maps (S, 2, W, W) for all points and for stem points: the share of ring sectors with points, and the
    share of points that lie inside the ring. grid: point counts (S, 2, W, W); r: bark radii (S; m)."""
    g = torch.from_numpy(grid)
    level = np.maximum(np.round(np.asarray(r) / 0.005), 3).astype(int)
    out = torch.zeros(len(g), 2, 2, *g.shape[2:])
    for v in np.unique(level):
        on = torch.from_numpy(np.nonzero(level == v)[0])
        k = kernels(v * 0.005)
        c = F.conv2d(g[on].flatten(0, 1)[:, None], k, padding=k.shape[-1] // 2).clamp(min=0)
        ring, inner = c[:, :-1], c[:, -1]
        cover = (ring / AXIS["ring_n"]).clamp(max=1).mean(1)
        out[on] = torch.stack([cover, inner / (inner + ring.sum(1) + 1)], 1).view(len(on), 2, 2, *g.shape[2:])
    return out[:, :, 0], out[:, :, 1]


def ring_score(grid, r, stem=True):
    """Return the score maps (S, W, W): covered sectors minus the penalty for points inside. The score of all points is
    added to that of the stem points with the weight AXIS all. With stem=False only the score of all points is used."""
    cover, inside = ring_maps(grid, r)
    v = cover - AXIS["inside"] * inside
    return v[:, 1] + AXIS["all"] * v[:, 0] if stem else v[:, 0]
