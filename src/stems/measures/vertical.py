"""Selects the points of a crown slice that belong to the stem and not to a branch: their surface must be vertical and
face the stem axis. Verticality is 1 - |n_z| of the surface normal in the neighbourhood, or 0 with fewer than 2
neighbours."""
import numpy as np
from scipy.spatial import cKDTree

from stem_config import VERTICAL

CHUNK = 20000  # number of voxels processed at once, to limit memory use


def normals(vox):
    """Return the surface normal at every voxel centre, computed from its neighbours within 0.1 m, or NaN with fewer
    than 2."""
    tree = cKDTree(vox)
    out = np.full((len(vox), 3), np.nan)
    for c in range(0, len(vox), CHUNK):
        nb = tree.query_ball_point(vox[c:c + CHUNK], VERTICAL["radius"])
        size = np.array([len(v) for v in nb])
        owner = np.repeat(np.arange(len(nb)), size)
        p = vox[np.concatenate(nb).astype(int)]
        mean = np.stack([np.bincount(owner, p[:, k], len(nb)) for k in range(3)], 1) / size[:, None]
        d = p - mean[owner]
        cov = np.stack([np.stack([np.bincount(owner, d[:, i] * d[:, j], len(nb)) for j in range(3)], 1)
                        for i in range(3)], 1) / size[:, None, None]
        n = np.linalg.eigh(cov)[1][:, :, 0]
        out[c:c + CHUNK] = np.where((size >= 2)[:, None], n, np.nan)
    return out


def keep_vertical(xyz, radial):
    """Return a mask of the points (n, 3; m) to keep: verticality above the threshold, and a normal within 45 degrees of
    the direction from the stem axis to the point (radial; unit vectors (n, 2))."""
    code, inv = np.unique(np.floor(xyz / VERTICAL["voxel"]).astype(np.int64), axis=0, return_inverse=True)
    n = normals((code + 0.5) * VERTICAL["voxel"])
    vert = np.nan_to_num(1 - np.abs(n[:, 2]))
    nv = n[inv.ravel()]
    cos = np.abs(nv[:, 0] * radial[:, 0] + nv[:, 1] * radial[:, 1]) / np.maximum(np.hypot(nv[:, 0], nv[:, 1]), 1e-9)
    return (vert > VERTICAL["threshold"])[inv.ravel()] & (np.nan_to_num(cos) > np.cos(np.pi / 4))
