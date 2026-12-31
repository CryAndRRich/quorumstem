"""SoloTree: removes the points of the other trees from cut-outs with several trunks, so that tree height, density and
intensity describe the target tree only. Points are joined into a graph of neighbouring voxels, and each point is
assigned to the trunk with the shortest path. Distances are squared, which favours many short steps along a branch over
one jump between two crowns. The paths of the target tree may start anywhere on its corrected axis, because hidden parts
of the stem would otherwise separate it from its crown."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from centre import off_centre
from cloud import axis_fit, read_points
from common import log
from config import AXIS_DENSE
from data import GRIDS, trunks
from frame import fit_frame
from stem_config import OWN, WINDOW


def stems_in(xyz):
    """Return the positions (x, y) of the large trunks in a cut-out, the central one first. Returns [] if the cloud is
    not a cut-out or has no trunk in the centre."""
    middle = np.full(2, WINDOW["side"] / 2)
    if off_centre(xyz[:, :2].min(0), xyz[:, :2].max(0), middle) is None:
        return []
    found = trunks(xyz, middle)
    large = sorted((t for t in found if t[2] >= OWN["share"] * found[0][2]), key=lambda t: t[3])
    return [t[:2] for t in large] if large and large[0][3] <= WINDOW["off"] else []


def own_mask(xyz, axis):
    """Return a mask of the points that belong to the central tree. axis: heights, x and y of its corrected stem
    axis."""
    stems = stems_in(xyz)
    if len(stems) < 2:
        return np.ones(len(xyz), bool)
    cell = np.floor(xyz / OWN["voxel"]).astype(int)
    _, voxel, count = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
    voxel = voxel.ravel()
    p = np.column_stack([np.bincount(voxel, xyz[:, k]) / count for k in range(3)])
    tree = cKDTree(p)
    pairs = tree.query_pairs(OWN["link"], output_type="ndarray")
    cost = ((p[pairs[:, 0]] - p[pairs[:, 1]]) ** 2).sum(1)
    graph = csr_matrix((cost, pairs.T), (len(p), len(p)))
    owner = np.full(len(p), -1)
    for k, at in enumerate(stems):  # the search starts from the bark of every trunk below its crown
        near = xyz[np.hypot(*(xyz[:, :2] - at).T) < WINDOW["reach"]]
        dense = len(near) / max(near[:, 2].max(), 1.0) > AXIS_DENSE
        fr = fit_frame(near, axis_fit(near, dense), dense, np.random.default_rng(0))
        gap = np.hypot(*(p[:, j] - np.interp(p[:, 2], fr["z"], fr[c]) for j, c in enumerate("xy")))
        owner[(np.abs(gap - np.interp(p[:, 2], fr["z"], fr["r"])) < OWN["voxel"]) & (p[:, 2] < fr["crown"])
              & (owner < 0)] = k
    gap = np.hypot(*(p[:, j] - np.interp(p[:, 2], axis[0], axis[1 + j]) for j in (0, 1)))
    owner[(gap < OWN["stem"]) & (p[:, 2] < OWN["top"] * axis[0][-1])] = 0
    tip = p[:, 2] > p[:, 2].max() - OWN["tip"][0]
    if np.median(gap[tip]) < OWN["tip"][1]:  # the top point lies on the axis: target tree
        owner[tip] = 0
    seeds = np.nonzero(owner >= 0)[0]
    far, _, source = dijkstra(graph, directed=False, indices=seeds, return_predecessors=True, min_only=True)
    reached = np.isfinite(far)
    owner[reached] = owner[source[reached]]
    lost = np.nonzero(~reached)[0]  # isolated voxels are assigned like their nearest connected neighbour
    owner[lost] = owner[reached][cKDTree(p[reached]).query(p[lost])[1]]
    return owner[voxel] == 0


def read_own(source):
    """Read a cloud without the points of other trees. source: the file and the axis of the target tree."""
    path, axis = source
    cloud = read_points(path)
    mine = own_mask(cloud[0], axis)
    return cloud if mine.all() else tuple(v[mine] for v in cloud)


def pad_rows(out, info, rows):
    """Add empty rows at the top of a tree that became lower, so that it keeps the same number of rows as in the other
    tables."""
    if info["rows"] < rows:
        for suffix, _, _ in GRIDS.values():
            f = out / f"{info['tree']}_{suffix}.npy"
            v = np.load(f)
            np.save(f, np.concatenate([v, np.zeros((rows - len(v), *v.shape[1:]), v.dtype)]))
        log(f"{info['tree']}: own top {info['top']:.1f} m, {rows - info['rows']} empty rows above it")
    return {**info, "rows": rows}
