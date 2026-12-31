"""FSCT: a network that classifies every point of a cloud as terrain, vegetation, dead wood or stem. This file contains
the network in plain PyTorch, which loads the published weights, and the prediction in overlapping boxes. The point
operations give the same results as the CUDA operations used for its training. Sampling starts at the first point and
uses a fixed seed, so that results can be repeated. Modified from the source given in THIRD_PARTY.md."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from stem_config import FSCT

CHUNK = 512  # number of queries processed at once


def mlp(ch):
    return nn.Sequential(*[nn.Sequential(nn.Linear(ch[i - 1], ch[i]), nn.ReLU(), nn.BatchNorm1d(ch[i]))
                           for i in range(1, len(ch))])


def sq_dist(query, pos):
    return ((query[:, None, :] - pos[None, :, :]) ** 2).sum(-1)


def fps(clouds, ratio):
    """Farthest point sampling of every cloud in a list. Returns ceil(ratio n) indices per cloud, starting with point 0.
    The clouds are processed together with padding, which does not change the result."""
    n = [len(c) for c in clouds]
    m = [int(np.ceil(np.float32(k) * np.float32(ratio))) for k in n]
    dev, rows = clouds[0].device, torch.arange(len(clouds), device=clouds[0].device)
    pos = torch.zeros(len(clouds), max(n), 3, device=dev)
    dist = torch.full((len(clouds), max(n)), -1.0, device=dev)
    for b, c in enumerate(clouds):
        pos[b, :n[b]] = c
        dist[b, :n[b]] = float("inf")
    out = torch.zeros(len(clouds), max(m), dtype=torch.long, device=dev)
    last = out[:, 0]
    for k in range(1, max(m)):
        dist = torch.minimum(dist, ((pos - pos[rows, last][:, None]) ** 2).sum(2))
        last = dist.argmax(1)
        out[:, k] = last
    return [out[b, :m[b]] for b in range(len(clouds))]


def radius(pos, query, r, cap=64):
    """Return the pairs (query, point) with a distance below r. If there are more than `cap` points, the first ones by
    index are used, as in the CUDA operation."""
    tgt, src = [], []
    for s in range(0, len(query), CHUNK):
        inside = sq_dist(query[s:s + CHUNK], pos).sqrt() < r
        t, j = (inside & (inside.cumsum(1) <= cap)).nonzero(as_tuple=True)
        tgt.append(t + s)
        src.append(j)
    return torch.cat(tgt), torch.cat(src)


def knn_interpolate(x, pos_x, pos_y, k):
    """Interpolate features: mean of the k nearest points x for each y, weighted by 1 / max(d^2, 1e-16)."""
    out = []
    for s in range(0, len(pos_y), CHUNK):
        d, j = sq_dist(pos_y[s:s + CHUNK], pos_x).topk(k, 1, largest=False)
        w = 1.0 / d.clamp(min=1e-16)
        out.append((x[j] * w[..., None]).sum(1) / w.sum(1, keepdim=True))
    return torch.cat(out)


class PointConv(nn.Module):
    """Point convolution with a maximum over the neighbours, as in PyG 1.7.2: every message is local_nn([x_j, pos_j -
    pos_i]). Self loops are also added as in PyG: edges with equal source and target index are removed, then (i, i) is
    added for every target i. In a layer that reduces the points, source point i is therefore not the target point
    itself."""

    def __init__(self, local_nn):
        super().__init__()
        self.local_nn = local_nn

    def forward(self, x, pos_src, pos_dst, tgt, src):
        keep = src != tgt
        loop = torch.arange(len(pos_dst), device=pos_dst.device)
        src, tgt = torch.cat([src[keep], loop]), torch.cat([tgt[keep], loop])
        msg = pos_src[src] - pos_dst[tgt]
        if x is not None:
            msg = torch.cat([x[src], msg], 1)
        msg = self.local_nn(msg)
        out = msg.new_zeros(len(pos_dst), msg.shape[1])
        return out.scatter_reduce_(0, tgt[:, None].expand_as(msg), msg, "amax", include_self=False)


class SAModule(nn.Module):
    def __init__(self, ratio, r, local_nn):
        super().__init__()
        self.ratio, self.r, self.conv = ratio, r, PointConv(local_nn)

    def forward(self, x, pos, idx):
        tgt, src = radius(pos, pos[idx], self.r)
        return self.conv(x, pos, pos[idx], tgt, src), pos[idx]


class GlobalSAModule(nn.Module):
    def __init__(self, local_nn):
        super().__init__()
        self.NN = local_nn

    def forward(self, x, pos):
        return self.NN(torch.cat([x, pos], 1)).max(0, keepdim=True).values, pos.new_zeros(1, 3)


class FPModule(nn.Module):
    def __init__(self, k, local_nn):
        super().__init__()
        self.k, self.NN = k, local_nn

    def forward(self, x, pos, pos_skip, x_skip):
        x = knn_interpolate(x, pos, pos_skip, self.k)
        return self.NN(x if x_skip is None else torch.cat([x, x_skip], 1))


class Net(nn.Module):
    """The network. Returns the class probabilities (terrain, vegetation, dead wood, stem) of the points of one box. The
    indices of the two farthest point samplings are given as inputs."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.sa1_module = SAModule(0.1, 0.2, mlp([3, 128, 256, 512]))
        self.sa2_module = SAModule(0.05, 0.4, mlp([512 + 3, 512, 1024, 1024]))
        self.sa3_module = GlobalSAModule(mlp([1024 + 3, 1024, 2048, 2048]))
        self.fp3_module = FPModule(1, mlp([3072, 1024, 1024]))
        self.fp2_module = FPModule(3, mlp([1536, 1024, 1024]))
        self.fp1_module = FPModule(3, mlp([1024, 1024, 1024]))
        self.conv1 = nn.Conv1d(1024, 1024, 1)
        self.conv2 = nn.Conv1d(1024, num_classes, 1)
        self.drop1 = nn.Dropout(0.5)
        self.bn1 = nn.BatchNorm1d(1024)

    def forward(self, pos, idx1, idx2):
        x1, p1 = self.sa1_module(None, pos, idx1)
        x2, p2 = self.sa2_module(x1, p1, idx2)
        x3, p3 = self.sa3_module(x2, p2)
        x = self.fp1_module(self.fp2_module(self.fp3_module(x3, p3, p2, x2), p2, p1, x1), p1, pos, None)
        x = self.drop1(torch.relu(self.bn1(self.conv1(x.T[None]))))
        return torch.softmax(self.conv2(x)[0].T, 1)


def boxes(pts):
    """Return the centres of overlapping boxes that cover the cloud."""
    lo, hi, size = pts.min(0), pts.max(0), FSCT["box"]
    nb = np.ceil((hi - lo) / size)
    axes = [np.linspace(lo[d], lo[d] + nb[d] * size, int(nb[d] / (1 - FSCT["overlap"])) + 1) for d in range(3)]
    return np.vstack(np.meshgrid(*axes)).reshape(3, -1).T


@torch.no_grad()
def segment(xyz, net, device, rng):
    """Classify all points xyz (n, 3). Boxes with at most min_pts points are skipped, and boxes with more than max_pts
    points are subsampled. Every point gets the median probabilities of its k nearest points that the network has seen,
    and then the most likely class. Returns the classes (uint8) and the number of boxes."""
    pts = xyz - np.r_[(xyz[:, :2].min(0) + xyz[:, :2].max(0)) / 2, 0.0]  # origin in the centre of the plot
    half, out_pos = FSCT["box"] / 2, []
    for c in boxes(pts):
        box = pts[np.all((pts >= c - half) & (pts < c + half), 1)]
        if len(box) <= FSCT["min_pts"]:
            continue
        if len(box) > FSCT["max_pts"]:
            box = box[rng.permutation(len(box))[:FSCT["max_pts"]]]
        out_pos.append(box)
    clouds = [torch.from_numpy(b).float().to(device) for b in out_pos]
    clouds = [c - torch.round(c.mean(0)) for c in clouds]
    idx1 = fps(clouds, net.sa1_module.ratio)
    idx2 = fps([c[i] for c, i in zip(clouds, idx1)], net.sa2_module.ratio)
    out_p = [net(c, i1, i2).cpu().numpy() for c, i1, i2 in zip(clouds, idx1, idx2)]
    tree = cKDTree(np.concatenate(out_pos))
    probs, lab = np.concatenate(out_p), np.empty(len(pts), np.uint8)
    for s in range(0, len(pts), 200_000):
        _, j = tree.query(pts[s:s + 200_000], k=FSCT["k"], workers=-1)
        lab[s:s + 200_000] = np.median(probs[j], axis=1).argmax(1)
    return lab, len(out_p)
