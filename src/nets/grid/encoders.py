"""Encoders of the grid networks. They turn the cells around the stem into one feature vector per row of 1 cm."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import AZ

WIDE = 32  # channels of the first layers
CELL_CAP = 16  # most points used per cell; chosen at random in training, fixed in prediction


def ring_stack(wide_in):
    """3 x 3 convolutions over height and distance that reduce the 15 distance bands to one."""
    def layer(narrow, wide, stride=1):
        return nn.Sequential(nn.Conv2d(narrow, wide, 3, stride=(1, stride), padding=1, bias=False),
                             nn.BatchNorm2d(wide), nn.GELU())
    return nn.Sequential(layer(wide_in, WIDE), layer(WIDE, WIDE), layer(WIDE, 2 * WIDE, 2),
                         layer(2 * WIDE, 2 * WIDE, 2), layer(2 * WIDE, 4 * WIDE, 2), layer(4 * WIDE, 4 * WIDE, 2),
                         layer(4 * WIDE, 4 * WIDE))


def around(x, dim):
    """Pad the axis `dim` by one sector on both sides, since the sectors form a closed circle around the stem."""
    return torch.cat([x.narrow(dim, x.shape[dim] - 1, 1), x, x.narrow(dim, 0, 1)], dim)


class BarkConv(nn.Module):
    """3 x 3 convolution over height and sector, closed around the stem."""

    def __init__(self, wide_in, wide, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(wide_in, wide, 3, stride=(1, stride), bias=False)
        self.bn = nn.BatchNorm2d(wide)

    def forward(self, x):
        return F.gelu(self.bn(self.conv(F.pad(around(x, 3), (0, 0, 1, 1)))))


def bark_stack(wide_in):
    """Convolutions that reduce the 32 sectors to one."""
    return nn.Sequential(BarkConv(wide_in, WIDE), BarkConv(WIDE, WIDE), BarkConv(WIDE, 2 * WIDE, 2),
                         BarkConv(2 * WIDE, 2 * WIDE, 2), BarkConv(2 * WIDE, 4 * WIDE, 2),
                         BarkConv(4 * WIDE, 4 * WIDE, 2), BarkConv(4 * WIDE, 4 * WIDE, 2))


class ShellResidual(nn.Module):
    """Residual block on (batch, channels, height, sector, distance): a 3 x 3 convolution over height and distance, then
    a convolution of width 3 around the stem."""

    def __init__(self, wide):
        super().__init__()
        self.c1 = nn.Conv3d(wide, wide, (3, 1, 3), padding=(1, 0, 1), bias=False)
        self.c2 = nn.Conv3d(wide, wide, (1, 3, 1), bias=False)
        self.b1, self.b2 = nn.BatchNorm3d(wide), nn.BatchNorm3d(wide)

    def forward(self, x):
        return F.gelu(x + self.b2(self.c2(around(F.gelu(self.b1(self.c1(x))), 3))))


class Shell(nn.Module):
    """Encoder of the shell volume (batch, channels, rows, sectors, bands) and the bark image (batch, channels, rows,
    sectors). It uses 3D convolutions at 2 cm, attention and a maximum over the distance bands, and then the bark
    convolutions. Output: (batch, 128, rows)."""

    def __init__(self, wide_in, wide_plane, wide=(24, 32)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(wide_in, wide[0], 3, stride=(2, 1, 2), padding=(1, 0, 1), bias=False),
                                  nn.BatchNorm3d(wide[0]), nn.GELU())
        self.res0 = ShellResidual(wide[0])
        self.down = nn.Sequential(
            nn.Conv3d(wide[0], wide[1], (1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1), bias=False),
            nn.BatchNorm3d(wide[1]), nn.GELU())
        self.res1 = ShellResidual(wide[1])
        self.att = nn.Conv3d(wide[1], 1, 1)
        self.stack = bark_stack(2 * wide[1] + wide_plane)

    def forward(self, voxels, plane):
        x = self.res1(self.down(self.res0(self.stem(around(voxels, 3)))))
        share = torch.softmax(self.att(x).float(), -1).to(x.dtype)
        batch, channels, rows, sectors = plane.shape
        plane = plane.view(batch, channels, rows // 2, 2, sectors).mean(3)
        x = torch.cat([(share * x).sum(-1), x.amax(-1), plane], 1)
        return self.stack(x).squeeze(-1).repeat_interleave(2, -1)


class PointCells(nn.Module):
    """Learns the content of the cells from single points: a small network on every point, followed by the maximum and
    mean over the points of a cell. A cell covers a row, a sector and, if `edges` is given, a distance band. Output:
    (batch, 2 wide + 2, rows, sectors[, bands]); the last two channels are the log point count and a flag for empty
    cells."""

    def __init__(self, wide, edges=None):
        super().__init__()
        self.wide = wide
        self.register_buffer("edges", torch.tensor(edges or (0.0,), dtype=torch.float32), persistent=False)
        self.bands = len(edges) - 1 if edges else 1
        self.mlp = nn.Sequential(nn.Linear(11, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 32), nn.LayerNorm(32),
                                 nn.GELU(), nn.Linear(32, wide))

    def forward(self, points):
        crops, length, bands = points["crops"], points["length"], self.bands
        sector = points["azimuth"].floor().clamp(0, AZ - 1)
        off = points["off"]  # m from the bark
        if bands > 1:
            band = (torch.bucketize(off, self.edges, right=True) - 1).clamp(0, bands - 1)
            low, high = self.edges[band], self.edges[band + 1]
            third = (off - (low + high) / 2) / (high - low)
        else:
            band = torch.zeros_like(points["crop"])
            third = torch.clamp(off / points["bark"].clamp(min=0.02), -1, 20) / 20
        cell = ((points["crop"] * length + points["row"]) * AZ + sector.long()) * bands + band
        order = torch.argsort(cell * (1 << 31) + (points["luck"] * (1 << 31)).long(), stable=True)
        cell = cell[order]
        first = torch.ones_like(cell, dtype=torch.bool)
        first[1:] = cell[1:] != cell[:-1]
        place = torch.arange(len(cell), device=cell.device)
        rank = place - torch.cummax(torch.where(first, place, torch.zeros_like(place)), 0).values
        keep = rank < CELL_CAP
        kept, rank = order[keep], rank[keep]
        filled, inverse, count = torch.unique_consecutive(cell[keep], return_inverse=True, return_counts=True)
        geometry = torch.stack([points["up"][kept] * 2, (points["azimuth"][kept] - sector[kept] - 0.5) * 2,
                                third[kept]], 1)
        middle = torch.zeros(len(filled), 3, device=off.device).index_add_(0, inverse, geometry) / count[:, None]
        echo, echoes = points["echo"][kept], points["echoes"][kept]
        x = torch.cat([geometry, geometry - middle[inverse], torch.stack(
            [points["light"][kept], echo / 5, echoes / 5, (echo >= echoes).float(), off[kept] / 1.3], 1)], 1)
        x = self.mlp(x).float()
        slots = torch.full((len(filled), CELL_CAP, self.wide), float("-inf"), device=x.device)
        slots[inverse, rank] = x  # each slot is written only once, so the result does not depend on the order
        largest = slots.amax(1)
        mean = torch.zeros(len(filled), self.wide, device=x.device).index_add(0, inverse, x) / count[:, None]
        half = torch.float16 if x.is_cuda else x.dtype  # the next layer runs in half precision
        dense = torch.zeros(crops * length * AZ * bands, 2 * self.wide + 2, device=x.device, dtype=half)
        dense[:, -1] = 1.0
        dense[filled] = torch.cat([largest, mean, torch.log1p(count.float())[:, None],
                                   torch.zeros_like(largest[:, :1])], 1).to(half)
        dense = dense.view(crops, length, AZ, bands, -1)
        return dense.permute(0, 4, 1, 2, 3) if bands > 1 else dense[..., 0, :].permute(0, 3, 1, 2)
