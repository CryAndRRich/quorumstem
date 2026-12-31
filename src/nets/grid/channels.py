"""Turns the cells of the crops (cells.py) into the input images of the grid networks: ring, bark and shell images, and
the channels per row."""
import numpy as np
import torch

from common import SOURCES
from config import AZ, BARK_EDGES, NR

BAND_MIDDLE = tuple((low + high) / 2 for low, high in zip(BARK_EDGES[:-1], BARK_EDGES[1:]))  # m from the bark
NEAR = slice(1, 9)  # distance bands from -3 to 12 cm
CONTEXT = 8 + len(SOURCES)  # channels with information about a row (cells.context)
ROW_CHANNELS = 5 + CONTEXT
CHANNELS = {"ring": 9 + ROW_CHANNELS, "bark": NR + 4 + CONTEXT, "shell": 5, "plane": 3 + CONTEXT}


def band_place(cells):
    """Return the distance of every band from the bark, once divided by 1.3 m and once by the bark radius, each as
    (batch, rows, bands)."""
    middle = torch.tensor(BAND_MIDDLE, device=cells["bark"].device)
    valid = cells["valid"][..., None]
    relative = torch.clamp(middle / torch.clamp(cells["bark"], min=0.02)[..., None], -1, 20) / 20
    return (middle / 1.3).expand(*cells["bark"].shape, NR) * valid, relative * valid


def near_seen(cells):
    """Return whether there is a point near the bark in each sector: (batch, rows, sectors)."""
    return (cells["count"][..., NEAR].sum(-1) > 0).float()


def around_stem(cells):
    """Repeat the information about a row for every sector."""
    return cells["context"][..., None].expand(-1, -1, -1, AZ)


def log_origins(cells):
    return torch.log1p(cells["origin"] * cells["norm"][..., 0])


def bark_image(cells):
    """Return the bark image (batch, 30, rows, sectors): log point count per band, intensity near the bark, whether the
    sector is seen, relief, branch origins and context."""
    seen = near_seen(cells)
    weight = cells["unthinned"][..., NEAR]
    light = (weight * cells["light"][..., NEAR]).sum(-1) / weight.sum(-1).clamp(min=1) * seen
    return torch.cat([torch.log1p(cells["count"] * cells["norm"]).permute(0, 3, 1, 2), light[:, None], seen[:, None],
                      cells["relief"][:, None], log_origins(cells)[:, None], around_stem(cells)], 1)


def bark_plane(cells, flag=None):
    """Return a smaller bark image (batch, 14, rows, sectors): relief, branch origins, whether the sector is seen, and
    context. flag: an additional channel per row."""
    more = [] if flag is None else [flag[:, None, :, None].expand(-1, -1, -1, AZ)]
    return torch.cat([cells["relief"][:, None], log_origins(cells)[:, None], near_seen(cells)[:, None],
                      around_stem(cells), *more], 1)


def ring_image(cells):
    """Return the ring image (batch, 25, rows, bands), summarised over the sectors: log point count, share of filled
    sectors, mean and largest log count of the filled sectors, intensity, later returns, one-sidedness (low for a whorl,
    high for a single branch) and the position of the band, followed by the channels of the row."""
    count = cells["count"] * cells["norm"]
    filled = (cells["count"] > 0).float()
    total, points = count.sum(2), cells["count"].sum(2).clamp(min=1)
    angle = (torch.arange(AZ, device=count.device, dtype=count.dtype) + 0.5) * (2 * np.pi / AZ)
    lean = torch.sqrt((count * angle.cos()[:, None]).sum(2) ** 2 + (count * angle.sin()[:, None]).sum(2) ** 2)
    per_band = torch.stack([torch.log1p(total), filled.mean(2),
                            (torch.log1p(count) * filled).sum(2) / filled.sum(2).clamp(min=1),
                            torch.log1p(count.amax(2)), (cells["count"] * cells["light"]).sum(2) / points,
                            (cells["count"] * cells["later"]).sum(2) / points,
                            torch.where(total > 0, lean / total.clamp(min=1e-6), torch.zeros_like(total)),
                            *band_place(cells)], 1)
    return torch.cat([per_band, row_channels(cells)[..., None].expand(-1, -1, -1, NR)], 1)


def shell_voxels(cells):
    """Return the shell volume (batch, 5, rows, sectors, bands): log point count, intensity and later returns of the
    cells with points, and the position of the band."""
    filled = (cells["count"] > 0).float()
    return torch.stack([torch.log1p(cells["count"] * cells["norm"]), cells["light"] * filled, cells["later"] * filled,
                        *(place[:, :, None].expand_as(filled) for place in band_place(cells))], 1)


def row_channels(cells):
    """Return the channels per row (batch, 16, rows): mean and spread of the relief, branch origins, share of seen
    sectors, whether the row is empty, and context."""
    empty = (cells["count"].sum((2, 3)) == 0).float() * cells["valid"]
    return torch.cat([torch.stack([cells["relief"].mean(2), cells["relief"].std(2, unbiased=False),
                                   torch.log1p((cells["origin"] * cells["norm"][..., 0]).sum(2)),
                                   near_seen(cells).mean(2), empty], 1), cells["context"]], 1)
