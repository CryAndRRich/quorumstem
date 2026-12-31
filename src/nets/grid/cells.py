"""Creates the inputs of the grid networks: the thinned, hidden and rotated cells of the crops, the information about
every row, and then the image or the points that the network needs."""
from dataclasses import dataclass, field

import numpy as np
import torch

from channels import bark_image, bark_plane, ring_image, row_channels, shell_voxels
from common import SOURCES
from config import AIRBORNE, AZ, BIN, NR, REF_DENSITY
from points import axis_path, crop_points, point_cells


@dataclass
class Crops:
    """A batch of crops. at: source rows (crops, length); the other fields hold the random choices of augment.py. shown:
    0 for hidden rows; rng: random generator for operations on points, None for the global one."""
    trees: list
    at: np.ndarray
    stretch: np.ndarray
    turn: np.ndarray = None
    mirror: np.ndarray = None
    keep: np.ndarray = None
    airborne: np.ndarray = None
    dark: np.ndarray = None
    shown: torch.Tensor = None
    higher: np.ndarray = None
    training: bool = False
    rng: torch.Generator = field(default=None, repr=False)

    def __post_init__(self):
        crops = len(self.trees)
        for name, value in (("turn", 0), ("mirror", False), ("keep", 1.0), ("airborne", False), ("dark", False),
                            ("higher", 0.0)):
            if getattr(self, name) is None:
                setattr(self, name, np.full(crops, value))


def soft_clip(value, middle_half):
    middle, half = middle_half
    return middle + half * torch.tanh((value - middle) / half)


def keep_share(facts, crops, keep, tenth):
    """Return the probability (crops, rows, bands) that a point is kept. For crops that imitate airborne scans it
    depends on height and distance as given by facts["keep"]."""
    even = keep.view(-1, 1, 1).expand(-1, tenth.shape[1], NR)
    if not crops.airborne.any():
        return even
    shaped = (keep.view(-1, 1, 1) / facts["kept"] * facts["keep"][tenth]).clamp(max=1)
    return torch.where(torch.from_numpy(crops.airborne).to(keep.device).view(-1, 1, 1), shaped, even)


def thinned(count, share, some):
    """Thin the point counts of the crops `some` at random to the given share."""
    if len(some):
        part = count[some]
        count[some] = torch.binomial(part, share[some].expand_as(part).contiguous())
    return count


def cells_of(table, facts, crops, rows, valid, sparse=False):
    """Return the cells of the crops at the global rows `rows`. With `sparse`, thinned crops keep their own source and
    are marked by a flag."""
    def floats(values):
        return torch.tensor(np.asarray(values, float), device=table.dev, dtype=torch.float32)

    trees, count_crops = [table.trees[i] for i in crops.trees], len(crops.trees)
    stretch, keep = floats(crops.stretch).view(-1, 1), floats(crops.keep)
    density = floats([t["density"] for t in trees]).view(-1, 1)
    height = floats(crops.at) * BIN / stretch + BIN / 2
    top = floats([t["top"] + more for t, more in zip(trees, crops.higher)]).view(-1, 1) / stretch
    tenth = (height / top * AIRBORNE["deciles"]).floor().clamp(0, AIRBORNE["deciles"] - 1).long()
    some = table.gpu(np.nonzero((crops.keep < 1) | crops.airborne)[0])
    share = keep_share(facts, crops, keep, tenth)
    seen = valid if crops.shown is None else valid * crops.shown
    take = table.reader(rows)
    unthinned = take("counts").float()
    count = thinned(unthinned.clone(), share[:, :, None, :], some) * seen[..., None, None]
    origin = thinned(take("origin").float(), share.mean(-1, keepdim=True), some) * seen[..., None]
    lit = 1.0 - table.gpu(crops.dark).float().view(-1, 1, 1, 1)
    cells = {"unthinned": unthinned * valid[..., None, None], "count": count,
             "light": take("vint").float() / 255 * lit, "later": take("vlate").float() / 255 * lit,
             "origin": origin, "relief": take("relief").float() / 30 * seen[..., None]}
    sector = np.arange(AZ)
    turn, mirror = crops.turn[:, None], crops.mirror[:, None]
    order = table.gpu(np.where(mirror, turn - sector, turn + sector) % AZ).view(count_crops, 1, AZ, 1)
    for name, values in cells.items():
        index = order if values.dim() == 4 else order[..., 0]
        cells[name] = values.gather(2, index.expand_as(values))
    thin = np.array([t["src"] == "NO" for t in trees]) | crops.airborne
    source = floats([[(("NO" if low and not sparse else tree["src"]) == s) for s in SOURCES]
                     for low, tree in zip(thin, trees)])
    log_density = soft_clip(torch.log(density * keep.view(-1, 1)), facts["clip"]["density"])
    log_norm = soft_clip(torch.log(REF_DENSITY / density / keep.view(-1, 1)), facts["clip"]["norm"])
    bark, (cover, support, above) = table.row["rs"][rows], (table.row[name][rows] for name in ("cov", "sup", "above"))
    context = [height / 30, (top / 30).expand_as(height), height / top, (log_density / 10).expand_as(height),
               bark / 0.3, cover, support, above, *(source[:, k:k + 1].expand_as(height) for k in range(len(SOURCES)))]
    cells.update(context=torch.stack(context, 1) * valid[:, None], norm=torch.exp(log_norm)[..., None, None], bark=bark,
                 valid=valid, seen=seen, tenth=tenth)
    if sparse:
        cells["sparse"] = table.gpu(thin).float().view(-1, 1) * valid
    return cells


def net_inputs(cfg, table, facts, crops, rows, valid):
    """Return the inputs (a dict) of the network with the settings cfg for the crops at the global rows `rows`."""
    kind = cfg["net"]
    cells = cells_of(table, facts, crops, rows, valid, cfg.get("free_shift", False))
    if kind == "ring":
        return {"images": (ring_image(cells),)}
    if kind in ("bark", "rhythm"):
        return {"images": (bark_image(cells),)}
    if kind == "shell":
        return {"images": (shell_voxels(cells), bark_plane(cells, cells.get("sparse")))}
    points, row = crop_points(table, facts, crops, rows, cells), row_channels(cells)
    if kind == "point_rows":
        return {"row": row, "cells": point_cells(points, axis_path(table, crops, rows), cells, crops)}
    plane = bark_plane(cells)
    if kind == "bark_points":  # information that the learnt cells do not contain: relief, branch origins, context
        plane = torch.cat([plane[:, :2], plane[:, 3:]], 1)
    return {"row": row, "points": points, "plane": plane}
