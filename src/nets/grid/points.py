"""Provides the single points of the crops, for the cells learnt from points and for PointRow. The points get the same
augmentation as the cells."""
import numpy as np
import torch
import torch.nn.functional as F

from config import AZ, BARK_EDGES, BIN, NR
from sparse_levels import SPAN

GRID = 0.02  # cell size of PointRow (m)
TILT, JITTER = np.pi / 64, 0.005  # augmentation: tilt of a crop (rad), noise of a point (m)


def crop_points(table, facts, crops, rows, cells):
    """Return all points of the visible rows that remain after thinning. Each point has: crop, row, position within the
    row (-0.5 to 0.5), azimuth (in sectors), distance from the bark (m), intensity, return number and number of returns,
    bark radius of the row, and a random number that decides which points are kept in a full cell."""
    count_crops, length = rows.shape
    rows, dev, rng = rows.reshape(-1), table.dev, crops.rng
    first = table.first_point[rows]
    many = (table.first_point[rows + 1] - first) * (cells["seen"].reshape(-1) > 0)
    total = int(many.sum())
    place = torch.repeat_interleave(torch.arange(count_crops * length, device=dev), many, output_size=total)
    index = first[place] + torch.arange(total, device=dev) - (torch.cumsum(many, 0) - many)[place]
    crop = torch.div(place, length, rounding_mode="floor")
    share = torch.tensor(crops.keep, device=dev, dtype=torch.float32)[crop]
    if crops.airborne.any():
        edges = table.gpu(np.array(BARK_EDGES, np.float32))
        band = (torch.bucketize(table.take_points("r", index).float(), edges, right=True) - 1).clamp(0, NR - 1)
        shaped = (share / facts["kept"] * facts["keep"][cells["tenth"].reshape(-1)[place], band]).clamp(max=1)
        share = torch.where(table.gpu(crops.airborne)[crop], shaped, share)
    stay = torch.rand(total, device=dev, generator=rng) < share
    place, index, crop = place[stay], index[stay], crop[stay]
    stretch, turn = (torch.tensor(v, device=dev, dtype=torch.float32)[crop] for v in (crops.stretch, crops.turn))
    azimuth = table.take_points("a", index).float() * (AZ / 32768)
    azimuth = torch.where(table.gpu(crops.mirror)[crop], turn + 1 - azimuth, azimuth - turn)
    up = torch.remainder(table.take_points("h", index), 10).float() / 10
    light, echo, echoes = (table.take_points(name, index).float() for name in ("i", "ret", "nret"))
    dark = table.gpu(crops.dark)[crop]
    return {"crop": crop, "row": place - crop * length, "up": (up - 0.5) / stretch,
            "azimuth": azimuth.remainder(AZ).clamp(max=AZ - 1e-3), "off": table.take_points("r", index).float(),
            "light": torch.where(dark, 0.0, light / 255), "echo": torch.where(dark, 1.0, echo),
            "echoes": torch.where(dark, 1.0, echoes), "bark": table.row["rs"][rows[place]],
            "luck": torch.rand(len(index), device=dev, generator=rng), "crops": count_crops, "length": length}


def axis_path(table, crops, rows):
    """Return the stem axis of the crops relative to its mean (crops, rows, 2), rotated like the points. Removed or
    repeated internodes do not cause a jump."""
    axis = torch.stack([table.row["fx"][rows], table.row["fy"][rows]], 2)
    step = axis.diff(dim=1) * (rows.diff(dim=1).abs() <= 3)[..., None]
    path = F.pad(step.cumsum(1), (0, 0, 1, 0))
    path = path - path.mean(1, keepdim=True)
    azimuth = (torch.atan2(path[..., 1], path[..., 0]) + torch.pi) * (AZ / (2 * torch.pi))
    turn, mirror = table.gpu(crops.turn.astype(np.float32))[:, None], table.gpu(crops.mirror)[:, None]
    angle = torch.where(mirror, turn + 1 - azimuth, azimuth - turn) * (2 * torch.pi / AZ)
    return path.norm(dim=2, keepdim=True) * torch.stack([angle.cos(), angle.sin()], 2)


def point_cells(points, path, cells, crops):
    """Group the points into the finest grid of PointRow. Returns the position of one real point per cell and its
    features: log point count, intensity, share of later returns, distance from the bark and context of the row."""
    if not len(points["crop"]):  # if thinning removed all points of a crop, one point on the axis is added
        points = {name: v.new_zeros(1) if torch.is_tensor(v) else v for name, v in points.items()}
    crop, row, length, many = points["crop"], points["row"], points["length"], points["crops"]
    dev, rng = path.device, crops.rng
    angle, distance = points["azimuth"] * (2 * torch.pi / AZ), points["bark"] + points["off"]
    height = (row.float() + 0.5 + points["up"]) * BIN
    xyz = torch.stack([distance * angle.cos(), distance * angle.sin(), height], 1)
    xyz[:, :2] += path[crop, row]
    if crops.training:
        tilt = (torch.rand(many, 2, device=dev, generator=rng) * 2 - 1) * TILT
        for axis in (0, 1):
            xyz[:, axis] += tilt[crop, axis] * (height - length * BIN / 2)
        xyz += (JITTER * torch.randn(xyz.shape, device=dev, generator=rng)).clamp(-4 * JITTER, 4 * JITTER)
    low, high = (torch.full((many, 3), sign * torch.inf, device=dev).scatter_reduce(
        0, crop[:, None].expand(-1, 3), xyz, how) for sign, how in ((1, "amin"), (-1, "amax")))
    middle = torch.cat([(low[:, :2] + high[:, :2]) / 2, low[:, 2:]], 1)
    cell = torch.floor((xyz - low[crop]) / GRID).long() + 1
    assert int(cell.max()) < SPAN - 1
    key, at = torch.unique(((crop * SPAN + cell[:, 0]) * SPAN + cell[:, 1]) * SPAN + cell[:, 2], return_inverse=True)
    order = torch.argsort(at, stable=True)
    count = torch.bincount(at, minlength=len(key))
    kept = order[torch.cumsum(count, 0) - count]
    mean = torch.stack([points["light"], (points["echo"] > 1).float()], 1)
    mean = torch.zeros(len(key), 2, device=dev).index_add_(0, at, mean) / count[:, None]
    xyz, crop, row, off = (xyz - middle[crop])[kept], crop[kept], row[kept], points["off"][kept]
    norm = cells["norm"][..., 0, 0].expand(many, length)[crop, row]
    extra = torch.cat([torch.log1p(count * norm)[:, None], mean, off[:, None], cells["context"][crop, :, row]], 1)
    return {"key": key, "xyz": xyz, "extra": extra, "off": off, "row": crop * length + row}
