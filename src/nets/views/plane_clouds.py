"""Creates the inputs of PlaneNet: the points of a crop on vertical half planes around the stem (point count,
visibility, intensity, height within the row) and information about every row (heights, bark radius, number of
points)."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from common import SOURCES

ROWS, PLANES, REACH, WIDE = 512, 16, 32, 0.045  # rows of 1 cm per crop; half planes; their columns and width (m)
INSIDE, FAR = 0.06, 1.6  # start inside the bark, largest distance (m)
TURN = 2 * math.pi


def between(rng, count, low, high, log=False):
    value = torch.rand(count, device=rng.device, generator=rng)
    return torch.exp(value * math.log(high / low) + math.log(low)) if log else value * (high - low) + low


def changes(source, rng):
    """Draw the random augmentation for a batch: thinning by up to two orders of magnitude, noise, stretching, rotation,
    mirroring, hidden sectors and shifts of the axis. A third of the FI and SE crops imitate airborne scans."""
    count, airborne = len(source), source == SOURCES.index("NO")

    def even(low, high, log=False):
        return between(rng, count, low, high, log)

    def yes(share):
        return torch.rand(count, device=rng.device, generator=rng) < share

    def wave():
        knots = torch.randn(count, 1, 6, device=rng.device, generator=rng)
        return F.interpolate(knots, size=ROWS, mode="linear", align_corners=True)[:, 0]

    like = ~airborne & yes(0.33)
    keep = torch.where(yes(0.45), 1.0, even(0.015, 1.0, True))
    keep = torch.where(airborne, even(0.35, 1.3).clamp(max=1), torch.where(like, even(0.012, 0.12, True), keep))
    middle, half = even(0, ROWS / 100), even(0.2, 1.5)
    away = torch.where(airborne | like, even(0, 0.04), even(0, 0.012))[:, None]
    return {"scale": even(0.85, 1.18, True), "keep": keep, "flip": torch.where(yes(0.5), 1.0, -1.0),
            "turn": even(0, TURN), "noise": torch.where(like, even(0.008, 0.03), even(0, 0.012) * yes(0.3)),
            "gain": even(0.7, 1.3), "lift": even(-0.15, 0.15), "bright": yes(0.8).float(),
            "hide_at": even(0, TURN), "hide": even(0.3, 1.6) * yes(0.4),
            "hide_from": middle - half, "hide_to": middle + half, "x": wave() * away, "y": wave() * away,
            "radius": wave() * away * 0.7 + torch.randn(count, 1, device=rng.device, generator=rng) * away * 0.5}


def unchanged(flip, turn):
    """Return the settings for prediction: only mirroring and rotation."""
    none, flat = torch.zeros(len(flip), device=flip.device), torch.zeros(len(flip), ROWS, device=flip.device)
    return {**dict.fromkeys(("scale", "keep", "gain", "bright"), none + 1), "flip": flip, "turn": turn,
            **dict.fromkeys(("noise", "lift", "hide_at", "hide", "hide_from", "hide_to"), none),
            **dict.fromkeys(("x", "y", "radius"), flat)}


class PlaneClouds:
    """The points of a table on the GPU, from which crops are drawn."""

    def __init__(self, dev, folder):
        def load(name):
            return torch.from_numpy(np.load(folder / f"{name}.npy")).to(dev)
        self.dev, self.first, self.bark = dev, load("pts_ptr"), load("rows_rs")
        self.height, self.angle, self.off, self.light = (load(f"pts_{name}") for name in ("h", "a", "r", "i"))

    def draw(self, trees, start, how, rng, kept=None):
        """Return the inputs of crops that start at the heights `start` (m), and the height, the bark radius and an
        inside-the-tree flag of their rows. how: result of changes(); kept: a mask of the points of one tree that all
        crops share."""
        dev, count = self.dev, len(trees)
        start, scale = torch.as_tensor(start, dtype=torch.float32, device=dev), how["scale"]
        off, rows = (torch.tensor([tree[name] for tree in trees], device=dev) for name in ("off", "rows"))
        first, last = (self.first[off + torch.minimum((height * 100).long().clamp(min=0), rows)]
                       for height in (start, start + ROWS / 100 / scale + 0.011))
        crop = torch.repeat_interleave(torch.arange(count, device=dev), last - first)
        at = torch.arange(len(crop), device=dev) + (first - torch.cumsum(last - first, 0) + (last - first))[crop]
        some = self.off[at] < FAR
        some &= torch.rand(len(at), device=dev, generator=rng) < how["keep"][crop]
        if kept is not None:
            some &= kept[at - self.first[off[0]]]
        at, crop = at[some], crop[some]
        up = (self.height[at].float() / 1000 - start[crop]) * scale[crop]
        angle, away = self.angle[at].float() * (TURN / 32768), self.off[at].float()
        row = crop * ROWS + (up * 100).long().clamp(0, ROWS - 1)
        x, y, radius = (how[name].view(-1)[row] for name in ("x", "y", "radius"))
        away = away + x * angle.cos() + y * angle.sin() + radius
        angle = how["flip"][crop] * angle + how["turn"][crop]
        away, up = (value + how["noise"][crop] * torch.randn(len(crop), device=dev, generator=rng)
                    for value in (away, up))
        light = self.light[at].float() / 255 * 1.2
        light = (light * how["gain"][crop] + how["lift"][crop]).clamp(0, 1.5) * how["bright"][crop]
        gap = ((angle - how["hide_at"][crop] + math.pi).remainder(TURN) - math.pi).abs()
        hidden = (gap < how["hide"][crop]) & (up > how["hide_from"][crop]) & (up < how["hide_to"][crop])
        hidden &= torch.rand(len(up), device=dev, generator=rng) < 0.95
        shown = (up >= 0) & (up < ROWS / 100) & ~hidden
        planes, points = self.cells(count, crop[shown], up[shown], angle[shown].remainder(TURN), away[shown],
                                    light[shown])
        height = start[:, None] + (torch.arange(ROWS, device=dev) + 0.5) / 100 / scale[:, None]
        row, top = (height * 100).floor().long(), rows[:, None] / 100
        inside = (row >= 0) & (row < rows[:, None])
        bark = self.bark[off[:, None] + torch.minimum(row.clamp(min=0), rows[:, None] - 1)]
        context = torch.stack([height / top, height / 20, (top - height) / 20, bark * 5, (top / 30).expand_as(height),
                               torch.log1p(points) / 6, inside.float()], 1)
        source = torch.tensor([SOURCES.index(tree["src"]) for tree in trees], device=dev)
        return {"planes": planes, "context": context, "source": source}, height, bark, inside

    def cells(self, count, crop, up, angle, away, light):
        """Sort the points into the half planes of `count` crops and count the points per row."""
        points = torch.bincount(crop * ROWS + (up * 100).long().clamp(0, ROWS - 1), minlength=count * ROWS)
        column = ((away + INSIDE) / WIDE).floor().long()
        plane = (angle / TURN * PLANES).long().clamp(0, PLANES - 1)
        row = (up * 50).long().clamp(0, ROWS // 2 - 1)
        near = (column >= 0) & (column < REACH)
        cell = (((crop * PLANES + plane) * (ROWS // 2) + row) * REACH + column)[near]
        total = count * PLANES * (ROWS // 2) * REACH
        many = torch.bincount(cell, minlength=total).float()

        def mean(value):
            return torch.zeros(total, device=self.dev).index_add_(0, cell, value[near]) / many.clamp(min=1)

        planes = torch.stack([torch.log1p(many) * 0.7, (many > 0).float(), mean(light), mean(up * 50 - row - 0.5)])
        return planes.view(4, count, PLANES, ROWS // 2, REACH).transpose(0, 1), points.view(count, ROWS)
