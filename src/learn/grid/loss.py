"""Batches and losses of the grid networks."""
import numpy as np
import torch
import torch.nn.functional as F

from augment import (airborne_draw, crop_draw, dark_draw, hide_draw, positions, splice, thin_draw, tree_weights,
                     turn_draw)
from cells import Crops, net_inputs
from common import SOURCES
from config import AZIMUTH_WEIGHT, CROP, OUTSIDE_SHARE, RHYTHM_WEIGHT
from radius_targets import radius_loss
from rhythm_loss import chain_loss, clicked_sector, sector_loss

NEAR, CELL_WEIGHT, CELL_REACH = 15, 0.2, 0.9  # second loss of PointRow: rows around a whorl, weight, distance (m)


def training_batch(table, facts, pool, weights, rng, cfg, size, on_points=None, labelled=True):
    """Create a batch of `size` augmented crops from the trees `pool`. Returns the inputs and the targets. Crops from
    additional clouds (labelled=False) are not cut at whorls, because they have no labels. on_points: random generator
    for operations on points."""
    trees, stretch, start = crop_draw(table, pool, weights, size, rng, labelled and cfg.get("by_metres", False),
                                      cfg.get("ends", False))
    at = positions(start, stretch, CROP)
    source_at, higher = splice(table, trees, at, rng) if labelled else (at, None)
    rows, valid, whorl = table.view(trees, source_at, stretch)
    turn, mirror = turn_draw(rng, size)
    shown = table.gpu(hide_draw(rng, size, CROP))
    keep = thin_draw(rng, [table.trees[i]["src"] for i in trees])
    airborne, share = airborne_draw(rng, [table.trees[i] for i in trees])
    crops = Crops(trees, at, stretch, turn, mirror, np.where(airborne, share, keep), airborne, dark_draw(rng, size),
                  shown, higher, True, on_points)
    inputs = net_inputs(cfg, table, facts, crops, rows, valid)
    if cfg["learns"] == "stem":
        return inputs, {"radius": table.row["radius"][rows], "weight": table.row["on_stem"][rows] * valid}
    lesson = {"heat": table.row["target"][rows], "weight": table.row["weight"][rows] * valid}
    if labelled and cfg["net"] in ("rhythm", "point_rows"):
        lesson["whorl"] = whorl * lesson["weight"]
    if labelled and cfg["net"] == "rhythm":
        lesson["sector"] = clicked_sector(table, rows, valid, turn, mirror)
        lesson["source"] = table.gpu(np.array([SOURCES.index(table.trees[i]["src"]) for i in trees]))
    return inputs, lesson


def heat_loss(logit, heat, weight):
    loss = F.binary_cross_entropy_with_logits(logit, heat, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp(min=1)


def cell_loss(answer, cells, whorl, weight):
    """Loss for the second output of PointRow: whether a labelled whorl lies within NEAR rows of a cell near the bark,
    and at which distance."""
    crops, length = whorl.shape
    row = torch.arange(length, device=whorl.device)
    gap = torch.full((crops, length), 1e4, device=whorl.device)
    for crop in range(crops):
        at = torch.nonzero(whorl[crop] > 0)[:, 0]
        if len(at):
            away = at[:, None] - row[None]
            gap[crop] = away.gather(0, away.abs().argmin(0, keepdim=True))[0].float()
    gap = gap.view(-1)[cells["row"]]
    use = ((weight > 0).view(-1)[cells["row"]] & (cells["off"] < CELL_REACH)).float()
    hit = (gap.abs() <= NEAR).float()
    near = F.binary_cross_entropy_with_logits(answer[:, 0], hit, reduction="none")
    far = F.smooth_l1_loss(answer[:, 1], gap.clamp(-NEAR, NEAR) / NEAR, reduction="none", beta=0.2)
    return (near * use).sum() / use.sum().clamp(min=1) + (far * use * hit).sum() / (use * hit).sum().clamp(min=1)


def lesson_loss(net, inputs, lesson):
    """Return the loss of a batch and its parts."""
    rhythm = "sector" in lesson
    with torch.autocast("cuda", dtype=net.precision):
        logit, more = net(inputs, True) if rhythm else net(inputs)
    logit = logit.float()
    if "radius" in lesson:
        loss = radius_loss(logit, more.float(), lesson["radius"], lesson["weight"])
        return loss, (loss,)
    parts = [heat_loss(logit, lesson["heat"], lesson["weight"])]
    loss = parts[0]
    if rhythm:
        parts += [sector_loss(more.float(), lesson["sector"]),
                  chain_loss(logit, lesson["whorl"], lesson["weight"], lesson["source"], net.dur.float())]
        loss = loss + AZIMUTH_WEIGHT * parts[1] + RHYTHM_WEIGHT * parts[2]
    elif "whorl" in lesson:
        parts.append(cell_loss(more.float(), inputs["cells"], lesson["whorl"], lesson["weight"]))
        loss = loss + CELL_WEIGHT * parts[1]
    return loss, tuple(parts)


class Lessons:
    """Creates the training batches: crops of the labelled trees `pool` and, if a table of additional clouds is given,
    half as many crops of its trees `others`, whose loss is added."""

    def __init__(self, cfg, table, facts, pool, outside=None, others=()):
        self.cfg, self.table, self.facts, self.pool = cfg, table, facts, pool
        self.weights, self.outside, self.others = tree_weights(table, pool), outside, others

    def batch(self, rng, size, on_points=None):
        """Return a batch of `size` crops of the labelled trees."""
        return training_batch(self.table, self.facts, self.pool, self.weights, rng, self.cfg, size, on_points)

    def losses(self, net, rng):
        """Return the function that computes the losses of one step (used by loop.Loop)."""
        size = self.cfg["batch"]
        batches = [self.batch(rng, size)]
        if self.outside is not None:
            batches.append(training_batch(self.outside, self.facts, self.others, np.ones(len(self.others)), rng,
                                          self.cfg, round(OUTSIDE_SHARE * size), labelled=False))

        def losses():
            loss, parts = lesson_loss(net, *batches[0])
            for batch in batches[1:]:
                more = lesson_loss(net, *batch)[0]
                loss, parts = loss + more, (*parts, more)
            return loss, parts
        return losses
