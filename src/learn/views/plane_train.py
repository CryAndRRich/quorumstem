"""Training and prediction of PlaneNet."""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import SOURCES
from config import HEAT_SIGMA, TOL
from plane_clouds import ROWS, TURN, changes, unchanged
from plane_net import OUTPUTS, PlaneNet
from run_table import copy_shares

MIX = (0.45, 0.30, 0.25)  # share of crops per source
RATE, DECAY, AVERAGE, RISE = 2e-3, 0.02, 0.998, 150  # decay of the weight average; number of warm-up steps
WIDTH = {"FI": 0.01, "NO": 0.02, "SE": 0.01}  # width of a label in the density (standard deviation, m)
VIEWS, STRIDE, BEYOND = 4, 192, 30  # number of views; rows between two windows; rows beyond both ends of a tree


def lesson_loss(out, source, height, bark, inside, scale, radius_error, whorls, stems):
    """Return the loss: cross-entropy for the density, tolerance, end and heat outputs, and a smooth L1 loss for the
    radius. whorls (m) and stems (rows of z, D) are the labels of the trees."""
    out, dev, most = dict(zip(OUTPUTS, out.unbind(1))), out.device, max(len(some) for some in whorls)
    labels = np.stack([np.pad(some, (0, most - len(some)), constant_values=1e6) for some in whorls])
    labels = torch.tensor(labels, dtype=torch.float32, device=dev)
    first, last = (torch.tensor([end(some) for some in whorls], dtype=torch.float32, device=dev)[:, None]
                   for end in (min, max))
    gap = (height[..., None] - labels[:, None]) * scale[:, None, None]
    narrow, bell = (torch.tensor([width[name] for name in SOURCES], device=dev)[source][:, None, None]
                    for width in (WIDTH, HEAT_SIGMA))
    density = (torch.exp(-0.5 * (gap / narrow) ** 2) * 0.01 / (narrow * math.sqrt(TURN))).sum(2).clamp(max=1)
    near = gap.abs().amin(2)
    labelled, inner = ((height <= last + TOL) & inside).float(), inside.float()

    def entropy(name, target, weight):
        loss = F.binary_cross_entropy_with_logits(out[name], target, reduction="none")
        return (loss * weight).sum() / weight.sum().clamp(min=1)

    at = height.detach().cpu().numpy()
    width = np.stack([np.interp(z, stem[:, 0], stem[:, 1], left=np.nan, right=np.nan) for z, stem in zip(at, stems)])
    width = torch.tensor(width, dtype=torch.float32, device=dev)
    known, miss = torch.isfinite(width), (width.nan_to_num() / 2 - bark + radius_error) * 100
    radius = F.smooth_l1_loss(out["radius"], miss.clamp(-6, 6), reduction="none", beta=0.5)
    ends = entropy("below", (height <= last).float(), inner) + entropy("above", (height >= first).float(), inner)
    parts = {"density": 10 * entropy("density", density, labelled),
             "tolerance": 0.25 * entropy("near", (near <= TOL).float(), labelled), "ends": 0.1 * ends,
             "radius": 0.1 * ((radius * known).sum() / known.sum().clamp(min=1)),
             "heat": entropy("heat", torch.exp(-0.5 * (near / bell[..., 0]) ** 2), labelled)}
    return sum(parts.values()), parts


class Lessons:
    """Creates training crops of the trees `pool`. heights: whorl heights (m) by tree; stems: labelled stem rows by
    tree."""

    def __init__(self, cfg, pictures, pool, heights, stems):
        self.cfg, self.pictures, self.heights, self.stems = cfg, pictures, heights, stems
        self.by_source = [[tree for tree in pool if tree["src"] == source] for source in SOURCES]

    def batch(self, rng, on_points):
        """Return the inputs of new crops, the height, bark radius and inside-the-tree flag of their rows, the
        augmentation, and the names of the trees."""
        count, low = self.cfg["batch"], -0.2 * ROWS / 100
        some = [self.by_source[source] for source in rng.choice(len(SOURCES), count, p=MIX)]
        trees = [of_source[rng.integers(len(of_source))] for of_source in some]
        tops = [min(tree["rows"] / 100, self.heights[tree["tree"]][-1] + 1.5) - 0.8 * ROWS / 100 for tree in trees]
        dev = self.pictures.dev
        how = changes(torch.tensor([SOURCES.index(tree["src"]) for tree in trees], device=dev), on_points)
        start = [rng.uniform(low, max(top, low + 0.1)) for top in tops]
        inputs, *rows = self.pictures.draw(trees, start, how, on_points)

        def noise(*size):
            return torch.randn(count, *size, device=dev, generator=on_points)

        context = inputs["context"]  # the input must not reveal which tree it is
        context[:, 3] -= how["radius"] * 5
        context[:, 4] *= 1 + 0.08 * noise(1)
        context[:, :3] *= 1 + 0.04 * noise(1, 1)
        return inputs, rows, how, [tree["tree"] for tree in trees]


def train(lessons, steps, seed, log):
    """Train a network for `steps` steps. Returns the network with averaged weights and the seconds per step."""
    dev, half = lessons.pictures.dev, lessons.cfg["batch"] // 2
    torch.manual_seed(seed)
    rng, on_points = np.random.default_rng(seed), torch.Generator(dev).manual_seed(seed)
    net = PlaneNet().to(dev).train()
    mean = {name: value.detach().clone() for name, value in net.state_dict().items()}
    groups = [{"params": [p for p in net.parameters() if (p.ndim > 1) == deep], "weight_decay": DECAY * deep}
              for deep in (True, False)]
    optimiser = torch.optim.AdamW(groups, lr=RATE, betas=(0.9, 0.98))
    start = time.time()
    for step in range(1, steps + 1):
        for group in optimiser.param_groups:
            group["lr"] = RATE * min(step / RISE, 1) * (0.49 * (1 + math.cos(math.pi * (step - 1) / steps)) + 0.02)
        inputs, rows, how, names = lessons.batch(rng, on_points)
        optimiser.zero_grad()
        for part in (slice(None, half), slice(half, None)):  # two passes per step to halve the memory
            some = {name: value[part] for name, value in inputs.items()}
            with torch.autocast(dev.type, torch.bfloat16):
                out = net(**some)
            loss, parts = lesson_loss(out.float(), some["source"], *(value[part] for value in rows), how["scale"][part],
                                      how["radius"][part], [lessons.heights[name] for name in names[part]],
                                      [lessons.stems[name] for name in names[part]])
            (loss / 2).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(mean.values()), list(net.state_dict().values()),
                                 1 - min(AVERAGE, step / (step + 19)))
        if step % 200 == 0 or step == steps:
            pace = (time.time() - start) / step
            assert torch.isfinite(loss), f"the loss is not finite at step {step}"
            log(f"step {step}/{steps}: " + ", ".join(f"{name} {value.item():.3f}" for name, value in parts.items())
                + f"; {pace:.2f} s a step, {pace * (steps - step) / 60:.0f} min to go")
    net.load_state_dict(mean)
    return net.eval(), (time.time() - start) / steps


@torch.no_grad()
def logits(net, pictures, tree, keep=1.0, seed=(), views=VIEWS):
    """Return the heat logits of all rows of a tree, thinned to the share `keep`. Overlapping windows are blended, and
    the result is averaged over rotated and mirrored views."""
    dev, rows, kept = pictures.dev, tree["rows"], None
    if keep < 1:
        points = int(pictures.first[tree["off"] + rows] - pictures.first[tree["off"]])
        kept = torch.from_numpy(np.random.default_rng(seed).random(points) < keep).to(dev)
    end = rows + BEYOND - ROWS
    starts = list(range(-BEYOND, max(end, -BEYOND) + 1, STRIDE))
    starts += [end] if starts[-1] < end else []
    total, weight = (torch.zeros(rows + 2 * BEYOND + ROWS, device=dev) for _ in range(2))
    row = torch.arange(ROWS, device=dev)
    ramp = torch.minimum(row + 1, ROWS - row).clamp(max=96) / 96
    windows = [(start, view) for view in range(views) for start in starts]
    for i in range(0, len(windows), 16):
        some = windows[i:i + 16]
        view = torch.tensor([view for _, view in some], device=dev)
        how = unchanged(1.0 - 2 * (view % 2), TURN * (view + 0.37 * (view % 3)) / views)
        inputs, *_ = pictures.draw([tree] * len(some), [start / 100 for start, _ in some], how,
                                 torch.Generator(dev).manual_seed(0), kept)
        with torch.autocast(dev.type, torch.bfloat16):
            out = net(**inputs).float()[:, OUTPUTS.index("heat")]
        for logit, (start, _) in zip(out, some):
            end_of_tree = row < ROWS // 2 if start == starts[0] else (row >= ROWS // 2) & (start == starts[-1])
            share = torch.where(end_of_tree, 1.0, ramp)
            here = slice(start + BEYOND, start + BEYOND + ROWS)
            total[here] += logit * share
            weight[here] += share
    return (total / weight.clamp(min=1e-6))[BEYOND:BEYOND + rows].cpu().numpy().astype(np.float32)


def read(net, pictures, tree):
    """Return both predictions of a tree (2, rows), in the order of config.ROW."""
    return np.stack([logits(net, pictures, tree, views=views) for views in (1, VIEWS)])


def read_copies(net, pictures, tree, trees, mean):
    """Return the predictions for a tree thinned to the density of every NO test tree (copies, rows). If a test tree is
    not sparser, `mean` is used."""
    return np.stack([mean if keep >= 1 else logits(net, pictures, tree, keep, [k, tree["off"]])
                     for k, keep in enumerate(copy_shares(trees, tree))])
