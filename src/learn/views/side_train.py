"""Training and prediction of SideNet and SideNet-Mask. Rows are 2 cm high, and a crop has LENGTH rows."""
import time

import numpy as np
import torch
import torch.nn as nn

from align import bells
from common import SOURCES
from config import HEAT_SIGMA
from loss import heat_loss
from run_table import copy_shares
from side_net import SideNet
from side_views import PATCH, looks, patch_draw, show, shown_channel

LENGTH, MIX = 512, (0.5, 0.25, 0.25)  # share of crops per source
STRETCH = (0.8, 0.15)  # share of crops that are stretched, largest stretch
CLIP, RISE = 1.0, 0.15  # largest gradient norm; share of steps for warm-up
READ = (0.9, 1.0, 1.1)  # stretch factors that are averaged
SHOW = (-0.3, 0.8)  # SideNet-Mask: range of the share of whorls that is shown; below 0, none is shown
SHOWN = 0.06  # rows within this distance (m) of a shown whorl are left out of the loss
ROUNDS, SURE = 3, 0.8  # number of prediction rounds; chance above which a whorl is shown next


class Lessons:
    """Creates training crops of the trees `pool` with whorls at the given heights (m, by tree). The heat around a label
    has the width used in the table times cfg["bell"]."""

    def __init__(self, cfg, pictures, pool, heights, seed):
        self.cfg, self.pictures, self.heights = cfg, pictures, heights
        self.by_source = [sorted((t for t in pool if t["src"] == s), key=lambda t: t["tree"]) for s in SOURCES]
        self.rows = {}
        for tree in pool:
            heat, labelled = bells(tree["rows"], heights[tree["tree"]], HEAT_SIGMA[tree["src"]])
            pairs = [values[:len(values) // 2 * 2].reshape(-1, 2) for values in (heat.astype(np.float32), labelled)]
            self.rows[tree["tree"]] = pairs[0].mean(1) ** (1 / cfg["bell"] ** 2), pairs[1].all(1)
        self.masks = np.random.default_rng([*divmod(seed, 100), 23])  # random numbers for the masks

    def batch(self, rng):
        """Return the views, the target heat and the weights of the rows of new crops."""
        crops, heat, weight, seen = [], [], [], []
        for source in rng.choice(len(SOURCES), self.cfg["batch"], p=MIX):
            tree = self.by_source[source][rng.integers(len(self.by_source[source]))]
            stretch = rng.uniform(1 - STRETCH[1], 1 + STRETCH[1]) if rng.random() < STRETCH[0] else 1.0
            start = rng.uniform(-32, max(tree["rows"] // 2 - LENGTH * stretch + 32, -31))
            at = np.floor(start + np.arange(LENGTH) * stretch).astype(int)
            patches = ()
            if self.cfg["masked"] and tree["src"] != "NO" and self.masks.random() >= PATCH["share"]:
                patches = patch_draw(self.masks, int(2 * (at[-1] - max(at[0], 0))))
            crops.append(self.pictures.crop(tree, at, rng, patches))
            for out, values in zip((heat, weight), self.rows[tree["tree"]]):
                out.append(np.where((at >= 0) & (at < len(values)), values[at.clip(0, len(values) - 1)], 0))
            seen.append((self.heights[tree["tree"]], at))
        heat, weight = (torch.from_numpy(np.stack(v)).float().to(self.pictures.dev) for v in (heat, weight))
        if self.cfg["masked"]:
            crops = [shown_channel(crop) for crop in crops]
            for i, (whorls, at) in enumerate(seen):
                self.show_some(crops[i], heat[i], weight[i], whorls, at)
        return torch.stack(crops), heat, weight

    def show_some(self, crop, heat, weight, whorls, at):
        """Show some randomly chosen whorls of a crop to the network and leave their rows out of the loss."""
        some = whorls[self.masks.random(len(whorls)) < max(self.masks.uniform(*SHOW), 0)]
        if len(some):
            near = torch.from_numpy(np.abs((at + 0.5) * 0.02 - some[:, None]).min(0) <= SHOWN).to(heat.device)
            show(crop, torch.where(near, heat, 0))
            weight[near] = 0


def train(lessons, steps, seed, log):
    """Train a network for `steps` steps. Returns the network and the seconds per step."""
    cfg, dev = lessons.cfg, lessons.pictures.dev
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SideNet(cfg).to(dev).train()
    groups = net.groups()
    optimiser = torch.optim.AdamW(groups, weight_decay=cfg["decay"])
    plan = torch.optim.lr_scheduler.OneCycleLR(optimiser, [g["lr"] for g in groups], total_steps=steps, pct_start=RISE)
    start = time.time()
    for step in range(1, steps + 1):
        optimiser.zero_grad()
        views, heat, weight = lessons.batch(rng)
        loss = heat_loss(net(views), heat, weight)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        optimiser.step()
        plan.step()
        if step % 100 == 0 or step == steps:
            pace = (time.time() - start) / step
            assert torch.isfinite(loss), f"the loss is not finite at step {step}"
            log(f"step {step}/{steps}: loss {loss.item():.3f}, {pace:.2f} s a step, {pace * (steps - step) / 60:.0f} "
                "min to go")
    return net.eval(), (time.time() - start) / steps


def once(net, views, rows, stretches, sides):
    """Return the logits of all rows of 1 cm of a tree, averaged over stretch factors and views."""
    high, out = rows // 2, []
    for stretch in stretches:
        at = np.floor(np.arange(int(high / stretch)) * stretch).astype(int).clip(0, high - 1)
        for look in looks(views, at)[:sides]:
            out.append(np.interp(np.arange(high), at + np.arange(len(at)) * 1e-6, net(look[None])[0].cpu().numpy()))
    middle = (np.arange(rows) + 0.5) / 2 - 0.5
    return np.interp(middle, np.arange(high), np.mean(out, 0)).astype(np.float32)


@torch.no_grad()
def logits(net, views, rows, plain=False):
    """Return the logits of a whole tree. plain: use a single stretch factor and view. SideNet-Mask predicts the tree in
    several rounds; the whorls it is certain about are shown to it in the next round and keep their logits."""
    how = ((1.0,), 1) if plain else (READ, 2)
    if not net.cfg["masked"]:
        return once(net, views, rows, *how)
    views = shown_channel(views)
    out, given, height = once(net, views, rows, *how), np.zeros(rows, bool), np.arange(rows)
    for _ in range(ROUNDS - 1):
        chance = 1 / (1 + np.exp(-out))
        inner = chance[1:-1]
        for row in np.nonzero((inner >= chance[:-2]) & (inner > chance[2:]) & (inner > SURE))[0] + 1:
            given |= np.abs(height - row) <= 100 * SHOWN
        heat = np.where(given, chance, 0)[:rows // 2 * 2].reshape(-1, 2).mean(1).astype(np.float32)
        show(views, torch.from_numpy(heat).to(views.device))
        out = np.where(given, out, once(net, views, rows, *how))
    return out


def read(net, pictures, tree):
    """Return both predictions of a tree (2, rows), in the order of config.ROW."""
    whole = pictures.whole(tree)
    return np.stack([logits(net, whole, tree["rows"], plain) for plain in (True, False)])


def read_copies(net, pictures, tree, trees, mean):
    """Return the predictions for a tree thinned to the density of every NO test tree (copies, rows). If a test tree is
    not sparser, `mean` is used."""
    out = []
    for k, keep in enumerate(copy_shares(trees, tree)):
        rng = np.random.default_rng([k, tree["off"]])
        out.append(mean if keep >= 1 else logits(net, pictures.whole(tree, keep, rng), tree["rows"]))
    return np.stack(out)
