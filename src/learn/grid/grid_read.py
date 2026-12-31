"""Prediction of whole trees with a grid network: in overlapping windows, averaged over several views, and also on
copies that are thinned like the test trees. Also computes the evaluation curves during training."""
import numpy as np
import torch

from augment import positions
from cells import Crops, net_inputs
from common import SOURCES
from config import AZ, CROP, OUTSIDE, TOY, TOY_VIEWS, VIEWS
from run_table import copy_shares
from scores import rank_auc, temperature

QUARTER = CROP // 4  # rows at both ends of a window that are not used
PLAIN = (1.0, 0, False)  # stretch, turn, mirror


class Reader:
    """Combines a network with the table that it reads."""

    def __init__(self, net, cfg, table, facts):
        self.net, self.cfg, self.table, self.facts = net.eval(), cfg, table, facts
        self.turns = cfg["net"] != "ring"  # whether the input has sectors that can be rotated and mirrored

    @torch.no_grad()
    def view(self, tree, look=PLAIN, keep=1.0, seed=0):
        """Return the logits of all rows of a tree (index) for one view, thinned to the share `keep`. Windows of CROP
        rows overlap by half. seed: random seed for operations on points."""
        stretch, turn, mirror = look
        rows, half = self.table.trees[tree]["rows"], CROP // 2
        starts = np.arange(int(np.ceil(rows / (stretch * half)))) * half - QUARTER
        on_points, out = torch.Generator(self.table.dev).manual_seed(seed), []
        for first in range(0, len(starts), self.cfg["batch"]):
            some = starts[first:first + self.cfg["batch"]]
            count = len(some)
            stretches = np.full(count, stretch)
            at = positions(some * stretch, stretches, CROP)
            crops = Crops([tree] * count, at, stretches, np.full(count, turn), np.full(count, mirror),
                          np.full(count, keep), rng=on_points)
            shown, valid, _ = self.table.view(crops.trees, at, stretches)
            inputs = net_inputs(self.cfg, self.table, self.facts, crops, shown, valid)
            with torch.autocast("cuda", dtype=self.net.precision):
                logit, _ = self.net(inputs)
            out.append(logit.float()[:, QUARTER:QUARTER + half])
        logit = torch.cat(out).reshape(-1).cpu().numpy()
        if stretch == 1.0:
            return logit[:rows]
        return np.interp(np.arange(rows) + 0.5, (np.arange(len(logit)) + 0.5) * stretch, logit)

    def both(self, tree, keep=1.0, seed=0):
        """Return the logits of the plain view and the mean over all views."""
        views = TOY_VIEWS if TOY else VIEWS
        turns = range(0, AZ, AZ // views["rolls"]) if self.turns else (0,)
        plain = self.view(tree, PLAIN, keep, seed)
        looks = [(stretch, turn, mirror) for stretch in views["stretch"] for turn in turns
                 for mirror in ((False, True) if self.turns else (False,))]
        return plain, np.mean([plain if look == PLAIN else self.view(tree, look, keep, seed) for look in looks], 0)

    def rows(self, tree):
        """Return both predictions of a tree (2, rows), in the order of config.ROW."""
        return np.stack(self.both(tree)).astype(np.float32)

    def copies(self, tree, mean):
        """Return the mean over all views for a labelled NO tree thinned to the density of every NO test tree (copies,
        rows). If a test tree is not sparser, `mean` is used."""
        out = []
        for k, keep in enumerate(copy_shares(self.table.trees, self.table.trees[tree])):
            seed = 2000 + 1000 * k + tree
            torch.manual_seed(seed)
            out.append(mean if keep >= 1 else self.both(tree, keep, seed)[1])
        return np.stack(out).astype(np.float32)

    def two_views(self, tree):
        """Return the two views (2, rows) that the teachers need: the plain one, and one that is rotated by half a turn
        and mirrored. For networks without sectors the second view is stretched instead."""
        second = (1.0, AZ // 2, True) if self.turns else (OUTSIDE["stretch"], 0, False)
        return np.stack([self.view(tree), self.view(tree, second)]).astype(np.float32)


def held_out(reader, trees):
    """Evaluate the network on whole trees that were not used for training. Returns for every source the cross-entropy,
    the cross-entropy at the best temperature ("tempered"), and the AUC between whorls and the stem between them."""
    table, rows = reader.table, {source: [] for source in SOURCES}
    for i in trees:
        here = table.span(table.trees[i])
        heat, labelled = table.row["heat"][here].cpu().numpy(), table.row["wmask"][here].cpu().numpy() > 0
        rows[table.trees[i]["src"]].append((reader.view(i)[labelled], heat[labelled]))
    out = {}
    for source, parts in rows.items():
        logit, heat = (np.concatenate(part) for part in zip(*parts))
        cool = logit / temperature(logit[::3], heat[::3])
        out[source] = {"loss": float(np.mean(np.logaddexp(0, logit) - heat * logit)),
                       "tempered": float(np.mean(np.logaddexp(0, cool) - heat * cool)),
                       "auc": rank_auc(logit[heat >= 0.5], logit[heat < 0.05])}
    return out


def radius_held_out(reader, trees):
    """Evaluate RadiusNet. Returns for every source the RMSE (cm) of the predicted radius (called "tempered", like the
    curve that is used to choose the best step) and of the bark radius in the table."""
    table, rows = reader.table, {source: [] for source in SOURCES}
    for i in trees:
        here = table.span(table.trees[i])
        known = table.row["on_stem"][here].cpu().numpy() > 0
        radius = table.row["radius"][here].cpu().numpy()[known]
        rows[table.trees[i]["src"]].append((radius - reader.view(i)[known], radius))
    return {source: dict(zip(("tempered", "bark"), (float(np.sqrt(np.mean(np.square(np.concatenate(part)))))
                                                    for part in zip(*parts)))) for source, parts in rows.items()}
