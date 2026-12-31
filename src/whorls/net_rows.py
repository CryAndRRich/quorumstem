"""Loads the predictions of all trained networks. A labelled tree is predicted by the network that did not see its fold,
a test tree by the network trained on all labelled trees. The logits of the networks of one kind are averaged."""
import json

import numpy as np
from scipy.special import expit

from common import log
from config import FOLDS, HANDOFF, ROW, fold_name
from handoff import training_code
from members import KINDS
from run_table import copy_shares
from runfiles import load_rows
from store import handed_on

USUAL = (0.6, 1.6)  # allowed ratio between the spread of the logits on test trees and on labelled trees


class NetRows:
    """The predictions of all trees. chances: tree -> (versions, kinds, rows). A labelled NO tree has one version per NO
    test tree, thinned to its density, sparsest first; every other tree has one version. dense: tree -> (kinds, rows),
    the predictions for the complete cloud. halves: tree -> (2, kinds, rows), the same for each half of the networks."""

    def __init__(self, meta, kinds=tuple(KINDS)):
        self.kinds, self.trees = kinds, {tree["tree"]: tree for tree in meta["trees"]}
        parts = [self.read_kind(KINDS[kind], meta["trees"]) for kind in kinds]
        self.dense, self.halves = ({name: np.stack([part[k][name] for part in parts], axis) for name in self.trees}
                                   for k, axis in ((0, 0), (2, 1)))
        self.chances = {name: np.stack([copies.get(name, rows[name][None]) for rows, copies, _ in parts], 1)
                        for name in self.trees}

    def read_kind(self, members, trees):
        """Return the chances of one kind: tree -> rows, for labelled NO trees also tree -> (copies, rows), and tree ->
        (2, rows) for the two halves of the networks."""
        rows, copies = ([self.read_member(member, part, trees) for member in members] for part in ("rows", "copies"))
        for member, net in zip(members, rows):
            assert set(net) == set(self.trees), f"{member} does not read every tree"
            self.look_odd(member, net)
        logits = {name: np.stack([net[name][ROW["mean"]] for net in rows]) for name in self.trees}
        return ({name: expit(values.mean(0)) for name, values in logits.items()},
                {name: expit(np.mean([net[name] for net in copies], 0)) for name in copies[0]},
                {name: expit(np.stack([values[k::2].mean(0) for k in (0, 1)])) for name, values in logits.items()})

    @staticmethod
    def read_member(member, part, trees):
        """Load the predictions of one network, tree -> (views, rows), and check that it was trained with the current
        code and folds."""
        folder, out = handed_on(HANDOFF + member), {}
        info = json.loads((folder / "info.json").read_text())
        assert info["code"] == training_code(), f"{folder} was made by other training code"
        assert info["folds"] == {tree["tree"]: tree["fold"] for tree in trees}, f"{folder} has other folds"
        for fold in (*FOLDS, *((-1,) if part == "rows" else ())):
            out.update(load_rows(folder / part / fold_name(fold)))
        return out

    def look_odd(self, member, net):
        """Log a warning if the logits on the test trees have a very different spread from those on the labelled
        trees."""
        for source in ("FI", "NO", "SE"):
            held_out, test = (np.concatenate([net[name][ROW["mean"]] for name, tree in self.trees.items()
                                              if tree["src"] == source and tree["labelled"] == labelled]).std()
                              for labelled in (True, False))
            if not USUAL[0] <= test / held_out <= USUAL[1]:
                log(f"ODD: {member} on {source}: logits of the test trees spread {test / held_out:.2f} times as far")

    def readings(self, name):
        """Return the number of different versions of a tree. Test trees that are denser than the tree all give the same
        version, the complete cloud."""
        tree = self.trees[name]
        if tree["src"] != "NO" or not tree["labelled"]:
            return 1
        shares = np.array(copy_shares(self.trees.values(), tree))
        return min((shares < 1).sum() + 1, len(shares))
