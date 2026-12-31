"""Loads the targets made by the role teach. There is one set for each fold left out, so that a network never learns
from a teacher that knew its held-out trees."""
import json

import common
import numpy as np

from config import EXT_TAG, LABEL_SHARE, LEFT_OUT, MOVED, ROOT, TARGETS, TOY, fold_name


def handed_on(name):
    """Return the folder with the results of a network or role. Quick test runs use a separate folder."""
    return (ROOT / "toy" if TOY else common.INPUT) / name


class Store:
    def __init__(self, trees):
        from external import ext_key
        self.trees, self.folder = trees, handed_on(TARGETS)
        info = json.loads((self.folder / "info.json").read_text())
        assert info["folds"] == {tree["tree"]: tree["fold"] for tree in trees}, "the targets have other folds"
        assert info["outside"] == ext_key() + EXT_TAG, f"the targets are of the outside table {info['outside']}"
        self.shifts = json.loads((self.folder / "shifts.json").read_text())

    def soft(self, fold):
        """Return PairTeacher's chance of a whorl for every row when `fold` is left out."""
        rows = np.load(self.folder / f"soft_{fold_name(fold)}.npy")
        for tree in self.trees:
            if tree["labelled"] and tree["fold"] == fold:
                known = rows[tree["off"]:tree["off"] + tree["rows"]].max()
                assert known == 0, f"{tree['tree']} is in fold {fold} and has a target of its context"
        return rows

    def outside(self, fold):
        return (np.load(self.folder / f"outside_{name}_{fold_name(fold)}.npy") for name in ("heat", "weight"))

    def heights(self, pool, fold, given):
        """Return the whorl heights (m) of the training trees `pool`. NO trees are shifted by HeightAlign, FI trees as
        set in config.MOVED."""
        shifts = {**self.shifts[fold_name(fold)], **MOVED}
        missing = [tree["tree"] for tree in pool if tree["src"] == "NO" and tree["tree"] not in shifts]
        assert not missing, f"no shift in the context {fold_name(fold)} for {missing}"
        return {tree["tree"]: given[tree["tree"]] + shifts.get(tree["tree"], 0.0) for tree in pool}


def training_pool(trees, folds, learns):
    """Return the labelled trees outside `folds`. The networks that vote also leave out trees whose labels do not fit
    their cloud."""
    skipped = LEFT_OUT if learns in ("mixed", "moved") else ()
    return [tree for tree in trees if tree["labelled"] and tree["fold"] not in folds and tree["tree"] not in skipped]


def mixed_heat(heat, labelled, soft, source):
    """Average the heat of the labels and PairTeacher's chance, weighted by config.LABEL_SHARE. Rows without a label
    keep their heat."""
    share = LABEL_SHARE[source]
    return heat if share == 1 else np.where(labelled, share * heat + (1 - share) * soft, heat)
