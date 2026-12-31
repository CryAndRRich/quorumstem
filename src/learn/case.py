"""Describes a job: the network, the trees it is trained on, the trees it must not see, their labels, and its files."""
import json
import zlib
from functools import cached_property

import torch

from common import SOURCES, find_data, log
from config import CACHE, PAIRS, TOY, TOY_STEPS, WORK, fold_name, tag
from data import labels
from members import MEMBERS, folds_of
from steps import curves
from store import Store, training_pool


class Case:
    def __init__(self, job):
        self.member, self.kind, self.fold = job["member"], job["kind"], job["fold"]
        self.cfg, self.tag, self.folder = MEMBERS[self.member], tag(job), WORK / self.member
        self.trees = json.loads((CACHE / "meta.json").read_text())["trees"]
        folds = PAIRS[self.fold] if self.cfg["learns"] == "pairs" else (self.fold,)
        self.pool = training_pool(self.trees, folds, self.cfg["learns"])
        self.unseen = [tree for tree in self.trees if (tree["labelled"] and tree["fold"] in folds if self.fold >= 0
                                                       else not tree["labelled"])]
        assert self.pool and self.unseen and not {t["tree"] for t in self.pool} & {t["tree"] for t in self.unseen}
        self.steps = TOY_STEPS if TOY else self.cfg["steps"]
        self.whorls, _, self.stems = labels(find_data())
        self.dev = torch.device("cuda", 0)

    @cached_property
    def store(self):
        return Store(self.trees)

    @property
    def seed(self):
        if self.cfg["trainer"] == "grid":
            name = f"{self.cfg['key']}_{'pair' if self.cfg['learns'] == 'pairs' else ''}{self.fold}"
            return zlib.crc32(name.encode()) % 100_000
        return 100 * self.cfg["seed"] + (5 if self.fold < 0 else self.fold)

    @property
    def snapshots(self):
        return self.folder / "snapshots" / fold_name(self.fold)

    def file(self, kind):
        return self.folder / kind / fold_name(self.fold)

    def curves(self):
        """Return the evaluation curves of all folds of the network, or None if a fold is still being trained."""
        return curves(self.folder, [fold for fold in folds_of(self.member) if fold >= 0], self.member)

    def to_read(self):
        """Return the trees that the network predicts, which are those it was not trained on. A quick test run uses one
        tree per source, but all trees for the teachers, because the targets need them."""
        if TOY and self.cfg["learns"] not in ("labels", "pairs"):
            return [next(tree for tree in self.unseen if tree["src"] == source) for source in SOURCES]
        return self.unseen

    def log(self, message):
        log(f"{self.tag} {message}")
